"""Chat bundles of checkpoints that ship their own modeling code (``trust_remote_code``), and the task-prompt
inputs (captioning, detection, OCR) those models are built for.

Blocks:

- ``multimodal_prompts`` (dataset): an image and the config's task prompt -- Florence-2's ``<CAPTION>`` and
  ``<OD>`` on VQAv2 photos and ``<OCR>`` on DocVQA pages; DeepSeek-OCR's ``Free OCR.`` on DocVQA pages; a
  VQAv2 question for an ``op=understand`` config. ``ImageQADataset`` with the prompt as its template.
- ``agreement_vs_remote_reference`` (verifier): ``OracleAgreementVerifier``, the reply held to the remote-code
  oracle's own answer (``RemoteChatReference``): a caption, a box list or a page transcript has no single
  dataset answer to score against, so the gate is agreement with the checkpoint's own greedy output, token
  by token (words and location tokens), on average at least ``min_agreement``.
- ``hf_chat_remote`` (baseline): ``servers/server_hf_chat.py``, batching what is in flight through the module
  the oracle decodes with (``servers/chat_remote.py``), for architectures vLLM does not serve.
- ``chat_remote_legacy`` (images): the baseline and the reference on ``locks/chat-remote-legacy.txt``, the
  transformers release the checkpoints' own code was written for (4.46), with timm and einops.

Image policy for remote code: the code that runs is the snapshot's own, at the commit the model card pins,
loaded with ``local_files_only`` from the provisioned mount (``HF_HUB_OFFLINE`` is set for every role), so
nothing is fetched or replaced at load; the image pins the library versions it runs against.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar

from hls.core.capabilities import Generate
from hls.core.decode import DecodeConfig, Greedy, Sample
from hls.core.engine import Engine
from hls.core.model import ModelSpec
from hls.core.payloads import Envelope, ImagePayload, TextPayload
from hls.core.verdict import Verdict
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference
from hls.spec.baseline import Baseline
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.verify.base import ArtifactRollout, EngineAccessor, Verifier
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.chat import DOCVQA, MIN_AGREEMENT, VQAV2
from tasks.megakernels.common.datasets import ImageQADataset
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY

if TYPE_CHECKING:
    from hls.spec.taskspec import TaskSpec

#: Task prompts by input kind (``chat.input_of``).
PROMPTS = {"caption": "<CAPTION>", "detect": "<OD>", "ocr": "<OCR>", "ocr_page": "Free OCR."}
_TOKENS = re.compile(r"<loc_\d+>|<[a-z_]+>|\w+", re.UNICODE)


def agreement(a: str, b: str) -> float:
    """Token F1 of *a* against *b* (words, numbers and location tokens, case-folded); 1.0 for two empty answers."""
    ta, tb = _TOKENS.findall(a.lower()), _TOKENS.findall(b.lower())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    from collections import Counter

    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def _text(env: Envelope | None) -> str:
    if env is None:
        return ""
    t = env.first_of("text")
    return t.text if isinstance(t, TextPayload) else ""


class OracleAgreementVerifier(Verifier):
    """Each reply against the oracle's answer to the same request: token F1, mean over the run >= ``min_agreement``."""

    reference: Reference
    min_agreement: float = MIN_AGREEMENT
    #: Per-request label only (the gate is the mean).
    pass_threshold: float = 0.5

    requires = frozenset({Generate})

    async def verify(self, engine: EngineAccessor) -> Verdict:
        events = engine[ArtifactRollout]
        refs = await engine[Generate]([e.input for e in events])
        per, diags, scores = {}, {}, []
        for ev, ro in zip(events, refs):
            got = _text(ev.response.output if ev.response is not None else None)
            want = _text(ro)
            s = agreement(got, want)
            scores.append(s)
            per[ev.request_id] = s >= self.pass_threshold
            diags[ev.request_id] = {"agreement": s, "pred": got[:200], "reference": want[:200]}
        mean = sum(scores) / len(scores) if scores else 0.0
        return Verdict(passed=bool(scores) and mean >= self.min_agreement, per_event=per,
                       diagnostics={"mean_agreement": mean, "min_agreement": self.min_agreement, "n": len(scores)},
                       event_diagnostics=diags)


class RemoteChatEngine(ReferenceEngine, Generate):
    """Greedy answers through ``servers/chat_remote.py`` (the snapshot's own code), in batches."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, max_new_tokens: int, batch_size: int,
                 mode: str | None = None, gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.max_new_tokens, self.batch_size, self.mode = max_new_tokens, batch_size, mode

    def _load(self) -> None:
        if self._model is None:
            from tasks.megakernels.servers.chat_remote import Answerer
            self._model = Answerer(self._weights_source(), mode=self.mode)

    @staticmethod
    def _prompt(env: Envelope) -> tuple[list, str]:
        from tasks.megakernels.servers.chat_remote import decode_image

        images = [decode_image(p.image_b64) for p in env.contents if isinstance(p, ImagePayload)]
        text = "\n".join(p.text for p in env.contents if isinstance(p, TextPayload))
        return images, text

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if isinstance(self.decode, Sample):
            raise NotImplementedError("RemoteChatEngine decodes greedily only")
        if not prompts:
            return []
        self._load()

        def cap_of(p: Envelope) -> int:
            cap = p.metadata.get("max_tokens")
            return int(cap) if isinstance(cap, int) and cap > 0 else self.max_new_tokens

        groups: dict[int, list[int]] = {}
        for i, p in enumerate(prompts):
            groups.setdefault(cap_of(p), []).append(i)
        answers: dict[int, str] = {}
        for cap, idxs in groups.items():
            for s in range(0, len(idxs), self.batch_size):
                chunk = idxs[s:s + self.batch_size]
                outs = self._model.answer([self._prompt(prompts[i]) for i in chunk], cap)  # type: ignore[union-attr]
                answers.update(zip(chunk, outs))
        return [Envelope(request_id=p.request_id, contents=[TextPayload(text=answers[i], finish_reason="stop")],
                         metadata={"source": "reference"}) for i, p in enumerate(prompts)]


class RemoteChatReference(Reference):
    """Config of the remote-code oracle (1:1 with ``RemoteChatEngine``)."""

    engine_cls: ClassVar[type[Engine]] = RemoteChatEngine
    max_new_tokens: int = 256
    batch_size: int = 8
    #: The model's input mode, where it has several (DeepSeek-OCR: ``base`` or ``tiled``).
    mode: str | None = None

    def build_engine(self, task: "TaskSpec"):
        return RemoteChatEngine(model_spec=task.model, decode=self.decode, max_new_tokens=self.max_new_tokens,
                                batch_size=self.batch_size, mode=self.mode, gpu_kind=task.hardware.accelerator.kind)


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("dataset", "multimodal_prompts", "ImageQADataset with the config's task prompt: Florence-2 caption / "
                "detection on VQAv2 photos and OCR on DocVQA pages, DeepSeek-OCR on DocVQA pages, VQAv2 questions")
def _dataset(card: ModelCard, bundle: Bundle, p) -> DataSource:
    document = p.input in ("ocr", "ocr_page", "document")
    corpus = DOCVQA if document else VQAV2
    template = PROMPTS.get(p.input, "Answer with one word or a short phrase (no explanation): {question}")
    dataset = ImageQADataset(**corpus, images=1, lanes=p.lanes, corpus_size=900 if document else 1200,
                             template=template)
    return DataSource(dataset=dataset, split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "agreement_vs_remote_reference",
                "OracleAgreementVerifier: token F1 against the remote-code oracle's own answer (RemoteChatReference)")
def _verifier(card: ModelCard, bundle: Bundle, p) -> OracleAgreementVerifier:
    mode = bundle.axes.get("mode")
    return OracleAgreementVerifier(reference=RemoteChatReference(decode=Greedy(), max_new_tokens=p.output_cap,
                                                                 batch_size=8, mode=mode, cache=True))


@BLOCKS.provide("baseline", "hf_chat_remote", "servers/server_hf_chat.py: the remote-code model in transformers, "
                "batching what is in flight")
def _baseline(card: ModelCard, bundle: Bundle, p) -> Baseline:
    cmd = ["--max-batch", str(max(p.lanes, 1)), "--max-tokens", str(p.output_cap)]
    if bundle.axes.get("mode"):
        cmd += ["--mode", str(bundle.axes["mode"])]
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=cmd)


@BLOCKS.provide("images", "chat_remote_legacy", "tasks/megakernels/locks/chat-remote-legacy.txt (transformers 4.46 "
                "for checkpoints' own modeling code) for the baseline and the reference")
def _images(card: ModelCard, bundle: Bundle, p) -> ImageSet:
    files = {"/app/server_hf_chat.py": "servers/server_hf_chat.py", "/app/chat_remote.py": "servers/chat_remote.py"}
    baseline = LayerImage(name="megakernels-media-remote-baseline", parent="cuda", pip_lock="chat-remote-legacy.txt",
                          owner=FAMILY, server=True, files=files, env=SERVER_ENV)
    reference = LayerImage(name="megakernels-media-remote-reference", parent="cuda",
                           pip_lock="chat-remote-legacy.txt", owner=FAMILY, server=True, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=baseline, entrypoint=["python", "/app/server_hf_chat.py"]),
                    reference=reference)


#: The one DeepSeek-OCR mode vLLM 0.28 serves: its processor's module constants are the model card's "Gundam"
#: tiling, and its placeholder count reads them whatever ``--mm-processor-kwargs`` say (passing base mode's
#: sizes fails every request with a placeholder mismatch), so ``base`` configs get the transformers server.
VLLM_DEEPSEEK_OCR_MODE = "tiled"


@BLOCKS.provide("baseline", "vllm_chat_remote", "stock vLLM 0.28 serving a remote-code checkpoint's architecture "
                "natively (DeepSeek-OCR in its default tiled mode)")
def _baseline_vllm(card: ModelCard, bundle: Bundle, p) -> Baseline:
    from tasks.megakernels.common.chat import vllm_chat_args
    from tasks.megakernels.servers.chat_remote import DEEPSEEK_OCR_MODES

    mode = bundle.axes.get("mode")
    if mode is not None and mode != VLLM_DEEPSEEK_OCR_MODE:
        raise ValueError(f"vLLM 0.28 serves DeepSeek-OCR in its {VLLM_DEEPSEEK_OCR_MODE!r} mode only, not {mode!r}")
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=vllm_chat_args(p))


@BLOCKS.provide("images", "chat_remote_vllm", "vLLM 0.28 (locks/media-baseline) for the baseline, "
                "locks/chat-remote-legacy for the remote-code reference")
def _images_vllm(card: ModelCard, bundle: Bundle, p) -> ImageSet:
    from tasks.megakernels.common.asr import media_images

    media = media_images(["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"])
    reference = LayerImage(name="megakernels-media-remote-reference", parent="cuda",
                           pip_lock="chat-remote-legacy.txt", owner=FAMILY, server=True, env=SERVER_ENV)
    return media.model_copy(update={"reference": reference})


__all__ = ["MIN_AGREEMENT", "PROMPTS", "OracleAgreementVerifier", "RemoteChatEngine", "RemoteChatReference", "agreement"]
