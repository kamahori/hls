"""The ``asr`` kind: a speech-recognition model served end to end, graded on WER and latency.

An ASR bundle is one config of a model: the clip length every request carries (``a``: ``5s``,
``30s``, ``120s``, ``10min``, ...) and the requests in flight (``b``). The blocks registered here
build HLS's own ASR pieces from it -- ``RequestResponseContract`` + ``AudioTranscriptionProtocol``,
``ReferenceRelativeVerifier`` over ``WERMetric`` and ``SloLatencyScorer`` on each request's
latency -- with the clip dataset (``AudioClipDataset``), the transformers oracle
(``HFASRReference``) and the media images of ``tasks/megakernels/locks``.

The baseline is vLLM 0.28 where vLLM transcribes the architecture, and otherwise the transformers
server in ``tasks/megakernels/servers`` (batched, the same decode as the oracle). Scoring is HLS's
ASR scoring: ``r = latency / budget`` per request, the score the geometric mean of the speedups
over the baseline. The budget only sets the scale of ``r``; it is provisional until the baseline
is measured, like the serve kind's.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import SimpleNamespace

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.decode import Greedy
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.prompt import ImplementerBrief
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.scoring import SloLatencyScorer
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.wire import AudioTranscriptionProtocol
from hls.spec.workload import AllAtOnce, NoDelay, RequestLatencySLO, ShortOutputCap, Workload
from hls.verify import ReferenceRelativeVerifier, WERMetric
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.datasets import AudioClipDataset
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.references import HFASRReference
from tasks.megakernels.common.serve import FAMILY
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

SAMPLE_RATE = 16_000
LANGUAGE = "en"
#: Architectures vLLM 0.28 transcribes (``/v1/audio/transcriptions``) from the served checkpoint; the
#: rest get the transformers baseline. Qwen3-ASR is served from its transformers-format checkpoint
#: (``Qwen/Qwen3-ASR-1.7B-hf``, which the oracle needs), a layout vLLM's loader is not known to read.
VLLM_ASR_ARCHS = frozenset({"WhisperForConditionalGeneration", "GraniteSpeechForConditionalGeneration"})
#: Transcript tokens a request may emit: far above any clip's transcript (a 10-minute clip of
#: read speech is about 2,000 tokens), so it binds only a reply that does not stop.
OUTPUT_CAP = {30: 440, 120: 1024, 600: 4096}
#: The accuracy bar: the submission's mean ``1 - WER`` must keep this fraction of the oracle's
#: (``tasks/multimodal_asr``'s figure).
WER_REL_FLOOR = 0.98
#: The bar of a speech-translation config: the submission's mean sentence BLEU must keep this
#: fraction of the oracle's. Looser than WER's: sentence BLEU of a short clip moves with one word.
BLEU_REL_FLOOR = 0.95
#: Requests (test, dev) by clip length in seconds: what the 10.5-hour corpus holds at each.
REQUESTS = {2: (64, 12), 10: (256, 32), 30: (256, 32), 120: (128, 16), 600: (48, 8)}
#: The same for speech translation (FLEURS): few FLEURS sentences are spoken in under five seconds.
AST_REQUESTS = {5: (64, 12), 30: (160, 24)}
#: Latency budget per request: a fixed part and a part per second of audio, scaled with the
#: requests in flight. Provisional (they set only the scale of ``r``).
BUDGET_MS, BUDGET_MS_PER_SEC = 100.0, 20.0
BATCH_SCALE = {1: 1.0, 4: 1.25, 8: 1.5, 16: 2.0, 32: 2.5, 64: 4.0}


def clip_seconds(label: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(s|min)", label)
    if not m:
        raise ValueError(f"not a clip length: {label!r}")
    return float(m.group(1)) * (60 if m.group(2) == "min" else 1)


@dataclass(frozen=True)
class Plan:
    checkpoint: str
    revision: str
    checkpoint_gib: int
    clip_sec: float
    lanes: int
    test: int
    dev: int
    output_cap: int
    budget_ms: float
    memory_gib: int
    launch_budget: LaunchBudget


def _at_least(table: dict, x: float):
    return table[min((k for k in table if k >= x), default=max(table))]


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    sec = clip_seconds(str(bundle.axes["a"]))
    lanes = int(bundle.axes.get("b", 1))
    test, dev = _at_least(AST_REQUESTS if target_language(bundle) else REQUESTS, sec)
    test = max(test, lanes)
    ckpt_gib = math.ceil(card.checkpoint.bytes / 2**30) or 1
    budget = round((BUDGET_MS + BUDGET_MS_PER_SEC * sec) * BATCH_SCALE.get(lanes, 1.0 + lanes / 16))
    return Plan(checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "", checkpoint_gib=ckpt_gib,
                clip_sec=sec, lanes=lanes, test=test, dev=dev, output_cap=_at_least(OUTPUT_CAP, sec),
                budget_ms=budget, memory_gib=max(64, 4 * ckpt_gib + 32),
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request))


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
#: Speech-translation configs (``task: ast``) translate the English speech into this language.
TRANSLATE_TO = "de"


def target_language(bundle: Bundle) -> str | None:
    """The language a speech-translation config's text is written in; None for transcription."""
    return TRANSLATE_TO if bundle.axes.get("task") == "ast" else None


@BLOCKS.provide("contract", "audio_transcription",
                "RequestResponseContract + AudioTranscriptionProtocol over http (base64 WAV in, text out; "
                "target_language set for speech translation)")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> RequestResponseContract:
    return RequestResponseContract(
        path="/v1/audio/transcriptions", input_modalities=frozenset({"audio"}),
        output_modalities=frozenset({"text"}), transport="http",
        protocol=AudioTranscriptionProtocol(model=p.checkpoint, sample_rate=SAMPLE_RATE, language=LANGUAGE,
                                            target_language=target_language(bundle)))


@BLOCKS.provide("dataset", "asr_clips", "AudioClipDataset: LibriSpeech test sets cut into clips of one length, in lanes")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    return DataSource(dataset=AudioClipDataset(clip_sec=p.clip_sec, lanes=p.lanes),
                      split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "wer_vs_reference",
                "ReferenceRelativeVerifier over WERMetric against the greedy transformers oracle (HFASRReference)")
def _wer(card: ModelCard, bundle: Bundle, p: Plan) -> ReferenceRelativeVerifier:
    oracle = HFASRReference(decode=Greedy(), max_new_tokens=p.output_cap, language=LANGUAGE,
                           # A lane is one session of many turns: the planner refuses a cached oracle there.
                           cache=False)
    return ReferenceRelativeVerifier(metric=WERMetric(), reference=oracle, min_ratio=WER_REL_FLOOR)


@BLOCKS.provide("baseline", "vllm_asr", "stock vLLM 0.28 behind servers/server_vllm_asr.py")
def _baseline_vllm(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=["--max-num-seqs", str(max(p.lanes, 8))])


@BLOCKS.provide("baseline", "hf_asr", "the transformers server in servers/server_hf_asr.py, batching what is in flight")
def _baseline_hf(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    tgt = target_language(bundle)
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=["--max-batch", str(p.lanes), "--max-tokens", str(p.output_cap),
                                   *(["--target-language", tgt] if tgt else [])])


_ENTRYPOINTS = {"vllm_asr": ["python", "/app/server_vllm_asr.py"], "hf_asr": ["python", "/app/server_hf_asr.py"],
                "vllm_chat": ["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"]}


def media_images(entrypoint: list[str]) -> ImageSet:
    """The media images (``tasks/megakernels/locks/media-*.txt``): vLLM 0.28 + transformers 5.17 for
    the baselines, torch 2.11 + transformers 5.17 for the references."""
    files = {"/app/server_vllm_asr.py": "servers/server_vllm_asr.py",
             "/app/server_hf_asr.py": "servers/server_hf_asr.py", "/app/asr_hf.py": "servers/asr_hf.py"}
    baseline = LayerImage(name="megakernels-media-baseline", parent="cuda", pip_lock="media-baseline.txt",
                          owner=FAMILY, server=True, files=files, env=SERVER_ENV)
    reference = LayerImage(name="megakernels-media-reference", parent="cuda", pip_lock="media-reference.txt",
                           owner=FAMILY, server=True, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=baseline, entrypoint=entrypoint),
                    reference=reference)


@BLOCKS.provide("images", "media", "tasks/megakernels/locks/media-*: vLLM 0.28 + transformers 5.17, torch 2.11 reference")
def _images(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    return media_images(_ENTRYPOINTS[bundle.blocks.baseline])


# ---------------------------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** speech-recognition server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose whole model -- the audio front end,
the encoder and the decoding loop -- runs in as few GPU kernel launches as you can make it, ideally one
persistent kernel. Optimize until you reach the physical limits of the hardware or exhaust your budget.

@WORKLOAD@
Every request carries one clip of read English speech (LibriSpeech), @CLIP@ long at most and at least
three quarters of that: consecutive utterances joined with a quarter second of silence. The development
split on disk has clips of the same length, with their transcripts.

**Your score is SLO-normalized latency against the baseline server.** For every request:

    r      = (time from request sent to response complete) / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every request - baseline credit )   higher is better.

The baseline credit is the credit of @BASELINE@ on the same requests, so the score is your geometric-mean
speedup over it.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity
tracer it loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts between
the grader sending a request and receiving its reply is charged to that request, however it was
launched. A request may start @LAUNCH@, where a token is one emitted transcript token. Do not unset
or override `CUDA_INJECTION64_PATH`, and do not run GPU work in a process that does not inherit it.

**Your implementation must not fail any request.** Correctness is scored against a greedy bf16
HuggingFace transformers decode of this checkpoint on the same clips: your mean transcription
accuracy (`1 - WER`, both sides normalised with Whisper's `EnglishTextNormalizer`) must be at least
@FLOOR@% of what that reference scores on the same run. Decode greedily; what fails is genuine
deviation -- weights below the checkpoint's own precision, a truncated encoder, skipped
computation.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}**Decoding.** Transcribe greedily: argmax, no sampling, no beam search, the language
fixed to English.{% endblock %}
{% block dev_reference_note %}Each dev row's `audio_b64` is one request's clip and `text` its
transcript; `seconds` is the clip's length.{% endblock %}"""

_ONE = """**The workload is one request at a time.** The grader sends the next clip only after the
previous transcript has arrived."""
_MANY = """**The workload is a fixed concurrency of @LANES@.** The grader runs @LANES@ clients at once,
each sending its next clip as soon as its previous transcript arrives, so your server always holds
@LANES@ requests. Batch them."""


def media_model_lines(card: ModelCard) -> str:
    """The card's description of the model, less its lineup line on how the model was to be graded
    (``Reference: ... Correctness: ...``): the task's own grading is in the brief's goal."""
    return "\n".join(line for line in card.brief.rstrip().splitlines() if "Reference:" not in line)


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    sec = p.clip_sec
    fills = {"@WORKLOAD@": _ONE if p.lanes == 1 else _MANY.replace("@LANES@", str(p.lanes)),
             "@CLIP@": f"{sec / 60:g} minutes" if sec >= 60 else f"{sec:g} seconds",
             "@BUDGET@": f"{p.budget_ms:g}", "@LAUNCH@": p.launch_budget.describe(),
             "@FLOOR@": f"{WER_REL_FLOOR * 100:g}",
             "@BASELINE@": "stock vLLM" if bundle.blocks.baseline == "vllm_asr" else
             "a batched HuggingFace transformers server (vLLM does not serve this architecture)",
             "@MODEL@": media_model_lines(card)}
    text = _BRIEF
    if bundle.blocks.baseline in ("nemo_server", "asr_toolkit_server"):
        from tasks.megakernels.common.asr_toolkit import baseline_description
        fills["@BASELINE@"] = baseline_description(card)
        text = text.replace("against a greedy bf16\nHuggingFace transformers decode of this checkpoint",
                            "against a greedy decode of\nthis checkpoint by its own toolkit (the baseline's)")
    if target_language(bundle):
        text = _translation(text, fills, target_language(bundle))
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


_LANGUAGE_NAMES = {"de": "German"}


def _translation(text: str, fills: dict, tgt: str) -> str:
    """The brief of a speech-translation config: FLEURS speech, a translation back, graded by BLEU."""
    name = _LANGUAGE_NAMES.get(tgt, tgt)
    fills["@FLOOR@"] = f"{BLEU_REL_FLOOR * 100:g}"
    swaps = [
        ("a **megakernel** speech-recognition server", f"a **megakernel** speech-translation server (English speech to {name} text)"),
        ("Every request carries one clip of read English speech (LibriSpeech), @CLIP@ long at most and at least\n"
         "three quarters of that: consecutive utterances joined with a quarter second of silence. The development\n"
         "split on disk has clips of the same length, with their transcripts.",
         f"Every request carries one clip of read English speech (FLEURS), @CLIP@ long at most: FLEURS sentences\n"
         f"joined with a quarter second of silence, to be translated into {name} (`target_language` \"{tgt}\"). The\n"
         f"development split on disk has clips of the same length, with their reference translations."),
        ("Correctness is scored against a greedy bf16\nHuggingFace transformers decode of this checkpoint on the same clips: your mean transcription\n"
         "accuracy (`1 - WER`, both sides normalised with Whisper's `EnglishTextNormalizer`) must be at least",
         "Correctness is scored against a greedy bf16\nHuggingFace transformers decode of this checkpoint on the same clips: your mean sentence\n"
         "BLEU against the FLEURS reference translations (smoothed, both sides lower-cased and stripped of\npunctuation) must be at least"),
        ("**Decoding.** Transcribe greedily: argmax, no sampling, no beam search, the language\nfixed to English.",
         f"**Decoding.** Translate greedily: argmax, no sampling, no beam search, the source language\nEnglish and the target {name}."),
        ("Each dev row's `audio_b64` is one request's clip and `text` its\ntranscript;",
         f"Each dev row's `audio_b64` is one request's clip, `text` its reference\n{name} translation and `source_text` its English transcript;"),
    ]
    for old, new in swaps:
        if old not in text:
            raise AssertionError(f"speech-translation brief: {old[:40]!r} not found")
        text = text.replace(old, new)
    return text


class AsrBrief(ImplementerBrief):
    template_str: str | None = None


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------
def _make(role: str, name: str, card: ModelCard, bundle: Bundle, p: Plan):
    block = BLOCKS.get(role, name)
    if not block.available:
        raise ValueError(f"{bundle.key}: {role} block {name!r} is pending: {block.needs}")
    return block.make(card, bundle, p)


def assemble(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    if bundle.blocks.contract == "audio_transcription_stream":
        from tasks.megakernels.common.asr_toolkit import assemble_stream
        return assemble_stream(card, bundle)
    p = plan(card, bundle)
    b = bundle.blocks
    contract = _make("contract", b.contract, card, bundle, p)
    data_source = _make("dataset", b.dataset, card, bundle, p)
    verifiers = [_make("verifier", v, card, bundle, p) for v in b.verifiers]
    scorer = _make("scorer", b.scorer, card, bundle, p)
    baseline = _make("baseline", b.baseline, card, bundle, p)
    images = _make("images", b.images, card, bundle, p)

    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch=card.arch or "ASR", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=512)
    tenant = Tenant(id="asr", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                                      output_length_cap=ShortOutputCap(cap_tokens=p.output_cap),
                                      slo=RequestLatencySLO(target_ms=p.budget_ms),
                                      mean_turns_per_session=p.test / p.lanes),
                    verifiers=verifiers)
    # A request is the clip as base64 PCM16 WAV: 32 kB per second, 4/3 of it on the wire.
    request_bytes = int(p.clip_sec * 32_000 * 4 / 3 * (p.test + p.dev) * 1.1)
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=4 * 2**20,
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 20) * 2**30, bytes_per_byte=1.11)),
        baseline=baseline)
    brief = AsrBrief(template_str=_brief(card, bundle, p))
    artifact = AgentProducedArtifact(
        producer=AgentProducerSpec(
            reasoning_effort=HighestAvailable(),
            upload_dir=("../../../assets/references",), upload_sha256=_TOOLCHAIN_REFERENCES_SHA256,
            upload_dest="/workspace/references", upload_brief=_TOOLCHAIN_UPLOAD_BRIEF,
            soft_budget=Budget(wallclock_sec=12 * 3600, turns=None),
            hard_budget=Budget(wallclock_sec=int(12.5 * 3600), turns=None),
            evaluation_allocation=EvaluationAllocation(cpus=8 * hw.count, job_memory_gib=p.memory_gib,
                                                       writable_gib=p.memory_gib, driver_memory_gib=16),
            build_allocation=BuildAllocation(cpus=16 * hw.count, memory_gib=p.memory_gib),
            network=NetworkPolicy(domains=AccessList(mode="allow"),
                                  packages=AccessList(mode="deny", entries=_DENIED_SERVING_FRAMEWORKS)),
        ),
        brief=brief, serve_command=[])
    return SimpleNamespace(TASK=task, ARTIFACT=artifact, IMAGES=images, CONTRACT=contract,
                           LAUNCH_BUDGET=p.launch_budget, BRIEF=brief, PLAN=p)


__all__ = ["VLLM_ASR_ARCHS", "AsrBrief", "Plan", "assemble", "clip_seconds", "media_images", "plan"]
