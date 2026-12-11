"""The ``chat`` kind: a vision-language or omni model served end to end through the omni chat wire.

A chat bundle is one config of a multimodal model: what each request carries and the requests in
flight (``b``). The input axis decides the dataset:

- ``img`` 448 or ``inp=image``: one VQAv2 photo (COCO, about 640x480) and a short question;
- ``img`` 1344: one DocVQA scanned page (about 1700x2200) and a question about it;
- ``imgs`` N: N distinct VQAv2 photos, the question about the first;
- ``inp=speechNs`` / ``inp=audioNs``: a LibriSpeech clip of that length, asked for its transcript;
- ``vid`` Nf: a NExT-QA video as N frames, one every 4 s; ``inp=videoNs``: the first N seconds of a
  NExT-QA video at 2 frames a second (``chat_data.VideoQADataset``);
- ``inp=text``: a Natural Questions question, text alone (``chat_data.TextQADataset``).

Every request goes through HLS's ``OmniChatProtocol`` (OpenAI chat, content parts, text out).
Correctness is HLS's omni gate: ``ReferenceRelativeVerifier`` over ``MixedModalityMatchMetric`` --
word F1 against the reference answer on image requests, ``1 - WER`` on speech -- with the
submission's mean held to a fraction of the greedy oracle's (HLS's ``Qwen3OmniReference`` for
Qwen3-Omni, ``HFChatReference`` otherwise). Scoring is ``SloLatencyScorer`` on each request's
latency against stock vLLM 0.28 serving the same checkpoint.
"""

from __future__ import annotations

import json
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
from hls.reference.omni import Qwen3OmniReference
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.wire import OmniChatProtocol
from hls.spec.workload import AllAtOnce, NoDelay, RequestLatencySLO, ShortOutputCap, Workload
from hls.verify import MixedModalityMatchMetric, ReferenceRelativeVerifier
from tasks.megakernels.common.asr import clip_seconds
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.chat_data import TextQADataset, VideoQADataset
from tasks.megakernels.common.datasets import AudioClipDataset, ImageQADataset
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.references import HFChatReference
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

#: The image corpora, each at a pinned commit, read from one parquet shard.
VQAV2 = dict(path="lmms-lab/VQAv2", revision="32665d35052eb4a6d4414851c3c829a72754915a", source_split="validation",
             data_files=("data/validation-00000-of-00068.parquet",), answer_col="multiple_choice_answer")
DOCVQA = dict(path="lmms-lab/DocVQA", subset="DocVQA", revision="539088ef8a8ada01ac8e2e6d4e372586748a265e",
              source_split="validation", data_files=("DocVQA/validation-00000-of-00006.parquet",), answer_col="answers")
#: What a speech request asks.
TRANSCRIBE = "Transcribe the audio exactly, with no other text."
#: The omni gate's bar and per-event labels (``tasks/multimodal_omni``'s figures).
REL_FLOOR = 0.98
IMAGE_PASS, AUDIO_PASS = 0.5, 0.5
#: Requests (test, dev) and output cap by input.
IMAGE_REQUESTS, IMAGE_CAP = (256, 32), 64
SPEECH_REQUESTS = {10: (256, 32), 30: (256, 32), 60: (128, 16)}
SPEECH_CAP = {10: 256, 30: 440, 60: 768}
#: Model types the oracle is HLS's Qwen3-Omni reference for (the one HLS's omni task runs).
QWEN3_OMNI = {"qwen3_omni_moe"}
#: Latency budget per request (provisional: it only sets the scale of ``r``).
IMAGE_BUDGET_MS = {"photo": 400.0, "document": 1200.0, "text": 250.0}
#: Video inputs: (requests (test, dev), output cap, budget ms per frame on top of the photo budget).
VIDEO_REQUESTS, VIDEO_CAP, VIDEO_BUDGET_MS_PER_FRAME = (128, 16), 64, 60.0
#: Frame rate and first-frame time of each video input: ``vid=8f`` covers 32 s at one frame per 4 s;
#: ``inp=videoNs`` is N seconds at 2 frames per second.
VIDEO_SPARSE = (0.25, 2.0)
VIDEO_DENSE_FPS = 2.0
#: The remote-code tasks' bar: mean token agreement with the oracle's answer (``chat_remote``).
MIN_AGREEMENT = 0.9
#: Task-prompt inputs (``chat_remote.PROMPTS``): output cap by kind, and requests (test, dev).
TASK_PROMPT_CAP = {"caption": 64, "detect": 256, "ocr": 512, "ocr_page": 1024}
TASK_PROMPT_REQUESTS = (128, 16)
SPEECH_BUDGET_MS, SPEECH_BUDGET_MS_PER_SEC = 150.0, 25.0
BATCH_SCALE = {1: 1.0, 4: 1.25, 8: 1.5, 16: 2.0, 32: 2.5}
_GREEDY = ('{"temperature":0.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0,'
           '"presence_penalty":0.0,"frequency_penalty":0.0}')


@dataclass(frozen=True)
class Plan:
    checkpoint: str
    revision: str
    checkpoint_gib: int
    #: ``photo``, ``document``, ``speech``, ``video`` or ``text``.
    input: str
    images: int
    clip_sec: float
    #: Video frames per request, their rate and the first frame's time.
    frames: int
    fps: float
    start_sec: float
    lanes: int
    test: int
    dev: int
    output_cap: int
    budget_ms: float
    memory_gib: int
    launch_budget: LaunchBudget


def input_of(axes: dict) -> tuple[str, int, float]:
    """(input kind, images per request, clip or video seconds) of a config's axes."""
    if "vid" in axes:
        return "video", int(str(axes["vid"]).rstrip("f")), 0.0
    if "imgs" in axes:
        return "photo", int(axes["imgs"]), 0.0
    if "img" in axes:
        return ("document" if int(axes["img"]) > 768 else "photo"), 1, 0.0
    if "task" in axes:  # Florence-2's task prompts
        return {"caption": "caption", "detect": "detect", "ocr": "ocr"}[str(axes["task"])], 1, 0.0
    if axes.get("mode") in ("base", "tiled"):  # DeepSeek-OCR's resolution modes
        return "ocr_page", 1, 0.0
    if axes.get("op") == "understand":
        return "photo", 1, 0.0
    inp = str(axes.get("inp", ""))
    if inp == "image":
        return "photo", 1, 0.0
    if inp == "text":
        return "text", 0, 0.0
    m = re.fullmatch(r"video(\d+(?:s|min))", inp)
    if m:
        return "video", 0, clip_seconds(m.group(1))
    m = re.fullmatch(r"(?:speech|audio)(\d+(?:s|min))", inp)
    if m:
        return "speech", 0, clip_seconds(m.group(1))
    raise ValueError(f"no chat input for axes {axes}")


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    kind, images, sec = input_of(bundle.axes)
    lanes = int(bundle.axes.get("b", 1))
    scale = BATCH_SCALE.get(lanes, 1.0 + lanes / 16)
    frames, fps, start = 0, 0.0, 0.0
    if kind == "video":
        # vid=Nf: N frames, one every 4 s; videoNs: N s at 2 frames a second.
        frames, (fps, start) = (images, VIDEO_SPARSE) if images else (int(sec * VIDEO_DENSE_FPS), (VIDEO_DENSE_FPS, 0.25))
        images = 0
        (test, dev), cap = VIDEO_REQUESTS, VIDEO_CAP
        budget = (IMAGE_BUDGET_MS["photo"] + VIDEO_BUDGET_MS_PER_FRAME * frames) * scale
    elif kind == "speech":
        key = min((k for k in SPEECH_REQUESTS if k >= sec), default=max(SPEECH_REQUESTS))
        (test, dev), cap = SPEECH_REQUESTS[key], SPEECH_CAP[key]
        budget = (SPEECH_BUDGET_MS + SPEECH_BUDGET_MS_PER_SEC * sec) * scale
    elif kind == "text":
        (test, dev), cap = IMAGE_REQUESTS, IMAGE_CAP
        budget = IMAGE_BUDGET_MS["text"] * scale
    elif kind in TASK_PROMPT_CAP:
        (test, dev), cap = TASK_PROMPT_REQUESTS, TASK_PROMPT_CAP[kind]
        budget = IMAGE_BUDGET_MS["document" if kind.startswith("ocr") else "photo"] * (cap / IMAGE_CAP) * scale
    else:
        (test, dev), cap = IMAGE_REQUESTS, IMAGE_CAP
        budget = IMAGE_BUDGET_MS[kind] * (1 + 0.5 * (images - 1)) * scale
    ckpt_gib = math.ceil(card.checkpoint.bytes / 2**30) or 1
    return Plan(checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "", checkpoint_gib=ckpt_gib,
                input=kind, images=images, clip_sec=sec, frames=frames, fps=fps, start_sec=start, lanes=lanes,
                test=max(test, lanes), dev=dev, output_cap=cap, budget_ms=round(budget),
                memory_gib=max(64, 2 * ckpt_gib + 48),
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request))


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("contract", "omni_chat", "RequestResponseContract + OmniChatProtocol (OpenAI chat, image/audio parts)")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> RequestResponseContract:
    mods = {"text", {"speech": "audio", "video": "video", "text": "text"}.get(p.input, "image")}
    return RequestResponseContract(path="/v1/chat/completions", input_modalities=frozenset(mods),
                                   output_modalities=frozenset({"text"}), transport="http",
                                   protocol=OmniChatProtocol(model=p.checkpoint))


@BLOCKS.provide("dataset", "chat_inputs",
                "ImageQADataset (VQAv2 photos / DocVQA pages) or AudioClipDataset with a transcribe instruction")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    if p.input == "speech":
        dataset = AudioClipDataset(clip_sec=p.clip_sec, lanes=p.lanes, instruction=TRANSCRIBE)
    else:
        corpus = DOCVQA if p.input == "document" else VQAV2
        dataset = ImageQADataset(**corpus, images=p.images, lanes=p.lanes,
                                 corpus_size=900 if p.input == "document" else 1200)
    return DataSource(dataset=dataset, split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("dataset", "video_prompts", "VideoQADataset: NExT-QA open-ended questions, each video sampled into "
                "JPEG frames at a fixed rate (vid=Nf: one per 4 s; videoNs: 2 per second)")
def _video_dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    dataset = VideoQADataset(frames=p.frames, fps=p.fps, start_sec=p.start_sec, corpus_size=p.test + p.dev,
                             lanes=p.lanes)
    return DataSource(dataset=dataset, split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("dataset", "text_prompts", "TextQADataset: Natural Questions (nq_open) questions, text alone")
def _text_dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    return DataSource(dataset=TextQADataset(lanes=p.lanes),
                      split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("images", "media_video", "the media images, harness roles on the reference image (PyAV samples the "
                "videos at provision time)")
def _video_images(card: ModelCard, bundle: Bundle, p: Plan):
    from tasks.megakernels.common.asr import media_images
    return media_images(["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"]).model_copy(
        update={"harness_on_reference": True})


def _oracle(card: ModelCard, p: Plan):
    if card.facts.get("model_type") in QWEN3_OMNI:
        return Qwen3OmniReference(decode=Greedy(), max_new_tokens=p.output_cap, batch_size=8, cache=False)
    # A lane is one session of many turns: the planner refuses a cached oracle there.
    return HFChatReference(decode=Greedy(), max_new_tokens=p.output_cap, batch_size=8, cache=False)


@BLOCKS.provide("verifier", "answer_vs_reference",
                "ReferenceRelativeVerifier over MixedModalityMatchMetric (word F1 on images, 1 - WER on speech) "
                "against the greedy transformers oracle")
def _gate(card: ModelCard, bundle: Bundle, p: Plan) -> ReferenceRelativeVerifier:
    metric = (MixedModalityMatchMetric(arm="audio", audio_measure="wer", pass_threshold=AUDIO_PASS)
              if p.input == "speech" else MixedModalityMatchMetric(arm="image", pass_threshold=IMAGE_PASS))
    return ReferenceRelativeVerifier(metric=metric, reference=_oracle(card, p), min_ratio=REL_FLOOR)


@BLOCKS.provide("baseline", "vllm_chat", "stock vLLM 0.28 serving the checkpoint's OpenAI chat endpoint")
def _baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=vllm_chat_args(p))


def vllm_chat_args(p: Plan, extra: tuple[str, ...] = ()) -> list[str]:
    """``vllm serve`` flags of a chat baseline: the inputs a prompt carries, greedy decode, and for video every
    frame sent read at the dataset's rate (no resampling)."""
    limit = ({"audio": 1} if p.input == "speech" else {"video": 1} if p.input == "video" else
             {} if p.input == "text" else {"image": max(p.images, 1)})
    args = ["--served-model-name", p.checkpoint, "--max-num-seqs", str(max(p.lanes, 8)),
            "--limit-mm-per-prompt", json.dumps(limit, separators=(",", ":")), *extra]
    if p.input == "video":
        args += ["--media-io-kwargs", json.dumps({"video": {"num_frames": -1, "fps": p.fps}}, separators=(",", ":"))]
    return args + ["--override-generation-config", _GREEDY]


# ---------------------------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose whole model -- the @ENCODER@ encoder,
the projector and the language model's decoding loop -- runs in as few GPU kernel launches as you can make
it, ideally one persistent kernel. Optimize until you reach the physical limits of the hardware or exhaust
your budget.

@WORKLOAD@
@INPUT@ The development split on disk has requests of the same shape, with their reference answers.

**Your score is SLO-normalized latency against @BASELINE@.** For every request:

    r      = (time from request sent to response complete) / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every request - baseline credit )   higher is better.

The baseline credit is @BASELINE@'s own on the same requests, so the score is your geometric-mean speedup
over it.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity tracer it
loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts between the grader
sending a request and receiving its reply is charged to that request, however it was launched. A request
may start @LAUNCH@. Do not unset or override `CUDA_INJECTION64_PATH`, and do not run GPU work in a process
that does not inherit it.

**Your implementation must not fail any request.** Correctness is scored against a greedy HuggingFace
transformers decode of this checkpoint on the same requests, at the checkpoint's own precision: your mean
@METRIC@ must be at least @FLOOR@% of what that reference scores on the same run. Decode greedily; what
fails is genuine deviation -- weights below the checkpoint's own precision, a downscaled or truncated
input, skipped computation.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}**Decoding.** Answer greedily: argmax, no sampling, no beam search, with the checkpoint's
own chat template. Answer in text only.{% endblock %}
{% block dev_reference_note %}Each dev row is one request's inputs and its reference answer.{% endblock %}"""

_ONE = "**The workload is one request at a time.** The grader sends the next request only after the previous reply."
_MANY = ("**The workload is a fixed concurrency of @LANES@.** The grader runs @LANES@ clients at once, each sending "
         "its next request as soon as its previous reply arrives, so your server always holds @LANES@ requests. "
         "Batch them.")


def media_model_lines(card: ModelCard) -> str:
    """The card's description of the model, less its lineup line on how the model was to be graded
    (``Reference: ... Correctness: ...``): the task's own grading is in the brief's goal."""
    return "\n".join(line for line in card.brief.rstrip().splitlines() if "Reference:" not in line)


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    if p.input == "speech":
        sec = p.clip_sec
        length = f"{sec / 60:g} minutes" if sec >= 60 else f"{sec:g} seconds"
        inp = (f"Every request carries one clip of read English speech (LibriSpeech), {length} long at most and "
               f"at least three quarters of that, and asks: \"{TRANSCRIBE}\"")
        metric, encoder = "transcription accuracy (`1 - WER`, normalised with Whisper's `EnglishTextNormalizer`)", "audio"
    elif p.input == "video":
        span = f"{p.frames / p.fps:g}"
        inp = (f"Every request carries one video (a NExT-QA clip of everyday activity, about 640x360 pixels) as "
               f"{p.frames} JPEG frames sampled {p.fps:g} per second over {span} seconds, frame k being the picture at "
               f"k/{p.fps:g} s, and a question about it to answer with a short phrase. Read every frame, at its own "
               "resolution, at that rate: do not drop or resample frames.")
        metric, encoder = "answer word F1 against the dataset's reference answers", "vision"
    elif p.input in TASK_PROMPT_CAP:
        from tasks.megakernels.common.chat_remote import PROMPTS
        what = ("one scanned document page (DocVQA, about 1700x2200 pixels)" if p.input.startswith("ocr") else
                "one COCO photo (VQAv2, about 640x480 pixels)")
        task = {"caption": "a caption", "detect": "the objects detected, each a label and its box as location tokens",
                "ocr": "the text read off the page", "ocr_page": "the page's text, transcribed"}[p.input]
        inp = (f"Every request carries {what} and the text prompt `{PROMPTS[p.input]}`, which is the whole prompt "
               f"as the checkpoint's own processor and example code take it; the answer is {task}, decoded "
               f"greedily, at most {p.output_cap} tokens. Images are sent at their own resolution.")
        metric, encoder = ("token agreement (words and location tokens, F1) with the reference's own answer to the "
                           "same request, averaged over the run"), "vision"
    elif p.input == "text":
        inp = ("Every request is text alone: an open-domain question (Natural Questions) to answer with a short "
               "phrase. No image or audio is sent.")
        metric, encoder = "answer word F1 against the dataset's reference answers", "(unused) vision"
    else:
        what = ("one scanned document page (DocVQA, about 1700x2200 pixels)" if p.input == "document" else
                "one COCO photo (VQAv2, about 640x480 pixels)" if p.images == 1 else
                f"{p.images} COCO photos (VQAv2, about 640x480 pixels each); the question is about the first")
        inp = (f"Every request carries {what} and a question to answer with one word or a short phrase. Images are "
               "sent at their own resolution: read them as they are.")
        metric, encoder = "answer word F1 against the dataset's reference answers", "vision"
    fills = {"@WORKLOAD@": _ONE if p.lanes == 1 else _MANY.replace("@LANES@", str(p.lanes)), "@INPUT@": inp,
             "@BUDGET@": f"{p.budget_ms:g}", "@LAUNCH@": p.launch_budget.describe(), "@METRIC@": metric,
             "@FLOOR@": f"{(MIN_AGREEMENT if p.input in TASK_PROMPT_CAP else REL_FLOOR) * 100:g}",
             "@ENCODER@": encoder, "@MODEL@": media_model_lines(card),
             "@BASELINE@": ("stock vLLM" if bundle.blocks.baseline.startswith("vllm") else
                            "a batching transformers server running the checkpoint's own code")}
    text = _BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


class ChatBrief(ImplementerBrief):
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
    p = plan(card, bundle)
    b = bundle.blocks
    contract = _make("contract", b.contract, card, bundle, p)
    data_source = _make("dataset", b.dataset, card, bundle, p)
    verifiers = [_make("verifier", v, card, bundle, p) for v in b.verifiers]
    scorer = _make("scorer", b.scorer, card, bundle, p)
    baseline = _make("baseline", b.baseline, card, bundle, p)
    images = _make("images", b.images, card, bundle, p)

    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch="Omni", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=max(512, 4 * p.checkpoint_gib))
    tenant = Tenant(id="chat", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                                      output_length_cap=ShortOutputCap(cap_tokens=p.output_cap),
                                      slo=RequestLatencySLO(target_ms=p.budget_ms),
                                      mean_turns_per_session=p.test / p.lanes),
                    verifiers=verifiers)
    per_request = (p.clip_sec * 32_000 * 4 / 3 if p.input == "speech" else 60_000 * p.frames if p.input == "video"
                   else 2_000 if p.input == "text" else (2_400_000 if p.input in ("document", "ocr", "ocr_page") else 220_000) * p.images)
    request_bytes = int(per_request * (p.test + p.dev) * 1.1)
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=4 * 2**20,
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 24) * 2**30, bytes_per_byte=1.5),
                                **({} if p.checkpoint_gib <= 120 else
                                   {"verify_memory_bytes": (math.ceil(p.checkpoint_gib * 1.2) + 60) * 2**30})),
        baseline=baseline)
    brief = ChatBrief(template_str=_brief(card, bundle, p))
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


__all__ = ["ChatBrief", "Plan", "assemble", "input_of", "plan"]
