"""ASR on the models' own toolkits: offline and streaming blocks for the checkpoints transformers
5.17 does not serve, and the streaming ASR configs.

**Toolkits.** ``TOOLKITS`` names, per model, the toolkit its oracle and its baseline decode with
(the modules in ``tasks/megakernels/servers``) and the locked image they run on
(``tasks/megakernels/locks/asr-<toolkit>-*.txt``): NeMo, FunASR, moshi, a newer transformers, or the
media image's transformers 5.17 for the streaming models it serves. A model missing from the table
keeps the generic pending blocks.

**Offline blocks.** ``wer_vs_domain_reference`` is ``ReferenceRelativeVerifier`` over ``WERMetric``
against ``ToolkitASRReference`` (the toolkit's greedy decode), the same floor as
``wer_vs_reference``. ``nemo_server`` and ``asr_toolkit_server`` are the toolkit baseline
(``servers/server_asr_toolkit.py``: the same decode, batching what is in flight), and
``asr_toolkit`` the images. The offline configs otherwise assemble as the ``asr`` kind does.

**Streaming.** A streaming config (``chunk`` or a ``frame`` op in its axes, ``st`` live streams)
serves LibriSpeech clips as live streams (``AudioStreamDataset``), one request per audio chunk over
``AudioStreamProtocol`` (``audio_transcription_stream``), paced in real time (``RealTimeChunks``).
Each chunk's partial result is timed from the moment the chunk was due (``StreamChunkLatencySLO``,
budget one chunk of audio), and the score is ``SloLatencyScorer``'s geometric-mean speedup over the
baseline's per-chunk latency (``chunk_latency``). Correctness (``wer_vs_stream_reference``) is
``StreamWERMetric`` (final transcripts by WER, partials by how much of the finished speech they
hold) against the toolkit's streaming decode at the same chunking (``StreamASRReference``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.decode import Greedy
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.scoring import SloLatencyScorer
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.wire import AudioStreamProtocol
from hls.spec.workload import AllAtOnce, RealTimeChunks, ShortOutputCap, StreamChunkLatencySLO, Workload
from hls.verify import ReferenceRelativeVerifier, WERMetric
from hls.verify.metrics import BLEUMetric, StreamWERMetric
from tasks.megakernels.common.asr import (BLEU_REL_FLOOR, LANGUAGE, SAMPLE_RATE, WER_REL_FLOOR, AsrBrief, Plan,
                                          target_language)
from tasks.megakernels.common.asr_datasets import AudioStreamDataset, SpeechTranslationClipDataset
from tasks.megakernels.common.asr_references import StreamASRReference, ToolkitASRReference
from tasks.megakernels.common.references import HFASRReference
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)


@dataclass(frozen=True)
class Toolkit:
    """How one model is decoded and served."""

    #: The decoding module's toolkit name (``asr_references.OFFLINE_MODULES`` / ``asr_stream.STREAM_MODULES``).
    name: str
    #: The reference image's lock (``locks/<lock>.txt``).
    reference_lock: str
    #: The baseline image's lock; the reference's when the toolkit serves itself.
    baseline_lock: str = ""
    #: Baseline entrypoint; the toolkit server by default.
    baseline: str = "toolkit"
    #: Constructor options of the toolkit's (Stream)Transcriber, as strings.
    options: dict[str, str] = field(default_factory=dict)
    #: What the brief says the baseline is.
    describe: str = ""
    #: Packages of the locks built from source (no wheel), to their build backends.
    source_builds: dict[str, list[str]] = field(default_factory=dict)


_NEMO = dict(name="nemo", reference_lock="asr-nemo-reference", describe="NVIDIA NeMo's own batched inference",
             source_builds={"antlr4-python3-runtime==4.9.3": ["setuptools"]})
_FUNASR = dict(name="funasr", reference_lock="asr-funasr-reference", describe="FunASR's own batched inference",
               source_builds={"antlr4-python3-runtime==4.9.3": ["setuptools"], "jieba==0.42.1": ["setuptools"],
                              "oss2==2.1.1": ["setuptools"]})
_HFNEXT = dict(name="hfnext", reference_lock="asr-hfnext-reference",
               describe="a batched HuggingFace transformers server (transformers 5.27)")
#: moshi decodes in a fixed-capacity batched state; its slot count changes the numerics, so the oracle and
#: the baseline both run 64 slots (every config, st1 included).
_MOSHI = dict(name="moshi", reference_lock="asr-moshi-reference", options={"slots": "64"},
              describe="Kyutai's moshi package, batched streaming inference")
_HF_STREAM = dict(name="hf", reference_lock="media-reference", baseline_lock="media-baseline",
                  describe="HuggingFace transformers' cache-aware streaming decode, batched over streams")

#: Model key -> its toolkit. Models absent here keep the pending ``domain_server`` / ``domain_stack``.
TOOLKITS: dict[str, Toolkit] = {
    "citrinet_1024": Toolkit(**_NEMO),
    "canary_qwen_25b": Toolkit(**_NEMO),
    "sensevoice_small": Toolkit(**_FUNASR),
    "omniasr_ctc_1b": Toolkit(**_HFNEXT),
    "granite_speech_nar": Toolkit(**_HFNEXT),
    # Wired, not validated (67 GB); pending on its baseline (``PENDING``).
    "nemotron35_transcribe": Toolkit(**_HFNEXT),
    "parakeet_eou_120m": Toolkit(**_NEMO),
    "kyutai_stt_1b": Toolkit(**_MOSHI),
    "nemotron35_asr_streaming": Toolkit(**_HF_STREAM),
    "voxtral_realtime_4b": Toolkit(**{**_HF_STREAM, "baseline_lock": "asr-vllm-realtime-baseline",
                                      "baseline": "vllm_realtime",
                                      "describe": "stock vLLM 0.35 behind its Realtime API"}),
}


#: Models whose blocks wait for something precise: the block names the generator gives them instead.
BLOCKS.pending("baseline", "vllm_speechlm", "stock vLLM 0.35 serving Nemotron3_5TranscribeForConditionalGeneration "
               "through /v1/audio/transcriptions (native in 0.35; needs torch 2.14 and transformers < 5.26)",
               "a vLLM 0.35 baseline image, and a B200 validation of the 67 GB checkpoint: the transformers 5.27 "
               "oracle path (servers/asr_hf_next.py) is checked on the meta device only, the checkpoint not "
               "downloaded for lack of disk")
BLOCKS.pending("images", "nemo_salm_backbone", "the NeMo images with the SALM's LLM backbone files",
               "a second checkpoint mount: the NeMo SALM names its LLM by hub id (Qwen/Qwen3-1.7B config and "
               "tokenizer, servers/asr_nemo.py option llm=), which the task's single checkpoint mount does not "
               "provide; and a run on the 5 GB weights (checked against the safetensors header only, for lack of disk)")
BLOCKS.pending("baseline", "multitalker_stream", "NeMo's SpeakerTaggedASR (multitalker parakeet + streaming Sortformer)",
               "a second checkpoint (nvidia/diar_streaming_sortformer_4spk-v2.1, the diarizer the model is gated by), "
               "an overlapped multi-speaker stream dataset, a per-speaker reply on the stream wire, a cpWER metric, "
               "and a streaming decoder that batches any subset of streams (SpeakerTaggedASR steps a fixed batch)")
PENDING: dict[str, dict[str, object]] = {
    "nemotron35_transcribe": {"baseline": "vllm_speechlm"},
    "canary_qwen_25b": {"images": "nemo_salm_backbone"},
    "multitalker_parakeet": {"baseline": "multitalker_stream"},
}


def toolkit_of(card: ModelCard) -> Toolkit:
    try:
        return TOOLKITS[card.key]
    except KeyError:
        raise ValueError(f"{card.key}: no ASR toolkit is wired (asr_toolkit.TOOLKITS)") from None


def _option_args(tk: Toolkit) -> list[str]:
    return [a for k, v in sorted(tk.options.items()) for a in ("--option", f"{k}={v}")]


# ---------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------
_SERVER_FILES = {"/app/server_asr_toolkit.py": "servers/server_asr_toolkit.py",
                 "/app/server_vllm_realtime.py": "servers/server_vllm_realtime.py",
                 "/app/asr_hf.py": "servers/asr_hf.py", "/app/asr_hf_next.py": "servers/asr_hf_next.py",
                 "/app/asr_nemo.py": "servers/asr_nemo.py", "/app/asr_funasr.py": "servers/asr_funasr.py",
                 "/app/asr_stream.py": "servers/asr_stream.py", "/app/asr_stream_nemo.py": "servers/asr_stream_nemo.py",
                 "/app/asr_stream_hf.py": "servers/asr_stream_hf.py",
                 "/app/asr_stream_moshi.py": "servers/asr_stream_moshi.py"}
_ENTRY = {"toolkit": ["python", "/app/server_asr_toolkit.py"],
          "vllm_realtime": ["python", "/app/server_vllm_realtime.py"]}


def toolkit_images(tk: Toolkit) -> ImageSet:
    """The toolkit's reference image and its baseline image (the toolkit server, or vLLM's
    realtime adapter), both on the cuda base."""
    base_lock = tk.baseline_lock or tk.reference_lock
    baseline = LayerImage(name=f"megakernels-{base_lock}-server", parent="cuda", pip_lock=f"{base_lock}.txt",
                          owner=FAMILY, server=True, files=_SERVER_FILES, env=SERVER_ENV,
                          source_builds=tk.source_builds if base_lock == tk.reference_lock else {})
    reference = LayerImage(name=f"megakernels-{tk.reference_lock}", parent="cuda",
                           pip_lock=f"{tk.reference_lock}.txt", owner=FAMILY, server=True, env=SERVER_ENV,
                           source_builds=tk.source_builds)
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=baseline, entrypoint=_ENTRY[tk.baseline]),
                    reference=reference)


@BLOCKS.provide("images", "asr_toolkit",
                "the model's toolkit images: tasks/megakernels/locks/asr-<toolkit>-* (NeMo, FunASR, moshi, "
                "transformers 5.27) or the media image's transformers 5.17 for the streaming models it serves")
def _images(card: ModelCard, bundle: Bundle, p) -> ImageSet:
    return toolkit_images(toolkit_of(card))


# ---------------------------------------------------------------------------------------------
# Offline blocks (the asr kind's plan)
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("verifier", "wer_vs_domain_reference",
                "ReferenceRelativeVerifier over WERMetric against the model's own toolkit, greedy "
                "(ToolkitASRReference: NeMo, FunASR, transformers 5.27)")
def _wer_domain(card: ModelCard, bundle: Bundle, p: Plan) -> ReferenceRelativeVerifier:
    tk = toolkit_of(card)
    oracle = ToolkitASRReference(decode=Greedy(), toolkit=tk.name, options=tk.options, max_new_tokens=p.output_cap,
                                 language=LANGUAGE, cache=True)
    return ReferenceRelativeVerifier(metric=WERMetric(), reference=oracle, min_ratio=WER_REL_FLOOR)


def _toolkit_baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    tk = toolkit_of(card)
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=["--toolkit", tk.name, "--max-batch", str(max(p.lanes, 1)),
                                   "--max-tokens", str(p.output_cap), *_option_args(tk)])


BLOCKS.provide("baseline", "nemo_server", "NeMo's own batched inference behind servers/server_asr_toolkit.py")(
    _toolkit_baseline)
BLOCKS.provide("baseline", "asr_toolkit_server",
               "the model's toolkit (FunASR, transformers 5.27, ...) behind servers/server_asr_toolkit.py")(
    _toolkit_baseline)


def baseline_description(card: ModelCard) -> str:
    return TOOLKITS[card.key].describe if card.key in TOOLKITS else "the model's own toolkit"


# ---------------------------------------------------------------------------------------------
# Speech translation (the asr kind's plan; ``task: ast`` configs)
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("dataset", "ast_audio",
                "SpeechTranslationClipDataset: FLEURS English speech joined into clips of one length, with the FLEURS "
                "German sentences as reference translations, in lanes")
def _ast_dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    tgt = target_language(bundle)
    if tgt != "de":
        raise ValueError(f"{bundle.key}: speech translation is wired into German only, not {tgt!r}")
    short = p.clip_sec <= 10
    dataset = SpeechTranslationClipDataset(
        clip_sec=p.clip_sec, lanes=p.lanes, tgt_lang="de_de", min_fill=0.5 if short else 0.75,
        source_splits=("test", "validation", "train") if short else ("test", "validation"))
    return DataSource(dataset=dataset, split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "bleu_vs_reference",
                "ReferenceRelativeVerifier over BLEUMetric (smoothed sentence BLEU vs the FLEURS translation) against "
                "the greedy transformers oracle translating (HFASRReference with target_language)")
def _bleu(card: ModelCard, bundle: Bundle, p: Plan) -> ReferenceRelativeVerifier:
    oracle = HFASRReference(decode=Greedy(), max_new_tokens=p.output_cap, language=LANGUAGE,
                            target_language=target_language(bundle), cache=True)
    return ReferenceRelativeVerifier(metric=BLEUMetric(), reference=oracle, min_ratio=BLEU_REL_FLOOR)


# ---------------------------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------------------------
#: Streams are clips of this length (at least three quarters of it), one LibriSpeech stretch each.
STREAM_CLIP_SEC = 30.0
#: A partial result is held to the utterances that ended this long before the audio sent so far.
PARTIAL_LAG_SEC = 2.0


def chunk_ms_of(bundle: Bundle) -> int:
    """The chunk the config streams: its ``chunk`` axis (``160ms``) or a ``frame<N>ms`` op."""
    for value in (bundle.axes.get("chunk"), bundle.axes.get("op")):
        m = re.fullmatch(r"(?:frame)?(\d+)ms", str(value or ""))
        if m:
            return int(m.group(1))
    raise ValueError(f"{bundle.key}: no chunk length in its axes {bundle.axes}")


@dataclass(frozen=True)
class StreamPlan:
    checkpoint: str
    revision: str
    checkpoint_gib: int
    chunk_ms: int
    lanes: int
    test: int
    dev: int
    budget_ms: float
    memory_gib: int
    output_cap: int
    launch_budget: LaunchBudget


def stream_plan(card: ModelCard, bundle: Bundle) -> StreamPlan:
    lanes = int(bundle.axes.get("st", 1))
    ckpt_gib = math.ceil(card.checkpoint.bytes / 2**30) or 1
    return StreamPlan(checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "", checkpoint_gib=ckpt_gib,
                      chunk_ms=chunk_ms_of(bundle), lanes=lanes, test=max(16, 2 * lanes), dev=max(8, lanes),
                      budget_ms=float(chunk_ms_of(bundle)), memory_gib=max(64, 4 * ckpt_gib + 32), output_cap=1024,
                      launch_budget=LaunchBudget(per_token=bundle.launch_per_token,
                                                 per_request=bundle.launch_per_request))


@BLOCKS.provide("contract", "audio_transcription_stream",
                "RequestResponseContract + AudioStreamProtocol over http (one request per audio chunk, the "
                "stream's transcript so far back)")
def _stream_contract(card: ModelCard, bundle: Bundle, p: StreamPlan) -> RequestResponseContract:
    return RequestResponseContract(
        path="/v1/audio/stream", input_modalities=frozenset({"audio"}), output_modalities=frozenset({"text"}),
        transport="http", protocol=AudioStreamProtocol(model=p.checkpoint, sample_rate=SAMPLE_RATE,
                                                       language=LANGUAGE, chunk_ms=p.chunk_ms))


@BLOCKS.provide("dataset", "asr_audio_stream",
                "AudioStreamDataset: LibriSpeech clips of 22-30 s as live streams cut into the config's chunks, "
                "in lanes")
def _stream_dataset(card: ModelCard, bundle: Bundle, p: StreamPlan) -> DataSource:
    return DataSource(dataset=AudioStreamDataset(clip_sec=STREAM_CLIP_SEC, chunk_ms=p.chunk_ms, lanes=p.lanes,
                                                 lag_sec=PARTIAL_LAG_SEC),
                      split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "wer_vs_stream_reference",
                "ReferenceRelativeVerifier over StreamWERMetric against the toolkit's streaming decode at the "
                "same chunking (StreamASRReference)")
def _stream_wer(card: ModelCard, bundle: Bundle, p: StreamPlan) -> ReferenceRelativeVerifier:
    tk = toolkit_of(card)
    oracle = StreamASRReference(decode=Greedy(), toolkit=tk.name, options=tk.options, chunk_ms=p.chunk_ms,
                                language=LANGUAGE)
    return ReferenceRelativeVerifier(metric=StreamWERMetric(), reference=oracle, min_ratio=WER_REL_FLOOR)


@BLOCKS.provide("scorer", "chunk_latency",
                "SloLatencyScorer over StreamChunkLatencySLO: each chunk's partial result timed from when the chunk "
                "was due, against the baseline's")
def _stream_scorer(card: ModelCard, bundle: Bundle, p) -> SloLatencyScorer:
    return SloLatencyScorer()


def _stream_baseline(card: ModelCard, bundle: Bundle, p: StreamPlan) -> Baseline:
    tk = toolkit_of(card)
    if tk.baseline == "vllm_realtime":
        # The inner `vllm serve` flags. Voxtral's causal Whisper encoder supports FlashAttention, not the
        # FlashInfer backend vLLM picks on Blackwell.
        command = ["--max-num-seqs", str(max(p.lanes, 8)), "--attention-backend", "FLASH_ATTN"]
    else:
        command = ["--toolkit", tk.name, "--stream", "--chunk-ms", str(p.chunk_ms), "--max-batch", str(p.lanes),
                   *_option_args(tk)]
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=command)


BLOCKS.provide("baseline", "asr_stream_server",
               "the model's toolkit streaming decode behind servers/server_asr_toolkit.py --stream, or vLLM's "
               "Realtime API behind servers/server_vllm_realtime.py")(_stream_baseline)


_STREAM_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** live speech-recognition server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a streaming server whose whole per-chunk model step --
the audio front end, the encoder step with its caches and the decoding of the new frames -- runs in as few GPU
kernel launches as you can make it, ideally one persistent kernel. Optimize until you reach the physical limits
of the hardware or exhaust your budget.

@WORKLOAD@
Every stream is one stretch of read English speech (LibriSpeech, consecutive utterances joined with a quarter
second of silence), 22.5 to 30 seconds long, sent as chunks of @CHUNK@ ms of audio in real time. The development
split on disk has the streams with their transcripts.

**Your score is the latency of every partial result against the baseline server.** For every chunk:

    r      = (time from the moment the chunk was due to your reply) / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every chunk - baseline credit )   higher is better.

A chunk is due @CHUNK@ ms after the previous chunk of its stream was due (when its audio would have been
captured); it is sent then, or when your reply to the previous chunk arrives if that is later, so a server that
falls behind real time pays for the backlog. The baseline credit is @BASELINE@'s own on the same streams, so the
score is your geometric-mean speedup over it.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity tracer it loads
into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts between the grader sending a chunk
and receiving its reply is charged to that chunk, however it was launched. A chunk may start @LAUNCH@, where a
token is one emitted transcript token. Do not unset or override `CUDA_INJECTION64_PATH`, and do not run GPU work
in a process that does not inherit it.

**Your implementation must not fail any request.** Correctness is scored against this checkpoint's own streaming
decode at the same chunking (@REFERENCE@), greedy, on the same streams: final transcripts by `1 - WER`, and every
partial result by how much of the speech that ended at least @LAG@ seconds before its chunk ended it already holds
correctly (both sides normalised with Whisper's `EnglishTextNormalizer`). The mean of the two must be at least
@FLOOR@% of what the reference scores on the same run. Decode greedily, and emit text as soon as the model does:
a server that holds its words back for the final chunk fails.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}**Decoding.** Transcribe greedily: argmax, no sampling, no beam search, the language
fixed to English, with the model's streaming attention context as the reference uses it.{% endblock %}
{% block dev_reference_note %}Each dev row's `audio_b64` is one stream's whole clip and `text` its transcript;
`seconds` is the clip's length, `utterance_texts` / `utterance_ends` its utterances and when each ends.{% endblock %}"""

_ONE = """**The workload is one live stream at a time.** The grader starts the next stream only after your
reply to the previous stream's final chunk has arrived."""
_MANY = """**The workload is @LANES@ live streams at once.** The grader runs @LANES@ clients, each streaming
its clips one after another, so your server always holds @LANES@ open streams, each sending a chunk every
@CHUNK@ ms. Batch the streams' steps."""


def _stream_brief(card: ModelCard, bundle: Bundle, p: StreamPlan) -> str:
    tk = toolkit_of(card)
    fills = {"@WORKLOAD@": _ONE if p.lanes == 1 else _MANY.replace("@LANES@", str(p.lanes)),
             "@CHUNK@": str(p.chunk_ms), "@BUDGET@": f"{p.budget_ms:g}", "@LAUNCH@": p.launch_budget.describe(),
             "@FLOOR@": f"{WER_REL_FLOOR * 100:g}", "@LAG@": f"{PARTIAL_LAG_SEC:g}", "@BASELINE@": tk.describe,
             "@REFERENCE@": {"nemo": "NeMo", "hf": "HuggingFace transformers", "moshi": "Kyutai's moshi"}.get(
                 tk.name, tk.name),
             "@MODEL@": card.brief.rstrip()}
    text = _STREAM_BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


def _make(role: str, name: str, card: ModelCard, bundle: Bundle, p):
    block = BLOCKS.get(role, name)
    if not block.available:
        raise ValueError(f"{bundle.key}: {role} block {name!r} is pending: {block.needs}")
    return block.make(card, bundle, p)


def assemble_stream(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    """A streaming ASR config: live streams, one request per chunk, scored per chunk."""
    p = stream_plan(card, bundle)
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
    chunks_per_stream = math.ceil(STREAM_CLIP_SEC * 1000 / p.chunk_ms)
    tenant = Tenant(id="asr-stream", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=RealTimeChunks(chunk_sec=p.chunk_ms / 1000),
                                      output_length_cap=ShortOutputCap(cap_tokens=p.output_cap),
                                      slo=StreamChunkLatencySLO(target_ms=p.budget_ms),
                                      mean_turns_per_session=p.test / p.lanes * chunks_per_stream),
                    verifiers=verifiers)
    # The trace holds every chunk's audio (base64 PCM16: 32 kB per second, 4/3 on the wire) and an
    # event per chunk, whose input and reply (the stream's transcript so far) take a few kB.
    events = (p.test + p.dev) * chunks_per_stream
    request_bytes = int(STREAM_CLIP_SEC * 32_000 * 4 / 3 * (p.test + p.dev) * 1.1) + events * 4096
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated, "mode": "stream"},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=4 * 2**20,
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 20) * 2**30, bytes_per_byte=1.11)),
        baseline=baseline)
    brief = AsrBrief(template_str=_stream_brief(card, bundle, p))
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


__all__ = ["PARTIAL_LAG_SEC", "STREAM_CLIP_SEC", "TOOLKITS", "StreamPlan", "Toolkit", "assemble_stream",
           "baseline_description", "chunk_ms_of", "stream_plan", "toolkit_images", "toolkit_of"]
