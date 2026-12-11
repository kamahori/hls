"""The ``tts`` kind: a text-to-speech model served end to end, graded on faithfulness and latency.

A TTS bundle is one config of a model: how much speech each request asks for (``t``: ``10s``,
``60s``, ``10min``; ``ph``: characters of text for the phoneme-driven models; ``op=frame``: the
streaming configs, 10 s requests with ``st`` streams in flight) and the requests in flight (``b``).
The blocks registered here build it from HLS's own TTS pieces:

- contract ``tts_stream``: ``RequestResponseContract`` + ``TTSStreamProtocol`` over http-sse (text
  in, PCM16 WAV frames out), asking for the codec codes when the model has them, at the model's own
  codebook width and size;
- dataset ``tts_text``: ``TTSTextDataset`` (LibriTTS text at the config's target length, in lanes);
- verifiers (``tts_gates``): ``tts_greedy_codes`` (served codes teacher-forced through the oracle,
  greedy flips counted) and ``tts_codec_audio`` (the audio must be the served codes, vocoded) for
  the autoregressive models; ``tts_text_audio`` (the audio must match the oracle's own synthesis of
  the text, seeded noise) for the parallel ones. The oracle is ``TTSSynthReference``, the model's
  own package or transformers through ``servers/tts_synth.py``;
- scorer ``slo_latency`` (``SloLatencyScorer`` on each request's time to its last audio frame);
- baseline ``tts_server``: ``servers/server_tts.py``, the same ``tts_synth`` decode behind the wire,
  batching what is in flight when the family batches;
- images ``tts_<family>``: the family's locked stack (``TTS_STACKS``: ``tasks/megakernels/locks/tts-<family>.txt``,
  or ``media-reference.txt`` for a family transformers 5.17 runs), one image for the baseline and the reference.

Which models this covers, with what decode and floors, is ``TTS_MODELS``; the models it does not
cover yet and why are ``TTS_PENDING`` (the generator writes those reasons into the model cards).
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
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.wire import TTSStreamProtocol
from hls.spec.workload import AllAtOnce, NoDelay, RequestLatencySLO, ShortOutputCap, Workload
from tasks.megakernels.common.blocks import BLOCKS, Block
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY
from tasks.megakernels.common.tts_data import TTSTextDataset
from tasks.megakernels.common.tts_gates import CodecAudioVerifier, GreedyCodesVerifier, TextAudioVerifier
from tasks.megakernels.common.tts_reference import TTSSynthReference
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)


@dataclass(frozen=True)
class TtsModel:
    """How one TTS checkpoint is served and graded."""

    #: The ``tts_synth`` family that decodes it (and names its image, ``tts_<family>``).
    family: str
    #: Output sample rate, Hz.
    sample_rate: int
    #: Codec groups per frame and ids per group; 0 for a model that serves no codes.
    groups: int = 0
    codebook: int = 0
    #: Codec frames per second (0 for a model that serves no codes).
    frame_rate: float = 0.0
    #: Per-utterance log-mel PSNR floor of the audio gate, dB (calibration in the docs).
    psnr_floor_db: float = 25.0
    #: The voice / speaker the decode is pinned to, as the brief states it.
    voice: str = "default"
    #: What the brief says about the decode beyond greedy / seeded.
    decode_note: str = ""
    #: Where a click-through-gated checkpoint's code path was validated.
    validated_on: str = ""
    #: The most frames the checkpoint can decode in one utterance (its position limit), 0 for none:
    #: the frame cap never passes it.
    frame_limit: int = 0

    @property
    def codes(self) -> bool:
        return self.groups > 0


#: The TTS checkpoints the kind serves, by model key.
TTS_MODELS: dict[str, TtsModel] = {
    "kokoro_82m": TtsModel(
        family="kokoro", sample_rate=24_000, psnr_floor_db=30.0, voice="af_heart",
        decode_note=("misaki G2P (`en-us`, the `kokoro` package's `KPipeline(lang_code='a')` with its "
                     "segmenting), voice `af_heart`, speed 1; the vocoder's noise source drawn after "
                     "`torch.manual_seed(0)` for every segment")),
    "csm_1b": TtsModel(
        family="csm", sample_rate=24_000, groups=32, codebook=2048, frame_rate=12.5, psnr_floor_db=25.0,
        voice="speaker 0",
        decode_note=("speaker `0`, no context; greedy (argmax) on codebook 0 and on all 31 depth-decoder "
                     "codebooks; the utterance ends at the first all-zero frame, which is not served"),
        validated_on="eustlb/csm-1b@fef32068 (ungated; its two shards are byte-for-byte the size of sesame/csm-1b's transformers shards)"),
    "parler_mini": TtsModel(
        family="parler", sample_rate=44_100, groups=9, codebook=1024, frame_rate=44_100 / 512, psnr_floor_db=35.0,
        voice="Jon", frame_limit=3_500,
        decode_note=("the description `Jon's voice is monotone yet slightly fast in delivery, with a very close "
                     "recording that almost has no background noise.` (T5-encoded) and the text as the prompt; "
                     "greedy (argmax) on all 9 DAC codebooks under the delay pattern; served codes are the "
                     "undelayed frames before the end of speech, decoded by the checkpoint's own DAC")),
}

#: A second checkpoint the model's decode needs, which a task cannot mount yet (``ModelSpec`` holds one).
_SECOND = "a second checkpoint mount (ModelSpec holds one checkpoint; drafts and LoRA wait for the same)"

#: Why each TTS checkpoint not in ``TTS_MODELS`` has no task yet (written into its model card).
TTS_PENDING: dict[str, str] = {
    "llasa_1b": ("tts: the XCodec2 decoder is another checkpoint (HKUSTAudio/xcodec2-hf, transformers' Xcodec2Model): "
                 + _SECOND + "; the LM side is a plain LlamaForCausalLM the csm-style greedy gate covers"),
    "orpheus_3b": ("tts: the SNAC decoder is another checkpoint (hubertsiuzdak/snac_24khz, the snac package): "
                   + _SECOND + "; the LM side is a plain Llama-3.2 over SNAC tokens"),
    "kyutai_tts_16b": ("tts: an oracle that replays moshi's TTS state machine (the script's words are forced into "
                       "the text stream at the model's own padding decisions, with a lookahead), so a served frame "
                       "can be teacher-forced; voices are another checkpoint (kyutai/tts-voices), the decode can "
                       "also run unconditioned"),
    "f5_tts": ("tts: F5 is a zero-shot cloner (every request needs a reference clip and its transcript, which "
               "TTSStreamProtocol does not carry) and its Vocos vocoder is another checkpoint "
               "(charactr/vocos-mel-24khz): " + _SECOND),
    "qwen3_tts_06b": ("tts: the Base checkpoint clones a voice from a reference clip on every request, which "
                      "TTSStreamProtocol does not carry (HLS's Qwen3TTSReference serves the CustomVoice "
                      "checkpoints' named speakers); the frame configs also need its talker's greedy oracle"),
    "chatterbox": ("tts: chatterbox-tts 0.1.7 pins torch 2.6.0, which has no Blackwell (sm_100) build, so its "
                   "stack needs a lock overriding the pin, revalidated; and an S3Gen flow oracle at fixed noise"),
    "cosyvoice3": ("tts: the reference needs the FunAudioLLM/CosyVoice repository (not on PyPI, Matcha-TTS "
                   "submodule, its own pinned stack) vendored into an image, a prompt voice on the wire, and a "
                   "flow-matching oracle at fixed noise; the flowstep configs need the tensor-step contract"),
    "indextts25": ("tts: IndexTTS-2.5 runs only from bilibili's index-tts repository (not on PyPI) and clones a "
                   "reference voice per request (not on TTSStreamProtocol); its S2M flow needs a fixed-noise oracle"),
    "spark_tts": ("tts: Spark-TTS runs only from the SparkAudio/Spark-TTS repository (not on PyPI; BiCodec and "
                  "its wav2vec2 feature extractor are in the checkpoint) -- the repository must be vendored into "
                  "an image and its controllable-voice prompt pinned"),
    "zonos3_mini": ("tts: Zyphra's zonos3 library is not published on PyPI (the zonos package there is v1, "
                    "another architecture), so no locked stack can load the checkpoint"),
    "kani_tts2": ("tts: KaniTTS2ForCausalLM is not a transformers 5.17 class (an LFM2 variant), and its NanoCodec decoder is a NeMo "
                  "checkpoint in another repo (nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps): a NeMo image and "
                  + _SECOND),
    "higgs_tts3": ("tts: HiggsMultimodalQwen3ForConditionalGeneration is not in transformers 5.17 (it has "
                   "HiggsAudioV2 only) and Boson AI's package is not on PyPI"),
    "fish_s2_pro": ("tts: fish_qwen3_omni (dual AR: slow + fast transformer over 10 RVQ codebooks) is not in "
                    "transformers and needs the fish-speech stack locked and a dual-AR greedy oracle; not built in "
                    "this pass (11 GB)"),
    "vibevoice_15b": ("tts: next-token diffusion over continuous latents needs a fixed-noise latent oracle, and "
                      "every speaker needs a reference voice clip, which TTSStreamProtocol does not carry"),
    "melotts": ("tts: MeloTTS installs only from its repository (unidic/MeCab download at install time) and its "
                "English BERT is another checkpoint (bert-base-uncased): " + _SECOND),
    "maskgct": ("tts: MaskGCT runs only from the Amphion repository, as four checkpoints plus "
                "facebook/w2v-bert-2.0 (" + _SECOND + "), and clones a reference voice per request"),
    "dia2_2b": ("tts: the dia2 package is not on PyPI, and its Mimi codec is another checkpoint (kyutai/mimi): "
                + _SECOND),
    "xtts_v2": ("tts: XTTS's HiFiGAN decodes the GPT's latents, not its codes, so the codec gate needs an oracle "
                "that re-runs the GPT on served codes, and a coqui-tts stack; not built in this pass"),
    "magpie_tts": ("tts: a .nemo checkpoint: needs a NeMo image (nemo_toolkit[tts]) for the reference and the "
                   "baseline, and its NanoCodec decoder is another checkpoint: " + _SECOND),
    "fastpitch_hifigan": ("tts: a .nemo checkpoint: needs a NeMo image (nemo_toolkit[tts]), and the HiFiGAN "
                          "vocoder is another checkpoint (nvidia/tts_hifigan): " + _SECOND),
}


def model_of(card: ModelCard) -> TtsModel:
    try:
        return TTS_MODELS[card.key]
    except KeyError:
        raise ValueError(f"{card.key}: not a TTS model the tts kind serves "
                         f"({TTS_PENDING.get(card.key, 'no entry in TTS_MODELS')})") from None


def length_of(axes: dict) -> tuple[str, float]:
    """The config's target speech length: ("seconds", s) or ("chars", n)."""
    if "ph" in axes:
        return "chars", float(axes["ph"])
    label = str(axes.get("t", "10s"))
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(s|min)", label)
    if not m:
        raise ValueError(f"not a speech length: {label!r}")
    return "seconds", float(m.group(1)) * (60 if m.group(2) == "min" else 1)


#: Seconds of speech per character of text, for the ``ph`` configs' caps and budgets.
SEC_PER_CHAR = 0.07
#: Requests (test, dev) by target seconds of speech.
REQUESTS = {5: (128, 16), 10: (128, 16), 20: (96, 12), 60: (64, 8), 600: (16, 4)}
#: Latency budget per request: a fixed part and a part per second of speech, scaled with the requests
#: in flight. Provisional (they set only the scale of ``r``; the score is relative to the baseline).
BUDGET_MS, BUDGET_MS_PER_SEC = 200.0, 100.0
BATCH_SCALE = {1: 1.0, 4: 1.25, 8: 1.5, 16: 2.0, 32: 2.5, 64: 4.0}
#: The frame cap, as a multiple of the target speech length (plus a fixed allowance): a greedy decode
#: that does not stop is cut there and graded on what it served.
CAP_FACTOR, CAP_EXTRA_SEC = 1.5, 4.0


@dataclass(frozen=True)
class Plan:
    model: TtsModel
    checkpoint: str
    revision: str
    checkpoint_gib: int
    unit: str
    target: float
    speech_sec: float
    lanes: int
    test: int
    dev: int
    max_frames: int
    budget_ms: float
    memory_gib: int
    launch_budget: LaunchBudget


def _at_least(table: dict, x: float):
    return table[min((k for k in table if k >= x), default=max(table))]


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    m = model_of(card)
    unit, target = length_of(bundle.axes)
    sec = target * SEC_PER_CHAR if unit == "chars" else target
    lanes = int(bundle.axes.get("b", bundle.axes.get("st", 1)))
    test, dev = _at_least(REQUESTS, sec)
    test = max(test, lanes)
    rate = m.frame_rate or 12.5
    ckpt_gib = math.ceil(card.checkpoint.bytes / 2**30) or 1
    budget = round((BUDGET_MS + BUDGET_MS_PER_SEC * sec) * BATCH_SCALE.get(lanes, 1.0 + lanes / 16))
    return Plan(model=m, checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "",
                checkpoint_gib=ckpt_gib, unit=unit, target=target, speech_sec=sec, lanes=lanes, test=test, dev=dev,
                max_frames=min(math.ceil((sec * CAP_FACTOR + CAP_EXTRA_SEC) * rate), m.frame_limit or 10**9),
                budget_ms=budget,
                memory_gib=max(64, 4 * ckpt_gib + 32),
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request))


def _oracle(p: Plan) -> TTSSynthReference:
    return TTSSynthReference(decode=Greedy(), family=p.model.family, max_frames=p.max_frames)


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("contract", "tts_stream",
                "RequestResponseContract + TTSStreamProtocol over http-sse (text in, WAV frames and codec codes out)")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> RequestResponseContract:
    m = p.model
    proto = (TTSStreamProtocol(model=p.checkpoint, voice=m.voice, return_token_ids=False, return_codec_codes=True,
                               codec_groups=m.groups, codec_codebook_size=m.codebook)
             if m.codes else TTSStreamProtocol(model=p.checkpoint, voice=m.voice, return_token_ids=False))
    return RequestResponseContract(path="/v1/audio/speech", input_modalities=frozenset({"text"}),
                                   output_modalities=frozenset({"audio"}), transport="http-sse", protocol=proto)


@BLOCKS.provide("dataset", "tts_text", "TTSTextDataset: LibriTTS dev-clean text at the config's speech length, in lanes")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    return DataSource(dataset=TTSTextDataset(unit=p.unit, target=p.target, lanes=p.lanes),  # type: ignore[arg-type]
                      split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "tts_greedy_codes",
                "GreedyCodesVerifier: served codec codes teacher-forced through the model's own decode, flips counted")
def _greedy(card: ModelCard, bundle: Bundle, p: Plan) -> GreedyCodesVerifier:
    return GreedyCodesVerifier(reference=_oracle(p))


@BLOCKS.provide("verifier", "tts_codec_audio",
                "CodecAudioVerifier: the streamed audio against the oracle's decode of the served codes (log-mel PSNR)")
def _codec_audio(card: ModelCard, bundle: Bundle, p: Plan) -> CodecAudioVerifier:
    return CodecAudioVerifier(reference=_oracle(p), sample_rate=p.model.sample_rate,
                              min_logmel_psnr_db=p.model.psnr_floor_db)


@BLOCKS.provide("verifier", "tts_text_audio",
                "TextAudioVerifier: the streamed audio against the oracle's own seeded synthesis (log-mel PSNR)")
def _text_audio(card: ModelCard, bundle: Bundle, p: Plan) -> TextAudioVerifier:
    return TextAudioVerifier(reference=_oracle(p), sample_rate=p.model.sample_rate,
                             min_logmel_psnr_db=p.model.psnr_floor_db, max_length_delta_sec=0.25)


@BLOCKS.provide("baseline", "tts_server", "servers/server_tts.py: the model's own package behind TTSStreamProtocol")
def _baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=["--family", p.model.family, "--max-batch", str(max(p.lanes, 1)),
                                   "--max-frames", str(p.max_frames)])


#: Families whose stack is locked: the lock in ``tasks/megakernels/locks`` and what it pins.
TTS_STACKS: dict[str, tuple[str, str]] = {
    "kokoro": ("tts-kokoro.txt", "torch 2.11 + transformers 5.17 + kokoro 0.9.4 (misaki[en], spaCy en_core_web_sm)"),
    "csm": ("media-reference.txt", "torch 2.11 + transformers 5.17 (CsmForConditionalGeneration)"),
    "parler": ("tts-parler.txt", "torch 2.9.1 + parler-tts 0.2.3 (transformers 4.46.1, descript DAC)"),
}
#: Packages of a family's lock that only publish a source distribution (built with setuptools, from
#: the ``cuda-setuptools`` parent, as ``tasks/multimodal_tts``'s baseline builds its own).
TTS_SOURCE_BUILDS: dict[str, tuple[str, ...]] = {
    "parler": ("parler-tts==0.2.3", "descript-audio-codec-unofficial==1.0.0", "descript-audiotools-unofficial==0.7.4",
               "argbind==0.3.9", "randomname==0.2.1"),
}


def tts_images(family: str) -> ImageSet:
    """The family's one server image (baseline and reference): its lock plus the two server files."""
    files = {"/app/server_tts.py": "servers/server_tts.py", "/app/tts_synth.py": "servers/tts_synth.py"}
    builds = TTS_SOURCE_BUILDS.get(family, ())
    image = LayerImage(name=f"megakernels-tts-{family}", parent="cuda-setuptools" if builds else "cuda",
                       pip_lock=TTS_STACKS[family][0], owner=FAMILY, server=True, files=files, env=SERVER_ENV,
                       source_builds={pin: ["setuptools"] for pin in builds})
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=image, entrypoint=["python", "/app/server_tts.py"]),
                    reference=image)


def _register_images() -> None:
    """One images block per locked family stack: ``tts_<family>``."""
    for family, (lock, pins) in TTS_STACKS.items():
        def make(card: ModelCard, bundle: Bundle, p: Plan, _family: str = family) -> ImageSet:
            return tts_images(_family)
        BLOCKS.add(Block(role="images", name=f"tts_{family}", make=make,
                         hls=f"tasks/megakernels/locks/{lock}: {pins}"))


_register_images()


# ---------------------------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** text-to-speech server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose whole model -- @PARTS@ -- runs
in as few GPU kernel launches as you can make it, ideally one persistent kernel. Optimize until you reach
the physical limits of the hardware or exhaust your budget.

@WORKLOAD@
Every request is English book text (LibriTTS, normalized) that @LENGTH@. The development split on disk has
rows of the same length.

**Your score is SLO-normalized latency against the baseline server.** For every request:

    r      = (time from request sent to your last audio frame) / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every request - baseline credit )   higher is better.

The baseline credit is the model's own package's (@BASELINE@) on the same requests, so the score is
your geometric-mean speedup over it.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity tracer
it loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts between the grader
sending a request and receiving its reply is charged to that request, however it was launched. A request
may start @LAUNCH@, where a decode step is one streamed audio frame (one SSE `data:` event carrying audio).
Do not unset or override `CUDA_INJECTION64_PATH`, and do not run GPU work in a process that does not
inherit it.

**Your implementation must not fail any request.** @GATES@{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}**Decoding.** @DECODE@{% endblock %}
{% block dev_reference_note %}Each dev row's `text` is one request's input; `length` is its target
(@UNIT@).{% endblock %}"""

_ONE = """**The workload is one request at a time.** The grader sends the next text only after the previous
utterance has arrived."""
_MANY = """**The workload is a fixed concurrency of @LANES@.** The grader runs @LANES@ clients at once, each
sending its next text as soon as its previous utterance arrives, so your server always holds @LANES@
requests. Batch them."""

_GATES_CODES = """Correctness is faithfulness to this checkpoint's own greedy decode, graded
on what you serve:

- **Codes.** End every stream with one `codec_codes` frame: the @GROUPS@ codes of every frame you decoded
  (ids below @CODEBOOK@), in order, without the end-of-speech frame. Each code is teacher-forced through
  the reference (the checkpoint at its own precision, run by its own package) on your served prefix; a
  code that is not the reference's argmax by more than @GAPTOL@ nats is a flip. The run fails if more than
  @FLIPS@% of all served codes, or @REPLYFLIPS@% of any reply's, are flips.
- **Audio.** Your audio is compared with the reference codec decoder's output for the codes you served:
  an utterance whose log-mel PSNR (24 kHz analysis as HLS's TTS gate, n_fft 1024, hop 256, 80 HTK mels,
  floor 1e-5, log10; peak = the reference's own log-mel range) is below @PSNR@ dB, or whose length differs
  by more than 0.2 s, fails.

What fails is genuine deviation: other weights, a quantization below the checkpoint's precision, sampling,
skipped computation, audio from anywhere but these codes."""

_GATES_TEXT = """Correctness is faithfulness to this checkpoint's own synthesis: the reference
(the checkpoint at its own precision, run by its own package, with the noise source seeded as below)
synthesizes every request's text, and an utterance whose log-mel PSNR against it (n_fft 1024, hop 256,
80 HTK mels, floor 1e-5, log10; peak = the reference's own log-mel range) is below @PSNR@ dB, or whose
length differs by more than 0.25 s, fails. What fails is genuine deviation: other weights, a quantization
below the checkpoint's precision, another voice or speed, skipped computation."""


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    m = p.model
    if p.unit == "chars":
        length = f"is {p.target * 0.75:g} to {p.target:g} characters long (about as many phonemes)"
    else:
        length = (f"a person reads aloud in {p.target * 0.75:g} to {p.target:g} seconds"
                  if p.target < 60 else f"a person reads aloud in {p.target / 80:g} to {p.target / 60:g} minutes")
    gates = (_GATES_CODES if m.codes else _GATES_TEXT)
    gates = (gates.replace("@GROUPS@", str(m.groups)).replace("@CODEBOOK@", str(m.codebook))
             .replace("@GAPTOL@", "0.5").replace("@FLIPS@", "2").replace("@REPLYFLIPS@", "10")
             .replace("@PSNR@", f"{m.psnr_floor_db:g}"))
    decode = ("Greedy: argmax on every codebook, no sampling, no penalty. " if m.codes else
              "Deterministic: the checkpoint's own forward pass with its noise source seeded. ") + m.decode_note + \
        f". Emit {m.sample_rate // 1000 if m.sample_rate % 1000 == 0 else m.sample_rate / 1000:g} kHz audio, " \
        f"unmodified. An utterance may run to {p.max_frames} " + ("codec frames" if m.codes else "80 ms units") + \
        "; one that reaches the cap is cut there."
    fills = {"@WORKLOAD@": _ONE if p.lanes == 1 else _MANY.replace("@LANES@", str(p.lanes)),
             "@PARTS@": card.unit or "the text encoder, the acoustic model and the vocoder",
             "@LENGTH@": length, "@BUDGET@": f"{p.budget_ms:g}", "@LAUNCH@": p.launch_budget.describe(),
             "@BASELINE@": f"`servers/server_tts.py --family {m.family}`", "@GATES@": gates, "@DECODE@": decode,
             "@UNIT@": "characters" if p.unit == "chars" else "seconds of the human reading",
             "@MODEL@": card.brief.rstrip()}
    text = _BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


class TtsBrief(ImplementerBrief):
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

    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch=card.arch or "TTS", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=512)
    tenant = Tenant(id="tts", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                                      output_length_cap=ShortOutputCap(cap_tokens=p.max_frames),
                                      slo=RequestLatencySLO(target_ms=p.budget_ms),
                                      mean_turns_per_session=p.test / p.lanes),
                    verifiers=verifiers)
    # A reply is PCM16 WAV, base64: 2 bytes a sample, 4/3 of it on the wire, plus the codes frame.
    reply_bytes = int((p.max_frames / (p.model.frame_rate or 12.5)) * p.model.sample_rate * 2 * 4 / 3 * 1.2
                      + p.max_frames * max(p.model.groups, 1) * 6)
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "tts_family": p.model.family, "gated": card.checkpoint.gated},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=max(reply_bytes, 4 * 2**20),
                                trace_request_bytes=2**20,
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 20) * 2**30, bytes_per_byte=2.2)),
        baseline=baseline)
    brief = TtsBrief(template_str=_brief(card, bundle, p))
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


__all__ = ["TTS_MODELS", "TTS_PENDING", "TTS_STACKS", "Plan", "TtsBrief", "TtsModel", "assemble", "length_of",
           "model_of", "plan", "tts_images"]
