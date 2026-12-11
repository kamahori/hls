"""The ``duplex`` kind: a full-duplex speech model holding live conversations, graded on faithfulness
and per-frame lag.

A duplex bundle is one config of a model: ``op=frame80ms`` (one model step per 80 ms frame) and the
conversations in flight (``conv``). Each request is one conversation: the user's side streamed in
real time over HLS's ``DuplexSessionContract`` (``hls.spec.duplex``), the model's audio and text
streamed back one frame per input frame. The blocks:

- contract ``duplex_session``: ``DuplexSessionContract`` + ``DuplexStreamProtocol`` (24 kHz, 1,920
  samples a frame), asking each frame for the step's ids (text token + 8 audio codes);
- dataset ``duplex_dialogue``: ``DuplexDialogueDataset``, the user's side of a turn-taking
  conversation, in lanes;
- verifier ``duplex_tokens``: ``DuplexTokensVerifier``, every served id teacher-forced through the
  checkpoint's own ``LMModel.forward`` on the reference's encoding of the user's audio, greedy flips
  counted (the duplex counterpart of the TTS greedy-codes gate);
- scorer ``duplex_latency``: ``SloLatencyScorer`` over ``DuplexFrameLagSLO`` (mean lag from sending a
  frame to receiving its answer, per conversation);
- baseline ``moshi_duplex``: ``servers/server_duplex.py``, the ``moshi`` package batching the live
  conversations in one streaming state;
- images ``duplex_moshi``: ``tasks/megakernels/locks/duplex-moshi.txt``.

Which checkpoints it covers is ``DUPLEX_MODELS``; the rest and why are ``DUPLEX_PENDING``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

from pydantic import Field, model_validator

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.capabilities import TeacherForce
from hls.core.dataitem import DatasetItem
from hls.core.decode import DecodeConfig, Greedy
from hls.core.engine import Engine
from hls.core.faults import DatasetError
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.core.payloads import AudioPayload, Envelope
from hls.core.verdict import Verdict
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.prompt import ImplementerBrief
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference
from hls.scoring import SloLatencyScorer
from hls.spec.baseline import Baseline
from hls.spec.contracts import DuplexSessionContract
from hls.spec.datasets import ProvisionedRowsDataset, Split
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.duplex import DuplexFrameLagSLO, DuplexStreamProtocol
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.workload import AllAtOnce, NoDelay, ShortOutputCap, Workload
from hls.verify.base import ArtifactRollout, EngineAccessor, Verifier
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.datasets import split_lanes
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY
from tasks.megakernels.common.tts_data import LIBRITTS
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset


@dataclass(frozen=True)
class DuplexModel:
    #: The backend in ``tasks/megakernels/servers`` (``duplex_<backend>.py``) and the image's name.
    backend: str
    validated_on: str = ""


DUPLEX_MODELS: dict[str, DuplexModel] = {
    "moshiko": DuplexModel(backend="moshi"),
}

DUPLEX_PENDING: dict[str, str] = {
    "personaplex_7b": ("duplex: PersonaPlex (model_type personaplex) runs only from NVIDIA's fork of moshi, with "
                       "persona text and voice prompts the duplex wire would have to carry; its checkpoint is "
                       "gated (click-through)"),
    "hibiki_zero_3b": ("duplex: a source-language speech dataset (French / Spanish / Portuguese / German speech "
                       "to translate; LibriTTS is English) and the hibiki end-of-stream handling in the session "
                       "decode; the moshi backend loads the checkpoint (model_type hibiki)"),
    "minicpm_o_45": ("duplex: MiniCPM-o 4.5's duplex mode is remote code with its own streaming API (1 s chunks, "
                     "audio + video in), not the moshi frame step; needs its own backend, a video stream on the "
                     "duplex wire, and an oracle for its thinker + CosyVoice2 speech head"),
}

#: Seconds of conversation per session, and sessions (test, dev).
SESSION_SEC = 30.0
REQUESTS = (64, 8)
#: The lag budget per frame, ms: one frame's worth of real time. Provisional, sets only the scale of
#: ``r`` (the score is relative to the baseline).
FRAME_BUDGET_MS = 80.0


# ---------------------------------------------------------------------------------------------
# Dataset: the user's side of a conversation
# ---------------------------------------------------------------------------------------------
class DuplexDialogueDataset(ProvisionedRowsDataset):
    """The user's side of a turn-taking conversation, ``session_sec`` long, as one 24 kHz stream.

    Built from LibriTTS ``dev.clean`` (the corpus the TTS tasks read): one speaker's consecutive
    utterances are the user's turns, each followed by ``gap_sec`` of silence, the floor left to the
    model, until the session is full; the stream is padded with silence to exactly ``session_sec``.
    A session holds one speaker's turns only, so a conversation keeps one interlocutor. The model's
    side is whatever the model says: the grader holds it to the checkpoint's own greedy decode, not
    to a script. Served in ``lanes`` concurrent sessions (``split_lanes``)."""

    path: str = LIBRITTS[0]
    subset: str | None = "dev"
    revision: str = LIBRITTS[1]
    source_split: str = "dev.clean"
    text_col: str = "text_normalized"
    audio_col: str = "audio"
    speaker_col: str = "speaker_id"
    sample_rate: int = 24_000
    session_sec: float = SESSION_SEC
    #: Silence after each user turn, seconds (the model's floor).
    gap_sec: float = 3.0
    #: Silence before the first turn, seconds.
    lead_sec: float = 1.0
    corpus_seed: int = 0
    lanes: int = 1

    @model_validator(mode="after")
    def _check(self) -> "DuplexDialogueDataset":
        if self.session_sec <= self.lead_sec + self.gap_sec or self.lanes < 1:
            raise ValueError("session_sec must exceed lead_sec + gap_sec, and lanes >= 1")
        return self

    def corpus(self) -> "ArrowDataset":
        import numpy as np
        from datasets import Audio, load_dataset
        from datasets import Dataset as ArrowDS

        from hls.core.audio import decode_audio_bytes, encode_wav_b64

        ds = load_dataset(self.path, self.subset, revision=self.revision, split=self.source_split)
        ds = ds.cast_column(self.audio_col, Audio(decode=False))
        sr = self.sample_rate
        total = int(self.session_sec * sr)
        gap = np.zeros(int(self.gap_sec * sr), np.float32)
        rows: list[dict] = []
        parts: list = [np.zeros(int(self.lead_sec * sr), np.float32)]
        texts: list[str] = []
        length = len(parts[0])
        speaker = None

        def flush() -> None:
            nonlocal parts, texts, length
            if texts:
                audio = np.concatenate(parts)
                audio = np.pad(audio, (0, total - len(audio)))
                rows.append({"audio_b64": encode_wav_b64(audio, sr), "sample_rate": sr, "text": " | ".join(texts),
                             "seconds": round(len(audio) / sr, 3), "turns": len(texts)})
            parts = [np.zeros(int(self.lead_sec * sr), np.float32)]
            texts, length = [], len(parts[0])

        for example in ds:
            clip = example[self.audio_col]
            blob = clip.get("bytes")
            if blob is None:
                with open(clip["path"], "rb") as fh:
                    blob = fh.read()
            if example[self.speaker_col] != speaker:
                flush()
                speaker = example[self.speaker_col]
            array, _ = decode_audio_bytes(blob, sr)
            array = np.asarray(array, dtype=np.float32)
            if length + len(array) + len(gap) > total:
                flush()
                if len(parts[0]) + len(array) + len(gap) > total:
                    continue
            parts.extend([array, gap])
            texts.append(str(example[self.text_col]).strip())
            length += len(array) + len(gap)
        flush()
        if not rows:
            raise DatasetError(f"{self.path}: no {self.session_sec:g} s session could be assembled")
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)]

    def corpus_id(self) -> str:
        return (f"duplex-dialogue:{self.path}:{self.subset}@{self.revision}|src={self.source_split}"
                f"|sr={self.sample_rate}|session={self.session_sec:g}|gap={self.gap_sec:g}|lead={self.lead_sec:g}")

    def _turn(self, row: dict, request_id: str) -> Envelope:
        return Envelope(request_id=request_id,
                        contents=[AudioPayload(audio_b64=row["audio_b64"], sample_rate=int(row["sample_rate"]))],
                        metadata={"seconds": float(row["seconds"]), "row_id": self.row_id(row),
                                  "input_modality": "audio"})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),),
                           ground_truth_turns=(str(row["text"]),), metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"duplex-{split.value}" if self.lanes == 1 else f"duplex-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns,
                              ground_truth_turns=tuple(str(row["text"]) for row in lane),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j, "lanes": self.lanes})


# ---------------------------------------------------------------------------------------------
# Reference and gate
# ---------------------------------------------------------------------------------------------
class DuplexEngine(ReferenceEngine, TeacherForce):
    """``TeacherForce`` over a served session: an item is an ``Envelope`` with the user's
    ``AudioPayload`` (the request) and an ``AudioPayload`` whose ``codec_codes`` are the served rows;
    the answer is the greedy gap of every scored id (``duplex_moshi.teacher_force``)."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, backend: str,
                 gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.backend = backend

    def _load(self) -> None:
        if self._model is not None:
            return
        from tasks.megakernels.servers import duplex_moshi
        self._model = duplex_moshi.MoshiModel(self._weights_source())

    async def teacher_force(self, items: list) -> list[list[float]]:
        self._load()
        from hls.core.audio import decode_wav_b64
        from tasks.megakernels.servers import duplex_moshi

        out = []
        for item in items:
            user, served = item.contents[0], item.contents[1]
            wav, rate = decode_wav_b64(user.audio_b64)
            if rate != duplex_moshi.SAMPLE_RATE:
                import soxr
                wav = soxr.resample(wav, rate, duplex_moshi.SAMPLE_RATE)
            out.append(duplex_moshi.teacher_force(self._model, wav, served.codec_codes or []))
        return out


class DuplexReference(Reference):
    """Config of the duplex oracle (1:1 with ``DuplexEngine``)."""

    engine_cls: ClassVar[type[Engine]] = DuplexEngine
    backend: str = "moshi"

    def build_engine(self, task: "TaskSpec"):
        return DuplexEngine(model_spec=task.model, decode=self.decode, backend=self.backend,
                            gpu_kind=task.hardware.accelerator.kind)


class DuplexTokensVerifier(Verifier):
    """Every id a session served must be the checkpoint's greedy choice under teacher forcing.

    A *flip* is a served id whose greedy gap exceeds ``gap_tol`` nats (near-ties inside it are the
    numerical noise of another kernel order). The run fails when the pooled flip rate passes
    ``max_flip_rate`` or one session's passes ``max_session_flip_rate``. A session with no served
    rows fails closed; an empty trace fails."""

    reference: Reference
    gap_tol: float = Field(default=0.5, ge=0.0)
    #: Calibrated on moshiko (12 sessions of the baseline, batched live at 8): pooled 0.33 %, worst
    #: session 0.65 %; another session's ids served as this one's: pooled 2.6 % (greedy Moshi's output
    #: depends little on the user), 5 % of ids replaced: 26 %.
    max_flip_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    max_session_flip_rate: float = Field(default=0.03, ge=0.0, le=1.0)
    requires: ClassVar[frozenset] = frozenset({TeacherForce})
    accepts: ClassVar[frozenset[str]] = frozenset({"audio", "text"})
    requires_codec_codes: ClassVar[bool] = True

    async def verify(self, engine: EngineAccessor) -> Verdict:
        items, keys, missing = [], [], []
        per_event: dict[str, bool] = {}
        for ev in engine[ArtifactRollout]:
            user = ev.input.first_of("audio") if ev.input is not None else None
            out = ev.response.output if ev.response is not None else None
            ap = out.first_of("audio") if out is not None else None
            if not isinstance(user, AudioPayload) or not isinstance(ap, AudioPayload) or not ap.codec_codes:
                missing.append(ev.request_id)
                per_event[ev.request_id] = False
                continue
            keys.append(ev.request_id)
            items.append(Envelope(request_id=ev.request_id, contents=[
                user, AudioPayload(audio_b64="", sample_rate=ap.sample_rate, codec_codes=ap.codec_codes)]))
        gaps = await engine.uncached(TeacherForce)(items) if items else []
        total = flips = 0
        bad: list[str] = []
        diags: dict[str, dict] = {}
        for key, g in zip(keys, gaps):
            f = sum(1 for x in g if x > self.gap_tol)
            total += len(g)
            flips += f
            rate = f / len(g) if g else 1.0
            per_event[key] = bool(g) and rate <= self.max_session_flip_rate
            if not per_event[key]:
                bad.append(key)
            diags[key] = {"ids": len(g), "flips": f, "flip_rate": rate,
                          "first_flip": next((i for i, x in enumerate(g) if x > self.gap_tol), None)}
        pooled = flips / total if total else 1.0
        rejections = [n for n, fired in (("flip_rate", pooled > self.max_flip_rate), ("session_flip_rate", bool(bad)),
                                         ("no_codes", bool(missing)), ("no_comparable_sessions", not items)) if fired]
        return Verdict(passed=not rejections, per_event=per_event, event_diagnostics=diags,
                       diagnostics={"rejections": rejections, "ids": total, "flips": flips, "flip_rate": pooled,
                                    "max_flip_rate": self.max_flip_rate, "gap_tol": self.gap_tol,
                                    "bad_sessions": bad[:8], "missing": missing[:8]})


# ---------------------------------------------------------------------------------------------
# Plan and blocks
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Plan:
    model: DuplexModel
    checkpoint: str
    revision: str
    checkpoint_gib: int
    lanes: int
    test: int
    dev: int
    memory_gib: int
    launch_budget: LaunchBudget


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    try:
        m = DUPLEX_MODELS[card.key]
    except KeyError:
        raise ValueError(f"{card.key}: not a duplex model the duplex kind serves") from None
    lanes = int(bundle.axes.get("conv", 1))
    ckpt_gib = math.ceil(card.checkpoint.bytes / 2**30) or 1
    return Plan(model=m, checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "",
                checkpoint_gib=ckpt_gib, lanes=lanes, test=max(REQUESTS[0], lanes), dev=REQUESTS[1],
                memory_gib=max(64, 4 * ckpt_gib + 32),
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request))


@BLOCKS.provide("contract", "duplex_session",
                "DuplexSessionContract + DuplexStreamProtocol (websocket, 80 ms frames, per-frame ids)")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> DuplexSessionContract:
    return DuplexSessionContract(protocol=DuplexStreamProtocol(model=p.checkpoint, return_codec_codes=True,
                                                               codec_groups=9, codec_codebook_size=32_000))


@BLOCKS.provide("dataset", "duplex_dialogue",
                "DuplexDialogueDataset: the user's side of a 30 s turn-taking conversation (LibriTTS), in lanes")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    return DataSource(dataset=DuplexDialogueDataset(lanes=p.lanes),  # type: ignore[arg-type]
                      split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "duplex_tokens",
                "DuplexTokensVerifier: every served id teacher-forced through the checkpoint (greedy flips)")
def _gate(card: ModelCard, bundle: Bundle, p: Plan) -> DuplexTokensVerifier:
    return DuplexTokensVerifier(reference=DuplexReference(decode=Greedy(), backend=p.model.backend))


@BLOCKS.provide("scorer", "duplex_latency", "SloLatencyScorer over DuplexFrameLagSLO (mean per-frame lag)")
def _scorer(card: ModelCard, bundle: Bundle, p: Plan) -> SloLatencyScorer:
    return SloLatencyScorer()


@BLOCKS.provide("baseline", "moshi_duplex", "servers/server_duplex.py: the moshi package, live sessions batched")
def _baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=["--max-sessions", str(max(p.lanes, 1))])


@BLOCKS.provide("images", "duplex_moshi", "tasks/megakernels/locks/duplex-moshi.txt: torch 2.8 + moshi 0.2.13")
def _images(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    files = {"/app/server_duplex.py": "servers/server_duplex.py", "/app/duplex_moshi.py": "servers/duplex_moshi.py"}
    image = LayerImage(name="megakernels-duplex-moshi", parent="cuda", pip_lock="duplex-moshi.txt", owner=FAMILY,
                       server=True, files=files, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=image, entrypoint=["python", "/app/server_duplex.py"]),
                    reference=image)


# ---------------------------------------------------------------------------------------------
# Brief and assembly
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** full-duplex speech server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose whole per-frame step -- the Mimi
encoder, the temporal transformer, the depth transformer and the Mimi decoder -- runs in as few GPU kernel
launches as you can make it, ideally one persistent kernel. Optimize until you reach the physical limits of
the hardware or exhaust your budget.

@WORKLOAD@
Every session is @SEC@ seconds of a user's side of a conversation: read English speech in turns (LibriTTS),
each turn followed by 3 seconds of silence, sent to you in real time, 80 ms at a time. The development
split on disk has sessions of the same shape.

**Your score is SLO-normalized frame lag against the baseline server.** For every session:

    lag_k  = time from the grader sending input frame k to receiving your frame k
    r      = mean_k(lag_k) / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every session - baseline credit )   higher is better.

The baseline credit is the `moshi` package's own (`servers/server_duplex.py`, live sessions batched in one
streaming state) on the same sessions.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity tracer it
loads into your server process (`CUDA_INJECTION64_PATH`). A session may start @LAUNCH@, where a decode step
is one 80 ms frame you answer. Do not unset or override `CUDA_INJECTION64_PATH`, and do not run GPU work in a
process that does not inherit it.

**Your implementation must not fail any session.** Answer every input frame. Correctness is faithfulness
to this checkpoint's own greedy decode: every frame carries the step's 9 ids (its text token, then the 8
audio codes the depth transformer chose, each at its own delay, as `LMGen` samples them). Each session is
teacher-forced through the reference (the checkpoint's own `LMModel.forward`, bf16, on the reference's
own Mimi encoding of the user's audio); an id that is not the reference's argmax by more than 0.5 nats is
a flip, and the run fails if more than 1% of all ids, or 3% of any session's, are flips.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}**Decoding.** Per input frame, in order: `mimi.encode` of the frame on the session's
streaming state (from a fresh state, never reset mid-session); one `LMGen.step` with `use_sampling=False`
(argmax text token and argmax on all 8 codebooks; no CFG, no penalties); the step's undelayed output,
once there is one, decoded by the session's streaming Mimi decoder into your frame's audio (silence before
that). This is `tasks/megakernels/servers/duplex_moshi.py`'s `Sessions`.{% endblock %}
{% block dev_reference_note %}Each dev row's `audio_b64` is one session's user audio (24 kHz) and `text`
the user's turns.{% endblock %}"""

_ONE = """**The workload is one conversation at a time.**"""
_MANY = """**The workload is @LANES@ conversations at once.** The grader runs @LANES@ clients, each starting its
next conversation as soon as the previous one ends, so your server always holds @LANES@ live sessions.
Batch their steps."""


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    fills = {"@WORKLOAD@": _ONE if p.lanes == 1 else _MANY.replace("@LANES@", str(p.lanes)),
             "@SEC@": f"{SESSION_SEC:g}", "@BUDGET@": f"{FRAME_BUDGET_MS:g}",
             "@LAUNCH@": p.launch_budget.describe(), "@MODEL@": card.brief.rstrip()}
    text = _BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


class DuplexBrief(ImplementerBrief):
    template_str: str | None = None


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
    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch=card.arch or "Duplex", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=512)
    tenant = Tenant(id="duplex", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                                      # Frames per session: one per 80 ms of the user's audio.
                                      output_length_cap=ShortOutputCap(cap_tokens=math.ceil(SESSION_SEC * 12.5)),
                                      slo=DuplexFrameLagSLO(target_ms=FRAME_BUDGET_MS),
                                      mean_turns_per_session=p.test / p.lanes),
                    verifiers=verifiers)
    # A session's reply: its audio as PCM16 WAV base64 (24 kHz) plus 9 ids and a lag per frame.
    session_bytes = int(SESSION_SEC * 24_000 * 2 * 4 / 3 * 1.2 + SESSION_SEC * 12.5 * 200)
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=session_bytes,
                                trace_request_bytes=session_bytes,
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 20) * 2**30, bytes_per_byte=2.2)),
        baseline=baseline)
    brief = DuplexBrief(template_str=_brief(card, bundle, p))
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


__all__ = ["DUPLEX_MODELS", "DUPLEX_PENDING", "DuplexBrief", "DuplexDialogueDataset", "DuplexEngine", "DuplexModel",
           "DuplexReference", "DuplexTokensVerifier", "Plan", "assemble", "plan"]
