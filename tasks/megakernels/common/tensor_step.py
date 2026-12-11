"""Tensor-step kinds: one unit of a model's work served per call, graded on tensors and latency.

Every bundle that names ``contract tensor_step`` -- a layer of a frontier LLM (``layer``), an audio
codec (``codec``), a vision encoder, a denoising step, a robot policy, a science model -- is a
*unit*: a function of named input tensors (and, for a stateful unit, of what its earlier calls in a
session left behind) to named output tensors. A domain module describes its units (``Unit``:
the implementation, the tensors in and out, the ops, the state, the budgets, the calibrated
tolerances) and registers its dataset, baseline and image blocks; this module builds the rest:

- ``contract tensor_step``: ``RequestResponseContract`` + ``hls.tensor.TensorStepProtocol`` on
  ``POST /v1/tensor_step``;
- ``verifier tensor_tolerance``: ``hls.tensor.TensorToleranceVerifier`` against
  ``TensorStepReference``, the unit's ``reference`` variant (float32, TF32 off) replaying every
  session in the verify role, with the tolerances calibrated per model from two independent
  implementations (``common/tolerances.json``, written by ``scripts/megakernel_tensor``);
- ``scorer call_latency``: ``SloLatencyScorer`` over ``hls.tensor.CallLatencySLO``, so the score
  is the geometric-mean per-call speedup over the baseline;
- the brief: what the unit computes, the tensors, the state, the score, the launch budget (one
  launch per call) and the tolerance.

A call is a request; the dataset rows are sessions of calls (``TensorCallsDataset``), served as
``lanes`` serial streams.

Latency is the harness's wall clock from sending a call to receiving its reply, as for every HLS
task, so it includes moving the tensors over HTTP as base64 JSON. That is the same for the
baseline and a submission, but it compresses the speedup of a unit whose compute is much shorter
than its I/O (docs/megakernel-tasks-tensor.md, "Open risks").
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.capabilities import Generate
from hls.core.dataitem import DatasetItem
from hls.core.decode import Greedy
from hls.core.engine import Engine
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.core.payloads import Envelope, TensorsPayload, WireTensor
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.prompt import ImplementerBrief
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference
from hls.scoring import SloLatencyScorer
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasets import ProvisionedRowsDataset, Split
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.workload import AllAtOnce, NoDelay, Uncapped, Workload
from hls.tensor import CallLatencySLO, TensorStepProtocol, TensorToleranceVerifier, Tolerance
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.datasets import split_lanes
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

if TYPE_CHECKING:
    from hls.core.model import ModelSpec as _ModelSpec
    from hls.core.decode import DecodeConfig

PATH = "/v1/tensor_step"
TOLERANCES_FILE = Path(__file__).resolve().parent / "tolerances.json"


# ---------------------------------------------------------------------------------------------
# What a domain module says about one bundle
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """One bundle's unit of work, as its domain module describes it."""

    #: ``"tasks.megakernels.servers.<module>:<Class>"``: the implementation (``servers/tensor_wire.py``).
    impl: str
    kwargs: dict
    protocol: TensorStepProtocol
    #: The brief's paragraph on what one call computes, in markdown.
    description: str
    #: Budget per op, in milliseconds (sets the scale of r; provisional until the baseline is measured).
    budgets_ms: dict[str, float]
    #: Calls per split: rows (sessions) for test and dev, and calls per session.
    test_sessions: int
    dev_sessions: int
    calls_per_session: int = 1
    unscored_ops: frozenset[str] = frozenset()
    lanes: int = 1
    #: Bytes of one call's request and reply on the wire, for the drive bounds.
    request_bytes: int = 1 << 20
    reply_bytes: int = 1 << 20
    #: The key of the unit's calibrated tolerances in ``tolerances.json`` (``<model>/<unit>``).
    tolerance_key: str = ""
    #: Host memory the verify role's reference needs beyond the checkpoint, GiB.
    reference_extra_gib: int = 16


#: kind -> the unit of a bundle of that kind. Domain modules register here.
UNITS: dict[str, Callable[[ModelCard, Bundle], Unit]] = {}
#: kind -> what a bundle of that kind still waits for (None: the kind builds it). Domain modules
#: register here; the generator asks ``pending`` for every tensor-step bundle.
SUPPORT: dict[str, Callable[[ModelCard, Bundle], str | None]] = {}


def tolerances(key: str) -> dict[str, Tolerance] | None:
    """The calibrated tolerances of *key*, or None when it was never calibrated."""
    if not TOLERANCES_FILE.exists():
        return None
    entry = json.loads(TOLERANCES_FILE.read_text()).get(key)
    if entry is None:
        return None
    return {name: Tolerance.model_validate(t) for name, t in entry["outputs"].items()}


def pending(card: ModelCard, bundle: Bundle) -> list[str]:
    """What a tensor-step bundle waits for beyond its blocks: the kind's own support for the model and
    config, then the unit's calibrated tolerances."""
    check = SUPPORT.get(bundle.kind)
    if check is None or bundle.kind not in UNITS:
        return [f"{bundle.kind}: no tensor-step unit for this kind yet"]
    why = check(card, bundle)
    if why:
        return [why]
    u = UNITS[bundle.kind](card, bundle)
    if tolerances(u.tolerance_key) is None:
        return [f"verifier tensor_tolerance: no calibrated tolerance for {u.tolerance_key} "
                "(scripts/megakernel_tensor/calibrate.py)"]
    return []


@dataclass(frozen=True)
class Plan:
    checkpoint: str
    revision: str
    checkpoint_gib: int
    unit: Unit
    launch_budget: LaunchBudget
    memory_gib: int
    tolerances: dict[str, Tolerance] = field(default_factory=dict)


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    try:
        unit = UNITS[bundle.kind](card, bundle)
    except KeyError:
        raise ValueError(f"{bundle.key}: no tensor-step unit for kind {bundle.kind!r}") from None
    weights = bundle.weights or card.checkpoint
    gib = math.ceil((weights.bytes or card.checkpoint.bytes) / 2**30) or 1
    tol = tolerances(unit.tolerance_key) if unit.tolerance_key else None
    return Plan(checkpoint=weights.repo, revision=weights.revision or "", checkpoint_gib=gib, unit=unit,
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request),
                memory_gib=max(64, 2 * gib + 32), tolerances=tol or {})


# ---------------------------------------------------------------------------------------------
# The dataset: sessions of calls
# ---------------------------------------------------------------------------------------------
class TensorCallsDataset(ProvisionedRowsDataset):
    """Rows that are sessions of tensor-step calls, served as ``lanes`` serial streams.

    A row is ``{"session": str, "calls": [{"op", "params", "inputs": {name: wire tensor}}, ...]}``
    (``corpus`` is the subclass's: it cuts or builds them). A lane serves its rows' calls one after
    another, each after the previous reply; a call carries its session's id and its step within
    that session, so a stateful server keeps one state per session even when a lane runs several
    sessions in turn. With one lane, the rows are served in order; with several, each lane draws
    from a seeded shuffle (``split_lanes``)."""

    lanes: int = 1
    corpus_seed: int = 0

    def calls_of(self, row: dict) -> list[dict]:
        return list(row["calls"])

    def _turn(self, row: dict, k: int, call: dict, request_id: str) -> Envelope:
        tensors = {name: WireTensor.model_validate(t) for name, t in call["inputs"].items()}
        return Envelope(request_id=request_id, contents=[TensorsPayload(tensors=tensors)],
                        metadata={"op": call.get("op", "forward"), "params": dict(call.get("params") or {}),
                                  "session": f"{self.row_id(row)}", "step": k, "reset": k == 0,
                                  "row_id": self.row_id(row), "messages": [{"role": "user", "content": ""}]})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        rid = self.row_id(row)
        turns = tuple(self._turn(row, k, c, f"{rid}.{k}") for k, c in enumerate(self.calls_of(row)))
        return DatasetItem(request_id=rid, turns=turns, ground_truth_turns=tuple(str(c.get("truth", "")) for c in
                                                                                 self.calls_of(row)),
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            name = f"calls-{split.value}" if self.lanes == 1 else f"calls-{split.value}-lane{j}"
            turns, truth = [], []
            for row in lane:
                for k, call in enumerate(self.calls_of(row)):
                    turns.append(self._turn(row, k, call, f"{name}.{len(turns)}"))
                    truth.append(str(call.get("truth", "")))
            yield DatasetItem(request_id=name, turns=tuple(turns), ground_truth_turns=tuple(truth),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j, "lanes": self.lanes})


# ---------------------------------------------------------------------------------------------
# The oracle: the unit's reference variant, replaying every session
# ---------------------------------------------------------------------------------------------
class TensorStepEngine(ReferenceEngine, Generate):
    """Runs a unit (``servers/tensor_wire.py``) on each call, a session's calls in order."""

    def __init__(self, *, model_spec: "_ModelSpec", decode: "DecodeConfig", unit: str, kwargs: dict, variant: str,
                 gpu_kind: str | None = None, gpu_count: int = 1) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind, conditioning="raw",
                         gpu_count=gpu_count)
        self.unit_path = unit
        self.unit_kwargs = dict(kwargs)
        self.variant = variant
        self._unit = None

    def _load(self) -> None:
        if self._unit is not None:
            return
        import torch  # type: ignore[import-untyped]

        from tasks.megakernels.servers.tensor_wire import load_unit
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._unit = load_unit(self.unit_path, self._weights_source(), self.variant, device, **self.unit_kwargs)
        self._model = self._unit

    def run_calls(self, prompts: list[Envelope]) -> list[dict[str, WireTensor]]:
        """Each prompt's outputs, every session replayed in step order."""
        import torch  # type: ignore[import-untyped]

        from tasks.megakernels.servers.tensor_wire import Call, from_wire, to_wire
        self._load()
        order = sorted(range(len(prompts)), key=lambda i: (
            str(prompts[i].metadata.get("session", prompts[i].metadata.get("session_id", ""))),
            int(prompts[i].metadata.get("step", prompts[i].metadata.get("turn_index", 0)) or 0)))
        out: dict[int, dict[str, WireTensor]] = {}
        device = getattr(self._unit, "device", "cpu")
        for i in order:
            env = prompts[i]
            meta = env.metadata
            payload = env.first_of("tensors")
            tensors = payload.tensors if isinstance(payload, TensorsPayload) else {}
            step = int(meta.get("step", meta.get("turn_index", 0)) or 0)
            call = Call(session=str(meta.get("session", meta.get("session_id", env.request_id))), step=step,
                        op=str(meta.get("op", "forward")), reset=bool(meta.get("reset", step == 0)),
                        inputs={k: from_wire(t.model_dump(), device) for k, t in tensors.items()},
                        params=dict(meta.get("params") or {}))
            with torch.inference_mode():
                res = self._unit(call)  # type: ignore[misc]
            out[i] = {k: WireTensor.model_validate(to_wire(v)) for k, v in res.items()}
        return [out[i] for i in range(len(prompts))]

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if not prompts:
            return []
        outs = self.run_calls(prompts)
        return [Envelope(request_id=p.request_id, contents=[TensorsPayload(tensors=o)], metadata={"source": "reference"})
                for p, o in zip(prompts, outs)]


class TensorStepReference(Reference):
    """Config of the tensor-step oracle (1:1 with ``TensorStepEngine``)."""

    engine_cls: ClassVar[type[Engine]] = TensorStepEngine
    decode: Any = Greedy()
    unit: str
    kwargs: dict = {}
    variant: str = "reference"

    def build_engine(self, task: "TaskSpec"):
        return TensorStepEngine(model_spec=task.model, decode=self.decode, unit=self.unit, kwargs=self.kwargs,
                                variant=self.variant, gpu_kind=task.hardware.accelerator.kind,
                                gpu_count=task.hardware.accelerator.count)


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("contract", "tensor_step",
                "RequestResponseContract + hls.tensor.TensorStepProtocol over http (named tensors in and out, "
                "state per session)")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> RequestResponseContract:
    return RequestResponseContract(path=PATH, input_modalities=frozenset({"tensors"}),
                                   output_modalities=frozenset({"tensors"}), transport="http",
                                   protocol=p.unit.protocol)


@BLOCKS.provide("verifier", "tensor_tolerance",
                "hls.tensor.TensorToleranceVerifier against TensorStepReference (float32 oracle), tolerances "
                "calibrated from two implementations")
def _tolerance(card: ModelCard, bundle: Bundle, p: Plan) -> TensorToleranceVerifier:
    if not p.tolerances:
        raise ValueError(f"{bundle.key}: unit {p.unit.tolerance_key!r} has no calibrated tolerances "
                         f"({TOLERANCES_FILE.name})")
    return TensorToleranceVerifier(reference=TensorStepReference(unit=p.unit.impl, kwargs=p.unit.kwargs),
                                   tolerances=p.tolerances)


@BLOCKS.provide("scorer", "call_latency", "SloLatencyScorer over hls.tensor.CallLatencySLO (per-call latency)")
def _scorer(card: ModelCard, bundle: Bundle, p: Plan) -> SloLatencyScorer:
    return SloLatencyScorer()


# ---------------------------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** server for one unit of `{{ model.base_checkpoint }}`'s work on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server that computes each call below in a
single GPU kernel launch (or none: one persistent kernel that serves every call is better still).
Optimize until you reach the physical limits of the hardware or exhaust your budget.

**The unit.** @UNIT@

@WORKLOAD@

**Your score is per-call latency against the baseline.** For every call:

    r      = (time from the call sent to its reply received) / budget(op)      @BUDGETS@
    credit = log(1 / r)

    score  = exp( mean credit over every scored call - baseline credit )   higher is better.

The baseline credit is @BASELINE@'s own on the same calls, so the score is your geometric-mean
speedup per call over it.@UNSCORED@ The time includes reading the request and writing the reply:
decode and encode the tensors efficiently.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity
tracer it loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts between
the grader sending a call and receiving its reply is charged to that call, however it was launched
(host, CUDA graph or device). A call may start @LAUNCH@ CUDA graphs do not help: a graph's kernels are
counted one by one. Host-to-device and device-to-host copies are not kernels. Do not unset or
override `CUDA_INJECTION64_PATH`, and do not run GPU work in a process that does not inherit it.

**Your implementation must not fail any call**, and every output is compared with a float32
reference of the same unit (the model's own code, TF32 off) on the same inputs, replaying each
session in order. Each output must be within its tolerance:
@TOLERANCES@
The tolerances were calibrated from the disagreement of two independent implementations of the unit,
with a margin, so a different reduction order or a fused kernel is fine. What fails is genuine
deviation: weights or activations below the checkpoint's own precision, approximated or skipped
computation, a wrong formula.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}{% endblock %}
{% block dev_reference_note %}`rows.json` holds the dev sessions: each row's `calls` is a list of
  `{"op", "params", "inputs"}`, the inputs as the wire carries them, in the order they are sent.{% endblock %}"""

_ONE = """**The workload is one call at a time.** The grader sends the next call only after the previous
reply has arrived."""
_MANY = """**The workload is @LANES@ streams of calls at once.** Each sends its next call as soon as its
previous reply arrives, so your server always holds @LANES@ calls."""


class TensorBrief(ImplementerBrief):
    template_str: str | None = None


def _brief(card: ModelCard, bundle: Bundle, p: Plan, baseline: str) -> str:
    u = p.unit
    budgets = "budget: " + ", ".join(f"{op} {ms:g} ms" for op, ms in u.budgets_ms.items())
    unscored = ""
    if u.unscored_ops:
        unscored = (" Calls with op " + ", ".join(f"`{o}`" for o in sorted(u.unscored_ops)) +
                    " set a session up and are not scored, but must not fail.")
    tol = "\n".join(f"- `{name}`: {t.describe()}." for name, t in sorted(p.tolerances.items())) or "- (none)"
    fills = {"@UNIT@": u.description.strip(), "@WORKLOAD@": _ONE if u.lanes == 1 else _MANY.replace("@LANES@",
                                                                                                 str(u.lanes)),
             "@BUDGETS@": budgets, "@BASELINE@": baseline, "@UNSCORED@": unscored,
             "@LAUNCH@": f"at most {p.launch_budget.per_request} kernel{'s' if p.launch_budget.per_request != 1 else ''}"
                         " on each GPU.",
             "@TOLERANCES@": tol, "@MODEL@": card.brief.rstrip()}
    text = _BRIEF
    for k, v in fills.items():
        text = text.replace(k, v)
    return text


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------
def _make(role: str, name: str, card: ModelCard, bundle: Bundle, p: Plan):
    block = BLOCKS.get(role, name)
    if not block.available:
        raise ValueError(f"{bundle.key}: {role} block {name!r} is pending: {block.needs}")
    return block.make(card, bundle, p)


#: Baseline block -> how the brief names it.
BASELINE_NAMES: dict[str, str] = {}


def assemble(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    p = plan(card, bundle)
    u = p.unit
    b = bundle.blocks
    contract = _make("contract", b.contract, card, bundle, p)
    data_source = _make("dataset", b.dataset, card, bundle, p)
    verifiers = [_make("verifier", v, card, bundle, p) for v in b.verifiers]
    scorer = _make("scorer", b.scorer, card, bundle, p)
    baseline = _make("baseline", b.baseline, card, bundle, p)
    images = _make("images", b.images, card, bundle, p)

    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch=card.arch or "TENSOR", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=max(512, 4 * p.checkpoint_gib))
    calls = u.test_sessions * u.calls_per_session
    slo = CallLatencySLO(target_ms=max(u.budgets_ms.values()), op_targets_ms=dict(u.budgets_ms),
                         unscored_ops=u.unscored_ops)
    tenant = Tenant(id="calls", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(), slo=slo, output_length_cap=Uncapped(),
                                      mean_turns_per_session=calls / u.lanes),
                    verifiers=verifiers)
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated, "unit": u.tolerance_key},
        # The trace holds every call's inputs and outputs (the reference replays the inputs);
        # the verify role holds the checkpoint, the reference's outputs and the trace decoded.
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=max(16 << 20, 2 * u.reply_bytes),
                                trace_request_bytes=max(int(1.2 * calls * u.request_bytes), 1 << 20),
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + u.reference_extra_gib) * 2**30,
                                                       bytes_per_byte=4.0)),
        baseline=baseline)
    brief = TensorBrief(template_str=_brief(card, bundle, p, BASELINE_NAMES.get(b.baseline, "the baseline")))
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


__all__ = ["BASELINE_NAMES", "PATH", "Plan", "SUPPORT", "pending", "TensorBrief", "TensorCallsDataset", "TensorStepEngine",
           "TensorStepReference", "UNITS", "Unit", "assemble", "plan", "tolerances"]
