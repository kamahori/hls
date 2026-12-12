"""The ``step`` kind: one forward step of a causal LM over tensors the harness owns (``hls.step``).

A step bundle is a serve config (batch ``b``, band, decode or prefill) recast as one step of the
model: ``b`` rows each decoding one token after ``L`` cached tokens, or each prefilling ``S``
tokens into an empty cache. The harness's step host (``servers/step_host.py``) owns every tensor
-- the weights, transformers' ``StaticCache`` for the config, the input ids and positions, the
logits (``servers/unit_llm_step.py``) -- and the submission is a ``step.py`` whose
``build(spec, weights, tensors)`` returns ``step(op)``. Nothing of a server is graded: no
scheduling, no batching policy, no wire. A session is a setup the harness runs alone (it
prefills ``L`` random tokens with the model's own forward) and then ``STEPS`` decode steps on
random tokens, or one prefill step; every step's outputs are compared with a float32 reference
replaying the same session, and the score is the geometric-mean speedup of the step time over
the baseline (the model's forward captured in a CUDA graph) on the same calls.

Blocks: ``contract step``, ``dataset step_sessions``, ``verifier step_tolerance``, ``scorer
step_latency``, ``baseline step_graphed``, ``images megakernels_step``. A bundle waits for its
model's calibrated tolerances (``step_tolerances.json``, written by
``scripts/megakernel_step/calibrate.py``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.prompt import ImplementerBrief
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.scoring import SloLatencyScorer
from hls.spec.baseline import Baseline
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.workload import AllAtOnce, NoDelay, Uncapped, Workload
from hls.step import StepContract, StepLatencySLO, StepProtocol
from hls.step.contract import HOST_PATH
from hls.tensor import TensorDecl, TensorToleranceVerifier, Tolerance
from tasks.megakernels.common import tensor_step as ts
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

#: The unit, as the verify role's reference engine imports it and as the step host does.
UNIT = "tasks.megakernels.servers.unit_llm_step:LLMStep"
HOST_UNIT = "unit_llm_step:LLMStep"
TOLERANCES_FILE = Path(__file__).resolve().parent / "step_tolerances.json"
#: The transformers whose model code and ``StaticCache`` define the tensors (the agent layer's).
TRANSFORMERS = "5.13.1"
#: Decode steps per session after the setup, sessions per split.
STEPS = 8
TEST_SESSIONS = {"decode": 4, "prefill": 4}
DEV_SESSIONS = 1
#: Rows of a band: the cache length a decode step reads (less the session's steps) or a prefill
#: step's tokens per row.
BAND_TOKENS = {"s2k": 2048, "s8k": 8192, "s32k": 32768, "s128k": 131072}
#: Positions per row whose logits a prefill step writes (``unit_llm_step.PREFILL_POSITIONS``).
PREFILL_POSITIONS = 8
#: B200: HBM bandwidth and dense bf16 throughput, for the budget's scale.
HBM_BYTES_PER_S = 8.0e12
BF16_FLOPS = 2.25e15
#: What one GPU may hold of weights and state on the host (the rest is activations and workspace).
HOST_GIB = 150


@dataclass(frozen=True)
class Plan:
    checkpoint: str
    revision: str
    checkpoint_gib: int
    op: str
    batch: int
    length: int
    kwargs: dict
    budget_ms: float
    state_gib: float
    tolerances: dict[str, Tolerance]
    launch_budget: LaunchBudget
    memory_gib: int


def shape_of(bundle: Bundle) -> tuple[str, int, int, dict]:
    """(op, batch, the band's tokens, the unit's kwargs) of a step bundle."""
    op = str(bundle.axes["mode"])
    b = int(bundle.axes["batch"])
    n = BAND_TOKENS[str(bundle.axes["band"])]
    if op == "decode":
        return op, b, n, {"op": "decode", "batch": b, "length": n - STEPS, "steps": STEPS}
    return op, b, n, {"op": "prefill", "batch": b, "length": n, "chunk": n}


def state_gib(card: ModelCard, bundle: Bundle) -> float:
    _, b, n, _ = shape_of(bundle)
    return card.kv_bytes_per_token * b * n / 2**30


def calibration(model: str, op: str) -> dict | None:
    """The model's calibration entry for *op* (``step_tolerances.json``), or None."""
    if not TOLERANCES_FILE.exists():
        return None
    return (json.loads(TOLERANCES_FILE.read_text()).get(model) or {}).get(op)


def tolerances(model: str, op: str) -> dict[str, Tolerance] | None:
    entry = calibration(model, op)
    if entry is None:
        return None
    return {name: Tolerance.model_validate(t) for name, t in entry["outputs"].items()}


def verify_gib(checkpoint_gib: float, state_gib: float) -> float:
    """What the verify role's reference holds: the checkpoint at its own precision (upcast one
    layer at a time), a float32 state (twice the 16-bit one) and activations."""
    return checkpoint_gib + 2 * state_gib + 16


#: What the verify role may hold before the trace (HLS refuses a peak that leaves no room for it).
VERIFY_GIB = 150


def pending(card: ModelCard, bundle: Bundle) -> list[str]:
    """What a step bundle waits for beyond its blocks."""
    out = []
    gib = (card.checkpoint.bytes or 0) / 2**30 + state_gib(card, bundle)
    if bundle.hardware.count != 1:
        out.append("step: multi-GPU steps not supported yet (the harness places every tensor on one GPU)")
    elif gib > HOST_GIB:
        out.append(f"step: weights and state take {gib:.0f} GiB, more than one GPU holds ({HOST_GIB} GiB)")
    elif (v := verify_gib((card.checkpoint.bytes or 0) / 2**30, state_gib(card, bundle))) > VERIFY_GIB:
        out.append(f"step: the float32 reference's state takes the verify role to {v:.0f} GiB (at most {VERIFY_GIB})")
    op = str(bundle.axes.get("mode"))
    if not out and tolerances(card.key, op) is None:
        out.append(f"verifier step_tolerance: no calibrated tolerance for {card.key}/{op} "
                   "(scripts/megakernel_step/calibrate.py)")
    return out


def budget_ms(card: ModelCard, bundle: Bundle) -> float:
    """The scale of ``r``: the step's HBM floor (weights and the state read once), or for a prefill
    its compute floor if that is longer. The score is relative to the baseline; this only scales."""
    op, b, n, _ = shape_of(bundle)
    read = card.weight_bytes_per_step + card.kv_bytes_per_token * b * n
    ms = read / HBM_BYTES_PER_S * 1e3
    if op == "prefill":
        ms = max(ms, 2.0 * card.active_params * b * n / BF16_FLOPS * 1e3)
    return round(max(ms, 0.001), 4)


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    op, b, n, kwargs = shape_of(bundle)
    if ((calibration(card.key, op) or {}).get("equivalence") or {}).get("whole_prefill"):
        kwargs = {**kwargs, "whole_prefill": True}
    gib = math.ceil((card.checkpoint.bytes or 0) / 2**30) or 1
    st = state_gib(card, bundle)
    return Plan(checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "", checkpoint_gib=gib, op=op,
                batch=b, length=n, kwargs=kwargs, budget_ms=budget_ms(card, bundle), state_gib=st,
                tolerances=tolerances(card.key, op) or {},
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=1),
                memory_gib=max(64, int(2 * gib + 2 * st) + 48))


# ---------------------------------------------------------------------------------------------
# The dataset: sessions of seeded calls
# ---------------------------------------------------------------------------------------------
class StepSessionsDataset(ts.TensorCallsDataset):
    """Sessions of step calls: a setup, then ``steps`` steps of ``op``, all drawn from the
    session's seed (the host and the reference draw the same inputs from it). No tensor travels:
    a call is its op and params."""

    op: str
    steps: int
    sessions: int
    salt: str

    def corpus(self):
        from datasets import Dataset as ArrowDS
        rows = []
        for i in range(self.sessions):
            seed = int.from_bytes(hashlib.sha256(f"{self.salt}:{i}".encode()).digest()[:8], "little") >> 2
            calls = [{"op": "setup", "params": {"seed": seed}, "inputs": {}}]
            calls += [{"op": self.op, "params": {"seed": seed, "index": k}, "inputs": {}} for k in range(self.steps)]
            rows.append({"session": f"s{i}", "calls": calls})
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return []

    def corpus_id(self) -> str:
        return f"step-sessions:{self.salt}|{self.op}|steps={self.steps}|n={self.sessions}"


def session_count(op: str) -> int:
    return TEST_SESSIONS[op] + DEV_SESSIONS


@BLOCKS.provide("dataset", "step_sessions",
                "StepSessionsDataset: seeded sessions (a harness setup, then decode steps or one prefill step)")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    steps = STEPS if p.op == "decode" else 1
    ds = StepSessionsDataset(op=p.op, steps=steps, sessions=2 * session_count(p.op) + 2,
                             salt=f"{bundle.key}:v1")
    return DataSource(dataset=ds, split=SplitSpec(dev=Count(value=DEV_SESSIONS), test=Count(value=TEST_SESSIONS[p.op])))


# ---------------------------------------------------------------------------------------------
# Contract, gate, score
# ---------------------------------------------------------------------------------------------
def protocol(card: ModelCard, p: Plan) -> StepProtocol:
    vocab = int(card.facts.get("vocab_size") or 0) or "V"
    n = p.batch * (1 if p.op == "decode" else min(PREFILL_POSITIONS, p.length))
    outputs = (
        TensorDecl(name="logits_rows", dtype="float32", shape=(min(n, 4), vocab),
                   doc="the harness's copy of the full logits of a few seeded rows"),
        TensorDecl(name="lse", dtype="float32", shape=(n,), doc="log-sum-exp of every row's logits"),
        TensorDecl(name="topk", dtype="float32", shape=(n, 8), doc="every row's 8 largest logits, sorted"))
    return StepProtocol(outputs=outputs, ops=(p.op,), stateful=True, state="the KV cache (StaticCache)",
                        params={"seed": "the session's seed", "index": "the step within the session"})


@BLOCKS.provide("contract", "step", "hls.step.StepContract: the harness's step host imports step.py and owns every tensor")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> StepContract:
    return StepContract(protocol=protocol(card, p))


class StepReference(ts.TensorStepReference):
    """The float32 reference of the step (``LLMStep`` variant ``reference``: eager attention,
    float32 when the checkpoint and state fit the verify role's GPUs, else the checkpoint's
    precision), replaying each session."""


@BLOCKS.provide("verifier", "step_tolerance",
                "hls.tensor.TensorToleranceVerifier on the step's sampled logits against the float32 reference, "
                "tolerances calibrated per model from the checkpoint-precision forward")
def _verifier(card: ModelCard, bundle: Bundle, p: Plan) -> TensorToleranceVerifier:
    if not p.tolerances:
        raise ValueError(f"{bundle.key}: no calibrated step tolerances for {card.key}/{p.op}")
    return TensorToleranceVerifier(reference=StepReference(unit=UNIT, kwargs=p.kwargs), tolerances=p.tolerances)


@BLOCKS.provide("scorer", "step_latency", "SloLatencyScorer over hls.step.StepLatencySLO (the measured step time)")
def _scorer(card: ModelCard, bundle: Bundle, p: Plan) -> SloLatencyScorer:
    return SloLatencyScorer()


def host_command(variant: str, p: Plan) -> list[str]:
    return ["--path", "/v1/step", "--unit", HOST_UNIT, "--kwargs", json.dumps(p.kwargs, sort_keys=True),
            "--variant", variant]


@BLOCKS.provide("baseline", "step_graphed",
                "the step host's baseline variant: transformers' forward on the harness's tensors in a CUDA graph")
def _baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=host_command("baseline", p))


_HOST_FILES = {HOST_PATH: "servers/step_host.py", "/opt/hls-step/unit_llm_step.py": "servers/unit_llm_step.py"}
_RUNTIME_ENV = {"PYTHONUNBUFFERED": "1"}


@BLOCKS.provide("images", "megakernels_step",
                "the agent layer (torch 2.11, transformers 5.13.1) with the step host; the baseline on the same, the "
                "reference on megakernels-reference (transformers 5.13.1)")
def _images(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    layer = LayerImage(name="megakernels-step", parent="s-a-tf-5-13-1", owner=FAMILY, files=dict(_HOST_FILES))
    base = LayerImage(name="megakernels-step-baseline", parent="s-a-tf-5-13-1", owner=FAMILY, server=True,
                      files=dict(_HOST_FILES), env=SERVER_ENV)
    reference = LayerImage(name="megakernels-reference", parent="cuda", pip_lock="reference.txt", owner=FAMILY,
                           server=True, env=SERVER_ENV)
    return ImageSet(layer="megakernels-step", images=[layer],
                    baseline=Served(image=base, entrypoint=["python", HOST_PATH], runtime_env=_RUNTIME_ENV),
                    reference=reference)


# ---------------------------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Write a **megakernel** for one forward step of `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a `step` that computes the whole step in a
single GPU kernel launch. Optimize until you reach the physical limits of the hardware or exhaust your budget.

**The step.** @STEP@

**The tensors.** The harness builds the model with transformers @TF@ (installed here) exactly as
`AutoModelForCausalLM.from_pretrained(checkpoint, dtype="auto")` does, and its state with
`transformers.StaticCache(config=model.config, max_cache_len=@MAXLEN@)`:

- `weights`: `dict(model.named_parameters())` -- transformers' names, shapes and dtypes (fused
  expert tensors and all; a tied output embedding appears once, under the input embedding's name).
- `tensors["input_ids"]`: int64 `[@B@, @Q@]`, the step's tokens.
- `tensors["cache_position"]`: int64 `[@Q@]`, their positions (the same for every row).
- `tensors["state.<layer>.<attribute>"]`: every tensor of every `StaticCache` layer, by attribute
  name (`keys` / `values` `[@B@, kv_heads, max_len, head_dim]` of an attention layer, a sliding
  layer's window ring, a linear-attention layer's conv and recurrent states, the `cumulative_length`
  counters). They hold what transformers' own forward left there: read them as its code does.
@LOGITS@

`spec` lists every tensor's dtype and shape (`spec["tensors"]`, `spec["weights"]`), the model's config
(`spec["config"]`) and the cache layer classes (`spec["cache_layers"]`). transformers' model code is the
definition of the step: `model(input_ids, past_key_values=cache, cache_position=cache_position)` on
these very tensors is a correct (slow) `step`, and so is the harness's baseline.

**Your score is per-step time against the baseline.** For every step:

    r      = step time / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every step - baseline credit )   higher is better.

The step time is the wall time of `step(op)` between two device-wide synchronizations. The baseline
credit is transformers' own forward on the same tensors, captured in a CUDA graph (eagerly for a cache
with sliding layers), on the same steps, so the score is your geometric-mean speedup per step over it.
Sessions' setups are the harness's and are not timed.

**The launch budget.** The grader counts the GPU kernels that start while your `step` runs, with a
CUPTI activity tracer loaded into the process (`CUDA_INJECTION64_PATH`): a step may start at most one
kernel on each GPU, however it is launched (host, CUDA graph or device). Host-to-device and
device-to-host copies are not kernels. Do not unset or override `CUDA_INJECTION64_PATH`.

**Your step must not fail any call**, and every step's outputs are compared with a float32 reference
(transformers' eager forward, TF32 off) replaying the same session from its own setup. The harness
compares, for each step, the full logits of a few seeded rows, and every row's log-sum-exp and eight
largest logits (for a prefill, a row is one of the positions written). Each call is held to the first
bar of each output, and the mean of each output's relative error over the whole run to the second:
@TOLERANCES@
The tolerances were calibrated from transformers' own forward at the checkpoint's precision against
that reference, with a margin, so a different reduction order or fused kernels are fine. What fails
is genuine deviation: weights, activations or cache below the checkpoint's own precision,
approximated or skipped computation, a wrong formula.

**Testing.** The harness's code is in this image: `/opt/hls-step/step_host.py` serves your `step.py`
exactly as the grader does (`python /opt/hls-step/step_host.py --unit unit_llm_step:LLMStep --kwargs
'@KWARGS@' --module step.py`, then POST the calls of `rows.json` to `/v1/step`), and
`/opt/hls-step/unit_llm_step.py`'s `LLMStep(weights_dir, variant="reference", **kwargs)` is the reference.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}{% endblock %}
{% block dev_reference_note %}`rows.json` holds the dev sessions: each row's `calls` is a list of
  `{"op", "params"}` -- a `setup` and then the steps -- in the order the grader sends them.{% endblock %}"""


class StepBrief(ImplementerBrief):
    template_str: str | None = None


def step_text(card: ModelCard, p: Plan) -> str:
    if p.op == "decode":
        return (f"A batch of {p.batch} rows, each decoding one token: before a session the harness fills the "
                f"cache with {p.length - STEPS} random tokens per row (the model's own prefill), then runs "
                f"{STEPS} decode steps, each on random tokens (teacher forcing: no output is fed back). Step "
                f"`k` reads positions `0 .. {p.length - STEPS} + k` and appends one.")
    return (f"A batch of {p.batch} rows, each prefilling {p.length} random tokens into an empty cache in one "
            "step (positions `0 .." f" {p.length - 1}`).")


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    q = 1 if p.op == "decode" else p.length
    tol = "\n".join(f"- `{name}`: {t.describe()}." for name, t in sorted(p.tolerances.items())) or "- (none)"
    if p.op == "decode":
        logits = "- `tensors[\"logits\"]`: `[@B@, vocab]` at the model's dtype: write each row's logits for its token."
    else:
        logits = ("- `tensors[\"logit_positions\"]`: int64 `[@P@]`, sorted indices into the step's tokens (the last "
                  "always among them, the others drawn per step).\n"
                  "- `tensors[\"logits\"]`: `[@B@, @P@, vocab]` at the model's dtype: write each row's logits at those "
                  "positions (transformers' `logits_to_keep=logit_positions`).")
    # @LOGITS@ first: it holds @B@ and @P@.
    fills = {"@LOGITS@": logits, "@P@": str(min(PREFILL_POSITIONS, p.length)), "@STEP@": step_text(card, p),
             "@TF@": TRANSFORMERS, "@MAXLEN@": str(p.length), "@B@": str(p.batch),
             "@Q@": str(q), "@BUDGET@": f"{p.budget_ms:g}", "@TOLERANCES@": tol,
             "@KWARGS@": json.dumps(p.kwargs, sort_keys=True), "@MODEL@": card.brief.rstrip()}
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


def assemble(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    p = plan(card, bundle)
    b = bundle.blocks
    contract = _make("contract", b.contract, card, bundle, p)
    data_source = _make("dataset", b.dataset, card, bundle, p)
    verifiers = [_make("verifier", v, card, bundle, p) for v in b.verifiers]
    scorer = _make("scorer", b.scorer, card, bundle, p)
    baseline = _make("baseline", b.baseline, card, bundle, p)
    images = _make("images", b.images, card, bundle, p)

    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch=card.arch or "TX", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=max(512, 4 * p.checkpoint_gib))
    steps = STEPS if p.op == "decode" else 1
    calls = TEST_SESSIONS[p.op] * (steps + 1)
    slo = StepLatencySLO(target_ms=p.budget_ms, op_targets_ms={p.op: p.budget_ms}, unscored_ops=frozenset({"setup"}))
    tenant = Tenant(id="steps", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(), slo=slo,
                                      output_length_cap=Uncapped(), mean_turns_per_session=float(calls)),
                    verifiers=verifiers)
    vocab = int(card.facts.get("vocab_size") or 262_144)
    reply = 4 * (min(p.batch, 4) * vocab + 9 * p.batch) * 4 // 3 + 4096
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated, "op": p.op, "batch": str(p.batch),
                  "tokens": str(p.length)},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=max(16 << 20, 2 * reply),
                                trace_request_bytes=max(calls * 1024, 1 << 20),
                                verify_peak=VerifyPeak(base_bytes=int(verify_gib(p.checkpoint_gib, p.state_gib)
                                                                      * 2**30),
                                                       bytes_per_byte=4.0)),
        baseline=baseline)
    brief = StepBrief(template_str=_brief(card, bundle, p))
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
            fixed_files=contract.fixed_files(),
        ),
        brief=brief, serve_command=host_command("host", p))
    return SimpleNamespace(TASK=task, ARTIFACT=artifact, IMAGES=images, CONTRACT=contract,
                           LAUNCH_BUDGET=p.launch_budget, BRIEF=brief, PLAN=p)


__all__ = ["BAND_TOKENS", "Plan", "STEPS", "StepBrief", "StepReference", "StepSessionsDataset", "UNIT", "assemble",
           "budget_ms", "pending", "plan", "shape_of", "tolerances"]
