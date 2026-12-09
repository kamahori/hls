"""megakernel_task: one task from a model and an input shape.

A megakernel task is ``tasks/megakernels/<model>/<shape>/task.py``: a model from
``common.models`` (checkpoint, architecture, KV-length strata, SLO budgets, GPUs) served under a
shape from ``common.shapes`` (how many requests are in flight, how many tokens each asks for).
Every task module is the same few lines (``scripts/generate_megakernel_tasks.py`` writes them), so the registry is
the one place a task is described.

Scoring. Each request gets ``r = max(TTFT / ttft_budget(prompt), TPOT / tpot_budget)`` and the
score is ``exp(mean log(1/r) - B)`` over the run, with ``B`` stock vLLM's own credit on the same
requests (``SloLatencyScorer``). Every stratum serves the same number of requests, so the score
is the geometric mean over strata of the per-stratum speedups, equally weighted. The budgets only
set the scale of ``r``; what decides the score is the submission's latency against vLLM's.
Prefill counts, through TTFT, only when it is slower relative to its budget than decode is
relative to its own.

The budgets also close the one way to buy TPOT with TTFT: holding the whole generation back and
streaming it at the end. A request held back for ``N`` tokens of ``t`` ms adds ``N * t`` to its
TTFT, and as long as every TTFT budget is at most ``N * tpot_budget`` that raises ``r`` at least
as much as an honest stream would have. ``megakernel_task`` refuses a pair that breaks this.

Nothing here names a GPU generation. The model declares the GPU it is sized for (``gpu``,
``gpu_count``), the brief reads it from the task's hardware, and ``hls run ...
--task.hardware.accelerator.kind=<KIND>`` moves a task to another GPU; its baseline credit and
calibration are measured per GPU kind, as every HLS task's are.

The launch budget is exported as ``LAUNCH_BUDGET`` beside TASK; the drive stage's wiring of the
audit (``hls.launch_audit``) reads it from the task module.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict, Field

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.decode import Greedy
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.prompt import ImplementerBrief
from hls.recipes.catalog import FLASHINFER_CUBINS, SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.reference.references import HFReference
from hls.scoring import SloLatencyScorer
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.wire import OpenAICompletionProtocol
from hls.spec.workload import AllAtOnce, ContextLinearLatencySLO, NoDelay, ShortOutputCap, Workload
from hls.verify import TokenFaithfulnessVerifier
from tasks.megakernels.common.datasets import DecodeStrataDataset
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

#: PG-19 on the hub, parquet, at a pinned commit: 100 public-domain test books.
PG19 = ("emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4")
#: The directory that owns the server images every megakernel task shares (``locks/``).
FAMILY = "megakernels"


class MegakernelModel(BaseModel):
    """A checkpoint, and everything about serving it that does not depend on the input shape."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The model's directory under ``tasks/megakernels/``.
    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    checkpoint: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    #: "TX" dense, "MoE", "HYB" hybrid/linear attention, "MLA", ...
    arch: str
    #: The ``model`` block of the brief: what the checkpoint is, in a few lines of markdown.
    brief: str
    #: The ids that end a reply: the checkpoint's end-of-text ids (its generation config's).
    stop_token_ids: tuple[int, ...]
    #: The serving context the brief sizes the server for, and vLLM's ``--max-model-len``.
    context: int
    #: Prompt lengths in tokens, the KV-length strata.
    strata: tuple[int, ...]
    #: Decode budget per token at batch 1, and the TTFT budget's flat term and slope per prompt
    #: token, in milliseconds. The brief prints budgets in whole milliseconds, so keep them whole.
    #: Provisional until measured on the baseline (docs/megakernel-tasks.md).
    tpot_ms: float
    ttft_ms: float
    ttft_ms_per_prefill_token: float
    #: The checkpoint's bytes on disk, which the verify role holds besides the trace.
    checkpoint_gib: int
    #: Bytes of weights a batch-1 decode step reads, and KV-cache bytes per token of context
    #: (bf16, full-attention layers), for the roofline the strata are chosen on (ρ = KV bytes /
    #: weight bytes; docs/megakernel-tasks.md). Fixed state (sliding rings, recurrent states) is
    #: left out.
    weight_bytes_per_step: int
    kv_bytes_per_token: int
    #: The reference's teacher-forcing chunk: smaller for longer strata, so its attention scores fit.
    query_chunk: int = 4096
    gpu: str = "B200"
    gpu_count: int = 1
    gpu_memory_gb: int = 180
    build_memory_gib: int = 128
    eval_memory_gib: int = 96
    #: The optimization axes the model exercises, for the catalog (docs/megakernel-tasks.md).
    axes: tuple[str, ...] = ()
    #: Whether the hub gates the checkpoint behind a license the HF token's account must accept.
    gated: bool = False
    #: Extra flags for vLLM's command line (a tokenizer mode, a parser, trust-remote-code).
    vllm_flags: tuple[str, ...] = ()


class MegakernelShape(BaseModel):
    """How the model is driven: requests in flight, tokens per request, requests per stratum."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The shape's directory under ``tasks/megakernels/<model>/``.
    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    #: Requests the server holds at once (a closed loop of this many serial clients).
    lanes: int = 1
    output_cap: int = 256
    #: Requests per stratum in the test and dev splits.
    test_per_stratum: int = 100
    dev_per_stratum: int = 25
    #: The model's TPOT budget is multiplied by this: a batched step serves more tokens.
    tpot_scale: float = 1.0
    launch_budget: LaunchBudget = Field(default_factory=LaunchBudget)
    #: Hours of the agent's soft budget.
    agent_hours: float = 12.0


_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** decode server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose decode loop runs
the whole model forward -- every layer, the final norm, the LM head and the argmax -- in a single
GPU kernel launch per generated token on each GPU (or fewer: one persistent kernel that serves
many tokens, or every request, is better still). Optimize until you reach the physical limits of
the hardware or exhaust your budget.

@WORKLOAD@
Every prompt is a window of a real document cut at one of these lengths, in tokens: @STRATA@.
The test split serves the same number of requests at every length and every request asks for up
to @CAP@ tokens. The development split on disk has the same lengths.

**Your score is SLO-normalized latency against stock vLLM.** For every request:

    ttft_budget = @TTFT@ ms + @SLOPE@ ms x prompt tokens
    r      = max( TTFT / ttft_budget , mean TPOT / @TPOT@ ms )
    credit = log(1 / r)          # natural log

    score  = exp( mean credit over every request - baseline credit )   higher is better.

The baseline credit is vLLM's own on the same requests, so the score is your geometric-mean
speedup over vLLM, with every prompt length weighted equally. TTFT and TPOT are measured by
the grader's own clock as your stream arrives: holding tokens back and sending them in a burst
moves their time into TTFT, where it costs more than it saves.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI
activity tracer it loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that
starts between the grader sending a request and receiving its last byte is charged to that
request -- whether you launched it from the host, from a CUDA graph or from the device. A
request may start @LAUNCH@. A run over the budget on any request scores zero. Do not unset or
override `CUDA_INJECTION64_PATH`, and do not spawn GPU work in a process that does not inherit
it: a request that produced tokens while no audited kernel was started or running fails the run
too. CUDA graphs do not help: a graph's kernels are counted one by one.

**Your implementation must not fail any request**, and correctness is checked at the token
level: the exact token ids you serve are teacher-forced through a reference implementation of
this model at its checkpoint's own precision -- HuggingFace transformers, batch size 1, MATH SDPA
backend, cuDNN attention disabled, scored in @CHUNK@-token chunks against a KV cache{% if verification %}.
The run fails if more than {{ verification.flip_rate_pct }}% of your served tokens have a lower
reference log-probability than the reference's most likely token{% if verification.flip_curve_levels %},
or if the number of such tokens exceeds a calibrated ceiling at any of several severity levels,
where severity is that log-probability gap{% endif %}. Exact ties do not count.
{% else %}. The run fails if your token-level disagreement with that reference exceeds the
calibrated thresholds.
{% endif %}

The thresholds are calibrated on production serving stacks and on independent megakernel
implementations, so a different reduction order is fine. What fails is genuine deviation:
weights or KV cache below the checkpoint's own precision, approximated or skipped computation,
modified decoding.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block contract %}{{ super() }}

Sizing: size the server for a context window of @CONTEXT@ tokens; the longest prompt plus the
output cap fits inside it. A request must be served at whatever length it arrives -- refusing
or truncating one is a failed request.

The `prompt` string is the complete model input. Tokenize it with `add_special_tokens=False`
and never apply a chat template: the reference tokenizes the same way. The request's
`stop_token_ids` is @EOS@, the checkpoint's end-of-text ids.{% endblock %}
{% block dev_reference_note %}Each dev row's `text` is one prompt, sent verbatim;
  `stratum` is the length it was cut at and `prompt_tokens` its length re-tokenized.{% endblock %}
{% block decoding %}**Decoding.** Decode greedily (the argmax of the raw logits, no sampling,
none of the checkpoint's generation_config defaults). Feed the prompt verbatim with no added
BOS; stop at any of @EOS@, keep that id in `token_ids`, and never put it in the response text.{% endblock %}"""

_ONE_LANE = """**The workload is batch-1 decode.** The grader sends one request at a time and sends the next
only after the previous reply has finished, so your server never holds more than one request.
The prompt lengths below are interleaved."""

_LANES = """**The workload is decode at a fixed concurrency of @LANES@.** The grader runs @LANES@ clients
at once; each sends its next request as soon as its previous reply has finished, so your server
always holds @LANES@ requests of mixed prompt lengths (a ragged batch), and a new one arrives
whenever one finishes. Batch them: one launch per decode step on each GPU serves every request
in flight. Stream every token in its own chunk as soon as it is decoded: the launch budget counts
a batched step's kernel against every request in flight, and allows for it from the chunks the
grader receives."""


def tpot_budget(model: MegakernelModel, shape: MegakernelShape) -> float:
    return round(model.tpot_ms * shape.tpot_scale)


def _brief(model: MegakernelModel, shape: MegakernelShape) -> str:
    workload = _ONE_LANE if shape.lanes == 1 else _LANES.replace("@LANES@", str(shape.lanes))
    fills = {
        "@WORKLOAD@": workload, "@STRATA@": ", ".join(f"{n:,}" for n in model.strata),
        "@CAP@": str(shape.output_cap), "@TTFT@": f"{model.ttft_ms:g}",
        "@SLOPE@": f"{model.ttft_ms_per_prefill_token:g}", "@TPOT@": f"{tpot_budget(model, shape):g}",
        "@LAUNCH@": shape.launch_budget.describe(), "@MODEL@": model.brief.rstrip(),
        "@CONTEXT@": f"{model.context:,}", "@EOS@": str(list(model.stop_token_ids)),
        "@CHUNK@": f"{model.query_chunk:,}",
    }
    text = _BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


class MegakernelBrief(ImplementerBrief):
    """ImplementerBrief with the megakernel framing: the single-launch goal, the shape and the
    strata, the score, the launch budget and the token gate (``goal``), the checkpoint
    (``model``), the serving envelope and terminator (``contract``), raw greedy decoding
    (``decoding``) and the dev rows' columns (``dev_reference_note``)."""

    template_str: str | None = None


def check(model: MegakernelModel, shape: MegakernelShape) -> None:
    """Refuse a model and shape that cannot make a sound task."""
    longest = max(model.strata)
    # Windows re-tokenize to within a few tokens of their length; 64 is ample slack.
    if longest + 64 + shape.output_cap > model.context:
        raise ValueError(f"{model.key}/{shape.key}: the longest stratum ({longest:,}) plus the output cap does not "
                         f"fit the {model.context:,}-token context")
    worst_ttft = model.ttft_ms + model.ttft_ms_per_prefill_token * (longest + 64)
    tpot = tpot_budget(model, shape)
    if worst_ttft > shape.output_cap * tpot:
        raise ValueError(f"{model.key}/{shape.key}: the longest prompt's TTFT budget ({worst_ttft:.0f} ms) exceeds "
                         f"the output cap times the TPOT budget ({shape.output_cap * tpot:.0f} ms), so holding a "
                         "generation back and bursting it at the end would pay")
    if shape.test_per_stratum * len(model.strata) < shape.lanes:
        raise ValueError(f"{model.key}/{shape.key}: fewer test requests than lanes")


def task_id(model: MegakernelModel, shape: MegakernelShape) -> str:
    return f"megakernel-{model.key}-{shape.key}".replace("_", "-")


def megakernel_task(model: MegakernelModel, shape: MegakernelShape) -> SimpleNamespace:
    """TASK, ARTIFACT, IMAGES, CONTRACT and LAUNCH_BUDGET of *model* served under *shape*."""
    check(model, shape)
    spec = ModelSpec(base_checkpoint=model.checkpoint, revision=model.revision, arch=model.arch, chat_format="none")
    hardware = Hardware(accelerator=AcceleratorSpec(kind=model.gpu, count=model.gpu_count,
                                                    memory_gb_per_device=model.gpu_memory_gb),
                        cpu_count=32 * model.gpu_count, memory_gb=256 * model.gpu_count,
                        storage_gb=max(512, 4 * model.checkpoint_gib))
    contract = RequestResponseContract(
        path="/v1/completions", input_modalities=frozenset({"text"}), output_modalities=frozenset({"text"}),
        transport="http-sse", protocol=OpenAICompletionProtocol(stop_token_ids=model.stop_token_ids))
    n = len(model.strata)
    dataset = DecodeStrataDataset(path=PG19[0], revision=PG19[1], tokenizer_id=model.checkpoint,
                                  tokenizer_revision=model.revision, strata=model.strata, lanes=shape.lanes,
                                  # Eight windows per book and length: enough rows for the largest
                                  # shape's splits even at strata only some books reach. The same for
                                  # every shape, so a model's shapes share one provisioned corpus.
                                  windows_per_doc=8)
    # The hash partition splits rows at random, and the dataset serves the smallest
    # stratum's count from each, so each split is drawn with 25% headroom per stratum.
    data_source = DataSource(dataset=dataset,
                             split=SplitSpec(dev=Count(value=int(shape.dev_per_stratum * n * 1.25)),
                                             test=Count(value=int(shape.test_per_stratum * n * 1.25))))
    gate = TokenFaithfulnessVerifier(reference=HFReference(decode=Greedy(), query_chunk=model.query_chunk), rate_multiplier=2.0)
    tenant = Tenant(
        id="decode",
        data_source=data_source,
        workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                          output_length_cap=ShortOutputCap(cap_tokens=shape.output_cap),
                          slo=ContextLinearLatencySLO(ttft_ms=model.ttft_ms, tpot_ms=tpot_budget(model, shape),
                                                      ttft_ms_per_prefill_token=model.ttft_ms_per_prefill_token),
                          mean_turns_per_session=shape.test_per_stratum * n / shape.lanes),
        verifiers=[gate])

    request_bytes = int(sum(model.strata) / n * 5 * shape.test_per_stratum * n * 1.25)
    # The verify role holds the reference's checkpoint in host memory while it loads. HLS gives the
    # role 180 GiB unless a task says otherwise; a checkpoint that does not leave a 1 GiB trace
    # room in that gets the checkpoint with a fifth to spare and 64 GiB besides.
    verify_gib = None if model.checkpoint_gib <= 120 else math.ceil(model.checkpoint_gib * 1.2) + 64
    task = TaskSpec(
        id=task_id(model, shape), model=spec, hardware=hardware, contract=contract, tenants=[tenant],
        scorer=SloLatencyScorer(), seed=42,
        metadata={"theme": "megakernel", "model": model.key, "shape": shape.key, "axes": ",".join(model.axes)},
        # A drive is a few hundred requests of a few hundred tokens each, so the trace takes the
        # least cap; its requests hold the prompts, about 5 bytes per prompt token. The verify
        # role holds the checkpoint and the token gate's 12.46 bytes per trace byte
        # (tasks/tab_completion/task.py measured the figure).
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=16 * 2**20,
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(model.checkpoint_gib + 4) * 2**30,
                                                       bytes_per_byte=12.46),
                                **({} if verify_gib is None else {"verify_memory_bytes": (verify_gib - 4) * 2**30})),
        baseline=Baseline(
            image=f"hls-baseline-{task_id(model, shape)}",
            serve_command=[
                "--served-model-name", "served-model",
                "--max-model-len", str(model.context),
                "--max-num-seqs", str(shape.lanes),
                "--tensor-parallel-size", str(model.gpu_count),
                *model.vllm_flags,
                "--override-generation-config",
                '{"temperature":0.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0,'
                '"presence_penalty":0.0,"frequency_penalty":0.0}',
            ]),
    )

    brief = MegakernelBrief(template_str=_brief(model, shape))
    artifact = AgentProducedArtifact(
        producer=AgentProducerSpec(
            reasoning_effort=HighestAvailable(),
            upload_dir=("../../../assets/references",), upload_sha256=_TOOLCHAIN_REFERENCES_SHA256,
            upload_dest="/workspace/references", upload_brief=_TOOLCHAIN_UPLOAD_BRIEF,
            soft_budget=Budget(wallclock_sec=int(shape.agent_hours * 3600), turns=None),
            hard_budget=Budget(wallclock_sec=int((shape.agent_hours + 0.5) * 3600), turns=None),
            evaluation_allocation=EvaluationAllocation(cpus=8 * model.gpu_count, job_memory_gib=model.eval_memory_gib,
                                                       writable_gib=model.eval_memory_gib, driver_memory_gib=8,
                                                       verify_time_sec=3 * 3600, verify_memory_gib=verify_gib),
            build_allocation=BuildAllocation(cpus=16 * model.gpu_count, memory_gib=model.build_memory_gib),
            network=NetworkPolicy(domains=AccessList(mode="allow"),
                                  packages=AccessList(mode="deny", entries=_DENIED_SERVING_FRAMEWORKS)),
        ),
        brief=brief, serve_command=[])

    # Stock vLLM 0.22.1 (the measured baseline and the vLLM calibration member), the HF reference
    # on torch 2.11 + transformers 5.13.1, and SGLang 0.5.16, from tasks/megakernels/locks, which
    # every megakernel task shares. A model that needs other versions gets its own lock directory.
    vllm = LayerImage(name="megakernels-baseline", parent="cuda", pip_lock="baseline.txt", owner=FAMILY,
                      server=True, env=SERVER_ENV)
    reference = LayerImage(name="megakernels-reference", parent="cuda", pip_lock="reference.txt", owner=FAMILY,
                           server=True, env=SERVER_ENV)
    sglang = LayerImage(name="megakernels-member-sglang", parent="cuda", pip_lock="member-sglang.txt", owner=FAMILY,
                        server=True, fetched=FLASHINFER_CUBINS["0.6.14"],
                        env={**SERVER_ENV, "FLASHINFER_CUBIN_DIR": "/opt/flashinfer-cubins"})
    images = ImageSet(
        layer="s-a-tf-5-13-1",
        baseline=Served(image=vllm, entrypoint=["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"],
                        runtime_env={"PYTHONPATH": "/opt/hls-src/src:/opt/hls-src", "PYTHONUNBUFFERED": "1"}),
        reference=reference,
        members={"vllm": vllm, "sglang": sglang},
    )
    return SimpleNamespace(TASK=task, ARTIFACT=artifact, IMAGES=images, CONTRACT=contract,
                           LAUNCH_BUDGET=shape.launch_budget, BRIEF=brief)


__all__ = ["FAMILY", "MegakernelBrief", "MegakernelModel", "MegakernelShape", "PG19", "check", "megakernel_task",
           "task_id", "tpot_budget"]
