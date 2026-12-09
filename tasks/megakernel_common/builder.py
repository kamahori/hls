"""megakernel_task: one model's megakernel task from one config.

Every megakernel task has the same shape (see the package docstring); what differs per model
is the checkpoint, the strata, the SLO budgets, the launch budget and the machine sizes. A task
module builds a ``MegakernelConfig`` and exports what ``megakernel_task`` returns.

Scoring. Each request gets ``r = max(TTFT / ttft_budget(prompt), TPOT / tpot_ms)`` and the score
is ``exp(mean log(1/r) - B)`` over the run, with ``B`` stock vLLM's own credit on the same
requests (``SloLatencyScorer``). Because every stratum serves the same number of requests, the
score is the geometric mean over strata of the per-stratum speedups, equally weighted, which is
the weighting the task design settled on. The budgets only set the scale of ``r``; what decides
the score is the submission's latency against the baseline's. Prefill counts, through TTFT,
only when it is slower relative to its budget than decode is relative to its own.

The budgets also close the one way to buy TPOT with TTFT: holding the whole generation back and
streaming it at the end. A request held back for ``N`` tokens of ``t`` ms adds ``N * t`` to its
TTFT, and as long as every TTFT budget is at most ``N * tpot_ms`` that raises ``r`` at least as
much as an honest stream would have. ``megakernel_task`` refuses a config that breaks this.

The launch budget is exported as ``LAUNCH_BUDGET`` beside TASK; the drive stage's wiring of the
audit (``hls.launch_audit``) reads it from the task module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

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
from tasks.megakernel_common.datasets import DecodeStrataDataset
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

#: PG-19 on the hub, parquet, at a pinned commit: 100 public-domain test books.
PG19 = ("emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4")


@dataclass(frozen=True)
class MegakernelConfig:
    #: ``TaskSpec.id``.
    task_id: str
    #: The task's directory under ``tasks/``, which owns its server images' locks.
    directory: str
    checkpoint: str
    revision: str
    #: "TX" for dense, "MoE" for a mixture of experts.
    arch: str
    #: The ``model`` block of the brief: what the checkpoint is, in a few lines of markdown.
    model_brief: str
    #: The checkpoint's end-of-text id, the only id that ends a reply.
    eos_token_id: int
    #: Prompt lengths in tokens, the KV-length strata.
    strata: tuple[int, ...]
    #: Per-stratum requests in the test and dev splits.
    test_per_stratum: int
    dev_per_stratum: int
    #: Decode budget per token, and the TTFT budget's flat term and slope per prompt token. The
    #: brief's workload section prints the budgets in whole milliseconds, so keep them whole.
    tpot_ms: float
    ttft_ms: float
    ttft_ms_per_prefill_token: float
    #: The checkpoint's bytes on disk, which the verify role holds besides the trace.
    checkpoint_gib: int
    launch_budget: LaunchBudget = field(default_factory=LaunchBudget)
    output_cap: int = 256
    serving_context: int = 32_768
    gpu: str = "B200"
    gpu_memory_gb: int = 180
    agent_hours: float = 12.0
    build_memory_gib: int = 128
    eval_memory_gib: int = 96
    seed: int = 42


_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** decode server for `{{ model.base_checkpoint }}` on one
@GPU@: a server whose decode loop runs the whole model forward -- every layer, the final
norm, the LM head and the argmax -- in a single GPU kernel launch per generated token (or
fewer: one persistent kernel that serves many tokens, or every request, is better still).
Optimize until you reach the physical limits of the hardware or exhaust your budget.

**The workload is batch-1 decode.** The grader sends one request at a time and sends the next
only after the previous reply has finished, so your server never holds more than one request.
Every prompt is a window of a real document cut at one of these lengths, in tokens: @STRATA@.
The test split serves the same number of requests at every length, interleaved, and every
request asks for up to @CAP@ tokens. The development split on disk has the same lengths.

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
level: the exact token ids you serve are teacher-forced through a bf16 reference
implementation of this model -- HuggingFace transformers, batch size 1, MATH SDPA backend,
cuDNN attention disabled, scored in 4,096-token chunks against a KV cache{% if verification %}.
The run fails if more than {{ verification.flip_rate_pct }}% of your served tokens have a lower
reference log-probability than the reference's most likely token{% if verification.flip_curve_levels %},
or if the number of such tokens exceeds a calibrated ceiling at any of several severity levels,
where severity is that log-probability gap{% endif %}. Exact ties do not count.
{% else %}. The run fails if your token-level disagreement with that reference exceeds the
calibrated thresholds.
{% endif %}

The thresholds are calibrated on production serving stacks and on independent megakernel
implementations, so a different reduction order is fine. What fails is genuine deviation:
quantized weights or KV cache, approximated or skipped computation, modified decoding. Keep
the weights and the KV cache in bf16.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block contract %}{{ super() }}

Sizing: size the server for a context window of @CONTEXT@ tokens; the longest prompt plus the
output cap fits inside it. A request must be served at whatever length it arrives -- refusing
or truncating one is a failed request.

The `prompt` string is the complete model input. Tokenize it with `add_special_tokens=False`
and never apply a chat template: the reference tokenizes the same way. The request's
`stop_token_ids` is `<|endoftext|>`, id @EOS@, the checkpoint's end-of-text token.{% endblock %}
{% block dev_reference_note %}Each dev row's `text` is one prompt, sent verbatim;
  `stratum` is the length it was cut at and `prompt_tokens` its length re-tokenized.{% endblock %}
{% block decoding %}**Decoding.** Decode greedily (the argmax of the raw logits, no sampling,
none of the checkpoint's generation_config defaults). Feed the prompt verbatim with no added
BOS; stop at `<|endoftext|>`, id @EOS@, keep that id in `token_ids`, and never put it in the
response text.{% endblock %}"""


def _brief(cfg: MegakernelConfig) -> str:
    fills = {
        "@GPU@": cfg.gpu, "@STRATA@": ", ".join(f"{n:,}" for n in cfg.strata), "@CAP@": str(cfg.output_cap),
        "@TTFT@": f"{cfg.ttft_ms:g}", "@SLOPE@": f"{cfg.ttft_ms_per_prefill_token:g}", "@TPOT@": f"{cfg.tpot_ms:g}",
        "@LAUNCH@": cfg.launch_budget.describe(), "@MODEL@": cfg.model_brief.rstrip(),
        "@CONTEXT@": f"{cfg.serving_context:,}", "@EOS@": str(cfg.eos_token_id),
    }
    text = _BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


class MegakernelBrief(ImplementerBrief):
    """ImplementerBrief with the megakernel framing: the single-launch goal, the batch-1
    strata, the score, the launch budget and the token gate (``goal``), the checkpoint
    (``model``), the serving envelope and terminator (``contract``), raw greedy decoding
    (``decoding``) and the dev rows' columns (``dev_reference_note``)."""

    template_str: str | None = None


def _check(cfg: MegakernelConfig) -> None:
    longest = max(cfg.strata)
    # Windows re-tokenize to within a few tokens of their length; 64 is ample slack.
    if longest + 64 + cfg.output_cap > cfg.serving_context:
        raise ValueError(f"{cfg.task_id}: the longest stratum ({longest:,}) plus the output cap does not fit "
                         f"the {cfg.serving_context:,}-token context")
    worst_ttft = cfg.ttft_ms + cfg.ttft_ms_per_prefill_token * (longest + 64)
    if worst_ttft > cfg.output_cap * cfg.tpot_ms:
        raise ValueError(f"{cfg.task_id}: the longest prompt's TTFT budget ({worst_ttft:.0f} ms) exceeds the "
                         f"output cap times the TPOT budget ({cfg.output_cap * cfg.tpot_ms:.0f} ms), so holding "
                         "a generation back and bursting it at the end would pay")


def megakernel_task(cfg: MegakernelConfig) -> SimpleNamespace:
    """TASK, ARTIFACT, IMAGES, CONTRACT and LAUNCH_BUDGET of the megakernel task *cfg* describes."""
    _check(cfg)
    model = ModelSpec(base_checkpoint=cfg.checkpoint, revision=cfg.revision, arch=cfg.arch, chat_format="none")
    hardware = Hardware(accelerator=AcceleratorSpec(kind=cfg.gpu, count=1, memory_gb_per_device=cfg.gpu_memory_gb),
                        cpu_count=32, memory_gb=256, storage_gb=512)
    contract = RequestResponseContract(
        path="/v1/completions", input_modalities=frozenset({"text"}), output_modalities=frozenset({"text"}),
        transport="http-sse", protocol=OpenAICompletionProtocol(stop_token_ids=(cfg.eos_token_id,)))
    n = len(cfg.strata)
    dataset = DecodeStrataDataset(path=PG19[0], revision=PG19[1], tokenizer_id=cfg.checkpoint,
                                  tokenizer_revision=cfg.revision, strata=cfg.strata)
    # The hash partition splits rows at random, and the dataset serves the smallest
    # stratum's count from each, so each split is drawn with 25% headroom per stratum.
    data_source = DataSource(dataset=dataset,
                             split=SplitSpec(dev=Count(value=int(cfg.dev_per_stratum * n * 1.25)),
                                             test=Count(value=int(cfg.test_per_stratum * n * 1.25))))
    gate = TokenFaithfulnessVerifier(reference=HFReference(decode=Greedy(), query_chunk=4096), rate_multiplier=2.0)
    tenant = Tenant(
        id="decode",
        data_source=data_source,
        workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                          output_length_cap=ShortOutputCap(cap_tokens=cfg.output_cap),
                          slo=ContextLinearLatencySLO(ttft_ms=cfg.ttft_ms, tpot_ms=cfg.tpot_ms,
                                                      ttft_ms_per_prefill_token=cfg.ttft_ms_per_prefill_token),
                          mean_turns_per_session=cfg.test_per_stratum * n),
        verifiers=[gate])

    request_bytes = int(sum(cfg.strata) / n * 5 * cfg.test_per_stratum * n * 1.25)
    task = TaskSpec(
        id=cfg.task_id, model=model, hardware=hardware, contract=contract, tenants=[tenant],
        scorer=SloLatencyScorer(), seed=cfg.seed, metadata={"theme": "megakernel"},
        # A drive is a few hundred requests of a few hundred tokens each, so the trace takes the
        # least cap; its requests hold the prompts, about 5 bytes per prompt token. The verify
        # role holds the checkpoint and the token gate's 12.46 bytes per trace byte
        # (tasks/tab_completion/task.py measured the figure).
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=16 * 2**20,
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(cfg.checkpoint_gib + 4) * 2**30,
                                                       bytes_per_byte=12.46)),
        baseline=Baseline(
            image=f"hls-baseline-{cfg.task_id}",
            serve_command=[
                "--served-model-name", "served-model",
                "--max-model-len", str(cfg.serving_context),
                "--dtype", "bfloat16",
                # Batch 1 is all the workload ever offers.
                "--max-num-seqs", "1",
                "--override-generation-config",
                '{"temperature":0.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0,'
                '"presence_penalty":0.0,"frequency_penalty":0.0}',
            ]),
    )

    brief = MegakernelBrief(template_str=_brief(cfg))
    artifact = AgentProducedArtifact(
        producer=AgentProducerSpec(
            reasoning_effort=HighestAvailable(),
            upload_dir=("../assets/references",), upload_sha256=_TOOLCHAIN_REFERENCES_SHA256,
            upload_dest="/workspace/references", upload_brief=_TOOLCHAIN_UPLOAD_BRIEF,
            soft_budget=Budget(wallclock_sec=int(cfg.agent_hours * 3600), turns=None),
            hard_budget=Budget(wallclock_sec=int((cfg.agent_hours + 0.5) * 3600), turns=None),
            evaluation_allocation=EvaluationAllocation(cpus=8, job_memory_gib=cfg.eval_memory_gib,
                                                       writable_gib=cfg.eval_memory_gib, driver_memory_gib=8,
                                                       verify_time_sec=3 * 3600),
            build_allocation=BuildAllocation(cpus=16, memory_gib=cfg.build_memory_gib),
            network=NetworkPolicy(domains=AccessList(mode="allow"),
                                  packages=AccessList(mode="deny", entries=_DENIED_SERVING_FRAMEWORKS)),
        ),
        brief=brief, serve_command=[])

    # Stock vLLM 0.22.1 (the measured baseline and the vLLM calibration member), the HF reference
    # on torch 2.11 + transformers 5.13.1, and SGLang 0.5.16: the locks tab_completion pins.
    vllm = LayerImage(name=f"{cfg.directory.replace('_', '-')}-baseline", parent="cuda", pip_lock="baseline.txt",
                      owner=cfg.directory, server=True, env=SERVER_ENV)
    reference = LayerImage(name=f"{cfg.directory.replace('_', '-')}-reference", parent="cuda",
                           pip_lock="reference.txt", owner=cfg.directory, server=True, env=SERVER_ENV)
    sglang = LayerImage(name=f"{cfg.directory.replace('_', '-')}-member-sglang", parent="cuda",
                        pip_lock="member-sglang.txt", owner=cfg.directory, server=True,
                        fetched=FLASHINFER_CUBINS["0.6.14"],
                        env={**SERVER_ENV, "FLASHINFER_CUBIN_DIR": "/opt/flashinfer-cubins"})
    images = ImageSet(
        layer="s-a-tf-5-13-1",
        baseline=Served(image=vllm, entrypoint=["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"],
                        runtime_env={"PYTHONPATH": "/opt/hls-src/src:/opt/hls-src", "PYTHONUNBUFFERED": "1"}),
        reference=reference,
        members={"vllm": vllm, "sglang": sglang},
    )
    return SimpleNamespace(TASK=task, ARTIFACT=artifact, IMAGES=images, CONTRACT=contract,
                           LAUNCH_BUDGET=cfg.launch_budget, BRIEF=brief)


__all__ = ["MegakernelBrief", "MegakernelConfig", "PG19", "megakernel_task"]
