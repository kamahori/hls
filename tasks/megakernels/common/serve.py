"""The ``serve`` kind: a model served end to end, graded on its tokens and its latency.

A serve bundle is one config of a model: the weights served (the model's checkpoint or a
quantized / sparse variant of it), an optional speculative method, the requests in flight
(``batch``) and the prompt-length band (``band``). ``plan`` turns the model card and the config
into the numbers the task is built from -- the length strata inside the band, the provisional
SLO budgets, the request counts -- and the blocks registered here build the HLS objects from it.

Scoring. Each request gets ``r = max(TTFT / ttft_budget(prompt), TPOT / tpot_budget)`` and the
score is ``exp(mean log(1/r) - B)`` over the run, with ``B`` stock vLLM's own credit on the same
requests (``SloLatencyScorer``). Every stratum serves the same number of requests, so the score
is the geometric mean over strata of the per-stratum speedups. The budgets only set the scale of
``r``; what decides the score is the submission's latency against vLLM's.

The budgets also close the one way to buy TPOT with TTFT: holding the whole generation back and
streaming it at the end. A request held back for ``N`` tokens of ``t`` ms adds ``N * t`` to its
TTFT, and as long as every TTFT budget is at most ``N * tpot_budget`` that raises ``r`` at least
as much as an honest stream would have. ``check`` refuses a plan that breaks this.

Nothing here names a GPU generation: the brief reads the GPU from the task's hardware, and
``--task.hardware.accelerator.kind=<KIND>`` moves a task; its baseline credit and calibration are
measured per GPU kind, as every HLS task's are. The budgets are provisional (derived from the
roofline below) until the baseline is measured (docs/megakernel-tasks.md).
"""

from __future__ import annotations

import json
import math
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
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.llm_reference import MegakernelHFReference
from tasks.megakernels.common.datasets import DecodeStrataDataset
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.spec import aux_checkpoints, spec_brief_fills
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

#: PG-19 on the hub, parquet, at a pinned commit: 100 public-domain test books.
PG19 = ("emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4")
#: Its test split's one shard: the dataset reads only it.
PG19_TEST = ("data/test-00000-of-00001-29a571947c0b5ccc.parquet",)
#: The directory that owns the server images every megakernel task shares (``locks/``).
FAMILY = "megakernels"
#: Tokens a decode request may generate.
OUTPUT_CAP = 256
#: Tokens a prefill request may generate: enough to check the first tokens, few enough that TTFT
#: decides the score.
PREFILL_OUTPUT_CAP = 16
#: Slack for a window re-tokenizing a few tokens longer than its cut, and the output.
_HEADROOM = 64 + OUTPUT_CAP

#: Prompt-length bands: the strata (tokens) a band serves, equally weighted. The top of a long
#: band is lowered to what the model's context leaves room for (``strata``).
BANDS: dict[str, tuple[int, ...]] = {
    "s2k": (256, 512, 1024, 2048),
    "s8k": (2048, 4096, 8192),
    "s32k": (16384, 24576, 32768),
    "s128k": (65536, 98304, 131072),
}
#: Per batch size: TPOT-budget scale (a batched step does more work) and test / dev requests
#: per stratum (at least the lanes, and enough for a stable geometric mean).
BATCH: dict[int, tuple[float, int, int]] = {1: (1.0, 100, 25), 8: (1.5, 128, 32), 32: (2.5, 256, 64),
                                            128: (5.0, 512, 128), 512: (12.0, 1024, 256)}
#: Prefill requests per stratum (test, dev): only a few tokens each to check.
PREFILL_REQUESTS = (64, 16)
#: Long bands serve fewer requests per stratum: the reference's teacher forcing dominates.
LONG_BAND_REQUESTS = {"s32k": 64, "s128k": 32}
#: Bytes per parameter of a weights format, for the roofline of a variant checkpoint.
BYTES_PER_PARAM = {"bf16": 2.0, "fp16": 2.0, "fp32": 4.0, "fp8": 1.0, "w8a8": 1.0, "int8": 1.0,
                   "nvfp4": 0.5625, "mxfp4": 0.53, "int4": 0.5625, "awq": 0.5625, "w4a16": 0.5625,
                   "ternary": 0.25, "sparse24": 1.125, "sparse24_fp8": 0.5625}
#: Weight formats the checkpoint stores unquantized: everything else loads through ``quant.py``.
UNQUANTIZED = frozenset({"", "bf16", "fp16", "fp32"})


def quantized(card: ModelCard, bundle: Bundle) -> bool:
    """Whether the served checkpoint stores quantized (or compressed) weights: a variant's label,
    or the model's own precision when it serves its own checkpoint."""
    label = bundle.weights_label if bundle.weights is not None else card.facts.get("precision", "bf16")
    return str(label or "") not in UNQUANTIZED


@dataclass(frozen=True)
class Plan:
    """The numbers a serve task is built from."""

    checkpoint: str
    revision: str
    checkpoint_gib: int
    #: ``decode`` (256 tokens per request: TPOT decides) or ``prefill`` (16 tokens: TTFT decides).
    mode: str
    output_cap: int
    strata: tuple[int, ...]
    lanes: int
    test_per_stratum: int
    dev_per_stratum: int
    tpot_ms: float
    ttft_ms: float
    ttft_ms_per_prefill_token: float
    query_chunk: int
    launch_budget: LaunchBudget
    gpu_count: int
    memory_gib: int


def strata(card: ModelCard, band: str) -> tuple[int, ...]:
    """The band's strata, the longest lowered (to a multiple of 256) to fit the context."""
    room = (card.context - _HEADROOM) // 256 * 256
    out = tuple(dict.fromkeys(min(n, room) for n in BANDS[band]))
    if min(out) < BANDS[band][0] // 2:
        raise ValueError(f"{card.key}: a {card.context:,}-token context has no room for band {band}")
    return out


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    batch, band = int(bundle.axes["batch"]), bundle.axes["band"]
    mode = bundle.axes.get("mode", "decode")
    cap = PREFILL_OUTPUT_CAP if mode == "prefill" else OUTPUT_CAP
    weights = bundle.weights or card.checkpoint
    s = strata(card, band)
    longest = max(s)
    scale, test, dev = BATCH[batch]
    if band in LONG_BAND_REQUESTS:
        test, dev = max(LONG_BAND_REQUESTS[band], batch), max(LONG_BAND_REQUESTS[band] // 4, 8)
    if mode == "prefill":
        test, dev = max(PREFILL_REQUESTS[0], batch), max(PREFILL_REQUESTS[1], 8)
    # Roofline: the step streams the weights once (a variant streams fewer bytes) at ~8 TB/s per GPU.
    bpp = BYTES_PER_PARAM.get(bundle.weights_label or "", None)
    native = BYTES_PER_PARAM.get(card.facts.get("precision", "bf16"), 2.0)
    weight_bytes = card.weight_bytes_per_step * (bpp / native if bpp else 1.0)
    gpus = bundle.hardware.count
    floor_ms = weight_bytes / gpus / 8e9
    slope = round(0.004 * card.active_params / 1e9 + 0.006, 3)
    ttft = 50.0
    tpot1 = max(math.ceil(1.5 * floor_ms + 2), math.ceil((ttft + slope * (longest + 64)) / cap))
    # A draft or adapter checkpoint is held beside the weights.
    aux_bytes = bundle.draft.checkpoint.bytes if bundle.draft and bundle.draft.checkpoint else 0
    ckpt_gib = math.ceil(((weights.bytes or card.checkpoint.bytes) + aux_bytes) / 2**30) or 1
    # A prefill request's TPOT budget is wide (the TTFT budget spread over its 16 tokens): its
    # few decode steps never decide r, so the score is TTFT against vLLM's, and holding the tokens
    # back still only moves their time into TTFT.
    return Plan(checkpoint=weights.repo, revision=weights.revision or "", checkpoint_gib=ckpt_gib, mode=mode,
                output_cap=cap, strata=s,
                lanes=batch, test_per_stratum=test, dev_per_stratum=dev, tpot_ms=round(tpot1 * scale),
                ttft_ms=ttft, ttft_ms_per_prefill_token=slope,
                query_chunk=1024 if longest > 65_536 else 2048 if longest > 32_768 else 4096,
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request),
                gpu_count=gpus, memory_gib=max(64, math.ceil(1.25 * ckpt_gib) + 32))


def check(card: ModelCard, p: Plan) -> None:
    """Refuse a plan that cannot make a sound task."""
    longest = max(p.strata)
    if longest + _HEADROOM > card.context:
        raise ValueError(f"{card.key}: the longest stratum ({longest:,}) plus the output cap does not fit the "
                         f"{card.context:,}-token context")
    worst_ttft = p.ttft_ms + p.ttft_ms_per_prefill_token * (longest + 64)
    if worst_ttft > p.output_cap * p.tpot_ms:
        raise ValueError(f"{card.key}: the longest prompt's TTFT budget ({worst_ttft:.0f} ms) exceeds the output cap "
                         f"times the TPOT budget ({p.output_cap * p.tpot_ms:.0f} ms), so bursting would pay")
    if p.test_per_stratum * len(p.strata) < p.lanes:
        raise ValueError(f"{card.key}: fewer test requests than lanes")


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

@SPEC@**Your implementation must not fail any request**, and correctness is checked at the token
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

_DECODE_GOAL = """Build a **megakernel** decode server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose decode loop runs
the whole model forward -- every layer, the final norm, the LM head and the argmax -- in a single
GPU kernel launch per generated token on each GPU (or fewer: one persistent kernel that serves
many tokens, or every request, is better still)."""
_PREFILL_GOAL = """Build a **megakernel** server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }} whose time to first token is as
short as you can make it: a server that runs the whole model forward -- every layer, the final
norm, the LM head and the argmax -- over the prompt's prefill and then over each generated token
in as few GPU kernel launches as the launch budget below allows (one persistent kernel that serves
the prefill and the decode steps, or every request, is better still)."""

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



_SPEC = {
    "mtp": """**Speculation.** The checkpoint carries its own multi-token-prediction head
(`{{ model.base_checkpoint }}` ships its weights). You may draft tokens with it and verify them
with the main model, in the same launch or not; what you serve must still be exactly the main
model's greedy tokens, which the token gate checks. The baseline vLLM runs with the same head.

""",
}
#: The paragraph of a config that serves a second checkpoint, by ``draft.method``: what it is,
#: where it is mounted, and what the gate holds the served tokens to.
_DRAFT_MOUNT = """It is mounted read-only beside the main weights at
`@AUX_DIR@` (`$@AUX_ENV@`; `@AUX_REPO@` at commit `@AUX_REVISION@`), in the build sandbox and
in the graded server alike."""
_DRAFT_RULE = """You may use it to draft tokens and verify them with
the main model, in the same launch or not, or not use it at all; what you serve must still be
exactly the main model's greedy tokens -- speculation must never change the output -- and the
token gate teacher-forces them through the main model alone. The baseline vLLM runs speculative
decoding with the same draft (@BASELINE@).

"""
for _method, _what, _how in (
        ("draft", "a smaller model of the same family, sharing the main model's tokenizer",
         "`--speculative-config` method `draft_model`"),
        ("eagle", "an EAGLE draft head, which drafts from the main model's hidden states",
         "`--speculative-config` method `eagle`"),
        ("eagle3", "an EAGLE-3 draft head, which drafts from hidden states of several of the main "
                   "model's layers", "`--speculative-config` method `eagle3`"),
        ("dflash", "a DFlash block-diffusion draft model, which drafts a block of tokens at once "
                   "from the main model's hidden states", "`--speculative-config` method `dflash`"),
        ("dspark", "a DSpark block draft model, which drafts a block of tokens at once from the main "
                   "model's hidden states", "`--speculative-config` method `dspark`"),
        ("assistant", "the model's MTP assistant (drafter), a small decoder that reads the main "
                      "model's KV cache and hidden states", "`--speculative-config` method `mtp`")):
    _SPEC[_method] = (f"**Speculation.** This config adds a draft checkpoint: {_what}. {_DRAFT_MOUNT} "
                      + _DRAFT_RULE.replace("@BASELINE@", _how))
_SPEC["lora"] = """**LoRA adapter.** This config serves the main model with a LoRA adapter in
PEFT format (`adapter_config.json` and `adapter_model.safetensors`). """ + _DRAFT_MOUNT + """ The served model is the main model with
the adapter applied: every request (`"model": "served-model"`) decodes through it. The reference
applies it as PEFT does at inference -- unmerged, `W x + (alpha / r) * B (A x)` on every layer the
adapter targets, its path in the adapter's float32 -- and teacher-forces your tokens through that.
You may merge it into the weights or apply it unmerged, at any precision no lower than the
checkpoint's own. The baseline vLLM serves it with `--enable-lora`.

"""


_PREFILL = """**The workload is prefill.** Every prompt is long and every request asks for only @CAP@
tokens, so the time to the first token decides your score: the forward pass over the whole
prompt, then the first decode step. @PREFILL_LANES@ A prefill of thousands of tokens reads each
weight once for thousands of tokens: unlike decode, it is bound by the tensor cores, not by
memory bandwidth. Stream every token in its own chunk as soon as it is decoded."""


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    if p.mode == "prefill":
        lanes = ("The grader sends one request at a time." if p.lanes == 1 else
                 f"The grader keeps {p.lanes} requests in flight, each sent as soon as the previous one on its "
                 "client finishes, so prefills overlap and arrive while others decode.")
        workload = _PREFILL.replace("@PREFILL_LANES@", lanes)
    else:
        workload = _ONE_LANE if p.lanes == 1 else _LANES.replace("@LANES@", str(p.lanes))
    model = card.brief.rstrip()
    if bundle.weights is not None:
        # The card describes the model's own checkpoint; this task serves a variant of it.
        model = model.replace(f"weights in {card.facts.get('precision', 'bf16')}.",
                              f"the model's own weights are {card.facts.get('precision', 'bf16')}; this task serves "
                              f"its {bundle.weights_label} variant.")
        model += (f"\n- Served weights: `{bundle.weights.repo}`, the {bundle.weights_label} variant of "
                  f"`{card.checkpoint.repo}`. Serve them at their own precision.")
    fills = {
        "@WORKLOAD@": workload, "@STRATA@": ", ".join(f"{n:,}" for n in p.strata),
        "@CAP@": str(p.output_cap), "@TTFT@": f"{p.ttft_ms:g}",
        "@SLOPE@": f"{p.ttft_ms_per_prefill_token:g}", "@TPOT@": f"{p.tpot_ms:g}",
        "@LAUNCH@": p.launch_budget.describe(), "@MODEL@": model,
        "@CONTEXT@": f"{card.context:,}", "@EOS@": str(list(card.stop_token_ids)),
        "@CHUNK@": f"{p.query_chunk:,}", "@SPEC@": _SPEC.get(bundle.draft.method, "") if bundle.draft else "",
        **spec_brief_fills(bundle),
    }
    text = _BRIEF
    if p.mode == "prefill":
        text = text.replace(_DECODE_GOAL, _PREFILL_GOAL)
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


#: Per model family, a function ``(card, bundle, plan) -> plan`` that replaces the serve plan's budgets,
#: and one ``(card, bundle, plan) -> str`` that writes the brief instead of ``_brief`` (diffusion LMs:
#: ``denoising.py``).
PLAN_HOOKS: dict = {}
BRIEF_HOOKS: dict = {}


class MegakernelBrief(ImplementerBrief):
    """ImplementerBrief with the megakernel framing: the single-launch goal, the workload and the
    strata, the score, the launch budget and the token gate (``goal``), the checkpoint
    (``model``), the serving envelope and terminator (``contract``), raw greedy decoding
    (``decoding``) and the dev rows' columns (``dev_reference_note``)."""

    template_str: str | None = None


def task_id(bundle: Bundle) -> str:
    return bundle.task_id


# ---------------------------------------------------------------------------------------------
# Available blocks
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("contract", "openai_completions", "RequestResponseContract + OpenAICompletionProtocol over http-sse")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> RequestResponseContract:
    return RequestResponseContract(
        path="/v1/completions", input_modalities=frozenset({"text"}), output_modalities=frozenset({"text"}),
        transport="http-sse", protocol=OpenAICompletionProtocol(stop_token_ids=card.stop_token_ids))


@BLOCKS.provide("dataset", "pg19_decode_band", "DecodeStrataDataset over PG-19 at the band's strata, in lanes")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    n = len(p.strata)
    dataset = DecodeStrataDataset(path=PG19[0], revision=PG19[1], data_files=PG19_TEST, tokenizer_id=p.checkpoint,
                                  tokenizer_revision=p.revision, strata=p.strata, lanes=p.lanes,
                                  # Eight windows per book and length: enough rows for the largest
                                  # batch's splits even at strata only some books reach.
                                  windows_per_doc=8)
    # The hash partition splits rows at random, and the dataset serves the smallest stratum's
    # count from each, so each split is drawn with 25% headroom per stratum.
    return DataSource(dataset=dataset, split=SplitSpec(dev=Count(value=int(p.dev_per_stratum * n * 1.25)),
                                                       test=Count(value=int(p.test_per_stratum * n * 1.25))))


@BLOCKS.provide("verifier", "token_faithfulness",
                "TokenFaithfulnessVerifier: served tokens teacher-forced through the HF reference")
def _token_gate(card: ModelCard, bundle: Bundle, p: Plan) -> TokenFaithfulnessVerifier:
    remote = bool(card.facts.get("reference_remote_code"))
    if remote or quantized(card, bundle):
        # A quantized checkpoint loads with its weights dequantized (quant.py); remote code runs
        # from the pinned snapshot. Both on the newer reference image (megakernels_quant / _next / _hf).
        reference = MegakernelHFReference(decode=Greedy(), query_chunk=p.query_chunk, trust_remote_code=remote)
    else:
        reference = HFReference(decode=Greedy(), query_chunk=p.query_chunk)
    return TokenFaithfulnessVerifier(reference=reference, rate_multiplier=2.0)


@BLOCKS.provide("scorer", "slo_latency", "SloLatencyScorer against stock vLLM's credit")
def _scorer(card: ModelCard, bundle: Bundle, p: Plan) -> SloLatencyScorer:
    return SloLatencyScorer()


_GREEDY = ('{"temperature":0.0,"top_p":1.0,"top_k":-1,"repetition_penalty":1.0,'
           '"presence_penalty":0.0,"frequency_penalty":0.0}')


def max_model_len(card: ModelCard, p: Plan) -> int:
    """The baseline's context: what the band needs (its longest prompt plus the output cap), not the
    model's whole window. vLLM decides some position encodings from it once, where transformers
    decides per sequence -- LongRoPE (Phi-3/4) takes its long factors for every sequence when the
    server's window passes the checkpoint's original one -- so a baseline sized past the band
    serves different tokens from the reference on prompts that fit the original window."""
    return min(card.context, -(-(max(p.strata) + _HEADROOM) // 256) * 256)


def _vllm_command(card: ModelCard, bundle: Bundle, p: Plan, extra: tuple[str, ...] = ()) -> list[str]:
    return ["--served-model-name", "served-model", "--max-model-len", str(max_model_len(card, p)),
            "--max-num-seqs", str(p.lanes), "--tensor-parallel-size", str(p.gpu_count),
            *card.vllm_flags, *extra, "--override-generation-config", _GREEDY]


@BLOCKS.provide("baseline", "vllm", "stock vLLM 0.22.1 (the family's baseline image)")
def _baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=_vllm_command(card, bundle, p))


@BLOCKS.provide("baseline", "vllm_mtp", "stock vLLM 0.22.1 with the checkpoint's MTP head as the speculator")
def _baseline_mtp(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    spec = json.dumps({"method": "mtp", "num_speculative_tokens": 1}, separators=(",", ":"))
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=_vllm_command(card, bundle, p, ("--speculative-config", spec)))


@BLOCKS.provide("baseline", "vllm_next", "stock vLLM 0.35.0 (the newer stack's baseline image)")
def _baseline_next(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=_vllm_command(card, bundle, p))


@BLOCKS.provide("baseline", "hf_completions",
                "servers/server_hf_completions.py: batched transformers generate behind /v1/completions")
def _baseline_hf(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    remote = ("--trust-remote-code",) if card.facts.get("reference_remote_code") or \
        "--trust-remote-code" in card.vllm_flags else ()
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=["--served-model-name", "served-model", "--max-tokens", str(p.output_cap),
                                   "--max-batch", str(p.lanes),
                                   "--stop-token-ids", ",".join(str(i) for i in card.stop_token_ids), *remote])


def _next_reference() -> LayerImage:
    return LayerImage(name="megakernels-next-reference", parent="cuda", pip_lock="next-reference.txt", owner=FAMILY,
                      server=True, env=SERVER_ENV)


_VLLM_ENTRYPOINT = ["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"]
_RUNTIME_ENV = {"PYTHONPATH": "/opt/hls-src/src:/opt/hls-src", "PYTHONUNBUFFERED": "1"}


@BLOCKS.provide("images", "megakernels_quant",
                "vLLM 0.22.1 baseline; reference on torch 2.14 + transformers 5.27 (next-reference.txt), which "
                "loads quantized checkpoints dequantized")
def _images_quant(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    old = _images(card, bundle, p)
    return old.model_copy(update={"layer": "s-a-tf-5-13-1", "reference": _next_reference()})


@BLOCKS.provide("images", "megakernels_next",
                "tasks/megakernels/locks/next-*: vLLM 0.35.0 (torch 2.14, transformers 5.25.1) baseline and "
                "calibration member, reference on torch 2.14 + transformers 5.27.0")
def _images_next(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    vllm = LayerImage(name="megakernels-next-baseline", parent="cuda", pip_lock="next-baseline.txt", owner=FAMILY,
                      server=True, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=vllm, entrypoint=_VLLM_ENTRYPOINT,
                                                           runtime_env=_RUNTIME_ENV),
                    reference=_next_reference(), members={"vllm": vllm})


@BLOCKS.provide("images", "megakernels_hf",
                "the transformers baseline server and the reference, both on torch 2.14 + transformers 5.27.0 "
                "(next-reference.txt); no production stack serves these architectures, so no calibration member")
def _images_hf(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    files = {"/app/server_hf_completions.py": "servers/server_hf_completions.py", "/app/quant.py": "common/quant.py",
             "/app/remote_compat.py": "common/remote_compat.py"}
    server = LayerImage(name="megakernels-hf-baseline", parent="cuda", pip_lock="next-reference.txt", owner=FAMILY,
                        server=True, files=files, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1",
                    baseline=Served(image=server, entrypoint=["python", "/app/server_hf_completions.py"],
                                    runtime_env=_RUNTIME_ENV),
                    reference=_next_reference())


@BLOCKS.provide("images", "megakernels_tf_5_13",
                "tasks/megakernels/locks: vLLM 0.22.1, HF reference on torch 2.11 + transformers 5.13.1, SGLang 0.5.16")
def _images(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    vllm = LayerImage(name="megakernels-baseline", parent="cuda", pip_lock="baseline.txt", owner=FAMILY,
                      server=True, env=SERVER_ENV)
    reference = LayerImage(name="megakernels-reference", parent="cuda", pip_lock="reference.txt", owner=FAMILY,
                           server=True, env=SERVER_ENV)
    sglang = LayerImage(name="megakernels-member-sglang", parent="cuda", pip_lock="member-sglang.txt", owner=FAMILY,
                        server=True, fetched=FLASHINFER_CUBINS["0.6.14"],
                        env={**SERVER_ENV, "FLASHINFER_CUBIN_DIR": "/opt/flashinfer-cubins"})
    return ImageSet(
        layer="s-a-tf-5-13-1",
        baseline=Served(image=vllm, entrypoint=["sh", "-c", 'exec vllm serve "$HLS_WEIGHTS_DIR" "$@"', "vllm-baseline"],
                        runtime_env={"PYTHONPATH": "/opt/hls-src/src:/opt/hls-src", "PYTHONUNBUFFERED": "1"}),
        reference=reference, members={"vllm": vllm, "sglang": sglang})


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------
def _make(role: str, name: str, card: ModelCard, bundle: Bundle, p: Plan):
    block = BLOCKS.get(role, name)
    if not block.available:
        raise ValueError(f"{bundle.key}: {role} block {name!r} is pending: {block.needs}")
    return block.make(card, bundle, p)


def assemble(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    """TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET and BRIEF of a serve bundle."""
    p = plan(card, bundle)
    if card.family in PLAN_HOOKS:
        p = PLAN_HOOKS[card.family](card, bundle, p)
    check(card, p)
    b = bundle.blocks
    contract = _make("contract", b.contract, card, bundle, p)
    data_source = _make("dataset", b.dataset, card, bundle, p)
    verifiers = [_make("verifier", v, card, bundle, p) for v in b.verifiers]
    scorer = _make("scorer", b.scorer, card, bundle, p)
    baseline = _make("baseline", b.baseline, card, bundle, p)
    images = _make("images", b.images, card, bundle, p)

    n = len(p.strata)
    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch=card.arch, chat_format="none",
                     aux_checkpoints=aux_checkpoints(bundle))
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=max(512, 4 * p.checkpoint_gib))
    tenant = Tenant(
        id="decode", data_source=data_source,
        workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                          output_length_cap=ShortOutputCap(cap_tokens=p.output_cap),
                          slo=ContextLinearLatencySLO(ttft_ms=p.ttft_ms, tpot_ms=p.tpot_ms,
                                                      ttft_ms_per_prefill_token=p.ttft_ms_per_prefill_token),
                          mean_turns_per_session=p.test_per_stratum * n / p.lanes),
        verifiers=verifiers)
    request_bytes = int(sum(p.strata) / n * 5 * p.test_per_stratum * n * 1.25)
    # The verify role holds the reference's checkpoint in host memory while it loads. HLS gives the
    # role 180 GiB unless a task says otherwise; a checkpoint that does not leave a 1 GiB trace
    # room in that gets the checkpoint with a fifth to spare and 64 GiB besides.
    verify_gib = None if p.checkpoint_gib <= 120 else math.ceil(p.checkpoint_gib * 1.2) + 64
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated},
        # The trace takes the least cap; its requests hold the prompts, about 5 bytes per prompt
        # token. The verify role holds the checkpoint and the token gate's 12.46 bytes per trace
        # byte (tasks/tab_completion/task.py measured the figure).
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=16 * 2**20,
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 4) * 2**30, bytes_per_byte=12.46),
                                **({} if verify_gib is None else {"verify_memory_bytes": (verify_gib - 4) * 2**30})),
        baseline=baseline)
    brief = MegakernelBrief(template_str=BRIEF_HOOKS.get(card.family, _brief)(card, bundle, p))
    artifact = AgentProducedArtifact(
        producer=AgentProducerSpec(
            reasoning_effort=HighestAvailable(),
            upload_dir=("../../../assets/references",), upload_sha256=_TOOLCHAIN_REFERENCES_SHA256,
            upload_dest="/workspace/references", upload_brief=_TOOLCHAIN_UPLOAD_BRIEF,
            soft_budget=Budget(wallclock_sec=12 * 3600, turns=None),
            hard_budget=Budget(wallclock_sec=int(12.5 * 3600), turns=None),
            evaluation_allocation=EvaluationAllocation(cpus=8 * hw.count, job_memory_gib=p.memory_gib,
                                                       writable_gib=p.memory_gib, driver_memory_gib=8,
                                                       verify_time_sec=3 * 3600, verify_memory_gib=verify_gib),
            build_allocation=BuildAllocation(cpus=16 * hw.count, memory_gib=p.memory_gib),
            network=NetworkPolicy(domains=AccessList(mode="allow"),
                                  packages=AccessList(mode="deny", entries=_DENIED_SERVING_FRAMEWORKS)),
        ),
        brief=brief, serve_command=[])
    return SimpleNamespace(TASK=task, ARTIFACT=artifact, IMAGES=images, CONTRACT=contract,
                           LAUNCH_BUDGET=p.launch_budget, BRIEF=brief, PLAN=p)


__all__ = ["BANDS", "BATCH", "FAMILY", "MegakernelBrief", "OUTPUT_CAP", "PG19", "PREFILL_OUTPUT_CAP", "Plan", "assemble",
           "check", "plan", "strata"]
