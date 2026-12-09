"""megakernel_qwen3_06b -- a batch-1 megakernel decode server for Qwen3-0.6B on one B200.

MegaBench's ``dense-step-qwen3-06b-b1-s128`` with the checkpoint's real weights, served end to
end: the agent builds a ``/v1/completions`` server whose decode loop is one kernel launch per
token, HLS drives it one request at a time over four prompt-length strata and grades it with
the token-faithfulness gate, the launch audit and its speedup over stock vLLM
(``tasks/megakernel_common``).

Qwen3-0.6B is where a megakernel pays most: its 1.2 GB of weights stream in about 0.15 ms on a
B200, so a decode step built from hundreds of kernel launches is bound by their overheads, not by
memory. Its KV cache is 112 KiB per token (28 layers x 8 KV heads x 128 x 2 x bf16), so the
cache matches the weights' bytes at about 10,700 tokens: the strata put prompts well below that
crossover (512), near it (4,096) and well past it (16,384 and 30,720), where attention over the
cache dominates the step.

The base checkpoint rather than the instruct one, because the prompts are raw document text:
a base model continues prose and rarely ends a reply early, so most replies decode all 256
tokens and TPOT is measured over the whole cap.

The SLO budgets are provisional, sized from a vLLM estimate on a B200; they set only the scale
of the per-request ratio (the score is relative to vLLM's own), and a profile of the baseline
replaces them before a scored run.
"""

from __future__ import annotations

from hls.launch_audit import LaunchBudget
from tasks.megakernel_common.builder import MegakernelConfig, megakernel_task

CONFIG = MegakernelConfig(
    task_id="megakernel_qwen3_06b",
    directory="megakernel_qwen3_06b",
    checkpoint="Qwen/Qwen3-0.6B-Base",
    revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    arch="TX",
    model_brief=(
        "- Qwen3-0.6B Base: a dense decoder, 28 layers, hidden 1,024, 16 query heads and 8 KV heads of\n"
        "  dimension 128 (grouped-query attention) with per-head RMSNorm on queries and keys, RoPE\n"
        "  theta 1,000,000, SwiGLU MLP of width 3,072, tied input and output embeddings over a\n"
        "  151,936-token vocabulary, bf16 weights. No chat template is used."),
    eos_token_id=151643,
    strata=(512, 4096, 16384, 30720),
    test_per_stratum=100,
    dev_per_stratum=25,
    tpot_ms=3.0,
    ttft_ms=40.0,
    ttft_ms_per_prefill_token=0.018,
    checkpoint_gib=2,
    launch_budget=LaunchBudget(per_token=1.0, per_request=8),
    build_memory_gib=64,
    eval_memory_gib=64,
)

_BUILT = megakernel_task(CONFIG)
TASK = _BUILT.TASK
ARTIFACT = _BUILT.ARTIFACT
IMAGES = _BUILT.IMAGES
CONTRACT = _BUILT.CONTRACT
LAUNCH_BUDGET = _BUILT.LAUNCH_BUDGET

__all__ = ["ARTIFACT", "CONFIG", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
