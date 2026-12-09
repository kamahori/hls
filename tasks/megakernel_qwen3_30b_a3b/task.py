"""megakernel_qwen3_30b_a3b -- a batch-1 megakernel decode server for Qwen3-30B-A3B on one B200.

MegaBench's ``moe-step-qwen3-30b-a3b-b1-s128`` with the checkpoint's real weights, served end to
end (``tasks/megakernel_common`` has the shape every megakernel task shares).

A mixture of experts: 128 experts per layer, 8 routed per token, so a batch-1 decode step reads
about 3.3B of the 30.5B parameters (6.6 GB of bf16) and the rest of the 61 GB stays cold. The
megakernel has to fuse routing -- top-8 over the router's logits, then the eight experts'
gathered GEMVs and their weighted sum -- inside the same launch as attention. The KV cache is
96 KiB per token (48 layers x 4 KV heads x 128 x 2 x bf16), so it matches the active weights'
bytes at about 67,000 tokens: every stratum (512 to 30,720) is weight-bound, and the longer ones
put up to 45% of the step's bytes in the cache.

The base checkpoint, for the reason ``megakernel_qwen3_06b`` gives. The SLO budgets are
provisional, as there.
"""

from __future__ import annotations

from hls.launch_audit import LaunchBudget
from tasks.megakernel_common.builder import MegakernelConfig, megakernel_task

CONFIG = MegakernelConfig(
    task_id="megakernel_qwen3_30b_a3b",
    directory="megakernel_qwen3_30b_a3b",
    checkpoint="Qwen/Qwen3-30B-A3B-Base",
    revision="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
    arch="MoE",
    model_brief=(
        "- Qwen3-30B-A3B Base: a mixture-of-experts decoder, 48 layers, hidden 2,048, 32 query heads\n"
        "  and 4 KV heads of dimension 128 (grouped-query attention) with per-head RMSNorm on queries\n"
        "  and keys, RoPE theta 1,000,000. Every layer's MLP is 128 SwiGLU experts of width 768, of\n"
        "  which the router picks 8 per token (softmax over the router logits, top-8, renormalized),\n"
        "  with no shared expert. Untied embeddings over a 151,936-token vocabulary, bf16 weights,\n"
        "  30.5B parameters with 3.3B active per token. No chat template is used."),
    eos_token_id=151643,
    strata=(512, 4096, 16384, 30720),
    test_per_stratum=100,
    dev_per_stratum=25,
    tpot_ms=5.0,
    ttft_ms=80.0,
    ttft_ms_per_prefill_token=0.035,
    checkpoint_gib=60,
    launch_budget=LaunchBudget(per_token=1.0, per_request=8),
    build_memory_gib=192,
    eval_memory_gib=160,
)

_BUILT = megakernel_task(CONFIG)
TASK = _BUILT.TASK
ARTIFACT = _BUILT.ARTIFACT
IMAGES = _BUILT.IMAGES
CONTRACT = _BUILT.CONTRACT
LAUNCH_BUDGET = _BUILT.LAUNCH_BUDGET

__all__ = ["ARTIFACT", "CONFIG", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
