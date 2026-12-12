"""granite31_1b_a400m / step_bf16_prefill_b1_s32k (tasks/megakernels; written by scripts/generate_megakernel_tasks.py from bundle.json)."""

from tasks.megakernels.common.assemble import load

TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET = load(__file__)

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
