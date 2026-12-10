"""nemotron3_nano_30b_a3b / bf16_b512_s2k (tasks/megakernels; written by scripts/generate_megakernel_tasks.py from bundle.json)."""

from tasks.megakernels.common.assemble import load

TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET = load(__file__)

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
