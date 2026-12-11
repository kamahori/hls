"""mistral_small4_119b / fp8_eagle_b1_s2k (tasks/megakernels; written by scripts/generate_megakernel_tasks.py from bundle.json)."""

from tasks.megakernels.common.assemble import load

TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET = load(__file__)

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
