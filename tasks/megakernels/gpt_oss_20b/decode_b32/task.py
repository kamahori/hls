"""gpt_oss_20b served under decode_b32 (tasks/megakernels; written by scripts/generate_megakernel_tasks.py)."""

from tasks.megakernels.common.builder import megakernel_task
from tasks.megakernels.common.models import MODELS
from tasks.megakernels.common.shapes import SHAPES

_BUILT = megakernel_task(MODELS["gpt_oss_20b"], SHAPES["decode_b32"])
TASK = _BUILT.TASK
ARTIFACT = _BUILT.ARTIFACT
IMAGES = _BUILT.IMAGES
CONTRACT = _BUILT.CONTRACT
LAUNCH_BUDGET = _BUILT.LAUNCH_BUDGET

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
