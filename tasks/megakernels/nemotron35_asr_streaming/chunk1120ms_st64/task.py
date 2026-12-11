"""nemotron35_asr_streaming / chunk1120ms_st64 (tasks/megakernels; written by scripts/generate_megakernel_tasks.py from bundle.json)."""

from tasks.megakernels.common.assemble import load

TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET = load(__file__)

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
