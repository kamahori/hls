"""The kernel-launch audit: how many GPU kernels a served submission ran per request.

A megakernel task holds its submission to a launch budget: one kernel per decode step,
plus a small allowance per request for prefill. The audit measures it from inside the
served container with a CUPTI injection library (``injection/hls_launch_audit.c``) that
the drive stage loads into the submission's process through ``CUDA_INJECTION64_PATH``.
The library records every kernel the GPU executed -- launched from the host, from a CUDA
graph, or from the device -- with its start and end on ``CLOCK_MONOTONIC``, the clock the
driver stamps ``TraceEvent.t_send``/``t_recv`` with (``hls.spec.drivers.harness_now``),
so each kernel falls into the request window it ran in.

``records`` reads what the library wrote; ``budget`` declares the budget and grades a
trace against the records. Nothing here needs a GPU.
"""

from hls.launch_audit.budget import LaunchAuditResult, LaunchBudget, evaluate
from hls.launch_audit.records import AuditRecords, load_audit

__all__ = ["AuditRecords", "LaunchAuditResult", "LaunchBudget", "evaluate", "load_audit"]
