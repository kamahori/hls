"""The launch budget a megakernel task declares, and the grading of a trace against it.

A request's window runs from the harness sending it (``t_send``) to the harness receiving
its last byte (``t_recv``). Every kernel that *started* in the window is charged to that
request. The window starts at the send, not at the first token, so kernels enqueued during
prefill for the decode steps that follow are charged too: a server that queues a whole
generation of device-driven graph replays up front gets no discount for doing so.

The budget is ``per_request + per_token * (tokens - 1)``: the allowance for prefill and the
first token, then ``per_token`` for each further decode step. A persistent kernel launched
once (at startup, say) and serving every request starts in no window and is charged
nothing, which is what a megakernel is; it is then the kernel *running* through the
window that shows the GPU did the work. A request that produced tokens with no kernel
started or running in its window means the audit missed the process that served it (the
library was not loaded there, or was unloaded), and fails closed.

The audit applies to the contestant's submission only. A measured baseline or a
calibration pool member is a production serving stack that launches hundreds of kernels
per token by design; it is graded on the correctness gate and never on this budget.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hls.launch_audit.records import AuditRecords

#: The zero reason a run over its budget scores with (MegaBench's word for it).
NON_MEGAKERNEL = "non_megakernel"
#: How many over-budget requests a result names.
SHOWN_REQUESTS = 10


class LaunchBudget(BaseModel):
    """Kernels a submission may run per request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Kernels each decode step after the first token may start.
    per_token: float = Field(default=1.0, ge=0.0)
    #: Kernels a request may start for its prefill and first token, beside the decode steps.
    per_request: int = Field(default=8, ge=0)

    def allowed(self, tokens: int) -> float:
        return self.per_request + self.per_token * max(tokens - 1, 0)

    def describe(self) -> str:
        return (f"at most {self.per_request} kernels for its prefill and first token, plus "
                f"{self.per_token:g} per further decode step")


class RequestLaunches(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    tokens: int
    launched: int
    allowed: float


class LaunchAuditResult(BaseModel):
    """The verdict of one trace against its budget."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    #: Why it failed, each a sentence; empty when it passed.
    reasons: tuple[str, ...] = ()
    n_requests: int = 0
    n_tokens: int = 0
    n_launched: int = 0
    #: Kernels started in request windows per token served, the headline figure.
    launches_per_token: float | None = None
    #: The requests over budget, worst first, at most ``SHOWN_REQUESTS``.
    over_budget: tuple[RequestLaunches, ...] = ()
    n_over_budget: int = 0
    #: Requests that produced tokens with no kernel started or running in their window.
    n_unobserved: int = 0

    @property
    def zero_reason(self) -> str | None:
        return None if self.passed else NON_MEGAKERNEL


def _tokens(event: Any) -> int:
    response = getattr(event, "response", None)
    ids = getattr(response, "token_ids", None) if response is not None else None
    return len(ids) if ids else 0


def evaluate(budget: LaunchBudget, events: Iterable[Any], audit: AuditRecords) -> LaunchAuditResult:
    """Grade the trace *events* against *budget* on the kernels in *audit*.

    Reads ``request_id``, ``t_send``, ``t_recv``, ``error`` and ``response.token_ids`` off each
    event. A failed request is not graded here (it already fails the run on the SLO gate)."""
    reasons: list[str] = []
    if not audit.processes:
        reasons.append("the launch audit recorded no process: the injection library never loaded "
                       "in the served container, so no launch was counted")
    if audit.dropped:
        reasons.append(f"CUPTI dropped {audit.dropped} kernel records, so every count is a lower bound")
    if audit.overflowed:
        reasons.append(f"processes {sorted(set(audit.overflowed))} reached the audit's record cap")
    if audit.malformed:
        reasons.append(f"the audit files are malformed: {', '.join(audit.malformed[:5])}")

    starts = audit.starts
    ends = audit.ends
    # The running maximum of end over records sorted by start: for a window [a, b], some kernel
    # started before b is still running after a iff the largest end among starts < b exceeds a.
    running_end = np.maximum.accumulate(ends) if len(ends) else ends

    per_request: list[RequestLaunches] = []
    n_unobserved = 0
    for event in events:
        if getattr(event, "error", None) is not None or event.t_recv is None:
            continue
        lo = int(round(event.t_send * 1e9))
        hi = int(round(event.t_recv * 1e9))
        first = int(np.searchsorted(starts, lo, side="left"))
        past = int(np.searchsorted(starts, hi, side="right"))
        launched = past - first
        tokens = _tokens(event)
        if tokens and launched == 0 and not (past and running_end[past - 1] > lo):
            n_unobserved += 1
        per_request.append(RequestLaunches(request_id=event.request_id, tokens=tokens,
                                           launched=launched, allowed=budget.allowed(tokens)))

    over = sorted((r for r in per_request if r.launched > r.allowed),
                  key=lambda r: r.launched / max(r.allowed, 1.0), reverse=True)
    if over:
        worst = over[0]
        reasons.append(f"{len(over)} of {len(per_request)} requests started more kernels than the "
                       f"budget allows ({budget.describe()}); the worst, {worst.request_id}, started "
                       f"{worst.launched} for {worst.tokens} tokens against {worst.allowed:g}")
    if n_unobserved:
        reasons.append(f"{n_unobserved} requests produced tokens with no kernel started or running "
                       "in their window: the audit did not see the process that served them")

    n_tokens = sum(r.tokens for r in per_request)
    n_launched = sum(r.launched for r in per_request)
    return LaunchAuditResult(
        passed=not reasons, reasons=tuple(reasons), n_requests=len(per_request),
        n_tokens=n_tokens, n_launched=n_launched,
        launches_per_token=(n_launched / n_tokens) if n_tokens else None,
        over_budget=tuple(over[:SHOWN_REQUESTS]), n_over_budget=len(over), n_unobserved=n_unobserved)


__all__ = ["LaunchAuditResult", "LaunchBudget", "NON_MEGAKERNEL", "RequestLaunches", "evaluate"]
