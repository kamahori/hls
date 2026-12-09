"""The launch budget a megakernel task declares, and the grading of a trace against it.

A request's window runs from the harness sending it (``t_send``) to the harness receiving
its last byte (``t_recv``). Every kernel that *started* in the window is charged to that
request. The window starts at the send, not at the first token, so kernels enqueued during
prefill for the decode steps that follow are charged too: a server that queues a whole
generation of device-driven graph replays up front gets no discount for doing so.

The budget is ``per_request * (1 + arrivals) + per_token * steps``: the allowance for prefill
and the first token, then ``per_token`` for each decode step the window saw. At batch 1,
``steps`` is the request's own tokens after the first. At a concurrency above one, a batched
step serves every request in flight, so the window also holds steps that advanced the others;
``steps`` is then the largest of the request's own count and, for each other request in flight,
the stream packets the harness received from it inside the window -- each packet is evidence of
at least one step. ``arrivals`` is the number of other requests the harness sent inside the
window, whose prefills run while this request decodes. On several GPUs each device is held to the budget on its own,
since a tensor- or expert-parallel megakernel runs one launch per step on every device. A persistent kernel launched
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

    def allowed(self, tokens: int, arrivals: int = 0, concurrent_steps: int = 0) -> float:
        return self.per_request * (1 + arrivals) + self.per_token * max(tokens - 1, concurrent_steps, 0)

    def describe(self) -> str:
        return (f"at most {self.per_request} kernels for its prefill and first token, plus "
                f"{self.per_token:g} per further decode step, on each GPU (plus {self.per_request} for "
                "every other request sent while it is in flight, whose prefill may run meanwhile)")


class RequestLaunches(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    tokens: int
    #: Kernels started in the window on the device that started the most.
    launched: int
    allowed: float
    device: int = 0


class LaunchAuditResult(BaseModel):
    """The verdict of one trace against its budget."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    #: Why it failed, each a sentence; empty when it passed.
    reasons: tuple[str, ...] = ()
    n_requests: int = 0
    n_tokens: int = 0
    n_launched: int = 0
    #: Kernels started in request windows per token served (on the busiest GPU of each window),
    #: the headline figure. Above one at a concurrency above one, where a batched step's kernel
    #: falls in every request's window.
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


def _packets_ns(event: Any) -> np.ndarray:
    response = getattr(event, "response", None)
    stamps = getattr(response, "packet_timestamps", None) if response is not None else None
    return np.sort(np.array([int(round(t * 1e9)) for t in stamps or ()], dtype=np.int64))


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

    # Per device: starts sorted, and the running maximum of end over them, so that for a window
    # [a, b] some kernel started before b is still running after a iff the largest end among
    # starts < b exceeds a.
    devices: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for device in np.unique(audit.records["device"]) if len(audit.records) else []:
        recs = audit.records[audit.records["device"] == device]
        devices[int(device)] = (recs["start_ns"], np.maximum.accumulate(recs["end_ns"]))

    events = sorted((e for e in events if getattr(e, "error", None) is None and e.t_recv is not None),
                    key=lambda e: e.t_send)
    sends = np.array([int(round(e.t_send * 1e9)) for e in events], dtype=np.int64)
    recvs = np.array([int(round(e.t_recv * 1e9)) for e in events], dtype=np.int64)
    packets = [_packets_ns(e) for e in events]
    longest = int((recvs - sends).max()) if len(events) else 0

    per_request: list[RequestLaunches] = []
    n_unobserved = 0
    for i, event in enumerate(events):
        lo, hi = int(sends[i]), int(recvs[i])
        arrivals = int(np.searchsorted(sends, hi, side="right") - np.searchsorted(sends, lo, side="right"))
        # Requests in flight during the window: sent before it closed, received after it opened.
        concurrent_steps = 0
        first_candidate = int(np.searchsorted(sends, lo - longest, side="left"))
        last_candidate = int(np.searchsorted(sends, hi, side="right"))
        for j in range(first_candidate, last_candidate):
            if j == i or recvs[j] < lo or len(packets[j]) == 0:
                continue
            seen = int(np.searchsorted(packets[j], hi, side="right") - np.searchsorted(packets[j], lo, side="left"))
            concurrent_steps = max(concurrent_steps, seen)
        tokens = _tokens(event)
        worst, worst_device, observed = 0, 0, False
        for device, (starts, running_end) in devices.items():
            first = int(np.searchsorted(starts, lo, side="left"))
            past = int(np.searchsorted(starts, hi, side="right"))
            launched = past - first
            observed = observed or launched > 0 or bool(past and running_end[past - 1] > lo)
            if launched > worst:
                worst, worst_device = launched, device
        if tokens and not observed:
            n_unobserved += 1
        per_request.append(RequestLaunches(request_id=event.request_id, tokens=tokens, launched=worst,
                                           allowed=budget.allowed(tokens, arrivals, concurrent_steps),
                                           device=worst_device))

    over = sorted((r for r in per_request if r.launched > r.allowed),
                  key=lambda r: r.launched / max(r.allowed, 1.0), reverse=True)
    if over:
        worst = over[0]
        reasons.append(f"{len(over)} of {len(per_request)} requests started more kernels than the "
                       f"budget allows ({budget.describe()}); the worst, {worst.request_id}, started "
                       f"{worst.launched} on GPU {worst.device} for {worst.tokens} tokens against {worst.allowed:g}")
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
