"""``StepLatencySLO``: each call's measured step time against its op's budget.

``CallLatencySLO`` with the call's latency read from the reply rather than the harness's clock:
``r = step_ms / budget_ms(op)``, ``step_ms`` being the host's wall time of the submission's step
between two device-wide synchronizations (``hls.step.protocol``). Moving the request and reply
over http is the harness's cost, not the step's, so it is left out. Unscored ops (a session's
setup) join the next call's unit as in ``CallLatencySLO``; a call without a ``step_ms`` has no
ratio, which fails the run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hls.spec.workload import p99_ms_of
from hls.tensor.slo import CallLatencySLO, _op

if TYPE_CHECKING:
    from hls.core.score import SLOResult
    from hls.core.trace import Trace, TraceEvent
    from hls.spec.workload import Workload


def step_ms(ev: "TraceEvent") -> float | None:
    """The step time the reply reports, or None for a failed call or a reply without one."""
    if ev.response is None or ev.error or ev.t_recv is None:
        return None
    ms = ev.response.output.metadata.get("step_ms")
    return float(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) else None


class StepLatencySLO(CallLatencySLO):
    """Per-call step time against a per-op budget (module docstring)."""

    def describe(self) -> str:
        if not self.op_targets_ms:
            return f"step time against {self.target_ms:.4g} ms (per call)"
        per = ", ".join(f"{op} {ms:.4g} ms" for op, ms in sorted(self.op_targets_ms.items()))
        return f"step time against a per-op budget ({per})"

    def _meets(self, ev: "TraceEvent") -> bool:
        ms = step_ms(ev)
        return ms is not None and ms < self.budget_ms(ev)

    def _r(self, ev: "TraceEvent") -> float | None:
        ms = step_ms(ev)
        return None if ms is None else ms / self.budget_ms(ev)

    def apply(self, trace: "Trace", workload: "Workload") -> "SLOResult":
        """``CallLatencySLO.apply``, its p99 read from the step times (the wall time of a call,
        http included, kept as ``p99_call_ms``)."""
        result = super().apply(trace, workload)
        steps = [ms for ev in trace.events if _op(ev) not in self.unscored_ops and (ms := step_ms(ev)) is not None]
        diag = {**result.diagnostics, "p99_call_ms": result.diagnostics.get("p99_ms"),
                "p99_ms": p99_ms_of([ms / 1000.0 for ms in steps])}
        return result.model_copy(update={"diagnostics": diag})


__all__ = ["StepLatencySLO", "step_ms"]
