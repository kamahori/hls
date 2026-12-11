"""``CallLatencySLO``: each tensor-step call's latency against its op's budget.

A call's ratio is ``r = (t_recv - t_send) / budget_ms(op)``, the unary ``RequestLatencySLO``'s
with a budget per op (a prefill and a decode call of one unit cost very different amounts). A
``SloLatencyScorer`` means ``log(1 / r)`` over the calls and subtracts the baseline's mean, so the
score is the geometric mean over calls of the speedup over the baseline; the budgets only set the
scale of ``r``.

Ops in ``unscored_ops`` (a session's setup: loading a prefix state, a warm-up) are not priced:
such a call joins the unit of the next call of its session, whose own latency alone is its unit's
ratio. A session that ends on an unscored call leaves a unit with no ratio, which fails the run, as
does any call that failed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hls.core.score import SLOResult
from hls.spec.workload import RequestLatencySLO, p99_ms_of

if TYPE_CHECKING:
    from hls.core.trace import Trace, TraceEvent
    from hls.spec.workload import Workload


def _op(ev: "TraceEvent") -> str:
    meta = ev.input.metadata if ev.input is not None else {}
    return str(meta.get("op", ""))


class CallLatencySLO(RequestLatencySLO):
    """Per-call latency against a per-op budget (module docstring). ``target_ms`` is the budget of
    an op ``op_targets_ms`` does not name."""

    op_targets_ms: dict[str, float] = {}
    unscored_ops: frozenset[str] = frozenset()

    def describe(self) -> str:
        if not self.op_targets_ms:
            return f"call latency against {self.target_ms:.4g} ms (per call)"
        per = ", ".join(f"{op} {ms:.4g} ms" for op, ms in sorted(self.op_targets_ms.items()))
        return f"call latency against a per-op budget ({per})"

    def budget_ms(self, ev: "TraceEvent") -> float:
        return float(self.op_targets_ms.get(_op(ev), self.target_ms))

    def _meets(self, ev: "TraceEvent") -> bool:
        if ev.response is None or ev.error or ev.t_recv is None:
            return False
        return (ev.t_recv - ev.t_send) * 1000.0 < self.budget_ms(ev)

    def _r(self, ev: "TraceEvent") -> float | None:
        if ev.response is None or ev.error or ev.t_recv is None:
            return None
        return (ev.t_recv - ev.t_send) * 1000.0 / self.budget_ms(ev)

    def censored_ratio(self, unit_events: "list[TraceEvent]", t_end: float) -> float | None:
        ev = unit_events[-1]
        t_start = ev.t_planned_send if ev.t_planned_send is not None else ev.t_send
        if ev.failure is not None:
            t_stop = ev.failure.t_abandoned
        elif ev.t_recv is not None:
            t_stop = ev.t_recv
        else:
            t_stop = t_end
        return max(1.0, (t_stop - t_start) * 1000.0 / self.budget_ms(ev))

    def units(self, trace: "Trace") -> "dict[str, list[TraceEvent]]":
        """One unit per scored call, keyed by its request id, holding the unscored calls of its
        session that came just before it."""
        out: dict[str, list] = {}
        sessions: dict[str, list] = {}
        for ev in trace.events:
            sessions.setdefault(ev.session_id or ev.request_id, []).append(ev)
        for evs in sessions.values():
            held: list = []
            for ev in sorted(evs, key=lambda e: (e.turn_index if e.turn_index is not None else 0)):
                held.append(ev)
                if _op(ev) not in self.unscored_ops:
                    out[ev.request_id] = held
                    held = []
            if held:
                out[held[-1].request_id] = held
        return out

    def apply(self, trace: "Trace", workload: "Workload") -> SLOResult:
        units = self.units(trace)
        ratios: dict[str, float] = {}
        credit: dict[str, float] = {}
        for key, evs in units.items():
            last = evs[-1]
            ok = all(e.response is not None and not e.error and e.t_recv is not None for e in evs)
            r = self._r(last) if ok and _op(last) not in self.unscored_ops else None
            if r is not None:
                ratios[key] = r
            for e in evs:
                credit[e.request_id] = 1.0 if (r is not None and r < 1.0) else 0.0
        n = len(units)
        scored = [e for evs in units.values() for e in evs[-1:] if _op(e) not in self.unscored_ops]
        lat = [e.t_recv - e.t_send for e in scored if e.t_recv is not None and not e.error]
        return SLOResult(
            aggregate_passed=True, per_event_ratio=ratios, per_event_credit=credit,
            diagnostics={"p99_ms": p99_ms_of(lat), "n_units": n, "n_priced": len(ratios),
                         "n_missing": n - len(ratios), "budgets_ms": dict(self.op_targets_ms) or self.target_ms})


__all__ = ["CallLatencySLO"]
