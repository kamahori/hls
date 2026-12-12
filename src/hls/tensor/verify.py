"""The tensor-step correctness gates.

``TensorToleranceVerifier`` hands the reference engine the inputs of every call the drive sent --
all of them, failed calls included, so a stateful reference replays each session as the server saw
it -- and compares each call's output tensors with the reference's, output by output, against
that output's ``Tolerance`` (``hls.tensor.compare``). The run passes when every answered call
passes and every output with a ``mean_rel_l2`` bar keeps its mean relative L2 error over the
run's calls under it; a call that failed is the scorer's to refuse (it has no latency), not this
gate's.

``TensorMetric`` is a ``RolloutMetric`` over the outputs a reply carries, for the domain metric a
``ReferenceRelativeVerifier`` holds to the reference's own score (``metric_vs_reference``): a
function of the output tensors and the call's ground truth, named by its dotted path so the
config stays serializable.
"""

from __future__ import annotations

import importlib
from typing import ClassVar

from hls.core.capabilities import Generate
from hls.core.payloads import Envelope, TensorsPayload
from hls.core.verdict import MetricResult, PerEventVerdict, Verdict
from hls.reference.references import Reference
from hls.tensor.compare import Tolerance, compare
from hls.verify.base import ArtifactRollout, EngineAccessor, RolloutMetric, Verifier

#: Calls a verdict names in full among those that failed.
SHOWN = 5


def tensors_of(env: Envelope | None) -> dict:
    p = env.first_of("tensors") if env is not None else None
    return p.tensors if isinstance(p, TensorsPayload) else {}


class TensorToleranceVerifier(Verifier):
    """Every answered call's outputs within tolerance of the reference's (module docstring)."""

    requires: ClassVar[frozenset] = frozenset({Generate})
    accepts: ClassVar[frozenset[str]] = frozenset({"tensors"})

    reference: Reference
    #: Per output name; an output not named gets ``default``.
    tolerances: dict[str, Tolerance] = {}
    default: Tolerance = Tolerance()
    #: Outputs the reference returns that the gate does not compare (a diagnostic, say).
    ignore: tuple[str, ...] = ()

    def tolerance(self, name: str) -> Tolerance:
        return self.tolerances.get(name, self.default)

    async def verify(self, engine: EngineAccessor) -> Verdict:
        events = list(engine[ArtifactRollout])
        ref_outs = await engine[Generate]([e.input for e in events])
        per_event: dict[str, bool] = {}
        event_diag: dict[str, dict] = {}
        rationale: dict[str, str] = {}
        worst: dict[str, dict] = {}
        rel_l2s: dict[str, list[float]] = {}
        n_compared = 0
        for ev, ref in zip(events, ref_outs):
            if ev.response is None or ev.error:
                continue
            art_t, ref_t = tensors_of(ev.response.output), tensors_of(ref)
            diag: dict[str, dict] = {}
            reasons: list[str] = []
            for name, want in ref_t.items():
                if name in self.ignore:
                    continue
                got = art_t.get(name)
                if got is None:
                    diag[name] = {"passed": False, "reason": "missing"}
                    reasons.append(f"{name}: missing")
                    continue
                d = compare(got, want, self.tolerance(name))
                diag[name] = d
                if isinstance(d.get("rel_l2"), float):
                    rel_l2s.setdefault(name, []).append(d["rel_l2"])
                if not d["passed"]:
                    reasons.append(f"{name}: {d['reason']}")
                w = worst.setdefault(name, {})
                for k in ("rel_l2", "row_err_max", "bad_rows", "mismatch", "max_abs"):
                    if isinstance(d.get(k), float):
                        w[k] = max(w.get(k, 0.0), d[k])
            n_compared += 1
            per_event[ev.request_id] = not reasons
            event_diag[ev.request_id] = diag
            if reasons:
                rationale[ev.request_id] = "; ".join(reasons)
        failed = [rid for rid, ok in per_event.items() if not ok]
        means = {name: sum(v) / len(v) for name, v in rel_l2s.items() if v}
        over_mean = {name: f"mean relative L2 error over the run {means[name]:.3g} > {self.tolerance(name).mean_rel_l2:.3g}"
                     for name in means if self.tolerance(name).mean_rel_l2 is not None
                     and means[name] > self.tolerance(name).mean_rel_l2}  # type: ignore[operator]
        passed = n_compared > 0 and not failed and not over_mean
        return Verdict(
            passed=passed, per_event=per_event, failure_mode=None if passed else "correctness",
            diagnostics={"n_compared": n_compared, "n_failed": len(failed), "worst": worst,
                         "tolerances": {k: v.describe() for k, v in self.tolerances.items()},
                         "failed": {rid: rationale[rid] for rid in failed[:SHOWN]},
                         "mean_rel_l2": means, **({"run_failed": over_mean} if over_mean else {}),
                         **({} if n_compared else {"reason": "no call was answered"})},
            event_diagnostics=event_diag, event_rationale=rationale)


def _resolve(path: str):
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


class TensorMetric(RolloutMetric):
    """A domain metric over each call's output tensors: ``fn(outputs, ground_truth, **kwargs)
    -> float`` (higher is better), named ``"package.module:function"``; the run's value is the
    mean over calls."""

    fn: str
    kwargs: dict = {}

    def score(self, events: list) -> MetricResult:
        f = _resolve(self.fn)
        per: dict[str, PerEventVerdict] = {}
        for ev in events:
            out = ev.response.output if ev.response is not None else None
            if out is None or getattr(ev, "error", None):
                per[ev.request_id] = PerEventVerdict(passed=False, score=0.0, rationale="no reply")
                continue
            try:
                v = float(f(tensors_of(out), ev.ground_truth, **self.kwargs))
            except Exception as e:  # noqa: BLE001 -- a malformed reply scores zero, with the reason
                per[ev.request_id] = PerEventVerdict(passed=False, score=0.0, rationale=f"{type(e).__name__}: {e}")
                continue
            per[ev.request_id] = PerEventVerdict(passed=True, score=v)
        vals = [p.score or 0.0 for p in per.values()]
        return MetricResult(value=sum(vals) / len(vals) if vals else 0.0, per_event=per)


__all__ = ["TensorMetric", "TensorToleranceVerifier", "tensors_of"]
