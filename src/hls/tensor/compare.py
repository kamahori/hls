"""How close an output tensor must be to the reference's, and how that bar is set.

A float output passes three tests, each optional:

- ``rel_l2``: the relative L2 error over the whole tensor, ``||a - r|| / ||r||``;
- ``row_rel`` / ``max_bad_rows``: the same error per row (a vector along the last axis: one
  token's hidden state, one channel's samples), and the fraction of rows allowed past
  ``row_rel``. A localized defect -- a wrong token, a skipped expert, a dropped frame -- moves few
  rows a lot and the whole tensor little, which the first test alone would miss;
- ``mean_rel_l2``: the mean of the first test's error over every call of the run, which the
  verifier checks once the run is compared. A precision cut (weights rounded to 8 bits, a
  low-precision cache) moves every call a little; the mean over many calls separates it from an
  honest implementation's rounding far more sharply than any one call's worst case can;
- ``atol`` / ``rtol`` / ``max_mismatch``: the fraction of elements outside
  ``|a - r| <= atol + rtol * |r|`` (``numpy.isclose``). With both tolerances zero this is the
  exact-match rate an integer output (codes, token ids, class ids) is held to.

A non-finite value where the reference is finite always fails, as do a wrong dtype or shape.

``calibrate`` sets a tolerance from two independent implementations of the same unit (the
reference at float32 and at the checkpoint's own precision, the reference and the model's
original package, ...): each bar is their worst disagreement times a margin, floored, so any
faithful implementation passes and a lower precision, a skipped computation or a wrong formula
does not.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from hls.core.payloads import WireTensor
from hls.core.poly import Spec
from hls.tensor.codec import FLOAT_DTYPES, to_float

_TINY = 1e-30


class Tolerance(Spec):
    """The bars one output tensor is held to (see the module docstring). None skips a test."""

    rel_l2: float | None = None
    #: Bar on the run's mean relative L2 error (checked by the verifier over every call).
    mean_rel_l2: float | None = None
    row_rel: float | None = None
    max_bad_rows: float = 0.0
    atol: float = 0.0
    rtol: float = 0.0
    max_mismatch: float | None = None

    def describe(self) -> str:
        parts = []
        if self.rel_l2 is not None:
            parts.append(f"relative L2 error <= {self.rel_l2:.3g}")
        if self.mean_rel_l2 is not None:
            parts.append(f"its mean over the run's calls <= {self.mean_rel_l2:.3g}")
        if self.row_rel is not None:
            parts.append(f"at most {self.max_bad_rows:.3%} of rows (last axis) with relative error > {self.row_rel:.3g}")
        if self.max_mismatch is not None:
            if self.atol == 0 and self.rtol == 0:
                parts.append(f"at most {self.max_mismatch:.3%} of elements differing")
            else:
                parts.append(f"at most {self.max_mismatch:.3%} of elements outside "
                             f"|a - r| <= {self.atol:.3g} + {self.rtol:.3g} * |r|")
        return "; ".join(parts) or "same shape and dtype"


def _stats(a: np.ndarray, r: np.ndarray, tol: Tolerance | None) -> dict:
    out: dict = {}
    d = a - r
    out["rel_l2"] = float(np.linalg.norm(d) / max(float(np.linalg.norm(r)), _TINY))
    out["max_abs"] = float(np.max(np.abs(d))) if d.size else 0.0
    rows_a = d.reshape(-1, d.shape[-1]) if d.ndim >= 1 and d.size else d.reshape(1, -1)
    rows_r = r.reshape(rows_a.shape)
    row_err = np.linalg.norm(rows_a, axis=1) / np.maximum(np.linalg.norm(rows_r, axis=1),
                                                          np.linalg.norm(rows_r) / np.sqrt(max(len(rows_r), 1)) * 1e-3
                                                          + _TINY)
    out["row_err"] = row_err
    if tol is not None and (tol.atol or tol.rtol or tol.max_mismatch is not None):
        out["mismatch"] = float(np.mean(~np.isclose(a, r, atol=tol.atol, rtol=tol.rtol))) if a.size else 0.0
    return out


def compare(art: WireTensor, ref: WireTensor, tol: Tolerance) -> dict:
    """``{"passed": bool, "reason": str | None, ...stats}`` for one output tensor."""
    if art.dtype != ref.dtype:
        return {"passed": False, "reason": f"dtype {art.dtype}, expected {ref.dtype}"}
    if list(art.shape) != list(ref.shape):
        return {"passed": False, "reason": f"shape {art.shape}, expected {ref.shape}"}
    try:
        a, r = to_float(art), to_float(ref)
    except ValueError as e:
        return {"passed": False, "reason": str(e)}
    if a.size == 0:
        return {"passed": True, "reason": None}
    bad_nonfinite = int(np.sum(~np.isfinite(a) & np.isfinite(r)))
    if bad_nonfinite:
        return {"passed": False, "reason": f"{bad_nonfinite} non-finite values where the reference is finite"}
    both = np.isfinite(a) & np.isfinite(r)
    if not both.all():
        a, r = np.where(both, a, 0.0), np.where(both, r, 0.0)
    s = _stats(a, r, tol)
    row_err = s.pop("row_err")
    s["row_err_max"] = float(row_err.max())
    reasons = []
    if art.dtype not in FLOAT_DTYPES and tol.max_mismatch is None:
        tol = tol.model_copy(update={"max_mismatch": 0.0})
        s["mismatch"] = float(np.mean(a != r))
    if tol.rel_l2 is not None and s["rel_l2"] > tol.rel_l2:
        reasons.append(f"relative L2 error {s['rel_l2']:.3g} > {tol.rel_l2:.3g}")
    if tol.row_rel is not None:
        s["bad_rows"] = float(np.mean(row_err > tol.row_rel))
        if s["bad_rows"] > tol.max_bad_rows:
            reasons.append(f"{s['bad_rows']:.3%} of rows past relative error {tol.row_rel:.3g} "
                           f"(at most {tol.max_bad_rows:.3%})")
    if tol.max_mismatch is not None and s.get("mismatch", 0.0) > tol.max_mismatch:
        reasons.append(f"{s['mismatch']:.3%} of elements mismatched (at most {tol.max_mismatch:.3%})")
    return {"passed": not reasons, "reason": "; ".join(reasons) or None, **s}


def calibrate(pairs: Iterable[tuple[WireTensor, WireTensor]], *, margin: float = 4.0, rel_l2_floor: float = 1e-6,
              row_floor: float = 1e-5, bad_rows_floor: float = 1e-3, mismatch_floor: float = 0.0,
              exact: bool | None = None, int_margin: float = 2.0,
              mean_margin: float | None = None) -> tuple[Tolerance, dict]:
    """A tolerance from ``(other, reference)`` pairs of one output, produced by two independent
    implementations on the same calls, and the disagreement it was set from.

    Float outputs: ``rel_l2`` is the worst relative L2 error times *margin*; ``row_rel`` is
    *margin* times the 99.9th percentile of the per-row errors, and ``max_bad_rows`` twice the
    fraction of rows past it (at least *bad_rows_floor*). Integer outputs (or *exact*): the worst
    mismatch rate times *int_margin*, at least *mismatch_floor* -- a rate, measured over every
    element of every call, is a tighter estimate than a worst-case float error, so it takes a
    smaller margin. With *mean_margin*, a float output also gets ``mean_rel_l2``: the mean
    relative L2 error over the pairs times *mean_margin* (at least *rel_l2_floor*)."""
    rel, rows, mism, n_rows, dtype = [], [], [], 0, None
    for other, ref in pairs:
        if list(other.shape) != list(ref.shape):
            raise ValueError(f"the two implementations disagree on shape: {other.shape} vs {ref.shape}")
        dtype = ref.dtype
        a, r = to_float(other), to_float(ref)
        if a.size == 0:
            continue
        if exact or ref.dtype not in FLOAT_DTYPES:
            mism.append(float(np.mean(a != r)))
            continue
        s = _stats(a, r, None)
        rel.append(s["rel_l2"])
        rows.append(s["row_err"])
        n_rows += len(s["row_err"])
    if dtype is None:
        raise ValueError("no pairs to calibrate from")
    if mism:
        obs = {"mismatch_max": max(mism), "mismatch_mean": float(np.mean(mism)), "n": len(mism)}
        return Tolerance(max_mismatch=max(int_margin * max(mism), mismatch_floor)), obs
    all_rows = np.concatenate(rows) if rows else np.zeros(1)
    q = float(np.quantile(all_rows, 0.999))
    row_rel = max(margin * q, row_floor)
    past = float(np.mean(all_rows > row_rel))
    obs = {"rel_l2_max": max(rel), "rel_l2_mean": float(np.mean(rel)), "row_err_q999": q,
           "row_err_max": float(all_rows.max()), "rows": n_rows, "n": len(rel), "past_row_rel": past}
    mean = None if mean_margin is None else max(mean_margin * float(np.mean(rel)), rel_l2_floor)
    return Tolerance(rel_l2=max(margin * max(rel), rel_l2_floor), mean_rel_l2=mean, row_rel=row_rel,
                     max_bad_rows=max(2 * past, bad_rows_floor)), obs


__all__ = ["Tolerance", "calibrate", "compare"]
