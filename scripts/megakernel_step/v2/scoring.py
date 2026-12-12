"""Reference scoring arithmetic. Trusted capture and profile approval are external inputs."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import geometric_mean, mean, median

from .checks import Review


@dataclass(frozen=True)
class Rank:
    hbm_bytes: int
    bandwidth: float
    # (shared throughput resource, logical operation count, peak for that format)
    work: tuple[tuple[str, int, float], ...]


def _seconds(amount, rate):
    if type(amount) is not int or amount < 0 or not isfinite(rate) or rate <= 0:
        raise Review("invalid cost or rate")
    return amount / rate


def roofline(ranks, cuts=()):
    if not ranks or (len(ranks) > 1 and not cuts):
        raise Review("missing device or fabric profile")
    times = []
    for rank in ranks:
        resource = defaultdict(float)
        for name, ops, peak in rank.work:
            resource[name] += _seconds(ops, peak)
        if not resource or rank.hbm_bytes <= 0 or max(resource.values()) <= 0:
            raise Review("incomplete cost trace")
        times.append(max(_seconds(rank.hbm_bytes, rank.bandwidth), *resource.values()))
    times.extend(_seconds(size, bandwidth) for size, bandwidth in cuts)
    return max(times)


def attention_flops(heads, width, lengths, queries, *, window=None):
    """Equal QK and V widths. Sparse masks and trees use traced allowed pair counts."""
    if min(heads, width) <= 0 or (window is not None and window <= 0):
        raise Review("bad attention shape")
    pairs = 0
    for n, q in zip(lengths, queries, strict=True):
        if min(n, q) < 0:
            raise Review("negative length")
        allowed = q * n + q * (q + 1) // 2
        if window is not None:
            bounded = max(0, min(q, window - n))
            allowed = bounded * n + bounded * (bounded + 1) // 2 + (q - bounded) * window
        pairs += allowed
    return 4 * heads * width * pairs


@dataclass(frozen=True)
class Sample:
    seconds: float
    # None = missing evidence. Zero = observed idle rank. One entry per participating rank.
    launches: tuple[int, ...] | None
    synchronized: bool
    prohibited_activity: bool


@dataclass(frozen=True)
class Result:
    median_seconds: float
    p95_seconds: float
    baseline_speedup: float
    efficiency: float | None
    credit: float | None
    review: bool


def fixture(samples, *, rank_count, baseline_seconds, sol_seconds, correct, repeats=30):
    """Return zero on submission failure and None credit for a provisional cost model."""
    if not correct:
        return Result(0, 0, 0, None, 0, False)
    if rank_count <= 0 or len(samples) != repeats or repeats <= 0:
        raise Review("incomplete run")
    if not isfinite(baseline_seconds) or baseline_seconds <= 0:
        raise Review("missing baseline")
    if sol_seconds is not None and (not isfinite(sol_seconds) or sol_seconds <= 0):
        raise Review("invalid roofline")
    times = []
    violations = False
    for s in samples:
        if not s.synchronized or not isfinite(s.seconds) or s.seconds <= 0:
            raise Review("invalid timer")
        if (
            s.launches is None
            or len(s.launches) != rank_count
            or any(type(n) is not int or n < 0 for n in s.launches)
        ):
            raise Review("incomplete launch audit")
        violations |= s.prohibited_activity or any(n != 1 for n in s.launches)
        times.append(s.seconds)
    mid = median(times)
    p95 = sorted(times)[ceil(0.95 * repeats) - 1]
    raw = sol_seconds / mid if sol_seconds is not None else None
    credit = 0 if violations else None if raw is None else min(1.0, raw)
    return Result(mid, p95, baseline_seconds / mid, raw, credit, raw is not None and raw > 1.0)


def aggregate(eligible, credits):
    """Frozen {execution_hash: (family, model, fixture_count)} for ONE track."""
    if not eligible or credits.keys() - eligible.keys():
        raise Review("unknown or empty track")
    models = defaultdict(list)
    families = defaultdict(list)
    for task, (family, model, count) in eligible.items():
        scores = credits.get(task, ())
        if (
            count <= 0
            or len(scores) > count
            or any(v is None or not isfinite(v) or not 0 <= v <= 1 for v in scores)
        ):
            raise Review("invalid fixture credit")
        score = geometric_mean(scores) if len(scores) == count and all(scores) else 0
        models[family, model].append(score)
    for (family, _), values in models.items():
        families[family].append(mean(values))
    return mean(mean(values) for values in families.values())
