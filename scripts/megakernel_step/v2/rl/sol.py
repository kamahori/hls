"""Frozen single-GB300 cost model and SOL credit. No candidate profiling inputs."""

import math
import statistics

from ..checks import Review
from ..schema import digest
from ..scoring import Rank, roofline

SCHEME = "sol.gb300.v1"
# NVIDIA Blackwell Ultra datasheet, individual GB300 GPU. Dense BF16 = half sparse.
HARDWARE = dict(
    device="NVIDIA GB300",
    hbm_Bps=8_000_000_000_000,
    fp32_ops=80_000_000_000_000,
    bf16_ops=2_500_000_000_000_000,
)
REPEATS = 30
FIELDS = {"weights", "io", "kv", "bf16", "fp32"}


def sol_ns(cost):
    """Streaming bytes and logical operations per individual inference call."""
    if (
        not isinstance(cost, dict)
        or set(cost) != FIELDS
        or any(type(n) is not int or n < 0 for n in cost.values())
        or not cost["weights"]
        or not cost["io"]
    ):
        raise Review("invalid SOL cost")
    rank = Rank(
        cost["weights"] + cost["kv"] + cost["io"],
        HARDWARE["hbm_Bps"],
        (
            ("tensor", cost["bf16"], HARDWARE["bf16_ops"]),
            ("scalar", cost["fp32"], HARDWARE["fp32_ops"]),
        ),
    )
    return 1e9 * roofline([rank])


def validate(d, gate, baseline, profile):
    """Bind the entire cost table to the pinned measurement and all grading splits."""
    if (
        baseline.get("key") != d.key
        or baseline.get("gate") != digest(gate)
        or baseline.get("track") != "cuda-device.v1"
        or baseline.get("warmups") != 5
        or baseline.get("repeats") != REPEATS
        or baseline.get("device") != HARDWARE["device"]
        or profile.get("scheme") != SCHEME
        or profile.get("hardware") != HARDWARE
        or profile.get("baseline") != digest(baseline)
    ):
        raise Review("SOL profile mismatch")
    ids = [h for split in ("dev", "train", "test") for h in gate["splits"][split]]
    if (
        not ids
        or len(ids) != len(set(ids))
        or set(ids) != set(baseline.get("samples", {}))
        or set(ids) != set(profile.get("samples", {}))
    ):
        raise Review("incomplete SOL coverage")
    calls = 8 if d.unit == "decode" else 1
    for h in ids:
        costs = profile["samples"][h]
        times = baseline["samples"][h]["ns"]
        if (
            not isinstance(costs, list)
            or len(costs) != calls
            or len(times) != calls * REPEATS
            or any(not math.isfinite(t) or t <= 0 for t in times)
        ):
            raise Review("unmatched SOL calls")
        for cost in costs:
            sol_ns(cost)
            if bool(cost["kv"]) != (d.unit == "decode"):
                raise Review("unexpected state cost")
    return digest(profile)


def reward(samples, measured, *, evidence=None):
    """Geometric mean of capped per-call efficiencies. Only called after correctness."""
    if not measured:
        raise Review("empty measurement")
    values = []
    raw = {}
    for h, times in measured.items():
        costs = samples.get(h)
        if (
            not isinstance(costs, list)
            or not costs
            or len(times) != len(costs) * REPEATS
            or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)
        ):
            raise Review("invalid timing data or missing SOL profile")
        raw[h] = []
        for i, cost in enumerate(costs):
            elapsed = statistics.median(times[i * REPEATS : (i + 1) * REPEATS])
            ratio = sol_ns(cost) / elapsed
            if not math.isfinite(ratio) or ratio <= 0:
                raise Review("invalid SOL efficiency")
            raw[h].append(ratio)
            values.append(min(1.0, ratio))
    if evidence is not None:
        evidence.update(sol_efficiency=raw, sol_review=any(x > 1 for row in raw.values() for x in row))
    return statistics.geometric_mean(values)
