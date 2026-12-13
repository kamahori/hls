"""Conformance vectors for CPU state verification, calibration and scoring."""

import numpy as np
import pytest

from scripts.megakernel_step.v2.checks import (
    Bounds,
    Review,
    calibrate,
    changed_rows,
    page_writes,
    slot_writes,
    verify,
)
from scripts.megakernel_step.v2.scoring import Rank, Sample, aggregate, attention_flops, fixture, roofline


def test_worked_hybrid_and_corrupt_state():
    table = np.array([[7, 2], [4, 6]], np.int32)
    pos = np.array([15, 16, 30], np.int64)
    prefix = np.array([15, 30], np.int32)
    ptr = np.array([0, 2, 3], np.int32)
    mapping = np.array([127, 32, 110], np.int64)
    writes = page_writes(table, mapping, prefix, ptr, pos, pages=10)
    slots = slot_writes(np.array([9, 3], np.int32), np.array([True, True]), slots=12)
    assert slots.tolist() == [9, 3]
    assert writes.tolist() == mapping.tolist()
    before = np.zeros((10, 16, 2, 4), np.float32)
    after = before.copy()
    after.reshape(-1, 2, 4)[writes] = 1
    gold = [np.ones((3, 2, 4), np.float32)]
    limits = calibrate(gold, gold, Bounds(1e-6, 0.01))
    for valid in (True, False):
        rows = changed_rows(before, after, writes, paged=True)
        assert verify([rows], gold, limits, dtype=np.float32) == valid
        after[6, 14] = 0  # Missing the last append with otherwise correct results.
    for index in [(4, 0), (9, 1), (7, 14)]:
        corrupt = after.copy()
        corrupt[index] = -0.0
        with pytest.raises(ValueError, match="mutation"):
            changed_rows(before, corrupt, writes, paged=True)
    state = np.zeros((12, 8), np.float32)
    wrong = state.copy()
    wrong[:2] = 1
    with pytest.raises(ValueError, match="mutation"):
        changed_rows(state, wrong, slots)
    with pytest.raises(Review, match="slot_mapping"):
        page_writes(table, mapping[::-1], prefix, ptr, pos, pages=10)


def test_inactive_row_keeps_stable_packed_capacity():
    table = np.array([[0, 4], [-1, -1], [3, 2]], np.int32)
    ptr = np.array([0, 1, 1, 2], np.int32)
    prefix = np.array([16, 0, 9], np.int32)
    positions = np.array([16, 9, -1], np.int64)
    slots = np.array([64, 57, -1], np.int64)
    assert page_writes(table, slots, prefix, ptr, positions, pages=7).tolist() == [64, 57]
    slots[2] = 0
    with pytest.raises(Review, match="padded"):
        page_writes(table, slots, prefix, ptr, positions, pages=7)
    with pytest.raises(Review, match="packed size"):
        page_writes(table, slots[:1], prefix, ptr, positions[:1], pages=7)


def test_shared_prefix_and_guards():
    table = np.array([[0, 1], [0, 2]], np.int32)
    mapping = np.array([16, 32], np.int64)
    prefix = np.array([16, 16], np.int32)
    ptr = np.arange(3, dtype=np.int32)
    positions = prefix.astype(np.int64)
    assert page_writes(table, mapping, prefix, ptr, positions, pages=5).tolist() == [16, 32]
    for page in [1, 3, -1]:
        table[1, 1] = page
        with pytest.raises(Review):
            page_writes(table, mapping, prefix, ptr, positions, pages=5)
    live = np.array([True, False])
    indices = np.array([3, 1], np.int32)
    assert slot_writes(indices, live, slots=6).tolist() == [3]
    with pytest.raises(Review):
        slot_writes(indices, live, slots=6, destination=np.array([1, -1], np.int32))
    with pytest.raises(Review):
        slot_writes(np.array([0, 0], np.int32), live, slots=6)


def test_calibration_mean_row_limits_and_floor():
    one = np.ones((500, 8), np.float32)
    gold = [one, one]
    baseline = [one + 0.001, one + 0.001]
    limits = calibrate(baseline, gold, Bounds(1e-5, 0.05))
    assert limits.average == pytest.approx(0.002, abs=1e-6)
    assert verify(baseline, gold, limits, dtype=np.float32)
    assert not verify([one + 0.003] * 2, gold, limits, dtype=np.float32)
    outlier = one.copy()
    outlier[3] += 0.02
    assert not verify([outlier, one], gold, limits, dtype=np.float32)
    for bad in (one * np.inf, one * np.nan, one[:2], one.astype(np.float16)):
        assert not verify([bad, one], gold, limits, dtype=np.float32)
    zero = [one * 0]
    assert verify(zero, zero, calibrate(zero, zero, Bounds(1e-6, 0.1)), dtype=np.float32)
    with pytest.raises(Review):
        calibrate([one * 2], [one], Bounds(1e-5, 0.1))
    with pytest.raises(Review):
        Bounds(0, 0.01)
    codes = np.arange(4, dtype=np.int64)
    assert verify([codes], [codes], None, dtype=np.int64)
    assert not verify([codes + 1], [codes], None, dtype=np.int64)


def test_roofline_and_aggregation():
    ranks = [
        Rank(10, 10.0, (("tensor", 4, 2.0), ("tensor", 6, 2.0), ("scalar", 3, 1.0))),
        Rank(20, 10.0, (("tensor", 1, 1.0),)),
    ]
    assert roofline(ranks, [(8, 2.0)]) == 5
    assert roofline(ranks, [(12, 2.0)]) == 6
    with pytest.raises(Review):
        roofline(ranks)
    assert attention_flops(2, 8, [15, 30], [2, 1]) == 4 * 2 * 8 * (16 + 17 + 31)
    assert attention_flops(2, 8, [15, 30], [2, 1], window=16) == 4 * 2 * 8 * 48
    eligible = {"a": ("llm", "model", 2), "b": ("llm", "model", 1), "c": ("speech", "other", 1)}
    assert aggregate(eligible, {"a": [0.25, 1.0], "c": [1.0]}) == 0.625
    assert aggregate(eligible, {"a": [1.0]}) == 0
    with pytest.raises(Review):
        aggregate(eligible, {"c": [None]})


def test_timing_and_launch_policy():
    def run(launches, sol=0.002):
        return fixture(
            [Sample(0.003, launches, True, False)] * 30,
            rank_count=2,
            baseline_seconds=0.006,
            sol_seconds=sol,
            correct=True,
        )

    assert run((1, 1)).credit == pytest.approx(2 / 3)
    assert run((1, 1)).baseline_speedup == 2
    assert run((1, 1), None).credit is None
    fast = run((1, 1), 0.004)
    assert fast.credit == 1 and fast.review and fast.efficiency > 1
    for counts in [(2, 1), (1, 0)]:
        assert run(counts).credit == 0
    for missing in [None, (1,)]:
        with pytest.raises(Review):
            run(missing)
