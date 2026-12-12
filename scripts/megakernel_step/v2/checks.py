"""Small trusted CPU oracles for the V2 contract. Never run these in the timed region."""

from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from statistics import mean

import numpy as np


class Review(ValueError):
    """Invalid provisioning or measurement. No candidate score."""


def page_writes(table, mapping, lengths, indptr, positions, *, pages, page_size=16):
    """Derive the trusted write set independently. Last two pages are guards."""
    if table.ndim != 2 or lengths.shape != (len(table),) or indptr.shape != (len(table) + 1,):
        raise Review("invalid page table or batch")
    if any(v.dtype != np.int32 for v in (table, lengths, indptr)) or any(
        v.dtype != np.int64 for v in (positions, mapping)
    ):
        raise Review("metadata dtype")
    if page_size <= 0 or pages < 3 or indptr[0] != 0 or np.any(indptr[1:] < indptr[:-1]):
        raise Review("invalid indptr or page size")
    live = int(indptr[-1])
    if mapping.ndim != 1 or len(mapping) < live or positions.shape != mapping.shape:
        raise Review("invalid packed size")
    # Replay keeps device pointers stable even when an inactive row reduces the live count.
    if np.any(mapping[live:] != -1):
        raise Review("padded tokens cannot have destinations")
    owners = {}
    expected = []
    writable = set()
    for b, n in enumerate(lengths.tolist()):
        q = int(indptr[b + 1]) - int(indptr[b])
        if n < 0 or n + q > table.shape[1] * page_size:
            raise Review("capacity")
        for index in range((n + q + page_size - 1) // page_size):
            page = int(table[b, index])
            if not 0 <= page < pages - 2:
                raise Review("guard or invalid page")
            # An immutable shared page must represent the same logical prefix block.
            if page in owners and owners[page] != index:
                raise Review("logical alias")
            if page in owners and (page in writable or (q and (index + 1) * page_size > n)):
                raise Review("writable alias")
            owners[page] = index
            if q and (index + 1) * page_size > n:
                writable.add(page)
        for pos in range(n, n + q):
            if positions[len(expected)] != pos:
                raise Review("absolute position")
            expected.append(int(table[b, pos // page_size]) * page_size + pos % page_size)
    if mapping[:live].tolist() != expected:
        raise Review("slot_mapping disagrees with table")
    return np.asarray(expected, dtype=np.int64)


def slot_writes(indices, active, *, slots, destination=None):
    if (
        indices.ndim != 1
        or indices.dtype != np.int32
        or active.shape != indices.shape
        or active.dtype != np.bool_
    ):
        raise Review("invalid slot map")
    target = indices if destination is None else destination
    if target.shape != indices.shape or target.dtype != np.int32:
        raise Review("invalid destination map")
    # Inactive live slots are also protected. -1 denotes an unallocated inactive row.
    sources = indices[indices != -1]
    writes = target[active]
    if np.any(indices[active] < 0) or any(np.any((v < 0) | (v >= slots - 2)) for v in (sources, writes)):
        raise Review("guard or invalid slot")
    if len(set(writes)) != len(writes):
        raise Review("write alias")
    if destination is not None:
        if np.intersect1d(writes, sources).size:
            raise Review("fork overwrites live state")
    elif len(set(sources)) != len(sources):
        raise Review("aliased in-place slots")
    return writes.copy()


def changed_rows(before, after, writes, *, paged=False):
    """Return written values in logical order. Check other rows as bytes, including signed zeros."""
    if before.shape != after.shape or before.dtype != after.dtype or before.dtype.hasobject:
        raise ValueError("state shape/dtype")
    trailing = before.shape[2 if paged else 1 :]
    old = before.reshape(-1, *trailing)
    new = after.reshape(old.shape)
    if writes.ndim != 1 or writes.dtype.kind not in "iu" or np.any((writes < 0) | (writes >= len(old))):
        raise Review("invalid write set")
    protected = np.ones(len(old), dtype=bool)
    protected[writes] = False
    if new[protected].tobytes() != old[protected].tobytes():
        raise ValueError("unexpected state mutation")
    return new[writes]


@dataclass(frozen=True)
class Bounds:
    # Must be approved for this output family and bucket. No fallback ceiling.
    abs_floor: float
    ceiling: float
    relative_floor: float = 1e-4

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.abs_floor, self.ceiling, self.relative_floor)):
            raise Review("invalid bounds")


@dataclass(frozen=True)
class Limits:
    bounds: Bounds
    calls: tuple[float, ...]
    rows: tuple[float, ...]
    average: float


def errors(values, gold, floor):
    if values.shape != gold.shape or values.ndim == 0 or not values.size:
        raise ValueError("missing or malformed rows")
    if not all(a.dtype.kind == "f" and np.isfinite(a).all() for a in (gold, values)):
        raise ValueError("nonfinite or nonfloating comparison")
    g = gold.astype(np.float64).reshape(-1, gold.shape[-1])
    delta = values.astype(np.float64).reshape(g.shape) - g
    total = np.linalg.norm(delta) / max(np.linalg.norm(g), floor * sqrt(g.size))
    rows = np.linalg.norm(delta, axis=1) / np.maximum(np.linalg.norm(g, axis=1), floor * sqrt(g.shape[1]))
    if not (np.isfinite(total) and np.isfinite(rows).all()):
        raise ValueError("invalid error")
    return float(total), rows


def calibrate(standard, gold, bounds):
    if not gold or len(standard) != len(gold):
        raise Review("missing calibration data")
    try:
        stats = [errors(s, g, bounds.abs_floor) for s, g in zip(standard, gold, strict=True)]
    except ValueError as exc:
        raise Review("invalid reference") from exc
    calls = tuple(max(bounds.relative_floor, 4 * e) for e, _ in stats)
    rows = tuple(
        max(bounds.relative_floor, 4 * float(np.sort(r)[ceil(0.999 * len(r)) - 1])) for _, r in stats
    )
    avg = max(bounds.relative_floor, 2 * mean(e for e, _ in stats))
    if max(*calls, *rows, avg) > bounds.ceiling:
        raise Review("reference needs review")
    return Limits(bounds, calls, rows, avg)


def verify(candidate, gold, limits, *, dtype):
    """One named tensor, all calls in one bucket. None denotes exact discrete comparison."""
    if not gold or len(candidate) != len(gold) or any(a.dtype != np.dtype(dtype) for a in candidate):
        return False
    if limits is None:
        return all(
            g.dtype == a.dtype and g.dtype.kind in "biu" and np.array_equal(a, g)
            for a, g in zip(candidate, gold, strict=True)
        )
    if len(limits.calls) != len(gold) or len(limits.rows) != len(gold):
        raise Review("stale calibration")
    totals = []
    for a, g, call_limit, row_limit in zip(candidate, gold, limits.calls, limits.rows, strict=True):
        try:
            e, rows = errors(a, g, limits.bounds.abs_floor)
        except ValueError:
            return False
        if e > call_limit or 1000 * np.count_nonzero(rows > row_limit) > len(rows):
            return False
        totals.append(e)
    return mean(totals) <= limits.average
