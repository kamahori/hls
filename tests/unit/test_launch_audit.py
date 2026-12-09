"""The launch audit's reader and its grading of a trace against a launch budget."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hls.launch_audit import LaunchBudget, evaluate, load_audit
from hls.launch_audit.budget import NON_MEGAKERNEL
from hls.launch_audit.records import KIND_CDP, KIND_KERNEL, RECORD_DTYPE

S = 1_000_000_000  # ns per second


def _write(tmp: Path, pid: int, kernels: list[tuple[float, float]], *, kind: int = KIND_KERNEL,
           meta: list[dict] | None = None) -> None:
    recs = np.zeros(len(kernels), dtype=RECORD_DTYPE)
    for i, (a, b) in enumerate(kernels):
        recs[i] = (int(a * S), int(b * S), 0, kind, 0, pid)
    (tmp / f"kernels-{pid}.bin").write_bytes(recs.tobytes())
    lines = meta if meta is not None else [{"event": "init", "pid": pid, "clock": "CLOCK_MONOTONIC"}]
    (tmp / f"meta-{pid}.jsonl").write_text("".join(json.dumps(m) + "\n" for m in lines))


def _event(rid: str, t_send: float, t_recv: float, tokens: int, error: str | None = None):
    response = None if error else SimpleNamespace(token_ids=list(range(tokens)))
    return SimpleNamespace(request_id=rid, t_send=t_send, t_recv=t_recv, response=response, error=error)


def test_one_launch_per_token_passes(tmp_path: Path) -> None:
    # Request 0: 4 prefill kernels, then one kernel per decode step for 9 more tokens.
    kernels = [(10.0 + 0.001 * i, 10.0 + 0.001 * i + 0.0005) for i in range(4)]
    kernels += [(10.1 + 0.01 * i, 10.1 + 0.01 * i + 0.005) for i in range(9)]
    _write(tmp_path, 7, kernels)
    result = evaluate(LaunchBudget(per_token=1.0, per_request=8), [_event("s.0", 10.0, 11.0, 10)],
                      load_audit(tmp_path))
    assert result.passed, result.reasons
    assert result.n_launched == 13 and result.n_tokens == 10
    assert result.launches_per_token == pytest.approx(1.3)


def test_multi_kernel_decode_scores_non_megakernel(tmp_path: Path) -> None:
    # Ten kernels per decode step, as an unfused stack runs.
    kernels = [(20.0 + 0.001 * i, 20.0 + 0.001 * i + 0.0001) for i in range(100)]
    _write(tmp_path, 7, kernels)
    events = [_event("s.0", 19.99, 20.2, 10), _event("s.1", 30.0, 31.0, 10)]
    result = evaluate(LaunchBudget(), events, load_audit(tmp_path))
    assert not result.passed and result.zero_reason == NON_MEGAKERNEL
    assert result.n_over_budget == 1 and result.over_budget[0].request_id == "s.0"
    # s.1 started nothing and nothing ran through it: the audit missed its server.
    assert result.n_unobserved == 1


def test_persistent_kernel_spanning_every_request_passes(tmp_path: Path) -> None:
    # One kernel launched at startup and running through the whole drive.
    _write(tmp_path, 7, [(1.0, 1000.0)])
    events = [_event(f"s.{k}", 10.0 + k, 10.5 + k, 256) for k in range(5)]
    result = evaluate(LaunchBudget(per_request=0), events, load_audit(tmp_path))
    assert result.passed, result.reasons
    assert result.n_launched == 0 and result.n_unobserved == 0


def test_kernels_enqueued_during_prefill_are_charged(tmp_path: Path) -> None:
    # 3 kernels per step for 10 steps, all started before the first token would arrive: the
    # window starts at the send, so they are charged.
    kernels = [(40.0 + 0.0001 * i, 40.5) for i in range(30)]
    _write(tmp_path, 7, kernels)
    result = evaluate(LaunchBudget(per_request=8), [_event("s.0", 40.0, 41.0, 10)], load_audit(tmp_path))
    assert not result.passed and result.over_budget[0].launched == 30


def test_device_launched_kernels_count(tmp_path: Path) -> None:
    _write(tmp_path, 7, [(50.0 + 0.001 * i, 50.0005 + 0.001 * i) for i in range(40)], kind=KIND_CDP)
    result = evaluate(LaunchBudget(), [_event("s.0", 50.0, 51.0, 10)], load_audit(tmp_path))
    assert not result.passed


def test_failed_requests_are_not_graded(tmp_path: Path) -> None:
    _write(tmp_path, 7, [(1.0, 2.0)])
    result = evaluate(LaunchBudget(), [_event("s.0", 5.0, 6.0, 0, error="timeout")], load_audit(tmp_path))
    assert result.passed and result.n_requests == 0


@pytest.mark.parametrize("meta, reason", [
    ([], "no process"),
    ([{"event": "init", "pid": 7}, {"event": "dropped", "pid": 7, "count": 3}], "dropped 3"),
    ([{"event": "init", "pid": 7}, {"event": "overflow", "pid": 7}], "record cap"),
])
def test_incomplete_audit_fails_closed(tmp_path: Path, meta: list[dict], reason: str) -> None:
    _write(tmp_path, 7, [(1.0, 1000.0)], meta=meta)
    result = evaluate(LaunchBudget(), [_event("s.0", 10.0, 11.0, 5)], load_audit(tmp_path))
    assert not result.passed and any(reason in r for r in result.reasons)


def test_records_from_processes_merge_in_start_order(tmp_path: Path) -> None:
    _write(tmp_path, 7, [(3.0, 3.1), (1.0, 1.1)])
    _write(tmp_path, 8, [(2.0, 2.1)])
    audit = load_audit(tmp_path)
    assert list(audit.starts) == [1 * S, 2 * S, 3 * S]
    assert sorted(audit.processes) == [7, 8]


def test_truncated_record_file_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, 7, [(1.0, 1.1)])
    with (tmp_path / "kernels-7.bin").open("ab") as f:
        f.write(b"\0" * 5)
    audit = load_audit(tmp_path)
    assert len(audit.records) == 1 and audit.malformed
