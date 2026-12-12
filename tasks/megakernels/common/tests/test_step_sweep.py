"""Calibration scheduling and checkpointing without a CUDA runtime."""

import json
from types import SimpleNamespace

from scripts.megakernel_step.sweep import merge, pending_ops, save


def row(key="m", op="decode", *, gate="none", kind="step", reasons=()):
    card = SimpleNamespace(key=key, checkpoint=SimpleNamespace(gated=gate))
    bundle = SimpleNamespace(kind=kind, axes={"mode": op}, status=SimpleNamespace(waiting_for=reasons))
    return card, bundle


def test_schedule_only_unblocked_shapes_once():
    missing = "verifier step_tolerance: no calibrated tolerance for m/decode"
    rows = [row(reasons=(missing,)), row(), row(kind="serve", op="prefill"),
            row("big", reasons=(missing, "step: multi-GPU steps not supported yet")),
            row("private", gate="manual"), row("unknown", gate="unknown")]
    assert pending_ops(rows, {}) == {"m": ["decode"]}
    assert set(pending_ops(rows, {}, include_gated=True)) == {"m", "private", "unknown"}


def test_resume_preserves_accepted_ops_and_clears_resolved_rejections(tmp_path):
    rows = [row(), row(op="prefill")]
    data = {"m": {"decode": {"outputs": {"x": {}}}}}
    assert pending_ops(rows, data) == {"m": ["prefill"]}
    assert not merge(data, "m", ["prefill"], {}, -9)
    dest = tmp_path / "results.json"
    save(dest, data)
    data = json.loads(dest.read_text())
    assert "-9" in data["_rejected"]["m"]["prefill"]["error"]
    assert not pending_ops(rows, data)
    assert pending_ops(rows, data, retry=True) == {"m": ["prefill"]}
    result = {"m": {"prefill": {"outputs": {"y": {}}}}}
    assert merge(data, "m", ["prefill"], result, 0)
    assert data == {"m": {"decode": {"outputs": {"x": {}}}, **result["m"]}}
    assert not pending_ops(rows, data, retry=True)


def test_failed_equivalence_blocks_both_ops_until_retry():
    rows = [row(), row(op="prefill")]
    data = {}
    result = {"_rejected": {"m": {"equivalence": {"passed": False}}}}
    assert not merge(data, "m", ["decode", "prefill"], result, 0)
    assert not pending_ops(rows, data)
    assert pending_ops(rows, data, retry=True) == {"m": ["decode", "prefill"]}
    partial = {"m": {"decode": {"outputs": {"x": {}}}},
               "_rejected": {"m": {"prefill": {"error": "OOM"}}}}
    assert not merge(data, "m", ["decode", "prefill"], partial, 0)
    assert data == partial
    assert pending_ops(rows, data, retry=True) == {"m": ["prefill"]}


def test_empty_result_does_not_pass_even_on_zero_exit():
    data = {}
    assert not merge(data, "m", ["decode"], {}, 0)
    assert "m" not in data
    assert "error" in data["_rejected"]["m"]["decode"]


def test_sweep_continues_after_crash_and_resumes(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from scripts.megakernel_step import sweep
    from tasks.megakernels.common import manifest

    path = tmp_path / "out.json"
    path.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--out", str(path)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(manifest, "bundles", lambda: [row("a"), row("b", "prefill")])
    calls = []

    def worker(cmd, check):
        key = cmd[cmd.index("--model") + 1]
        calls.append(key)
        if key == "a":
            return SimpleNamespace(returncode=-9)
        assert cmd[-2:] == ["--op", "prefill"]
        assert "a" in json.loads(path.read_text())["_rejected"]
        result = {"b": {"prefill": {"outputs": {"x": {}}}}}
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sweep.subprocess, "run", worker)
    assert sweep.main() == 1
    assert sweep.main() == 0
    assert calls == ["a", "b"]


def test_select_models_without_writing(tmp_path, monkeypatch, capsys):
    import sys

    from scripts.megakernel_step import sweep
    from tasks.megakernels.common import manifest

    path = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--out", str(path), "--dry-run",
                                     "--model", "a", "--model", "c"])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(manifest, "bundles", lambda: [row("a"), row("b"), row("c", "prefill")])
    assert sweep.main() == 0
    assert capsys.readouterr().out.splitlines() == ["2 models, 2 operations", "a decode", "c prefill"]
    assert not path.exists()


def test_interrupted_prefill_resumes_without_repeating_decode(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    import pytest

    from scripts.megakernel_step import sweep
    from tasks.megakernels.common import manifest

    path = tmp_path / "out.json"
    path.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--out", str(path)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(manifest, "bundles", lambda: [row(), row(op="prefill")])
    calls = []

    def worker(cmd, check):
        op = cmd[cmd.index("--op") + 1]
        calls.append(op)
        if len(calls) == 2:
            raise KeyboardInterrupt
        result = {"m": {op: {"outputs": {"x": {}}}}}
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sweep.subprocess, "run", worker)
    with pytest.raises(KeyboardInterrupt):
        sweep.main()
    assert set(json.loads(path.read_text())["m"]) == {"decode"}
    assert sweep.main() == 0
    assert calls == ["decode", "prefill", "prefill"]
