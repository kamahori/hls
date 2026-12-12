"""The step kind (common/step.py): bundles recast from serve configs, assembled into step tasks."""

from __future__ import annotations

import json

import pytest

from hls.step import SERVER_STUB, StepContract, StepLatencySLO
from hls.tensor import Tolerance
from tasks.megakernels.common import step as S
from tasks.megakernels.common.manifest import bundles

ALL = bundles()
STEP = [(c, b) for c, b in ALL if b.kind == "step"]
TOL = {"logits_rows": Tolerance(rel_l2=1e-2, row_rel=1e-2), "lse": Tolerance(rel_l2=1e-3, row_rel=1e-3),
       "topk": Tolerance(rel_l2=1e-2, row_rel=1e-2)}


def _pick(model: str, config: str):
    return next((c, b) for c, b in STEP if c.key == model and b.config == config)


def test_every_step_bundle_recasts_a_plain_serve_config() -> None:
    serve = {(b.model, b.config): b for _, b in ALL if b.kind == "serve"}
    assert STEP
    for card, b in STEP:
        src = serve[(b.model, b.config.removeprefix("step_"))]
        assert src.draft is None and src.weights is None and b.axes == src.axes
        assert b.axes["mode"] in ("decode", "prefill") and b.launch_per_request == 1


def test_the_shape_follows_the_band() -> None:
    _, b = _pick("qwen3_06b", "step_bf16_b8_s2k")
    assert S.shape_of(b) == ("decode", 8, 2048, {"op": "decode", "batch": 8, "length": 2048 - S.STEPS,
                                                 "steps": S.STEPS})
    _, b = _pick("qwen3_06b", "step_bf16_prefill_b1_s8k")
    assert S.shape_of(b)[3] == {"op": "prefill", "batch": 1, "length": 8192, "chunk": 8192}


def test_a_step_bundle_waits_for_its_models_tolerances(monkeypatch) -> None:
    card, b = _pick("qwen3_06b", "step_bf16_b8_s2k")
    monkeypatch.setattr(S, "tolerances", lambda model, op: None)
    assert any("no calibrated tolerance" in r for r in S.pending(card, b))
    monkeypatch.setattr(S, "tolerances", lambda model, op: TOL)
    assert S.pending(card, b) == []
    many = b.model_copy(update={"hardware": b.hardware.model_copy(update={"count": 2})})
    assert any("multi-GPU" in r for r in S.pending(card, many))


def test_sessions_are_a_setup_then_seeded_steps() -> None:
    ds = S.StepSessionsDataset(op="decode", steps=3, sessions=4, salt="x")
    rows = ds.corpus().to_list()
    assert [c["op"] for c in rows[0]["calls"]] == ["setup", "decode", "decode", "decode"]
    seeds = {r["calls"][0]["params"]["seed"] for r in rows}
    assert len(seeds) == 4 and all(0 <= s < 2**62 for s in seeds)
    assert [c["params"]["index"] for c in rows[0]["calls"][1:]] == [0, 1, 2]
    assert rows == S.StepSessionsDataset(op="decode", steps=3, sessions=4, salt="x").corpus().to_list()


def test_a_step_task_assembles(monkeypatch) -> None:
    monkeypatch.setattr(S, "tolerances", lambda model, op: TOL)
    card, b = _pick("qwen3_06b", "step_bf16_b8_s2k")
    t = S.assemble(card, b)
    assert isinstance(t.TASK.contract, StepContract)
    assert t.ARTIFACT.producer.fixed_files == {"server.py": SERVER_STUB}
    cmd = t.ARTIFACT.serve_command
    assert cmd[cmd.index("--variant") + 1] == "host" and json.loads(cmd[cmd.index("--kwargs") + 1])["batch"] == 8
    base = t.TASK.baseline.serve_command
    assert base[base.index("--variant") + 1] == "baseline"
    (tenant,) = t.TASK.tenants
    slo = tenant.workload.slo
    assert isinstance(slo, StepLatencySLO) and slo.unscored_ops == {"setup"} and slo.op_targets_ms["decode"] > 0
    (gate,) = tenant.verifiers
    assert gate.tolerances == TOL and gate.reference.unit == S.UNIT
    text = t.ARTIFACT.brief.template_str
    assert "@" not in text.replace("@ ", "") and "B200" not in text
    assert "StaticCache" in text and "5.13.1" in text
    assert t.IMAGES.layer == "megakernels-step"
    assert t.IMAGES.baseline.image.server and not t.IMAGES.images[0].server


def test_the_budget_is_the_hbm_floor_of_the_step() -> None:
    card, b = _pick("qwen3_06b", "step_bf16_b1_s2k")
    expect = (card.weight_bytes_per_step + card.kv_bytes_per_token * 2048) / S.HBM_BYTES_PER_S * 1e3
    assert S.budget_ms(card, b) == pytest.approx(expect, rel=1e-3)


def test_ready_steps_have_reproducible_calibrations_and_discriminating_controls():
    data = json.loads(S.TOLERANCES_FILE.read_text())
    ready = {(b.model, b.axes["mode"]) for _, b in STEP if b.status.ready}
    for model, op in sorted(ready):
        entry = data[model][op]
        assert entry["equivalence"]["passed"], (model, op)
        assert entry["baseline_reproduces"], (model, op)
        assert entry["shapes"] and all(shape["op"] == op for shape in entry["shapes"]), (model, op)
        control = entry["control"]
        assert control["calls"] > 0 and control["skip_middle_layer_run_fails"], (model, op)
        assert control["fp8_calls"] > 0 and control["fp8_weights_run_fails"], (model, op)
