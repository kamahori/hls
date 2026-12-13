"""End-to-end offline V2 catalog checks."""

import hashlib
import json
from collections import Counter

import pytest

from scripts.megakernel_step.v2.catalog import (
    EXAMPLE,
    MODELS,
    V2,
    brief,
    expand,
    export,
    refresh,
    state_shapes,
)
from scripts.megakernel_step.v2.checks import Review
from scripts.megakernel_step.v2.compiler import designs
from scripts.megakernel_step.v2.resolution import bind, execution_id, outstanding
from scripts.megakernel_step.v2.schema import Design


@pytest.fixture(scope="module")
def all_cases():
    return {d.key: d for d in designs()}


def test_complete_catalog(all_cases):
    refresh(all_cases.values())
    published = [case for path in (V2 / "catalog").glob("*.json") for case in expand(path.read_text())]
    assert len(published) == len(all_cases) == 1725
    assert {d.key: d for d in published} == all_cases
    assert len({d.model for d in published}) == 244
    assert len({d.unit for d in published}) == 42
    assert len({d.fingerprint for d in published}) == 1710
    cards = [json.loads(p.read_text()) for p in MODELS.glob("*.json")]
    assert len(cards) == 244
    assert sum(len(c["configs"]) for c in cards) == 1617
    sources = set()
    for c in cards:
        prefix = f"megakernels.{c['key']}."
        for config, case in c["configs"].items():
            sources.add(prefix + config)
            if "alias" in case:
                sources.add(prefix + case["alias"])
    assert len(sources) == 2047
    assert {k for d in published for k in d.sources} == sources
    assert not any(d.unit in {"serve", "step"} for d in published)
    assert all(d.status == "design" and d.measurement.score_status == "unranked" for d in published)
    assert Counter(d.hardware.partition for d in published) == {
        "single": 1640,
        "expert_parallel": 30,
        "checkpoint_plan": 55,
    }
    for d in published:
        assert set(d.accuracy.rows) == set(d.outputs) | {f"{g.group}.{k}" for g in d.state for k in g.tensors}
        assert d.precision.reference == "fp32" and not d.precision.tf32
        assert d.measurement.max_launches_per_gpu == 1
        assert d.checkpoint.pinned or "pin_checkpoint" in d.requires
        assert d.inputs and d.outputs and d.measurement.cost
        assert d.workload.batch > 0 and d.workload.generator.startswith(d.unit + ".")


def choose(cases, model, unit):
    return next(d for d in cases.values() if (d.model, d.unit) == (model, unit))


def test_cache_families_and_slices(all_cases):
    q = choose(all_cases, "qwen35_08b", "decode")
    assert {g.kind: g.instances for g in q.state} == {"paged_kv": 6, "linear": 18}
    assert "linear.state_indices" in q.inputs and "linear.matrix" in q.accuracy.rows
    m = choose(all_cases, "mamba_codestral_7b", "decode")
    assert [g.kind for g in m.state] == ["ssm"]
    assert "allowed_pairs" not in m.measurement.cost
    assert set(m.state[0].tensors) == {"conv", "ssm"}
    assert (
        "index_key"
        in next(g for g in choose(all_cases, "glm53_flash", "decode").state if g.kind == "mla").tensors
    )
    assert "window.window_start" in choose(all_cases, "gemma4_31b", "decode").inputs
    e = choose(all_cases, "command_a_plus", "experts")
    assert not e.state and "expert_ids" in e.inputs
    for d in all_cases.values():
        if d.unit == "decoder_layer":
            assert "expert_ids" not in d.inputs
            assert bool(d.state) == (d.slice != "latent_moe")
        if d.unit == "verify_block":
            assert d.method is None and d.auxiliary is None
            assert all(g.update == "provisional" or g.read != g.write for g in d.state)
        if d.unit == "propose":
            assert d.method and (d.auxiliary or "embedded_head_inventory" in d.requires)
        if d.unit == "prefill":
            assert d.outputs["logits"][1] == 8 * d.workload.batch


def test_variants_and_binding_blocks(all_cases):
    d = all_cases["qwen3_8b.awq_b1_s2k.decode"]
    assert d.precision.weights == "awq" and "AWQ" in d.checkpoint.repo
    assert "affine_groups" in d.precision.rules
    assert "operand_formats" in d.requires
    assert d.checkpoint.revision != all_cases[EXAMPLE].checkpoint.revision
    assert {d.model for d in all_cases.values() if "bind_variant_or_quantizer" in d.requires} == {
        "magi1_45b",
        "nemotron35_transcribe",
    }
    for d in all_cases.values():
        if "pin_checkpoint" in d.requires or "bind_variant_or_quantizer" in d.requires:
            with pytest.raises(Review, match="source must be pinned"):
                bind(d, dict.fromkeys(d.bindings, 1))


def test_media_shapes(all_cases):
    d = choose(all_cases, "dinov2_large", "vision_forward")
    b = d.workload.batch
    assert d.outputs["features"] == ["f32", b, (d.workload.axes["r"] // 14) ** 2 + 1, 1024]
    d = choose(all_cases, "mimi", "codec_frame")
    assert d.outputs["waveform"] == ["f32", d.workload.batch, 1, 1920]
    assert d.inputs["codes"][-2:] == [32, 1]
    d = choose(all_cases, "parakeet_tdt_06b", "transducer_join")
    assert "duration_logits" in d.outputs and d.state[0].kind == "predictor"
    assert any("lexical" in d.outputs for d in all_cases.values() if d.unit == "embed")
    for d in all_cases.values():
        if d.workload.axes.get("op", "").startswith(("loop", "rollout")):
            assert d.workload.calls == 1


def test_sequence_policy_does_not_change_default_design(all_cases):
    d = all_cases[EXAMPLE]
    config = d.model_dump()
    config["measurement"]["max_launches_per_gpu"] = None
    sequence = Design.model_validate(config)
    assert "All launches" in brief(sequence)
    assert "at most one kernel" in brief(d)
    assert sequence.fingerprint != d.fingerprint


def test_corrupt_contract_fails(all_cases):
    for mutation in ("wrong_state", "no_gate", "timing", "overflow", "extra", "promotion"):
        record = all_cases[EXAMPLE].model_dump()
        if mutation == "wrong_state":
            record["state"][0]["pool_pages"] -= 1
        elif mutation == "no_gate":
            record["accuracy"]["rows"].pop("full.k")
        elif mutation == "timing":
            record["measurement"]["max_launches_per_gpu"] = 2
        elif mutation == "overflow":
            record["workload"]["calls"] += 1
        elif mutation == "extra":
            record["serving"] = True
        else:
            record["status"] = "ranked"
        with pytest.raises(ValueError):
            Design.model_validate(record)


def test_bind_shape_commitments_and_evidence(all_cases):
    d = all_cases[EXAMPLE]
    assert not d.bindings
    assert bind(d, {})["state"][0]["layers"] == list(range(36))
    approvals = outstanding(d, [])
    assert set(approvals["validated"]) == {"error_bounds", "held_out_controls"}
    assert "trusted_audit" in approvals["ranked"]
    assert "fixture_commitments" in approvals["resolved"]
    commits = {
        k: "1" * 64 for k in d.requires if k not in {"held_out_controls", "trusted_audit", "baseline_run"}
    }
    run = execution_id(d, {}, commits)
    assert run == execution_id(d.model_copy(update={"sources": ["other"], "agent": {}}), {}, commits)
    assert run != execution_id(d, {}, commits | {"cost_trace": "2" * 64})
    with pytest.raises(Review):
        execution_id(d, {}, {})
    hybrid = choose(all_cases, "qwen35_08b", "decode")
    with pytest.raises(Review):
        bind(hybrid, {})
    bindings = dict.fromkeys(hybrid.bindings, 8)
    bindings.update(
        {
            "$layout.full.layers": list(range(3, 24, 4)),
            "$layout.linear.layers": [i for i in range(24) if i % 4 != 3],
            "$graph.full.key_transform": "post_rope",
        }
    )
    assert bind(hybrid, bindings)["state"][0]["layers"] == list(range(3, 24, 4))
    with pytest.raises(Review):
        bind(hybrid, bindings | {"$layout.full.layers": [1]})


def test_agent_export(tmp_path, all_cases):
    d = all_cases[EXAMPLE]
    export([d], tmp_path)
    root = tmp_path / d.model / d.key
    hashes = json.loads((root / "assets.json").read_text())
    assert d.agent["hardware"] in hashes
    assert {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in hashes} == hashes
    assert Design.model_validate_json((root / "bundle.json").read_text()) == d
    text = (root / "AGENT.md").read_text()
    assert "slot_mapping" in text and "excluding the new chunk" in text
    assert "full.k | bf16, 36, 1026, 16, 8, 128" in text
    assert "final two physical pages" in text
    assert "awq.md" not in text


def test_agent_sees_flat_state_and_ragged_conventions(all_cases):
    d = all_cases["qwen35_08b.bf16_b1_s2k.decode"]
    assert state_shapes(d.state[0])["full.v"] == ["bf16", 6, 130, 16, 2, 256]
    assert state_shapes(d.state[1])["linear.matrix"][:3] == ["f32", 18, 3]
    assert "final two slots" in brief(d)
    d = choose(all_cases, "smollm2_360m", "prefill")
    assert "zero-based indices into the packed new tokens" in brief(d)
    d = choose(all_cases, "command_a_plus", "experts")
    assert "seq_lens" not in brief(d)
    for case in all_cases.values():
        for group in case.state:
            assert all(shape[1] == group.instances for shape in state_shapes(group).values())


def test_all_templates_accept_consistent_synthetic_shapes(all_cases):
    """Unify dimension symbols, without asserting these dummy sizes fit real checkpoints."""
    blocked = 0
    for d in all_cases.values():
        if set(d.requires) & {"pin_checkpoint", "pin_auxiliary", "bind_variant_or_quantizer"}:
            blocked += 1
            continue
        batch = d.workload.batch
        values = dict.fromkeys(d.bindings, 2)
        for group in d.state:
            if isinstance(group.layers, str):
                count = group.instances if isinstance(group.instances, int) else values[group.instances]
                values[group.layers] = list(range(count))
        for key in values:
            if key.startswith("$graph."):
                values[key] = "bf16" if key.endswith("activations") else "post_rope"
            elif key == "$config.precision":
                values[key] = "bf16"
            elif key in {"$fixture.query_lengths", "$fixture.prefix_lengths"}:
                values[key] = [1] * batch
            elif key == "$fixture.tokens":
                values[key] = batch
            elif key == "$fixture.context":
                values[key] = 32
            elif key == "$layout.pool_pages":
                values[key] = batch * 2 + 2
        resolved = bind(d, values)
        assert resolved["outputs"].keys() == d.outputs.keys()
    assert blocked == 7


def test_pilot_export_supplies_bound_build_spec(tmp_path, all_cases):
    bindings = json.loads((V2 / "pilot-bindings.json").read_text())
    cases = [all_cases[k] for k in bindings]
    assert len(cases) == 6
    export(cases, tmp_path, bindings=bindings)
    for d in cases:
        root = tmp_path / d.model / d.key
        source = json.loads((root / "bundle.json").read_text())
        resolved = json.loads((root / "spec.json").read_text())
        brief_text = (root / "AGENT.md").read_text()
        assert source == d.model_dump() and source["status"] == "design"
        assert resolved == bind(d, bindings[d.key])
        assert "$" not in json.dumps(resolved) and "$" not in brief_text
        assert "spec.json" in brief_text
        hashed = json.loads((root / "assets.json").read_text())
        assert hashed["spec.json"] == hashlib.sha256((root / "spec.json").read_bytes()).hexdigest()
        guide = f"references/models/{d.model}/{d.precision.weights}.md"
        assert guide in brief_text and d.checkpoint.revision in (root / guide).read_text()
        assert hashed[guide] == hashlib.sha256((root / guide).read_bytes()).hexdigest()
        assert all(g["instances"] == len(g["layers"]) for g in resolved["state"])
        if d.model == "qwen35_08b":
            assert resolved["state"][0]["layers"] == list(range(3, 24, 4))
            assert resolved["state"][1]["tensors"]["conv"][2:] == [6144, 3]
            assert "linear.matrix | f32, 18," in brief_text
        if d.model == "qwen3_8b":
            assert resolved["precision"]["activations"] == "bf16"
    with pytest.raises(ValueError, match="bound spec"):
        export(cases, tmp_path)
    with pytest.raises(Review, match="missing or unexpected"):
        export(cases[:1], tmp_path, bindings={cases[0].key: {}})
