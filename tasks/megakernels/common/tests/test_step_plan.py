"""Cross-check the v2 design against the checked-in source inventory."""

import csv
import io
import json
from collections import Counter

import pytest

from scripts.megakernel_step.plan import FAMILY, ROOT, operations, plan

DOCS = ROOT / "docs"


def test_plan_covers_every_bundle_exactly_once():
    rows = list(plan())
    actual = Counter(key for source, alias, _, _ in rows for key in (source, alias) if key)
    expected = Counter(json.loads(p.read_text())["key"] for p in FAMILY.glob("*/*/bundle.json"))
    assert actual == expected
    assert set(actual.values()) == {1}
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("source", "paired_step", "source_kind", "operations"))
    writer.writerows(rows)
    assert output.getvalue() == (DOCS / "megakernel-migration.csv").read_text()
    doc = (DOCS / "megakernel-bundles-v2.md").read_text()
    counts = Counter(kind for _, _, kind, _ in rows)
    counts["step"] += sum(bool(alias) for _, alias, _, _ in rows)
    for kind, count in counts.items():
        total = sum(len(units.split("+")) for _, _, k, units in rows if k == kind)
        assert f"| {kind} | {count} | {total}" in doc
    assert (len(actual), len(rows), sum(len(r[3].split("+")) for r in rows)) == (2047, 1617, 1725)
    catalog = doc.split("## Operation catalog")[1].split("## State is part")[0]
    for _, _, _, units in rows:
        for unit in units.split("+"):
            assert unit and f"`{unit}`" in catalog, unit


def test_separate_proposal_verification_and_refinement():
    def lookup(model, config):
        return operations(json.loads((FAMILY / model / config / "bundle.json").read_text()))

    assert lookup("qwen3_8b", "bf16_dflash_b1_s2k") == ("propose", "verify_block")
    assert lookup("qwen3_8b", "awq_b1_s2k") == ("decode",)
    assert lookup("qwen3_8b", "step_bf16_prefill_b1_s8k") == ("prefill",)
    assert lookup("aifs_single_2", "rollout40") == ("field_update",)
    with pytest.raises(ValueError, match="unmapped kind"):
        operations({"kind": "unknown", "model": "m", "axes": {}})


def test_refuse_colliding_configurations(tmp_path):
    for name in ("bf16_b8_s2k", "step_bf16_b8_s2k"):
        p = tmp_path / "qwen3_8b" / name / "bundle.json"
        p.parent.mkdir(parents=True)
        b = json.loads((FAMILY / "qwen3_8b" / name / "bundle.json").read_text())
        if b["kind"] == "step":
            b["hardware"]["count"] += 1
        p.write_text(json.dumps(b))
    with pytest.raises(ValueError, match="conflicting"):
        list(plan(tmp_path))


def test_paged_decode_example():
    ex = json.loads((DOCS / "megakernel-bundle-example.json").read_text())
    card = json.loads((FAMILY / ex["model"] / "model.json").read_text())
    assert ex["status"] == "design"
    assert all(card["checkpoint"][k] == v for k, v in ex["checkpoint"].items())
    assert (*ex["sources"], "serve", ex["unit"]) in set(plan())
    facts = card["facts"]
    work, group = ex["workload"], ex["state"][0]
    batch, page_size = work["batch"], group["page_size"]
    assert group["layers"] == [0, facts["num_hidden_layers"]]
    for name in ("k", "v"):
        assert group["tensors"][name] == [
            ex["precision"]["cache"], group["pool_pages"], page_size,
            facts["num_key_value_heads"], facts["head_dim"],
        ]
    assert len(work["initial_lengths"]) == batch
    assert work["query_lengths"] == [1] * batch
    assert max(work["initial_lengths"]) + work["calls"] == work["context_capacity"]
    pages = (work["context_capacity"] + page_size - 1) // page_size
    assert ex["inputs"][group["read"]] == ["i32", batch, pages]
    assert ex["inputs"][group["write"]] == ["i64", batch]
    assert group["pool_pages"] >= batch * pages + 2
    assert ex["outputs"]["logits"] == ["bf16", batch, facts["vocab_size"]]
