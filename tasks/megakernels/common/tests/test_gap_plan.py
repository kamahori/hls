"""Offline checks for the gap designs. No device or checkpoint download required."""

from collections import Counter

import pytest

from scripts.megakernel_step.gap_fixtures import metadata
from scripts.megakernel_step.gap_plan import bind, designs, validate


@pytest.fixture(scope="module")
def cases():
    return {c["id"]: c for c in designs()}


def test_inventory(cases):
    assert Counter(c["relation"] for c in cases.values()) == {"extension": 60, "refinement": 23}
    for c in cases.values():
        assert c["status"] == "design" and c["score_status"] == "unranked"
        assert c["checkpoint"]["revision"]
        assert c["reject"] and c["contract"]["state"]
    assert cases["cross_decode"]["model"] == "nllb_600m"
    assert cases["cross_decode"]["base"] is None
    assert cases["awq_zero"]["checkpoint"]["repo"] == "Qwen/Qwen3-8B-AWQ"
    assert cases["eagle3"]["draft"]["method"] == "eagle3"
    assert cases["mtp"]["draft"]["method"] == "mtp"
    assert cases["verify_tree"]["draft"] is None
    with pytest.raises(ValueError, match="unknown source"):
        bind(cases["verify_tree"], {})


def test_packed_rows(cases):
    m = metadata(cases["gqa_mixed"])
    assert m["qo_indptr"] == [0, 128, 130, 131, 132, 196, 197, 200, 200]
    assert m["positions"][128:130] == [15, 16]
    assert m["block_table"][-1] == [-1] * len(m["block_table"][0])
    assert len(set(m["slot_mapping"])) == 200
    assert [s % 16 for s in m["slot_mapping"][128:130]] == [15, 0]
    assert metadata(cases["mqa_wrap"])["cursor_after"] == [1, 16, 1, 1]
    assert metadata(cases["hybrid_chunk"])["state_indices"] == [5, 3, 1, 0]


@pytest.mark.parametrize("seed", [17, 31, 42])
def test_immutable_shared_pages(cases, seed):
    c = cases["prefix_fork"]
    m = metadata(c, seed)
    tables = m["block_table"]
    shared = set(tables[0][:63])
    assert len(shared) == 63 and all(row[:63] == tables[0][:63] for row in tables)
    assert len({row[63] for row in tables}) == 4
    protected = shared | set(m["guard_pages"])
    for row, n in enumerate(c["shape"]["query"]):
        start = m["qo_indptr"][row]
        for j in range(n):
            pos = 1023 + j
            physical, offset = divmod(m["slot_mapping"][start + j], 16)
            assert physical not in protected
            assert physical == tables[row][pos // 16] and offset == pos % 16


def test_cache_pairs(cases):
    control = metadata(cases["fp8_tensor"])
    for key in ["fp8_head", "fp8_dynamic", "int8_kv", "int4_kv"]:
        values = metadata(cases[key])
        assert all(values[k] == v for k, v in control.items())
    assert metadata(cases["mla_decode"]) == metadata(cases["mla_fp8"])


def test_verify_masks_and_commit(cases):
    m = metadata(cases["verify_tree"])
    assert m["candidate_masks"][0] == [1, 2, 5, 9, 18, 34, 69, 146]
    assert m["positions"][0] == [2044, 2044, 2045, 2045, 2045, 2045, 2046, 2046]
    assert m["accepted_nodes"] == [[0, 2, 6], [1, 4, 7]]
    hybrid = metadata(cases["verify_hybrid"])
    assert m["retained_slots"] == [[0, 2, 6], [9, 12, 15]]
    assert hybrid["released_slots"][0] == list(range(5))
    assert hybrid["next_positions"] == [2044, 2045, 2046, 2047]
    chain = metadata(cases["verify_variable"])
    assert chain["candidate_masks"][0] == [1] + [0] * 7
    assert chain["accepted_nodes"][0] == []
    assert chain["accepted_nodes"][3] == list(range(7))


@pytest.mark.parametrize(
    ("key", "totals"),
    [
        ("experts_local", [2048]),
        ("ep_uniform", [512] * 4),
        ("ep_hot", [1664, 128, 128, 128]),
        ("ep_empty", [1024, 1024, 0, 0]),
        ("ep_eight", [256] * 8),
    ],
)
def test_rank_traffic(cases, key, totals):
    m = metadata(cases[key])
    assert all(len(set(row)) == 8 and min(row) >= 0 and max(row) < 128 for row in m["expert_ids"])
    assert sum(m["slot_weights"]) == pytest.approx(1)
    assert [sum(col) for col in zip(*m["source_to_dest"], strict=True)] == totals
    assert all(sum(row) == 2048 // len(totals) for row in m["source_to_dest"])


@pytest.mark.parametrize(
    ("key", "bad", "error"),
    [
        ("verify_tree", {"paths": [[0, 4], []]}, "invalid accepted path"),
        ("verify_tree", {"parents": [0] * 8}, "invalid parent"),
        ("verify_variable", {"commit": [2] * 8}, "invalid accepted path"),
        ("prefix_fork", {"shared_pages": 64}, "shared tail"),
        ("hybrid_chunk", {"slots": [1, 1, 2, 3]}, "invalid state slots"),
        ("ep_uniform", {"rows": 255}, "invalid expert partition"),
        ("tp8", {"heads": [32, 4, 128]}, "invalid tensor sharding"),
        ("gqa_mixed", {"query": [1]}, "invalid packed lengths"),
    ],
)
def test_reject_invalid_fixtures(cases, key, bad, error):
    case = cases[key]
    with pytest.raises(ValueError, match=error):
        validate({**case, "shape": {**case["shape"], **bad}}, case["family"])


def test_packing_order(cases):
    probe = metadata(cases["int4_kv"])["packing_probe"]
    assert probe["scale"] == 2
    assert probe["bytes"] == [0xA9, 0x0F, 0x21, 0x76] * 4


def test_context_owners(cases):
    m = metadata(cases["cp_long"])
    (owners,) = m["page_owners"]
    assert Counter(owners) == {0: 3072, 1: 3072, 2: 3072, 3: 3072}
    assert owners[-1] == 3
