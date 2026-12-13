"""Structural coverage and adversarial tests of the trusted capture and replay path."""

from collections import Counter
import json

import pytest

from scripts.megakernel_step.v2.checks import Review
from scripts.megakernel_step.v2.provision.policy import RECIPES, catalog, plan
from scripts.megakernel_step.v2.resolution import bind
from scripts.megakernel_step.v2.schema import digest


@pytest.fixture(scope="module")
def all_cases():
    return {d.key: d for d in catalog()}


def test_plans_cover_every_input(all_cases, tmp_path):
    assert len(RECIPES) == 42 and set(RECIPES) == {d.unit for d in all_cases.values()}
    assert len(all_cases) == 1725
    for d in all_cases.values():
        p = plan(d, tmp_path)
        assert set(p["producers"]) == set(d.inputs)
        assert p["inputs"] == d.inputs and p["outputs"] == d.outputs
        assert set(p["required_mutations"]) <= set(p["required_controls"])
        assert all("zero/" + k in p["required_controls"] for k in d.outputs)
        for group in d.state:
            assert all("stale/" + group.group + "." + k in p["required_controls"] for k in group.tensors)
        assert p["required_mutations"] and p["status"] == "planned"
        assert "primary_snapshot" in p["prerequisites"]
        if d.auxiliary:
            assert "auxiliary_snapshot" in p["prerequisites"]


@pytest.fixture
def torch():
    lib = pytest.importorskip("torch")
    threads = lib.get_num_threads()
    lib.set_num_threads(1)
    yield lib
    lib.set_num_threads(threads)


def mini(d):
    """Test-only reduction preserves tensor names, ranks, dtypes, bank kinds and fork semantics."""
    s = d.model_dump()
    for maps in (s["inputs"], s["outputs"]):
        for k, t in maps.items():
            maps[k] = [t[0]] + [2] * (len(t) - 1)
    x = s["inputs"]
    w = s["workload"]
    w.update(batch=2, calls=1)
    if w["context_capacity"]:
        w.update(context_capacity=32, initial_lengths=[15, 15], query_lengths=[2, 2])
        x.update(qo_indptr=["i32", 3], positions=["i64", 4], seq_lens=["i32", 2])
        if "logit_positions" in x:
            x["logit_positions"] = ["i64", 4]
    for g in s["state"]:
        g.update(instances=1, layers=[0])
        if g["layout"] == "NHD":
            g["pool_pages"] = 6
            if g["window"]:
                g["window"] = 8
            x[g["write"]] = ["i64", 4]
            prefix = [6, 16]
        else:
            prefix = [4 if g["read"] == g["write"] else 6]
        for k, v in g["tensors"].items():
            g["tensors"][k] = [v[0], *prefix] + [2] * (len(v) - 1 - len(prefix))
    return s


def test_all_boundaries_replay_tiny_layouts(torch, all_cases):
    from scripts.megakernel_step.v2.provision.capture import targets
    from scripts.megakernel_step.v2.provision.layout import DTYPES, allocate, extract, locations, view
    from scripts.megakernel_step.v2.provision.producer import produce

    seen = Counter()
    for i, d in enumerate(all_cases.values()):
        s = mini(d)
        state, calls = allocate(s, i)
        x = calls[0]

        def make(desc, gold=False):
            return {
                k: torch.full(
                    shape, 2, dtype=torch.float32 if gold and DTYPES[t].is_floating_point else DTYPES[t]
                )
                for k, (t, *shape) in desc.items()
            }

        prior = {}
        for k, (paged, _, dest) in locations(s, x).items():
            pool = view(state[k], paged)
            prior[k] = pool.new_zeros(1, 30 if paged else 2, *pool.shape[2:])
        raw = make({k: v for k, v in s["inputs"].items() if k not in x})
        session = produce(
            s,
            "fit",
            ["layout-only"],
            i,
            [raw],
            native=lambda a, _: make(targets(s, a)),
            gold=lambda a, _: make(targets(s, a), True),
            mutants={},
            prior=prior,
        )
        updated = {k: v.clone() for k, v in session.state.items()}
        for k, (paged, _, dest) in locations(s, x).items():
            view(updated[k], paged).index_copy_(1, dest, session.native[0][k])
        observed = extract(s, x, session.state, updated)
        assert all(torch.equal(v, session.native[0][k]) for k, v in observed.items())
        seen[d.unit] += 1
    assert len(seen) == 42 and sum(seen.values()) == 1725


def test_guards_and_forks(torch, all_cases):
    from scripts.megakernel_step.v2.provision.layout import allocate, extract, locations

    s = mini(
        next(
            d
            for d in all_cases.values()
            if d.unit == "verify_block" and any(g.kind == "linear" for g in d.state)
        )
    )
    before, calls = allocate(s, 108)
    after = {k: t.clone() for k, t in before.items()}
    key = next(k for k in before if k.endswith(".matrix"))
    after[key][0, -1] = 0
    with pytest.raises(Review, match="unauthorized"):
        extract(s, calls[0], before, after)
    g = next(g for g in s["state"] if g["kind"] == "linear")
    calls[0][g["write"]] = calls[0][g["read"]]
    with pytest.raises(Review, match="fork"):
        locations(s, calls[0])


def test_small_update_and_sparse_corruption(torch):
    from scripts.megakernel_step.v2.provision.gate import row_error, summary

    base = torch.full((2048, 8), 100.0)
    g = base + 0.01
    bad = g.clone()
    bad[15] = base[15]
    assert row_error(bad, g, 1e-12).max() < 0.001
    update = summary([row_error(bad, g, 1e-12, base)])
    assert update["p99"] == 0 and update["worst"] == 1
    assert row_error(torch.zeros(1, 8), torch.full((1, 8), 1e-8), 1e-12).item() == pytest.approx(1.0)


def test_router_capture_preserves_pairing(torch):
    from scripts.megakernel_step.v2.provision.experts import capture_routes, expert_step

    class Experts(torch.nn.Module):
        def forward(self, h, ids, weights):
            return h * (ids * weights).sum(-1, keepdim=True)

    experts = Experts()
    h = torch.ones(3, 8)
    ids = torch.tensor([[1, 2], [5, 4], [7, 2]])
    weights = torch.tensor([[0.8, 0.2]] * 3)
    (x,) = capture_routes(experts, lambda: experts(h, ids, weights))
    weights.fill_(0)
    assert x["mixing_weights"].sum() == 3 and not experts._forward_pre_hooks
    right = expert_step(experts, "cpu", torch.float32)(x, {})["hidden_out"]
    wrong = expert_step(experts, "cpu", torch.float32, omit=True)(x, {})["hidden_out"]
    assert torch.all(right != wrong)


def corpus(torch, all_cases, root, *, weak=False, leak=False):
    from scripts.megakernel_step.v2.provision.jobs import capture, Source
    from scripts.megakernel_step.v2.provision.producer import produce

    d = all_cases["minilm_l6.bl1x32.embed"]
    bindings = {"$config.precision": "fp32", "$graph.activations": "fp32", "$config.embedding_width": 4}

    def stream(spec):
        for i, split in enumerate(["dev", "fit", "fit", "validation", "validation"] + 4 * ["test"]):
            batch = dict(
                input_ids=torch.full((1, 32), i + 1, dtype=torch.int64),
                valid=torch.ones(1, 32, dtype=torch.bool),
            )

            def execute(x, state):
                return {"embedding": x["input_ids"][:, :4].float()}

            def broken(x, state):
                return execute(x, state) if weak else {"embedding": torch.zeros(1, 4)}

            yield produce(
                spec,
                split,
                ["same" if leak else str(i)],
                i,
                [batch],
                native=execute,
                gold=execute,
                mutants={"wrong_pooling": broken},
            )

    provenance = dict(producer="tiny", weights="toy", graph="toy", runtime="cpu", dataset="examples")
    ids = capture(d, root, Source(bindings, provenance, stream))
    return d, ids, root / d.key


def test_gate_replay_and_commitment(torch, all_cases, tmp_path):
    from scripts.megakernel_step.v2.provision.capture import manifest
    from scripts.megakernel_step.v2.provision.gate import calibrate, audit, evaluate
    from scripts.megakernel_step.v2.provision.replay import replay

    d, ids, root = corpus(torch, all_cases, tmp_path)
    decision = calibrate(d, root, ids)
    assert decision["status"] == "screened" and not decision["eligible_for_ranking"]
    assert audit(d, root, json.loads(json.dumps(decision, sort_keys=True))) == decision
    commitment = digest(decision)
    trial = [{"embedding": torch.zeros(1, 4)}]
    assert not evaluate(d, root, decision, commitment, ids[-1], trial)
    with pytest.raises(Review, match="fixture"):
        evaluate(d, root, decision, commitment, ids[1], trial)
    with pytest.raises(Review, match="trusted"):
        evaluate(d, root, decision | {"bounds": {}}, commitment, ids[-1], trial)

    class Runner:
        def reset(self, s):
            assert not s

        def invoke(self, x):
            return x, {"embedding": x["input_ids"][:, :4].float()}, {}

    passed, ratios = replay(d, root, decision, commitment, Runner())
    assert passed and len(ratios) == 6
    m = manifest(root, ids[-1])
    (root / (m["gold"][0] + ".safetensors")).write_bytes(b"corrupt")
    with pytest.raises(Review, match="changed tensor"):
        audit(d, root, decision)


def test_leakage_and_weak_controls(torch, all_cases, tmp_path):
    from scripts.megakernel_step.v2.provision.gate import calibrate

    d, ids, root = corpus(torch, all_cases, tmp_path, weak=True)
    decision = calibrate(d, root, ids)
    assert decision["holds"] == ["undetected wrong_pooling"]
    d, ids, root = corpus(torch, all_cases, tmp_path, leak=True)
    with pytest.raises(Review, match="source leakage"):
        calibrate(d, root, ids)


def test_causal_resolution_matches_bound_specs(torch, all_cases):
    from scripts.megakernel_step.v2.catalog import V2
    from scripts.megakernel_step.v2.provision.causal import resolve

    bindings = json.loads((V2 / "pilot-bindings.json").read_text())
    for k, b in bindings.items():
        d = all_cases[k]
        spec = bind(d, b)
        cfg = dict(
            model_type="llama",
            vocab_size=spec["outputs"]["logits"][-1],
            num_hidden_layers=sum(g["instances"] for g in spec["state"]),
            num_key_value_heads=spec["state"][0]["tensors"]["k"][-2],
            head_dim=spec["state"][0]["tensors"]["k"][-1],
        )
        if d.model == "qwen35_08b":
            cfg.update(
                model_type="qwen3_5_text",
                layer_types=["linear_attention"] * 3 + ["full_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=16,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            )
            cfg["layer_types"] *= 6
        if d.precision.weights == "awq":
            cfg.update(
                model_type="qwen3",
                quantization_config=dict(
                    quant_method="awq", bits=4, group_size=128, zero_point=True, version="gemm"
                ),
            )
        assert resolve(d, cfg) == b
        with pytest.raises(Review):
            resolve(d, cfg | {"vocab_size": 1})


def test_one_graph_both_roles_and_automatic_mutant(torch, all_cases):
    from scripts.megakernel_step.v2.provision.producer import module_pair, produce

    s = mini(next(d for d in all_cases.values() if d.unit == "vision_forward" and "embedding" in d.outputs))
    s["precision"].update(weights="bf16", activations="bf16")

    class Model(torch.nn.Module):
        def forward(self, pixels):
            return pixels.mean((2, 3))

    model = Model()
    x = torch.ones(2, 2, 2, 2)
    x[:, :, :, 1] += 0.0078125
    session = produce(s, "validation", ["id"], 1, [dict(pixels=x)], **module_pair(model, s, "cpu"))
    assert session.gold[0]["embedding"].mean() > session.native[0]["embedding"].mean()
    assert session.faults["blank_image"]["embedding"].count_nonzero() == 0
    s["precision"]["weights"] = "awq"
    with pytest.raises(Review, match="precision"):
        module_pair(model, s, "cpu")


def test_masked_and_exact_outputs(torch, all_cases):
    from scripts.megakernel_step.v2.provision.gate import metrics, Policy
    from scripts.megakernel_step.v2.provision.capture import Session

    d = next(
        d
        for d in all_cases.values()
        if d.unit == "speech_encode" and "memory" in d.outputs and "features" in d.inputs
    )
    spec = mini(d)
    x = {
        k: torch.zeros(shape, dtype={"f32": torch.float32, "i64": torch.int64, "i32": torch.int32}[t])
        for k, (t, *shape) in spec["inputs"].items()
    }
    lengths = torch.tensor([1, 1], dtype=torch.int32)
    gold = dict(memory=torch.ones(2, 2, 2), valid_lengths=lengths)
    values = dict(memory=gold["memory"].bfloat16(), valid_lengths=lengths.clone())
    values["memory"][:, 1] = 0
    s = Session(
        "fit", ["file"], [x], {}, [gold], [values], masks=[dict(memory=torch.tensor([[True, False]] * 2))]
    )
    s.validate(spec)
    assert metrics(spec, s, [values], Policy())["memory"]["worst"] == 0
    values["valid_lengths"][0] += 1
    with pytest.raises(Review, match="discrete"):
        metrics(spec, s, [values], Policy())


def test_permutation_and_missing_state(torch, all_cases):
    from scripts.megakernel_step.v2.provision.layout import allocate, permute, locations, view
    from scripts.megakernel_step.v2.provision.producer import produce

    d = all_cases["qwen35_08b.bf16_b1_s2k.decode"]
    spec = mini(d)
    state, calls = allocate(spec, 4)
    for k, t in state.items():
        t.copy_(torch.arange(t.numel()).reshape(t.shape))
    schedule, changed = permute(spec, calls, state)
    old = locations(spec, calls[0])
    new = locations(spec, schedule[0])
    for k, (paged, _, dest) in old.items():
        assert torch.equal(view(state[k], paged)[:, dest], view(changed[k], paged)[:, new[k][2]])
        assert torch.equal(state[k][:, -2:], changed[k][:, -2:])
    with pytest.raises(Review, match="prior"):
        produce(spec, "fit", ["record"], 4, [{"input_ids": torch.tensor([7, 8])}], native=None, gold=None)


def test_live_input_stats_exclude_unused_storage(torch):
    from scripts.megakernel_step.v2.provision.report import describe, initial_rows

    spec = {
        "state": [
            dict(group="kv", layout="NHD", read="pages", tensors={"k": None}),
            dict(group="ssm", layout="slot_major", read="slots", tensors={"conv": None}),
        ]
    }
    first = {
        "pages": torch.tensor([[2, 0]]),
        "seq_lens": torch.tensor([17]),
        "kv.window_start": torch.tensor([15]),
        "slots": torch.tensor([1]),
    }
    state = {"kv.k": torch.full((1, 5, 16, 1), -100.0), "ssm.conv": torch.tensor([[-100, 4, -100]])}
    state["kv.k"][0, 2, 15] = 0
    state["kv.k"][0, 0, 0] = 2
    stats = describe(initial_rows(spec, first, state))
    k = stats["initial/kv.k[0]"]
    assert k["count"] == 2 and k["mean"] == k["std"] == 1
    assert k["zero_fraction"] == 0.5 and k["rms"] == pytest.approx(2**0.5)
    assert stats["initial/ssm.conv[0]"]["min"] == 4
    first["seq_lens"].zero_()
    first["kv.window_start"].zero_()
    assert "initial/kv.k[0]" not in describe(initial_rows(spec, first, state))
