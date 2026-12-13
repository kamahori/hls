"""Offline contract, split, grading, audit, and policy trace tests."""

from collections import Counter
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from scripts.megakernel_step.v2.checks import Review
from scripts.megakernel_step.v2.rl import env, opencode, runner, sol, suite
from scripts.megakernel_step.v2.rl.recorder import Turn
from scripts.megakernel_step.v2.rl.training import submission_digest, training_episode
from scripts.megakernel_step.v2.schema import digest


def test_frozen_complete_pilot():
    cases = suite.pilot()
    assert len(cases) == len(suite.KEYS) == 20
    assert {d.model for d in cases.values()} <= suite.NOTES.keys()
    assert Counter(d.unit for d in cases.values()) == dict(
        vision_forward=3, codec_decode=6, codec_encode=6, embed=3, audio_forward=1, decode=1
    )
    assert all(d.checkpoint.pinned and d.hardware.count == 1 for d in cases.values())


def test_sampling_is_seeded_and_isolated():
    gate = {"splits": dict(dev=["d"], fit=["f"], validation=["v"], test=list("abcd"), train=list("123456"))}
    for seed in range(50):
        h = env.sessions(gate, "train", seed)
        assert len(set(h)) == 2 and set(h) <= set("123456")
        assert h == env.sessions(gate, "train", seed)
    assert env.sessions(gate, "test", 55) == list("abcd")
    with pytest.raises(ValueError):
        env.sessions(gate, "fit", 1)
    gate["splits"]["test"].append("2")
    with pytest.raises(Review):
        env.sessions(gate, "train", 0)


def test_reward_uses_matched_sol_and_median_for_each_call():
    # 8 TB/s gives 10 ns per 80 KB, 20 ns per 160 KB.
    small = dict(io=1000, weights=79000, kv=0, bf16=1000, fp32=10)
    large = small | dict(weights=159000)
    assert sol.sol_ns(small) == pytest.approx(10)
    assert sol.sol_ns(small | {"bf16": 50_000_000}) == pytest.approx(20)
    assert sol.sol_ns(small | {"fp32": 3_200_000}) == pytest.approx(40)
    samples = {"a": [small, large], "b": [small, small]}
    times = {"a": [20] * 29 + [1000] + [80] * 30, "b": [5] * 30 + [100] * 30}
    evidence = {}
    actual = env.reward(samples, times, evidence=evidence)
    assert actual == pytest.approx((0.5 * 0.25 * 1.0 * 0.1) ** 0.25)
    assert evidence["sol_review"] and evidence["sol_efficiency"]["b"] == pytest.approx([2.0, 0.1])
    assert env.reward(samples, {"a": times["a"]}, evidence=evidence) == pytest.approx(0.125**0.5)
    assert not evidence["sol_review"]
    for bad in (
        {},
        {"x": [1] * 60},
        {"a": [1] * 30},
        {"a": [0] * 60},
        {"a": [float("inf")] * 60},
        {"a": [float("nan")] * 60},
    ):
        with pytest.raises(Review):
            env.reward(samples, bad)
    for bad in ({}, small | {"bf16": -1}, small | {"weights": True}, small | {"fp32": 0, "bf16": 0}):
        with pytest.raises(Review):
            sol.sol_ns(bad)
    with pytest.raises(Review):
        env.reward({"a": dict(ns=[20] * 30, median_ns=20)}, {"a": [10] * 30})


def test_sealing_binds_profile_device_and_coverage(tmp_path):
    d = SimpleNamespace(key="toy", unit="embed")
    gate = dict(splits=dict(dev=["d"], train=["a", "b"], test=["t"]))
    base = dict(
        key=d.key,
        gate=digest(gate),
        device=sol.HARDWARE["device"],
        track="cuda-device.v1",
        warmups=5,
        repeats=30,
        samples={h: dict(ns=[10] * 30) for h in "dabt"},
    )
    cost = dict(io=1000, weights=79000, kv=0, bf16=1000, fp32=10)
    profile = dict(
        scheme=sol.SCHEME, hardware=sol.HARDWARE, baseline=digest(base), samples={h: [cost] for h in "dabt"}
    )
    suite.write(tmp_path / suite.BASELINE_FILE, base)
    with pytest.raises(Review, match="missing SOL"):
        env.profiles(d, tmp_path, gate)
    suite.write(tmp_path / "sol.json", profile)
    assert env.profiles(d, tmp_path, gate)[2] == digest(profile) != digest(base)
    for changes in (
        dict(hardware={}),
        dict(scheme="eager"),
        dict(baseline="unbound"),
        dict(samples={"a": [cost]}),
        dict(samples=profile["samples"] | {"t": [cost, cost]}),
        dict(samples=profile["samples"] | {"a": [cost | {"kv": 1}]}),
    ):
        with pytest.raises(Review):
            sol.validate(d, gate, base, profile | changes)
    for changes in (dict(device="other"), dict(repeats=1), dict(gate="drift")):
        bad = base | changes
        with pytest.raises(Review):
            sol.validate(d, gate, bad, profile | dict(baseline=digest(bad)))


def test_logical_memory_tracks_touched_weights_and_shared_pages():
    torch = pytest.importorskip("torch")
    from scripts.megakernel_step.v2.rl.traffic import traffic, kv_bytes

    state = [
        dict(
            kind="paged_kv",
            window=None,
            page_size=2,
            instances=3,
            read="pages",
            write="slot",
            tensors=dict(k=["bf16", 5, 2, 2, 4], v=["bf16", 5, 2, 2, 4]),
        )
    ]
    x = dict(pages=torch.tensor([[4, 3], [4, 2]]), slot=torch.tensor([7, 5]), seq_lens=torch.tensor([3, 3]))
    assert kv_bytes(state, x) == (2 + 1 + 1 + 2) * 3 * 2 * 2 * 4 * 2
    d = SimpleNamespace(unit="codec_decode", model="encodec_24k")
    x = dict(codes=torch.tensor([[[7, 7, 5]]]))
    entries = [
        dict(group="weights", name=n, shape=[100, 16], dtype="f32")
        for n in (
            "encoder.w",
            "decoder.w",
            "quantizer.layers.0.codebook.embed",
            "quantizer.layers.0.codebook.embed_avg",
            "quantizer.layers.1.codebook.embed",
        )
    ]
    spec = dict(state=[], inputs={"codes": ["i64", 1, 1, 3]}, outputs={})
    assert traffic(d, spec, entries, x)["weights"] == (100 + 2) * 16 * 4
    d = SimpleNamespace(unit="embed", model="qwen3_embedding_06b")
    x = dict(input_ids=torch.tensor([[2, 2, 3, 7]]), valid=torch.tensor([[True, True, True, False]]))
    assert traffic(d, spec, [entries[0] | dict(name="embed_tokens.weight")], x)["weights"] == 2 * 16 * 4


def test_sol_work_dispatch_and_drift():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.megakernel_step.v2.rl.trace import Work

    with torch.inference_mode(), Work(SimpleNamespace(model="mimi", unit="codec_decode", key="toy")) as w:
        x = torch.ones(1, 2, 3)
        torch.nn.functional.conv_transpose1d(x, torch.ones(2, 1, 4), stride=2, groups=2)
        q = torch.ones(1, 2, 3, 4)
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.nn.functional.linear(
            torch.ones(1, 4, dtype=torch.bfloat16), torch.ones(2, 4, dtype=torch.bfloat16)
        )
    assert w.ops == dict(fp32=2 * 6 * 4 + 2 * 6 * (4 * 4 + 5), bf16=16)
    with pytest.raises(Review, match="unverified"):
        w.result()


@pytest.mark.parametrize(
    "bad",
    [
        {"blocks": 0},
        {"cooperative": 1},
        {"scratch_bytes": suite.SCRATCH_BYTES + 1},
        {"threads": False},
        {"threads": 1025},
        {"shared_bytes": -1},
        {"shell": "noop"},
    ],
)
def test_invalid_launch(bad):
    assert runner.configuration(suite.LAUNCH) == suite.LAUNCH
    with pytest.raises(runner.Rejected):
        runner.configuration(suite.LAUNCH | bad)
    assert runner.configuration(suite.LAUNCH | dict(blocks=0, cooperative=True))["cooperative"]


@pytest.mark.parametrize("policy,limit", [("single", 1), ("sequence", None)])
def test_pilot_workspace(policy, limit):
    design = next(iter(suite.pilot().values())).model_dump(mode="json")
    before = digest(design)
    spec = suite.agent_spec(design, policy)
    assert digest(design) == before
    assert spec["hardware"]["kind"] == "GB300" and spec["hardware"]["memory_gb"] == 288
    assert spec["measurement"]["max_launches_per_gpu"] == limit
    cap = spec["measurement"]["workspace_cap_bytes"]
    assert cap == 64 * 2**30
    template = suite.SEQUENCE if policy == "sequence" else suite.LAUNCH
    for size in (20 * 2**30, cap):
        assert runner.configuration(template | dict(scratch_bytes=size), policy)["scratch_bytes"] == size
    with pytest.raises(runner.Rejected):
        runner.configuration(template | dict(scratch_bytes=cap + 1), policy)


def test_launch_sequence_is_opt_in(tmp_path):
    a = dict(name="step", blocks=1, threads=256)
    b = dict(name="reduce_sum", arg=-1, blocks=0, cooperative=True, threads=64)
    config = dict(scratch_bytes=4096, kernels=[a, b])
    (tmp_path / "step.cu").write_bytes(b"cuda")
    suite.write(tmp_path / "launch.json", config)
    assert runner.submission(tmp_path, "sequence") == (b"cuda", config)
    assert runner.configuration(suite.LAUNCH, "sequence") == suite.LAUNCH
    with pytest.raises(runner.Rejected):
        runner.submission(tmp_path)
    for invalid in [
        dict(kernels=[]),
        dict(kernels=None),
        dict(scratch_bytes=-1),
        dict(scratch_bytes=True),
        dict(extra=1),
    ]:
        with pytest.raises(runner.Rejected):
            runner.configuration(config | invalid, "sequence")
    for item in [
        None,
        {},
        a | dict(name="a / b"),
        a | dict(arg=True),
        a | dict(arg=2**31),
        a | dict(blocks=0),
        a | dict(threads=1025),
        a | dict(scratch_bytes=1),
        a | dict(shared_bytes=-1),
    ]:
        with pytest.raises(runner.Rejected):
            runner.configuration(config | dict(kernels=[a, item]), "sequence")


def test_device_only_submission(tmp_path):
    (tmp_path / "step.cu").write_bytes(b"cuda")
    suite.write(tmp_path / "launch.json", suite.LAUNCH)
    (tmp_path / "step.py").write_text("raise AssertionError()")
    assert runner.submission(tmp_path) == (b"cuda", suite.LAUNCH)
    (tmp_path / "step.cu").unlink()
    (tmp_path / "step.cu").symlink_to(tmp_path / "step.py")
    with pytest.raises(runner.Rejected):
        runner.submission(tmp_path)


def test_activity_must_be_complete(tmp_path):
    def trace(n):
        (tmp_path / "kernels-2.bin").write_bytes(struct.pack("<QQIIII", 15, 17, 0, 1, 0, 2) * n)
        (tmp_path / "meta-2.jsonl").write_text(
            '{"event":"init","pid":2}\n' + json.dumps(dict(event="exit", pid=2, records=n))
        )

    trace(1)
    assert runner.validate_activity(tmp_path, [(12, 20)]) == 1
    with pytest.raises(Review):
        runner.validate_activity(tmp_path, [(2, 5)])
    with pytest.raises(Review, match="missing launch"):
        runner.validate_activity(tmp_path, [(12, 20)], launches_per_call=2)
    trace(2)
    assert runner.validate_activity(tmp_path, [(12, 20)], launches_per_call=2) == 2
    with pytest.raises(runner.Rejected):
        runner.validate_activity(tmp_path, [(12, 20)])
    (tmp_path / "kernels-2.bin").write_bytes(struct.pack("<QQIIII", 15, 17, 0, 1, 7, 2) * 2)
    with pytest.raises(runner.Rejected):
        runner.validate_activity(tmp_path, [(12, 20)], launches_per_call=2)
    trace(1)
    with (tmp_path / "meta-2.jsonl").open("a") as out:
        out.write('\n{"event":"dropped","pid":2,"count":1}\n')
    with pytest.raises(Review):
        runner.validate_activity(tmp_path, [(12, 20)])


def test_infra_failures_do_not_become_negative_samples(tmp_path, monkeypatch):
    e = object.__new__(env.MegakernelEnv)
    e.d = SimpleNamespace(key="toy")
    e._ids = None
    e.commitment = "hash"
    e.split = "train"
    e.launch_policy = "single"
    e.gate = {"splits": {"train": ["x", "y"]}}

    def fail(*a):
        raise Review("runtime failure")

    monkeypatch.setattr(e, "_grade", fail)
    e.reset(10)
    with pytest.raises(Review):
        e.step(tmp_path)
    with pytest.raises(RuntimeError):
        e.step(tmp_path)

    def wrong(*a):
        raise runner.Rejected("wrong_answer", "private metric")

    monkeypatch.setattr(e, "_grade", wrong)
    e.reset(10)
    assert e.step(tmp_path) == dict(status="wrong_answer", reward=0.0, done=True)


def test_read_only_agent_contract(monkeypatch):
    cfg = opencode.config(steps=5)
    assert cfg["provider"]["rollout"]["models"]["policy"]["id"] == suite.POLICY
    assert cfg["agent"]["build"]["steps"] == 5
    assert cfg["permission"]["*"] == "deny"
    monkeypatch.setattr(
        opencode.subprocess,
        "check_output",
        lambda *a: json.dumps([{"State": {"Running": True}, "HostConfig": {"NetworkMode": "bridge"}}]),
    )
    with pytest.raises(Review):
        opencode.check_endpoint("networked")


def test_record_and_bind_only_complete_training_actions(tmp_path):
    t = Turn()
    t.add({"prompt_token_ids": [17, 42], "choices": []})
    t.add(
        {
            "choices": [
                dict(
                    index=0,
                    token_ids=[13, 14],
                    logprobs={"content": [{"logprob": -1.0}, {"logprob": -2.0}]},
                    finish_reason="tool_calls",
                )
            ]
        }
    )
    with pytest.raises(ValueError):
        t.result()
    t.add({"usage": {"prompt_tokens": 2, "completion_tokens": 2}})
    f = tmp_path / "records/actions.jsonl"
    f.parent.mkdir()
    f.write_text(json.dumps(t.result()) + "\n")
    meta = dict(
        actions=hashlib.sha256(f.read_bytes()).hexdigest(),
        submission=submission_digest(tmp_path),
        turns=1,
        policy_revision="frozen",
        policy="test",
        task="toy",
        status="no_submission",
    )
    suite.write(tmp_path / "agent.json", meta)
    result = dict(
        task="toy",
        agent=digest(meta),
        split="train",
        done=True,
        profile="sealed",
        reward_scheme=sol.SCHEME,
        status="no_submission",
        seed=6,
        reward=0.0,
    )
    data = training_episode(tmp_path, result)
    assert data["turns"][0]["loss_mask"] == [0, 0, 1, 1]
    assert data["turns"][0]["logprobs"] == [-1.0, -2.0]
    for key, value in (
        ("split", "test"),
        ("split", "dev"),
        ("agent", "stale"),
        ("reward_scheme", "eager"),
        ("reward", float("nan")),
    ):
        with pytest.raises(Review):
            training_episode(tmp_path, result | {key: value})
    f.write_text("changed")
    with pytest.raises(Review):
        training_episode(tmp_path, result)


def test_collect_train_cannot_fit_or_overlap(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from scripts.megakernel_step.v2.provision.__main__ import collect
    from scripts.megakernel_step.v2.provision.producer import produce
    from scripts.megakernel_step.v2.provision.gate import calibrate, audit
    from scripts.megakernel_step.v2.provision.capture import load

    class Adapter:
        bad = False

        def bindings(self, d):
            return {"$config.precision": "fp32", "$graph.activations": "fp32", "$config.embedding_width": 4}

        def evidence(self, d, dataset):
            return dict(producer="toy", graph="toy", runtime="toy", weights="toy", dataset=dataset)

        def capture(self, spec, split, files, seed):
            h, file = files[0]
            x = {
                "input_ids": torch.full((1, 32), int(file.read_text()), dtype=torch.int64),
                "valid": torch.ones(1, 32, dtype=torch.bool),
            }

            def run(x, state):
                return {"embedding": x["input_ids"][:, :4].float()}

            def broken(x, state):
                return {"embedding": torch.zeros(1, 4)}

            return produce(
                spec,
                split,
                [h],
                seed,
                [x],
                native=broken if self.bad and split == "train" else run,
                gold=run,
                mutants={"wrong_pooling": broken},
            )

    d = suite.pilot()["minilm_l6.bl1x32.embed"]
    model = Adapter()
    data = [tmp_path / f"{i}.txt" for i in range(11)]
    for i, f in enumerate(data):
        f.write_text(str(i + 1))
    root = tmp_path / "banks"
    bank = root / d.key

    def run():
        collect(d, model, data[:9], root, 2, 7, train=2, training_files=data[9:])
        ids = suite.read(bank / "index.json")
        return calibrate(d, bank, ids)

    gate = run()
    assert gate["status"] == "screened" and len(gate["splits"]["train"]) == 2
    assert audit(d, bank, gate) == gate
    suite.write(bank / "gate.json", gate)
    spec, _, _ = suite.contract(d, root)
    h = gate["splits"]["train"][0]
    sample = load(bank, h, d, evaluation=True)

    class Runner:
        def reset(self, s):
            assert not s

        def invoke(self, x):
            return x, {"embedding": x["input_ids"][:, :4].float()}, {}

    assert env.verify(Runner(), spec, gate, sample) == 0
    model.bad = True
    rejected = run()
    assert rejected["status"] == "review" and rejected["bounds"] == gate["bounds"]
    data[-1].write_text(data[0].read_text())
    with pytest.raises(Review, match="duplicate"):
        run()


def test_service_mount_and_tokenizer_pin(tmp_path):
    from scripts.megakernel_step.v2.rl.service import service_args, TOKENIZER_FILES

    checkpoint = tmp_path / "models--Qwen--Qwen4-35B-A3B" / "snapshots" / suite.REVISION
    suite.write(checkpoint / "model.safetensors.index.json", {"weight_map": {"a": "a.safetensors"}})
    with pytest.raises(Review):
        service_args(tmp_path, "endpoint", "gpu")
    for f in (*TOKENIZER_FILES, "a.safetensors"):
        (checkpoint / f).touch()
    cmd = service_args(tmp_path, "endpoint", "gpu")
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--served-model-name") + 1] == suite.POLICY
    assert cmd[cmd.index("serve") + 1].endswith(suite.REVISION)
    assert "--trust-remote-code" in cmd and "--quantization" not in cmd
    budget = opencode.config()["provider"]["rollout"]["models"]["policy"]["limit"]
    assert int(cmd[cmd.index("--max-model-len") + 1]) >= 2 * budget["context"]
    assert not any("docker.sock" in x for x in cmd)


def test_group_requires_matched_training_episodes(tmp_path):
    from scripts.megakernel_step.v2.rl.training import group_summary

    def episode(i, reward, *, seed=5, setup="pack", ident=None, status="passed", launch_policy="single"):
        common = dict(
            task="toy",
            profile="sealed",
            reward_scheme=sol.SCHEME,
            agent=ident or str(i),
            launch_policy=launch_policy,
            policy="local",
            status=status,
            reward=reward,
            seed=seed,
        )
        folder = tmp_path / str(i)
        suite.write(folder / "result.json", common | dict(split="train", done=True))
        suite.write(folder / "trajectory.json", common | dict(setup=setup, revision="v1"))

    episode(0, 0.0, status="wrong_answer")
    episode(1, 0.5)
    group = group_summary(tmp_path, 2)
    assert group["launch_policy"] == "single"
    assert group["status"] == "ready" and group["reward_scheme"] == sol.SCHEME
    assert [t["advantage"] for t in group["members"]] == [-1, 1]
    path = tmp_path / "1/trajectory.json"
    suite.write(path, suite.read(path) | {"reward_scheme": "eager"})
    with pytest.raises(Review, match="unmatched"):
        group_summary(tmp_path, 2)
    episode(1, 0.0, status="no_submission")
    group = group_summary(tmp_path, 2)
    assert group["status"] == "flat" and group["std"] == 0
    assert [t["advantage"] for t in group["members"]] == [0, 0]
    episode(1, 0.0, status="timeout")
    assert group_summary(tmp_path, 2)["status"] == "incomplete"
    for mismatch in [dict(seed=42), dict(setup="other"), dict(ident="0"), dict(launch_policy="sequence")]:
        episode(1, 0.5, **mismatch)
        with pytest.raises(Review, match="unmatched"):
            group_summary(tmp_path, 2)


def test_group_command_and_layout(monkeypatch):
    from scripts.megakernel_step.v2.rl import __main__ as cli
    from pathlib import Path
    import sys

    k = suite.KEYS[0]
    assert cli.members(k, 1) == [Path(k)]
    assert cli.members(k, 2) == [Path(k) / "0", Path(k) / "1"]
    cmd = [
        "rl",
        "grade",
        "--group-size",
        "2",
        "--root",
        "r",
        "--hub",
        "h",
        "--out",
        "o",
        "--samples",
        "s",
        "--commitment",
        "c",
        "--split",
        "test",
    ]
    monkeypatch.setattr(sys, "argv", cmd)
    with pytest.raises(SystemExit):
        cli.main()


def test_only_copy_starter_pair_and_reject_assisted_test(tmp_path):
    from scripts.megakernel_step.v2.rl.__main__ import grade_one
    from pathlib import Path

    starter, task = tmp_path / "source", tmp_path / "task"
    starter.mkdir()
    task.mkdir()
    (starter / "step.cu").write_text("#error TODO")
    (starter / "launch.json").write_text("{}")
    (starter / "extra").write_text("private")
    suite.install_starter(task, starter)
    assert {e.name for e in (task / "starter").iterdir()} == {"step.cu", "launch.json"}
    (starter / "step.cu").unlink()
    (starter / "step.cu").symlink_to(starter / "extra")
    with pytest.raises(Review, match="invalid starter"):
        suite.install_starter(task, starter)
    suite.write(task / "agent.json", dict(task="task", assisted=True, status="completed"))
    args = SimpleNamespace(seed=1337, solution=None, samples=tmp_path, out=tmp_path / "rewards", split="test")
    with pytest.raises(Review, match="starter exercises"):
        grade_one(args, "task", SimpleNamespace(reset=lambda seed: {}), Path("task"))


def test_agent_pack_rejects_modified_and_extra_files(tmp_path):
    task = tmp_path / "TASK.md"
    task.write_text("exercise")
    manifest = tmp_path / "assets.json"
    suite.write(manifest, {"TASK.md": hashlib.sha256(task.read_bytes()).hexdigest()})
    assert opencode.verified_assets(tmp_path) == hashlib.sha256(manifest.read_bytes()).hexdigest()
    task.write_text("different")
    with pytest.raises(Review, match="changed"):
        opencode.verified_assets(tmp_path)
    task.write_text("exercise")
    (tmp_path / "extra").write_text("private")
    with pytest.raises(Review, match="changed"):
        opencode.verified_assets(tmp_path)
    (tmp_path / "link").symlink_to(task)
    with pytest.raises(Review, match="unexpected"):
        opencode.verified_assets(tmp_path)
