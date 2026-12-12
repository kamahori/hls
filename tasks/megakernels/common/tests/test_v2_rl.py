"""Offline contract, split, grading, audit, and policy trace tests."""

from collections import Counter
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from scripts.megakernel_step.v2.checks import Review
from scripts.megakernel_step.v2.rl import env, opencode, runner, suite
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


def test_reward_uses_matched_medians():
    base = {"a": dict(ns=[9, 10, 20], median_ns=10), "b": dict(ns=[20, 20, 20], median_ns=20)}
    assert env.reward(base, {"a": [10, 10, 100]}) == 0.5
    assert env.reward(base, {"a": [4, 5, 10], "b": [1, 40, 70]}) == pytest.approx((2 / 9) ** 0.5)
    for times in ([1], [0, 0, 1], [1, float("inf"), float("inf")]):
        with pytest.raises(Review):
            env.reward(base, {"a": times})
    with pytest.raises(Review):
        env.reward(base, {})


@pytest.mark.parametrize(
    "bad",
    [
        {"blocks": 0},
        {"cooperative": 1},
        {"scratch_bytes": 2**31 + 1},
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
    trace(2)
    with pytest.raises(runner.Rejected):
        runner.validate_activity(tmp_path, [(12, 20)])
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
        status="no_submission",
        seed=6,
        reward=0.0,
    )
    data = training_episode(tmp_path, result)
    assert data["turns"][0]["loss_mask"] == [0, 0, 1, 1]
    assert data["turns"][0]["logprobs"] == [-1.0, -2.0]
    for key, value in (("split", "test"), ("split", "dev"), ("agent", "stale"), ("reward", float("nan"))):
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

    def episode(i, reward, *, seed=5, setup="pack", ident=None, status="passed"):
        common = dict(
            task="toy",
            profile="sealed",
            agent=ident or str(i),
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
    assert group["status"] == "ready"
    assert [t["advantage"] for t in group["members"]] == [-1, 1]
    episode(1, 0.0, status="no_submission")
    group = group_summary(tmp_path, 2)
    assert group["status"] == "flat" and group["std"] == 0
    assert [t["advantage"] for t in group["members"]] == [0, 0]
    episode(1, 0.0, status="timeout")
    assert group_summary(tmp_path, 2)["status"] == "incomplete"
    for mismatch in [dict(seed=42), dict(setup="other"), dict(ident="0")]:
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
