"""CPU contract tests for the one-tray Miles adapter."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts.megakernel_step.v2.checks import Review
from scripts.megakernel_step.v2.schema import digest
from scripts.megakernel_step.v2.rl import runner, suite
from scripts.megakernel_step.v2.rl.miles_smoke import cases, grader, hls_rm, metrics


def test_training_prompts_and_allowlist(tmp_path):
    cases.prompts(tmp_path)
    for name, case in cases.CASES.items():
        assert case.key in suite.pilot()
        assert cases.parse(name, case.control)
        assert case.control not in (tmp_path / "train.jsonl").read_text()
    train, evaluation = [
        [json.loads(x) for x in (tmp_path / f"{phase}.jsonl").read_text().splitlines()]
        for phase in ("train", "eval")
    ]
    assert len(train) == len(cases.CASES) == 4
    assert evaluation == [r | {"metadata": {"phase": "eval"}} for r in train]
    assert cases.parse("qwen", "gg [ e ] * uu[e];") == "gg [ e ] * uu [ e ]"
    for text in ("gg[0]", "gg[e+1]", "*gg", "gg[e][e]", "x", "logf(1)", ")(1", "{}", "#define", "1/*...*/"):
        assert cases.parse("qwen", text) is None


def test_tray_selects_exactly_one_gpu(monkeypatch):
    monkeypatch.setattr(
        runner.subprocess, "check_output", lambda *a, **kw: "GPU-00\nGPU-11\nGPU-22\nGPU-33\n"
    )
    assert runner.uuid_for_gpu("GPU-33") == "GPU-33"
    for gpu in (None, "GPU-44", "GPU-00,GPU-11"):
        with pytest.raises(Review):
            runner.uuid_for_gpu(gpu)


def test_control_cache_and_split_separation(tmp_path, monkeypatch):
    profiles = {case.key: name for name, case in cases.CASES.items()}
    suite.write(tmp_path / "profiles.json", profiles)
    for name in cases.CASES:
        d = tmp_path / name
        suite.write(d / "launch.json", suite.LAUNCH)
        (d / "step.cu").write_text("return (HLS_EXPR);")
    calls = []

    class Env:
        def __init__(self, key, root, hub, *, commitment, split, gpu_uuid):
            self.commitment = commitment
            self.split = split

        def reset(self, seed):
            assert seed == 1337

        def step(self, pair, *, private):
            assert (pair / "step.cu").read_text() == "return (expm1f ( x ));"
            calls.append(self.split)
            suite.write(private, {})
            return dict(reward=0.1, status="passed")

    monkeypatch.setattr(grader, "MegakernelEnv", Env)
    args = dict(root=tmp_path, hub=tmp_path, starters=tmp_path, out=tmp_path, gpu_uuid=None)
    with pytest.raises(ValueError, match="commitment"):
        grader.Grader(**args, split="train", commitment="bad")
    for split in ("train", "test"):
        g = grader.Grader(**args, split=split, commitment=digest(profiles))
        assert g.grade("encodec", "wrong")["reward"] == 0
        assert not g.grade("encodec", "expm1f(x)")["cached"]
        assert g.grade("encodec", "expm1f ( x );")["cached"]
    assert calls == ["train", "test"]
    with pytest.raises(ValueError, match="training grades"):
        g.serve(tmp_path)


def test_miles_ipc_error_is_not_a_zero_reward(tmp_path, monkeypatch):
    monkeypatch.setattr(hls_rm, "IPC", tmp_path)
    monkeypatch.setattr(hls_rm, "SAMPLES", tmp_path / "samples.jsonl")
    sample = SimpleNamespace(
        response="`expm1f(x)`",
        label="encodec",
        metadata={"phase": "eval"},
        index=5,
        group_index=None,
        response_length=8,
    )

    async def once(grade):
        task = asyncio.create_task(hls_rm.score(None, sample))
        await asyncio.sleep(0)
        grader.respond(next(tmp_path.glob("*.req")), grade)
        return await task

    def success(name, expr):
        assert (name, expr) == ("encodec", "expm1f(x)")
        return {"reward": 0.2, "status": "passed"}

    def broken(*args):
        raise Review("private failure")

    assert asyncio.run(once(success)) == 0.2
    with pytest.raises(RuntimeError, match="infrastructure"):
        asyncio.run(once(broken))
    event = suite.read(hls_rm.SAMPLES)
    assert event["phase"] == "eval" and event["reward"] == 0.2 and event["raw"] == sample.response


def test_batches_and_heldout_accounting(tmp_path):
    def batch(train):
        size = metrics.GROUP if train else metrics.EVAL
        return [
            dict(
                phase="train" if train else "eval",
                group=j if train else None,
                idx=j * size + i,
                task=name,
                response="1",
                raw="1",
                n=1,
                reward=0.05,
                status="passed",
            )
            for j, name in enumerate(cases.CASES)
            for i in range(size)
        ]

    path = tmp_path / "samples.jsonl"
    rows = batch(False) + batch(True) + batch(False)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    groups = metrics.batches(path, 1)
    held = metrics.audit(groups, lambda *_: dict(status="wrong_answer", reward=0))
    assert len(held) == 64
    records = metrics.summarize(groups, held, {1: {"grad_norm": 3.0}})
    assert records[0]["success"] == 1 and records[0]["heldout_pass"] == 0
    assert records[5]["grad_norm"] == 3 and "heldout_pass" not in records[5]
    with pytest.raises(ValueError, match="held-out"):
        metrics.summarize(groups, held[:-1], {1: {}})
    with path.open("a") as stream:
        stream.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        metrics.batches(path, 1)
