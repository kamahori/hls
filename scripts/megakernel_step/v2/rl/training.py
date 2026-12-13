"""Private, per-turn token records. A reward belongs to the entire episode."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import select
import statistics
import subprocess
import uuid

from ..checks import Review
from ..schema import digest
from .sol import SCHEME
from .suite import HERE, IMAGE, LAUNCH_POLICIES, read


@contextmanager
def collector(endpoint, directory, model, disable_thinking=False):
    """The loopback relay writes token evidence to a directory absent from OpenCode."""
    nonce = uuid.uuid4().hex
    name = "rl-record-" + nonce
    directory.mkdir(mode=0o700)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "container:" + endpoint,
        "--name",
        name,
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=1g",
        "--pids-limit=64",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{HERE / 'recorder.py'}:/recorder.py:ro",
        "-v",
        f"{directory.resolve()}:/records:rw",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "--entrypoint",
        "python",
        IMAGE,
        "-B",
        "-u",
        "/recorder.py",
        nonce,
        model,
        "off" if disable_thinking else "default",
    ]
    with (directory / "collector.log").open("wb") as stream:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stream)
        try:
            if not select.select([proc.stdout], [], [], 60)[0]:
                raise Review("token recorder startup timeout")
            port = proc.stdout.readline().strip()
            if not port.isdigit():
                raise Review("token recorder startup failed")
            yield f"http://127.0.0.1:{int(port)}/{nonce}/v1"
        finally:
            subprocess.run(
                ["docker", "rm", "-f", name], timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            proc.wait(timeout=20)
            proc.stdout.close()


def submission_digest(path):
    return digest(
        {
            n: hashlib.sha256((path / n).read_bytes()).hexdigest()
            for n in ("step.cu", "launch.json")
            if (path / n).is_file()
        }
    )


def training_episode(sample, result):
    """Only join complete actions to training rewards. Never tokenize rendered text."""
    sample = Path(sample)
    meta = read(sample / "agent.json")
    if result.get("split") != "train" or not result.get("done") or result.get("task") != meta["task"]:
        raise Review("requires a completed training episode")
    if (
        meta["status"] not in ("completed", "no_submission")
        or result.get("launch_policy", "single") not in LAUNCH_POLICIES
        or result.get("launch_policy", "single") != meta.get("launch_policy", "single")
        or not meta.get("policy_revision")
        or result.get("agent") != digest(meta)
        or meta.get("submission") != submission_digest(sample)
    ):
        raise Review("uncommitted training episode")
    file = sample / "records/actions.jsonl"
    if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != meta.get("actions"):
        raise Review("missing or changed token stream")
    turns = [json.loads(line) for line in file.read_text().splitlines()]
    if not turns or len(turns) != meta["turns"]:
        raise Review("incomplete tool trajectory")
    for action in turns:
        p, y, a = action["prompt_ids"], action["response_ids"], action["logprobs"]
        if (
            not p
            or not y
            or len(y) != len(a)
            or not all(math.isfinite(q) for q in a)
            or any(type(t) is not int or t < 0 for t in p + y)
        ):
            raise Review("invalid action alignment")
        action["loss_mask"] = [0] * len(p) + [1] * len(y)
    if result.get("reward_scheme") != SCHEME or not 0 <= result["reward"] <= 1:
        raise Review("invalid terminal reward")
    return {
        "policy": meta["policy"],
        "revision": meta["policy_revision"],
        "setup": digest(
            {
                k: meta.get(k)
                for k in (
                    "binary",
                    "image",
                    "settings",
                    "prompt",
                    "assets",
                    "disable_thinking",
                    "budget_seconds",
                    "step_cap",
                    "ripgrep",
                )
            }
        ),
        "task": meta["task"],
        "reward": result["reward"],
        "launch_policy": result.get("launch_policy", "single"),
        "reward_scheme": SCHEME,
        "status": result["status"],
        "seed": result["seed"],
        "profile": result["profile"],
        "agent": result["agent"],
        "turns": turns,
    }


def group_summary(folder, size):
    """Emit one advantage per episode. Reject partial groups or mismatched contexts."""
    rewards, agents = [], set()
    context = None
    for i in range(size):
        path = folder / str(i)
        result = read(path / "result.json")
        if result.get("status") == "timeout":
            return {"status": "incomplete", "size": size}
        t = read(path / "trajectory.json")
        signature = tuple(t[k] for k in ("task", "profile", "policy", "revision", "setup", "seed"))
        signature += (t.get("launch_policy", "single"),)
        if (
            signature[-1] not in LAUNCH_POLICIES
            or signature[-1] != result.get("launch_policy", "single")
            or result.get("split") != "train"
            or result.get("reward_scheme") != SCHEME
            or t.get("reward_scheme") != SCHEME
            or not result.get("done")
            or any(
                t[k] != result[k] for k in ("agent", "policy", "reward", "status", "task", "profile", "seed")
            )
            or context is not None
            and context != signature
            or t["agent"] in agents
            or not 0 <= t["reward"] <= 1
        ):
            raise Review("unmatched or repeated rollout")
        agents.add(t["agent"])
        rewards.append(t["reward"])
        context = signature
    avg, sd = statistics.mean(rewards), statistics.pstdev(rewards)
    return {
        "status": "ready" if sd else "flat",
        "size": size,
        "reward_scheme": SCHEME,
        "launch_policy": context[-1],
        "mean": avg,
        "std": sd,
        "members": [
            {"trajectory": f"{i}/trajectory.json", "reward": r, "advantage": (r - avg) / sd if sd else 0.0}
            for i, r in enumerate(rewards)
        ],
    }
