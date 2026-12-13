"""Trusted single-consumer grader. Only the host sees the bank, CUDA starters and held-out results."""

import json
import statistics
import time
import traceback

from ...schema import digest
from ..env import MegakernelEnv
from ..suite import read, write
from .cases import CASES, MARKER, parse, starter

SEED = 1337


class Grader:
    def __init__(self, *, root, hub, commitment, starters, out, gpu_uuid, split):
        profiles = read(root / "profiles.json")
        if digest(profiles) != commitment:
            raise ValueError("unexpected bank commitment")
        self.directory = out / "grades" / split
        self.templates = {name: starter(starters, name) for name in CASES}
        self.envs = {
            name: MegakernelEnv(
                case.key, root, hub, commitment=profiles[case.key], split=split, gpu_uuid=gpu_uuid
            )
            for name, case in CASES.items()
        }

    def grade(self, name, response):
        if name not in CASES or not isinstance(response, str) or len(response) > 4000:
            raise ValueError("bad grader request")
        expr = parse(name, response)
        if expr is None:
            return dict(status="invalid_expression", reward=0.0, cached=False)
        template, launch = self.templates[name]
        code = template.replace(MARKER, expr)
        env = self.envs[name]
        key = digest([env.commitment, SEED, code, launch])
        directory = self.directory / name / key
        result = directory / "result.json"
        if result.is_file():
            return read(result) | dict(cached=True)
        pair = directory / "solution"
        pair.mkdir(parents=True, exist_ok=True)
        (pair / "step.cu").write_text(code)
        (pair / "launch.json").write_text(launch)
        env.reset(SEED)
        log = directory / "private.json"
        res = env.step(pair, private=log)
        times = [t for ts in read(log).get("timings_ns", {}).values() for t in ts]
        record = dict(
            status=res["status"],
            reward=res["reward"],
            hash=key,
            ms=statistics.median(times) / 1e6 if times else None,
        )
        tmp = result.with_suffix(".tmp")
        write(tmp, record)
        tmp.replace(result)
        return record | dict(cached=False)

    def serve(self, ipc):
        if self.directory.name != "train":
            raise ValueError("only training grades may be sent to Miles")
        for name, case in CASES.items():
            if self.grade(name, case.control)["status"] != "passed":
                raise RuntimeError(f"{name} control failed")
        (ipc / "ready").touch()
        while True:
            work = sorted(ipc.glob("*.req"))
            if not work:
                time.sleep(0.15)
            for path in work:
                respond(path, self.grade)


def respond(path, grade):
    try:
        # Fixed split and seed. Never accept paths or grading options over IPC.
        if path.is_symlink() or path.stat().st_size > 65536:
            raise ValueError("invalid IPC request")
        req = read(path)
        result = grade(req["task"], req["response"])
    except Exception:
        traceback.print_exc()
        result = dict(error="HLS grading infrastructure failure")
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    tmp.replace(path.with_suffix(".reply"))
    path.unlink()
