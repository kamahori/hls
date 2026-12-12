"""Smoke-test a step task's host end to end: serve a submission and the baseline through
``step_host.py`` over http, replay sessions, compare every step with the reference under the
calibrated tolerances, and print the step times.

    python scripts/megakernel_step/smoke.py --model qwen3_06b --config step_bf16_b8_s2k --submission naive_step.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tasks" / "megakernels" / "servers"))

from hls.core.payloads import WireTensor  # noqa: E402
from hls.tensor import compare  # noqa: E402
from tasks.megakernels.common import step as S  # noqa: E402
from tasks.megakernels.common.manifest import bundles  # noqa: E402

HOST = ROOT / "tasks" / "megakernels" / "servers" / "step_host.py"


def post(port: int, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/step", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def start(variant: str, kwargs: dict, port: int, weights: str, submission: str | None, log: Path):
    cmd = [sys.executable, str(HOST), "--port", str(port), "--unit", "unit_llm_step:LLMStep",
           "--kwargs", json.dumps(kwargs), "--variant", variant]
    if submission:
        cmd += ["--module", submission]
    env = {**os.environ, "HLS_WEIGHTS_DIR": weights}
    return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, env=env)


def wait(port: int, proc, log: Path, budget: float = 1800) -> None:
    t = time.time()
    while time.time() - t < budget:
        if proc.poll() is not None:
            raise SystemExit(f"host on {port} exited:\n{log.read_text()[-3000:]}")
        try:
            post(port, {"session": "probe", "step": 0, "op": "probe", "reset": True, "params": {}, "inputs": {}})
            return
        except OSError:
            time.sleep(2)
    raise SystemExit(f"host on {port} not ready")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--logs", type=Path, default=Path("."))
    args = ap.parse_args()
    card, bundle = next((c, b) for c, b in bundles() if c.key == args.model and b.config == args.config)
    _, _, _, kwargs = S.shape_of(bundle)
    tol = S.tolerances(card.key, kwargs["op"])
    from huggingface_hub import snapshot_download
    weights = snapshot_download(card.checkpoint.repo, revision=card.checkpoint.revision,
                                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    from tensor_wire import Call, to_wire
    from unit_llm_step import LLMStep
    procs = {"host": start("host", kwargs, 18801, weights, args.submission, args.logs / "host.log"),
             "baseline": start("baseline", kwargs, 18802, weights, None, args.logs / "baseline.log")}
    try:
        wait(18801, procs["host"], args.logs / "host.log")
        wait(18802, procs["baseline"], args.logs / "baseline.log")
        steps = S.STEPS if kwargs["op"] == "decode" else 1
        seeds = [7000 + i for i in range(args.sessions)]
        replies = {"host": [], "baseline": []}
        for name, port in (("host", 18801), ("baseline", 18802)):
            for seed in seeds:
                post(port, {"session": f"s{seed}", "step": 0, "op": "setup", "reset": True, "params": {"seed": seed}})
                for k in range(steps):
                    replies[name].append(post(port, {"session": f"s{seed}", "step": k + 1, "op": kwargs["op"],
                                                     "reset": False, "params": {"seed": seed, "index": k}}))
        for p in procs.values():
            p.terminate()
            p.wait()
        ref = LLMStep(weights, "reference", "cuda", **kwargs)
        refs = []
        for seed in seeds:
            ref(Call("r", 0, "setup", True, {}, {"seed": seed}))
            for k in range(steps):
                o = ref(Call("r", k + 1, kwargs["op"], False, {}, {"seed": seed, "index": k}))
                refs.append({n: WireTensor.model_validate(to_wire(t)) for n, t in o.items()})
        for name, rs in replies.items():
            ms = sorted(r["step_ms"] for r in rs)
            fails = []
            for i, (r, want) in enumerate(zip(rs, refs)):
                for n, t in (tol or {}).items():
                    d = compare(WireTensor.model_validate(r["outputs"][n]), want[n], t)
                    if not d["passed"]:
                        fails.append(f"call {i} {n}: {d['reason']}")
            print(f"{args.model}/{args.config} {name}: median step {ms[len(ms) // 2]:.3f} ms (min {ms[0]:.3f}), "
                  f"{len(rs)} calls, {'PASS' if not fails else 'FAIL ' + '; '.join(fails[:3])}"
                  f"{'' if tol else ' (no tolerances: not compared)'}", flush=True)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
