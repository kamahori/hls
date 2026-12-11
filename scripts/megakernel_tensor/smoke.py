"""Drive a tensor-step bundle end to end by hand: baseline server, HLS client, verifier, scorer.

    HLS_WEIGHTS_DIR=DIR python scripts/megakernel_tensor/smoke.py --model dac_44k --config enc_a10s_b1 \
        --rows rows.json [--server-python PY] [--port 8123]

What HLS's stages would do, on one host without its substrates (docs/megakernel-tasks-tensor.md):
start the bundle's baseline server (``servers/server_tensor_step.py`` with the bundle's
``serve_command``), wait for ``/health`` and the protocol's readiness probe, send every call of the
rows (``calibrate.py rows``) as the drive does -- ``TensorCallsDataset.items_at``, the driver's
metadata, ``HTTPArtifactClient`` -- into a trace, then run the bundle's own verifiers (the
reference engine loads in this process) and score the trace with its SLO and scorer. Run it in a
Slurm GPU job, in a venv with torch, transformers and the HLS sources on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


async def _drive(task, items, url: str):
    import httpx

    from hls.artifact.artifact_client import HTTPArtifactClient
    from hls.core.trace import TraceEvent
    from hls.spec.drivers import harness_now, stamp_request, user_message

    client = HTTPArtifactClient(task.contract, url, request_timeout_sec=600)
    async with httpx.AsyncClient() as c:
        r = await c.post(url + task.contract.path, json=task.contract.protocol.probe_request(), timeout=60)
        assert r.status_code == 200 and r.json() == {"outputs": {}}, r.text
    events = []
    for item in items:
        for k, turn in enumerate(item.turns):
            req = stamp_request(turn, [user_message(turn)], tenant_id="calls", session_id=item.request_id,
                                turn_idx=k, max_tokens=None)
            t0 = harness_now()
            resp = await client.submit(req)
            t1 = harness_now()
            events.append(TraceEvent(request_id=f"{item.request_id}.{k}", session_id=item.request_id, turn_index=k,
                                     input=req, response=resp, t_send=t0, t_recv=t1))
    return events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--server-python", default=sys.executable)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from hls.core.trace import Trace
    from hls.spec.datasets import SOURCE_INDEX, Split
    from hls.verify.base import EngineAccessor, capability_providers, check_wiring
    from tasks.megakernels.common.assemble import KINDS
    from tasks.megakernels.common.manifest import read_bundle, read_card

    d = ROOT / "tasks" / "megakernels" / a.model
    card, bundle = read_card(d), read_bundle(d / a.config)
    bundle = bundle.model_copy(update={"status": bundle.status.model_copy(update={"ready": True, "waiting_for": ()})})
    if bundle.kind == "layer":
        # The calls come from --rows; a capture not yet published only needs a name here.
        from tasks.megakernels.common import layer
        layer.CAPTURES.setdefault((card.key, str(bundle.axes["layer_type"])),
                                  ("unpublished/capture", "0" * 40, "capture.safetensors"))
    built = KINDS[bundle.kind](card, bundle)
    task = built.TASK
    (tenant,) = task.tenants
    check_wiring(tenant.verifiers, task.contract, tenant.workload.slo)

    rows = json.loads(Path(a.rows).read_text())
    tmp = Path(tempfile.mkdtemp(prefix="tensor-smoke-"))
    (tmp / "dev").mkdir()
    (tmp / "dev" / "rows.json").write_text(json.dumps([{SOURCE_INDEX: i, **r} for i, r in enumerate(rows)]))
    items = list(tenant.data_source.dataset.items_at(tmp, Split.DEV))

    cmd = [a.server_python, str(ROOT / "tasks/megakernels/servers/server_tensor_step.py"), "--port", str(a.port),
           *task.baseline.serve_command]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'tasks/megakernels/servers'}"}
    server = subprocess.Popen(cmd, env=env)
    url = f"http://127.0.0.1:{a.port}"
    try:
        import httpx
        t = time.time()
        while True:
            if server.poll() is not None:
                raise SystemExit(f"server exited {server.returncode}")
            try:
                if httpx.get(url + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() - t > 900:
                raise SystemExit("server never became ready")
            time.sleep(2)
        print(f"server ready in {time.time() - t:.0f}s: {' '.join(cmd[1:])}", flush=True)
        events = asyncio.run(_drive(task, items, url))
    finally:
        server.terminate()
        server.wait(60)
    trace = Trace(events=events)
    lat = sorted(e.t_recv - e.t_send for e in events)
    print(f"{len(events)} calls, median {1000 * lat[len(lat) // 2]:.2f} ms", flush=True)

    report = {"task": task.id, "calls": len(events), "median_ms": 1000 * lat[len(lat) // 2]}
    for v in tenant.verifiers:
        providers = {cap: ref.build_engine(task) for cap, ref in capability_providers(v).items()}
        caps = {cap: eng.generate for cap, eng in providers.items()}
        verdict = asyncio.run(v.verify(EngineAccessor(artifact_events=events, cap_to_provider=caps)))
        report[type(v).__name__] = {"passed": verdict.passed, "diagnostics": verdict.diagnostics}
        print(type(v).__name__, "passed" if verdict.passed else "FAILED", json.dumps(verdict.diagnostics)[:600], flush=True)
    slo = tenant.workload.slo.apply(trace, tenant.workload)
    from hls.core.verdict import Verdict
    score = asyncio.run(task.scorer.score(task.tenants, trace, Verdict(passed=True), task.hardware))
    report["score_vs_budget"] = score.value
    report["slo"] = slo.diagnostics
    print("score against the budgets (no baseline credit):", score.value, json.dumps(slo.diagnostics), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
