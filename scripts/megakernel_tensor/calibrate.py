"""Calibrate a tensor-step unit's tolerance on a GPU, and check it against the baseline and a control.

    python scripts/megakernel_tensor/calibrate.py rows   --model dac_44k --config enc_a10s_b1 --calls 8 --out rows.json
    python scripts/megakernel_tensor/calibrate.py run    --model dac_44k --config enc_a10s_b1 --rows rows.json \
                                                         --weights DIR --out result.json [--variants native,baseline,control]
    python scripts/megakernel_tensor/calibrate.py write  result.json [result.json ...]   # into common/tolerances.json

``rows`` builds calls the way provisioning does (the bundle's own dataset block, ``corpus()``), or,
for a layer unit, reads a capture file (``--capture``). ``run`` runs every call through the unit's
``reference`` variant (the oracle), its ``native`` variant (the second implementation), the
``baseline`` variant (what the baseline server runs) and ``control`` (a deliberately unfaithful
variant: lower precision, or a skipped expert); it sets each output's tolerance from native vs
reference (``hls.tensor.calibrate``, margin 4) and reports whether the baseline passes it (it must)
and whether the control fails it (it should). ``write`` merges results into
``tasks/megakernels/common/tolerances.json``, which the ``tensor_tolerance`` block reads.

Run ``run`` inside a Slurm GPU job, in a venv with torch, transformers and (for a layer baseline)
vLLM, with ``PYTHONPATH=<worktree>/src:<worktree>``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

MARGIN = 4.0


def _bundle(model: str, config: str):
    from tasks.megakernels.common import assemble  # noqa: F401  (registers the blocks and units)
    from tasks.megakernels.common.manifest import read_bundle, read_card
    d = ROOT / "tasks" / "megakernels" / model
    return read_card(d), read_bundle(d / config)


def cmd_rows(a) -> None:
    from tasks.megakernels.common import tensor_step as ts
    card, bundle = _bundle(a.model, a.config)
    p = ts.Plan(checkpoint="", revision="", checkpoint_gib=1, unit=ts.UNITS[bundle.kind](card, bundle),
                launch_budget=None, memory_gib=0)  # type: ignore[arg-type]
    if a.capture:
        import numpy as np

        from hls.tensor.codec import encode, read_safetensors
        t = int(bundle.axes["tokens"])
        x = read_safetensors(a.capture)[0][f"hidden_t{t}"][2]
        rows = [{"session": f"c{i}", "calls": [{"op": "forward", "params": {},
                                                "inputs": {"hidden": encode(np.ascontiguousarray(x[i]), "bfloat16")
                                                           .model_dump()}}]} for i in range(min(a.calls, len(x)))]
    else:
        from tasks.megakernels.common.blocks import BLOCKS
        ds = BLOCKS.get("dataset", bundle.blocks.dataset).make(card, bundle, p).dataset
        ds = ds.model_copy(update={"n_calls": a.calls}) if "n_calls" in type(ds).model_fields else ds
        rows = list(ds.corpus())
    Path(a.out).write_text(json.dumps(rows))
    print(f"{len(rows)} rows -> {a.out}")


def _run_variant(unit_path, kwargs, weights, variant, rows):
    import torch

    from tasks.megakernels.servers.tensor_wire import Call, from_wire, load_unit, to_wire
    t0 = time.time()
    unit = load_unit(unit_path, weights, variant, "cuda", **kwargs)
    load_s = time.time() - t0
    outs, times = [], []
    for row in rows:
        for k, call in enumerate(row["calls"]):
            c = Call(session=row["session"], step=k, op=call["op"], reset=k == 0,
                     inputs={n: from_wire(t, "cuda") for n, t in call["inputs"].items()}, params=call["params"])
            with torch.inference_mode():
                for _ in range(2 if variant == "baseline" else 1):   # one warm-up for the compiled baseline
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    res = unit(c)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t
            times.append(dt)
            outs.append({n: to_wire(v) for n, v in res.items()})
    del unit
    torch.cuda.empty_cache()
    return outs, {"load_s": round(load_s, 2), "median_call_ms": round(1000 * sorted(times)[len(times) // 2], 3)}


def cmd_run(a) -> None:
    import torch

    from hls.core.payloads import WireTensor
    from hls.tensor.compare import calibrate, compare
    from tasks.megakernels.common import tensor_step as ts
    card, bundle = _bundle(a.model, a.config)
    u = ts.UNITS[bundle.kind](card, bundle)
    rows = json.loads(Path(a.rows).read_text())
    res: dict = {"key": u.tolerance_key, "model": a.model, "config": a.config, "unit": u.impl, "kwargs": u.kwargs,
                 "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "calls": sum(len(r["calls"]) for r in rows),
                 "margin": MARGIN, "timing": {}}
    variants = ["reference"] + a.variants.split(",")
    outs = {}
    for v in variants:
        print(f"[{v}] running", flush=True)
        outs[v], res["timing"][v] = _run_variant(u.impl, u.kwargs, a.weights, v, rows)
        print(f"[{v}] {res['timing'][v]}", flush=True)
    ref = outs["reference"]
    names = sorted(ref[0])
    W = WireTensor.model_validate
    tols, obs = {}, {}
    for n in names:
        tol, ob = calibrate([(W(o[n]), W(r[n])) for o, r in zip(outs["native"], ref)], margin=MARGIN)
        tols[n], obs[n] = tol, ob
    res["outputs"] = {n: t.model_dump() for n, t in tols.items()}
    res["observed_native_vs_reference"] = obs
    checks = {}
    for v in variants[1:]:
        per = []
        for o, r in zip(outs[v], ref):
            per.append(all(compare(W(o[n]), W(r[n]), tols[n])["passed"] for n in names))
        worst = {}
        for n in names:
            ds = [compare(W(o[n]), W(r[n]), tols[n]) for o, r in zip(outs[v], ref)]
            worst[n] = {k: max(d.get(k, 0.0) or 0.0 for d in ds) for k in ("rel_l2", "row_err_max", "bad_rows", "mismatch")}
            worst[n]["reasons"] = sorted({d["reason"] for d in ds if d.get("reason")})[:3]
        checks[v] = {"passed_calls": sum(per), "calls": len(per), "worst": worst}
    res["checks"] = checks
    ok_base = checks.get("baseline", {}).get("passed_calls") == checks.get("baseline", {}).get("calls")
    ok_ctl = checks.get("control", {}).get("passed_calls", 0) < checks.get("control", {}).get("calls", 1)
    res["valid"] = bool(ok_base and ok_ctl)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("key", "valid", "checks", "timing")}, indent=1))


def cmd_write(a) -> None:
    from tasks.megakernels.common.tensor_step import TOLERANCES_FILE
    table = json.loads(TOLERANCES_FILE.read_text()) if TOLERANCES_FILE.exists() else {}
    for f in a.results:
        r = json.loads(Path(f).read_text())
        if not r.get("valid") and not a.force:
            print(f"skip {r['key']}: not valid (baseline must pass, control must fail): {r['checks']}")
            continue
        for n, t in r["outputs"].items():      # integer outputs: the current margin (hls.tensor.compare.calibrate)
            obs = r["observed_native_vs_reference"][n]
            if t.get("max_mismatch") is not None and "mismatch_max" in obs:
                t["max_mismatch"] = 2.0 * obs["mismatch_max"]
                for v, c in r["checks"].items():
                    worst = c["worst"][n]["mismatch"]
                    if v != "control" and worst > t["max_mismatch"]:
                        raise SystemExit(f"{r['key']}: {v} mismatch {worst} over the bar {t['max_mismatch']}")
        table[r["key"]] = {"outputs": r["outputs"], "observed": r["observed_native_vs_reference"],
                           "calibrated_on": f"{r['model']}/{r['config']}, {r['calls']} calls, {r['gpu']}, torch {r['torch']}",
                           "margin": r["margin"],
                           "checks": {v: f"{c['passed_calls']}/{c['calls']} calls pass" for v, c in r["checks"].items()}}
        print(f"wrote {r['key']}")
    TOLERANCES_FILE.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--model", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--calls", type=int, default=8)
    r.add_argument("--capture", default="")
    r.add_argument("--out", required=True)
    x = sub.add_parser("run")
    x.add_argument("--model", required=True)
    x.add_argument("--config", required=True)
    x.add_argument("--rows", required=True)
    x.add_argument("--weights", required=True)
    x.add_argument("--variants", default="native,baseline,control")
    x.add_argument("--out", required=True)
    w = sub.add_parser("write")
    w.add_argument("results", nargs="+")
    w.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"rows": cmd_rows, "run": cmd_run, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    main()
