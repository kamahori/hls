"""Calibrate a step task's tolerances: the baseline step against the float32 reference.

For each model and op (decode, prefill), run the model's step bundles' shapes -- up to three: the
smallest, the longest and the widest -- for ``--sessions`` seeded sessions each, first with the
step's baseline (transformers' forward at the checkpoint's precision, in a CUDA graph: what an
honest implementation at that precision looks like) and then with the reference (float32, TF32
off), and set each compared output's tolerance from their disagreement (``hls.tensor.calibrate``:
each call within 4x the worst disagreement, the run's mean within 2x the mean). Then a control must fail: the baseline with one middle decoder layer skipped. A model
whose controls pass, or whose baseline does not reproduce its own outputs, gets no tolerance. The
controls -- one middle decoder layer skipped, and every decoder weight rounded through float8 --
must each fail the run as the verifier judges it: a call past its bars, or an output's mean error
over the run past ``mean_rel_l2``.

Writes ``tasks/megakernels/common/step_tolerances.json`` (merging with what is there)::

    {"<model>": {"<op>": {"outputs": {"<name>": Tolerance}, "observed": {...}, "control": {...},
                          "shapes": [...], "transformers": "5.13.1", "gpu": "..."}}}

Runs on a GPU with torch 2.11 and transformers 5.13.1 (the agent layer's), weights from the
shared Hugging Face cache:

    python scripts/megakernel_step/calibrate.py --model qwen3_06b [--model ...] [--sessions 2]
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tasks" / "megakernels" / "servers"))

import torch  # noqa: E402

# The float32 reference and the equivalence check run at full precision.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from hls.core.payloads import WireTensor  # noqa: E402
from hls.tensor import calibrate, compare  # noqa: E402
from tasks.megakernels.common import step as S  # noqa: E402
from tasks.megakernels.common.manifest import bundles  # noqa: E402
from scripts.megakernel_step.sweep import eligible, save  # noqa: E402
from tensor_wire import Call, to_wire  # noqa: E402
from unit_llm_step import LLMStep, _from_pretrained, upcast  # noqa: E402

OUT = ROOT / "tasks" / "megakernels" / "common" / "step_tolerances.json"
MARGIN = 4.0
#: The run-level bar: twice the baseline's mean error. Measured on Qwen3-0.6B decode, an honest
#: bfloat16 step is 0.018 mean relative L2 from the float32 reference, weights rounded through
#: float8 0.088 and a skipped layer 0.22 (docs/megakernel-tasks-step.md).
MEAN_MARGIN = 2.0


def shapes_of(model: str, op: str) -> list[dict]:
    """Up to three of the model's step bundles' unit kwargs for *op*: smallest, longest, widest."""
    ks = []
    for card, b in bundles():
        if b.model == model and b.axes.get("mode") == op and eligible(b):
            ks.append(S.shape_of(b)[3])
    if not ks:
        return []

    def size(k):
        return k["batch"] * (k.get("length", 0) + k.get("chunk", 0))
    pick = [min(ks, key=size), max(ks, key=lambda k: (k.get("length", 0), k["batch"])),
            max(ks, key=lambda k: (k["batch"], k.get("length", 0)))]
    out = []
    for k in pick:
        if k not in out:
            out.append(k)
    return out


def snapshot(repo: str, revision: str | None) -> str:
    from huggingface_hub import constants, snapshot_download
    return snapshot_download(repo, revision=revision, local_files_only=constants.HF_HUB_OFFLINE,
                             allow_patterns=["*.json", "*.safetensors", "*.model",
                                             "*.txt", "*.py"])


class fp8_weights:
    """Within the block, every 2-D weight of the decoder layers is rounded through float8 e4m3 with
    a per-row scale (a precision cut a gate must catch); restored on exit."""

    def __init__(self, model) -> None:
        self.params = [p for n, p in model.named_parameters() if p.dim() == 2 and ".layers." in n]
        self.saved: list = []

    def __enter__(self):
        with torch.no_grad():
            for p in self.params:
                self.saved.append(p.detach().to("cpu", copy=True))
                scale = p.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / 448.0
                p.copy_(((p.float() / scale).to(torch.float8_e4m3fn).float() * scale).to(p.dtype))
        return self

    def __exit__(self, *exc) -> None:
        with torch.no_grad():
            for p, saved in zip(self.params, self.saved):
                p.copy_(saved.to(p.device))
        self.saved.clear()


def run(model, kwargs: dict, variant: str, seeds: list[int], skip_layer: bool = False) -> list[dict]:
    """Every step's outputs (on the wire) of *seeds*' sessions. With *skip_layer*, one middle
    decoder layer passes its input through -- hooked before the unit is built, so the baseline's
    graph (captured while the unit warms up) holds the skip too."""
    hook = None
    if skip_layer:
        layers = model.model.layers
        mid = layers[len(layers) // 2]

        def skip(module, args, kw, output):
            h = args[0] if args else kw["hidden_states"]
            return h if isinstance(output, torch.Tensor) else (h, *output[1:])
        hook = mid.register_forward_hook(skip, with_kwargs=True)
    unit = LLMStep("", variant, "cuda", model=model, **kwargs)
    outs = []
    steps = S.STEPS if kwargs["op"] == "decode" else 1
    try:
        for seed in seeds:
            unit(Call("cal", 0, "setup", True, {}, {"seed": seed}))
            for k in range(steps):
                o = unit(Call("cal", k + 1, kwargs["op"], False, {}, {"seed": seed, "index": k}))
                outs.append({n: WireTensor.model_validate(to_wire(t)) for n, t in o.items()})
    finally:
        if hook is not None:
            hook.remove()
        del unit
        gc.collect()
        torch.cuda.empty_cache()
    return outs


def clear_cache() -> None:
    """Collect cycles after the caller has dropped its last model reference."""
    gc.collect()
    torch.cuda.empty_cache()


def equivalence(src: str) -> dict:
    """Whether transformers' ``StaticCache`` path is the model's forward: the float32 reference's
    logits for a prefill in chunks then single-token steps, and for one whole prefill, against one
    forward over the whole sequence without a cache. A model whose cache path differs (its own
    cache class, a recurrent layer that does not carry state through ``StaticCache``) is no step
    task: the harness's state would not mean what the brief says."""
    from transformers import StaticCache
    from unit_llm_step import tokens
    model = _from_pretrained(src, "auto", "cuda", "sdpa")
    upcast(model)
    vocab = int(model.get_output_embeddings().weight.shape[0])
    b, prompt, steps, chunk = 2, 40, 6, 16
    ids = tokens(5, (b, prompt + steps), vocab).cuda()
    out = {}
    with torch.no_grad():
        full = model(ids).logits.float()
        for name, size in (("chunked", chunk), ("whole", prompt)):
            cache = StaticCache(config=model.config, max_cache_len=prompt + steps)
            errs = []
            for start in range(0, prompt, size):
                end = min(prompt, start + size)
                o = model(ids[:, start:end], past_key_values=cache, cache_position=torch.arange(start, end, device="cuda"),
                          use_cache=True)
            errs.append(float((o.logits[:, -1].float() - full[:, prompt - 1]).norm() / full[:, prompt - 1].norm()))
            for k in range(steps):
                pos = prompt + k
                o = model(ids[:, pos:pos + 1], past_key_values=cache, cache_position=torch.tensor([pos], device="cuda"),
                          use_cache=True)
                errs.append(float((o.logits[:, -1].float() - full[:, pos]).norm() / full[:, pos].norm()))
            out[name] = max(errs)
    del model, cache, o, full
    clear_cache()
    out["passed"] = out["whole"] < 1e-3
    # A model whose chunked prefill differs (a recurrent layer that does not carry its state
    # across chunks through ``StaticCache``) is prefilled whole, per row group.
    out["whole_prefill"] = out["chunked"] >= 1e-3
    return out


def calibrate_model(model_key: str, sessions: int, ops=("decode", "prefill")) -> dict:
    card = next(c for c, b in bundles() if c.key == model_key)
    src = snapshot(card.checkpoint.repo, card.checkpoint.revision)
    seeds = [1000 + i for i in range(sessions)]
    eq = equivalence(src)
    print(f"{model_key}: StaticCache equivalence {eq}", flush=True)
    if not eq["passed"]:
        return {"_rejected": {"equivalence": eq}}
    extra = {"whole_prefill": True} if eq["whole_prefill"] else {}
    result = {}
    for op in ops:
        try:
            entry, ok = calibrate_op(model_key, op, src, seeds, sessions, eq, extra)
        except Exception as e:  # noqa: BLE001 -- e.g. the baseline cannot hold a whole prefill
            import traceback
            traceback.print_exc()
            print(f"{model_key}/{op}: REJECTED {type(e).__name__}: {str(e)[:300]}", flush=True)
            result.setdefault("_rejected", {})[op] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            entry = None
        if entry is None:
            # Exception tracebacks can retain the model until the except block ends.
            clear_cache()
            continue
        if ok:
            result[op] = entry
        else:
            result.setdefault("_rejected", {})[op] = entry
    return result


def calibrate_op(model_key: str, op: str, src: str, seeds: list[int], sessions: int, eq: dict, extra: dict):
    """One op's calibration entry and whether it is accepted."""
    shapes = [{**k, **extra} for k in shapes_of(model_key, op)]
    if not shapes:
        return None, False
    t0 = time.time()
    base_model = _from_pretrained(src, "auto", "cuda", "sdpa")
    base = {json.dumps(k, sort_keys=True): run(base_model, k, "baseline", seeds) for k in shapes}
    again = run(base_model, shapes[0], "baseline", seeds[:1])
    control = {json.dumps(k, sort_keys=True): run(base_model, k, "baseline", seeds[:1], skip_layer=True)
               for k in shapes}
    with fp8_weights(base_model):
        fp8 = {json.dumps(k, sort_keys=True): run(base_model, k, "baseline", seeds[:1]) for k in shapes}
    del base_model
    clear_cache()
    ref_model = _from_pretrained(src, "auto", "cuda", "sdpa")
    dtype = "float32 compute on the checkpoint's weights (upcast)"
    ref = {key: run(ref_model, json.loads(key), "reference", seeds) for key in base}
    del ref_model
    clear_cache()
    # The baseline reproduces itself (a CUDA graph replays the same kernels).
    repro = all(compare(again[i][n], base[json.dumps(shapes[0], sort_keys=True)][i][n],
                        S.Tolerance(rel_l2=1e-6))["passed"] for i in range(len(again)) for n in again[i])
    tolerances, observed = {}, {}
    for name in base[next(iter(base))][0]:
        pairs = [(b[name], r[name]) for key in base for b, r in zip(base[key], ref[key])]
        tol, obs = calibrate(pairs, margin=MARGIN, mean_margin=MEAN_MARGIN, rel_l2_floor=1e-4, row_floor=1e-4)
        tolerances[name], observed[name] = tol, obs
    def failures(outs: dict) -> tuple[int, int, bool]:
        """Calls failed, calls, and whether the run fails as the verifier judges it (a call
        failed, or an output's mean relative L2 error over the run past its bar)."""
        bad = n_calls = 0
        rels: dict[str, list[float]] = {}
        for key in outs:
            for c, r in zip(outs[key], ref[key][:len(outs[key])]):
                n_calls += 1
                ds = {n: compare(c[n], r[n], tolerances[n]) for n in tolerances}
                bad += not all(d["passed"] for d in ds.values())
                for n, d in ds.items():
                    rels.setdefault(n, []).append(d.get("rel_l2", 0.0))
        over = any(t.mean_rel_l2 is not None and sum(rels[n]) / len(rels[n]) > t.mean_rel_l2
                   for n, t in tolerances.items() if rels.get(n))
        return bad, n_calls, bad > 0 or over
    failed, total, skip_run_fails = failures(control)
    fp8_failed, fp8_total, fp8_run_fails = failures(fp8)
    entry = {"outputs": {n: t.model_dump(exclude_defaults=True) for n, t in tolerances.items()},
             "observed": observed, "control": {"skip_middle_layer_failed": failed, "calls": total,
                                               "skip_middle_layer_run_fails": skip_run_fails,
                                               "fp8_weights_failed": fp8_failed, "fp8_calls": fp8_total,
                                               "fp8_weights_run_fails": fp8_run_fails},
             "baseline_reproduces": repro, "shapes": shapes, "sessions": sessions, "equivalence": eq,
             "reference": dtype, "transformers": __import__("transformers").__version__,
             "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "seconds": round(time.time() - t0)}
    ok = repro and skip_run_fails and fp8_run_fails
    print(f"{model_key}/{op}: {'OK' if ok else 'REJECTED'} skip-layer run fails {skip_run_fails} "
          f"({failed}/{total} calls), fp8-weights run fails {fp8_run_fails} ({fp8_failed}/{fp8_total} calls), "
          f"repro {repro}, "
          f"{json.dumps(entry['outputs'])}", flush=True)
    return entry, ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--op", choices=("decode", "prefill"), action="append")
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.sessions < 1:
        ap.error("--sessions must be positive")
    failed = False
    for key in args.model:
        try:
            res = calibrate_model(key, args.sessions, args.op or ("decode", "prefill"))
        except Exception as e:  # noqa: BLE001 -- one model's failure does not stop the sweep
            import traceback
            traceback.print_exc()
            print(f"{key}: FAILED {type(e).__name__}: {e}", flush=True)
            failed = True
            continue
        data = json.loads(args.out.read_text()) if args.out.exists() else {}
        rejected = res.pop("_rejected", None)
        if res:
            data[key] = {**data.get(key, {}), **res}
        if rejected:
            data.setdefault("_rejected", {})[key] = rejected
        save(args.out, data)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
