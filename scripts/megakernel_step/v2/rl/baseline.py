"""Offline correctness and synchronized eager baselines, never accessible to a policy."""

import gc
import statistics
import time

import torch

from ..checks import Review
from ..provision.capture import load, file_hash
from ..provision.causal import Causal
from ..provision.gate import Policy, audit, metrics, ratio
from ..provision.media import Media
from ..provision.layout import view
from ..schema import digest
from .adapters import Extended
from .suite import contract, weights, write, table, pilot


def adapter(d, hub, device):
    if d.model in {"qwen3_embedding_06b", "ast_audioset"}:
        cls = Extended
    elif d.unit == "decode":
        cls = Causal
    else:
        cls = Media
    return cls(d, hub, device)


def stateless(d, model, x):
    if isinstance(model, Extended):
        return model.forward(x)
    if d.unit == "embed":
        valid = x["valid"]
        h = model.module(input_ids=x["input_ids"], attention_mask=valid).last_hidden_state
        return {
            "embedding": torch.nn.functional.normalize(
                (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True), dim=-1
            )
        }
    if d.unit == "vision_forward":
        return {model.unit.output: model.unit._forward(x["pixels"]).float().contiguous()}
    if d.unit == "codec_encode":
        y = model.unit._encode_eager(x["waveform"])
        return (
            {"latent": y.float().contiguous()} if "latent" in d.outputs else {"codes": y.long().contiguous()}
        )
    y = model.unit._decode_eager(x["codes"] if "codes" in x else x["latent"])
    return {"waveform": (y[:, None] if y.ndim == 2 else y).float().contiguous()}


def decoder(model, spec, s):
    """Materialize the contiguous prefix once. Charge every new cache write."""
    from transformers import DynamicCache

    initial = s.inputs[0]
    b = spec["workload"]["batch"]
    n = int(initial["seq_lens"][0])
    rows = torch.arange(n)
    ix = (initial["full.block_table"].long()[:, rows // 16] * 16 + rows % 16).flatten()
    physical = {k: view(v.cuda(), True) for k, v in s.state.items()}
    prefix = []
    for k in ("full.k", "full.v"):
        t = physical[k].index_select(1, ix.cuda())
        prefix.append(t.reshape(t.shape[0], b, n, *t.shape[2:]).transpose(2, 3).contiguous())
    cache = DynamicCache(ddp_cache_data=zip(*prefix, strict=True))

    def run(x):
        y = model.native(
            input_ids=x["input_ids"].reshape(b, 1), past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        out = {"logits": y.logits[:, 0].bfloat16().contiguous()}
        for name, field in [("full.k", "keys"), ("full.v", "values")]:
            v = torch.stack([getattr(layer, field)[:, :, -1] for layer in cache.layers])
            physical[name].index_copy_(1, x["full.slot_mapping"], v)
            out[name] = v
        return out

    return cache, run


@torch.inference_mode()
def measure(d, model, spec, session, gate, repeats, warmups):
    calls = [{k: v.cuda() for k, v in x.items()} for x in session.inputs]
    if spec["state"]:
        cache, run = decoder(model, spec, session)
    else:

        def run(x):
            return stateless(d, model, x)

    trial = []
    times = []
    for i, x in enumerate(calls):
        for j in range(warmups + repeats):
            if spec["state"]:
                cache.crop(int(session.inputs[i]["seq_lens"][0]))
            torch.cuda.synchronize()
            start = time.monotonic_ns()
            values = run(x)
            torch.cuda.synchronize()
            elapsed = time.monotonic_ns() - start
            if j >= warmups:
                times.append(elapsed)
        trial.append({k: v.cpu().contiguous() for k, v in values.items()})
    score = ratio(metrics(spec, session, trial, Policy(**gate["policy"])), gate["bounds"])
    if score > 1:
        raise Review("measured reference failed held-out accuracy")
    return {"ns": times, "median_ns": statistics.median(times), "max_ratio": score}


def benchmark(d, root, hub, model, repeats=30, warmups=5):
    spec, gate, _ = contract(d, root)
    if gate["provenance"]["weights"] != model.weights:
        raise Review("checkpoint differs from capture")
    bank = root / d.key
    audit(d, bank, gate)
    file = weights(d, hub)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    results = {}
    for group in ("dev", "train", "test"):
        for key in gate["splits"][group]:
            s = load(bank, key, d, evaluation=True)
            results[key] = measure(d, model, spec, s, gate, repeats, warmups)
            del s
    obj = dict(
        key=d.key,
        gate=digest(gate),
        weights=file_hash(file),
        table=digest(table(spec, file)),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        track="cuda-device.v1",
        measurement="eager GPU synchronized wall",
        repeats=repeats,
        warmups=warmups,
        samples=results,
    )
    write(bank / "baseline.json", obj)
    return digest(obj)


def prepare_baselines(root, hub, keys):
    model = None
    commits = {}
    for k, d in sorted(pilot().items(), key=lambda item: item[1].model):
        if k not in keys:
            continue
        print("Measuring", k, flush=True)
        if model is None or model.checkpoint != d.checkpoint:
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            model = adapter(d, hub, "cuda")
        commits[k] = benchmark(d, root, hub, model)
        print(k, commits[k], flush=True)
    return commits
