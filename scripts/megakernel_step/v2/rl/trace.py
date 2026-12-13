"""Trusted offline PyTorch reference trace for the pinned GB300 pilot."""

from collections import Counter
import gc
from math import prod

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..checks import Review
from ..provision.capture import file_hash, load
from ..schema import digest
from .baseline import adapter, decoder, stateless
from .sol import HARDWARE, SCHEME, sol_ns, validate
from .suite import contract, pilot, read, table, weights, write
from .traffic import traffic

# Independent architecture checks. Reject graph or dispatch drift instead of silently
# losing e.g. a fused attention, quantizer search or recurrent stack.
ATTN = "scaled_dot_product_attention"
EXPECTED = {
    "minilm_l6": dict(linear=36, attention=6),
    "qwen3_embedding_06b": dict(linear=196, attention=28, matmul=1),
    "smollm2_360m": dict(linear=225, attention=32, matmul=1),
    "dinov2_large": dict(conv2d=1, linear=144, attention=24),
    "siglip2_so400m": dict(conv2d=1, linear=167, attention=27, bmm=2),
    "ast_audioset": dict(conv2d=1, linear=73, attention=12),
    "encodec_24k": {
        "codec_encode": dict(conv1d=18, lstm=1, matmul=8),
        "codec_decode": dict(conv1d=14, conv_transpose1d=4, lstm=1),
    },
    "dac_44k": {
        "codec_encode": dict(conv1d=48, matmul=9),
        "codec_decode": dict(conv1d=35, conv_transpose1d=4),
    },
    "mimi": {
        "codec_encode": dict(conv1d=17, linear=48, attention=8, matmul=1, cdist=32),
        "codec_decode": dict(conv1d=12, conv_transpose1d=5, linear=48, attention=8, matmul=1),
    },
    "vibevoice_tokenizer": {
        "codec_encode": dict(conv1d=34, linear=52),
        "codec_decode": dict(conv1d=28, conv_transpose1d=6, linear=52),
    },
}

# Logical scalar equivalents. These are modeling conventions, not instruction counts.
ELEMENTWISE = dict.fromkeys(
    "add add_ sub rsub mul div neg reciprocal rsqrt sin cos pow clamp clamp_min".split(), 1
)
ELEMENTWISE.update(
    gelu=8, silu=4, tanh=1, elu=3, layer_norm=7, softmax=5, _weight_norm=3, upsample_bicubic2d=32
)
REDUCE = {"mean", "sum", "max", "argmin", "linalg_vector_norm"}
# Layout, control, indexing, masks and diagnostic losses have no charged FP work.
IGNORE = set(
    """
alias all arange broadcast_tensors cat ceil contiguous cumsum detach detach_ diff dropout embedding eq
expand expand_as flatten full gather ge gt index index_copy_ is_nonzero item lift_fresh lt mse_loss ne
ones ones_like pad permute repeat reshape resolve_conj resolve_neg select slice split_with_sizes squeeze stack
t to transpose unbind unflatten unsqueeze view zeros
""".split()
)


class Work(TorchDispatchMode):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.counts = Counter()
        self.ops = dict(fp32=0, bf16=0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = func._schema.name.removeprefix("aten::")
        if op in IGNORE:
            return out
        if op in ELEMENTWISE:
            self.ops["fp32"] += ELEMENTWISE[op] * out.numel()
            return out
        if op in REDUCE:
            self.ops["fp32"] += args[0].numel() * (2 if op == "linalg_vector_norm" else 1)
            return out
        if len(args) < 2:
            raise Review(f"unsupported SOL operation {func}")
        x, w = args[:2]
        if op == "linear":
            if self.d.model == "minilm_l6" and out.ndim == 2:
                return out  # The HF pooler is unused by masked mean pooling.
            flops = 2 * out.numel() * x.shape[-1]
        elif op in {"matmul", "bmm", "mm", "cdist"}:
            flops = 2 * out.numel() * x.shape[-1]
        elif op in {"conv1d", "conv2d", "conv_transpose1d"}:
            # Weight axis 1 is already per group. Transpose scatters from input sites.
            sites = x if op == "conv_transpose1d" else out
            flops = 2 * sites.numel() * prod(w.shape[1:])
        elif op == "lstm":
            # EnCodec uses two unidirectional layers, sequence first, no projections.
            params = args[2]
            if len(params) != 8 or args[4] != 2 or args[7] or args[8]:
                raise Review("unexpected LSTM layout")
            flops = 2 * prod(x.shape[:2]) * sum(p.numel() for p in params if p.ndim == 2)
            self.ops["fp32"] += 2 * out[0].numel() * 12
        elif op == ATTN:
            op = "attention"
            b, heads, q, width = x.shape
            k = w.shape[-2]
            # B1 embedding inputs are trimmed before tracing. SmolLM2 has a
            # single query per sequence and a full prefix, including the new KV.
            causal = self.d.model in {"mimi", "qwen3_embedding_06b"}
            if causal and q != k or self.d.unit == "decode" and q != 1:
                raise Review("unexpected attention mask")
            pairs = b * heads * (q * (q + 1) // 2 if causal else q * k)
            flops = 2 * pairs * (width + args[2].shape[-1])
            self.ops["fp32"] += 5 * pairs
        else:
            raise Review(f"unsupported SOL operation {func}")
        self.counts[op] += 1
        if x.dtype not in (torch.float32, torch.bfloat16):
            raise Review("unsupported operation precision")
        self.ops["bf16" if x.dtype == torch.bfloat16 else "fp32"] += flops
        return out

    def result(self):
        expected = EXPECTED.get(self.d.model, {})
        if self.d.unit.startswith("codec_"):
            expected = expected.get(self.d.unit)
        if not expected or self.counts != expected:
            raise Review(f"unverified {self.d.key} reference trace: {self.counts}")
        return self.ops


def ast_frontend(samples, mel_filters):
    # 25 ms windows, 10 ms hop, 512-point real FFT, sparse triangular log-mel filters.
    frames = 1 + (samples - 400) // 160
    if tuple(mel_filters.shape) != (257, 128) or frames != 998:
        raise Review("unexpected AST front end")
    return frames * (400 * 5 + 5 * 512 * 9 // 2 + 3 * 257 + 2 * int((mel_filters != 0).sum()) + 128)


@torch.inference_mode()
def trace(d, model, spec, entries, session):
    if spec["state"]:
        _, run = decoder(model, spec, session)
    else:

        def run(x):
            return stateless(d, model, x)

    costs = []
    for inputs in session.inputs:
        size = traffic(d, spec, entries, inputs)
        if d.unit == "embed":
            valid = inputs["valid"]
            n = int(valid.sum())
            if not n or len(valid) != 1 or not valid[:, :n].all():
                raise Review("expected right padded B1 input")
            inputs = {k: v[:, :n] for k, v in inputs.items()}
        x = {k: v.cuda() for k, v in inputs.items()}
        # Mimi lazily normalizes and caches whole codebooks on the first invocation.
        # Move that outside tracing. Charge clamp and division for touched rows only.
        if d.model == "mimi":
            for module in model.unit.model.modules():
                if hasattr(module, "embed_sum") and hasattr(module, "cluster_usage"):
                    _ = module.embed
        with Work(d) as work:
            run(x)
        ops = work.result()
        if d.model == "mimi":
            rows = (
                32 * 2048 if d.unit == "codec_encode" else sum(c.unique().numel() for c in inputs["codes"][0])
            )
            ops["fp32"] += rows * (1 + 256)
        if d.unit == "audio_forward":
            ops["fp32"] += ast_frontend(x["waveform"].numel(), model.processor.mel_filters)
        costs.append(size | ops)
    return costs


def prepare_sol(root, hub, keys):
    if torch.cuda.get_device_name() != HARDWARE["device"]:
        raise Review("unsupported SOL device")
    model = None
    for key, d in sorted(pilot().items(), key=lambda item: item[1].model):
        if key not in keys:
            continue
        print("Tracing", key, flush=True)
        spec, gate, _ = contract(d, root)
        bank = root / key
        baseline = read(bank / "baseline.json")
        file = weights(d, hub)
        entries = table(spec, file)
        if baseline["weights"] != file_hash(file) or baseline["table"] != digest(entries):
            raise Review("checkpoint drift")
        if model is None or model.checkpoint != d.checkpoint:
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            model = adapter(d, hub, "cuda")
        if gate["provenance"]["weights"] != model.weights or baseline["torch"] != str(torch.__version__):
            raise Review("reference drift")
        samples = {}
        for split in ("dev", "train", "test"):
            for h in gate["splits"][split]:
                session = load(bank, h, d, evaluation=True)
                samples[h] = trace(d, model, spec, entries, session)
                del session
        profile = dict(scheme=SCHEME, hardware=HARDWARE, baseline=digest(baseline), samples=samples)
        validate(d, gate, baseline, profile)
        timings = [sol_ns(c) for costs in samples.values() for c in costs]
        print(key, len(timings), "calls", round(min(timings)), "to", round(max(timings)), "ns", flush=True)
        write(bank / "sol.json", profile)
