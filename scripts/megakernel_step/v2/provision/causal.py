"""Offline Transformers adapter for compatible checkpoint graphs. No remote code."""

import copy
from contextlib import contextmanager
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file

from tasks.megakernels.common.quant import dequantize_awq

from ..checks import Review
from ..resolution import bind
from ..schema import digest
from .capture import Session, file_hash
from .layout import allocate, install_prefix
from .policy import CAUSAL_TYPES, faults, plan, snapshot


def resolve(design, config):
    if plan(design)["adapter"] != "causal_lm":
        raise Review("requires a different architecture or precision adapter")
    c = config.get("text_config", config)
    if c["model_type"] not in CAUSAL_TYPES:
        raise Review("unverified causal model architecture")
    if c.get("rope_interleaved") or c.get("sliding_window"):
        raise Review("unsupported key transform or window")
    awq = design.precision.weights == "awq"
    quant = c.get("quantization_config")
    if awq:
        if not quant or any(
            quant.get(k) != v
            for k, v in dict(
                quant_method="awq", bits=4, group_size=128, zero_point=True, version="gemm"
            ).items()
        ):
            raise Review("expected AWQ GEMM with stored zeros and groups of 128")
    elif quant:
        raise Review("unexpected quantized checkpoint")
    layers = c["num_hidden_layers"]
    types = c.get("layer_types") or ["full_attention"] * layers
    h = c["num_key_value_heads"]
    width = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    values = {
        "$config.full.kv_heads": h,
        "$config.full.head_dim": width,
        "$graph.full.key_transform": "post_rope",
        "$graph.activations": "bf16",
    }
    for kind, label in [("full", "full_attention"), ("linear", "linear_attention")]:
        ids = [i for i, t in enumerate(types) if t == label]
        values[f"$layout.{kind}.layers"] = ids
        values[f"$layout.{kind}.instances"] = len(ids)
    if "linear_attention" in types:
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kw, vw = c["linear_key_head_dim"], c["linear_value_head_dim"]
        values.update(
            {
                "$config.linear.channels": 2 * kh * kw + vh * vw,
                "$config.linear.history": c["linear_conv_kernel_dim"] - 1,
                "$config.linear.heads": vh,
                "$config.linear.key_width": kw,
                "$config.linear.value_width": vw,
            }
        )
    bindings = {k: values[k] for k in design.bindings}
    spec = bind(design, bindings)
    if spec["outputs"]["logits"][-1] != c["vocab_size"] or sorted(
        i for g in spec["state"] for i in g["layers"]
    ) != list(range(layers)):
        raise Review("layer coverage or vocabulary mismatch")
    for g in spec["state"]:
        if g["layers"] != values[f"$layout.{g['group']}.layers"]:
            raise Review("layer order")
        if g["group"] == "full" and any(t[-2:] != [h, width] for t in g["tensors"].values()):
            raise Review("head geometry")
    return bindings


def load_pair(path, config, device):
    kwargs = dict(local_files_only=True, trust_remote_code=False, attn_implementation="sdpa")
    if config["model_type"] != "qwen3_5" and not config.get("quantization_config"):

        def load(t):
            model, info = transformers.AutoModelForCausalLM.from_pretrained(
                path, dtype=t, output_loading_info=True, **kwargs
            )
            if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise Review("incomplete checkpoint load")
            return model.to(device).eval()

        return load(torch.bfloat16), load(torch.float32)
    # Strictly assign the language tower, including the actual stored AWQ-GEMM codes.
    text = config.get("text_config", config).copy()
    text.pop("quantization_config", None)
    text["tie_word_embeddings"] = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
    hybrid = config["model_type"] == "qwen3_5"
    if not hybrid and config["model_type"] != "qwen3":
        raise Review("unsupported packed architecture")
    cls, cfg = (
        (transformers.Qwen3_5ForCausalLM, transformers.Qwen3_5TextConfig)
        if hybrid
        else (transformers.Qwen3ForCausalLM, transformers.Qwen3Config)
    )
    weights = {}
    for f in sorted(path.glob("*.safetensors")):
        for name, val in load_file(str(f), device=device).items():
            if hybrid:
                if not name.startswith(("model.language_model.", "lm_head.")):
                    continue
                name = name.replace("model.language_model.", "model.")
            if name in weights:
                raise Review("duplicate weight")
            weights[name] = val
    if not hybrid:
        packed = [k[:-8] for k in weights if k.endswith(".qweight")]
        if not packed:
            raise Review("no packed projections")
        for stem in packed:
            w, z, s = (weights.pop(stem + "." + k) for k in ("qweight", "qzeros", "scales"))
            if w.shape[0] != 128 * s.shape[0] or not (s > 0).all():
                raise Review("bad AWQ scale grid")
            weights[stem + ".weight"] = dequantize_awq(w, z, s)
    if text["tie_word_embeddings"] and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]

    def build(t):
        c = cfg.from_dict(text | {"dtype": t})
        c._attn_implementation = "sdpa"
        with torch.device(device):
            model = cls(c)
        model.load_state_dict(
            {k: v.to(torch.float32 if k.endswith("A_log") else t) for k, v in weights.items()},
            strict=True,
            assign=True,
        )
        return model.eval()

    return build(torch.bfloat16), build(torch.float32)


def recurrent(layer):
    def value(x):
        return x if isinstance(x, torch.Tensor) else x[0]

    return value(layer.conv_states), value(layer.recurrent_states)


def logical(cache, spec, count, *, gold=False):
    """New logical rows in layer order, casting persistent writes before the next call."""
    out = {}
    for g in spec["state"]:
        banks = [cache.layers[i] for i in g["layers"]]
        if g["group"] == "full":
            for k, attr in [("k", "keys"), ("v", "values")]:
                rows = []
                for layer in banks:
                    v = getattr(layer, attr)[:, :, -count:]
                    if gold:
                        v.copy_(v.bfloat16())
                    rows.append(v.transpose(1, 2).flatten(0, 1))
                out["full." + k] = torch.stack(rows).cpu()
        else:
            width = g["tensors"]["conv"][-1]
            pairs = [recurrent(layer) for layer in banks]
            for c, m in pairs:
                if m.dtype != torch.float32:
                    raise Review("expected FP32 recurrent accumulation")
                if gold:
                    c.copy_(c.bfloat16())
            out["linear.conv"] = torch.stack([c[:, :, -width:] for c, _ in pairs]).cpu()
            out["linear.matrix"] = torch.stack([m for _, m in pairs]).cpu()
    return out


def initial_cache(model, spec):
    if not any(g["group"] == "linear" for g in spec["state"]):
        return None
    from transformers.cache_utils import DynamicCache, LinearAttentionLayer

    class SplitPrecision(LinearAttentionLayer):
        def lazy_initialization(self, conv_states=None, recurrent_states=None):
            super().lazy_initialization(conv_states=conv_states, recurrent_states=recurrent_states)
            if recurrent_states is not None:
                # Earlier Transformers releases allocate both histories in the convolution dtype.
                # Promote the destination BEFORE the first write.
                self.recurrent_states = self.recurrent_states.float()

    cache = DynamicCache(config=model.config)
    for g in spec["state"]:
        if g["group"] == "linear":
            for i in g["layers"]:
                cache.layers[i] = SplitPrecision()
    return cache


def promote(cache, spec):
    for g in spec["state"]:
        for i in g["layers"]:
            layer = cache.layers[i]
            if g["group"] == "full":
                layer.keys, layer.values = layer.keys.float(), layer.values.float()
            elif isinstance(layer.conv_states, torch.Tensor):
                layer.conv_states = layer.conv_states.float()
            else:
                layer.conv_states[0] = layer.conv_states[0].float()


@contextmanager
def mutate(model, name):
    layers = model.model.layers
    mid = layers[len(layers) // 2]
    handle = None
    if name == "skip_block":

        def skip(m, args, kw, out):
            h = args[0] if args else kw["hidden_states"]
            return h if isinstance(out, torch.Tensor) else (h, *out[1:])

        handle = mid.register_forward_hook(skip, with_kwargs=True)
    if name == "wrong_encoding":
        # Multiply a bias-free dequantized projection by two (double its scales).
        p = mid.mlp.down_proj
        if p.bias is not None:
            raise Review("expected bias-free packed projection")
        handle = p.register_forward_hook(lambda m, a, y: 2 * y)
    if name == "drop_expert":

        def drop(m, a):
            hidden, ids, coeff = a
            coeff = coeff.clone()
            coeff[..., 0] = 0
            return hidden, ids, coeff

        module = next((m for n, m in mid.named_modules() if n.endswith("experts")), None)
        if module is None:
            raise Review("no expert module at selected layer")
        handle = module.register_forward_pre_hook(drop)
    try:
        yield
    finally:
        if handle:
            handle.remove()


def forward(model, tokens, cache, x):
    b, q = tokens.shape
    keep = x.get("logit_positions", torch.arange(b * q))
    cols = (keep % q).to(tokens.device)
    unique, inverse = cols.unique(sorted=True, return_inverse=True)
    y = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=unique)
    logits = y.logits[(keep // q).to(tokens.device), inverse]
    return logits, y.past_key_values


class Causal:
    def __init__(self, d, hub, device):
        self.path = snapshot(hub, d.checkpoint)
        self.config = json.loads((self.path / "config.json").read_text())
        resolve(d, self.config)
        self.device = device
        self.checkpoint = d.checkpoint
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False
        )
        self.native, self.gold = load_pair(self.path, self.config, device)
        self.weights = digest(
            {
                p.name: file_hash(p)
                for p in sorted(self.path.iterdir())
                if p.suffix in {".json", ".safetensors", ".model", ".txt"}
            }
        )

    def tokens(self, text, design):
        return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def evidence(self, d, dataset):
        if self.checkpoint != d.checkpoint:
            raise Review("checkpoint change")
        return dict(
            producer=file_hash(Path(__file__)),
            weights=self.weights,
            graph=d.precision.graph,
            runtime=dict(
                torch=str(torch.__version__),
                transformers=transformers.__version__,
                device=torch.cuda.get_device_name() if self.device.startswith("cuda") else self.device,
            ),
            dataset=dataset,
        )

    @torch.inference_mode()
    def capture(self, spec, split, sources, seed, ids):
        w = spec["workload"]
        b, n = w["batch"], w["initial_lengths"][0]
        if ids.shape != (b, w["context_capacity"]):
            raise Review("incorrect token window")
        state, calls = allocate(spec, seed)
        ids = ids.to(self.device)
        ref = initial_cache(self.native, spec)
        if n:
            ref = self.native(
                input_ids=ids[:, :n], past_key_values=ref, logits_to_keep=1, use_cache=True
            ).past_key_values
            install_prefix(spec, calls[0], state, logical(ref, spec, n))
        gc = copy.deepcopy(ref)
        if gc is not None and n:
            promote(gc, spec)
        native, gold, bad = [], [], {}
        for j, x in enumerate(calls):
            q = w["query_lengths"][0]
            tokens = ids[:, n : n + q]
            x["input_ids"] = tokens.flatten().cpu().contiguous()
            if j == 0 and split in {"validation", "sensitive"}:
                for fault in faults(spec):
                    temp = copy.deepcopy(ref)
                    with mutate(self.native, fault):
                        if fault in {"ignore_context", "ignore_ancestor"}:
                            selected = x.get("logit_positions", torch.arange(b * q))
                            one = tokens.flatten()[selected].view(-1, 1)
                            out, _ = forward(self.native, one, None, {})
                        else:
                            if fault == "ignore_history":
                                for g in spec["state"]:
                                    if g["group"] == "full":
                                        for i in g["layers"]:
                                            temp.layers[i].keys.zero_()
                                            temp.layers[i].values.zero_()
                            if fault == "reset_recurrent":
                                if not n:
                                    # Prefill has no prior state. Cut the sequence in two and drop
                                    # recurrent history only for the second half.
                                    split_at = q // 2
                                    first = self.native(
                                        input_ids=tokens[:, :split_at],
                                        past_key_values=temp,
                                        use_cache=True,
                                        logits_to_keep=1,
                                    )
                                    temp = first.past_key_values
                                for g in spec["state"]:
                                    if g["group"] == "linear":
                                        for i in g["layers"]:
                                            for tensor in recurrent(temp.layers[i]):
                                                tensor.zero_()
                            if fault == "reset_recurrent" and not n:
                                # Keep the correct first-half logits. Only this fault changes the suffix.
                                cut = torch.arange(b)[:, None] * q + split_at
                                positions = x["logit_positions"].reshape(b, -1)
                                suffix = positions >= cut
                                if not suffix.any():
                                    raise Review("no continuation position")
                                selected = (positions - cut + torch.arange(b)[:, None] * (q - split_at))[
                                    suffix
                                ]
                                changed, _ = forward(
                                    self.native, tokens[:, split_at:], temp, {"logit_positions": selected}
                                )
                                out, _ = forward(self.native, tokens, copy.deepcopy(ref), x)
                                out[suffix.flatten()] = changed
                            else:
                                out, _ = forward(self.native, tokens, temp, x)
                    bad[fault] = {"logits": out.bfloat16().cpu().contiguous()}
                    del temp
            for model, past, trajectory, is_gold in (
                (self.native, ref, native, False),
                (self.gold, gc, gold, True),
            ):
                logits, updated = forward(model, tokens, past, x)
                values = logical(updated, spec, q, gold=is_gold)
                if is_gold:
                    gc = updated
                    values = {k: v.float() for k, v in values.items()}
                else:
                    ref = updated
                values["logits"] = (logits.float() if is_gold else logits.bfloat16()).cpu().contiguous()
                trajectory.append(values)
            n += q
        return Session(split, sources, calls, state, gold, native, bad)
