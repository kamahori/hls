"""Loading a quantized checkpoint into the HF reference: its exact weights, dequantized at load.

The token gate's reference is the checkpoint at its own precision. For a quantized checkpoint
that means its stored weights -- the FP8 / FP4 / INT4 values times their scales -- and nothing
else: ``dequantize_kwargs`` makes ``from_pretrained`` expand every quantized weight to the
compute dtype as it loads, so the reference is a plain bf16 model holding exactly the values the
checkpoint encodes. No quantized kernel runs (none of them is deterministic across shapes, and
transformers fetches some of them from the hub at run time, which a sealed verify container
cannot); activations stay in bf16. Activation quantization (W8A8, W4A4) is the serving stack's
approximation, which the calibrated thresholds absorb like any other reduction-order difference.

Formats:

- transformers' own dequantizing loaders, through the checkpoint's own config with
  ``dequantize=True``: fine-grained FP8 (``fp8``, incl. FP4-packed experts), compressed-tensors
  (FP8, NVFP4, INT4/INT8 pack-quantized, 2:4 sparse) and MXFP4;
- loaders registered here for the formats transformers only runs through a kernel package:
  NVIDIA ModelOpt NVFP4 (``hf_quant_config.json`` / ``quant_algo``), GPTQ and AWQ (GEMM layout);
- BitNet's ternary weights load through transformers' own BitNet layers, whose int8 activation
  quantization is part of the model's definition, so nothing is passed for them.

Imports torch and transformers lazily: the config plane imports this module.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

#: The quant methods registered here, under names no transformers release uses.
MODELOPT = "megakernels-modelopt-dequantize"
GPTQ = "megakernels-gptq-dequantize"
AWQ = "megakernels-awq-dequantize"
#: Serialized tensor names of one quantized linear weight, by format.
SERIALIZED: dict[str, list[str]] = {
    MODELOPT: ["weight", "weight_scale", "weight_scale_2", "input_scale"],
    GPTQ: ["qweight", "qzeros", "scales", "g_idx"],
    AWQ: ["qweight", "qzeros", "scales"],
}
#: FP4 (E2M1) values by nibble.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
#: AWQ's GEMM layout packs eight 4-bit columns per int32 in this order; the inverse permutation.
_AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def checkpoint_quantization(src: str | Path, config: Any) -> dict | None:
    """The quantization a checkpoint declares: its config's ``quantization_config`` (or its text
    config's), else a ModelOpt ``hf_quant_config.json``; None for an unquantized checkpoint."""
    for c in (config, getattr(config, "text_config", None)):
        qc = getattr(c, "quantization_config", None) if c is not None else None
        if qc:
            return dict(qc) if isinstance(qc, dict) else qc.to_dict()
    path = Path(src) / "hf_quant_config.json"
    if path.is_file():
        raw = json.loads(path.read_text())
        q = dict(raw.get("quantization") or raw)
        q.setdefault("producer", raw.get("producer"))
        return q
    return None


def format_of(q: dict) -> str:
    """The loader a declared quantization takes: ``fp8``, ``compressed-tensors``, ``mxfp4``,
    ``bitnet`` or one of the formats registered here."""
    method = str(q.get("quant_method") or "").lower()
    producer = q.get("producer") or {}
    if method == "modelopt" or "quant_algo" in q or (isinstance(producer, dict) and producer.get("name") == "modelopt"):
        algo = str(q.get("quant_algo") or "").upper()
        if "NVFP4" not in algo:
            raise ValueError(f"ModelOpt {algo!r} checkpoints have no dequantizing loader (NVFP4 only)")
        return MODELOPT
    if method in ("fp8", "compressed-tensors", "mxfp4", "bitnet"):
        return method
    if method == "gptq":
        if q.get("checkpoint_format", "gptq") != "gptq" or q.get("is_marlin_format"):
            raise ValueError(f"GPTQ checkpoint format {q.get('checkpoint_format')!r} has no dequantizing loader")
        return GPTQ
    if method == "awq":
        if str(q.get("version", "gemm")).lower() != "gemm":
            raise ValueError(f"AWQ version {q.get('version')!r} has no dequantizing loader (GEMM only)")
        return AWQ
    raise ValueError(f"no dequantizing loader for quant_method {method!r}")


def dequantize_kwargs(src: str | Path, config: Any) -> dict:
    """``from_pretrained`` arguments that load the checkpoint at *src* (whose config is *config*)
    with every quantized weight expanded to the compute dtype; {} for an unquantized checkpoint
    or one whose quantization is part of the model (BitNet)."""
    q = checkpoint_quantization(src, config)
    if not q:
        return {}
    fmt = format_of(q)
    if fmt == "bitnet":
        return {}
    if fmt in ("fp8", "compressed-tensors", "mxfp4"):
        from transformers.quantizers.auto import AutoQuantizationConfig  # type: ignore[import-untyped]
        qc = AutoQuantizationConfig.from_dict(dict(q))
        qc.dequantize = True
        return {"quantization_config": qc}
    register()
    stripped = copy.deepcopy(config)
    for c in (stripped, getattr(stripped, "text_config", None)):
        if c is not None and hasattr(c, "quantization_config"):
            delattr(c, "quantization_config")
    return {"config": stripped, "quantization_config": _config_class()(method=fmt, declared=q)}


# ---------------------------------------------------------------------------------------------
# The dequantizing loaders registered with transformers
# ---------------------------------------------------------------------------------------------
_REGISTERED = False


def _config_class():
    from transformers.utils.quantization_config import QuantizationConfigMixin  # type: ignore[import-untyped]

    class DequantizeConfig(QuantizationConfigMixin):
        """A checkpoint's declared quantization, loaded dequantized (``dequantize`` is always on)."""

        def __init__(self, method: str = MODELOPT, declared: dict | None = None, **_: Any) -> None:
            self.quant_method = method
            self.declared = dict(declared or {})
            self.dequantize = True

        def to_dict(self) -> dict:
            return {"quant_method": self.quant_method, "declared": self.declared, "dequantize": True}

    return _CLASSES.setdefault("config", DequantizeConfig)


_CLASSES: dict[str, Any] = {}


def _unpack_e2m1(packed):
    import torch  # type: ignore[import-untyped]

    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    u8 = packed.contiguous().view(torch.uint8)
    out = torch.stack([lut[(u8 & 0xF).long()], lut[((u8 >> 4) & 0xF).long()]], dim=-1)
    return out.reshape(*packed.shape[:-1], 2 * packed.shape[-1])


def dequantize_modelopt_nvfp4(weight, weight_scale, weight_scale_2):
    """W = e2m1(weight) x fp8(weight_scale) per 16-element block x weight_scale_2 (fp32)."""
    import torch  # type: ignore[import-untyped]

    w = _unpack_e2m1(weight)
    s = weight_scale.to(torch.float32)
    block = w.shape[-1] // s.shape[-1]
    return w * s.repeat_interleave(block, dim=-1) * weight_scale_2.to(torch.float32)


def _unpack_int32(packed, bits: int, dim: int):
    """Unpack *bits*-wide unsigned fields of an int32 tensor along *dim*, least significant first."""
    import torch  # type: ignore[import-untyped]

    per = 32 // bits
    shifts = torch.arange(0, 32, bits, device=packed.device, dtype=torch.int32)
    mask = (1 << bits) - 1
    x = packed.to(torch.int32)
    if dim == 0:
        out = (x.unsqueeze(1) >> shifts.view(1, per, 1)) & mask  # [rows, per, cols]
        return out.reshape(x.shape[0] * per, x.shape[1])
    out = (x.unsqueeze(-1) >> shifts.view(1, 1, per)) & mask  # [rows, cols, per]
    return out.reshape(x.shape[0], x.shape[1] * per)


def dequantize_gptq(qweight, qzeros, scales, g_idx, bits: int):
    """GPTQ (v1 layout): W[in, out] = (q - (z + 1)) x s, by each input row's group; returned as
    the Linear's [out, in]."""
    import torch  # type: ignore[import-untyped]

    q = _unpack_int32(qweight, bits, dim=0).to(torch.float32)          # [in, out]
    z = _unpack_int32(qzeros, bits, dim=1).to(torch.float32) + 1.0     # [groups, out]
    s = scales.to(torch.float32)                                        # [groups, out]
    g = g_idx.long() if g_idx is not None else torch.arange(q.shape[0], device=q.device) // (q.shape[0] // s.shape[0])
    return ((q - z[g]) * s[g]).t().contiguous()


def dequantize_awq(qweight, qzeros, scales):
    """AWQ GEMM layout: eight 4-bit columns per int32 in AWQ's order; W[in, out] = (q - z) x s by
    group of rows; returned as the Linear's [out, in]."""
    import torch  # type: ignore[import-untyped]

    order = torch.tensor(_AWQ_REVERSE_ORDER, device=qweight.device)

    def unpack(x):
        u = _unpack_int32(x, 4, dim=1)                                  # [rows, cols*8], AWQ order
        u = u.reshape(x.shape[0], x.shape[1], 8)[..., order]
        return u.reshape(x.shape[0], x.shape[1] * 8).to(torch.float32)

    q, z, s = unpack(qweight), unpack(qzeros), scales.to(torch.float32)
    group = q.shape[0] // s.shape[0]
    rows = torch.arange(q.shape[0], device=q.device) // group
    return ((q - z[rows]) * s[rows]).t().contiguous()


def register() -> None:
    """Register the dequantizing loaders with transformers (once per process)."""
    global _REGISTERED
    if _REGISTERED:
        return
    import torch  # type: ignore[import-untyped]
    from transformers.core_model_loading import ConversionOps  # type: ignore[import-untyped]
    from transformers.quantizers.auto import register_quantization_config, register_quantizer  # type: ignore[import-untyped]
    from transformers.quantizers.base import HfQuantizer  # type: ignore[import-untyped]
    from transformers.quantizers.quantizers_utils import get_module_from_name  # type: ignore[import-untyped]

    config_cls = _config_class()

    class Dequantize(ConversionOps):
        """Folds one quantized weight's serialized tensors into its dequantized weight."""

        def __init__(self, hf_quantizer) -> None:
            self.hf_quantizer = hf_quantizer
            self.method = hf_quantizer.quantization_config.quant_method
            self.names = sorted(SERIALIZED[self.method], key=len, reverse=True)
            self.main = SERIALIZED[self.method][0]

        def _split(self, key: str) -> tuple[str, str] | None:
            for name in self.names:
                if key == name or key.endswith("." + name) or key.endswith(name):
                    return key[: len(key) - len(name)], name
            return None

        def _one(self, parts: dict[str, Any], dtype):
            declared = self.hf_quantizer.quantization_config.declared
            if self.method == MODELOPT:
                if "weight_scale" not in parts:  # a module the checkpoint keeps unquantized
                    return parts["weight"].to(dtype)
                w = dequantize_modelopt_nvfp4(parts["weight"], parts["weight_scale"], parts["weight_scale_2"])
            elif self.method == GPTQ:
                w = dequantize_gptq(parts["qweight"], parts["qzeros"], parts["scales"], parts.get("g_idx"),
                                    int(declared.get("bits", 4)))
            else:
                if int(declared.get("bits", 4)) != 4:
                    raise ValueError("AWQ GEMM layout is 4-bit")
                w = dequantize_awq(parts["qweight"], parts["qzeros"], parts["scales"])
            return w.to(dtype)

        def convert(self, input_dict, full_layer_name=None, model=None, **kwargs):
            dtype = getattr(model, "dtype", None) or torch.bfloat16
            if model is not None and full_layer_name is not None:
                module, tensor_name = get_module_from_name(model, full_layer_name)
                param = getattr(module, tensor_name, None)
                if getattr(param, "dtype", None) is not None and param.dtype.is_floating_point:
                    dtype = param.dtype
            stems: dict[str, dict[str, Any]] = {}
            for key, value in input_dict.items():
                split = self._split(key)
                if split is None:
                    continue
                stem, name = split
                stems.setdefault(stem, {})[name] = value
            out: dict[str, Any] = {}
            for stem, parts in stems.items():
                if self.main not in parts:
                    continue
                listed = isinstance(parts[self.main], list)
                cols = {n: (v if isinstance(v, list) else [v]) for n, v in parts.items()}
                values = [self._one({n: cols[n][i] for n in cols}, dtype) for i in range(len(cols[self.main]))]
                target = full_layer_name if (stem == "" and full_layer_name is not None) else stem + "weight"
                out[target] = values if listed else values[0]
            return out

    class DequantizeQuantizer(HfQuantizer):
        """Loads a checkpoint the config names as quantized with its weights dequantized."""

        requires_calibration = False

        def __init__(self, quantization_config, **kwargs) -> None:
            super().__init__(quantization_config, **kwargs)
            # The checkpoint is quantized; its declared config was taken off the model's config
            # so that transformers does not refuse a format it has no loader for.
            self.pre_quantized = True
            self.serialized_names = {"weight": list(SERIALIZED[quantization_config.quant_method])}

        def validate_environment(self, *args, **kwargs) -> None:
            return None

        def param_needs_quantization(self, model, param_name: str, **kwargs) -> bool:
            return False

        def _process_model_before_weight_loading(self, model, **kwargs):
            return model

        def _process_model_after_weight_loading(self, model, **kwargs):
            return model

        def get_load_operations(self):
            return {"dequantize": Dequantize}

        def is_serializable(self, *args, **kwargs) -> bool:
            return False

        @property
        def is_trainable(self) -> bool:
            return False

    for method in SERIALIZED:
        register_quantization_config(method)(config_cls)
        register_quantizer(method)(DequantizeQuantizer)
    _REGISTERED = True


__all__ = ["AWQ", "GPTQ", "MODELOPT", "checkpoint_quantization", "dequantize_awq", "dequantize_gptq",
           "dequantize_kwargs", "dequantize_modelopt_nvfp4", "format_of", "register"]
