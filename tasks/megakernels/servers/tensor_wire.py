"""torch <-> the tensor-step wire (``hls.tensor``), and the interface a unit implements.

A *unit* is the work one tensor-step call does: a codec encode, an MoE block, a denoising step.
Its class takes the weights directory, a variant and its own keyword arguments, and is called
once per call::

    unit = Unit(weights_dir, variant="reference", device="cuda", **kwargs)
    outputs = unit(Call(session=..., step=..., op=..., reset=..., inputs={...}, params={...}))

Variants: ``reference`` is the oracle the gate compares against (float32 throughout, TF32 off),
``native`` the unit at the checkpoint's own precision in eager PyTorch (the second implementation
the tolerance is calibrated from), and ``baseline`` the optimized stack the baseline server runs.

The same unit code runs in the verify role's reference engine, in the baseline server and in the
calibration and capture scripts, so all of them see a call identically. This module needs torch
and nothing from HLS, so the baseline image can run it alone.
"""

from __future__ import annotations

import base64
import importlib
from dataclasses import dataclass, field
from typing import Any

import torch

DTYPES: dict[str, torch.dtype] = {
    "float64": torch.float64, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16,
    "float8_e4m3fn": torch.float8_e4m3fn, "float8_e5m2": torch.float8_e5m2, "int64": torch.int64,
    "int32": torch.int32, "int16": torch.int16, "int8": torch.int8, "uint8": torch.uint8, "bool": torch.bool,
}
NAMES = {v: k for k, v in DTYPES.items()}


def from_wire(t: dict, device: str | torch.device = "cpu") -> torch.Tensor:
    """A wire tensor (``{"dtype", "shape", "data"}``) as a torch tensor on *device*."""
    dtype = DTYPES[t["dtype"]]
    raw = bytearray(base64.b64decode(t["data"]))
    shape = [int(d) for d in t["shape"]]
    if not raw:
        return torch.empty(shape, dtype=dtype, device=device)
    x = torch.frombuffer(raw, dtype=dtype).reshape(shape)
    return x.to(device, non_blocking=False)


def to_wire(x: torch.Tensor) -> dict:
    """A torch tensor as a wire tensor (little-endian bytes, C order)."""
    x = x.detach().contiguous().cpu()
    name = NAMES[x.dtype]
    data = x.view(torch.uint8).numpy().tobytes() if x.numel() else b""
    return {"dtype": name, "shape": list(x.shape), "data": base64.b64encode(data).decode("ascii")}


@dataclass
class Call:
    session: str
    step: int
    op: str
    reset: bool
    inputs: dict[str, torch.Tensor]
    params: dict[str, Any] = field(default_factory=dict)


def call_from_body(body: dict, device: str | torch.device) -> Call:
    return Call(session=str(body.get("session", "")), step=int(body.get("step", 0)), op=str(body.get("op", "forward")),
                reset=bool(body.get("reset", False)),
                inputs={k: from_wire(v, device) for k, v in (body.get("inputs") or {}).items()},
                params=dict(body.get("params") or {}))


def load_unit(path: str, weights: str, variant: str, device: str = "cuda", **kwargs):
    """Build the unit ``"module:Class"`` (a module of ``tasks.megakernels.servers``, or a plain
    module name when the servers directory is on the path, as in the baseline image)."""
    module, _, cls = path.partition(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError:
        mod = importlib.import_module(module.rsplit(".", 1)[-1])
    return getattr(mod, cls)(weights, variant=variant, device=device, **kwargs)


def set_precision(variant: str) -> None:
    """The reference runs float32 matmuls and convolutions at full precision (TF32 off); the
    other variants take PyTorch's defaults."""
    full = variant == "reference"
    torch.backends.cuda.matmul.allow_tf32 = not full and torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = not full
    if full:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


__all__ = ["Call", "DTYPES", "call_from_body", "from_wire", "load_unit", "set_precision", "to_wire"]
