"""The MoE block of one decoder layer of a transformers LLM, as a tensor-step unit.

One call is one forward of layer ``layer``'s feed-forward block (``model.layers[layer].mlp``: the
router, the routed experts and any shared experts) on ``T`` tokens::

    inputs  {"hidden": bfloat16 [T, H]}     the block's input (after the layer's post-attention norm)
    outputs {"out":    bfloat16 [T, H]}     the block's output (before the residual add)

The layer's weights are read from the checkpoint through its safetensors index: only the
embedding and layers ``0..layer`` are loaded (``truncated_model``), from a directory of links to
the shards that hold them, so a 600 GB checkpoint costs one layer's memory. The module is the
checkpoint's own transformers code, built for a config cut to ``layer + 1`` layers.

Variants (``tensor_wire``):

- ``reference``: the module in float32 (weights upcast), TF32 off, eager experts;
- ``native``: the module at the checkpoint's precision (bfloat16), transformers' ``grouped_mm``
  experts -- the second implementation the tolerance is calibrated from;
- ``baseline``: the router and shared experts from the module, the routed experts through vLLM's
  fused MoE kernel (``fused_experts``), the whole block captured in a CUDA graph per token count:
  what vLLM runs for this layer.

``capture`` (``scripts/megakernel_tensor/capture_layer.py``) runs the truncated model on text and
records the block's inputs.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch

try:
    from tasks.megakernels.servers.tensor_wire import Call, set_precision
except ModuleNotFoundError:  # the baseline image
    from tensor_wire import Call, set_precision


def layer_prefixes(layer: int) -> list[str]:
    return ["model.embed_tokens."] + [f"model.layers.{i}." for i in range(layer + 1)]


def stub_checkpoint(weights: str, layer: int, out: str | None = None) -> str:
    """A directory holding *weights*' config and an index restricted to the embedding and layers
    ``0..layer``, with links to the shards that hold them."""
    src = Path(weights)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    keep = {k: v for k, v in index["weight_map"].items() if any(k.startswith(p) for p in layer_prefixes(layer))}
    if not keep:
        raise ValueError(f"{weights}: no tensor of layers 0..{layer} in the index")
    d = Path(out or tempfile.mkdtemp(prefix=f"layer{layer}-"))
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(set(keep.values())):
        link = d / f
        if not link.exists():
            os.symlink((src / f).resolve(), link)
    for f in src.iterdir():
        if f.suffix == ".json" and f.name != "model.safetensors.index.json" or f.suffix == ".py":
            link = d / f.name
            if not link.exists():
                os.symlink(f.resolve(), link)
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": index.get("metadata", {}),
                                                                "weight_map": keep}))
    return str(d)


def truncated_config(weights: str, layer: int):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    n = int(cfg.num_hidden_layers)
    for k, v in list(vars(cfg).items()):
        if isinstance(v, list) and len(v) == n:
            setattr(cfg, k, v[: layer + 1])
    cfg.num_hidden_layers = layer + 1
    return cfg


def truncated_model(weights: str, layer: int, dtype=torch.bfloat16, experts: str = "eager"):
    """The checkpoint's causal LM cut to its first ``layer + 1`` layers, on the CPU."""
    import transformers
    cfg = truncated_config(weights, layer)
    arch = (cfg.architectures or ["AutoModelForCausalLM"])[0]
    cls = getattr(transformers, arch, None) or transformers.AutoModelForCausalLM
    kw = {"experts_implementation": experts} if experts else {}
    # The stub holds only links and an index; it is needed for the load alone.
    with tempfile.TemporaryDirectory(prefix=f"layer{layer}-") as tmp:
        stub = stub_checkpoint(weights, layer, tmp)
        try:
            model = cls.from_pretrained(stub, config=cfg, dtype=dtype, local_files_only=True, **kw)
        except (TypeError, ValueError):
            model = cls.from_pretrained(stub, config=cfg, dtype=dtype, local_files_only=True)
    return model.eval()


def _block(model, layer: int):
    return model.model.layers[layer].mlp


class HFMoEBlock:
    """Layer ``layer``'s feed-forward block as a unit (module docstring)."""

    def __init__(self, weights: str, *, variant: str = "reference", device: str = "cuda", layer: int,
                 graph_sizes: tuple[int, ...] = ()) -> None:
        set_precision(variant)
        self.device = torch.device(device)
        self.variant = variant
        # ``control`` drops each token's last routed expert (a skipped computation), which the
        # calibration checks the tolerance rejects.
        experts = {"reference": "eager", "native": "grouped_mm", "baseline": "eager", "control": "eager"}[variant]
        model = truncated_model(weights, layer, dtype=torch.bfloat16, experts=experts)
        block = _block(model, layer)
        del model
        self.dtype = torch.float32 if variant == "reference" else torch.bfloat16
        self.block = block.to(self.device, self.dtype).eval()
        if variant == "control":
            self.block.gate.top_k -= 1
        self._graphs: dict[int, tuple] = {}
        self._fused = None
        if variant == "baseline":
            self._fused = self._vllm_forward
            for t in graph_sizes:
                self._graph(t)

    # -- baseline: vLLM's fused MoE ---------------------------------------------------------------
    def _vllm_forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.model_executor.layers.fused_moe import fused_experts
        b = self.block
        _, topk_w, topk_i = b.gate(x)
        out = fused_experts(x, b.experts.gate_up_proj, b.experts.down_proj, topk_w.to(torch.float32),
                            topk_i.to(torch.int32))
        shared = getattr(b, "shared_experts", None) or getattr(b, "shared_expert", None)
        if shared is not None:
            s = shared(x)
            gate = getattr(b, "shared_expert_gate", None)
            if gate is not None:
                s = torch.sigmoid(gate(x)) * s
            out = out + s
        return out

    def _graph(self, t: int):
        if t in self._graphs:
            return self._graphs[t]
        h = self.block.gate.weight.shape[-1] if hasattr(self.block.gate, "weight") else None
        static_in = torch.zeros(t, h, dtype=self.dtype, device=self.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._fused(static_in)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = self._fused(static_in)
        self._graphs[t] = (g, static_in, static_out)
        return self._graphs[t]

    def __call__(self, call: Call) -> dict[str, torch.Tensor]:
        x = call.inputs["hidden"].to(self.device)
        if self.variant == "baseline":
            if self.device.type == "cuda":
                g, sin, sout = self._graph(x.shape[0])
                sin.copy_(x.to(self.dtype))
                g.replay()
                y = sout
            else:
                y = self._fused(x.to(self.dtype))
        else:
            y = self.block(x.to(self.dtype)[None])[0]
        return {"out": y.to(torch.bfloat16).contiguous()}


__all__ = ["HFMoEBlock", "layer_prefixes", "stub_checkpoint", "truncated_config", "truncated_model"]
