"""The harness side of an LLM step task: every tensor the step touches, and the reference step.

A step task hands a submission one forward step of a causal LM -- a batch of ``b`` rows each
decoding one token at cache length ``L``, or each prefilling ``S`` tokens -- and owns every tensor
involved (``hls.step``): the weights, the KV cache and any recurrent state, the input ids and
positions, and the output logits. The tensors are allocated once, when the process starts, and
keep their addresses for its whole life; a session refills them in place. A submission is built
once with all of them (``build(spec, weights, tensors)``) and then called with the op name only
(``step("decode")``): it reads the inputs, updates the state and writes the logits in place.

Layouts are transformers' own (5.27): the weights are ``model.named_parameters()`` of the model
transformers builds from the checkpoint (fused expert tensors and all), and the state is
``transformers.StaticCache`` for that config, flattened layer by layer into
``state.<layer>.<attribute>`` (``keys``/``values`` ``[b, kv_heads, max_len, head_dim]`` of a full
attention layer, a ring buffer of the window for a sliding layer, conv and recurrent states of a
linear-attention layer, ``cumulative_length`` counters). The reference step is the model's own
forward on that cache, so the layouts mean what transformers' code says they mean.

A session (``hls.tensor`` call sequence):

- ``setup`` (unscored, harness only): draw ``L`` random prompt tokens per row from the session
  seed and prefill them with the reference model at the checkpoint's precision, filling the state;
  for a prefill task ``L`` is the prefix (0: the state is just cleared).
- ``decode`` / ``prefill``: draw the step's tokens from the session seed and step (teacher forcing
  on random tokens: no output feeds the next input), run the step, and return what the gate
  compares: the full logits of a few seeded rows (``logits_rows``), and for every row the
  log-sum-exp (``lse``) and the ``TOP_K`` largest logits, sorted (``topk``).

The same class runs in the step host (variant ``host``: the submission's step), the baseline
(``baseline``: the model's forward captured in a CUDA graph) and the verify role (``reference``:
float32 compute on the checkpoint's weights -- ``upcast`` -- with a float32 cache, TF32 off; a
prefill step in chunks, so no attention matrix is ever materialized whole). Needs torch and transformers, nothing from HLS.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any

import torch

#: Rows whose full logits a reply carries.
FULL_ROWS = 4
#: The largest logits of every row a reply carries (values only: robust to near-ties in the order).
TOP_K = 8
#: The op the harness runs alone to fill the state.
SETUP = "setup"
#: Positions per row whose logits a prefill step writes (seeded, the last always among them).
PREFILL_POSITIONS = 8


def _seed(*parts: Any) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def tokens(seed: int, shape: tuple[int, ...], vocab: int) -> torch.Tensor:
    """Random token ids, the same on every machine (drawn on the CPU)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, shape, generator=g, dtype=torch.int64)


def positions(seed: int, q: int, n: int) -> torch.Tensor:
    """*n* sorted positions of a *q*-token chunk whose logits a prefill writes: the last, and
    ``n - 1`` others drawn from the seed."""
    g = torch.Generator().manual_seed(seed)
    others = torch.randperm(q - 1, generator=g)[:n - 1] if q > 1 else torch.zeros(0, dtype=torch.int64)
    return torch.cat([others, torch.tensor([q - 1])]).sort().values


def full_rows(seed: int, b: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(b, generator=g)[:min(b, FULL_ROWS)].sort().values


@dataclass(frozen=True)
class Shape:
    """One task's step: ``op`` is ``decode`` (one token per row) or ``prefill`` (``q`` tokens per
    row), at batch ``b`` after ``L`` cached tokens; ``max_len`` is the cache's length."""

    op: str
    b: int
    L: int
    q: int
    max_len: int

    @classmethod
    def of(cls, op: str, batch: int, length: int, steps: int = 8, chunk: int = 0) -> "Shape":
        if op == "decode":
            return cls(op="decode", b=batch, L=length, q=1, max_len=length + steps)
        if op == "prefill":
            return cls(op="prefill", b=batch, L=0, q=chunk or length, max_len=chunk or length)
        raise ValueError(f"op {op!r}: decode or prefill")


def _from_pretrained(src: str, dtype: torch.dtype, device: str, attn: str):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(src)
    if getattr(config, "quantization_config", None):
        raise ValueError(f"{src} is a quantized checkpoint: step tasks serve 16-bit weights only")
    try:
        return AutoModelForCausalLM.from_pretrained(src, dtype=dtype, device_map=device,
                                                    attn_implementation=attn).eval()
    except ValueError as e:
        if "does not support an attention implementation" not in str(e):
            raise
        # A model with no attention (an SSM, an RNN) has no SDPA path: its own forward.
        return AutoModelForCausalLM.from_pretrained(src, dtype=dtype, device_map=device).eval()


class LLMStep:
    """The harness's tensors and steps for one LLM step task (module docstring)."""

    def __init__(self, weights: str, variant: str = "host", device: str = "cuda", *, op: str = "decode",
                 batch: int = 1, length: int = 2048, steps: int = 8, chunk: int = 0, submission: str = "",
                 whole_prefill: bool = False, model: Any = None) -> None:
        self.variant = variant
        self.device = device
        self.shape = Shape.of(op, batch, length, steps, chunk)
        #: Prefill the setup and the reference in one forward per row group, for a model whose
        #: cache path does not carry state across chunks (calibration's equivalence check).
        self.whole_prefill = whole_prefill
        if variant == "reference":
            # Full-precision matmuls: no TF32, no reduced-precision reductions.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        if model is None:
            model = _from_pretrained(weights, "auto", device, "sdpa")
        if variant == "reference":
            upcast(model)
        self.model = model
        self.config = model.config
        self.vocab = int(self.model.get_output_embeddings().weight.shape[0])
        s = self.shape
        # The harness's tensors: fixed for the life of the process.
        self.cache = self._new_cache()
        self.inputs = {"input_ids": torch.zeros((s.b, s.q), dtype=torch.int64, device=device),
                       "cache_position": torch.zeros((s.q,), dtype=torch.int64, device=device)}
        dtype = torch.float32 if variant == "reference" else self.model.dtype
        if s.op == "prefill":
            # A prefill step writes the logits of a few seeded positions of every row: the last
            # alone says little about the layers below once thousands of tokens are averaged in.
            self.inputs["logit_positions"] = torch.zeros((self.n_positions,), dtype=torch.int64, device=device)
            self.outputs = {"logits": torch.zeros((s.b, self.n_positions, self.vocab), dtype=dtype, device=device)}
        else:
            self.outputs = {"logits": torch.zeros((s.b, self.vocab), dtype=dtype, device=device)}
        self._allocate()
        self.submission = None
        self.last_ms: float = 0.0
        self.last_window: tuple[float, float] = (0.0, 0.0)
        if variant == "host":
            self.submission = load_submission(submission or "step.py", self.spec(), self.weights(), self.tensors())
        elif variant == "baseline":
            self.submission = GraphedForward(self)
        if self.submission is not None:
            self.warm_up()

    def warm_up(self) -> None:
        """One untimed session before the first call (the baseline captures its graph here; a
        submission's lazy compilation happens here), then a clean state."""
        self.setup(-1)
        self.prepare(-1, 0)
        with torch.no_grad():
            self.submission(self.shape.op)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.clear()

    # ---- the tensors ----------------------------------------------------------------------
    def _new_cache(self):
        from transformers import StaticCache
        return StaticCache(config=self.config, max_cache_len=self.shape.max_len)

    @property
    def n_positions(self) -> int:
        return min(PREFILL_POSITIONS, self.shape.q)

    def _allocate(self) -> None:
        """Allocate every cache layer at the full batch. transformers allocates a layer lazily, on
        its first update, at that update's batch; running ``b`` rows through would run a recurrent
        layer's chunked scan over all of them. So a few rows go through a cache of their own, and
        each of its tensors is allocated again with the batch axis at ``b``."""
        rows = min(self.shape.b, 3)
        example = self._new_cache()
        with torch.no_grad():
            ids = torch.zeros((rows, 1), dtype=torch.int64, device=self.device)
            self.model(ids, past_key_values=example, cache_position=torch.zeros(1, dtype=torch.int64,
                                                                                device=self.device),
                       use_cache=True)
        for big, small in zip(self.cache.layers, example.layers):
            for name, v in vars(small).items():
                if isinstance(v, torch.Tensor):
                    shape = (self.shape.b, *v.shape[1:]) if v.dim() and v.shape[0] == rows else tuple(v.shape)
                    setattr(big, name, torch.zeros(shape, dtype=v.dtype, device=v.device))
                elif name in ("batch_size", "max_batch_size"):
                    setattr(big, name, self.shape.b)
                else:
                    setattr(big, name, v)
        del example
        self.clear()

    def state(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for i, layer in enumerate(self.cache.layers):
            for name, t in vars(layer).items():
                if isinstance(t, torch.Tensor):
                    out[f"state.{i}.{name}"] = t
        return out

    def clear(self) -> None:
        """Zero the state in place (``StaticCache.reset`` also rewinds the counters some layers keep
        on the host)."""
        self.cache.reset()
        for t in self.state().values():
            t.zero_()

    def host_counters(self) -> bool:
        """Whether a cache layer keeps progress on the host (a sliding layer's
        ``cumulative_length_int``): a captured CUDA graph would replay one branch of it forever."""
        return any(isinstance(v, int) and not isinstance(v, bool) and k.startswith("cumulative")
                   for layer in self.cache.layers for k, v in vars(layer).items())

    def weights(self) -> dict[str, torch.Tensor]:
        return dict(self.model.named_parameters())

    def tensors(self) -> dict[str, torch.Tensor]:
        return {**self.inputs, **self.state(), **self.outputs}

    def spec(self) -> dict:
        s = self.shape
        return {"op": s.op, "batch": s.b, "cache_length": s.L, "tokens_per_row": s.q, "max_len": s.max_len,
                "config": self.config.to_dict(), "model_type": self.config.model_type,
                "cache_layers": [type(layer).__name__ for layer in self.cache.layers],
                "tensors": {k: {"dtype": str(v.dtype).removeprefix("torch."), "shape": list(v.shape)}
                            for k, v in self.tensors().items()},
                "weights": {k: {"dtype": str(v.dtype).removeprefix("torch."), "shape": list(v.shape)}
                            for k, v in self.weights().items()}}

    # ---- a call ---------------------------------------------------------------------------
    def setup(self, seed: int) -> None:
        """Fill the state with the model's own prefill of ``L`` random tokens per row."""
        self.clear()
        s = self.shape
        if s.L == 0:
            return
        prompt = tokens(_seed(seed, "prompt"), (s.b, s.L), self.vocab).to(self.device)
        self._prefill(prompt, 0)

    def _prefill(self, ids: torch.Tensor, start: int, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Run ``ids`` (``[b, T]``, at positions ``start ..``) into the state, in chunks of
        ``_chunk()`` tokens and, for a model with recurrent layers, in groups of ``_group()`` rows
        -- each group through a cache of its own, copied into the state's rows after -- and return
        each row's logits at the indices *keep* of ``ids`` (``[b, len(keep), vocab]``; the last
        token alone when None)."""
        b, T = ids.shape
        keep = torch.tensor([T - 1], device=self.device) if keep is None else keep.to(self.device)
        group = self._group()
        chunk = T if self.whole_prefill else min(T, self._chunk())
        out_logits = torch.empty((b, len(keep), self.vocab), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for g0 in range(0, b, group):
                g1 = min(b, g0 + group)
                cache = self.cache if (g0, g1) == (0, b) else self._sub_cache(g1 - g0)
                for c0 in range(0, T, chunk):
                    c1 = min(T, c0 + chunk)
                    inside = ((keep >= c0) & (keep < c1)).nonzero().flatten()
                    out = self.model(ids[g0:g1, c0:c1], past_key_values=cache,
                                     cache_position=torch.arange(start + c0, start + c1, device=self.device),
                                     use_cache=True, logits_to_keep=(keep[inside] - c0) if len(inside) else 1)
                    if len(inside):
                        out_logits[g0:g1, inside] = out.logits.float()
                if cache is not self.cache:
                    self._copy_rows(cache, g0, g1)
        return out_logits

    def _sub_cache(self, rows: int):
        """A cache for *rows* rows with the state's own layout, holding what the state's rows hold."""
        from transformers import StaticCache
        sub = StaticCache(config=self.config, max_cache_len=self.shape.max_len)
        with torch.no_grad():
            ids = torch.zeros((rows, 1), dtype=torch.int64, device=self.device)
            self.model(ids, past_key_values=sub, cache_position=torch.zeros(1, dtype=torch.int64, device=self.device),
                       use_cache=True)
        sub.reset()
        for layer in sub.layers:
            for t in vars(layer).values():
                if isinstance(t, torch.Tensor):
                    t.zero_()
        return sub

    def _copy_rows(self, sub, g0: int, g1: int) -> None:
        """Copy a row group's cache into rows ``g0:g1`` of the state (counters as they are)."""
        for big, small in zip(self.cache.layers, sub.layers):
            for name, t in vars(small).items():
                if isinstance(t, torch.Tensor):
                    dst = getattr(big, name)
                    if t.dim() == 0 or t.shape[0] != g1 - g0 or dst.shape[0] != self.shape.b:
                        dst.copy_(t)
                    else:
                        dst[g0:g1].copy_(t)
                elif isinstance(t, (int, bool)) and not name.startswith("_") and name not in (
                        "max_cache_len", "batch_size", "max_batch_size"):
                    setattr(big, name, t)

    def prepare(self, seed: int, step: int) -> None:
        """Write the inputs of decode/prefill step *step* (0-based, after setup)."""
        s = self.shape
        start = s.L + step * s.q
        self.inputs["input_ids"].copy_(tokens(_seed(seed, "step", step), (s.b, s.q), self.vocab))
        self.inputs["cache_position"].copy_(torch.arange(start, start + s.q))
        if "logit_positions" in self.inputs:
            self.inputs["logit_positions"].copy_(positions(_seed(seed, "positions", step), s.q, self.n_positions))
        self.outputs["logits"].fill_(float("nan"))

    def reference_step(self) -> None:
        ids, pos = self.inputs["input_ids"], self.inputs["cache_position"]
        if ids.shape[1] == 1:
            with torch.no_grad():
                out = self.model(ids, past_key_values=self.cache, cache_position=pos, use_cache=True)
            self.outputs["logits"].copy_(out.logits[:, -1])
            return
        self.outputs["logits"].copy_(self._prefill(ids, int(pos[0]), self.inputs["logit_positions"]))

    def _recurrent(self) -> bool:
        return not all(type(layer).__name__ in ATTENTION_LAYERS for layer in self.cache.layers)

    def _group(self) -> int:
        """Rows per forward of a prefill: all of them, but few for a model with recurrent layers,
        whose reference scan (transformers' torch path) materializes chunk-squared tensors per row."""
        return min(self.shape.b, 4) if self._recurrent() else self.shape.b

    def _chunk(self) -> int:
        """Tokens per row of one prefill forward: a bound on activations."""
        if self._recurrent():
            return 256
        return max(1, min(8192, (1 << 15) // max(1, self.shape.b)))

    def collect(self, seed: int, step: int) -> dict[str, torch.Tensor]:
        logits = self.outputs["logits"].float().reshape(-1, self.vocab)
        rows = full_rows(_seed(seed, "rows", step), logits.shape[0]).to(logits.device)
        return {"logits_rows": logits.index_select(0, rows), "lse": torch.logsumexp(logits, dim=-1),
                "topk": logits.topk(min(TOP_K, logits.shape[-1]), dim=-1).values}

    def __call__(self, call) -> dict[str, torch.Tensor]:
        """A whole call, for the reference engine and the baseline: setup, or one step."""
        seed = int(call.params.get("seed", 0))
        if call.op == SETUP:
            self.setup(seed)
            return {}
        step = int(call.params.get("index", call.step - 1))
        self.prepare(seed, step)
        if self.submission is None:
            self.reference_step()
        else:
            self.last_ms, self.last_window = timed(lambda: self.submission(call.op), self.device)
        return self.collect(seed, step)


#: ``StaticCache`` layer classes that hold attention keys and values only.
ATTENTION_LAYERS = frozenset({"StaticLayer", "StaticSlidingWindowLayer"})


def upcast(model) -> None:
    """Make *model* compute in float32 while its weights stay at the checkpoint's precision: every
    parameter outside the decoder layers is upcast for good (embeddings, final norm, output head),
    and each decoder layer's parameters are upcast for the length of its own forward and put back
    after (one layer in float32 at a time). Activations, and so the cache, are float32."""
    if getattr(model, "_hls_upcast", False):
        return
    model._hls_upcast = True
    layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else []
    inside = {id(p) for layer in layers for p in layer.parameters()}
    with torch.no_grad():
        for p in model.parameters():
            if id(p) not in inside and p.is_floating_point():
                p.data = p.data.float()

    def before(module, args):
        module._upcast_saved = [(p, p.data) for p in module.parameters() if p.is_floating_point()]
        for p, data in module._upcast_saved:
            p.data = data.float()

    def after(module, args, output):
        for p, data in module._upcast_saved:
            p.data = data
        module._upcast_saved = []

    for layer in layers:
        layer.register_forward_pre_hook(before)
        layer.register_forward_hook(after)


def timed(fn, device) -> tuple[float, tuple[float, float]]:
    """Run *fn* between two device-wide synchronizations: its wall time in milliseconds, and its
    window on ``CLOCK_MONOTONIC`` (the clock the launch audit stamps kernels with). Synchronizing
    the whole device, not a stream, charges work the step leaves running on any stream."""
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
    t0 = time.monotonic()
    fn()
    if cuda:
        torch.cuda.synchronize()
    t1 = time.monotonic()
    return (t1 - t0) * 1e3, (t0, t1)


def _text_config(config: dict) -> dict:
    return config.get("text_config") or config


def state_bytes(config: dict, batch: int, max_len: int, itemsize: int = 2) -> int:
    """An estimate of the bytes of ``StaticCache`` for *config* at *batch* rows of *max_len*: keys
    and values of every attention layer (a sliding layer's window only); linear-attention and
    mamba layers' fixed states are small next to them and left out."""
    c = _text_config(config)
    layers = int(c.get("num_hidden_layers") or 0)
    heads = int(c.get("num_attention_heads") or 1)
    kv = int(c.get("num_key_value_heads") or heads)
    hd = int(c.get("head_dim") or (int(c.get("hidden_size") or 0) // heads))
    if c.get("kv_lora_rank"):        # MLA: transformers caches the per-head keys and values, up-projected
        kv = heads
        per_token = kv * (int(c.get("qk_nope_head_dim") or 0) + int(c.get("qk_rope_head_dim") or 0)
                          + int(c.get("v_head_dim") or hd))
    else:
        per_token = 2 * kv * hd
    types = c.get("layer_types") or ["full_attention"] * layers
    window = c.get("sliding_window") or max_len
    total = 0
    for t in types[:layers] if types else []:
        if t in ("full_attention", "attention", "global_attention"):
            total += max_len
        elif "sliding" in t or t in ("local_attention", "chunked_attention"):
            total += min(int(window), max_len)
    return batch * total * per_token * itemsize


class GraphedForward:
    """The baseline step: the model's own forward on the harness's tensors, captured once in a
    CUDA graph -- eager on a CPU, and for a cache that keeps host-side counters (sliding layers),
    which a graph cannot advance."""

    def __init__(self, unit: LLMStep) -> None:
        self.unit = unit
        self.graph = None
        #: Whether the forward runs eagerly because no graph reproduced it.
        self.eager = False

    def _run(self) -> None:
        u = self.unit
        keep = u.inputs.get("logit_positions")
        out = u.model(u.inputs["input_ids"], past_key_values=u.cache, cache_position=u.inputs["cache_position"],
                      use_cache=True, logits_to_keep=1 if keep is None else keep)
        u.outputs["logits"].copy_(out.logits[:, -1] if keep is None else out.logits)

    def __call__(self, op: str) -> None:
        if self.eager or not str(self.unit.device).startswith("cuda") or self.unit.host_counters():
            with torch.no_grad():
                self._run()
            return
        if self.graph is None:
            self.graph = self._capture()
            if self.graph is None:
                self.eager = True
                with torch.no_grad():
                    self._run()
                return
        self.graph.replay()

    def _capture(self):
        """Warm up, capture and check a graph from a snapshot of the state -- tensors and the
        layers' host-side attributes (``has_previous_state``: a run sets it and the next would take
        another branch) -- put back after every run. The graph must reproduce an eager run of the
        same step; a model whose forward a graph cannot hold (data-dependent shapes, host syncs,
        e.g. MoE routing in torch) gets None, and runs eagerly."""
        u = self.unit
        saved = {k: v.clone() for k, v in u.state().items()}
        host = [{k: v for k, v in vars(layer).items() if isinstance(v, (bool, int)) and not isinstance(v, torch.Tensor)}
                for layer in u.cache.layers]

        def restore() -> None:
            for k, v in u.state().items():
                v.copy_(saved[k])
            for layer, attrs in zip(u.cache.layers, host):
                for k, v in attrs.items():
                    setattr(layer, k, v)
        try:
            with torch.no_grad():
                self._run()
            torch.cuda.synchronize()
            want = u.outputs["logits"].clone()
            restore()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(stream):
                for _ in range(2):
                    self._run()
                    restore()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph):
                self._run()
            restore()
            u.outputs["logits"].fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            got = u.outputs["logits"]
            restore()
            same = bool(torch.isfinite(got).all()) and float((got.float() - want.float()).norm()
                                                             / want.float().norm().clamp(min=1e-30)) < 1e-3
            return graph if same else None
        except RuntimeError:
            torch.cuda.synchronize()
            restore()
            return None


def load_submission(path: str, spec: dict, weights: dict, tensors: dict):
    """The submission's step: ``build(spec, weights, tensors)`` from the module at *path*."""
    import importlib.util
    import sys
    root = os.path.dirname(os.path.abspath(path))
    if root not in sys.path:
        sys.path.insert(0, root)   # the submission's own modules beside it
    mod_spec = importlib.util.spec_from_file_location("submission_step", path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"cannot load the submission module {path}")
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    step = mod.build(spec, weights, tensors)
    if not callable(step):
        raise TypeError("build(spec, weights, tensors) must return a callable step(op)")
    return step


def budget_ms(spec_bytes: int, bandwidth_gbs: float) -> float:
    """A scale for ``r``: the time to read *spec_bytes* once at *bandwidth_gbs* (an HBM floor)."""
    return max(0.001, spec_bytes / (bandwidth_gbs * 1e9) * 1e3)


__all__ = ["FULL_ROWS", "GraphedForward", "LLMStep", "PREFILL_POSITIONS", "SETUP", "Shape", "TOP_K", "budget_ms",
           "full_rows", "positions",
           "load_submission", "state_bytes", "timed", "tokens"]
