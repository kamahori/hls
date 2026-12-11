"""The ``layer`` kind on the tensor-step contract: one block of a frontier LLM's layer per call.

A layer bundle is ``<type>_t<T>[_s<L>]``: one layer type of a model too big for one GPU, at ``T``
tokens per call. What is built today is the MoE block (``moe_t256``, ``moe_t4096``): layer
``k``'s feed-forward block -- router, routed experts, shared experts -- on ``T`` tokens of that
layer's real activations, with that layer's real weights (``servers/unit_moe.py``).

**Inputs: a capture.** The block's inputs are its activations on real text, captured by
``scripts/megakernel_tensor/capture_layer.py``: the checkpoint's own transformers model, cut to its
first ``k + 1`` layers (only those layers' tensors are read, through the safetensors index), runs
2,048-token windows of PG-19 and a hook records what enters ``model.layers[k].mlp``. Running only
the first ``k + 1`` layers is exact, not an approximation: a causal LM's layer ``k`` sees only
layers ``0..k-1``. A ``T = 256`` call is 256 tokens at random positions of distinct windows (a
decode batch of 256 sequences); a ``T = 4096`` call is two whole windows (a prefill chunk).
Provisioning runs without torch or a GPU, so it cannot run the model: the capture is published as
a hub dataset at a pinned commit (``CAPTURES``) and ``CapturedLayerDataset`` reads it. Until a
model's capture is published, its layer bundles wait for it.

**Oracle and tolerance.** The reference is the block in float32 (``reference`` variant); the
tolerance is calibrated from the block at bfloat16 through transformers' ``grouped_mm`` experts
(``native``), and the baseline must pass it too.

**Baseline** (``vllm_layer``): the module's router and shared experts with vLLM's fused MoE
kernel for the routed experts, the block captured in a CUDA graph, behind
``servers/server_tensor_step.py`` on the family's vLLM 0.28 lock (``layer_torch``).

The attention and recurrent layer types (a KV cache or a recurrent state per session) and the
expert-parallel ``ep4`` configs stay pending (docs/megakernel-tasks-tensor.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from hls.core.faults import DatasetError
from hls.spec.baseline import Baseline
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.tensor import TensorDecl, TensorStepProtocol
from tasks.megakernels.common import tensor_step as ts
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.codec import tensor_images
from tasks.megakernels.common.manifest import Bundle, ModelCard

IMPL = "tasks.megakernels.servers.unit_moe:HFMoEBlock"
#: The 2,048-token windows the capture cuts (PG-19, as the serve tasks read it).
WINDOW = 2048


@dataclass(frozen=True)
class LayerUnit:
    """One layer type of one model that the kind builds."""

    #: The layer whose block is served.
    layer: int
    hidden: int
    #: The brief's description of the block.
    about: str


#: (model, layer type) -> the unit. Only MoE blocks so far.
LAYER_UNITS: dict[tuple[str, str], LayerUnit] = {
    ("dots_llm1", "moe"): LayerUnit(
        layer=1, hidden=4096,
        about="sigmoid router over 128 experts with an aux-free bias (`e_score_correction_bias`, top-6, "
              "weights renormalized and scaled by 2.5), SiLU-gated experts of width 1,408, and 2 shared experts "
              "(one SiLU-gated MLP of width 2,816), all in bfloat16"),
}

#: (model, layer type) -> the published capture: (hub dataset repo, commit, file). Empty until the
#: lead publishes ``capture_layer.py``'s output (docs/megakernel-tasks-tensor.md).
CAPTURES: dict[tuple[str, str], tuple[str, str, str]] = {}

#: Calls per split (test, dev) by tokens per call.
CALLS = {256: (32, 8), 4096: (8, 4)}
#: Provisional budgets, ms (only the scale of r).
BUDGET_MS = {256: 1.0, 4096: 5.0}


def axes_of(bundle: Bundle) -> tuple[str, int]:
    return str(bundle.axes["layer_type"]), int(bundle.axes["tokens"])


def supported(card: ModelCard, bundle: Bundle) -> str | None:
    """None when the kind builds *bundle*, else what it waits for."""
    lt, t = axes_of(bundle)
    if bundle.axes.get("expert_parallel", 1) != 1:
        return "layer: the expert-parallel (ep4) unit across 4 GPUs (dispatch and combine) is not built yet"
    if (card.key, lt) not in LAYER_UNITS:
        if lt == "moe":
            return (f"layer: the MoE block of {card.key} (a LAYER_UNITS entry validated on the checkpoint: the "
                    "layer index, a transformers release that loads it, and its tolerance)")
        return (f"layer: the {lt} layer type (attention / recurrent mixer with a per-session KV or state cache, "
                "a captured prefix state and a decoder-layer reference)")
    if t not in CALLS:
        return f"layer: {t} tokens per call for the MoE block (built: {sorted(CALLS)})"
    if (card.key, lt) not in CAPTURES:
        return (f"dataset captured_layer_io: the layer-{LAYER_UNITS[(card.key, lt)].layer} MoE inputs of {card.key} "
                "published as a hub dataset (scripts/megakernel_tensor/capture_layer.py writes them; "
                "tasks/megakernels/common/layer.py CAPTURES names the commit)")
    return None


class CapturedLayerDataset(ts.TensorCallsDataset):
    """Calls of ``tokens`` captured activations each, read from a published capture file
    (``capture_layer.py``: a safetensors file holding ``hidden_t<T>`` of shape ``[calls, T, H]``)."""

    repo: str
    revision: str
    file: str
    tokens: int

    def corpus(self):
        from datasets import Dataset as ArrowDS
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file

        from hls.tensor.codec import encode

        path = hf_hub_download(self.repo, self.file, revision=self.revision, repo_type="dataset", token=False)
        arrays = load_file(path)
        key = f"hidden_t{self.tokens}"
        if key not in arrays:
            raise DatasetError(f"{self.repo}/{self.file} holds no {key}: {sorted(arrays)}")
        x = arrays[key]      # [calls, T, H] as bfloat16 bits (uint16)
        rows = [{"session": f"c{i}", "calls": [{"op": "forward", "params": {},
                                                "inputs": {"hidden": encode(x[i], "bfloat16").model_dump()}}]}
                for i in range(x.shape[0])]
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.repo, self.revision)]

    def corpus_id(self) -> str:
        return f"captured-layer:{self.repo}@{self.revision}/{self.file}|t={self.tokens}"


def unit(card: ModelCard, bundle: Bundle) -> ts.Unit:
    lt, t = axes_of(bundle)
    lu = LAYER_UNITS[(card.key, lt)]
    hidden = TensorDecl(name="hidden", dtype="bfloat16", shape=(t, lu.hidden),
                        doc=f"the block's input: {t} tokens' activations after layer {lu.layer}'s post-attention norm")
    out = TensorDecl(name="out", dtype="bfloat16", shape=(t, lu.hidden),
                     doc="the block's output, before the residual add")
    proto = TensorStepProtocol(inputs=(hidden,), outputs=(out,), ops=("forward",), stateful=False)
    shape = (f"{t} tokens at random positions of {t} distinct sequences (a decode step at batch {t})" if t <= 256
             else f"{t} consecutive tokens of {t // WINDOW} sequences (a prefill chunk)")
    desc = (f"The feed-forward block of layer {lu.layer} of `{card.checkpoint.repo}` "
            f"(`model.layers[{lu.layer}].mlp` in its transformers code): {lu.about}. One call is one forward of "
            f"the block on {shape}. The inputs are the block's real activations on PG-19 text, captured from the "
            f"model's own first {lu.layer + 1} layers. Load the layer's weights from the checkpoint "
            f"(`model.layers.{lu.layer}.mlp.*` in `model.safetensors.index.json`); nothing else of the model is "
            "needed.")
    test, dev = CALLS[t]
    nbytes = t * lu.hidden * 2
    return ts.Unit(impl=IMPL, kwargs={"layer": lu.layer}, protocol=proto, description=desc,
                   budgets_ms={"forward": BUDGET_MS[t]}, test_sessions=test, dev_sessions=dev,
                   request_bytes=int(nbytes * 4 / 3) + 4096, reply_bytes=int(nbytes * 4 / 3) + 4096,
                   tolerance_key=f"{card.key}/{lt}_t{t}", reference_extra_gib=32)


ts.UNITS["layer"] = unit
ts.SUPPORT["layer"] = supported


@BLOCKS.provide("dataset", "captured_layer_io",
                "CapturedLayerDataset: a layer's captured activations (capture_layer.py) from a pinned hub dataset")
def _dataset(card: ModelCard, bundle: Bundle, p: ts.Plan) -> DataSource:
    lt, t = axes_of(bundle)
    try:
        repo, rev, file = CAPTURES[(card.key, lt)]
    except KeyError:
        raise ValueError(f"{bundle.key}: no published capture for {card.key} {lt}") from None
    u = p.unit
    return DataSource(dataset=CapturedLayerDataset(repo=repo, revision=rev, file=file, tokens=t),
                      split=SplitSpec(dev=Count(value=u.dev_sessions), test=Count(value=u.test_sessions)))


@BLOCKS.provide("baseline", "vllm_layer",
                "the block's router and shared experts with vLLM 0.28's fused MoE kernel, under a CUDA graph, behind "
                "servers/server_tensor_step.py")
def _baseline(card: ModelCard, bundle: Bundle, p: ts.Plan) -> Baseline:
    lt, t = axes_of(bundle)
    kwargs = {**p.unit.kwargs, "graph_sizes": [t]}
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=["--unit", "unit_moe:HFMoEBlock", "--kwargs",
                                   json.dumps(kwargs, sort_keys=True, separators=(",", ":"))])


ts.BASELINE_NAMES["vllm_layer"] = "vLLM's fused MoE kernel (with the model's own router and shared experts, under a CUDA graph)"


@BLOCKS.provide("images", "layer_torch",
                "tasks/megakernels/locks: the baseline server on media-baseline (vLLM 0.28, torch 2.13, transformers "
                "5.17), the oracle on media-reference (torch 2.11, transformers 5.17)")
def _images(card: ModelCard, bundle: Bundle, p: ts.Plan):
    return tensor_images(lock="media-baseline.txt", name="megakernels-layer-baseline")


__all__ = ["CALLS", "CAPTURES", "CapturedLayerDataset", "IMPL", "LAYER_UNITS", "LayerUnit", "supported", "unit"]
