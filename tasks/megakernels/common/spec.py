"""Serve configs with a second checkpoint: speculative decoding from a draft, and LoRA adapters.

A bundle whose ``draft`` names a checkpoint (every method but ``mtp``, whose head ships inside the
served checkpoint) serves it beside the model: ``aux_checkpoint`` turns it into an HLS
``AuxCheckpoint`` on the task's ``ModelSpec``, which HLS provisions, pins and hashes like the
model's own weights and mounts read-only wherever the weights go -- the artifact, the baseline,
the agent's sandbox, the driver and the verify role -- at ``/data/aux/<name>``, with
``HLS_<NAME>_WEIGHTS_DIR`` naming it (``hls.provision.mounts``). A draft is mounted as ``draft``,
a LoRA adapter as ``adapter``.

Blocks:

- ``vllm_draft`` (baseline): stock vLLM with ``--speculative-config`` naming the mounted draft,
  its vLLM method chosen from the bundle's ``draft.method`` (``SPEC_METHOD``) and its draft length
  from the checkpoint's own card (``NUM_SPECULATIVE``). Greedy speculation is lossless, so the
  token gate is unchanged: the served tokens are the target's greedy tokens.
- ``vllm_lora`` (baseline): stock vLLM with ``--enable-lora`` and the mounted adapter registered
  under the name the requests carry (``served-model``); the base model is served under another
  name, so every request decodes through the adapter.
- ``token_faithfulness_adapter`` (verifier): the token gate with ``HFAdapterReference``, the HF
  reference with the adapter applied the way PEFT applies it at inference -- unmerged, its
  ``B @ A`` path in float32 beside the base layer's bf16 output (``apply_lora``). No PEFT import:
  the adapter is read with safetensors and applied with forward hooks, so the reference image
  needs nothing new.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from hls.core.decode import Greedy
from hls.core.engine import Engine
from hls.core.model import AuxCheckpoint, aux_weights_env, aux_weights_target
from hls.reference.engines import HFEngine
from hls.reference.references import HFReference
from hls.spec.baseline import Baseline
from hls.verify import TokenFaithfulnessVerifier
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.manifest import Bundle, ModelCard

if TYPE_CHECKING:
    from tasks.megakernels.common.serve import Plan

#: The name a bundle's second checkpoint is mounted under, by ``draft.method``; ``draft`` otherwise.
AUX_NAME = {"lora": "adapter"}
#: vLLM 0.22.1's ``--speculative-config`` method for each ``draft.method``. ``assistant`` is
#: Gemma 4's MTP drafter (``gemma4_assistant``), which vLLM serves as an MTP model; ``dspark``
#: exists only in vLLM 0.35.0 (the bundles run on the newer stack's images, ``megakernels_next``).
SPEC_METHOD = {"draft": "draft_model", "eagle": "eagle", "eagle3": "eagle3", "dflash": "dflash",
               "assistant": "mtp", "dspark": "dspark"}
#: Draft tokens per step by method, from the checkpoints' own cards: EAGLE and EAGLE-3 heads
#: propose 3 (the RedHat speculators' and Mistral's configs), DFlash its block less one (z-lab's
#: cards), DSpark its block (vLLM 0.35 holds a DSpark draft to its trained block size), a small
#: draft model and Gemma's assistant 4.
NUM_SPECULATIVE = {"draft": 4, "eagle": 3, "eagle3": 3, "assistant": 4, "dflash": 15, "dspark": 7}
#: Draft lengths a checkpoint's card sets otherwise (z-lab's gpt-oss DFlash drafts blocks of 8).
NUM_SPECULATIVE_BY_REPO = {"z-lab/gpt-oss-20b-DFlash": 7}
#: LoRA rank and target modules of each adapter (its ``adapter_config.json``; BTL-3's card serves it
#: with these modules named, since its config names them with a regular expression).
LORA = {"badtheorylabs/BTL-3": (32, ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                                     "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj"))}
#: The name the base model is served under in the LoRA baseline: the requests name the adapter.
LORA_BASE_NAME = "base-model"
#: Extra vLLM arguments by method. On a B200 vLLM 0.22.1 picks FlashInfer, whose metadata builder
#: refuses a draft model with another head count than the target in the same KV group
#: (Qwen3-0.6B's 16 vs Qwen3-8B's 32: "All layers in one attention group must share num_heads"),
#: and DFlash fails in its proposer at the first step; both serve with FlashAttention (z-lab's
#: cards ask for it too). Measured on a B200 (docs/megakernel-tasks-spec.md).
METHOD_ARGS = {"draft": ("--attention-backend", "FLASH_ATTN"), "dflash": ("--attention-backend", "FLASH_ATTN")}


def aux_name(bundle: Bundle) -> str:
    assert bundle.draft is not None
    return AUX_NAME.get(bundle.draft.method, "draft")


def aux_checkpoint(bundle: Bundle) -> AuxCheckpoint | None:
    """The second checkpoint *bundle* serves, as HLS mounts it; None when it serves none."""
    if bundle.draft is None or bundle.draft.checkpoint is None:
        return None
    ck = bundle.draft.checkpoint
    if ck.revision is None:
        raise ValueError(f"{bundle.key}: the {bundle.draft.method} checkpoint {ck.repo} has no commit id")
    return AuxCheckpoint(name=aux_name(bundle), repo=ck.repo, revision=ck.revision)


def aux_checkpoints(bundle: Bundle) -> tuple[AuxCheckpoint, ...]:
    aux = aux_checkpoint(bundle)
    return () if aux is None else (aux,)


def speculative_config(bundle: Bundle) -> dict[str, Any]:
    """vLLM's ``--speculative-config`` for *bundle*'s draft, mounted at ``/data/aux/draft``."""
    d = bundle.draft
    if d is None or d.checkpoint is None or d.method not in SPEC_METHOD:
        raise ValueError(f"{bundle.key}: no speculative method for draft {d}")
    n = NUM_SPECULATIVE_BY_REPO.get(d.checkpoint.repo, NUM_SPECULATIVE[d.method])
    return {"method": SPEC_METHOD[d.method], "model": aux_weights_target(aux_name(bundle)), "num_speculative_tokens": n}


def spec_brief_fills(bundle: Bundle) -> dict[str, str]:
    """The placeholders of a draft or adapter paragraph of the brief (``serve._SPEC``)."""
    if bundle.draft is None or bundle.draft.checkpoint is None:
        return {}
    name = aux_name(bundle)
    return {"@AUX_REPO@": bundle.draft.checkpoint.repo, "@AUX_REVISION@": bundle.draft.checkpoint.revision or "",
            "@AUX_DIR@": aux_weights_target(name), "@AUX_ENV@": aux_weights_env(name)}


# ---------------------------------------------------------------------------------------------
# The LoRA reference
# ---------------------------------------------------------------------------------------------
def _adapter_modules(tensors: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """``{module path: (A, B)}`` of a PEFT adapter's tensors, the path as the base model names it
    (PEFT's ``base_model.model.`` prefix dropped). Raise ValueError for a tensor that is not a
    LoRA A or B weight (``modules_to_save``, DoRA magnitudes, embeddings' A/B), or an unpaired one."""
    pairs: dict[str, dict[str, Any]] = {}
    for key, t in tensors.items():
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", key)
        if m is None:
            raise ValueError(f"adapter tensor {key} is not a LoRA A/B weight; only plain LoRA on linear layers is "
                             "supported")
        pairs.setdefault(m.group(1), {})[m.group(2)] = t
    bad = sorted(p for p, ab in pairs.items() if set(ab) != {"A", "B"})
    if bad:
        raise ValueError(f"adapter modules without both A and B: {bad[:5]}")
    return {p: (ab["A"], ab["B"]) for p, ab in pairs.items()}


def apply_lora(model: Any, adapter_dir: str | Path) -> int:
    """Apply the PEFT LoRA adapter in *adapter_dir* to *model* in place, as PEFT's unmerged
    inference does: each target linear layer's output becomes ``base(x) + scaling * B(A(x))`` with
    the adapter path in the adapter's own dtype (float32 for a float32 adapter) and the sum cast
    back to the layer's dtype. Returns how many layers it hooks. Raise ValueError for an adapter
    this does not reproduce faithfully (DoRA, rsLoRA patterns, per-module ranks or alphas, modules
    to save) and for a module the model does not have."""
    import torch
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    for flag in ("use_dora", "modules_to_save", "rank_pattern", "alpha_pattern", "layers_to_transform"):
        if cfg.get(flag):
            raise ValueError(f"adapter {adapter_dir}: {flag}={cfg[flag]!r} is not supported")
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    scaling = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    modules = _adapter_modules(load_file(str(adapter_dir / "adapter_model.safetensors")))
    named = dict(model.named_modules())
    hooked = 0
    for path, (a, b) in sorted(modules.items()):
        # A checkpoint stored for the multimodal class nests the text model under
        # ``model.language_model``; the text-only class has it at ``model``.
        candidates = (path, path.replace("model.language_model.", "model.", 1))
        module = next((named[c] for c in candidates if c in named), None)
        if module is None or not isinstance(module, torch.nn.Linear):
            raise ValueError(f"adapter module {path} is not a linear layer of {type(model).__name__}")
        if a.shape != (r, module.in_features) or b.shape != (module.out_features, r):
            raise ValueError(f"adapter module {path}: A {tuple(a.shape)} / B {tuple(b.shape)} do not fit "
                             f"{module.in_features} -> {module.out_features} at rank {r}")
        a = a.to(module.weight.device)
        b = b.to(module.weight.device)

        def hook(mod, args, out, a=a, b=b):
            x = args[0]
            delta = torch.nn.functional.linear(torch.nn.functional.linear(x.to(a.dtype), a), b) * scaling
            return (out.to(delta.dtype) + delta).to(out.dtype)

        module.register_forward_hook(hook)
        hooked += 1
    return hooked


class HFAdapterEngine(HFEngine):
    """``HFEngine`` with the task's LoRA adapter, mounted at ``$HLS_ADAPTER_WEIGHTS_DIR``, applied
    after the base model loads (``apply_lora``)."""

    def _load(self) -> None:
        if self._model is not None:
            return
        super()._load()
        env = aux_weights_env("adapter")
        adapter = os.environ.get(env)
        if not adapter or not Path(adapter).is_dir():
            raise RuntimeError(f"no LoRA adapter mounted at ${env} ({adapter!r})")
        self._adapter_layers = apply_lora(self._model, adapter)


class HFAdapterReference(HFReference):
    """The HF teacher-forcing reference of a base model with a LoRA adapter (``HFAdapterEngine``)."""

    engine_cls: ClassVar[type[Engine]] = HFAdapterEngine


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
def _vllm_args(card: ModelCard, bundle: Bundle, p: Plan, *, name: str, extra: tuple[str, ...]) -> list[str]:
    """The serve kind's vLLM arguments (``serve._vllm_command``) with *extra* and the base model
    served under *name*."""
    from tasks.megakernels.common.serve import _vllm_command
    args = _vllm_command(card, bundle, p, extra)
    args[args.index("--served-model-name") + 1] = name
    return args


@BLOCKS.provide("baseline", "vllm_draft", "stock vLLM with --speculative-config naming the mounted draft checkpoint")
def _baseline_draft(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    spec = json.dumps(speculative_config(bundle), separators=(",", ":"))
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=_vllm_args(card, bundle, p, name="served-model",
                                              extra=(*METHOD_ARGS.get(bundle.draft.method, ()),
                                                     "--speculative-config", spec)))


@BLOCKS.provide("baseline", "vllm_lora", "stock vLLM with --enable-lora and the mounted adapter as the served model")
def _baseline_lora(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    assert bundle.draft is not None and bundle.draft.checkpoint is not None
    rank, modules = LORA[bundle.draft.checkpoint.repo]
    extra = ("--enable-lora", "--max-loras", "1", "--max-lora-rank", str(rank),
             "--lora-target-modules", *modules,
             "--lora-modules", f"served-model={aux_weights_target(aux_name(bundle))}")
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=_vllm_args(card, bundle, p, name=LORA_BASE_NAME, extra=extra))


@BLOCKS.provide("verifier", "token_faithfulness_adapter",
                "TokenFaithfulnessVerifier through the HF reference with the LoRA adapter applied (HFAdapterReference)")
def _token_gate_adapter(card: ModelCard, bundle: Bundle, p: Plan) -> TokenFaithfulnessVerifier:
    return TokenFaithfulnessVerifier(reference=HFAdapterReference(decode=Greedy(), query_chunk=p.query_chunk),
                                     rate_multiplier=2.0)


__all__ = ["AUX_NAME", "HFAdapterEngine", "HFAdapterReference", "LORA", "NUM_SPECULATIVE", "SPEC_METHOD",
           "apply_lora", "aux_checkpoint", "aux_checkpoints", "speculative_config", "spec_brief_fills"]
