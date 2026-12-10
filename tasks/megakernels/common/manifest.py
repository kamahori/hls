"""The two manifests every megakernel task bundle is made of.

A bundle is a directory ``tasks/megakernels/<model>/<config>/``:

- ``../model.json`` (``ModelCard``): what is true of the model whatever the config: the
  checkpoint at a pinned commit, whether the hub gates it, its architecture facts, stop ids,
  context, the roofline figures, and the brief paragraph that describes it.
- ``bundle.json`` (``Bundle``): one config of that model. Its ``kind`` (``serve``, ``layer``,
  or a non-LLM domain), the config's axes, the checkpoints it adds (a quantized variant, a
  draft), and the *building blocks* it is assembled from by name: contract, dataset,
  verifiers, scorer, baseline and images (``blocks.py``). Changing a contract is changing a
  block or the name a bundle points at, never a task module.
- ``task.py``, only when every block the bundle names exists in HLS (``status.ready``): the
  same two lines in every bundle, which hand ``bundle.json`` to ``assemble.load``. A bundle
  without it is a pending task: HLS's catalog only sees directories holding a ``task.py``.

``scripts/generate_megakernel_tasks.py`` writes all three from the lineup
(``scripts/megakernel_lineup``); nothing here is edited by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FAMILY_DIR = Path(__file__).resolve().parents[1]
BUNDLE_FILE = "bundle.json"
MODEL_FILE = "model.json"

KEY = r"^[a-z][a-z0-9_]*$"
Gate = Literal["none", "auto", "manual", "unknown"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Checkpoint(_Frozen):
    """Weights at one commit. ``revision`` is None only for weights that are not on the hub."""

    repo: str
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    #: The hub's gate: ``auto`` is a click-through, ``manual`` an approval by the owner. A gated
    #: checkpoint needs an HF token whose account has accepted it before HLS can provision it.
    gated: Gate = "unknown"
    license: str | None = None
    #: Bytes of weight files in the repo (safetensors, bin, pt), for sizing; 0 when unknown.
    bytes: int = 0
    #: Where the weights live when not on the hub (a GitHub release, NGC).
    source: str | None = None


class Draft(_Frozen):
    """What a speculative-decoding (or adapter) config adds to the served model."""

    #: ``mtp`` (the checkpoint's own multi-token-prediction head), ``eagle3``, ``dflash``,
    #: ``dspark``, ``assistant``, ``draft`` (a small model of the same family) or ``lora``.
    method: str
    #: The second checkpoint; None for ``mtp``, whose head is in the served checkpoint.
    checkpoint: Checkpoint | None = None


class Blocks(_Frozen):
    """The building blocks a bundle is assembled from, by their names in ``blocks.py``."""

    contract: str
    dataset: str
    verifiers: tuple[str, ...]
    scorer: str
    baseline: str
    images: str


class Status(_Frozen):
    ready: bool
    #: Why the bundle has no task module yet: missing blocks and model prerequisites.
    waiting_for: tuple[str, ...] = ()


class Hardware(_Frozen):
    gpu: str = "B200"
    count: int = 1
    memory_gb: int = 180


class ModelCard(_Frozen):
    key: str = Field(pattern=KEY)
    #: ``llm`` (served end to end or per layer) or the non-LLM domain section it belongs to.
    domain: str
    vendor: str
    #: Architecture family in the lineup (dense, moe, mla, hybrid, ssm, ...; or the domain).
    family: str
    checkpoint: Checkpoint
    #: What makes the model a distinct megakernel problem, one line.
    note: str
    #: ``xs`` / ``m`` / ``l`` / ``mg-N`` for LLMs, ``layer`` for per-layer models, ``other``.
    tier: str
    #: The HLS ``ModelSpec.arch`` tag (TX, MoE, MLA, HYB, SSM, ...).
    arch: str
    #: Architecture facts read from the checkpoint's config.json (layers, widths, experts, ...).
    facts: dict[str, Any] = {}
    #: The ``model`` paragraph of the brief, in markdown.
    brief: str = ""
    # ---- LLM serving facts (absent for other domains)
    stop_token_ids: tuple[int, ...] = ()
    context: int = 0
    weight_bytes_per_step: int = 0
    kv_bytes_per_token: int = 0
    active_params: int = 0
    #: True when the roofline figures above are estimated from config.json rather than counted.
    estimated: bool = False
    vllm_flags: tuple[str, ...] = ()
    # ---- non-LLM / layer facts
    unit: str = ""
    baseline: str = ""
    correctness: str = ""
    #: Layer types of a per-layer model: name -> "attn" | "recurrent" | "moe".
    layer_types: dict[str, str] = {}
    #: Model-level prerequisites every config of the model inherits.
    waiting_for: tuple[str, ...] = ()


class Bundle(_Frozen):
    key: str
    task_id: str
    model: str = Field(pattern=KEY)
    config: str = Field(pattern=KEY)
    kind: str
    #: The config's axes: batch, band, layer type, audio length, resolution, ... by name.
    axes: dict[str, Any]
    #: The checkpoint served when it is not the model card's (a quantized or sparse variant).
    weights: Checkpoint | None = None
    weights_label: str = ""
    draft: Draft | None = None
    blocks: Blocks
    hardware: Hardware = Hardware()
    #: Kernels allowed per request (prefill and first token) and per further step, per GPU.
    launch_per_request: int = 8
    launch_per_token: float = 1.0
    status: Status


def write_json(path: Path, model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json", exclude_defaults=False), indent=1, sort_keys=True) + "\n"


def read_card(model_dir: Path) -> ModelCard:
    return ModelCard.model_validate_json((model_dir / MODEL_FILE).read_text())


def read_bundle(bundle_dir: Path) -> Bundle:
    return Bundle.model_validate_json((bundle_dir / BUNDLE_FILE).read_text())


def bundles(family_dir: Path = FAMILY_DIR) -> list[tuple[ModelCard, Bundle]]:
    """Every bundle of the family, ready or not, sorted by key."""
    out = []
    for card_file in sorted(family_dir.glob(f"*/{MODEL_FILE}")):
        card = read_card(card_file.parent)
        for bundle_file in sorted(card_file.parent.glob(f"*/{BUNDLE_FILE}")):
            out.append((card, read_bundle(bundle_file.parent)))
    return out


__all__ = ["BUNDLE_FILE", "Blocks", "Bundle", "Checkpoint", "Draft", "FAMILY_DIR", "Hardware", "MODEL_FILE",
           "ModelCard", "Status", "bundles", "read_bundle", "read_card", "write_json"]
