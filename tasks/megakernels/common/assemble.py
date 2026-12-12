"""``load``: the one entry point every megakernel task module calls.

A task module is the same lines in every bundle::

    from tasks.megakernels.common.assemble import load
    TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET = load(__file__)

``load`` reads the bundle beside the module and its model card one directory up, and hands
both to the bundle's kind. A kind assembles a task from the bundle's blocks (``blocks.py``); the
kinds that have no assembler yet (``layer`` and the non-LLM domains) only have bundles, whose
``status`` says what they wait for, and no task module.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

from tasks.megakernels.common import (asr, asr_toolkit, chat, chat_remote, codec, denoising, duplex, embed,  # noqa: F401 (units, blocks)
                                      layer, serve, spec, step, tensor_step, tts, vision)
from tasks.megakernels.common.manifest import Bundle, ModelCard, read_bundle, read_card

#: Kind -> assembler. A kind missing here has bundles but no task modules yet.
KINDS: dict[str, Callable[[ModelCard, Bundle], SimpleNamespace]] = {
    "serve": serve.assemble,
    # one model step over harness-owned tensors (step.py, hls.step)
    "step": step.assemble,
    "asr": asr.assemble,
    "chat": chat.assemble,
    # tensor-step kinds (tensor_step.py; the units in codec.py, layer.py, vision.py)
    "codec": tensor_step.assemble,
    "layer": tensor_step.assemble,
    "vision": tensor_step.assemble,
    "tts": tts.assemble,
    "duplex": duplex.assemble,
    "embedding": embed.assemble,
}


def build(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    if not bundle.status.ready:
        raise ValueError(f"{bundle.key} is pending: " + "; ".join(bundle.status.waiting_for))
    try:
        assembler = KINDS[bundle.kind]
    except KeyError:
        raise ValueError(f"{bundle.key}: no assembler for kind {bundle.kind!r}") from None
    return assembler(card, bundle)


def load(task_file: str | Path) -> tuple:
    """TASK, ARTIFACT, IMAGES, CONTRACT and LAUNCH_BUDGET of the bundle holding *task_file*."""
    bundle_dir = Path(task_file).resolve().parent
    built = build(read_card(bundle_dir.parent), read_bundle(bundle_dir))
    return built.TASK, built.ARTIFACT, built.IMAGES, built.CONTRACT, built.LAUNCH_BUDGET


__all__ = ["KINDS", "build", "load"]
