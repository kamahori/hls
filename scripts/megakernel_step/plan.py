"""Plan the step-only workload inventory. Does not generate or activate HLS tasks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "tasks/megakernels"


def operations(bundle: dict) -> tuple[str, ...]:
    """Each result names an independent invocation. Bind dimensions from the source axes."""
    kind, model, axes = bundle["kind"], bundle["model"], bundle["axes"]
    op = axes.get("op")
    if kind in {"serve", "step"}:
        if bundle["blocks"]["contract"] == "openai_completions_denoising":
            return ("text_refine",)
        method = (bundle["draft"] or {}).get("method")
        if method == "lora":
            return ("adapter_decode",)
        if method:
            if method not in {"mtp", "draft", "assistant", "eagle", "eagle3", "dflash", "dspark"}:
                raise ValueError(f"unmapped draft method {method}")
            return ("propose", "verify_block")
        return ({"decode": "decode", "prefill": "prefill"}[axes["mode"]],)
    if kind == "layer":
        return ("experts" if axes["layer_type"] == "moe" else "decoder_layer",)
    if kind == "embedding":
        return ("rerank" if "pairs" in axes else "embed",)
    if kind == "chat":
        return ("speech_frame",) if op == "speechout" else ("multimodal_prefill",)
    if kind == "omni":
        return ("image_token" if model == "janus_pro_7b" else "image_refine",)
    if kind == "asr":
        if op == "decstep":
            return ("speech_decode",)
        if axes.get("chunk") or axes.get("st") or op == "frame80ms":
            return ("speech_chunk",)
        if model in {"parakeet_tdt_06b", "parakeet_rnnt_11b"}:
            return ("speech_encode", "transducer_join")
        if model in {"citrinet_1024", "omniasr_ctc_1b", "parakeet_ctc_11b", "sensevoice_small",
                     "granite_speech_nar"}:
            return ("speech_encode",)
        return ("speech_encode", "speech_decode")
    if kind == "tts":
        if op == "flowstep" or model in {"f5_tts", "maskgct"}:
            return ("speech_refine",)
        if model in {"fastpitch_hifigan", "kokoro_82m", "melotts"}:
            return ("synthesize",)
        return ("speech_frame",)
    if kind == "duplex":
        return ("duplex_chunk",)
    if kind == "codec":
        return ({"enc": "codec_encode", "dec": "codec_decode", "decframe": "codec_frame"}[op],)
    if kind == "audio":
        if model == "musicgen_small":
            return ("speech_frame",)
        if model == "se_den_sb":
            return ("speech_refine",)
        if op == "frame" or axes.get("chunk"):
            return ("audio_chunk",)
        return ("audio_forward",)
    if kind == "vision":
        return ({None: "vision_forward", "mask": "mask", "trackframe": "track_frame"}[op],)
    if kind == "generation":
        return ({"step": "denoise", "loop": "denoise", "chunk": "video_chunk"}[op],)
    if kind == "robotics":
        if model in {"openvla_7b", "pi0fast"}:
            return ("action_token",)
        return ("action_chunk" if model == "act_aloha" else "action_refine",)
    if kind == "science":
        if op == "mdstep":
            return ("energy_force",)
        if model in {"corrdiff", "mattergen"}:
            return ("denoise",)
        return ("field_forward" if op is None else "field_update",)
    if kind == "biology":
        return ({None: "sequence_forward", "forward": "sequence_forward", "unmask8": "sequence_refine",
                 "decode": "decode", "prefill": "prefill", "trunk": "structure_trunk",
                 "diffstep": "structure_refine", "denoisestep": "structure_refine"}[op],)
    if kind == "timeseries":
        return ("forecast",)
    raise ValueError(f"unmapped kind {kind!r}")


def plan(family: Path = FAMILY):
    """Fold only verified pairs. Never transfer readiness, scores or calibration."""
    sources = {}
    for path in sorted(family.glob("*/*/bundle.json")):
        b = json.loads(path.read_text())
        key = b["key"]
        if key in sources or key != f"megakernels.{path.parent.parent.name}.{path.parent.name}":
            raise ValueError(f"duplicate or inconsistent key {key}")
        sources[key] = b

    aliases = {}
    for key, b in sources.items():
        if b["kind"] != "step":
            continue
        base = f"megakernels.{b['model']}.{b['config'].removeprefix('step_')}"
        if base == key or base not in sources:
            continue  # A genuinely standalone step.
        other = sources[base]
        fields = ("model", "axes", "hardware", "draft", "weights", "weights_label")
        if (other["kind"] != "serve" or any(other[k] != b[k] for k in fields)
                or operations(other) != operations(b)):
            raise ValueError(f"conflicting step and serve sources: {key}, {base}")
        aliases[base] = key

    paired = set(aliases.values())
    for key, b in sorted(sources.items()):
        if key not in paired:
            yield key, aliases.get(key, ""), b["kind"], "+".join(operations(b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=FAMILY)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("source", "paired_step", "source_kind", "operations"))
    writer.writerows(plan(args.root))


if __name__ == "__main__":
    main()
