"""Check and export design-only cases that supplement the megakernel migration."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from scripts.megakernel_step.gap_fixtures import metadata
from scripts.megakernel_step.plan import FAMILY, ROOT

CASES = Path(__file__).with_name("gaps")
CONTRACT = {"inputs", "outputs", "state", "oracle", "cost"}
UNITS = {
    "attention": {"attention", "sparse_index", "sparse_attention"},
    "cache": {"attention"},
    "state": {"prefill", "decoder_layer", "cross_decode"},
    "speculation": {"propose", "verify_block"},
    "precision": {"gated_mlp", "experts"},
    "parallel": {"experts", "routed_moe", "decoder_layer", "adapter_projection"},
    "generation": {"denoise", "video_chunk", "latent_decode"},
    "modalities": {
        "multimodal_prefill",
        "speech_frame",
        "codec_frame",
        "duplex_chunk",
        "action_refine",
        "field_forward",
        "field_update",
        "energy_force",
        "sequence_forward",
        "forecast",
        "vision_forward",
    },
}


def validate(case: dict, family: str) -> None:
    if not re.fullmatch("[a-z][a-z0-9_]*", case["id"]) or case["unit"] not in UNITS[family]:
        raise ValueError("invalid id or operation")
    if case["priority"] not in {"P0", "P1", "P2"} or case["relation"] not in {"extension", "refinement"}:
        raise ValueError("unknown priority or relation")
    if not case["computation"].strip() or not case["reject"].strip():
        raise ValueError("missing computation or negative control")
    shape, ranks = case["shape"], case["ranks"]
    if not shape or ranks not in {1, 2, 4, 8} or (ranks > 1) != ("partition" in shape):
        raise ValueError("missing shape or partition")
    if ("prefix" in shape) != ("query" in shape):
        raise ValueError("incomplete packed lengths")
    if "heads" in shape:
        h, kv, dim = shape["heads"]
        if min(h, kv, dim) <= 0 or h % kv:
            raise ValueError("invalid head geometry")
    if ranks > 1:
        match shape["partition"]:
            case "tensor":
                if any(n % ranks for n in [*shape["heads"][:2], shape["intermediate"]]):
                    raise ValueError("invalid tensor sharding")
            case "expert":
                if "routing" not in shape:
                    raise ValueError("missing routing")
            case "context":
                if "prefix" not in shape:
                    raise ValueError("missing context")
            case _:
                raise ValueError("unknown partition")
    if family == "cache" and (shape["format"] not in {"e4m3fn", "int8", "int4"} or not shape["scaling"]):
        raise ValueError("missing cache precision")
    if family == "precision" and not (shape["weights"] and shape["activations"]):
        raise ValueError("missing operand precision")
    metadata(case)


def bind(case: dict, migration: dict) -> dict:
    """Retain the source for lineage, never inherit its score or eligibility."""
    source = case["base"]
    variant = aux = None
    if source is None:
        if case["relation"] != "extension" or case.get("model") != "nllb_600m":
            raise ValueError("missing source")
        model = case["model"]
    else:
        if source not in migration:
            raise ValueError(f"unknown source {source}")
        if case["relation"] == "refinement" and case["unit"] not in migration[source]:
            raise ValueError("refinement changes operation")
        _, model, config = source.split(".")
        bundle = json.loads((FAMILY / model / config / "bundle.json").read_text())
        if bundle["key"] != source or bundle["model"] != model:
            raise ValueError("source binding mismatch")
        variant = bundle["weights"]
        if case["unit"] == "propose" and bundle["draft"]:
            aux = bundle["draft"]
    card = json.loads((FAMILY / model / "model.json").read_text())
    target = variant or card["checkpoint"]
    artifacts = [target]
    if aux and aux["method"] != "mtp":
        artifacts.append(aux["checkpoint"])
    for artifact in artifacts:
        if (
            not artifact
            or not artifact.get("repo")
            or not re.fullmatch("[0-9a-f]{40}", artifact.get("revision") or "")
        ):
            raise ValueError(f"missing or unpinned checkpoint for {model}")
    if case["unit"] == "propose" and case["relation"] == "refinement" and aux is None:
        raise ValueError("missing draft binding")
    return {"model": model, "checkpoint": target, "draft": aux}


def designs(directory: Path = CASES):
    with (ROOT / "docs/megakernel-migration.csv").open(newline="") as stream:
        migration = {r["source"]: r["operations"].split("+") for r in csv.DictReader(stream)}
    files = {path.stem: path for path in directory.glob("*.json")}
    if files.keys() != UNITS.keys():
        raise ValueError("unexpected set of task families")
    seen = set()
    for family, path in sorted(files.items()):
        common = json.loads(path.read_text())
        cases = common.pop("cases")
        if not cases or common.keys() != CONTRACT or not all(v.strip() for v in common.values()):
            raise ValueError(f"incomplete contract in {family}")
        for case in cases:
            key = case["id"]
            if key in seen:
                raise ValueError(f"duplicate id {key}")
            seen.add(key)
            try:
                validate(case, family)
                binding = bind(case, migration)
            except (KeyError, ValueError) as err:
                raise ValueError(f"{key}: {err}") from err
            yield {
                **case,
                **binding,
                "family": family,
                "contract": common,
                "status": "design",
                "schema": "megakernel_gap.v1",
                "score_status": "unranked",
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--case", help="print one design including available development metadata")
    output.add_argument("--jsonl", action="store_true", help="emit all designs, one per line")
    args = parser.parse_args()
    records = {record["id"]: record for record in designs()}
    if args.case:
        if args.case not in records:
            parser.error(f"unknown case {args.case}")
        case = records[args.case]
        print(json.dumps({**case, "example": metadata(case)}, indent=2))
    elif args.jsonl:
        for record in records.values():
            print(json.dumps(record, sort_keys=True))
    else:
        print(f"{len(records)} design cases, all unranked")
        for field in ("family", "priority", "relation"):
            print(field, dict(sorted(Counter(r[field] for r in records.values()).items())))


if __name__ == "__main__":
    main()
