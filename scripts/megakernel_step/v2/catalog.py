"""Build the review catalog and export individual offline agent design packs."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from ..plan import ROOT
from .schema import Design

DOCS = ROOT / "docs"
V2 = DOCS / "megakernel-v2"
EXAMPLE = "qwen3_8b.bf16_b8_s2k.decode"


def pretty(value):
    return json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def model_file(cases):
    """Factor out only identical top-level keys, no recursive merge or implicit defaults."""
    records = {d.key: d.model_dump() for d in cases}
    first = next(iter(records.values()))
    shared = {
        k: v
        for k, v in first.items()
        if k not in {"sources", "unit"} and all(r[k] == v for r in records.values())
    }

    # Keep one field per line so changes in a tensor map have local diffs.
    def fields(record, indent):
        return ",\n".join(" " * indent + json.dumps(k) + ": " + compact(v) for k, v in record.items())

    items = []
    for key, record in records.items():
        local = {k: v for k, v in record.items() if k not in shared}
        items.append("    " + json.dumps(key) + ": {\n" + fields(local, 6) + "\n    }")
    return (
        '{\n  "shared": {\n' + fields(shared, 4) + '\n  },\n  "cases": {\n' + ",\n".join(items) + "\n  }\n}\n"
    )


def expand(text):
    catalog = json.loads(text)
    for key, local in catalog["cases"].items():
        if catalog["shared"].keys() & local.keys():
            raise ValueError(f"duplicate field in {key}")
        d = Design.model_validate(catalog["shared"] | local)
        if key != d.key:
            raise ValueError("case key mismatch")
        yield d


def generated(designs):
    models = defaultdict(list)
    by_key = {}
    for d in designs:
        if d.key in by_key:
            raise ValueError(f"duplicate {d.key}")
        by_key[d.key] = d
        models[d.model].append(d)
    yield DOCS / "megakernel-bundle-example.json", pretty(by_key[EXAMPLE].model_dump())
    yield V2 / "design.schema.json", pretty(Design.model_json_schema())
    for model, cases in models.items():
        yield V2 / "catalog" / (model + ".json"), model_file(cases)


def refresh(designs, write=False):
    stale = []
    tracked = set()
    for path, text in generated(designs):
        tracked.add(path)
        if not path.exists() or path.read_bytes() != text.encode():
            if write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(text.encode())
            else:
                stale.append(path)
    stale.extend(set((V2 / "catalog").glob("*.json")) - tracked)
    if stale:
        raise ValueError("stale catalog files " + ", ".join(map(str, stale)))


def boundary(unit):
    source = (DOCS / "megakernel-bundles-v2.md").read_text()
    section = source.split("## Operation catalog")[1].split("## State is part")[0]
    for line in section.splitlines():
        if line.startswith("| ") and f"`{unit}`" in line.split("|")[1]:
            return ". ".join(field.strip().rstrip(".") for field in line.split("|")[2:4]) + "."
    raise ValueError(f"missing operation definition for {unit}")


def brief(d):
    lines = [
        f"# {d.key}",
        "",
        "This is a V2 design. Only resolved and validated fixtures can be measured.",
        "",
        boundary(d.unit),
        "",
        f"Implement one {d.unit} on {d.hardware.count} x {d.hardware.kind}. "
        "Expose build(spec, weights, inputs, outputs, state) returning step(). "
        "Python can bind compiled code. Use stable device addresses. "
        "Read weights and inputs only. Write all outputs and the permitted state rows.",
        "",
        f"Read the [contract](bundle.json) and [hardware notes]({d.agent['hardware']}).",
        "",
        f"Run {d.workload.calls} individually timed calls per session. "
        f"Use {d.workload.selection} for output selection. "
        f"The per-rank workspace limit is {d.measurement.workspace_cap_bytes} bytes. "
        "Launch at most one kernel per GPU including communication.",
        "",
        "## Tensors",
        "",
        "| Access | Name | Dtype and dimensions |",
        "|---|---|---|",
    ]

    def rows(role, tensors):
        for name, shape in tensors.items():
            lines.append(f"| {role} | {name} | {', '.join(map(str, shape))} |")

    rows("read", d.inputs)
    rows("write", d.outputs)
    for g in d.state:
        rows(g.update, {g.group + "." + k: v for k, v in g.tensors.items()})
    for g in d.state:
        lines.extend(
            [
                "",
                f"{g.group} uses {g.read} for reads and {g.write} for writes. "
                + (
                    "Map logical position p through the block table at p // 16, then add offset p % 16 to 16 times the page ID."
                    if g.page_size
                    else "Use physical slots selected by the harness. Preserve all other slots."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Verification",
            "",
            f"Use {d.precision.weights} weights and {d.precision.activations} activations. "
            f"The reference applies {', '.join(d.precision.rules)} before FP32 comparison. "
            "Check each floating output and each changed state tensor against independently calibrated call, "
            "mean and row limits. Discrete outputs are exact. Unchanged bytes must match. "
            "SOL credit uses median synchronized latency after correctness and launch checks.",
            "",
            "## Required bindings",
            "",
            ", ".join(d.bindings + d.requires),
        ]
    )
    return "\n".join(lines) + "\n"


def pack(d):
    files = {"AGENT.md": brief(d), "bundle.json": pretty(d.model_dump())}
    base = V2 / d.agent["hardware"]
    for path in sorted(base.parent.rglob("*")):
        if path.is_file() and path.suffix == ".md":
            files[path.relative_to(V2).as_posix()] = path.read_text()
    if d.agent["hardware"] not in files:
        raise ValueError("missing hardware notes")
    files["assets.json"] = pretty(
        {name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()}
    )
    return files


def export(designs, directory: Path):
    for d in designs:
        root = directory / d.model / d.key
        for name, content in pack(d).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
