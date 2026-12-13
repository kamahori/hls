"""Build the review catalog and export individual offline agent design packs."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .schema import Design

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "tasks/megakernels/models"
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


def state_shapes(group):
    """Expand per-instance descriptors into the flat state map passed to build()."""
    return {
        f"{group.group}.{name}": [dtype, group.instances, *dims]
        for name, (dtype, *dims) in group.tensors.items()
    }


def model_guide(d):
    relative = Path("references") / "models" / d.model / f"{d.precision.weights}.md"
    path = V2 / relative
    if not path.is_file():
        return None
    if not d.checkpoint.pinned or d.checkpoint.revision not in path.read_text():
        raise ValueError(f"{d.key} has stale model notes")
    return relative


def brief(d, bindings=None):
    def value(x):
        if bindings is not None and isinstance(x, str) and x.startswith("$"):
            return bindings[x]
        return x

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
        + (
            "Launch at most one kernel per GPU including communication."
            if d.measurement.max_launches_per_gpu == 1
            else "All launches, including communication, count toward the time for this step."
        ),
        "",
        "## Call interface",
        "",
        "Export build from step.py. The harness passes a read-only spec dictionary and four flat "
        "maps of named device tensors. Use checkpoint tensor names for weights, including packed "
        "payloads, scales and zero points as provided by the weight inventory. "
        "At build time compile, bind addresses and prepare any permitted weight repacks. "
        "Input values, maps, state and scratch can change between calls. "
        "Read live values on device in step().",
        "",
    ]
    if guide := model_guide(d):
        lines.extend([f"Read the [checkpoint and layout notes]({guide.as_posix()}).", ""])
    if bindings is not None:
        lines.extend(
            [
                "Use the [bound spec](spec.json) for the pilot build. It supplies concrete dimensions "
                "and layer IDs. The source contract retains the original symbols. The harness must "
                "still verify the checkpoint, fixtures, numeric limits and hardware.",
                "",
            ]
        )
    if d.state:
        lines.extend(
            [
                "Each state shape below includes a leading instance axis. In bundle.json, "
                "state tensors describe one instance. Prepend the group's instances count, even for one instance. "
                "The source uses half-open layer ranges. The resolved layers array lists the ordered layer IDs. "
                "Use instances for the allocation size and index by local instance ordinal.",
                "",
            ]
        )
    if "qo_indptr" in d.inputs:
        lines.extend(
            [
                "seq_lens[b] counts valid prior tokens, excluding the new chunk. "
                "Row b owns the packed interval [qo_indptr[b], qo_indptr[b+1]). "
                "The final pointer is the live token count. Ignore padding beyond it. "
                "An inactive row has an empty interval and no writes. Padded output values are ignored. "
                "Keep lengths and block tables "
                "indexed by sequence even when packed token indices differ from row indices. "
                "Absolute positions start at seq_lens[b]. Causal attention includes the current token. "
                "With prefix length 15 and two new tokens, seq_lens is 15, positions are 15 and 16, "
                "and the second query sees 17 tokens under full causal attention.",
                "",
            ]
        )
    if "logit_positions" in d.inputs:
        lines.extend(
            [
                "logit_positions contains zero-based indices into the packed new tokens. "
                "Write logits in the supplied order, including the last valid position per sequence.",
                "",
            ]
        )
    lines.extend(
        [
            "## Tensors",
            "",
            "| Access | Name | Dtype and dimensions |",
            "|---|---|---|",
        ]
    )

    def rows(role, tensors):
        for name, shape in tensors.items():
            lines.append(f"| {role} | {name} | {', '.join(str(value(x)) for x in shape)} |")

    rows("read", d.inputs)
    rows("write", d.outputs)
    for g in d.state:
        rows(g.update, state_shapes(g))
    for g in d.state:
        lines.extend(
            [
                "",
                f"{g.group} uses {g.read} for reads and {g.write} for writes. "
                + (
                    "For logical position p in row b, use block_table[b, p // 16] * 16 + p % 16. "
                    "slot_mapping lists these destinations in packed token order. "
                    "Unused slot_mapping entries are -1. Never dereference them. "
                    "The harness reserves the final two physical pages as guards. Preserve previous entries, "
                    "unmapped storage and guards byte for byte."
                    if g.page_size
                    else "Use the supplied physical slot for each active row. The harness may reorder rows. "
                    "The final two slots are guards. Preserve every slot outside the write set."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Verification",
            "",
            f"The deployment standard uses {value(d.precision.weights)} weights and "
            f"{value(d.precision.activations)} activations. "
            f"Gold applies {', '.join(d.precision.rules)} to the supplied representation, evaluates "
            "the reference graph in FP32 with TF32 disabled, and observes declared state storage casts. "
            "The verifier compares each floating output and each changed state tensor separately. "
            "Offline screening checks per-session means, tails, worst rows and observable state updates. "
            "Discrete outputs are exact. Unchanged bytes must match. "
            "SOL credit uses median synchronized latency after correctness and launch checks.",
            "",
            "## Required bindings",
            "",
            ", ".join((d.bindings if bindings is None else []) + d.requires),
        ]
    )
    return "\n".join(lines) + "\n"


def pack(d, bindings=None):
    files = {"bundle.json": pretty(d.model_dump())}
    if bindings is not None:
        from .resolution import bind

        files["spec.json"] = pretty(bind(d, bindings))
    files["AGENT.md"] = brief(d, bindings)
    if guide := model_guide(d):
        files[guide.as_posix()] = (V2 / guide).read_text()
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


def export(designs, directory: Path, *, bindings=None):
    for d in designs:
        root = directory / d.model / d.key
        if bindings is None and (root / "spec.json").exists():
            raise ValueError(f"{root} already contains a bound spec. Choose a separate design directory.")
        for name, content in pack(d, None if bindings is None else bindings[d.key]).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
