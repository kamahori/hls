"""Join the audited inventory with capture diagnostics without exposing raw fixture values."""

from collections import Counter
import csv
import json

from ..checks import Review
from ..schema import digest
from .policy import plan


def describe(inputs):
    """Show scale and sparsity of each *actual* input, including metadata and padding."""
    import torch

    stats = {}
    for x in inputs:
        for k, t in x.items():
            if not t.numel():
                continue
            v = stats.setdefault(
                k, dict(count=0, zeros=0, total=0.0, ss=0.0, min=float("inf"), max=float("-inf"))
            )
            for chunk in t.flatten().split(1 << 20):
                f = chunk.double()
                v["count"] += f.numel()
                v["zeros"] += int(f.numel() - f.count_nonzero().item())
                v["total"] += f.sum().item()
                v["ss"] += float(torch.linalg.vector_norm(f).item()) ** 2
                v["min"] = min(v["min"], float(f.min()))
                v["max"] = max(v["max"], float(f.max()))
    for v in stats.values():
        v["mean"] = v.pop("total") / v["count"]
        power = v.pop("ss") / v["count"]
        v["rms"] = power**0.5
        v["std"] = max(0.0, power - v["mean"] ** 2) ** 0.5
        v["zero_fraction"] = v.pop("zeros") / v["count"]
    return stats


def initial_rows(spec, first, state):
    """Stream live logical history only. Omit unused pages, future writes and guard slots."""
    import torch

    from .layout import view

    for g in spec["state"]:
        paged = g["layout"] == "NHD"
        table = first[g["read"]].long()
        if paged:
            rows = []
            starts = first.get(g["group"] + ".window_start", torch.zeros_like(first["seq_lens"]))
            for page, start, end in zip(table, starts, first["seq_lens"], strict=True):
                pos = torch.arange(int(start), int(end))
                rows.append(page[pos // 16] * 16 + pos % 16)
            ids = torch.cat(rows)
        else:
            ids = table
        for name in g["tensors"]:
            key = g["group"] + "." + name
            for i, t in enumerate(view(state[key], paged)):
                for chunk in ids.split(4096):
                    if chunk.numel():
                        yield {f"initial/{key}[{i}]": t.index_select(0, chunk)}


def inventory(root, cases, hub):
    """Require a full audit. This summary cannot authorize a gate."""
    from safetensors.torch import load_file

    from ..resolution import bind
    from .capture import file_hash, manifest

    audit = json.loads((root / "audit-report.json").read_text())
    rows = []
    for d in cases.values():
        p = plan(d, hub)
        a = audit[d.key]
        bank = root / d.key
        row = dict(
            key=d.key,
            operation=d.unit,
            family=d.family,
            adapter=p["adapter"],
            status=a["status"],
            sessions=0,
            issues=a.get("reason", ""),
            prerequisites=" ".join(p["prerequisites"]),
        )
        if "commitment" in a:
            gate = json.loads((bank / "gate.json").read_text())
            if digest(gate) != a["commitment"] or gate["design"] != d.fingerprint:
                raise Review("audit and gate disagree")
            ids = [h for values in gate["splits"].values() for h in values]
            if sorted(json.loads((bank / "index.json").read_text())) != sorted(ids):
                raise Review("audit and index disagree")
            row["sessions"] = len(ids)
            row["issues"] = " | ".join(
                sorted(
                    set(
                        " ".join(v.split()[:2])
                        if v.startswith("undetected ")
                        else "ceiling"
                        if v.startswith("ceiling ")
                        else "native replay"
                        for v in gate["holds"]
                    )
                )
            )

            def read(blob):
                path = bank / (blob + ".safetensors")
                if file_hash(path) != blob:
                    raise Review("corrupt input")
                return load_file(str(path))

            def calibration_inputs():
                for h in gate["splits"]["fit"]:
                    m = manifest(bank, h)
                    for i, blob in enumerate(m["inputs"]):
                        x = read(blob)
                        yield x
                        if i == 0 and m["state"]:
                            yield from initial_rows(bind(d, m["bindings"]), x, read(m["state"]))

            (bank / "input-stats.json").write_text(
                json.dumps(describe(calibration_inputs()), sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
        rows.append(row)
    with (root / "inventory.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(r["status"] for r in rows))
