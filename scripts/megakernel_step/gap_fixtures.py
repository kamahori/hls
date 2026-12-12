"""Small, deterministic metadata examples for the proposed megakernel cases.

These are CPU development fixtures, not a harness or a source of evaluation seeds.
"""

from __future__ import annotations

import random
from itertools import accumulate


def packed(shape: dict) -> dict:
    prefix, query = shape["prefix"], shape["query"]
    if not prefix or len(prefix) != len(query) or min(prefix + query) < 0 or not sum(query):
        raise ValueError("invalid packed lengths")
    result = {
        "qo_indptr": list(accumulate(query, initial=0)),
        "positions": [p + i for p, q in zip(prefix, query, strict=True) for i in range(q)],
    }
    if "slots" in shape:
        slots = shape["slots"]
        if (
            len(set(slots)) != len(prefix)
            or len(slots) != len(prefix)
            or not 0 <= min(slots) <= max(slots) < len(prefix) + 2
        ):
            raise ValueError("invalid state slots")
        result["state_indices"] = slots
    return result


def pages(shape: dict, seed: int) -> dict:
    """Allocate read-only whole shared pages, private tails and two guard pages."""
    lengths = list(zip(shape["prefix"], shape["query"], strict=True))
    shared = shape.get("shared_pages", 0)
    if shared < 0 or any(shared * 16 > p for p, _ in lengths):
        raise ValueError("shared tail is writable")
    sizes = [(p + q + 15) // 16 for p, q in lengths]
    count = shared + sum(size - shared for size in sizes)
    pool = list(range(1, count + 1))
    random.Random(seed).shuffle(pool)
    private = iter(pool[shared:])
    tables = [pool[:shared] + [next(private) for _ in range(size - shared)] for size in sizes]
    slots = [
        table[t // 16] * 16 + t % 16
        for (p, q), table in zip(lengths, tables, strict=True)
        for t in range(p, p + q)
    ]
    return {
        "block_table": [table + [-1] * (max(sizes) - len(table)) for table in tables],
        "slot_mapping": slots,
        "pool_pages": count + 2,
        "guard_pages": [0, count + 1],
    }


def tree(shape: dict) -> dict:
    """Bit i denotes visibility of candidate i, including self. Prefix is implicit."""
    parents, valid = shape["parents"], shape["valid"]
    if len(valid) != shape["batch"] or min(valid) < 1 or max(valid) > len(parents):
        raise ValueError("invalid candidate counts")
    masks, positions = [], []
    for i, parent in enumerate(parents):
        if not -1 <= parent < i:
            raise ValueError("invalid parent")
        masks.append((1 << i) | (masks[parent] if parent >= 0 else 0))
        positions.append(shape["prefix_tokens"] + masks[-1].bit_count() - 1)
    if ("paths" in shape) == ("commit" in shape):
        raise ValueError("specify either paths or chain lengths")
    if "commit" in shape:
        if parents != list(range(-1, len(parents) - 1)) or min(shape["commit"]) < 0:
            raise ValueError("invalid chain")
        paths = [list(range(n)) for n in shape["commit"]]
    else:
        paths = shape["paths"]
    for path, count in zip(paths, valid, strict=True):
        last = -1
        for node in path:
            if not 0 <= node < count or parents[node] != last:
                raise ValueError("invalid accepted path")
            last = node
    # A separate scratch slot per valid node, even when two nodes have equal positions.
    slots = [list(range(i * len(parents), i * len(parents) + n)) for i, n in enumerate(valid)]
    return {
        "provisional_slots": [row + [-1] * (len(parents) - len(row)) for row in slots],
        "retained_slots": [[row[j] for j in path] for row, path in zip(slots, paths, strict=True)],
        "released_slots": [
            [slot for j, slot in enumerate(row) if j not in path]
            for row, path in zip(slots, paths, strict=True)
        ],
        "candidate_masks": [masks[:n] + [0] * (len(masks) - n) for n in valid],
        "positions": [positions[:n] + [-1] * (len(masks) - n) for n in valid],
        "accepted_nodes": paths,
        "next_positions": [shape["prefix_tokens"] + len(path) for path in paths],
    }


def routes(shape: dict, ranks: int) -> dict:
    """One global ID table, split into contiguous equal source slices."""
    rows, experts, k = shape["rows"], shape["experts"], shape["top_k"]
    if (experts, k) != (128, 8) or rows % ranks or experts % ranks:
        raise ValueError("invalid expert partition")
    ids = []
    counts = [[0] * ranks for _ in range(ranks)]
    for i in range(rows):
        match shape["routing"]:
            case "uniform":
                row = [(8 * i + j) % 128 for j in range(8)]
            case "hot" | "empty" if ranks == 4:
                if shape["routing"] == "empty":
                    row = [4 * ((i + j) % 32) + j % 2 for j in range(8)]
                elif i % 4 != 3:
                    row = [4 * ((i + j) % 32) for j in range(8)]
                else:
                    row = [(8 * i + j) % 128 for j in range(8)]
            case _:
                raise ValueError("unsupported route pattern")
        ids.append(row)
        for expert in row:
            counts[i * ranks // rows][expert % ranks] += 1
    return {"expert_ids": ids, "slot_weights": [(8 - j) / 36 for j in range(k)], "source_to_dest": counts}


def int4_probe() -> dict:
    """One exact 32-channel signed nibble example for int4_kv, with |x|max=14."""
    x = [-14, -12, -2, 0, 2, 4, 12, 14] * 4
    scale = max(map(abs, x)) / 7
    codes = [round(v / scale) & 15 for v in x]
    packed_bytes = [lo | (hi << 4) for lo, hi in zip(codes[::2], codes[1::2], strict=True)]
    return {"group": x, "scale": scale, "bytes": packed_bytes}


def metadata(case: dict, seed: int = 17) -> dict:
    """Return only the metadata that can be built without checkpoint execution."""
    shape = case["shape"]
    if case["unit"] == "verify_block":
        return tree(shape)
    if "routing" in shape:
        return routes(shape, case["ranks"])
    if "prefix" not in shape:
        return {}
    result = packed(shape)
    if "window" in shape:
        w = shape["window"]
        result["cursor_after"] = [(p + q) % w for p, q in zip(shape["prefix"], shape["query"], strict=True)]
    elif (
        case["unit"] in {"attention", "sparse_attention", "sparse_index", "cross_decode"} or "heads" in shape
    ):
        result.update(pages(shape, seed))
    if shape.get("partition") == "context":
        # Owner is indexed by logical page, independent of the shuffled physical map.
        result["page_owners"] = [
            [i % case["ranks"] if page >= 0 else -1 for i, page in enumerate(table)]
            for table in result["block_table"]
        ]
    if case["id"] == "int4_kv":
        result["packing_probe"] = int4_probe()
    return result
