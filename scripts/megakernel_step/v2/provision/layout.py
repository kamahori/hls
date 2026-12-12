"""Translate real logical captures into a reproducible physical ABI."""

import numpy as np
import torch

from ..checks import Review, page_writes, slot_writes

DTYPES = dict(
    bf16=torch.bfloat16,
    f16=torch.float16,
    f32=torch.float32,
    i32=torch.int32,
    i64=torch.int64,
    bool=torch.bool,
    u8=torch.uint8,
)


def allocate(spec, seed):
    """Primary schedule. One table per bank, held fixed over the session."""
    w = spec["workload"]
    b = w["batch"]
    rng = torch.Generator().manual_seed(seed)
    maps, state = {}, {}
    for group in spec["state"]:
        read, write = group["read"], group["write"]
        if group["layout"] == "NHD":
            maps[read] = torch.randperm(group["pool_pages"] - 2, generator=rng, dtype=torch.int32).view(b, -1)
            if group["window"]:
                maps[group["group"] + ".window_start"] = torch.zeros(b, dtype=torch.int32)
        else:
            ids = torch.randperm(b if read == write else 2 * b, generator=rng, dtype=torch.int32)
            maps[read] = ids[:b]
            if read != write:
                maps[write] = ids[b:]
        for name, (t, *shape) in group["tensors"].items():
            dt = DTYPES[t]
            state[group["group"] + "." + name] = torch.full(
                (group["instances"], *shape), 0.03125 if dt.is_floating_point else 1, dtype=dt
            )
    calls = []
    for i in range(w["calls"]):
        x = {name: t.clone() for name, t in maps.items()}
        if w["context_capacity"]:
            q = torch.tensor(w["query_lengths"], dtype=torch.int32)
            n = torch.tensor(w["initial_lengths"], dtype=torch.int32) + q * i
            ptr = torch.cat([q.new_zeros(1), q.cumsum(0, dtype=torch.int32)])
            pos = torch.cat([torch.arange(int(a), int(a + c)) for a, c in zip(n, q, strict=True)])
            x.update(positions=pos, seq_lens=n, qo_indptr=ptr)
            owners = torch.repeat_interleave(torch.arange(b), q)
            for g in spec["state"]:
                if g["layout"] == "NHD":
                    x[g["write"]] = x[g["read"]][owners, pos // 16].long() * 16 + pos % 16
                    if g["window"]:
                        x[g["group"] + ".window_start"] = (n - g["window"]).clamp_min(0)
            if "logit_positions" in spec["inputs"]:
                count = spec["inputs"]["logit_positions"][1] // b
                x["logit_positions"] = torch.cat(
                    [
                        torch.cat(
                            [
                                torch.randperm(int(k) - 1, generator=rng)[: count - 1].sort().values,
                                torch.tensor([int(k) - 1]),
                            ]
                        )
                        + offset
                        for k, offset in zip(q, ptr[:-1], strict=True)
                    ]
                )
            if "ancestor_mask" in spec["inputs"]:
                x["ancestor_mask"] = torch.ones(spec["inputs"]["ancestor_mask"][1:], dtype=torch.bool).tril()
        calls.append(x)
    return state, calls


def locations(spec, inputs):
    """Derive writable logical rows from trusted tables. Keep slot forks distinct."""
    b = spec["workload"]["batch"]
    active = np.ones(b, dtype=bool)
    ix = {}
    if "qo_indptr" in inputs:
        ptr = inputs["qo_indptr"].cpu().numpy()
        active = np.diff(ptr) > 0
        if ptr[0] or np.any(np.diff(ptr) < 0) or ptr[-1] > inputs["positions"].numel():
            raise Review("invalid packed rows")
    for g in spec["state"]:
        read, write = inputs[g["read"]].cpu().numpy(), inputs[g["write"]].cpu().numpy()
        paged = g["layout"] == "NHD"
        if paged:
            ids = page_writes(
                read,
                write,
                inputs["seq_lens"].cpu().numpy(),
                ptr,
                inputs["positions"].cpu().numpy(),
                pages=g["pool_pages"],
            )
            old = ids
        else:
            ids = slot_writes(
                read,
                active,
                slots=next(iter(g["tensors"].values()))[1],
                destination=write if g["read"] != g["write"] else None,
            )
            old = read[active]
        for k in g["tensors"]:
            ix[g["group"] + "." + k] = (paged, torch.as_tensor(old).long(), torch.as_tensor(ids).long())
    return ix


def view(value, paged):
    return value.flatten(1, 2) if paged else value


def install_prefix(spec, x, state, logical):
    """Scatter [instances, total_prior_tokens or batch, ...] into shuffled banks."""
    for g in spec["state"]:
        paged = g["layout"] == "NHD"
        dst = x[g["read"]].long()
        if paged:
            slots = []
            for row, n in zip(dst, x["seq_lens"], strict=True):
                pos = torch.arange(int(n))
                slots.append(row[pos // 16] * 16 + pos % 16)
            dst = torch.cat(slots)
        for k in g["tensors"]:
            name = g["group"] + "." + k
            if len(dst):
                view(state[name], paged).index_copy_(1, dst, logical[name].cpu())


def extract(spec, x, before, after):
    """Check all protected bytes and return only the writes, in logical order."""
    if set(before) != set(after):
        raise Review("state tensor set changed")
    result = {}
    for k, (paged, _, dest) in locations(spec, x).items():
        a, b = before[k], after[k]
        if a.shape != b.shape or a.dtype != b.dtype or not b.is_contiguous():
            raise Review("malformed state: " + k)
        expected = a.clone()
        rows = view(b, paged).index_select(1, dest.to(b.device))
        view(expected, paged).index_copy_(1, dest.to(a.device), rows.to(a.device))
        if not torch.equal(expected.view(torch.uint8), b.to(a.device).view(torch.uint8)):
            raise Review("unauthorized mutation: " + k)
        result[k] = rows.cpu()
    return result


def permute(spec, calls, state):
    """Mirror non-guard storage and every physical pointer, leaving logical rows intact."""
    schedule = [dict(x) for x in calls]
    remapped = {}
    for g in spec["state"]:
        names = [g["group"] + "." + k for k in g["tensors"]]
        count = state[names[0]].shape[1] - 2
        for name in names:
            v = state[name]
            remapped[name] = torch.cat([v[:, :count].flip(1), v[:, count:]], dim=1)
        for x in schedule:
            for field in {g["read"], g["write"]}:
                v = x[field]
                if g["layout"] == "NHD" and field == g["write"]:
                    new = (count - 1 - v // 16) * 16 + v % 16
                else:
                    new = count - 1 - v
                x[field] = torch.where(v < 0, v, new)
    return schedule, remapped
