"""Common capture format for offline model adapters. All snapshots are CPU tensors."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file, save_file

from ..checks import Review
from ..resolution import bind
from ..schema import digest
from .layout import DTYPES, locations

TensorMap = dict[str, torch.Tensor]
SPLITS = ("dev", "train", "fit", "validation", "test", "sensitive", "structural")


def file_hash(path):
    with open(path, "rb") as f:
        h = sha256()
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
        return h.hexdigest()


def tensor_hash(values):
    h = sha256()
    for k, t in sorted(values.items()):
        h.update(digest([k, str(t.dtype), list(t.shape)]).encode())
        h.update(memoryview(t.detach().cpu().contiguous().view(torch.uint8).numpy()).cast("B"))
    return h.hexdigest()


def freeze(values):
    return {k: v.detach().to(device="cpu", copy=True).contiguous() for k, v in values.items()}


def checked(values, descriptors, *, gold=False):
    if values.keys() != descriptors.keys():
        raise Review(f"tensor set differs: {sorted(values.keys() ^ descriptors.keys())}")
    for k, (t, *shape) in descriptors.items():
        v = values[k]
        dtype = DTYPES[t]
        if gold and dtype.is_floating_point:
            dtype = torch.float32
        if list(v.shape) != shape or v.dtype != dtype or v.device.type != "cpu" or not v.is_contiguous():
            raise Review(f"wrong shape, dtype, device or layout for {k}: {v.shape} {v.dtype}")
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise Review(f"nonfinite {k}")


def state_shapes(spec):
    return {
        g["group"] + "." + k: [t, g["instances"], *shape]
        for g in spec["state"]
        for k, (t, *shape) in g["tensors"].items()
    }


def targets(spec, inputs):
    result = dict(spec["outputs"])
    mapping = locations(spec, inputs)
    for k, (t, count, *shape) in state_shapes(spec).items():
        paged, _, dest = mapping[k]
        result[k] = [t, count, len(dest), *shape[2 if paged else 1 :]]
    return result


@dataclass
class Session:
    split: str
    # Stable IDs of underlying documents, clips or other source records, before augmentation.
    sources: list[str]
    inputs: list[TensorMap]
    state: TensorMap
    gold: list[TensorMap]
    native: list[TensorMap]
    # Each fault supplies the affected outputs of the first call. Other values stay at gold.
    faults: dict[str, TensorMap] = field(default_factory=dict)
    masks: list[TensorMap] = field(default_factory=list)

    def validate(self, spec):
        if (
            self.split not in SPLITS
            or not self.sources
            or not all(isinstance(s, str) and s for s in self.sources)
        ):
            raise Review("missing split or source identity")
        w = spec["workload"]
        if not self.masks:
            self.masks = [{} for _ in self.inputs]
        if any(len(seq) != w["calls"] for seq in (self.inputs, self.gold, self.native, self.masks)):
            raise Review("wrong call count")
        checked(self.state, state_shapes(spec))
        for i, x in enumerate(self.inputs):
            checked(x, spec["inputs"])
            if w["context_capacity"] and self.split != "structural":
                q = torch.tensor(w["query_lengths"])
                if not torch.equal(
                    x["seq_lens"], torch.tensor(w["initial_lengths"]) + i * q
                ) or not torch.equal(x["qo_indptr"].diff(), q):
                    raise Review("unexpected primary schedule")
                if "logit_positions" in x:
                    p = x["logit_positions"].reshape(w["batch"], -1)
                    ptr = x["qo_indptr"]
                    if (
                        (p.diff() <= 0).any()
                        or (p[:, 0] < ptr[:-1]).any()
                        or not torch.equal(p[:, -1], ptr[1:] - 1)
                    ):
                        raise Review("bad selected positions")
            if "ancestor_mask" in x and not torch.equal(
                x["ancestor_mask"], torch.ones_like(x["ancestor_mask"]).tril()
            ):
                raise Review("noncausal verification chain")
            if "positions" in x and "qo_indptr" in x:
                ptr = x["qo_indptr"]
                for j, n in enumerate(x["seq_lens"].tolist()):
                    start, end = map(int, ptr[j : j + 2])
                    if (
                        n < 0
                        or end < start
                        or n + end - start > w["context_capacity"]
                        or not torch.equal(x["positions"][start:end], torch.arange(n, n + end - start))
                    ):
                        raise Review("invalid absolute positions")
            desc = targets(spec, x)
            checked(self.gold[i], desc, gold=True)
            checked(self.native[i], desc)
            for name, mask in self.masks[i].items():
                if (
                    name not in spec["outputs"]
                    or mask.dtype != torch.bool
                    or not mask.any()
                    or mask.shape != self.gold[i][name].shape[: mask.ndim]
                ):
                    raise Review("invalid valid-region mask")
            if i == 0:
                for name, values in self.faults.items():
                    if not name or not values or not values.keys() <= desc.keys() or "/" in name:
                        raise Review("invalid negative control")
                    checked(values, {k: desc[k] for k in values})


def store(root, design, bindings, provenance, session):
    """Write immutable content-addressed blobs. Return a manifest committed by its digest."""
    spec = bind(design, bindings)
    session.validate(spec)
    if not all(provenance.get(k) for k in ("producer", "weights", "graph", "runtime", "dataset")):
        raise Review("incomplete adapter provenance")
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)

    def put(values):
        if not values:
            return None
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            p = Path(tmp) / "data"
            # One map per blob. Clone aliased views before serialization.
            save_file(freeze(values), str(p))
            key = file_hash(p)
            p.replace(root / (key + ".safetensors"))
        return key

    m = dict(
        version=1,
        key=design.key,
        design=design.fingerprint,
        spec=digest(spec),
        bindings=bindings,
        provenance=provenance,
        split=session.split,
        sources=session.sources,
        state=put(session.state),
        inputs=[put(x) for x in session.inputs],
        masks=[put(x) for x in session.masks],
        gold=[put(y) for y in session.gold],
        native=[put(y) for y in session.native],
        faults={k: put(v) for k, v in session.faults.items()},
    )
    key = digest(m)
    (root / (key + ".json")).write_text(json.dumps(m, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return key


def manifest(root, key):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise Review("malformed fixture identifier")
    m = json.loads((Path(root) / (key + ".json")).read_text())
    if digest(m) != key or m["version"] != 1:
        raise Review("changed manifest")
    return m


def load(root, key, design, *, evaluation=False):
    """Evaluation never needs the native implementation or its saved predictions."""
    m = manifest(root, key)
    spec = bind(design, m["bindings"])
    if (m["key"], m["design"], m["spec"]) != (design.key, design.fingerprint, digest(spec)):
        raise Review("stale fixture contract")

    def get(h):
        if h is None:
            return {}
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise Review("malformed tensor identifier")
        p = Path(root) / (h + ".safetensors")
        if file_hash(p) != h:
            raise Review("changed tensor blob")
        return load_file(str(p))

    # Independent content checks can overlap on a remote fixture volume.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        x = list(pool.map(get, m["inputs"]))
        state = get(m["state"])
        gold = list(pool.map(get, m["gold"]))
        native = [] if evaluation else list(pool.map(get, m["native"]))
    s = Session(
        m["split"],
        m["sources"],
        x,
        state,
        gold,
        native,
        {} if evaluation else {k: get(v) for k, v in m["faults"].items()},
        [get(x) for x in m["masks"]],
    )
    if not evaluation:
        s.validate(spec)
    return s
