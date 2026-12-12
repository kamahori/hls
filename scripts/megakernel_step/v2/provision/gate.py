"""Distribution-based screening of captured runs. Never promote a bundle to ranked."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import math

import torch

from ..checks import Review
from ..resolution import bind
from ..schema import digest
from .capture import checked, load, manifest, targets, tensor_hash, SPLITS
from .layout import locations, view
from .policy import required_controls


@dataclass(frozen=True)
class Policy:
    """Conservative development defaults. Thresholds belong to one resolved bucket."""

    rms_floor: float = 1e-12
    relative_floor: float = 1e-4
    mean_factor: float = 2.0
    tail_factor: float = 2.0
    max_factor: float = 2.0
    max_mean: float = 0.15
    max_tail: float = 0.4
    max_row: float = 0.8
    margin: float = 1.5

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in asdict(self).values()) or self.margin <= 1:
            raise Review("invalid screening policy")


def row_error(value, gold, floor, base=None):
    """Last axis is one logical row. New state compared to its pre-step value as well."""
    g = gold.float()
    delta = value.float() - g
    scale = g if base is None else g - base.float()
    error = torch.linalg.vector_norm(delta, dim=-1) / torch.linalg.vector_norm(scale, dim=-1).clamp_min(
        math.sqrt(scale.shape[-1]) * floor
    )
    if not torch.isfinite(error).all():
        raise Review("nonfinite error")
    return error.flatten()


def summary(rows):
    v = torch.cat(rows)
    if not v.numel():
        raise Review("no valid rows")
    # Use the maximum as a small-sample fallback. The count is included in the report.
    return dict(
        mean=v.double().mean().item(),
        p99=v.kthvalue(math.ceil(0.99 * len(v))).values.item(),
        worst=v.max().item(),
        rows=len(v),
    )


def signal_rows(spec, session, trial, policy):
    """Calculate per-instance stats, without concatenating activations across calls."""
    if len(trial) != len(session.inputs):
        raise Review("missing calls")
    rows = defaultdict(list)
    previous = {}
    for i, values in enumerate(trial):
        x = session.inputs[i]
        checked(values, targets(spec, x))
        writes = locations(spec, x)
        for k, g in session.gold[i].items():
            v = values[k]
            base = None
            if k in session.masks[i]:
                mask = session.masks[i][k]
                g, v = g[mask], v[mask]
                if g.ndim == 1:
                    g, v = g[:, None], v[:, None]
            if not g.is_floating_point():
                if not torch.equal(g, v):
                    raise Review("discrete mismatch: " + k)
                continue
            if k in writes:
                paged, src, dst = writes[k]
                if not paged:
                    if k not in previous:
                        previous[k] = session.state[k].clone()
                    base = previous[k].index_select(1, src)
                    previous[k].index_copy_(1, dst, g.to(previous[k].dtype))
                pairs = enumerate(zip(v, g, strict=True))
            else:
                if k == "hidden_out" and "residual" in x:
                    base = x["residual"].float() + x["hidden"].float()
                    if k in session.masks[i]:
                        base = base[session.masks[i][k]]
                pairs = [(None, (v, g))]
            for j, (a, b) in pairs:
                if not b.numel():
                    continue
                tag = k if j is None else f"{k}[{j}]"
                rows[tag].append(row_error(a, b, policy.rms_floor))
                if base is not None:
                    old = base if j is None else base[j]
                    rows[tag + "/update"].append(row_error(a, b, policy.rms_floor, old))
                if k.endswith("logits") and b.shape[-1] > 1:
                    p = b.float().log_softmax(-1)
                    kl = (p.exp() * (p - a.float().log_softmax(-1))).sum(-1).clamp_min(0)
                    if not torch.isfinite(kl).all():
                        raise Review("nonfinite KL")
                    rows[tag + "/kl"].append(kl.flatten())
    return rows


def metrics(spec, session, trial, policy):
    return {k: summary(v) for k, v in signal_rows(spec, session, trial, policy).items()}


def fit(samples, policy):
    """Fit on calibration sessions only. Pool at session granularity to match replay."""
    if len(samples) < 2 or any(s.keys() != samples[0].keys() for s in samples):
        raise Review("incomplete calibration population")
    bounds = {}
    holds = []
    for name in samples[0]:
        limits = {}
        for metric, factor, cap in (
            ("mean", policy.mean_factor, policy.max_mean),
            ("p99", policy.tail_factor, policy.max_tail),
            ("worst", policy.max_factor, policy.max_row),
        ):
            floor = policy.relative_floor
            if name.endswith("/kl"):
                floor, factor = 1e-6, factor**2
            limit = max(floor, factor * max(s[name][metric] for s in samples))
            if not math.isfinite(limit) or limit > cap:
                holds.append(f"ceiling {name}/{metric}")
            limits[metric] = limit
        bounds[name] = limits
    return bounds, holds


def ratio(stats, bounds):
    if stats.keys() != bounds.keys():
        raise Review("incomplete numerical report")
    return max((stats[k][m] / v for k, limits in bounds.items() for m, v in limits.items()), default=0.0)


def coverage(spec, session, bounds, policy):
    """Run negative controls through the same gate as a candidate. Use rounded gold
    elsewhere so an unrelated failure cannot certify a perturbation."""
    out = {}
    base = [
        {k: g.to(n[k].dtype) for k, g in target.items()}
        for n, target in zip(session.native, session.gold, strict=True)
    ]
    original = metrics(spec, session, base, policy)
    if ratio(original, bounds) > 1:
        raise Review("rounded reference rejected")

    def check(name, changes):
        trial = [a | b for a, b in zip(base, changes, strict=True)]
        # A discrete mismatch is a categorical detection, never a shape/dtype error.
        for i, change in enumerate(changes):
            for k, v in change.items():
                if not v.is_floating_point():
                    g = session.gold[i][k]
                    mask = session.masks[i].get(k)
                    if not torch.equal(g if mask is None else g[mask], v if mask is None else v[mask]):
                        out[name] = dict(margin=None, detected=True)
                        return
        score = ratio(metrics(spec, session, trial, policy), bounds)
        out[name] = dict(margin=score, detected=score >= policy.margin)

    for k in spec["outputs"]:
        check("zero/" + k, [{k: torch.zeros_like(t[k])} for t in base])
    if "hidden_out" in spec["outputs"]:
        check(
            "identity/hidden_out",
            [
                {"hidden_out": (x["residual"] + x["hidden"]) if "residual" in x else x["hidden"]}
                for x in session.inputs
            ],
        )
    for name, change in session.faults.items():
        check(name, [change] + [{}] * (len(base) - 1))
    # A missing final write must also be detectable when the rest is perfect.
    for k in session.state:
        paged, _, dst = locations(spec, session.inputs[-1])[k]
        prior = view(session.state[k], paged)
        if not paged:
            prior = prior.clone()
            for i, x in enumerate(session.inputs[:-1]):
                prior.index_copy_(1, locations(spec, x)[k][2], base[i][k])
        last = base[-1][k].clone()
        if len(dst):
            last[:, -1] = prior[:, dst[-1]]
        check("stale/" + k, [{}] * (len(base) - 1) + [{k: last}])
    return out


def calibrate(d, root, ids, policy=Policy()):
    """No submitted outputs enter this function. Do not retry on test data."""
    if not ids or len(ids) != len(set(ids)):
        raise Review("missing or repeated sessions")
    entries = {h: manifest(root, h) for h in ids}
    first = entries[ids[0]]
    spec = bind(d, first["bindings"])
    splits = defaultdict(list)
    sources = {}
    fingerprints = set()
    for key, m in entries.items():
        if m["split"] not in SPLITS:
            raise Review("unknown split")
        if (
            m["provenance"] != first["provenance"]
            or m["spec"] != digest(spec)
            or m["design"] != d.fingerprint
            or m["key"] != d.key
        ):
            raise Review("mixed contracts or producers")
        split = m["split"]
        for src in m["sources"]:
            if sources.setdefault(src, split) != split:
                raise Review("source leakage across splits")
        signature = digest([m["inputs"], m["state"]])
        if signature in fingerprints:
            raise Review("duplicate fixture")
        fingerprints.add(signature)
        splits[split].append(key)
    if (
        len(splits["validation"]) < 2
        or len(splits["dev"]) != 1
        or len(splits["test"]) != d.workload.test_sessions
    ):
        raise Review("incomplete disjoint evaluation")

    # For stateless graphs reject copied inputs even if the source labels changed.
    def read(key):
        session = load(root, key, d)
        if not spec["state"] and session.split != "structural":
            signature = tensor_hash(
                {f"{i}/{k}": v for i, x in enumerate(session.inputs) for k, v in x.items()}
            )
            if signature in fingerprints:
                raise Review("duplicate input")
            fingerprints.add(signature)
        return session

    fitted = []
    for h in splits["fit"]:
        s = read(h)
        fitted.append(metrics(spec, s, s.native, policy))
        del s
    bounds, holds = fit(fitted, policy)
    controls = {}
    witnesses = {}
    positives = {}
    required = set(required_controls(spec))
    for h in splits["validation"] + splits["sensitive"] + splits["structural"]:
        s = read(h)
        positives[h] = ratio(metrics(spec, s, s.native, policy), bounds)
        if positives[h] > 1:
            holds.append("trusted implementation rejected " + h)
        if s.split != "structural":
            controls[h] = coverage(spec, s, bounds, policy)
            for name, record in controls[h].items():
                if record["detected"]:
                    previous = witnesses.get(name)
                    if previous is None or (record["margin"] or math.inf) > (
                        controls[previous][name]["margin"] or math.inf
                    ):
                        witnesses[name] = h
        del s
    # The limits have been frozen. Held-out replays can veto a pack, never relax a limit.
    for h in splits["dev"] + splits.get("train", []) + splits["test"]:
        s = read(h)
        positives[h] = ratio(metrics(spec, s, s.native, policy), bounds)
        if positives[h] > 1:
            holds.append("trusted implementation rejected " + h)
        del s
    holds.extend("undetected " + k for k in sorted(required - witnesses.keys()))
    return dict(
        version="pooled.v1",
        key=d.key,
        design=d.fingerprint,
        spec=digest(spec),
        provenance=first["provenance"],
        splits=dict(splits),
        policy=asdict(policy),
        bounds=bounds,
        observations=fitted,
        held_out_ratios=positives,
        controls=controls,
        witnesses=witnesses,
        holds=holds,
        status="review" if holds else "screened",
        eligible_for_ranking=False,
    )


def audit(d, root, decision):
    """Rebuild the decision, verify all artifacts and replay held-out native results."""
    splits = decision["splits"]
    ids = [h for group in splits.values() for h in group]
    policy = Policy(**decision["policy"])
    rebuilt = calibrate(d, root, ids, policy)
    if digest(rebuilt) != digest(decision):
        raise Review("decision did not reproduce")
    return decision


def evaluate(d, root, decision, commitment, key, trial):
    """Numerical half of verification after a trusted runner checks physical writes."""
    if (
        digest(decision) != commitment
        or decision["status"] != "screened"
        or d.fingerprint != decision["design"]
        or d.key != decision["key"]
    ):
        raise Review("missing trusted gate")
    if key not in [
        h for split in ("test", "structural", "sensitive", "validation") for h in decision["splits"][split]
    ]:
        raise Review("uncommitted evaluation fixture")
    spec = bind(d, manifest(root, key)["bindings"])
    s = load(root, key, d, evaluation=True)
    if digest(spec) != decision["spec"]:
        raise Review("wrong bucket")
    try:
        stats = metrics(spec, s, trial, Policy(**decision["policy"]))
    except Review:
        return False
    return ratio(stats, decision["bounds"]) <= 1
