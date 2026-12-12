"""Record fixed-route expert workloads from the upstream router, prior to weighted reduction."""

import torch

from ..checks import Review
from .producer import taps


def dispatch(args, kwargs):
    """Transformers grouped-expert API. Preserve per-token top-k pairs and coefficients."""

    def arg(i, key):
        return args[i] if len(args) > i else kwargs[key]

    h = arg(0, "hidden_states")
    ids = arg(1, "top_k_index")
    weights = arg(2, "top_k_weights")
    if ids.shape != weights.shape or ids.shape[:-1] != h.shape[:-1]:
        raise Review("unmatched routing decisions")
    if ids.dtype not in (torch.int32, torch.int64) or ids.min() < 0 or ids.max() >= 2**31:
        raise Review("invalid expert index")
    return dict(
        hidden=h.reshape(-1, h.shape[-1]),
        expert_ids=ids.reshape(-1, ids.shape[-1]).int(),
        mixing_weights=weights.reshape(-1, weights.shape[-1]).float(),
    )


def capture_routes(experts, forward):
    """Run an original checkpoint prefix with the real router exactly once."""
    with taps(experts, dispatch) as captured:
        forward()
    if not captured:
        raise Review("expert module was not called")
    return captured


def expert_step(experts, device, dtype, *, omit=False):
    """Use a separate checkpoint instance for each precision policy."""

    def invoke(x, state):
        if state:
            raise Review("fixed-route experts do not take a cache")
        a = x["hidden"].to(device=device, dtype=dtype)
        ids = x["expert_ids"].to(device=device, dtype=torch.long)
        weights = x["mixing_weights"].to(device=device, copy=True)
        if omit:
            weights[:, 0] = 0
        return {"hidden_out": experts(a, ids, weights)}

    return invoke
