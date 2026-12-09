"""The input shapes a megakernel model is served under, one task directory each.

A shape fixes what the server sees at once, and so the regime its kernel must be built for. The
KV-length axis is not a shape: every shape serves all of the model's strata, equally weighted,
because a decode server meets every length in production and one kernel has to serve them all.

- ``decode_b1``: one request at a time. The regime megakernels were invented for: at batch 1 a
  decode step is a stream of the weights, and a stack of hundreds of small kernels loses most of
  the step to launch gaps and pipeline drains.
- ``decode_b8``: eight requests in flight, ragged (each from any stratum, refilled as soon as one
  finishes). Small-batch continuous batching: the step still streams the weights once, now
  against eight queries, and attention runs over eight caches of different lengths in the same
  launch.
- ``decode_b32``: thirty-two in flight. Where the weight stream stops dominating for small dense
  models and a MoE step touches most of its experts; the megakernel must schedule real GEMMs.

The TPOT budget scales with the batch (``tpot_scale``), since a batched step does more work; the
score is relative to vLLM at the same concurrency either way.
"""

from __future__ import annotations

from tasks.megakernels.common.builder import MegakernelShape

SHAPES: dict[str, MegakernelShape] = {s.key: s for s in (
    MegakernelShape(key="decode_b1", lanes=1),
    MegakernelShape(key="decode_b8", lanes=8, tpot_scale=1.5, test_per_stratum=128, dev_per_stratum=32),
    MegakernelShape(key="decode_b32", lanes=32, tpot_scale=2.5, test_per_stratum=256, dev_per_stratum=64,
                    output_cap=256),
)}

__all__ = ["SHAPES"]
