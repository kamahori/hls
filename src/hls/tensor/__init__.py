"""The tensor-step contract: named tensors in, named tensors out, weights and state resident.

A tensor-step task serves one *unit of work* of a model -- a decoder layer, an MoE block, a codec
encode or decode, a denoising step, an encoder forward -- as a server the harness calls once per
step. Each call carries named input tensors (``WireTensor``: dtype, shape, base64 of the raw
little-endian bytes) plus a session id, a step index, an op name and scalar params; the reply
carries named output tensors. Weights are loaded once from the mounted snapshot, and anything a
unit carries from call to call (a KV cache, a recurrent state, a codec's streaming buffers)
stays in the server, keyed by the session: a call with ``reset`` true starts a session afresh.

- ``codec``: arrays <-> ``WireTensor`` (numpy only; bfloat16 and float8 travel as their bits).
- ``protocol``: ``TensorStepProtocol``, the wire protocol, its schema and its brief section.
- ``compare``: ``Tolerance`` and the comparison of an output tensor with the reference's, and
  ``calibrate``, which sets a tolerance from the disagreement of two reference implementations.
- ``verify``: ``TensorToleranceVerifier``, every call's outputs against a reference engine that
  replays the same sessions, and ``TensorMetric``, a domain metric over the outputs for a
  ``ReferenceRelativeVerifier``.
- ``slo``: ``CallLatencySLO``, per-call latency against a per-op budget, for
  ``SloLatencyScorer``: the score is the geometric-mean speedup per call over the baseline.
"""

from hls.tensor.codec import DTYPES, decode, encode, to_float
from hls.tensor.compare import Tolerance, calibrate, compare
from hls.tensor.protocol import TensorDecl, TensorStepProtocol
from hls.tensor.slo import CallLatencySLO
from hls.tensor.verify import TensorMetric, TensorToleranceVerifier

__all__ = ["CallLatencySLO", "DTYPES", "TensorDecl", "TensorMetric", "TensorStepProtocol", "TensorToleranceVerifier",
           "Tolerance", "calibrate", "compare", "decode", "encode", "to_float"]
