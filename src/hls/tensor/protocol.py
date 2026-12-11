"""``TensorStepProtocol``: the wire of a tensor-step server.

One POST per call, JSON both ways::

    request  {"session": "<id>", "step": 3, "op": "forward", "reset": false,
              "params": {"<name>": <scalar>, ...},
              "inputs": {"<name>": {"dtype": "bfloat16", "shape": [8, 4096], "data": "<base64>"}, ...}}
    response {"outputs": {"<name>": {"dtype": "...", "shape": [...], "data": "<base64>"}, ...}}

``data`` is base64 of the tensor's elements as little-endian bytes in C order (bfloat16 and
float8 as their bits). ``session`` names a stream of calls whose state (a KV cache, a recurrent
state, a codec's buffers) the server keeps between them; ``step`` counts the session's calls from
0, and ``reset`` is true on its first call, when any state under that id is dropped. A stateless
unit ignores all three. ``op`` names what the call does when a unit has several (``prefill`` and
``decode``, ``encode`` and ``decode``); ``params`` carries per-call scalars (a timestep, a
guidance scale, a seed).

The envelope side: a request ``Envelope`` holds one ``TensorsPayload`` of inputs and, in its
metadata, ``op``, ``params`` and the driver's ``session_id`` / ``turn_index``; a reply decodes to
one ``TensorsPayload`` of outputs. ``decode_response`` checks every declared output is there with
its declared dtype and a byte count that matches its shape (without decoding the data, which the
verifier does after the drive).
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import jinja2
from pydantic import ValidationError

from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import Envelope, TensorsPayload, WireTensor
from hls.core.poly import Spec
from hls.spec.wire import WireProtocol
from hls.tensor.codec import DTYPES, b64_len_bytes, nbytes


class TensorDecl(Spec):
    """One input or output of a unit, as the brief documents it. ``shape`` may name its axes
    (``["T", 4096]``): a named axis varies per call, a number is fixed."""

    name: str
    dtype: str
    shape: tuple[int | str, ...]
    doc: str = ""
    #: The ops that carry it (empty: every op).
    ops: tuple[str, ...] = ()

    def describe(self) -> str:
        dims = ", ".join(str(d) for d in self.shape)
        ops = f" (op {', '.join(self.ops)})" if self.ops else ""
        return f"`{self.name}`: {self.dtype} [{dims}]{ops}" + (f" -- {self.doc}" if self.doc else "")


_BRIEF = """**Wire protocol: tensor step.** Serve `POST {{ path }}`: one call is one step of the unit
described above. Both bodies are JSON:

```json
{{ request }}
```

and the reply

```json
{{ response }}
```

A tensor is `{"dtype", "shape", "data"}`, `data` being base64 of its elements as little-endian
bytes in C (row-major) order; `bfloat16` and `float8_*` travel as their bit patterns
(`torch.frombuffer(base64.b64decode(data), dtype=torch.bfloat16).view(shape)` reads one). Reply
with exactly the declared outputs, at the declared dtypes.

Inputs:
{% for t in inputs %}- {{ t }}
{% endfor %}
Outputs:
{% for t in outputs %}- {{ t }}
{% endfor %}
{% if stateful %}
**State.** `session` names a stream of calls; keep its state ({{ state }}) in the server between
them, keyed by the session id. `step` counts the session's calls from 0, and `reset` is true on a
session's first call: drop anything held under that id. Several sessions may be live at once; a
session never sends a call before its previous reply has arrived.
{% else %}
**Stateless.** Every call stands alone: `session`, `step` and `reset` carry no meaning for this
unit, and no output may depend on an earlier call.
{% endif %}
`op` is {% for o in ops %}`{{ o }}`{% if not loop.last %}, {% endif %}{% endfor %}.{% if params %}
`params` carries: {% for k, v in params.items() %}`{{ k }}` ({{ v }}){% if not loop.last %}, {% endif %}{% endfor %}.{% endif %}
A readiness probe is `{"session": "probe", "step": 0, "op": "probe", "reset": true, "params": {}, "inputs": {}}`:
answer it with `{"outputs": {}}` as soon as the server can serve.
"""


class TensorStepProtocol(WireProtocol):
    """The tensor-step codec (module docstring). Its fields document the unit for the brief and
    bound what a reply may carry; they do not change the bytes of a request."""

    emits_token_ids: ClassVar[bool] = False
    conditioning: ClassVar = "raw"

    inputs: tuple[TensorDecl, ...] = ()
    outputs: tuple[TensorDecl, ...] = ()
    ops: tuple[str, ...] = ("forward",)
    #: Whether calls of a session share state the server keeps (``reset`` / ``session``).
    stateful: bool = False
    #: What that state is, for the brief.
    state: str = ""
    #: Per-call scalar params by name -> what they mean.
    params: dict[str, str] = {}

    def encode_request(self, env: Envelope, *, stream: bool = False) -> dict:
        payload = env.first_of("tensors")
        tensors = payload.tensors if isinstance(payload, TensorsPayload) else {}
        meta = env.metadata
        # A dataset may run several sessions in one lane of the drive: its own ``session`` and
        # ``step`` then win over the driver's ``session_id`` and ``turn_index``.
        step = int(meta.get("step", meta.get("turn_index", 0)) or 0)
        return {"session": str(meta.get("session", meta.get("session_id", env.request_id))), "step": step,
                "op": str(meta.get("op", self.ops[0] if self.ops else "forward")),
                "reset": bool(meta.get("reset", step == 0)),
                "params": dict(meta.get("params") or {}),
                "inputs": {name: t.model_dump() for name, t in tensors.items()}}

    def _expected(self, op: str | None) -> list[TensorDecl]:
        # The client decodes a reply without its request, so with no op only the outputs every
        # op carries are required.
        return [t for t in self.outputs if not t.ops or (op is not None and op in t.ops)]

    def decode_response(self, data: dict, request_id: str, op: str | None = None) -> Envelope:
        if not isinstance(data, dict) or not isinstance(data.get("outputs"), dict):
            raise ArtifactProtocolError(f"tensor-step reply has no 'outputs' object: {str(data)[:200]!r}")
        raw: dict[str, Any] = data["outputs"]
        tensors: dict[str, WireTensor] = {}
        for name, value in raw.items():
            try:
                t = WireTensor.model_validate(value)
            except ValidationError as e:
                raise ArtifactProtocolError(f"output {name!r} is not a tensor: {e.errors()[:1]}") from None
            if t.dtype not in DTYPES:
                raise ArtifactProtocolError(f"output {name!r} has unknown dtype {t.dtype!r}")
            if any(d < 0 for d in t.shape):
                raise ArtifactProtocolError(f"output {name!r} has a negative dimension: {t.shape}")
            if b64_len_bytes(t.data) != nbytes(t.dtype, t.shape):
                raise ArtifactProtocolError(f"output {name!r}: {max(b64_len_bytes(t.data), 0)} bytes of data for a "
                                            f"{t.dtype} tensor of shape {t.shape}")
            tensors[name] = t
        for decl in self._expected(op):
            if decl.name not in tensors:
                raise ArtifactProtocolError(f"reply is missing output {decl.name!r}")
            if tensors[decl.name].dtype != decl.dtype:
                raise ArtifactProtocolError(f"output {decl.name!r} is {tensors[decl.name].dtype}, "
                                            f"declared {decl.dtype}")
        known = {t.name for t in self.outputs}
        extra = sorted(set(tensors) - known) if known else []
        if extra:
            raise ArtifactProtocolError(f"reply carries undeclared outputs {extra}")
        return Envelope(request_id=request_id, contents=[TensorsPayload(tensors=tensors)])

    def probe_request(self) -> dict:
        return {"session": "probe", "step": 0, "op": "probe", "reset": True, "params": {}, "inputs": {}}

    def body_schema(self) -> dict:
        def example(decls: list[TensorDecl]) -> dict:
            return {t.name: {"dtype": t.dtype, "shape": [d if isinstance(d, int) else 1 for d in t.shape],
                             "data": "<base64>"} for t in decls}
        op = self.ops[0] if self.ops else "forward"
        ins = [t for t in self.inputs if not t.ops or op in t.ops]
        request = {"session": "s0", "step": 0, "op": op, "reset": True,
                   "params": {k: 0 for k in self.params}, "inputs": example(ins)}
        return {"request": request, "response": {"outputs": example(self._expected(op))}}

    def brief_section(self, *, path: str, streaming: bool = False) -> str:
        schema = self.body_schema()
        return jinja2.Template(_BRIEF, trim_blocks=True, lstrip_blocks=True).render(
            path=path, request=json.dumps(schema["request"], indent=2),
            response=json.dumps(schema["response"], indent=2),
            inputs=[t.describe() for t in self.inputs], outputs=[t.describe() for t in self.outputs],
            stateful=self.stateful, state=self.state or "whatever the unit carries", ops=self.ops,
            params=self.params)


__all__ = ["TensorDecl", "TensorStepProtocol"]
