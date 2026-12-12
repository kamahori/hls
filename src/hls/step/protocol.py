"""``StepProtocol``: the step host's wire, and the brief's account of the Python interface.

The host speaks ``TensorStepProtocol``'s request (``session``, ``step``, ``op``, ``reset``,
``params``; no input tensors: the host draws a call's inputs itself, from the seed in
``params``) and adds two fields to the reply::

    {"outputs": {...}, "step_ms": 0.183, "window": [t0, t1]}

``step_ms`` is the wall time of the submission's ``step(op)`` between two device-wide
synchronizations, and ``window`` its start and end on ``CLOCK_MONOTONIC``, the clock the launch
audit stamps kernels with; a call the harness runs alone (a session's setup) reports 0 and no
window. Both land in the reply envelope's metadata, where ``StepLatencySLO`` reads them.

The agent never writes this wire: the harness's host serves it. What the brief documents is the
module the host imports (``brief_section``).
"""

from __future__ import annotations

import math
from typing import ClassVar

import jinja2

from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import Envelope
from hls.tensor.protocol import TensorStepProtocol

_BRIEF = """**Interface: one step function over tensors the harness owns.** Your repository's
`{{ module }}` defines

```python
def build(spec: dict, weights: dict[str, torch.Tensor], tensors: dict[str, torch.Tensor]) -> Callable[[str], None]
```

The harness imports it into its own serving process, once, and calls `build` with:

- `spec`: what the step is (shapes, the model's config, the layout of every tensor, below);
- `weights`: the model's parameters, already on the GPU{% if gpus > 1 %}s{% endif %} at the checkpoint's own precision;
- `tensors`: every other tensor the step touches -- its inputs, the state it carries between
  steps and its outputs -- by name.

`build` is not timed (it may take up to {{ build_minutes }} minutes): compile kernels, allocate your own
workspace, repack what you like, capture graphs. It returns `step`. For every call the harness then
writes the inputs into `tensors` in place, calls `step(op)` with the op name
({% for o in ops %}`{{ o }}`{% if not loop.last %}, {% endif %}{% endfor %}), and reads the outputs back from `tensors`. Your step must read
its inputs from those tensors, update the state tensors in place and write the outputs in place.

**Every tensor keeps its address for the life of the process.** The harness never reallocates
`weights` or `tensors`; it refills them in place between calls, so pointers you capture in `build`
(in a CUDA graph, a persistent kernel's arguments) stay valid. Do not replace, resize or free them,
and do not modify `weights`.

**What is timed.** The harness synchronizes the whole device, starts a clock, calls `step(op)`,
synchronizes the whole device again and stops the clock. Work you leave running on any stream is
charged to the call it belongs to. Work outside `step` (in a thread, in `build`) gets no credit:
the outputs must be in place when the second synchronization returns.

The `server.py` the submission section names is the harness's own stub that starts this process;
commit it as given.
"""


class StepProtocol(TensorStepProtocol):
    """The step host's wire (module docstring). ``inputs`` and ``outputs`` document the tensors
    ``build`` receives and the outputs a reply carries; the request carries no tensors."""

    emits_token_ids: ClassVar[bool] = False

    #: The module the harness imports, relative to the repository root.
    module: str = "step.py"
    #: GPUs the step runs on (for the brief).
    gpus: int = 1
    #: How long ``build`` may take before the host gives up, in minutes.
    build_minutes: int = 30

    def decode_response(self, data: dict, request_id: str, op: str | None = None) -> Envelope:
        env = super().decode_response({"outputs": (data or {}).get("outputs")} if isinstance(data, dict) else data,
                                      request_id, op)
        ms = data.get("step_ms")
        if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not math.isfinite(ms) or ms < 0:
            raise ArtifactProtocolError(f"step reply has no valid 'step_ms': {ms!r}")
        meta: dict = {"step_ms": float(ms)}
        window = data.get("window")
        if window is not None:
            if (not isinstance(window, list) or len(window) != 2
                    or not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in window)):
                raise ArtifactProtocolError(f"step reply's 'window' is not [start, end]: {window!r}")
            meta["window"] = [float(window[0]), float(window[1])]
        return env.model_copy(update={"metadata": {**env.metadata, **meta}})

    def body_schema(self) -> dict:
        schema = super().body_schema()
        schema["response"] = {**schema["response"], "step_ms": 0.0, "window": [0.0, 0.0]}
        return schema

    def brief_section(self, *, path: str, streaming: bool = False) -> str:
        return jinja2.Template(_BRIEF, trim_blocks=True, lstrip_blocks=True).render(
            module=self.module, gpus=self.gpus, build_minutes=self.build_minutes, ops=self.ops)


__all__ = ["StepProtocol"]
