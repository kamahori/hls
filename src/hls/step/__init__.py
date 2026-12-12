"""The step contract: the harness owns every tensor, a submission supplies one step function.

A step task measures one unit of work -- a decode step of a causal LM at batch ``b`` and cache
length ``L``, a prefill chunk -- as a function, not a server. The harness allocates every tensor
the unit touches (weights, KV cache and other state, inputs, outputs) once, in the process it
serves from, and keeps their addresses fixed. A submission is a Python module the harness imports
into that process::

    def build(spec: dict, weights: dict[str, Tensor], tensors: dict[str, Tensor]) -> Callable[[str], None]

``build`` runs once, untimed: it may compile kernels, allocate its own workspace and capture
graphs. Each call then writes the step's inputs in place, calls ``step(op)``, and reads the
outputs; the time charged is the wall time between two device-wide synchronizations around the
call. The process is the harness's *step host* (a task's own program, e.g.
``tasks/megakernels/servers/step_host.py``) behind an ordinary request/response contract, so
the drive, verify and score stages run unchanged: a request names a call (session, step, op and
the seed its inputs are drawn from), and the reply carries the outputs the gate compares plus the
measured ``step_ms``.

- ``protocol``: ``StepProtocol``, the host's wire and the brief's account of the Python interface.
- ``contract``: ``StepContract`` and ``SERVER_STUB``, the fixed ``server.py`` a submission commits
  (``AgentProducerSpec.fixed_files``), which runs the host.
- ``slo``: ``StepLatencySLO``, each call's ``step_ms`` against its op's budget.
"""

from hls.step.contract import SERVER_STUB, StepContract
from hls.step.protocol import StepProtocol
from hls.step.slo import StepLatencySLO, step_ms

__all__ = ["SERVER_STUB", "StepContract", "StepLatencySLO", "StepProtocol", "step_ms"]
