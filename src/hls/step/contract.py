"""``StepContract``: a step task's contract, and the stub that starts the harness's host.

The served process of a step task is the harness's *step host*, not the submission's server:
the submission's repository commits ``SERVER_STUB`` as its ``server.py`` (fixed byte for byte by
``AgentProducerSpec.fixed_files``), and the stub runs the host the task's image holds, which
imports the submission's module. To the deploy, drive and verify stages it is a request/response
server like any other.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from hls.spec.contracts import RequestResponseContract
from hls.step.protocol import StepProtocol

#: Where a step task's image holds the host program.
HOST_PATH = "/opt/hls-step/step_host.py"

#: The ``server.py`` every step submission commits: run the image's host, passing through the
#: arguments the harness starts the server with.
SERVER_STUB = f'''"""Starts the harness's step host, which imports step.py. Commit this file unchanged."""
import runpy
import sys

sys.argv[0] = "{HOST_PATH}"
runpy.run_path("{HOST_PATH}", run_name="__main__")
'''


class StepContract(RequestResponseContract):
    """The harness's step host over http (module docstring); the brief documents the Python
    interface a submission implements (``StepProtocol.brief_section``)."""

    path: str = "/v1/step"
    input_modalities: frozenset[str] = frozenset({"tensors"})
    output_modalities: frozenset[str] = frozenset({"tensors"})
    transport: Literal["http"] = "http"
    protocol: StepProtocol = Field(default_factory=StepProtocol)

    def fixed_files(self) -> dict[str, str]:
        """What the submission's repository must hold byte for byte."""
        return {"server.py": SERVER_STUB}


__all__ = ["HOST_PATH", "SERVER_STUB", "StepContract"]
