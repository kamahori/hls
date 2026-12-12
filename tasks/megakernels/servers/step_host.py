"""The step host: the harness's process that owns a step task's tensors and calls a step function.

A step task's served process (``hls.step``). The submission's ``server.py`` is the harness's
stub, which runs this file; it builds the task's *unit* -- the harness side of the task, which
allocates every tensor, draws each call's inputs and computes what a reply carries (e.g.
``unit_llm_step:LLMStep``) -- in variant ``host``, which imports the submission's module and calls
its ``build``, or ``baseline``, the harness's own step. Then it serves ``POST <path>`` with
``StepProtocol``'s wire, one call at a time:

    request  {"session", "step", "op", "reset", "params": {"seed", ...}, "inputs": {}}
    reply    {"outputs": {name: {"dtype", "shape", "data"}}, "step_ms": float, "window": [t0, t1]}

and answers the readiness probe (``op`` ``probe``) once the unit is built. Weights come from
``$HLS_WEIGHTS_DIR``. Needs only the standard library and torch (and what the unit imports).

    python step_host.py --host 0.0.0.0 --port 8000 --unit unit_llm_step:LLMStep \\
        --kwargs '{"op": "decode", "batch": 8, "length": 2048}' --variant host --module /workspace/step.py
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


@dataclass
class Call:
    session: str
    step: int
    op: str
    reset: bool
    inputs: dict = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


def to_wire(x) -> dict:
    import torch
    x = x.detach().contiguous().cpu()
    name = str(x.dtype).removeprefix("torch.")
    data = x.view(torch.uint8).numpy().tobytes() if x.numel() else b""
    return {"dtype": name, "shape": list(x.shape), "data": base64.b64encode(data).decode("ascii")}


def load_unit(path: str, weights: str, variant: str, device: str, **kwargs):
    module, _, cls = path.partition(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError:
        mod = importlib.import_module(module.rsplit(".", 1)[-1])
    return getattr(mod, cls)(weights, variant=variant, device=device, **kwargs)


def serve_call(unit, body: dict) -> dict:
    """One call: the unit's outputs (on the wire) and the measured step."""
    import torch
    call = Call(session=str(body.get("session", "")), step=int(body.get("step", 0)), op=str(body.get("op", "")),
                reset=bool(body.get("reset", False)), params=dict(body.get("params") or {}))
    unit.last_ms, unit.last_window = 0.0, None
    with torch.no_grad():
        outputs = unit(call)
    window = getattr(unit, "last_window", None)
    return {"outputs": {k: to_wire(v) for k, v in outputs.items()}, "step_ms": float(getattr(unit, "last_ms", 0.0)),
            **({"window": list(window)} if window else {})}


def make_handler(unit, path: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:  # noqa: D401 -- quiet
            return

        def _reply(self, code: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._reply(200 if self.path in ("/health", "/v1/health") else 404, {})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != path:
                self._reply(404, {"error": f"no route {self.path}"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError as e:
                self._reply(400, {"error": f"bad json: {e}"})
                return
            if body.get("op") == "probe":
                self._reply(200, {"outputs": {}, "step_ms": 0.0})
                return
            try:
                self._reply(200, serve_call(unit, body))
            except Exception as e:  # noqa: BLE001 -- the call fails, the host stays up
                traceback.print_exc()
                self._reply(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--path", default="/v1/step")
    ap.add_argument("--unit", required=True, help="module:Class of the task's unit")
    ap.add_argument("--kwargs", default="{}")
    ap.add_argument("--variant", default="host", choices=("host", "baseline"))
    ap.add_argument("--module", default="/workspace/step.py", help="the submission's module (variant host)")
    ap.add_argument("--weights", default="")
    args = ap.parse_args(argv)

    import torch
    torch.set_grad_enabled(False)
    weights = os.environ.get("HLS_WEIGHTS_DIR") or args.weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = json.loads(args.kwargs)
    if args.variant == "host":
        kwargs["submission"] = args.module
    unit = load_unit(args.unit, weights, args.variant, device, **kwargs)
    print(f"step host: {args.unit} ({args.variant}) ready on {args.host}:{args.port}{args.path}", flush=True)
    HTTPServer((args.host, args.port), make_handler(unit, args.path)).serve_forever()


if __name__ == "__main__":
    main()
