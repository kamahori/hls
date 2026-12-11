"""The baseline tensor-step server: one unit (``tensor_wire``) behind ``TensorStepProtocol``.

``POST /v1/tensor_step`` takes ``{session, step, op, reset, params, inputs}`` and answers
``{"outputs": {...}}`` (``hls.tensor.protocol``); the readiness probe (``op`` ``probe``) answers
``{"outputs": {}}``. Calls run one at a time on the unit's ``baseline`` variant -- the domain's
optimized inference (``torch.compile``, CUDA graphs, vLLM kernels: whatever the unit's baseline
is) -- with the weights from ``$HLS_WEIGHTS_DIR``. A stateful unit keeps its sessions itself.

    python server_tensor_step.py --port 8000 --unit unit_codec:HFCodec --kwargs '{"op": "encode"}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, Response

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tensor_wire  # noqa: E402


def warm_up(unit, calls: list[dict], device: str) -> None:
    """Run *unit* on each warm-up call (``{"op", "inputs": {name: {"dtype", "shape"}}}``) twice before
    the server reports ready, so compilation and CUDA-graph capture happen before the first scored
    call. Integer inputs are zeros, float inputs small noise."""
    import torch
    for c in calls:
        inputs = {}
        for name, t in c.get("inputs", {}).items():
            dtype = tensor_wire.DTYPES[t["dtype"]]
            shape = [int(d) for d in t["shape"]]
            inputs[name] = (0.1 * torch.randn(shape, device=device)).to(dtype) if dtype.is_floating_point \
                else torch.zeros(shape, dtype=dtype, device=device)
        call = tensor_wire.Call(session="warmup", step=0, op=c.get("op", "forward"), reset=True, inputs=inputs,
                                params=dict(c.get("params") or {}))
        with torch.inference_mode():
            for _ in range(2):
                unit(call)
    if calls and device.startswith("cuda"):
        torch.cuda.synchronize()


def build_app(args) -> FastAPI:
    state: dict = {}
    lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import torch
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.weights
        kwargs = json.loads(args.kwargs or "{}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        state["device"] = device
        state_unit = await asyncio.to_thread(tensor_wire.load_unit, args.unit, src, args.variant, device, **kwargs)
        await asyncio.to_thread(warm_up, state_unit, json.loads(args.warmup or "[]"), device)
        state["unit"] = state_unit
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "unit" in state else Response(status_code=503, content="loading")

    @app.post("/v1/tensor_step")
    async def step(request: Request):
        body = json.loads(await request.body())
        if body.get("op") == "probe":
            return {"outputs": {}}
        async with lock:
            def run():
                import torch
                call = tensor_wire.call_from_body(body, state["device"])
                with torch.inference_mode():
                    out = state["unit"](call)
                return {name: tensor_wire.to_wire(t) for name, t in out.items()}
            outputs = await asyncio.to_thread(run)
        return {"outputs": outputs}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--unit", required=True, help="module:Class of the unit")
    ap.add_argument("--kwargs", default="{}", help="the unit's keyword arguments, as JSON")
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--warmup", default="[]", help="calls to run before reporting ready, as JSON")
    ap.add_argument("--weights", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
