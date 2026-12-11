"""The baseline full-duplex server of the megakernel duplex tasks (``DuplexSessionContract``).

A websocket at ``/v1/duplex`` speaking ``hls.spec.duplex.DuplexStreamProtocol``: a ``start``
message, then the user's audio frame by frame (``audio``, base64 PCM16 at 24 kHz, 1,920 samples),
then ``end``; one ``frame`` back per input frame (the model's audio, text and the step's ids), then
``done``. ``POST /v1/duplex`` answers 400 (the readiness probe).

The model runs through the ``moshi`` package with the session decode ``duplex_moshi.Sessions`` pins
(greedy). Up to ``--max-sessions`` conversations share one batched streaming state: a stepping loop
takes every session that has an input frame waiting and runs them in one batched step (the others
masked), as a production duplex server batches live calls.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent))
import duplex_moshi as dm  # noqa: E402


def _pcm(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _b64(samples: np.ndarray) -> str:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode()


class Stepper:
    def __init__(self, sessions: "dm.Sessions") -> None:
        self.sessions = sessions
        self.free = list(range(sessions.slots))
        self.pending: dict[int, asyncio.Queue] = {}
        self.outbox: dict[int, asyncio.Queue] = {}
        self.wake = asyncio.Event()

    def open(self) -> int:
        slot = self.free.pop(0)
        self.sessions.reset(slot)
        self.pending[slot] = asyncio.Queue()
        self.outbox[slot] = asyncio.Queue()
        return slot

    def close(self, slot: int) -> None:
        self.pending.pop(slot, None)
        self.outbox.pop(slot, None)
        self.free.append(slot)

    async def run(self) -> None:
        while True:
            await self.wake.wait()
            self.wake.clear()
            while True:
                batch = {}
                for slot, q in list(self.pending.items()):
                    if not q.empty():
                        batch[slot] = q.get_nowait()
                if not batch:
                    break
                outs = await asyncio.to_thread(self.sessions.step, batch)
                for slot, out in outs.items():
                    if slot in self.outbox:
                        self.outbox[slot].put_nowait(out)


def build_app(args) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        model = await asyncio.to_thread(dm.MoshiModel, src)
        sessions = await asyncio.to_thread(dm.Sessions, model, args.max_sessions)
        await asyncio.to_thread(sessions.warmup)
        state["model"] = model
        state["stepper"] = Stepper(sessions)
        state["sem"] = asyncio.Semaphore(args.max_sessions)
        task = asyncio.create_task(state["stepper"].run())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "stepper" in state else Response(status_code=503, content="loading")

    @app.post("/v1/duplex")
    async def probe(body: dict | None = None):
        return Response(status_code=400, content="empty session: open a websocket")

    @app.websocket("/v1/duplex")
    async def duplex(ws: WebSocket):
        await ws.accept()
        start = json.loads(await ws.receive_text())
        if start.get("type") != "start":
            await ws.close(code=1002)
            return
        async with state["sem"]:
            stepper: Stepper = state["stepper"]
            model: dm.MoshiModel = state["model"]
            slot = stepper.open()
            n_in = 0
            n_out = 0
            ended = False

            async def sender():
                nonlocal n_out
                while True:
                    frame, tok, row = await stepper.outbox[slot].get()
                    msg = {"type": "frame", "index": n_out, "audio": _b64(frame), "text": model.piece(tok),
                           "text_token": tok}
                    if start.get("return_codec_codes"):
                        msg["codes"] = row
                    await ws.send_text(json.dumps(msg))
                    n_out += 1
                    if ended and n_out == n_in:
                        return

            send_task = asyncio.create_task(sender())
            try:
                while True:
                    msg = json.loads(await ws.receive_text())
                    if msg.get("type") == "audio":
                        stepper.pending[slot].put_nowait(_pcm(msg.get("audio") or ""))
                        n_in += 1
                        stepper.wake.set()
                    elif msg.get("type") == "end":
                        ended = True
                        break
                if n_out < n_in:
                    await send_task
                else:
                    send_task.cancel()
                await ws.send_text(json.dumps({"type": "done"}))
                await ws.close()
            except WebSocketDisconnect:
                send_task.cancel()
            finally:
                stepper.close(slot)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--max-sessions", type=int, default=8)
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning", ws_max_size=2**26)


if __name__ == "__main__":
    main()
