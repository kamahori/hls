"""The megakernel streaming ASR tasks' vLLM baseline for realtime models (Voxtral Realtime): stock
vLLM's Realtime API behind the arena's streaming chunk wire.

Two processes in one container: ``vllm serve <checkpoint>``, whose ``/v1/realtime`` websocket
(vLLM >= 0.16) streams audio into one long-lived engine request per session and streams the text
back, plus this adapter, which speaks ``AudioStreamProtocol``: ``POST /v1/audio/stream`` with
``{stream_id, chunk_index, final, audio_b64 (a 16 kHz WAV chunk), sample_rate}`` -> ``{"text": the
stream's transcript so far, "token_ids": []}`` (the Realtime API reports text deltas, not ids).

One realtime session per ``stream_id``, opened on its first chunk: ``session.update`` (the served
model), ``input_audio_buffer.commit`` (starts the engine request), then one
``input_audio_buffer.append`` of PCM16 per chunk. On the final chunk the adapter appends it, sends
``input_audio_buffer.commit`` with ``final: true`` (vLLM then appends its right padding and decodes
to the end of the audio), returns ``transcription.done``'s text and closes the session.

**The partial after a chunk.** vLLM's Voxtral buffer feeds the engine one update per 80 ms audio
token once that token's audio (plus 2.5 ms of look-ahead) has arrived: the first update is the
prompt -- BOS, 32 left-pad and 6 delay tokens -- and needs the first ``(1 + delay) * 1280 + 40``
samples of the stream (9000 at the 480 ms delay); each later one needs 1280 more. Every update
yields exactly one generated token, and vLLM sends one ``transcription.delta`` per token (empty for
control tokens), only after which it feeds that token back and runs the next update. So after
appending a chunk, with ``U`` samples of the stream received, the adapter knows exactly how many
deltas vLLM will produce from the audio it holds, ``0 if U < first else 1 + (U - first) // 1280``,
waits until that many have arrived (or ``transcription.done``, when the model ended the request at
EOS), and returns the concatenated deltas: the transcript of all the audio vLLM can process so
far, which is what the transformers oracle (``asr_stream_hf.py``) reports after the same chunk.
The counts come from the checkpoint's ``tekken.json`` (delay, left-pad tokens, frame rate,
look-ahead).

Weights load from ``$HLS_WEIGHTS_DIR`` (vLLM reads ``params.json``, ``consolidated.safetensors``
and ``tekken.json`` there); ``HLS_BASELINE_MODEL`` is the non-provisioned fallback. Flags after
``--host``/``--port`` go to ``vllm serve``. An empty ``audio_b64`` is the readiness probe.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import socket
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_hf import SAMPLE_RATE, decode_clip  # noqa: E402

MODEL_ID = os.environ.get("HLS_BASELINE_MODEL", "")
SERVED_NAME = "baseline-asr"
#: Seconds to wait for vLLM's deltas after a chunk (or its done event after the final one).
WAIT_S = float(os.environ.get("HLS_REALTIME_WAIT_S", "300"))


def _inner_port() -> int:
    """A free port for the inner vLLM (containers share the host's network namespace)."""
    env = os.environ.get("HLS_VLLM_INNER_PORT")
    if env:
        return int(env)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_VLLM_PORT = _inner_port()


def _weights_source() -> str:
    wdir = os.environ.get("HLS_WEIGHTS_DIR")
    return wdir if (wdir and Path(wdir).is_dir()) else MODEL_ID


class Schedule:
    """How many tokens vLLM's realtime buffer generates from the first ``U`` samples of a stream."""

    def __init__(self, src: str) -> None:
        audio = {}
        path = Path(src) / "tekken.json"
        if path.is_file():
            audio = json.loads(path.read_text(encoding="utf-8")).get("audio", {})
        sr = int(audio.get("sampling_rate", SAMPLE_RATE))
        hop = int(audio.get("audio_encoding_config", {}).get("hop_length", 160))
        self.tok = int(sr // float(audio.get("frame_rate", 12.5)))                        # 1280
        delay_len = int(float(audio.get("transcription_delay_ms", 480)) / 1000.0 * sr)
        frames = delay_len // hop if delay_len % hop == 0 else math.ceil(delay_len / hop - 1)
        delay = math.ceil(frames / (self.tok // hop))                                           # 6 tokens
        look_ahead = int(sr * float(audio.get("streaming_look_ahead_ms", 2.5)) / 1000)    # 40
        # The prompt's audio (BOS + left pad + delay tokens) less the left pad, which is not the stream's.
        self.first = (1 + delay) * self.tok + look_ahead                                  # 9000

    def tokens(self, samples: int) -> int:
        return 0 if samples < self.first else 1 + (samples - self.first) // self.tok


class Session:
    """One realtime websocket session: one stream."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.samples = 0
        self.deltas = 0
        self.text = ""
        self.done = False
        self.error: str | None = None
        self.changed = asyncio.Condition()
        self.lock = asyncio.Lock()
        self.reader: asyncio.Task | None = None

    async def read(self) -> None:
        try:
            async for message in self.ws:
                event = json.loads(message)
                kind = event.get("type")
                async with self.changed:
                    if kind == "transcription.delta":
                        self.text += event.get("delta", "")
                        self.deltas += 1
                    elif kind == "transcription.done":
                        self.text = event.get("text", self.text)
                        self.done = True
                    elif kind == "error":
                        self.error = f"{event.get('code')}: {event.get('error')}"
                    self.changed.notify_all()
        except Exception as e:  # noqa: BLE001 -- a dropped socket fails the waiting request
            async with self.changed:
                self.error = self.error or f"realtime socket closed: {e}"
                self.changed.notify_all()
        async with self.changed:
            if not self.done:
                self.error = self.error or "realtime socket closed"
            self.changed.notify_all()

    async def wait(self, pred) -> None:
        async def until():
            async with self.changed:
                await self.changed.wait_for(lambda: pred() or self.done or self.error is not None)
        await asyncio.wait_for(until(), WAIT_S)
        if self.error is not None and not self.done and not pred():
            raise RuntimeError(self.error)


def _pcm16_b64(audio: np.ndarray) -> str:
    pcm = np.clip(np.round(audio * 32768.0), -32768, 32767).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def _build_app(vllm_proc: subprocess.Popen, src: str) -> FastAPI:
    import websockets

    base = f"http://127.0.0.1:{_VLLM_PORT}"
    ws_url = f"ws://127.0.0.1:{_VLLM_PORT}/v1/realtime"
    schedule = Schedule(src)
    sessions: dict[str, Session] = {}
    opening: dict[str, asyncio.Lock] = {}

    async def open_session(sid: str) -> Session:
        lock = opening.setdefault(sid, asyncio.Lock())
        async with lock:
            if sid in sessions:
                return sessions[sid]
            ws = await websockets.connect(ws_url, max_size=None, ping_interval=None)
            created = json.loads(await ws.recv())
            if created.get("type") != "session.created":
                raise RuntimeError(f"unexpected first realtime event: {created}")
            await ws.send(json.dumps({"type": "session.update", "model": SERVED_NAME}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            s = Session(ws)
            s.reader = asyncio.create_task(s.read())
            sessions[sid] = s
            return s

    async def close_session(sid: str) -> None:
        s = sessions.pop(sid, None)
        opening.pop(sid, None)
        if s is not None:
            await s.ws.close()
            if s.reader is not None:
                s.reader.cancel()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=30.0) as cli:
            app.state.client = cli
            yield
            for sid in list(sessions):
                await close_session(sid)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        if vllm_proc.poll() is not None:
            return Response(status_code=503, content="vllm exited")
        try:
            r = await app.state.client.get(f"{base}/health", timeout=5.0)
            return {"status": "ok"} if r.status_code == 200 else Response(status_code=503, content="vllm loading")
        except httpx.TransportError:
            return Response(status_code=503, content="vllm starting")

    @app.post("/v1/audio/stream")
    async def stream(body: dict):
        audio_b64 = body.get("audio_b64") or ""
        final = bool(body.get("final"))
        if not audio_b64:
            return {"text": "", "token_ids": []}  # readiness probe
        sid = str(body["stream_id"])
        audio = decode_clip(audio_b64)
        s = await open_session(sid)
        try:
            async with s.lock:
                if audio.size and not s.done:
                    await s.ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": _pcm16_b64(audio)}))
                    s.samples += int(audio.size)
                if final:
                    if not s.done:
                        await s.ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
                    await s.wait(lambda: s.done)
                else:
                    want = schedule.tokens(s.samples)
                    await s.wait(lambda: s.deltas >= want)
                text = s.text
        except Exception as e:  # noqa: BLE001
            await close_session(sid)
            raise HTTPException(502, f"realtime stream {sid}: {e}") from e
        if final:
            await close_session(sid)
        return {"text": text.strip(), "token_ids": []}

    return app


def _spawn_vllm(src: str, extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", src, "--served-model-name", SERVED_NAME,
           "--host", "127.0.0.1", "--port", str(_VLLM_PORT)]
    cmd += list(extra_args or [])
    print(f"[baseline] launching: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    args, extra = ap.parse_known_args()
    src = _weights_source()
    proc = _spawn_vllm(src, extra)
    try:
        uvicorn.run(_build_app(proc, src), host=args.host, port=args.port, log_level="warning")
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
