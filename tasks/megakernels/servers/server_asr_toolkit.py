"""The baseline server of the ASR models transformers 5.17 does not serve, behind the arena's wires.

One server, two modes, any toolkit (``--toolkit``: ``nemo``, ``funasr``, ``hf``, ``moshi``, ...),
decoding through the same toolkit module the task's oracle runs (``asr_<toolkit>.py`` offline,
``asr_stream_<toolkit>.py`` streaming), so a baseline and its oracle cannot drift apart on how a
model is prompted or decoded. Weights load from ``$HLS_WEIGHTS_DIR``.

**Offline** (``AudioTranscriptionProtocol``): ``POST /v1/audio/transcriptions`` with ``{audio_b64,
sample_rate, max_tokens?, language?}`` -> ``{"text", "token_ids"}``. Requests that arrive together
are decoded together: a collector waits up to ``--batch-window-ms`` for up to ``--max-batch``
requests and hands them to the toolkit's ``Transcriber`` as one batch.

**Streaming** (``--stream``; ``AudioStreamProtocol``): ``POST /v1/audio/stream`` with ``{stream_id,
chunk_index, final, audio_b64, sample_rate}`` -> ``{"text", "token_ids"}``, the stream's
transcript so far. The server keeps each open stream's decoder state; chunks of different streams
that arrive together are stepped as one batch (``StreamTranscriber.step``), and a stream's state is
dropped after its final chunk.

An empty ``audio_b64`` is the readiness probe.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Response

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_hf  # noqa: E402
import asr_stream  # noqa: E402

#: Toolkit -> module holding its offline ``Transcriber``.
OFFLINE_MODULES = {"hf": "asr_hf", "hfnext": "asr_hf_next", "nemo": "asr_nemo", "funasr": "asr_funasr"}


def _options(pairs: list[str]) -> dict:
    out: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = value
    return out


class _Collector:
    """Gathers what arrives within a window into one batch and runs *fn* on it in a thread."""

    def __init__(self, fn, max_batch: int, window_s: float) -> None:
        self.fn = fn
        self.max_batch = max_batch
        self.window_s = window_s
        self.queue: asyncio.Queue = asyncio.Queue()

    async def submit(self, item):
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((item, fut))
        return await fut

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            deadline = loop.time() + self.window_s
            while len(batch) < self.max_batch:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            try:
                outs = await asyncio.to_thread(self.fn, [item for item, _ in batch])
                for (_, fut), out in zip(batch, outs):
                    fut.set_result(out)
            except Exception as e:  # noqa: BLE001 -- surface to every waiting request
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(e)


def build_app(args) -> FastAPI:
    state: dict = {}
    src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
    options = _options(args.option)

    def offline_batch(items):
        # One generate call takes one cap: group by it.
        by_cap: dict[int, list[int]] = {}
        for i, (_, cap) in enumerate(items):
            by_cap.setdefault(cap, []).append(i)
        outs: list = [None] * len(items)
        for cap, idxs in by_cap.items():
            for i, t in zip(idxs, state["model"].transcribe([items[i][0] for i in idxs], cap)):
                outs[i] = t
        return outs

    def stream_batch(items):
        streams = state["streams"]
        sids = [sid for sid, _, _ in items]
        if len(set(sids)) != len(sids):
            raise RuntimeError("two chunks of one stream in flight at once")
        for sid in sids:
            if sid not in streams:
                streams[sid] = state["model"].open()
        outs = state["model"].step([streams[sid] for sid in sids], [c for _, c, _ in items], [f for _, _, f in items])
        for sid, (_, _, final) in zip(sids, items):
            if final:
                streams.pop(sid, None)
        return outs

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if args.stream:
            model = await asyncio.to_thread(asr_stream.stream_transcriber, args.toolkit, src,
                                            chunk_ms=args.chunk_ms, language=args.language, options=options)
            state["streams"] = {}
            fn = stream_batch
        else:
            module = asr_stream.load_module(OFFLINE_MODULES[args.toolkit])
            model = await asyncio.to_thread(module.Transcriber, src, language=args.language, **options)
            fn = offline_batch
        state["model"] = model
        state["collector"] = _Collector(fn, args.max_batch, args.batch_window_ms / 1000)
        task = asyncio.create_task(state["collector"].run())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "collector" in state else Response(status_code=503, content="loading")

    @app.post("/v1/audio/transcriptions")
    async def transcribe(body: dict):
        audio_b64 = body.get("audio_b64") or ""
        if not audio_b64:
            return {"text": "", "token_ids": []}
        if args.stream:
            raise HTTPException(404, "this server streams: POST /v1/audio/stream")
        out = await state["collector"].submit((asr_hf.decode_clip(audio_b64), int(body.get("max_tokens") or args.max_tokens)))
        return {"text": out.text, "token_ids": out.token_ids}

    @app.post("/v1/audio/stream")
    async def stream(body: dict):
        audio_b64 = body.get("audio_b64") or ""
        if not audio_b64:
            return {"text": "", "token_ids": []}
        if not args.stream:
            raise HTTPException(404, "this server is offline: POST /v1/audio/transcriptions")
        out = await state["collector"].submit((str(body["stream_id"]), asr_hf.decode_clip(audio_b64),
                                               bool(body.get("final"))))
        return {"text": out.text, "token_ids": out.token_ids}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--toolkit", required=True)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--chunk-ms", type=int, default=0)
    ap.add_argument("--language", default="en")
    ap.add_argument("--max-tokens", type=int, default=440)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--batch-window-ms", type=float, default=5.0)
    ap.add_argument("--option", action="append", default=[], help="key=value passed to the toolkit's constructor")
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
