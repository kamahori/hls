"""The baseline TTS server of the megakernel TTS tasks, for any family ``tts_synth`` knows.

``TTSStreamProtocol`` over http-sse: ``POST /v1/audio/speech`` with ``{model, input, voice, stream,
return_codec_codes?}`` -> SSE ``data:{"audio": <b64 PCM16 WAV>, "sample_rate": R}`` frames, then,
when asked, one ``data:{"codec_codes": [[...], ...]}`` frame, then ``data:[DONE]``. An empty
``input`` is the readiness probe and is refused with 400 without synthesizing.

Requests that arrive together are synthesized together when the family batches
(``Synth.batched``): a collector waits up to ``--batch-window-ms`` for up to ``--max-batch``
requests, as ``server_hf_asr.py`` does. The utterance is synthesized whole by the family's own
package (the decode the oracle runs: ``tts_synth``) and streamed in ``--chunk-ms`` frames.

Weights load from ``$HLS_WEIGHTS_DIR``; the family is ``--family``.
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
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tts_synth  # noqa: E402


class Batcher:
    def __init__(self, synth: "tts_synth.Synth", max_batch: int, window_s: float, max_frames: int) -> None:
        self.synth = synth
        self.max_batch = max_batch if synth.batched else 1
        self.window_s = window_s
        self.max_frames = max_frames
        self.queue: asyncio.Queue = asyncio.Queue()

    async def submit(self, text: str) -> "tts_synth.Utterance":
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((text, fut))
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
                outs = await asyncio.to_thread(self.synth.synthesize, [t for t, _ in batch], self.max_frames)
                for (_, fut), out in zip(batch, outs):
                    fut.set_result(out)
            except Exception as e:  # noqa: BLE001 -- surface to every waiting request
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(e)


def build_app(args) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        synth = await asyncio.to_thread(tts_synth.load, args.family, src)
        state["synth"] = synth
        state["batcher"] = Batcher(synth, args.max_batch, args.batch_window_ms / 1000, args.max_frames)
        task = asyncio.create_task(state["batcher"].run())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "batcher" in state else Response(status_code=503, content="loading")

    @app.post("/v1/audio/speech")
    async def speech(body: dict):
        text = (body.get("input") or "").strip()
        if not text:
            return Response(status_code=400, content="empty input")
        synth = state["synth"]
        utt = await state["batcher"].submit(text)
        want_codes = bool(body.get("return_codec_codes"))
        step = max(1, int(synth.sample_rate * args.chunk_ms / 1000))

        def frames():
            audio = utt.audio
            for start in range(0, max(len(audio), 1), step):
                chunk = audio[start:start + step]
                yield "data: " + json.dumps({"audio": tts_synth.wav_b64(chunk, synth.sample_rate),
                                             "sample_rate": synth.sample_rate}) + "\n\n"
            if want_codes:
                yield "data: " + json.dumps({"codec_codes": utt.codes or [],
                                             "finish_reason": utt.finish}) + "\n\n"
            yield "data: [DONE]\n\n"

        if body.get("stream", True):
            return StreamingResponse(frames(), media_type="text/event-stream")
        out = {"audio": tts_synth.wav_b64(utt.audio, synth.sample_rate), "sample_rate": synth.sample_rate}
        if want_codes:
            out["codec_codes"] = utt.codes or []
        return out

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--family", required=True, choices=sorted(tts_synth.FAMILIES))
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--max-frames", type=int, default=1000)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--batch-window-ms", type=float, default=5.0)
    ap.add_argument("--chunk-ms", type=float, default=480.0)
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
