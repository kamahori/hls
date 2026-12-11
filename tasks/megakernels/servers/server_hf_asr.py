"""The transformers baseline for ASR models vLLM does not serve, behind the arena's wire.

``AudioTranscriptionProtocol``: ``POST /v1/audio/transcriptions`` with ``{audio_b64, sample_rate,
max_tokens?, language?}`` -> ``{"text": ..., "token_ids": [...]}``. Requests that arrive together
are decoded together: a collector waits up to ``--batch-window-ms`` for up to ``--max-batch``
requests and hands those with the same token cap to ``asr_hf.Transcriber`` as one batch, so the
baseline batches the way a production server would rather than serving one clip at a time. That is
what a contestant is measured against for these architectures.

Weights load from ``$HLS_WEIGHTS_DIR``. An empty ``audio_b64`` is the readiness probe.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Response

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_hf  # noqa: E402


class Batcher:
    def __init__(self, transcriber: "asr_hf.Transcriber", max_batch: int, window_s: float) -> None:
        self.transcriber = transcriber
        self.max_batch = max_batch
        self.window_s = window_s
        self.queue: asyncio.Queue = asyncio.Queue()

    async def submit(self, clip, max_new_tokens: int) -> "asr_hf.Transcript":
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((clip, max_new_tokens, fut))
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
            by_cap: dict[int, list] = {}
            for item in batch:
                by_cap.setdefault(item[1], []).append(item)
            for cap, items in by_cap.items():
                try:
                    outs = await asyncio.to_thread(self.transcriber.transcribe, [i[0] for i in items], cap)
                    for (_, _, fut), out in zip(items, outs):
                        fut.set_result(out)
                except Exception as e:  # noqa: BLE001 -- surface to every waiting request
                    for _, _, fut in items:
                        if not fut.done():
                            fut.set_exception(e)


def build_app(args) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        transcriber = await asyncio.to_thread(asr_hf.Transcriber, src, language=args.language,
                                              target_language=args.target_language)
        # Warm up before reporting healthy (the harness's probe is an empty clip, which never
        # reaches the model): the first real batch would otherwise pay kernel selection and
        # allocator growth, and a contestant would be scored against that.
        import numpy as np
        await asyncio.to_thread(transcriber.transcribe, [np.zeros(asr_hf.SAMPLE_RATE * 5, dtype=np.float32)] * 2, 8)
        state["batcher"] = Batcher(transcriber, args.max_batch, args.batch_window_ms / 1000)
        task = asyncio.create_task(state["batcher"].run())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "batcher" in state else Response(status_code=503, content="loading")

    @app.post("/v1/audio/transcriptions")
    async def transcribe(body: dict):
        audio_b64 = body.get("audio_b64") or ""
        if not audio_b64:
            return {"text": "", "token_ids": []}
        clip = asr_hf.decode_clip(audio_b64)
        cap = int(body.get("max_tokens") or args.max_tokens)
        out = await state["batcher"].submit(clip, cap)
        return {"text": out.text, "token_ids": out.token_ids}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--language", default="en")
    ap.add_argument("--target-language", default=None, help="speech translation: the text's language")
    ap.add_argument("--max-tokens", type=int, default=440)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--batch-window-ms", type=float, default=5.0)
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
