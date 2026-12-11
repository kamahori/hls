"""The transformers baseline for remote-code multimodal models vLLM does not serve, behind the omni chat wire.

``OmniChatProtocol``: ``POST /v1/chat/completions`` with one user message whose content parts are
``image_url`` (a data URI) and ``text`` -> a chat completion whose message content is the answer.
Requests that arrive together are decoded together: a collector waits up to ``--batch-window-ms`` for up
to ``--max-batch`` requests and hands those with the same token cap to ``chat_remote.Answerer`` as one
batch, the module the reference decodes with, so the baseline answers as the oracle does while batching
as a production server would.

Weights (and their modeling code) load from ``$HLS_WEIGHTS_DIR``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Response

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_remote  # noqa: E402


class Batcher:
    def __init__(self, answerer: "chat_remote.Answerer", max_batch: int, window_s: float) -> None:
        self.answerer, self.max_batch, self.window_s = answerer, max_batch, window_s
        self.queue: asyncio.Queue = asyncio.Queue()

    async def submit(self, prompt, cap: int) -> str:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((prompt, cap, fut))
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
                    outs = await asyncio.to_thread(self.answerer.answer, [i[0] for i in items], cap)
                    for (_, _, fut), out in zip(items, outs):
                        fut.set_result(out)
                except Exception as e:  # noqa: BLE001 -- surface to every waiting request
                    for _, _, fut in items:
                        if not fut.done():
                            fut.set_exception(e)


def parse(body: dict) -> tuple[list, str]:
    """A request's images (decoded) and its text, in order."""
    images, texts = [], []
    for msg in body.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        for part in content or []:
            if part.get("type") == "text":
                texts.append(part.get("text") or "")
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                images.append(chat_remote.decode_image(url.split(",", 1)[1]))
    return images, "\n".join(texts)


def build_app(args) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        answerer = await asyncio.to_thread(chat_remote.Answerer, src, None, args.mode)
        state["batcher"] = Batcher(answerer, args.max_batch, args.batch_window_ms / 1000)
        task = asyncio.create_task(state["batcher"].run())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "batcher" in state else Response(status_code=503, content="loading")

    @app.post("/v1/chat/completions")
    async def chat(body: dict):
        images, text = parse(body)
        cap = int(body.get("max_tokens") or body.get("max_completion_tokens") or args.max_tokens)
        if not images:  # the readiness probe carries text alone
            answer = ""
        else:
            answer = await state["batcher"].submit((images, text), cap)
        return {"id": "chatcmpl-hf", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--batch-window-ms", type=float, default=5.0)
    ap.add_argument("--mode", default=None, help="the model's input mode, where it has several (DeepSeek-OCR)")
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
