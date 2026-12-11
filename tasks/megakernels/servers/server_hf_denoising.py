"""The diffusion-LM baseline behind ``/v1/completions``: the checkpoint's transformers code running
the task's pinned denoising schedule (``denoise.py``) and reporting its trajectory.

Speaks ``DenoisingCompletionProtocol`` (``tasks.megakernels.common.denoising``): a raw ``prompt``
(tokenized with ``add_special_tokens=False``); ``token_ids`` is the generated canvas up to and
including the first stop id, the text those tokens without it; with ``stream`` set, every token in
its own SSE chunk as soon as it is final (a LLaDA block once its last step is done; the
DiffusionGemma canvas at the end); the final chunk (and the unary reply) carries ``finish_reason``,
``usage`` and ``hls_denoising: {"steps": [[[position, token], ...], ...]}``.

LLaDA requests that arrive together are denoised together: a collector waits up to
``--batch-window-ms`` for up to ``--max-batch`` requests and runs them as one right-padded batch
(a key mask over the padding; positions stay each row's own), each request leaving the batch after
the block holding its first stop id (a static batch: a request that arrives while one runs waits
for the next). DiffusionGemma requests run one at a time.

The attention kernel is the stack's default dispatch, not the reference's pinned MATH kernel, so the
baseline's trajectories are a second implementation the oracle's ceilings are calibrated on.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import denoise as D  # noqa: E402  (beside this file in the image and in the source tree)


@dataclass
class Job:
    ids: list[int]
    stops: frozenset[int]
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)


class Model:
    def __init__(self, src: str, schedule, *, trust_remote_code: bool, dtype: str) -> None:
        import torch  # type: ignore[import-untyped]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer, self.model, _ = D.load_model(src, dtype=dtype, remote=trust_remote_code, device=self.device)
        self.schedule = schedule

    def run(self, jobs: list[Job], loop: asyncio.AbstractEventLoop) -> None:
        """Run *jobs* through the schedule, pushing each request's final tokens and its trajectory."""
        import torch  # type: ignore[import-untyped]
        stops = sorted({s for j in jobs for s in j.stops})

        def push(i: int, tokens: list[int], last: bool) -> None:
            for n, t in enumerate(tokens):
                final = last and n == len(tokens) - 1
                loop.call_soon_threadsafe(jobs[i].queue.put_nowait, ("token", int(t), final))

        with torch.inference_mode():
            if isinstance(self.schedule, D.LowConfidenceSchedule):
                results = D.run_low_confidence(self.model, [j.ids for j in jobs], self.schedule, stops,
                                               on_block=push, device=self.device)
            else:
                results = []
                for i, j in enumerate(jobs):
                    r = D.run_entropy_bound(self.model, j.ids, self.schedule, stops, device=self.device)
                    push(i, r.tokens, True)
                    results.append(r)
        for j, r in zip(jobs, results):
            loop.call_soon_threadsafe(j.queue.put_nowait, ("end", r.finish, r.steps))


class Batcher:
    def __init__(self, model: Model, max_batch: int, window_s: float) -> None:
        self.model = model
        self.max_batch = max_batch if isinstance(model.schedule, D.LowConfidenceSchedule) else 1
        self.window_s = window_s
        self.queue: asyncio.Queue = asyncio.Queue()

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
                await asyncio.to_thread(self.model.run, batch, loop)
            except Exception as e:  # noqa: BLE001 -- surface to every waiting request
                for j in batch:
                    j.queue.put_nowait(("error", str(e), None))


def build_app(args) -> FastAPI:
    state: dict = {}
    schedule = D.schedule_from_dict(json.loads(args.schedule))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        model = await asyncio.to_thread(Model, src, schedule, trust_remote_code=args.trust_remote_code,
                                        dtype=args.dtype)
        state["model"] = model
        state["batcher"] = Batcher(model, args.max_batch, args.batch_window_ms / 1000)
        task = asyncio.create_task(state["batcher"].run())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "batcher" in state else Response(status_code=503, content="loading")

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": args.served_model_name, "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(body: dict):
        model: Model = state["model"]
        prompt = body.get("prompt") or ""
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        ids = model.tokenizer(prompt, add_special_tokens=False).input_ids
        stops = frozenset(int(s) for s in (body.get("stop_token_ids") or args.stop_token_ids))
        job = Job(ids=ids, stops=stops)
        await state["batcher"].queue.put(job)
        rid, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())
        name = body.get("model") or args.served_model_name

        def frame(text: str, tids: list[int], finish: str | None, usage: dict | None = None,
                  steps: list | None = None) -> dict:
            out = {"id": rid, "object": "text_completion", "created": created, "model": name,
                   "choices": [{"index": 0, "text": text, "token_ids": tids, "finish_reason": finish}]}
            if usage is not None:
                out["usage"] = usage
            if steps is not None:
                out["hls_denoising"] = {"steps": steps}
            return out

        async def events():
            """(delta, token ids, finish, steps) per stream chunk: one chunk per token as soon as it is
            final, then a last chunk with no token carrying finish_reason and the trajectory."""
            emitted: list[int] = []
            shown = ""
            while True:
                kind, a, b = await job.queue.get()
                if kind == "error":
                    yield None, a
                    return
                if kind == "token":
                    emitted.append(a)
                    text = model.tokenizer.decode([t for t in emitted if t not in stops], skip_special_tokens=False)
                    delta = ""
                    # Hold back a trailing partial UTF-8 sequence until its bytes complete it.
                    if b or not text.endswith("�"):
                        delta, shown = text[len(shown):], text
                    yield (delta, [a], None, None), emitted
                    continue
                yield ("", [], a, b), emitted
                return

        usage = lambda n: {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}  # noqa: E731
        if body.get("stream"):
            async def sse():
                async for item, extra in events():
                    if item is None:
                        yield f"data: {json.dumps({'error': {'message': extra}})}\n\n"
                        break
                    delta, tids, finish, steps = item
                    yield f"data: {json.dumps(frame(delta, tids, finish, usage(len(extra)) if finish else None, steps))}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        text, all_ids, finish, steps = "", [], "length", []
        async for item, extra in events():
            if item is None:
                return JSONResponse({"error": {"message": extra}}, status_code=500)
            text += item[0]
            all_ids += item[1]
            if item[2]:
                finish, steps = item[2], item[3]
        return frame(text, all_ids, finish, usage(len(all_ids)), steps)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--served-model-name", default="served-model")
    ap.add_argument("--schedule", required=True, help="the pinned schedule as JSON (denoise.py)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--batch-window-ms", type=float, default=5.0)
    ap.add_argument("--stop-token-ids", type=lambda s: [int(x) for x in s.split(",") if x], default=[])
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
