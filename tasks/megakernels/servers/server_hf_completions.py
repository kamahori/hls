"""The transformers baseline for LLMs no vLLM release serves, behind ``/v1/completions``.

Speaks ``OpenAICompletionProtocol`` as stock vLLM does: a raw ``prompt`` (tokenized with
``add_special_tokens=False``), greedy decoding of the raw logits, ``stop_token_ids`` honoured
and kept in ``token_ids`` but not in the text, and, when ``stream`` is set, one SSE chunk per
token carrying its ``token_ids``, then a final chunk with ``finish_reason`` and ``usage``.

Requests that arrive together are decoded together: a collector waits up to
``--batch-window-ms`` for up to ``--max-batch`` requests and runs those with the same token cap
as one left-padded ``generate`` batch, streaming each step's tokens to their requests as they
are produced (a static batch: a request that arrives while one runs waits for the next). That is
the stock transformers path, which is what serves these architectures today; the task's score is
the submission's latency against it.

Loads ``$HLS_WEIGHTS_DIR`` with ``trust_remote_code`` when ``--trust-remote-code`` is passed, an
encoder-decoder through ``AutoModelForSeq2SeqLM`` (the prompt is the encoder input), and a
quantized checkpoint dequantized exactly as the reference loads it
(``tasks.megakernels.common.quant``, which the image holds beside this file).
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

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
for _root in (_HERE.parents[2], Path("/opt/hls-src")):
    if (_root / "tasks" / "megakernels" / "common" / "quant.py").is_file():
        sys.path.insert(0, str(_root))
        break


@dataclass
class Job:
    ids: list[int]
    cap: int
    stops: frozenset[int]
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)


class Model:
    def __init__(self, src: str, *, trust_remote_code: bool, dtype: str) -> None:
        import torch  # type: ignore[import-untyped]
        import transformers  # type: ignore[import-untyped]
        from transformers import AutoConfig, AutoTokenizer  # type: ignore[import-untyped]

        remote = {"trust_remote_code": True} if trust_remote_code else {}
        if trust_remote_code:
            try:
                from tasks.megakernels.common.remote_compat import install
            except ImportError:  # the baseline image holds remote_compat.py beside this file
                from remote_compat import install  # type: ignore[no-redef]
            install()
        config = AutoConfig.from_pretrained(src, local_files_only=True, **remote)
        self.encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))
        try:
            from tasks.megakernels.common.quant import dequantize_kwargs
        except ImportError:  # the baseline image holds quant.py beside this file
            from quant import dequantize_kwargs  # type: ignore[no-redef]
        extra = dequantize_kwargs(src, config)
        auto = transformers.AutoModelForSeq2SeqLM if self.encoder_decoder else transformers.AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True, **remote)
        self.model = auto.from_pretrained(src, local_files_only=True, dtype=getattr(torch, dtype),
                                          **remote, **extra)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        self.pad_id = int(pad)

    def run(self, jobs: list[Job], loop: asyncio.AbstractEventLoop) -> None:
        """Decode *jobs* (one token cap) as one batch, pushing each step's tokens to their queues."""
        import torch  # type: ignore[import-untyped]
        from transformers.generation.streamers import BaseStreamer  # type: ignore[import-untyped]

        width = max(len(j.ids) for j in jobs)
        ids = torch.full((len(jobs), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(jobs), width), dtype=torch.long)
        for i, j in enumerate(jobs):  # left padding: every row's last prompt token is aligned
            ids[i, width - len(j.ids):] = torch.tensor(j.ids)
            mask[i, width - len(j.ids):] = 1
        done = [False] * len(jobs)
        counts = [0] * len(jobs)
        encoder_decoder = self.encoder_decoder

        class Streamer(BaseStreamer):
            def __init__(self) -> None:
                self.prompt_seen = False

            def put(self, value) -> None:
                # The first call is the prompt (or, for an encoder-decoder, the decoder start).
                if not self.prompt_seen:
                    self.prompt_seen = True
                    return
                for i, tok in enumerate(value.reshape(-1).tolist()):
                    if done[i]:
                        continue
                    counts[i] += 1
                    finished = tok in jobs[i].stops or counts[i] >= jobs[i].cap
                    loop.call_soon_threadsafe(jobs[i].queue.put_nowait, ("token", int(tok), finished))
                    if finished:
                        done[i] = True

            def end(self) -> None:
                for i, j in enumerate(jobs):
                    if not done[i]:
                        done[i] = True
                        loop.call_soon_threadsafe(j.queue.put_nowait, ("end", None, True))

        stops = sorted({s for j in jobs for s in j.stops})
        kwargs = dict(max_new_tokens=jobs[0].cap, do_sample=False, num_beams=1, repetition_penalty=1.0,
                      temperature=None, top_p=None, top_k=None, pad_token_id=self.pad_id,
                      eos_token_id=stops or None, streamer=Streamer())
        if not encoder_decoder:
            kwargs["use_cache"] = True
        with torch.inference_mode():
            self.model.generate(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), **kwargs)


class Batcher:
    def __init__(self, model: Model, max_batch: int, window_s: float) -> None:
        self.model = model
        self.max_batch = max_batch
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
            by_cap: dict[int, list[Job]] = {}
            for job in batch:
                by_cap.setdefault(job.cap, []).append(job)
            for jobs in by_cap.values():
                try:
                    await asyncio.to_thread(self.model.run, jobs, loop)
                except Exception as e:  # noqa: BLE001 -- surface to every waiting request
                    for j in jobs:
                        j.queue.put_nowait(("error", str(e), True))


def build_app(args) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        model = await asyncio.to_thread(Model, src, trust_remote_code=args.trust_remote_code, dtype=args.dtype)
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
        if model.encoder_decoder and not ids:
            ids = [model.pad_id]
        cap = int(body.get("max_tokens") or args.max_tokens)
        stops = frozenset(int(s) for s in (body.get("stop_token_ids") or args.stop_token_ids))
        job = Job(ids=ids or [model.pad_id], cap=max(1, cap), stops=stops)
        await state["batcher"].queue.put(job)
        rid, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())
        name = body.get("model") or args.served_model_name

        def frame(text: str, tids: list[int], finish: str | None, usage: dict | None = None) -> dict:
            out = {"id": rid, "object": "text_completion", "created": created, "model": name,
                   "choices": [{"index": 0, "text": text, "token_ids": tids, "finish_reason": finish}]}
            if usage is not None:
                out["usage"] = usage
            return out

        async def tokens():
            emitted: list[int] = []
            shown = ""
            while True:
                kind, tok, finished = await job.queue.get()
                if kind == "error":
                    yield None, None, tok
                    return
                delta, tids = "", []
                if kind == "token":
                    emitted.append(tok)
                    tids = [tok]
                    visible = [t for t in emitted if t not in stops]
                    text = model.tokenizer.decode(visible, skip_special_tokens=False)
                    # Hold back a trailing partial UTF-8 sequence until its bytes complete it.
                    if not text.endswith("�") or finished:
                        delta, shown = text[len(shown):], text
                finish = None
                if finished:
                    finish = "stop" if (emitted and emitted[-1] in stops) else "length"
                yield (delta, tids, finish), emitted, None
                if finished:
                    return

        if body.get("stream"):
            async def sse():
                n = 0
                async for item, emitted, err in tokens():
                    if err is not None:
                        yield f"data: {json.dumps({'error': {'message': err}})}\n\n"
                        break
                    delta, tids, finish = item
                    n = len(emitted)
                    usage = ({"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}
                             if finish else None)
                    yield f"data: {json.dumps(frame(delta, tids, finish, usage))}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        text, all_ids, finish = "", [], "length"
        async for item, emitted, err in tokens():
            if err is not None:
                return JSONResponse({"error": {"message": err}}, status_code=500)
            delta, tids, fin = item
            text += delta
            all_ids += tids
            finish = fin or finish
        return frame(text, all_ids, finish, {"prompt_tokens": len(ids), "completion_tokens": len(all_ids),
                                             "total_tokens": len(ids) + len(all_ids)})

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--served-model-name", default="served-model")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--batch-window-ms", type=float, default=5.0)
    ap.add_argument("--stop-token-ids", type=lambda s: [int(x) for x in s.split(",") if x], default=[])
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
