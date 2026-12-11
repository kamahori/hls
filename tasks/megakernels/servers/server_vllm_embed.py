"""The megakernel embedding tasks' vLLM baseline: vLLM's pooling runner behind the tasks' wire.

Serves ``EmbeddingsProtocol`` (``hls.spec.embeddings``): ``POST /v1/embeddings`` (dense vectors, and
for BGE-M3 the sparse lexical weights and the late-interaction score against the request's query) and
``POST /v1/rerank`` (Qwen3-Reranker relevance). One ``vllm.LLM`` in this process does the model work;
a request's texts go to it as one batch, so vLLM schedules them together as it would a stream of
requests.

- Dense: ``LLM.embed`` with the checkpoint's own pooling (vLLM reads ``modules.json``).
- BGE-M3 (``--heads dense,sparse,colbert``): the checkpoint is loaded as ``BgeM3EmbeddingModel``;
  ``token_classify`` gives each token's lexical weight (kept per distinct token id, its largest,
  special tokens dropped) and ``token_embed`` each token's multi-vector, from which the score of the
  query against the text is the mean over query tokens of their best dot product.
- Rerank (``--mode score``): the checkpoint as ``Qwen3ForSequenceClassification`` over the "no" and
  "yes" logits; each document scored on the query's token ids followed by its own.

Weights load from ``$HLS_WEIGHTS_DIR`` (or ``--model``). ``hls baseline-credit`` drives it.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import threading

import uvicorn
from fastapi import FastAPI, Response


class Engine:
    def __init__(self, src: str, mode: str, heads: tuple[str, ...], max_model_len: int | None,
                 quantization: str | None, gpu_memory_utilization: float) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        self.mode, self.heads = mode, heads
        self.tok = AutoTokenizer.from_pretrained(src)
        kwargs: dict = dict(model=src, runner="pooling", dtype="auto", gpu_memory_utilization=gpu_memory_utilization,
                            enforce_eager=False)
        if max_model_len:
            kwargs["max_model_len"] = max_model_len
        if quantization:
            kwargs["quantization"] = quantization
        if mode == "score":
            kwargs["hf_overrides"] = {"architectures": ["Qwen3ForSequenceClassification"],
                                      "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": True}
        elif heads != ("dense",):
            kwargs["hf_overrides"] = {"architectures": ["BgeM3EmbeddingModel"]}
        # vLLM serves one pooling task per engine: a multi-head model gets an engine per head, sharing the GPU.
        tasks = {"dense": "embed", "sparse": "token_classify", "colbert": "token_embed"}
        if heads == ("dense",):
            self.llms = {"embed": LLM(**kwargs)}
        else:
            share = gpu_memory_utilization / len(heads)
            self.llms = {tasks[h]: LLM(**{**kwargs, "gpu_memory_utilization": share, "pooler_config": {"task": tasks[h]}})
                         for h in heads}
        self.llm = next(iter(self.llms.values()))
        self.unused = {i for i in (self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id,
                                   self.tok.unk_token_id) if i is not None}
        self.lock = threading.Lock()

    @staticmethod
    def _tensor(out):
        import torch

        data = getattr(out.outputs, "data", None)
        if data is None:
            data = getattr(out.outputs, "embedding", None)
        return data if isinstance(data, torch.Tensor) else torch.tensor(data)

    def embed(self, texts: list[str], query: str | None) -> list[dict]:
        import torch
        from vllm.inputs import TokensPrompt

        ids = [self.tok(t)["input_ids"] for t in texts]
        prompts = [TokensPrompt(prompt_token_ids=i) for i in ids]
        with self.lock:
            dense = [o.outputs.embedding for o in self.llms["embed"].embed(prompts, use_tqdm=False)]
            rows = [{"index": i, "embedding": list(map(float, v))} for i, v in enumerate(dense)]
            if "sparse" in self.heads:
                outs = self.llms["token_classify"].encode(prompts, pooling_task="token_classify", use_tqdm=False)
                for row, tids, o in zip(rows, ids, outs):
                    w = self._tensor(o).float().reshape(-1).tolist()
                    if len(w) != len(tids):  # vLLM drops the BOS and EOS positions of the lexical weights
                        tids = [t for t in tids if t not in (self.tok.bos_token_id, self.tok.eos_token_id)]
                    if len(w) != len(tids):
                        raise RuntimeError(f"vLLM returned {len(w)} token weights for {len(tids)} tokens")
                    lex: dict[str, float] = {}
                    for t, x in zip(tids, w):
                        if t in self.unused or x <= 0:
                            continue
                        if x > lex.get(str(t), 0.0):
                            lex[str(t)] = x
                    row["sparse"] = lex
            if "colbert" in self.heads:
                q_ids = self.tok(query or "")["input_ids"]
                outs = self.llms["token_embed"].encode([TokensPrompt(prompt_token_ids=q_ids)] + prompts,
                                                       pooling_task="token_embed", use_tqdm=False)
                vecs = [torch.nn.functional.normalize(self._tensor(o).float(), dim=-1) for o in outs]
                q = vecs[0]
                for row, v in zip(rows, vecs[1:]):
                    row["colbert_score"] = float((q @ v.T).max(dim=1).values.mean())
        return rows

    def rerank(self, query: str, documents: list[str]) -> list[dict]:
        from vllm.inputs import TokensPrompt

        q = self.tok(query, add_special_tokens=False)["input_ids"]
        prompts = [TokensPrompt(prompt_token_ids=q + self.tok(d, add_special_tokens=False)["input_ids"])
                   for d in documents]
        with self.lock:
            outs = self.llm.classify(prompts, use_tqdm=False)
        return [{"index": i, "relevance_score": float(o.outputs.probs[-1])} for i, o in enumerate(outs)]


def build_app(args) -> FastAPI:
    state: dict = {}
    heads = tuple(args.heads.split(","))

    async def load() -> None:
        src = os.environ.get("HLS_WEIGHTS_DIR") or args.model
        state["engine"] = await asyncio.to_thread(Engine, src, args.mode, heads, args.max_model_len,
                                                  args.quantization, args.gpu_memory_utilization)

    app = FastAPI(on_startup=[load])

    @app.get("/health")
    async def health():
        return {"status": "ok"} if "engine" in state else Response(status_code=503, content="loading")

    @app.post("/v1/embeddings")
    async def embeddings(body: dict):
        texts = body.get("input") or []
        if isinstance(texts, str):
            texts = [texts]
        rows = await asyncio.to_thread(state["engine"].embed, list(texts), body.get("query"))
        return {"object": "list", "data": rows, "model": body.get("model")}

    @app.post("/v1/rerank")
    async def rerank(body: dict):
        rows = await asyncio.to_thread(state["engine"].rerank, body.get("query") or "", list(body.get("documents") or []))
        return {"results": rows, "model": body.get("model")}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model", default=os.environ.get("HLS_BASELINE_MODEL", ""))
    ap.add_argument("--mode", choices=("embed", "score"), default="embed")
    ap.add_argument("--heads", default="dense")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args, _ = ap.parse_known_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
