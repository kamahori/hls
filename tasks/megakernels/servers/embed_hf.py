"""The transformers embedding and reranking computation the megakernel embedding tasks grade against.

``Embedder(src)`` loads a checkpoint snapshot as sentence-transformers describes it (``modules.json``:
the transformer, its pooling -- CLS, mean or last token -- and whether it normalizes), at the
checkpoint's own precision, and adds the heads a checkpoint ships beside its body: BGE-M3's
``sparse_linear.pt`` (lexical weights) and ``colbert_linear.pt`` (multi-vectors), computed as
FlagEmbedding's ``BGEM3FlagModel`` computes them. ``Reranker(src)`` scores a query-document pair the
way Qwen3-Reranker's model card does: the token ids of the query text followed by those of the
document text, and the probability of "yes" against "no" at the last position.

No sentence-transformers or FlagEmbedding import: only torch and transformers, so the reference image
needs nothing past the media reference's packages.
"""

from __future__ import annotations

import json
from pathlib import Path


def _device():
    import torch  # type: ignore[import-untyped]

    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    """Dense (and, for BGE-M3, sparse and multi-vector) embeddings of texts, one padded batch at a time."""

    def __init__(self, src: str, device: str | None = None) -> None:
        import torch  # type: ignore[import-untyped]
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]

        self.src = Path(src)
        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
        self.model = AutoModel.from_pretrained(src, dtype="auto", local_files_only=True).to(self.device).eval()
        modules = json.loads((self.src / "modules.json").read_text()) if (self.src / "modules.json").is_file() else []
        self.normalize = any(m.get("type", "").endswith("Normalize") for m in modules)
        pooling = next((m for m in modules if m.get("type", "").endswith("Pooling")), None)
        cfg = json.loads((self.src / pooling["path"] / "config.json").read_text()) if pooling else {}
        self.pooling = ("last" if cfg.get("pooling_mode_lasttoken") else
                        "mean" if cfg.get("pooling_mode_mean_tokens") else "cls")
        self.sparse_linear = self.colbert_linear = None
        dtype = self.model.dtype
        for name in ("sparse_linear", "colbert_linear"):
            path = self.src / f"{name}.pt"
            if path.is_file():
                state = torch.load(path, map_location="cpu", weights_only=True)
                out_dim, in_dim = state["weight"].shape
                layer = torch.nn.Linear(in_dim, out_dim)
                layer.load_state_dict(state)
                setattr(self, name, layer.to(self.device, dtype).eval())
        # The tokens BGE-M3 leaves out of a text's lexical weights.
        self.unused = {i for i in (self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id,
                                   self.tok.unk_token_id) if i is not None}

    def _forward(self, texts: list[str]):
        import torch  # type: ignore[import-untyped]

        side = self.tok.padding_side
        self.tok.padding_side = "left" if self.pooling == "last" else "right"
        try:
            enc = self.tok(texts, padding=True, truncation=False, return_tensors="pt").to(self.device)
        finally:
            self.tok.padding_side = side
        kwargs = dict(enc)
        if self.pooling == "last":
            # Left padding: count positions from each text's own first token, as unpadded.
            kwargs["position_ids"] = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            hidden = self.model(**kwargs).last_hidden_state
        return enc, hidden

    def _pool(self, enc, hidden):
        import torch  # type: ignore[import-untyped]

        mask = enc["attention_mask"]
        if self.pooling == "cls":
            out = hidden[:, 0]
        elif self.pooling == "last":
            out = hidden[:, -1]  # left-padded: the last position is every text's last token
        else:
            m = mask.unsqueeze(-1).to(hidden.dtype)
            out = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
        out = out.float()
        if self.normalize:
            out = torch.nn.functional.normalize(out, dim=-1)
        return out

    def embed(self, texts: list[str], heads: tuple[str, ...] = ("dense",), query: str | None = None) -> dict:
        """``{"dense": [...], "sparse": [...], "colbert_score": [...]}`` of *texts* (the heads asked for)."""
        import torch  # type: ignore[import-untyped]

        enc, hidden = self._forward(texts)
        out: dict = {"dense": self._pool(enc, hidden).cpu().tolist()}
        if "sparse" in heads:
            if self.sparse_linear is None:
                raise ValueError(f"{self.src} has no sparse head")
            with torch.inference_mode():
                weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float().cpu()
            sparse = []
            for ids, w, m in zip(enc["input_ids"].cpu().tolist(), weights.tolist(), enc["attention_mask"].cpu().tolist()):
                lex: dict[str, float] = {}
                for tid, x, on in zip(ids, w, m):
                    if not on or tid in self.unused or x <= 0:
                        continue
                    key = str(tid)
                    if x > lex.get(key, 0.0):
                        lex[key] = x
                sparse.append(lex)
            out["sparse"] = sparse
        if "colbert" in heads:
            if self.colbert_linear is None or query is None:
                raise ValueError(f"{self.src} has no multi-vector head, or the request carries no query")
            q_vecs = self.colbert([query])[0]
            out["colbert_score"] = [float((q_vecs @ v.T).max(dim=1).values.mean()) for v in self.colbert(texts, enc, hidden)]
        return out

    def colbert(self, texts: list[str], enc=None, hidden=None) -> list:
        """Each text's normalized multi-vectors (every token after the first, padding dropped)."""
        import torch  # type: ignore[import-untyped]

        if enc is None:
            enc, hidden = self._forward(texts)
        with torch.inference_mode():
            vecs = self.colbert_linear(hidden[:, 1:]).float()  # type: ignore[misc]
        mask = enc["attention_mask"][:, 1:].bool()
        return [torch.nn.functional.normalize(v[m], dim=-1) for v, m in zip(vecs, mask)]


class Reranker:
    """Qwen3-Reranker relevance: P("yes") against "no" after the query's and the document's token ids."""

    def __init__(self, src: str, device: str | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(src, dtype="auto", local_files_only=True).to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def pair_ids(self, query: str, document: str) -> list[int]:
        return (self.tok(query, add_special_tokens=False)["input_ids"]
                + self.tok(document, add_special_tokens=False)["input_ids"])

    def score(self, query: str, documents: list[str], batch_size: int = 8) -> list[float]:
        import torch  # type: ignore[import-untyped]

        rows = [self.pair_ids(query, d) for d in documents]
        out: list[float] = []
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        for s in range(0, len(rows), batch_size):
            chunk = rows[s:s + batch_size]
            width = max(len(r) for r in chunk)
            ids = torch.tensor([[pad] * (width - len(r)) + r for r in chunk], device=self.device)
            mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in chunk], device=self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask,
                                    position_ids=(mask.cumsum(-1) - 1).clamp(min=0)).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out += torch.softmax(pair, dim=1)[:, 1].cpu().tolist()
        return out


__all__ = ["Embedder", "Reranker"]
