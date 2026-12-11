"""L1 -- ``EmbeddingsProtocol``: the wire of an embedding or reranking server.

Two modes, one request per batch of texts:

``embed`` (``POST /v1/embeddings``): OpenAI's embeddings request, ``input`` a list of texts, and its
reply, ``data[i].embedding`` the vector of text ``i``. A model with more heads than the dense one
(BGE-M3) is asked for them by name in ``heads``, with the request's ``query``: each ``data[i]`` then
also carries ``sparse`` (the text's lexical weights, ``{"<token id>": weight}``) and
``colbert_score`` (the late-interaction score of the query against the text).

``score`` (``POST /v1/rerank``): a query and documents, the shape vLLM, Jina and Cohere rerank
endpoints share; ``results[j]`` carries ``index`` and ``relevance_score`` of a document.

The request's texts are the envelope's ``TextPayload`` parts in order; in ``score`` mode and for an
``embed`` request with heads beyond ``dense``, the first is the query and the rest the texts (or
documents). The reply decodes into one ``EmbeddingPayload``.
"""

from __future__ import annotations

import json
import math
from typing import ClassVar, Literal

import jinja2
from pydantic import model_validator

from hls.core.embedding import EmbeddingPayload
from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import Envelope, TextPayload
from hls.spec.wire import WireProtocol

HEADS = ("dense", "sparse", "colbert")

_BRIEF = """\
### POST {{ path }}
{% if mode == "embed" %}
Accept an OpenAI embeddings request and return one embedding per input text, in input order.
Every text is embedded on its own (no text is truncated, joined with another or padded into
another's result); `encoding_format` is always `"float"`.
{% if multi %}
The request also names the model's other heads in `heads` and carries a `query`. For every
input text, return beside its dense `embedding`:

- `sparse`: the text's lexical weights, one entry per distinct token id of the text (as a
  string key) with a positive weight, special tokens excluded;
- `colbert_score`: the late-interaction score of the query against the text, the mean over the
  query's token vectors of their largest dot product with the text's token vectors (both sides'
  multi-vectors normalized, as the checkpoint's own encoder computes them).
{% endif %}
{% else %}
Accept a rerank request: a `query` and a list of `documents`. Return one relevance score per
document, the probability the checkpoint assigns to the document answering the query. Each
document is scored on its own, on the token ids of `query` followed by the token ids of the
document, with no other token added (the texts already carry the checkpoint's prompt template).
{% endif %}

Request:
```json
{{ request }}
```
Response:
```json
{{ response }}
```
"""


class EmbeddingsProtocol(WireProtocol):
    """JSON codec of ``/v1/embeddings`` (``mode="embed"``) and ``/v1/rerank`` (``mode="score"``)."""

    model: str = "served-model"
    mode: Literal["embed", "score"] = "embed"
    #: The heads an ``embed`` request asks for. ``("dense",)`` is a plain OpenAI request.
    heads: tuple[str, ...] = ("dense",)

    #: Nothing here is a generated token.
    emits_token_ids: ClassVar[bool] = False

    @model_validator(mode="after")
    def _check_heads(self) -> "EmbeddingsProtocol":
        if not self.heads or "dense" not in self.heads or any(h not in HEADS for h in self.heads):
            raise ValueError(f"heads must include 'dense' and be among {HEADS}, got {self.heads}")
        if self.mode == "score" and self.heads != ("dense",):
            raise ValueError("a score-mode protocol takes no heads")
        return self

    @property
    def multi(self) -> bool:
        """Whether an ``embed`` request carries a query and asks for the extra heads."""
        return self.mode == "embed" and self.heads != ("dense",)

    @property
    def path(self) -> str:
        return "/v1/embeddings" if self.mode == "embed" else "/v1/rerank"

    @staticmethod
    def _texts(env: Envelope) -> list[str]:
        return [p.text for p in env.contents if isinstance(p, TextPayload)]

    def encode_request(self, env: Envelope, *, stream: bool = False) -> dict:
        if stream:
            raise ValueError("EmbeddingsProtocol does not stream")
        texts = self._texts(env)
        if self.mode == "score":
            return {"model": self.model, "query": texts[0] if texts else "", "documents": texts[1:]}
        if self.multi:
            return {"model": self.model, "input": texts[1:], "encoding_format": "float",
                    "heads": list(self.heads), "query": texts[0] if texts else ""}
        return {"model": self.model, "input": texts, "encoding_format": "float"}

    # -- replies ------------------------------------------------------------

    @staticmethod
    def _number(value: object, where: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ArtifactProtocolError(f"{where} is not a number: {value!r:.40}")
        x = float(value)
        if not math.isfinite(x):
            raise ArtifactProtocolError(f"{where} is not finite: {value!r:.40}")
        return x

    @classmethod
    def _ordered(cls, items: object, key: str) -> list[dict]:
        """A reply's list of per-item objects in index order, refusing gaps and repeats."""
        if not isinstance(items, list) or not items:
            raise ArtifactProtocolError(f"reply '{key}' is not a non-empty list")
        by_index: dict[int, dict] = {}
        for item in items:
            if not isinstance(item, dict):
                raise ArtifactProtocolError(f"an entry of '{key}' is not an object: {item!r:.60}")
            idx = item.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise ArtifactProtocolError(f"an entry of '{key}' has no integer index: {idx!r:.40}")
            if idx in by_index:
                raise ArtifactProtocolError(f"'{key}' repeats index {idx}")
            by_index[idx] = item
        if sorted(by_index) != list(range(len(by_index))):
            raise ArtifactProtocolError(f"'{key}' indices are not 0..{len(by_index) - 1}")
        return [by_index[i] for i in range(len(by_index))]

    def decode_response(self, data: dict, request_id: str) -> Envelope:
        if not isinstance(data, dict):
            raise ArtifactProtocolError(f"reply is not a JSON object: {type(data).__name__}")
        if self.mode == "score":
            rows = self._ordered(data.get("results"), "results")
            scores = [self._number(r.get("relevance_score"), f"results[{i}].relevance_score")
                      for i, r in enumerate(rows)]
            payload = EmbeddingPayload(scores=scores)
            return Envelope(request_id=request_id, contents=[payload])
        rows = self._ordered(data.get("data"), "data")
        dense: list[list[float]] = []
        sparse: list[dict[str, float]] = []
        multi: list[float] = []
        width = None
        for i, row in enumerate(rows):
            vec = row.get("embedding")
            if not isinstance(vec, list) or not vec:
                raise ArtifactProtocolError(f"data[{i}].embedding is not a non-empty list of numbers")
            if width is None:
                width = len(vec)
            elif len(vec) != width:
                raise ArtifactProtocolError(f"data[{i}].embedding has {len(vec)} dimensions, data[0] {width}")
            dense.append([self._number(x, f"data[{i}].embedding") for x in vec])
            if "sparse" in self.heads:
                weights = row.get("sparse")
                if not isinstance(weights, dict):
                    raise ArtifactProtocolError(f"data[{i}].sparse is not an object of token id -> weight")
                clean: dict[str, float] = {}
                for k, w in weights.items():
                    if not str(k).isdigit():
                        raise ArtifactProtocolError(f"data[{i}].sparse key {k!r:.20} is not a token id")
                    clean[str(int(k))] = self._number(w, f"data[{i}].sparse[{k}]")
                sparse.append(clean)
            if "colbert" in self.heads:
                multi.append(self._number(row.get("colbert_score"), f"data[{i}].colbert_score"))
        payload = EmbeddingPayload(dense=dense, sparse=sparse if "sparse" in self.heads else None,
                                   multi_scores=multi if "colbert" in self.heads else None)
        return Envelope(request_id=request_id, contents=[payload])

    # -- brief ----------------------------------------------------------------

    def probe_request(self) -> dict:
        return self.encode_request(Envelope(request_id="probe", contents=[TextPayload(text="probe"),
                                                                           TextPayload(text="probe")]))

    def body_schema(self) -> dict:
        if self.mode == "score":
            request = {"model": self.model, "query": "<query>", "documents": ["<document 0>", "<document 1>"]}
            response = {"results": [{"index": 0, "relevance_score": 0.93}, {"index": 1, "relevance_score": 0.02}]}
            return {"request": request, "response": response}
        request: dict = {"model": self.model, "input": ["<text 0>", "<text 1>"], "encoding_format": "float"}
        item: dict = {"index": 0, "embedding": [0.0123, -0.0456, "..."]}
        if self.multi:
            request.update(heads=list(self.heads), query="<query>")
            item.update(sparse={"6": 0.12, "2814": 0.31}, colbert_score=0.47)
        return {"request": request, "response": {"data": [item, {**item, "index": 1}]}}

    def brief_section(self, *, path: str, streaming: bool = False) -> str:
        schema = self.body_schema()
        return jinja2.Template(_BRIEF, trim_blocks=True, lstrip_blocks=True).render(
            path=path, mode=self.mode, multi=self.multi,
            request=json.dumps(schema["request"], indent=2), response=json.dumps(schema["response"], indent=2))


__all__ = ["HEADS", "EmbeddingsProtocol"]
