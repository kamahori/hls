"""L0 -- the ``embedding`` payload: what an embedding or reranking server returns.

One reply covers every text of its request, in request order:

- ``dense``: one vector per text (a sentence embedding);
- ``sparse``: one lexical weight map per text, token id (as a string, the JSON key) -> weight, for a
  model with a sparse head (BGE-M3);
- ``multi_scores``: one late-interaction (ColBERT) score per text against the request's query, for a
  model with a multi-vector head (BGE-M3). The vectors themselves stay on the server: a reply of
  every token's vector would be gigabytes of JSON per drive, while the score still depends on every
  one of them;
- ``scores``: one relevance score per document, for a reranker.

Fields a request did not ask for are None. Registered under the modality ``embedding`` so traces and
the reference's answers round-trip through ``Envelope`` like any other payload.
"""

from __future__ import annotations

from hls.core.payloads import Payload, register_payload


@register_payload("embedding")
class EmbeddingPayload(Payload):
    modality: str = "embedding"
    dense: list[list[float]] | None = None
    sparse: list[dict[str, float]] | None = None
    multi_scores: list[float] | None = None
    scores: list[float] | None = None

    def count(self) -> int:
        """How many texts (or documents) the reply covers: the length of its first populated field."""
        for field in (self.dense, self.sparse, self.multi_scores, self.scores):
            if field is not None:
                return len(field)
        return 0


__all__ = ["EmbeddingPayload"]
