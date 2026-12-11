"""``EmbeddingAgreementVerifier``: an embedding or reranking server against its reference.

Each request's reply is held to the reference's reply to the same request, field by field:

- ``dense``: every text's cosine similarity to the reference's vector is at least ``min_cosine``
  (cosine, so a server may return the vector at any norm, as the stacks disagree on normalizing);
- ``sparse``: every text's lexical weights, as sparse vectors over token ids, have cosine at least
  ``min_sparse_cosine`` to the reference's;
- ``multi_scores`` (late-interaction scores) and ``scores`` (reranker relevance): every score within
  ``score_atol`` of the reference's.

Beside the per-text bars, the run is held to the reference's **retrieval order**, which a per-text
bar alone does not pin (a small error can still reorder near neighbours):

- for dense vectors, each text's ``top_k`` nearest other texts of the whole run, by the server's
  vectors and by the reference's, must overlap by at least ``min_topk_agreement`` on average;
- for scores, every pair of documents of a request whose reference scores differ by more than
  ``score_atol`` must be ordered the same way.

Every reply must also cover exactly the texts its request sent. A missing field, a wrong count or a
miss on any bar fails that request, and the run passes only when every request does and the
retrieval agreement holds.
"""

from __future__ import annotations

import math
from typing import ClassVar

from hls.core.capabilities import Generate
from hls.core.embedding import EmbeddingPayload
from hls.core.verdict import Verdict
from hls.reference.references import Reference
from hls.verify.base import ArtifactRollout, EngineAccessor, Verifier


def _cos(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else (1.0 if na == nb == 0 else 0.0)


def _sparse_cos(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(w * b.get(k, 0.0) for k, w in a.items())
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else (1.0 if na == nb == 0 else 0.0)


def _payload(env) -> EmbeddingPayload | None:
    if env is None:
        return None
    for p in env.contents:
        if isinstance(p, EmbeddingPayload):
            return p
    return None


def _topk_agreement(art: list[list[float]], ref: list[list[float]], k: int) -> float:
    """Mean overlap of each vector's ``k`` nearest others (by cosine) under *art* and *ref*."""
    import numpy as np

    a, r = np.asarray(art, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    n = len(a)
    k = min(k, n - 1)
    if k < 1:
        return 1.0
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-30)
    sa, sr = a @ a.T, r @ r.T
    np.fill_diagonal(sa, -np.inf)
    np.fill_diagonal(sr, -np.inf)
    ta = np.argpartition(-sa, k - 1, axis=1)[:, :k]
    tr = np.argpartition(-sr, k - 1, axis=1)[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ta.tolist(), tr.tolist())]))


class EmbeddingAgreementVerifier(Verifier):
    """Per-text cosine / score bars and run-level retrieval agreement against the reference."""

    reference: Reference
    min_cosine: float = 0.999
    min_sparse_cosine: float = 0.99
    #: Absolute tolerance on late-interaction and relevance scores.
    score_atol: float = 0.02
    top_k: int = 10
    min_topk_agreement: float = 0.9

    requires = frozenset({Generate})
    accepts: ClassVar[frozenset[str]] = frozenset({"embedding"})

    def _check(self, art: EmbeddingPayload | None, ref: EmbeddingPayload) -> tuple[bool, dict, str | None]:
        if art is None:
            return False, {}, "the reply carries no embedding payload"
        if art.count() != ref.count():
            return False, {"count": art.count(), "expected": ref.count()}, (
                f"the reply covers {art.count()} texts, the request sent {ref.count()}")
        diag: dict = {}
        why: list[str] = []
        if ref.dense is not None:
            if art.dense is None:
                return False, diag, "the reply carries no dense embeddings"
            cos = [_cos(x, y) for x, y in zip(art.dense, ref.dense)]
            diag["min_cosine"] = min(cos)
            if min(cos) < self.min_cosine:
                why.append(f"dense cosine {min(cos):.6f} < {self.min_cosine}")
        if ref.sparse is not None:
            if art.sparse is None:
                return False, diag, "the reply carries no sparse weights"
            cos = [_sparse_cos(x, y) for x, y in zip(art.sparse, ref.sparse)]
            diag["min_sparse_cosine"] = min(cos)
            if min(cos) < self.min_sparse_cosine:
                why.append(f"sparse cosine {min(cos):.6f} < {self.min_sparse_cosine}")
        for name in ("multi_scores", "scores"):
            want = getattr(ref, name)
            if want is None:
                continue
            got = getattr(art, name)
            if got is None:
                return False, diag, f"the reply carries no {name}"
            err = max(abs(x - y) for x, y in zip(got, want))
            diag[f"max_{name}_error"] = err
            if err > self.score_atol:
                why.append(f"{name} off by {err:.5f} > {self.score_atol}")
            inversions = sum(1 for i in range(len(want)) for j in range(len(want))
                             if want[i] - want[j] > self.score_atol and got[i] <= got[j])
            diag[f"{name}_inversions"] = inversions
            if inversions:
                why.append(f"{inversions} {name} pairs ordered against the reference")
        return not why, diag, "; ".join(why) or None

    async def verify(self, engine: EngineAccessor) -> Verdict:
        events = engine[ArtifactRollout]
        ref_outs = await engine[Generate]([e.input for e in events])
        per_event: dict[str, bool] = {}
        diags: dict[str, dict] = {}
        rationale: dict[str, str] = {}
        art_vecs: list[list[float]] = []
        ref_vecs: list[list[float]] = []
        for ev, ro in zip(events, ref_outs):
            ref = _payload(ro)
            if ref is None:
                raise RuntimeError(f"the reference returned no embedding payload for {ev.request_id}")
            art = _payload(ev.response.output) if ev.response is not None else None
            ok, diag, why = self._check(art, ref)
            per_event[ev.request_id] = ok
            diags[ev.request_id] = diag
            if why:
                rationale[ev.request_id] = why
            if ok and ref.dense is not None and art is not None and art.dense is not None:
                art_vecs += art.dense
                ref_vecs += ref.dense
        agreement = _topk_agreement(art_vecs, ref_vecs, self.top_k) if ref_vecs else 1.0
        passed = bool(per_event) and all(per_event.values()) and agreement >= self.min_topk_agreement
        return Verdict(passed=passed, per_event=per_event,
                       diagnostics={"topk_agreement": agreement, "top_k": self.top_k,
                                    "failed_requests": sum(not v for v in per_event.values()),
                                    "min_cosine": self.min_cosine, "score_atol": self.score_atol},
                       event_diagnostics=diags, event_rationale=rationale)


__all__ = ["EmbeddingAgreementVerifier"]
