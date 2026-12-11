"""The ``embedding`` kind: an embedding or reranking model served end to end over ``EmbeddingsProtocol``.

An embedding bundle is one config of a text encoder: what one request carries, ``bl=BxL`` (B texts of
L tokens each, embedded as one request) or ``pairs=BxL`` for a reranker (a query and B documents, each
pair about L tokens), and for BGE-M3 which ``heads`` it returns (``dense`` alone, or ``all``: dense,
sparse lexical weights and the late-interaction score against the request's query). ``prec=fp8``
asks for the model served with FP8 weights (vLLM's dynamic FP8 for the baseline) against the
checkpoint-precision reference.

- **Wire**: HLS's ``EmbeddingsProtocol`` (``hls.spec.embeddings``), OpenAI's ``/v1/embeddings`` and
  the common ``/v1/rerank`` shape.
- **Inputs**: ``TextPairsDataset``, windows of exactly L tokens (the checkpoint's own tokenizer,
  special tokens included) of PG-19 books, the corpus the serve kind decodes, B per request. A
  reranker request's query is a short excerpt of one of its documents, in the checkpoint's own
  prompt template.
- **Correctness**: ``EmbeddingAgreementVerifier`` (``hls.verify.embeddings``) against
  ``HFEmbedReference``, the checkpoint at its own precision in transformers, pooled as its
  sentence-transformers config says (``servers/embed_hf.py``): per-text cosine (and sparse cosine,
  score tolerance) bars plus top-k retrieval agreement over the run.
- **Score**: ``SloLatencyScorer`` on each request's latency (``RequestLatencySLO``) against vLLM's
  pooling runner (``servers/server_vllm_embed.py``) on the same requests: the ``embed_latency`` block.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import model_validator

from hls.artifact.artifact import (AgentProducedArtifact, AgentProducerSpec, Budget, BuildAllocation,
                                   EvaluationAllocation, HighestAvailable)
from hls.core.capabilities import Generate
from hls.core.dataitem import DatasetItem
from hls.core.decode import DecodeConfig, Greedy
from hls.core.embedding import EmbeddingPayload
from hls.core.engine import Engine
from hls.core.faults import DatasetError
from hls.core.model import AcceleratorSpec, Hardware, ModelSpec
from hls.core.payloads import Envelope, TextPayload
from hls.drive.bounds import VerifyPeak, bounds_for
from hls.egress.policy import AccessList, NetworkPolicy
from hls.launch_audit import LaunchBudget
from hls.prompt import ImplementerBrief
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference
from hls.scoring import SloLatencyScorer
from hls.spec.baseline import Baseline
from hls.spec.contracts import RequestResponseContract
from hls.spec.datasets import SOURCE_INDEX, ProvisionedRowsDataset, Split, _tokenizer
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.spec.embeddings import EmbeddingsProtocol
from hls.spec.taskspec import TaskSpec
from hls.spec.tenant import Tenant
from hls.spec.workload import AllAtOnce, NoDelay, RequestLatencySLO, ShortOutputCap, Workload
from hls.verify.embeddings import EmbeddingAgreementVerifier
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY, PG19
from tasks.sample_task.task import (_DENIED_SERVING_FRAMEWORKS, _TOOLCHAIN_REFERENCES_SHA256,
                                    _TOOLCHAIN_UPLOAD_BRIEF)

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset

#: Qwen3-Reranker's prompt (its model card), split where the query ends and the document begins.
RERANK_QUERY = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
                "<Instruct>: Given an excerpt of a book, judge whether the passage contains it\n<Query>: {query}\n")
RERANK_DOCUMENT = "<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
#: Tokens in a reranker's query excerpt, and in a multi-head (BGE-M3 ``all``) request's query.
QUERY_TOKENS = 32
#: The correctness bars by model and precision, (min_cosine, min_sparse_cosine, score_atol, min_topk_agreement),
#: calibrated on a B200: vLLM 0.28's pooling runner against the transformers reference on 16 requests of the
#: largest shape, the bar about twice the measured gap below 1 (``docs/megakernel-tasks-chat.md`` has the
#: figures). A model without an entry gets ``DEFAULT_BARS``.
BARS: dict[tuple[str, str], tuple[float, float, float, float]] = {
    ("minilm_l6", "native"): (0.9999, 0.99, 0.02, 0.95),       # measured min cos 0.999998, top-10 0.9985
    ("gte_modernbert", "native"): (0.9995, 0.99, 0.02, 0.95),  # 0.999988, 0.998
    ("qwen3_embedding_06b", "native"): (0.998, 0.99, 0.02, 0.9),  # bf16: 0.99951, 0.983
    ("qwen3_embedding_06b", "fp8"): (0.97, 0.99, 0.02, 0.85),  # vLLM's dynamic FP8: 0.9817, 0.916
    ("bge_m3", "native"): (0.999, 0.999, 0.01, 0.95),  # dense 0.99983, sparse 0.99997, ColBERT score 0.001, 0.9986
    ("qwen3_reranker_06b", "native"): (0.999, 0.99, 0.06, 0.9),  # bf16: max score error 0.040, no inversion
}
DEFAULT_BARS = (0.999, 0.99, 0.02, 0.9)
#: Requests (test, dev) by tokens per request.
REQUESTS = ((2_048, (256, 16)), (8_192, (128, 16)), (16_384, (64, 8)), (10**9, (32, 8)))
#: Provisional latency budget: a fixed part plus a part per token of the request, per billion parameters.
BUDGET_MS, BUDGET_MS_PER_KTOK_PER_BPARAM = 2.0, 0.05


@dataclass(frozen=True)
class Plan:
    checkpoint: str
    revision: str
    checkpoint_gib: int
    mode: str
    heads: tuple[str, ...]
    texts: int
    length: int
    precision: str
    test: int
    dev: int
    budget_ms: float
    memory_gib: int
    launch_budget: LaunchBudget

    @property
    def multi_heads(self) -> bool:
        return self.heads != ("dense",)


def shape_of(axes: dict) -> tuple[str, int, int]:
    """(mode, texts per request, tokens per text) of a config's axes."""
    key = "pairs" if "pairs" in axes else "bl"
    m = re.fullmatch(r"(\d+)x(\d+)", str(axes.get(key, "")))
    if not m:
        raise ValueError(f"no embedding shape in axes {axes}")
    return ("score" if key == "pairs" else "embed"), int(m.group(1)), int(m.group(2))


def plan(card: ModelCard, bundle: Bundle) -> Plan:
    mode, texts, length = shape_of(bundle.axes)
    heads = ("dense", "sparse", "colbert") if bundle.axes.get("heads") == "all" else ("dense",)
    tokens = texts * length
    test, dev = next(v for limit, v in REQUESTS if tokens <= limit)
    ckpt_gib = math.ceil(card.checkpoint.bytes / 2**30) or 1
    params_b = max(card.checkpoint.bytes / 4e9, 0.05) if card.checkpoint.bytes else 0.5
    budget = BUDGET_MS + BUDGET_MS_PER_KTOK_PER_BPARAM * tokens / 1000 * params_b * 10
    return Plan(checkpoint=card.checkpoint.repo, revision=card.checkpoint.revision or "", checkpoint_gib=ckpt_gib,
                mode=mode, heads=heads, texts=texts, length=length, precision=str(bundle.axes.get("prec", "native")),
                test=test, dev=dev, budget_ms=round(budget, 1), memory_gib=max(64, 4 * ckpt_gib + 32),
                launch_budget=LaunchBudget(per_token=bundle.launch_per_token, per_request=bundle.launch_per_request))


# ---------------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------------
class TextPairsDataset(ProvisionedRowsDataset):
    """Requests of ``texts`` windows of ``length`` tokens each, cut from a document corpus.

    Each book is tokenized with the checkpoint's tokenizer and cut into consecutive windows of
    ``length`` tokens less the special tokens the tokenizer adds, so a text as the server and the
    reference tokenize it is ``length`` tokens (to within the few a decode/re-encode round trip
    moves). The windows are shuffled with a seed and dealt ``texts`` to a row, so a request mixes
    books and a run holds near neighbours (windows of one book) and far ones, which is what the
    retrieval-agreement bar ranks.

    ``query``: ``none`` (plain embedding requests), ``excerpt`` (the first text is a query: the first
    ``query_tokens`` tokens of one of the row's windows; BGE-M3's multi-head requests) or ``rerank``
    (the same excerpt, wrapped in ``query_template``; the windows are documents, wrapped in
    ``document_template``, one of them the excerpt's own window; with one document, it is the
    excerpt's own on every other row and another book's otherwise).
    """

    path: str = PG19[0]
    revision: str = PG19[1]
    source_split: str = "test"
    text_col: str = "text"
    tokenizer_id: str
    tokenizer_revision: str
    texts: int
    length: int
    rows: int
    query: Literal["none", "excerpt", "rerank"] = "none"
    query_tokens: int = QUERY_TOKENS
    query_template: str = "{query}"
    document_template: str = "{document}"
    corpus_seed: int = 0
    #: Requests in flight: one (a request is a batch of texts of its own). Rendering only.
    lanes: Literal[1] = 1

    @model_validator(mode="after")
    def _check(self) -> "TextPairsDataset":
        if self.texts < 1 or self.length < 16 or self.rows < 1:
            raise ValueError("texts >= 1, length >= 16 and rows >= 1 are required")
        return self

    def _budget(self, tok) -> int:
        """Content tokens per window: ``length`` less what the template and special tokens add."""
        if self.query == "rerank":
            overhead = len(tok(self.query_template.format(query="") + self.document_template.format(document=""),
                               add_special_tokens=False)["input_ids"]) + self.query_tokens
        else:
            overhead = tok.num_special_tokens_to_add()
        if self.length - overhead < 8:
            raise DatasetError(f"length {self.length} leaves no room after {overhead} template tokens")
        return self.length - overhead

    def corpus(self) -> "ArrowDataset":
        from datasets import Dataset as ArrowDS
        from datasets import load_dataset

        tok = _tokenizer(self.tokenizer_id, self.tokenizer_revision)
        n = self._budget(tok)
        need = self.rows * self.texts + self.rows  # spare windows: reranker negatives
        raw = load_dataset(self.path, revision=self.revision, split=self.source_split)
        windows: list[tuple[int, list[int]]] = []
        for doc, example in enumerate(raw):
            ids = tok(example[self.text_col], add_special_tokens=False)["input_ids"]
            windows += [(doc, ids[s:s + n]) for s in range(0, len(ids) - n + 1, n)]
            if len(windows) >= 2 * need:
                break
        if len(windows) < need:
            raise DatasetError(f"{self.path}: {len(windows)} windows of {n} tokens, {need} needed")
        rng = random.Random(f"{self.corpus_seed}:{self.length}:{self.texts}")
        rng.shuffle(windows)
        spare = windows[self.rows * self.texts:]
        out: list[dict] = []
        def text_of(ids: list[int]) -> str:
            """The window decoded, cut until it re-tokenizes to no more than its own length."""
            while True:
                text = tok.decode(ids)
                excess = len(tok(text, add_special_tokens=False)["input_ids"]) - n
                if excess <= 0:
                    return text
                ids = ids[:-excess]

        for r in range(self.rows):
            picks = windows[r * self.texts:(r + 1) * self.texts]
            texts = [text_of(w) for _, w in picks]
            row: dict = {SOURCE_INDEX: r, "texts": texts, "query": None, "positive": None,
                         "docs": [d for d, _ in picks]}
            if self.query != "none":
                j = rng.randrange(len(picks))
                row["query"] = tok.decode(picks[j][1][:self.query_tokens])
                row["positive"] = j
                if self.query == "rerank" and self.texts == 1 and r % 2:
                    other = next(w for d, w in spare if d != picks[0][0])
                    row["texts"] = [text_of(other)]
                    row["positive"] = None
            out.append(row)
        return ArrowDS.from_list(out)

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision), (self.tokenizer_id, self.tokenizer_revision)]

    def corpus_id(self) -> str:
        return (f"text-pairs:{self.path}@{self.revision}|src={self.source_split}|col={self.text_col}"
                f"|tok={self.tokenizer_id}@{self.tokenizer_revision}|n={self.texts}x{self.length}|rows={self.rows}"
                f"|query={self.query}:{self.query_tokens}|qt={self.query_template}|dt={self.document_template}"
                f"|seed={self.corpus_seed}")

    def _turn(self, row: dict, request_id: str) -> Envelope:
        parts: list = []
        if self.query != "none":
            parts.append(TextPayload(text=self.query_template.format(query=row["query"])))
        parts += [TextPayload(text=self.document_template.format(document=t)) for t in row["texts"]]
        return Envelope(request_id=request_id, contents=parts,
                        metadata={"row_id": self.row_id(row), "texts": len(row["texts"]), "length": self.length,
                                  "input_modality": "text"})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),), ground_truth_turns=("",),
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        session = f"embed-{split.value}"
        turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(rows))
        yield DatasetItem(request_id=session, turns=turns, ground_truth_turns=("",) * len(turns),
                          metadata={"split": split.value, "n_turns": len(turns)})


# ---------------------------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------------------------
class HFEmbedEngine(ReferenceEngine, Generate):
    """Each prompt's embeddings (or reranker scores) from ``servers/embed_hf.py``, one request at a time."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, mode: str, heads: tuple[str, ...],
                 batch_size: int, gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.mode, self.heads, self.batch_size = mode, heads, batch_size

    def _load(self) -> None:
        if self._model is not None:
            return
        from tasks.megakernels.servers.embed_hf import Embedder, Reranker
        self._model = (Reranker if self.mode == "score" else Embedder)(self._weights_source())

    def answer(self, prompt: Envelope) -> EmbeddingPayload:
        texts = [p.text for p in prompt.contents if isinstance(p, TextPayload)]
        if self.mode == "score":
            return EmbeddingPayload(scores=self._model.score(texts[0], texts[1:], self.batch_size))  # type: ignore[union-attr]
        multi = self.heads != ("dense",)
        query, texts = (texts[0], texts[1:]) if multi else (None, texts)
        out: dict = {"dense": [], "sparse": [], "colbert_score": []}
        for s in range(0, len(texts), self.batch_size):
            part = self._model.embed(texts[s:s + self.batch_size], self.heads, query)  # type: ignore[union-attr]
            for k, v in part.items():
                out[k] += v
        return EmbeddingPayload(dense=out["dense"], sparse=out["sparse"] if "sparse" in self.heads else None,
                                multi_scores=out["colbert_score"] if "colbert" in self.heads else None)

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if not prompts:
            return []
        self._load()
        return [Envelope(request_id=p.request_id, contents=[self.answer(p)], metadata={"source": "reference"})
                for p in prompts]


class HFEmbedReference(Reference):
    """Config of the transformers embedding / reranking oracle (1:1 with ``HFEmbedEngine``)."""

    engine_cls: ClassVar[type[Engine]] = HFEmbedEngine
    mode: Literal["embed", "score"] = "embed"
    heads: tuple[str, ...] = ("dense",)
    #: Texts per forward pass; padding a batch is part of what the oracle answers.
    batch_size: int = 8

    def build_engine(self, task: "TaskSpec"):
        return HFEmbedEngine(model_spec=task.model, decode=self.decode, mode=self.mode, heads=self.heads,
                             batch_size=self.batch_size, gpu_kind=task.hardware.accelerator.kind)


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
@BLOCKS.provide("contract", "embeddings",
                "RequestResponseContract + EmbeddingsProtocol (OpenAI /v1/embeddings, or /v1/rerank for a reranker)")
def _contract(card: ModelCard, bundle: Bundle, p: Plan) -> RequestResponseContract:
    proto = EmbeddingsProtocol(model=p.checkpoint, mode=p.mode, heads=p.heads)  # type: ignore[arg-type]
    return RequestResponseContract(path=proto.path, input_modalities=frozenset({"text"}),
                                   output_modalities=frozenset({"embedding"}), transport="http", protocol=proto)


@BLOCKS.provide("dataset", "text_pairs", "TextPairsDataset: PG-19 windows of L tokens, B per request (query + "
                "documents for a reranker)")
def _dataset(card: ModelCard, bundle: Bundle, p: Plan) -> DataSource:
    query = "rerank" if p.mode == "score" else ("excerpt" if p.heads != ("dense",) else "none")
    templates = dict(query_template=RERANK_QUERY, document_template=RERANK_DOCUMENT) if p.mode == "score" else {}
    ds = TextPairsDataset(tokenizer_id=p.checkpoint, tokenizer_revision=p.revision, texts=p.texts, length=p.length,
                          rows=p.test + p.dev, query=query, **templates)
    return DataSource(dataset=ds, split=SplitSpec(dev=Count(value=p.dev), test=Count(value=p.test)))


@BLOCKS.provide("verifier", "embedding_cosine",
                "EmbeddingAgreementVerifier (per-text cosine, sparse cosine, score tolerance; top-k retrieval "
                "agreement) against HFEmbedReference")
def _verifier(card: ModelCard, bundle: Bundle, p: Plan) -> EmbeddingAgreementVerifier:
    cos, sparse, atol, topk = BARS.get((card.key, p.precision), DEFAULT_BARS)
    oracle = HFEmbedReference(decode=Greedy(), mode=p.mode, heads=p.heads, cache=True)  # type: ignore[arg-type]
    return EmbeddingAgreementVerifier(reference=oracle, min_cosine=cos, min_sparse_cosine=sparse, score_atol=atol,
                                      min_topk_agreement=topk)


@BLOCKS.provide("scorer", "embed_latency", "SloLatencyScorer on each request's latency (RequestLatencySLO) against "
                "vLLM's pooling runner")
def _scorer(card: ModelCard, bundle: Bundle, p: Plan) -> SloLatencyScorer:
    return SloLatencyScorer()


@BLOCKS.provide("baseline", "vllm_embed", "vLLM 0.28's pooling runner behind servers/server_vllm_embed.py")
def _baseline(card: ModelCard, bundle: Bundle, p: Plan) -> Baseline:
    cmd = ["--mode", p.mode, "--heads", ",".join(p.heads)]
    if p.precision == "fp8":
        cmd += ["--quantization", "fp8"]
    return Baseline(image=f"hls-baseline-{bundle.task_id}", serve_command=cmd)


#: Every server of the chat workstream's baselines, copied into one image.
BASELINE_FILES = {"/app/server_vllm_embed.py": "servers/server_vllm_embed.py",
                  "/app/embed_hf.py": "servers/embed_hf.py"}


def chat_images(entrypoint: list[str], files: dict[str, str] | None = None) -> ImageSet:
    """The media images (``locks/media-*.txt``: vLLM 0.28 + transformers 5.17 for the baseline, torch 2.11 +
    transformers 5.17 for the reference), the baseline holding the embedding and chat servers."""
    baseline = LayerImage(name="megakernels-media-chat-baseline", parent="cuda", pip_lock="media-baseline.txt",
                          owner=FAMILY, server=True, files=files or BASELINE_FILES, env=SERVER_ENV)
    reference = LayerImage(name="megakernels-media-reference", parent="cuda", pip_lock="media-reference.txt",
                           owner=FAMILY, server=True, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1", baseline=Served(image=baseline, entrypoint=entrypoint), reference=reference)


@BLOCKS.provide("images", "media_embed", "tasks/megakernels/locks/media-*: the media stack, baseline running "
                "servers/server_vllm_embed.py")
def _images(card: ModelCard, bundle: Bundle, p: Plan) -> ImageSet:
    return chat_images(["python", "/app/server_vllm_embed.py"])


# ---------------------------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------------------------
_BRIEF = """{% extends "brief" %}
{% block goal %}Build a **megakernel** @WHAT@ server for `{{ model.base_checkpoint }}` on
{{ hardware.accelerator_count }}x{{ hardware.accelerator_kind }}: a server whose whole forward pass -- every layer,
the pooling@HEADS@ -- runs in as few GPU kernel launches as you can make it, ideally one persistent kernel
per request. Optimize until you reach the physical limits of the hardware or exhaust your budget.

**The workload is one request at a time.** The grader sends the next request only after the previous
reply. @INPUT@ The development split on disk has requests of the same shape.

**Your score is SLO-normalized latency against vLLM.** For every request:

    r      = (time from request sent to response complete) / @BUDGET@ ms
    credit = log(1 / r)

    score  = exp( mean credit over every request - baseline credit )   higher is better.

The baseline credit is vLLM's pooling runner's own on the same requests, so the score is your
geometric-mean speedup over it.

**The launch budget.** The grader counts the GPU kernels your server runs, with a CUPTI activity tracer it
loads into your server process (`CUDA_INJECTION64_PATH`). Every kernel that starts between the grader
sending a request and receiving its reply is charged to that request, however it was launched. A request
may start @LAUNCH@. Do not unset or override `CUDA_INJECTION64_PATH`, and do not run GPU work in a process
that does not inherit it.

**Your implementation must not fail any request.** Correctness is checked against a transformers
computation of this checkpoint at its own precision on the same requests: @BARS@ A request that misses a
bar, or a reply that does not cover every text it was sent, fails the run.{% endblock %}
{% block model %}- Checkpoint: `{{ model.base_checkpoint }}`
@MODEL@{% endblock %}
{% block decoding %}**Computation.** @COMPUTE@{% endblock %}
{% block dev_reference_note %}Each dev row is one request's texts.{% endblock %}"""


def _brief(card: ModelCard, bundle: Bundle, p: Plan) -> str:
    cos, sparse, atol, topk = BARS.get((card.key, p.precision), DEFAULT_BARS)
    if p.mode == "score":
        what, heads = "reranking", " into the relevance score"
        inp = (f"Every request is one query (an excerpt of a book, in the checkpoint's prompt template) and "
               f"{p.texts} document{'s' if p.texts > 1 else ''} of about {p.length:,} tokens together with the query.")
        bars = (f"every relevance score within {atol:g} of the reference's, and every pair of documents whose "
                f"reference scores differ by more than that ordered as the reference orders them.")
        compute = ("Score each document as the checkpoint's model card does: the probability of \"yes\" against "
                   "\"no\" at the last position, over the query's token ids followed by the document's.")
    else:
        what = "text-embedding"
        heads = " and the sparse and multi-vector heads" if p.multi_heads else ""
        inp = (f"Every request carries {p.texts} text{'s' if p.texts > 1 else ''} of {p.length:,} tokens each "
               f"(windows of PG-19 books)" + (", plus a short query" if p.multi_heads else "") + ".")
        bars = (f"every text's embedding must have cosine similarity at least {cos:g} to the reference's, "
                + (f"its lexical weights cosine at least {sparse:g}, its late-interaction score within {atol:g}, "
                   if p.multi_heads else "")
                + f"and over the whole run each text's {10} nearest other texts must agree with the reference's "
                  f"on at least {topk * 100:g}% of them.")
        compute = ("Embed each text on its own, with the checkpoint's pooling and normalization (its "
                   "`modules.json`): no truncation, no packing texts into one another's results."
                   + (" Serve the weights in FP8 (dynamic per-tensor or finer scaling is yours to choose)."
                      if p.precision == "fp8" else ""))
    fills = {"@WHAT@": what, "@HEADS@": heads, "@INPUT@": inp, "@BUDGET@": f"{p.budget_ms:g}",
             "@LAUNCH@": p.launch_budget.describe(), "@BARS@": bars, "@COMPUTE@": compute,
             "@MODEL@": card.brief.rstrip()}
    text = _BRIEF
    for key, value in fills.items():
        text = text.replace(key, value)
    return text


class EmbedBrief(ImplementerBrief):
    template_str: str | None = None


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------
def _make(role: str, name: str, card: ModelCard, bundle: Bundle, p: Plan):
    block = BLOCKS.get(role, name)
    if not block.available:
        raise ValueError(f"{bundle.key}: {role} block {name!r} is pending: {block.needs}")
    return block.make(card, bundle, p)


def assemble(card: ModelCard, bundle: Bundle) -> SimpleNamespace:
    p = plan(card, bundle)
    b = bundle.blocks
    contract = _make("contract", b.contract, card, bundle, p)
    data_source = _make("dataset", b.dataset, card, bundle, p)
    verifiers = [_make("verifier", v, card, bundle, p) for v in b.verifiers]
    scorer = _make("scorer", b.scorer, card, bundle, p)
    baseline = _make("baseline", b.baseline, card, bundle, p)
    images = _make("images", b.images, card, bundle, p)

    spec = ModelSpec(base_checkpoint=p.checkpoint, revision=p.revision, arch="TX", chat_format="none")
    hw = bundle.hardware
    hardware = Hardware(accelerator=AcceleratorSpec(kind=hw.gpu, count=hw.count, memory_gb_per_device=hw.memory_gb),
                        cpu_count=32 * hw.count, memory_gb=256 * hw.count, storage_gb=max(256, 4 * p.checkpoint_gib))
    tenant = Tenant(id="embed", data_source=data_source,
                    workload=Workload(arrival=AllAtOnce(), inter_turn_delay=NoDelay(),
                                      output_length_cap=ShortOutputCap(cap_tokens=1),
                                      slo=RequestLatencySLO(target_ms=p.budget_ms), mean_turns_per_session=p.test),
                    verifiers=verifiers)
    tokens = p.texts * p.length
    request_bytes = int(tokens * 6 * (p.test + p.dev) * 1.2)
    reply_bytes = p.texts * 4096 * 12 + (p.texts * p.length * 24 if "sparse" in p.heads else 0)
    task = TaskSpec(
        id=bundle.task_id, model=spec, hardware=hardware, contract=contract, tenants=[tenant], scorer=scorer, seed=42,
        metadata={"theme": "megakernel", "model": card.key, "config": bundle.config, "kind": bundle.kind,
                  "family": card.family, "gated": card.checkpoint.gated},
        drive_bounds=bounds_for(contract, trace_bytes=0, held_reply_bytes=max(reply_bytes, 4 * 2**20),
                                trace_request_bytes=max(request_bytes, 2**20),
                                verify_peak=VerifyPeak(base_bytes=(p.checkpoint_gib + 16) * 2**30, bytes_per_byte=2.0)),
        baseline=baseline)
    brief = EmbedBrief(template_str=_brief(card, bundle, p))
    artifact = AgentProducedArtifact(
        producer=AgentProducerSpec(
            reasoning_effort=HighestAvailable(),
            upload_dir=("../../../assets/references",), upload_sha256=_TOOLCHAIN_REFERENCES_SHA256,
            upload_dest="/workspace/references", upload_brief=_TOOLCHAIN_UPLOAD_BRIEF,
            soft_budget=Budget(wallclock_sec=12 * 3600, turns=None),
            hard_budget=Budget(wallclock_sec=int(12.5 * 3600), turns=None),
            evaluation_allocation=EvaluationAllocation(cpus=8 * hw.count, job_memory_gib=p.memory_gib,
                                                       writable_gib=p.memory_gib, driver_memory_gib=16),
            build_allocation=BuildAllocation(cpus=16 * hw.count, memory_gib=p.memory_gib),
            network=NetworkPolicy(domains=AccessList(mode="allow"),
                                  packages=AccessList(mode="deny", entries=_DENIED_SERVING_FRAMEWORKS)),
        ),
        brief=brief, serve_command=[])
    return SimpleNamespace(TASK=task, ARTIFACT=artifact, IMAGES=images, CONTRACT=contract,
                           LAUNCH_BUDGET=p.launch_budget, BRIEF=brief, PLAN=p)


__all__ = ["BARS", "EmbedBrief", "HFEmbedEngine", "HFEmbedReference", "Plan", "TextPairsDataset", "assemble",
           "chat_images", "plan", "shape_of"]
