"""DecodeStrataDataset: long documents cut at fixed prompt lengths, served one at a time.

A megakernel's decode step costs roughly (weight bytes + KV bytes) / bandwidth, so how far the
KV cache has grown decides how the step must be built. The workload pins that axis down: each
corpus row is a window of exactly ``L`` tokens of a real document, for ``L`` in ``strata``
(the KV-length strata), and the test split serves an equal number of rows from every stratum.
The text is real prose rather than padding or repetition, so attention over a long context is
the attention a real request needs, and the token gate's reference sees ordinary text.

A split is served as ``lanes`` sessions that all start at once. The driver sends a session's
turns one after another, each after the previous reply (``hls.spec.drivers.Driver._session``),
so the server always holds exactly ``lanes`` requests: one lane is batch 1, static; ``B`` lanes
is a closed loop at concurrency ``B``, which the open-loop arrival processes cannot express.
With one lane the rows are served interleaved stratum by stratum; with several, every lane
draws its rows from a seeded shuffle of the balanced split, so a batch mixes strata (a ragged
batch, as continuous batching sees) while every stratum still serves the same number of
requests. Each turn pre-renders its own one-message conversation in
``metadata["messages"]``, as ``FimSessionDataset`` does, so the raw-conditioned completion
protocol sends that window alone, never a stitched history. Each turn also carries its prompt
length, counted at provision time with the checkpoint's own tokenizer, as
``PREFILL_TOKENS_EXTRA``, which a context-linear TTFT budget reads.

The windows are cut on token boundaries of the checkpoint's tokenizer and decoded back to
text; ``prompt_tokens`` is the length of that text re-tokenized, which is what the server and
the reference both see and is within a few tokens of ``L``.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import model_validator

from hls.core.dataitem import DatasetItem
from hls.core.faults import DatasetError
from hls.core.payloads import Envelope, TextPayload
from hls.spec.datasets import SOURCE_INDEX, ProvisionedRowsDataset, Split, _tokenizer
from hls.spec.workload import PREFILL_TOKENS_EXTRA

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset


class DecodeStrataDataset(ProvisionedRowsDataset):
    """Token windows of a document corpus at each prompt length in ``strata``, served as
    ``lanes`` serial sessions per split."""

    #: The document corpus. PG-19's test split: 100 public-domain books, every one longer than
    #: the longest stratum.
    path: str = "emozilla/pg19"
    revision: str
    source_split: str = "test"
    text_col: str = "text"
    #: The tokenizer windows are cut with: the served checkpoint's own, at its pinned commit.
    tokenizer_id: str
    tokenizer_revision: str
    #: Prompt lengths in tokens, one stratum each, in serving order.
    strata: tuple[int, ...]
    #: Windows cut per document and stratum, at seeded offsets.
    windows_per_doc: int = 4
    corpus_seed: int = 0
    #: Requests the server holds at once: the number of serial sessions a split is served as.
    #: Rendering only (it decides no row), so it stays out of ``corpus_id``.
    lanes: int = 1

    @model_validator(mode="after")
    def _check(self) -> "DecodeStrataDataset":
        if not self.strata or any(n <= 0 for n in self.strata):
            raise ValueError(f"strata must be positive token counts, got {self.strata}")
        if len(set(self.strata)) != len(self.strata):
            raise ValueError(f"strata repeat a length: {self.strata}")
        if self.windows_per_doc < 1:
            raise ValueError("windows_per_doc must be >= 1")
        if self.lanes < 1:
            raise ValueError("lanes must be >= 1")
        return self

    # -- provisioning -------------------------------------------------------

    def corpus(self) -> "ArrowDataset":
        from datasets import Dataset as ArrowDS
        from datasets import load_dataset

        raw = load_dataset(self.path, revision=self.revision, split=self.source_split)
        tok = _tokenizer(self.tokenizer_id, self.tokenizer_revision)
        rows: list[dict] = []
        for doc, example in enumerate(raw):
            ids = tok(example[self.text_col], add_special_tokens=False)["input_ids"]
            for length in self.strata:
                if len(ids) <= length:
                    continue
                rng = random.Random(f"{self.corpus_seed}:{doc}:{length}")
                for _ in range(self.windows_per_doc):
                    offset = rng.randrange(0, len(ids) - length)
                    text = tok.decode(ids[offset:offset + length])
                    n = len(tok(text, add_special_tokens=False)["input_ids"])
                    rows.append({SOURCE_INDEX: len(rows), "text": text, "stratum": length,
                                 "prompt_tokens": n, "doc": doc, "offset": offset})
        if not rows:
            raise DatasetError(f"{self.path}@{self.revision}: no document is longer than any stratum")
        return ArrowDS.from_list(rows)

    def hub_revisions(self) -> list[tuple[str, str]]:
        # corpus() cuts windows with the checkpoint's tokenizer, which it loads from the hub.
        return [(self.path, self.revision), (self.tokenizer_id, self.tokenizer_revision)]

    def corpus_id(self) -> str:
        strata = ",".join(str(n) for n in self.strata)
        return (f"decode-strata:{self.path}@{self.revision}|src={self.source_split}|col={self.text_col}"
                f"|tok={self.tokenizer_id}@{self.tokenizer_revision}|strata={strata}"
                f"|windows={self.windows_per_doc}|seed={self.corpus_seed}")

    # -- rendering ----------------------------------------------------------

    def _turn(self, row: dict, request_id: str) -> Envelope:
        text = str(row["text"])
        return Envelope(request_id=request_id, contents=[TextPayload(text=text)],
                        metadata={"messages": [{"role": "user", "content": text}],
                                  PREFILL_TOKENS_EXTRA: int(row["prompt_tokens"]),
                                  "stratum": int(row["stratum"]), "row_id": self.row_id(row)})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        """One row as a request of its own. Used where a single row is rendered alone; a
        drive goes through ``items_at``, which folds the split into one session."""
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),), ground_truth_turns=("",),
                           metadata={"split": split.value, "index": idx, "stratum": int(row["stratum"])})

    def balanced(self, rows: list[dict]) -> list[dict]:
        """The rows a split serves, in serving order: the same number from every stratum (the
        smallest stratum's count; the rest are left out), interleaved round-robin in
        ``strata`` order, so drift over the drive falls evenly on every stratum."""
        by_stratum: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            by_stratum[int(row["stratum"])].append(row)
        missing = [n for n in self.strata if not by_stratum.get(n)]
        if missing:
            raise DatasetError(f"the split holds no row of strata {missing}; enlarge it or the corpus")
        per = min(len(by_stratum[n]) for n in self.strata)
        return [by_stratum[n][i] for i in range(per) for n in self.strata]

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        path = Path(mount_dir) / split.value / "rows.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{split.value} split not mounted at {path}; provisioning did not attach it "
                f"for this role (TEST is withheld from the agent)")
        rows = self.balanced(json.loads(path.read_text()))
        per_stratum = len(rows) // len(self.strata)
        if self.lanes == 1:
            lanes = [rows]
        else:
            if len(rows) < self.lanes:
                raise DatasetError(f"{len(rows)} rows cannot fill {self.lanes} lanes")
            shuffled = list(rows)
            random.Random(f"{self.corpus_seed}:lanes:{split.value}").shuffle(shuffled)
            lanes = [shuffled[j::self.lanes] for j in range(self.lanes)]
        for j, lane in enumerate(lanes):
            session = f"decode-{split.value}" if self.lanes == 1 else f"decode-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns, ground_truth_turns=("",) * len(turns),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j,
                                        "lanes": self.lanes, "per_stratum": per_stratum,
                                        "strata": list(self.strata)})


__all__ = ["DecodeStrataDataset"]
