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
from hls.core.payloads import AudioPayload, Envelope, ImagePayload, TextPayload
from hls.spec.datasets import SOURCE_INDEX, ProvisionedRowsDataset, Split, _tokenizer
from hls.spec.workload import PREFILL_TOKENS_EXTRA

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset


def split_lanes(rows: list[dict], lanes: int, seed: str) -> list[list[dict]]:
    """A split's rows as ``lanes`` serial sessions: one lane serves them in order; several draw
    from a seeded shuffle, so every lane mixes the split's kinds of row (a ragged batch)."""
    if lanes == 1:
        return [rows]
    if len(rows) < lanes:
        raise DatasetError(f"{len(rows)} rows cannot fill {lanes} lanes")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[j::lanes] for j in range(lanes)]


class DecodeStrataDataset(ProvisionedRowsDataset):
    """Token windows of a document corpus at each prompt length in ``strata``, served as
    ``lanes`` serial sessions per split."""

    #: The document corpus. PG-19's test split: 100 public-domain books, every one longer than
    #: the longest stratum.
    path: str = "emozilla/pg19"
    revision: str
    source_split: str = "test"
    #: The split's own parquet shards, by path in the repo: loading the repo by name would
    #: download every split (PG-19's train split is ~11 GB) to read one. Empty loads by name.
    data_files: tuple[str, ...] = ()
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

        if self.data_files:
            files = [f"hf://datasets/{self.path}@{self.revision}/{f}" for f in self.data_files]
            raw = load_dataset("parquet", data_files={self.source_split: files}, split=self.source_split)
        else:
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
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"decode-{split.value}" if self.lanes == 1 else f"decode-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns, ground_truth_turns=("",) * len(turns),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j,
                                        "lanes": self.lanes, "per_stratum": per_stratum,
                                        "strata": list(self.strata)})


class AudioClipDataset(ProvisionedRowsDataset):
    """Speech clips of one length, cut from a read-speech corpus on utterance boundaries, served
    as ``lanes`` serial sessions per split.

    An ASR model's cost is set by how much audio a request carries: the encoder's work grows with
    the clip and the decoder's with its transcript. ``clip_sec`` pins that axis. Each row is
    consecutive utterances of the corpus, in corpus order, joined with ``gap_sec`` of silence
    until adding the next would pass ``clip_sec``; a clip shorter than ``min_fill`` of the target
    is dropped, as is an utterance longer than the target on its own. The transcript is the
    utterances' transcripts joined with spaces, so no word is cut and WER against it is exact.

    Served the way ``DecodeStrataDataset`` is: one lane is one request at a time; ``B`` lanes is a
    closed loop at concurrency ``B`` (``split_lanes``).
    """

    #: The corpus: the ESB librispeech config, the same pinned commit ``tasks/multimodal_asr`` reads,
    #: both test sets (10.5 hours), so even the 10-minute and 2-second lengths fill their splits.
    path: str = "hf-audio/open-asr-leaderboard"
    subset: str | None = "librispeech"
    revision: str = "b6bdcd0beb34f8975dc659796176d88f43aff502"
    source_split: str = "test.clean+test.other"
    audio_col: str = "audio"
    text_col: str = "text"
    target_sample_rate: int = 16_000
    #: The clip length, in seconds: no clip is longer.
    clip_sec: float
    #: The shortest clip kept, as a fraction of ``clip_sec``.
    min_fill: float = 0.75
    #: Silence between joined utterances, in seconds.
    gap_sec: float = 0.25
    corpus_seed: int = 0
    #: Requests the server holds at once. Rendering only, so it stays out of ``corpus_id``.
    lanes: int = 1
    #: For a chat model: the text sent after the audio, asking for the transcript. None for an ASR
    #: endpoint, which takes the audio alone. Rendering only.
    instruction: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "AudioClipDataset":
        if self.clip_sec <= 0 or not 0 < self.min_fill <= 1 or self.gap_sec < 0 or self.lanes < 1:
            raise ValueError("clip_sec > 0, 0 < min_fill <= 1, gap_sec >= 0 and lanes >= 1 are required")
        return self

    def corpus(self) -> "ArrowDataset":
        import numpy as np
        from datasets import Audio, load_dataset
        from datasets import Dataset as ArrowDS

        from hls.core.audio import decode_audio_bytes, encode_wav_b64

        ds = load_dataset(self.path, self.subset, revision=self.revision, split=self.source_split)
        ds = ds.cast_column(self.audio_col, Audio(decode=False))
        sr = self.target_sample_rate
        limit, floor = int(self.clip_sec * sr), int(self.clip_sec * self.min_fill * sr)
        gap = np.zeros(int(self.gap_sec * sr), dtype=np.float32)
        rows: list[dict] = []
        parts: list = []
        texts: list[str] = []
        length = 0

        def flush() -> None:
            nonlocal parts, texts, length
            if parts and length >= floor:
                audio = np.concatenate(parts)
                rows.append({"audio_b64": encode_wav_b64(audio, sr), "sample_rate": sr,
                             "text": " ".join(texts), "seconds": round(len(audio) / sr, 3),
                             "utterances": len(texts)})
            parts, texts, length = [], [], 0

        for example in ds:
            clip = example[self.audio_col]
            blob = clip.get("bytes")
            if blob is None:
                with open(clip["path"], "rb") as fh:
                    blob = fh.read()
            array, _ = decode_audio_bytes(blob, sr)
            array = np.asarray(array, dtype=np.float32)
            if len(array) > limit:
                flush()
                continue
            extra = len(array) + (len(gap) if parts else 0)
            if length + extra > limit:
                flush()
                extra = len(array)
            if parts:
                parts.append(gap)
            parts.append(array)
            texts.append(str(example[self.text_col]).strip())
            length += extra
        flush()
        if not rows:
            raise DatasetError(f"{self.path}: no clip of {self.clip_sec:g} s could be assembled")
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)]

    def corpus_id(self) -> str:
        return (f"audio-clips:{self.path}:{self.subset}@{self.revision}|src={self.source_split}"
                f"|cols={self.audio_col},{self.text_col}|sr={self.target_sample_rate}|clip={self.clip_sec:g}"
                f"|fill={self.min_fill:g}|gap={self.gap_sec:g}")

    def _turn(self, row: dict, request_id: str) -> Envelope:
        contents: list = [AudioPayload(audio_b64=row["audio_b64"],
                                       sample_rate=int(row.get("sample_rate", self.target_sample_rate)))]
        if self.instruction is not None:
            contents.append(TextPayload(text=self.instruction))
        return Envelope(request_id=request_id, contents=contents,
                        metadata={"seconds": float(row["seconds"]), "row_id": self.row_id(row),
                                  "input_modality": "audio"})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),),
                           ground_truth_turns=(str(row["text"]),),
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"asr-{split.value}" if self.lanes == 1 else f"asr-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns,
                              ground_truth_turns=tuple(str(row["text"]) for row in lane),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j,
                                        "lanes": self.lanes, "clip_sec": self.clip_sec})


class ImageQADataset(ProvisionedRowsDataset):
    """Questions about images, ``images`` images per request, served as ``lanes`` serial sessions.

    Each row is one question with its short reference answer and ``images`` images: the
    question's own first, then the images of the rows that follow it in the corpus. With more
    than one, the prompt says the question is about the first, so the model reads every image
    while only one decides the answer. The images are the corpus's own encoded files, unresized:
    the corpus sets the resolution regime (VQAv2's COCO photos, about 640x480; DocVQA's scanned
    pages, about 1700x2200).
    """

    path: str
    subset: str | None = None
    revision: str
    source_split: str
    #: Parquet files of the split to read, when the split is larger than the corpus needs.
    data_files: tuple[str, ...] = ()
    image_col: str = "image"
    question_col: str = "question"
    answer_col: str = "answer"
    #: Images per request.
    images: int = 1
    #: Rows read from the corpus (the encode runs at provision time).
    corpus_size: int = 1200
    #: How the question is put to the model.
    template: str = "Answer with one word or a short phrase (no explanation): {question}"
    corpus_seed: int = 0
    lanes: int = 1

    @model_validator(mode="after")
    def _check(self) -> "ImageQADataset":
        if self.images < 1 or self.lanes < 1 or self.corpus_size < self.images:
            raise ValueError("images >= 1, lanes >= 1 and corpus_size >= images are required")
        return self

    def corpus(self) -> "ArrowDataset":
        import base64

        from datasets import Dataset as ArrowDS
        from datasets import Image as HFImage
        from datasets import load_dataset

        from hls.core.image import sniff_mime

        if self.data_files:
            files = [f"hf://datasets/{self.path}@{self.revision}/{f}" for f in self.data_files]
            ds = load_dataset("parquet", data_files={self.source_split: files}, split=self.source_split)
        else:
            ds = load_dataset(self.path, self.subset, revision=self.revision, split=self.source_split)
        ds = ds.select(range(min(self.corpus_size, len(ds))))
        ds = ds.cast_column(self.image_col, HFImage(decode=False))
        # A corpus asks several questions of one image: keep each image once, in order, and give
        # every question its own image followed by the next distinct ones.
        images: list[tuple[str, str]] = []
        seen: dict[str, int] = {}
        questions = []
        for row in ds:
            img = row[self.image_col]
            blob = img.get("bytes")
            if blob is None:
                with open(img["path"], "rb") as fh:
                    blob = fh.read()
            b64 = base64.b64encode(blob).decode("ascii")
            if b64 not in seen:
                seen[b64] = len(images)
                images.append((b64, sniff_mime(blob)))
            answer = row[self.answer_col]
            if isinstance(answer, (list, tuple)):
                answer = answer[0] if answer else ""
            questions.append((seen[b64], str(row[self.question_col]), str(answer)))
        rows = []
        for u, question, answer in questions:
            if u + self.images > len(images):
                continue
            picks = images[u:u + self.images]
            rows.append({"images_b64": [p[0] for p in picks], "mime_types": [p[1] for p in picks],
                         "question": question, "answer": answer})
        if not rows:
            raise DatasetError(f"{self.path}: no row with {self.images} images")
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)]

    def corpus_id(self) -> str:
        return (f"image-qa:{self.path}:{self.subset}@{self.revision}|src={self.source_split}"
                f"|files={','.join(self.data_files)}|cols={self.image_col},{self.question_col},{self.answer_col}"
                f"|images={self.images}"
                f"|n={self.corpus_size}")

    def _turn(self, row: dict, request_id: str) -> Envelope:
        parts: list = [ImagePayload(image_b64=b, mime_type=m) for b, m in zip(row["images_b64"], row["mime_types"])]
        question = self.template.format(question=row["question"])
        if len(parts) > 1:
            question = f"The question is about the first image. {question}"
        parts.append(TextPayload(text=question))
        return Envelope(request_id=request_id, contents=parts,
                        metadata={"row_id": self.row_id(row), "input_modality": "image"})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),), ground_truth_turns=(str(row["answer"]),),
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"vqa-{split.value}" if self.lanes == 1 else f"vqa-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns,
                              ground_truth_turns=tuple(str(row["answer"]) for row in lane),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j, "lanes": self.lanes})


__all__ = ["AudioClipDataset", "DecodeStrataDataset", "ImageQADataset", "split_lanes"]
