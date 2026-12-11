"""``TTSTextDataset``: sentences to speak, at one target speech length per config.

A TTS model's cost per request is set by how much speech it has to produce: an autoregressive
model's by its frames, a parallel one's by its phonemes. The TTS configs pin that axis (``t10s``,
``t60s``, ``t10min``; ``ph20`` .. ``ph400`` for the phoneme-driven models), so each row is text
whose length is that target.

The corpus is LibriTTS ``dev.clean`` (the commit ``tasks/multimodal_tts`` reads, through its ``dev`` config, which holds that split alone): book text read
aloud, with each utterance's normalized transcript and its recording. A row joins consecutive
utterances, in corpus order, until adding the next would pass the target; a row below ``min_fill``
of it is dropped, as is an utterance longer than the target on its own. The target is measured as

- ``unit="seconds"``: the human reading's own duration (the recording's length), so a ``t60s`` row
  is text a person speaks in 45-60 s, and a TTS model at a normal rate produces about as much;
- ``unit="chars"``: characters of normalized text, the phoneme-count proxy for the ``ph`` axis
  (English runs about one phoneme per character of text, spaces and punctuation included, within
  roughly 15 %).

Served the way the other media datasets are (``datasets.split_lanes``): one lane is one request
at a time; ``B`` lanes is a closed loop at concurrency ``B``. Every request is one ``TextPayload``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal

from pydantic import model_validator

from hls.core.dataitem import DatasetItem
from hls.core.faults import DatasetError
from hls.core.payloads import Envelope, TextPayload
from hls.spec.datasets import ProvisionedRowsDataset, Split
from tasks.megakernels.common.datasets import split_lanes

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset

#: LibriTTS at the commit ``tasks/multimodal_tts`` reads.
LIBRITTS = ("mythicinfinity/libritts", "35f26bdafa9883b5524f17931216af78632db8eb")


class TTSTextDataset(ProvisionedRowsDataset):
    """Text at one target speech length, joined from consecutive LibriTTS utterances (see module)."""

    path: str = LIBRITTS[0]
    subset: str | None = "dev"
    revision: str = LIBRITTS[1]
    source_split: str = "dev.clean"
    text_col: str = "text_normalized"
    audio_col: str = "audio"
    #: What ``target`` measures.
    unit: Literal["seconds", "chars"] = "seconds"
    #: The length every row reaches at most, and at least ``min_fill`` of.
    target: float
    min_fill: float = 0.75
    corpus_seed: int = 0
    #: Requests the server holds at once. Rendering only, so it stays out of ``corpus_id``.
    lanes: int = 1

    @model_validator(mode="after")
    def _check(self) -> "TTSTextDataset":
        if self.target <= 0 or not 0 < self.min_fill <= 1 or self.lanes < 1:
            raise ValueError("target > 0, 0 < min_fill <= 1 and lanes >= 1 are required")
        return self

    def _measure(self, example: dict) -> float:
        if self.unit == "chars":
            return float(len(str(example[self.text_col]).strip()))
        import io

        import soundfile as sf

        clip = example[self.audio_col]
        blob = clip.get("bytes")
        if blob is None:
            with open(clip["path"], "rb") as fh:
                blob = fh.read()
        info = sf.info(io.BytesIO(blob))
        return info.frames / info.samplerate

    def corpus(self) -> "ArrowDataset":
        from datasets import Audio, load_dataset
        from datasets import Dataset as ArrowDS

        ds = load_dataset(self.path, self.subset, revision=self.revision, split=self.source_split)
        if self.unit == "seconds":
            ds = ds.cast_column(self.audio_col, Audio(decode=False))
        else:
            ds = ds.select_columns([self.text_col])
        # Joined with a space: the next utterance's measure, plus one for the space in chars.
        sep = 1.0 if self.unit == "chars" else 0.0
        limit, floor = self.target, self.target * self.min_fill
        rows: list[dict] = []
        texts: list[str] = []
        length = 0.0

        def flush() -> None:
            nonlocal texts, length
            if texts and length >= floor:
                rows.append({"text": " ".join(texts), "length": round(length, 3), "unit": self.unit,
                             "utterances": len(texts)})
            texts, length = [], 0.0

        for example in ds:
            text = str(example[self.text_col]).strip()
            if not text:
                continue
            m = self._measure(example)
            if m > limit:
                flush()
                continue
            extra = m + (sep if texts else 0.0)
            if length + extra > limit:
                flush()
                extra = m
            texts.append(text)
            length += extra
        flush()
        if not rows:
            raise DatasetError(f"{self.path}: no text of {self.target:g} {self.unit} could be assembled")
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)]

    def corpus_id(self) -> str:
        return (f"tts-text:{self.path}:{self.subset}@{self.revision}|src={self.source_split}|col={self.text_col}"
                f"|{self.unit}={self.target:g}|fill={self.min_fill:g}")

    def _turn(self, row: dict, request_id: str) -> Envelope:
        return Envelope(request_id=request_id, contents=[TextPayload(text=row["text"])],
                        metadata={"length": float(row["length"]), "unit": row["unit"],
                                  "row_id": self.row_id(row), "input_modality": "text"})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),),
                           ground_truth_turns=(str(row["text"]),), metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"tts-{split.value}" if self.lanes == 1 else f"tts-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns,
                              ground_truth_turns=tuple(str(row["text"]) for row in lane),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j,
                                        "lanes": self.lanes, "target": self.target, "unit": self.unit})


__all__ = ["LIBRITTS", "TTSTextDataset"]
