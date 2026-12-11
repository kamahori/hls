"""The datasets of the streaming and speech-translation ASR configs.

``AudioStreamDataset``: LibriSpeech clips (joined utterances, as ``AudioClipDataset`` cuts them)
served as live streams. Each clip is one stream, cut into consecutive chunks of ``chunk_ms`` (the
last one shorter), and every chunk is one turn: its audio alone, with the stream's id, the chunk's
index and whether it is the last (``AudioStreamProtocol``). A lane is one session holding its
streams back to back, paced in real time by the driver (``RealTimeChunks``), so ``lanes`` streams
are live at once. The final chunk's ground truth is the clip's transcript; an earlier chunk's is the
transcript of the utterances that had ended ``lag_sec`` before the audio sent so far ended, which
``StreamWERMetric`` holds the partial result to.

``SpeechTranslationClipDataset``: FLEURS English speech joined into clips of one length, with the
reference translation the n-way-parallel FLEURS sentences give (the same FLoRes sentence ``id`` in
the target language's config), joined in the same order.
"""

from __future__ import annotations

import base64
import csv
from collections.abc import Iterator
from typing import TYPE_CHECKING

from pydantic import model_validator

from hls.core.dataitem import DatasetItem
from hls.core.faults import DatasetError
from hls.core.payloads import AudioPayload, Envelope
from hls.spec.datasets import Split
from tasks.megakernels.common.datasets import AudioClipDataset, split_lanes

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset

#: What every chunk's request carries as its conversation: a fixed one-message stub, so the drive
#: loop never stitches a lane's history of partial transcripts onto later chunks.
_NO_HISTORY = ({"role": "user", "content": ""},)


def _pack(utterances, sr: int, clip_sec: float, min_fill: float, gap_sec: float,
          max_utterance_sec: float | None = None) -> list[dict]:
    """Consecutive ``(array, text, extra)`` utterances joined with ``gap_sec`` of silence into clips
    of at most ``clip_sec`` and at least ``min_fill`` of it; an utterance longer than a clip (or than
    ``max_utterance_sec``) is skipped and ends the clip being built. Each clip keeps its utterances' texts, extras and end
    times."""
    import numpy as np

    limit, floor = int(clip_sec * sr), int(clip_sec * min_fill * sr)
    longest = limit if max_utterance_sec is None else min(limit, int(max_utterance_sec * sr))
    gap = np.zeros(int(gap_sec * sr), dtype=np.float32)
    clips: list[dict] = []
    parts: list = []
    texts: list[str] = []
    extras: list = []
    ends: list[float] = []
    length = 0

    def flush() -> None:
        nonlocal parts, texts, extras, ends, length
        if parts and length >= floor:
            clips.append({"audio": np.concatenate(parts), "texts": texts, "extras": extras, "ends": ends})
        parts, texts, extras, ends, length = [], [], [], [], 0

    for array, text, extra in utterances:
        array = np.asarray(array, dtype=np.float32)
        if len(array) > longest:
            flush()
            continue
        add = len(array) + (len(gap) if parts else 0)
        if length + add > limit:
            flush()
            add = len(array)
        if parts:
            parts.append(gap)
        parts.append(array)
        length += add
        texts.append(text)
        extras.append(extra)
        ends.append(round(length / sr, 3))
    flush()
    return clips


class AudioStreamDataset(AudioClipDataset):
    """LibriSpeech clips served as live streams of ``chunk_ms`` chunks, ``lanes`` streams at once."""

    #: Audio per chunk, in milliseconds. Rendering only.
    chunk_ms: int
    #: How long after an utterance ends a partial result is expected to hold it. Rendering only.
    lag_sec: float = 2.0
    #: The longest utterance a stream takes, so every stream holds several and its partial results
    #: have finished utterances to be held to (``partial_truth``).
    max_utterance_sec: float | None = 12.0

    @model_validator(mode="after")
    def _check_stream(self) -> "AudioStreamDataset":
        if self.chunk_ms <= 0 or self.lag_sec < 0:
            raise ValueError("chunk_ms > 0 and lag_sec >= 0 are required")
        return self

    def corpus(self) -> "ArrowDataset":
        from datasets import Audio, load_dataset
        from datasets import Dataset as ArrowDS

        from hls.core.audio import decode_audio_bytes, encode_wav_b64

        ds = load_dataset(self.path, self.subset, revision=self.revision, split=self.source_split)
        ds = ds.cast_column(self.audio_col, Audio(decode=False))
        sr = self.target_sample_rate

        def utterances():
            for example in ds:
                clip = example[self.audio_col]
                blob = clip.get("bytes")
                if blob is None:
                    with open(clip["path"], "rb") as fh:
                        blob = fh.read()
                array, _ = decode_audio_bytes(blob, sr)
                yield array, str(example[self.text_col]).strip(), None

        rows = [{"audio_b64": encode_wav_b64(c["audio"], sr), "sample_rate": sr, "text": " ".join(c["texts"]),
                 "seconds": round(len(c["audio"]) / sr, 3), "utterances": len(c["texts"]),
                 "utterance_texts": c["texts"], "utterance_ends": c["ends"]}
                for c in _pack(utterances(), sr, self.clip_sec, self.min_fill, self.gap_sec, self.max_utterance_sec)]
        if not rows:
            raise DatasetError(f"{self.path}: no stream of {self.clip_sec:g} s could be assembled")
        return self._indexed(ArrowDS.from_list(rows))

    def corpus_id(self) -> str:
        return ("audio-streams:" + super().corpus_id().removeprefix("audio-clips:")
                + f"|utt<={self.max_utterance_sec:g}")

    def partial_truth(self, row: dict, sent_sec: float) -> str:
        """The transcript a partial result is held to once *sent_sec* of the stream has been sent:
        the utterances that ended ``lag_sec`` before that."""
        texts = row.get("utterance_texts") or []
        ends = row.get("utterance_ends") or []
        return " ".join(t for t, end in zip(texts, ends) if end <= sent_sec - self.lag_sec)

    def stream_turns(self, row: dict, stream_id: str) -> tuple[tuple[Envelope, ...], tuple[str, ...]]:
        """One stream's chunk turns and their ground truths."""
        import numpy as np

        from hls.core.audio import decode_audio_bytes, encode_wav_b64

        sr = self.target_sample_rate
        audio, _ = decode_audio_bytes(base64.b64decode(row["audio_b64"]), sr)
        audio = np.asarray(audio, dtype=np.float32)
        n = sr * self.chunk_ms // 1000
        starts = list(range(0, len(audio), n))
        turns, truths = [], []
        for j, start in enumerate(starts):
            final = j == len(starts) - 1
            chunk = audio[start:start + n]
            turns.append(Envelope(
                request_id=f"{stream_id}.c{j}",
                contents=[AudioPayload(audio_b64=encode_wav_b64(chunk, sr), sample_rate=sr)],
                metadata={"stream_id": stream_id, "chunk_index": j, "final": final, "chunk_ms": self.chunk_ms,
                          "row_id": self.row_id(row), "seconds": float(row["seconds"]), "input_modality": "audio",
                          "messages": list(_NO_HISTORY)}))
            truths.append(str(row["text"]) if final else self.partial_truth(row, (start + len(chunk)) / sr))
        return tuple(turns), tuple(truths)

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        turns, truths = self.stream_turns(row, req_id)
        return DatasetItem(request_id=req_id, turns=turns, ground_truth_turns=truths,
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"asr-stream-{split.value}" if self.lanes == 1 else f"asr-stream-{split.value}-lane{j}"
            turns: list[Envelope] = []
            truths: list[str] = []
            for k, row in enumerate(lane):
                t, g = self.stream_turns(row, f"{session}.s{k}")
                turns.extend(t)
                truths.extend(g)
            yield DatasetItem(request_id=session, turns=tuple(turns), ground_truth_turns=tuple(truths),
                              metadata={"split": split.value, "n_turns": len(turns), "n_streams": len(lane),
                                        "lane": j, "lanes": self.lanes, "chunk_ms": self.chunk_ms})


#: FLEURS: speech from the parquet conversion (commit of ``refs/convert/parquet``), reference
#: texts from the TSVs of the dataset's own commit.
FLEURS_REPO = "google/fleurs"
FLEURS_PARQUET_REVISION = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
FLEURS_TEXT_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
#: Parquet split name -> TSV split name.
_TSV_SPLIT = {"test": "test", "validation": "dev", "train": "train"}


class SpeechTranslationClipDataset(AudioClipDataset):
    """FLEURS speech in ``src_lang`` joined into clips of one length, the reference text the
    ``tgt_lang`` sentences of the same FLoRes ids joined in the same order. The source splits are
    read in order (test first) until exhausted; short clip lengths need more of them, since few
    FLEURS sentences are spoken in under five seconds."""

    path: str = FLEURS_REPO
    subset: str | None = None
    revision: str = FLEURS_PARQUET_REVISION
    text_revision: str = FLEURS_TEXT_REVISION
    source_split: str = "test"
    src_lang: str = "en_us"
    tgt_lang: str = "de_de"
    #: FLEURS splits read, in order (parquet names: test, validation, train).
    source_splits: tuple[str, ...] = ("test",)

    def _download(self, filename: str, revision: str) -> str:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.path, filename, repo_type="dataset", revision=revision)

    def translations(self) -> dict[str, str]:
        """FLoRes sentence id -> its ``tgt_lang`` text (the first recording's), over the splits read."""
        out: dict[str, str] = {}
        for split in self.source_splits:
            path = self._download(f"data/{self.tgt_lang}/{_TSV_SPLIT[split]}.tsv", self.text_revision)
            with open(path, encoding="utf-8", newline="") as fh:
                for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                    if len(row) >= 3:
                        out.setdefault(row[0], row[2].strip())
        return out

    def corpus(self) -> "ArrowDataset":
        import pyarrow.parquet as pq
        from datasets import Dataset as ArrowDS

        from hls.core.audio import decode_audio_bytes, encode_wav_b64

        sr = self.target_sample_rate
        target = self.translations()

        def utterances():
            for split in self.source_splits:
                table = pq.read_table(self._download(f"{self.src_lang}/{split}/0000.parquet", self.revision),
                                      columns=["id", "audio", "raw_transcription"])
                for rec in table.to_pylist():
                    text = target.get(str(rec["id"]))
                    if text is None:
                        continue
                    array, _ = decode_audio_bytes(rec["audio"]["bytes"], sr)
                    yield array, text, str(rec["raw_transcription"]).strip()

        rows = [{"audio_b64": encode_wav_b64(c["audio"], sr), "sample_rate": sr, "text": " ".join(c["texts"]),
                 "source_text": " ".join(c["extras"]), "seconds": round(len(c["audio"]) / sr, 3),
                 "utterances": len(c["texts"])}
                for c in _pack(utterances(), sr, self.clip_sec, self.min_fill, self.gap_sec)]
        if not rows:
            raise DatasetError(f"{self.path}: no clip of {self.clip_sec:g} s could be assembled")
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision), (self.path, self.text_revision)]

    def corpus_id(self) -> str:
        return (f"speech-translation:{self.path}@{self.revision}+{self.text_revision}|{self.src_lang}->{self.tgt_lang}"
                f"|splits={','.join(self.source_splits)}|sr={self.target_sample_rate}|clip={self.clip_sec:g}"
                f"|fill={self.min_fill:g}|gap={self.gap_sec:g}")


__all__ = ["AudioStreamDataset", "SpeechTranslationClipDataset"]
