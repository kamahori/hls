"""The chat kind's video and text-only datasets (the photo, document and speech ones are in ``datasets.py``).

``VideoQADataset``: NExT-QA's open-ended test questions, one per video, each with its video sampled at
a fixed rate into ``frames`` JPEG frames (``hls.core.video.VideoPayload``). The sampling happens once,
at provision time, with PyAV, so the server and the reference read the same pictures; the provision
role therefore runs on the reference image, which has PyAV (``harness_on_reference``).

``TextQADataset``: Natural Questions (the open-domain ``nq_open`` set): a question with a short
answer, text alone, for a multimodal model's text path.

Both serve ``lanes`` closed-loop sessions, as the other chat datasets do.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from pydantic import model_validator

from hls.core.dataitem import DatasetItem
from hls.core.faults import DatasetError
from hls.core.payloads import Envelope, TextPayload
from hls.core.video import VideoPayload
from hls.spec.datasets import SOURCE_INDEX, ProvisionedRowsDataset, Split
from tasks.megakernels.common.datasets import split_lanes

if TYPE_CHECKING:
    from datasets import Dataset as ArrowDataset


def sample_frames(blob: bytes, times: list[float], quality: int = 90) -> tuple[list[str], int, int] | None:
    """The frames of an encoded video nearest each of *times* (seconds), as base64 JPEGs, with their
    width and height; None when the video is shorter than the last time."""
    import base64
    import io

    import av  # type: ignore[import-untyped]

    with av.open(io.BytesIO(blob)) as container:
        stream = container.streams.video[0]
        frames: list = []
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            frames.append((float(frame.time), frame))
            if frame.time > times[-1] + 1.0:
                break
    if not frames or frames[-1][0] < times[-1]:
        return None
    out: list[str] = []
    for t in times:
        _, frame = min(frames, key=lambda f: abs(f[0] - t))
        buf = io.BytesIO()
        frame.to_image().convert("RGB").save(buf, format="JPEG", quality=quality)
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    w, h = frames[0][1].width, frames[0][1].height
    return out, w, h


class VideoQADataset(ProvisionedRowsDataset):
    """Open-ended questions about short videos, each video sampled into ``frames`` frames at ``fps``."""

    #: The questions: NExT-QA's open-ended test split.
    path: str = "lmms-eval/NExTQA"
    revision: str = "a0d7729e38399da9c8a70c59aa4ad7f6996d3c00"
    data_file: str = "OE/test-00000-of-00001.parquet"
    #: The videos, one mp4 per NExT-QA video id.
    video_repo: str = "VLM2Vec/nextqa-rawvideo"
    video_revision: str = "b454fdb10e211887097207db8dd74fcfa7b486ab"
    frames: int
    fps: float
    #: When the first frame is taken, in seconds: frame ``k`` is the picture at ``start_sec + k / fps``.
    start_sec: float = 0.0
    #: Videos used (one question each).
    corpus_size: int
    template: str = "Answer with a short phrase (no explanation): {question}?"
    corpus_seed: int = 0
    lanes: int = 1

    @model_validator(mode="after")
    def _check(self) -> "VideoQADataset":
        if self.frames < 1 or self.fps <= 0 or self.corpus_size < 1 or self.lanes < 1:
            raise ValueError("frames >= 1, fps > 0, corpus_size >= 1 and lanes >= 1 are required")
        return self

    def times(self) -> list[float]:
        return [round(self.start_sec + k / self.fps, 6) for k in range(self.frames)]

    def corpus(self) -> "ArrowDataset":
        from datasets import Dataset as ArrowDS
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download

        files = [f"hf://datasets/{self.path}@{self.revision}/{self.data_file}"]
        questions = load_dataset("parquet", data_files={"test": files}, split="test")
        seen: set[str] = set()
        rows: list[dict] = []
        times = self.times()
        for q in questions:
            video = str(q["video"])
            if video in seen:
                continue
            seen.add(video)
            try:
                path = hf_hub_download(self.video_repo, f"{video}.mp4", repo_type="dataset",
                                       revision=self.video_revision)
            except Exception:  # noqa: BLE001 -- a video the mirror lacks (9 of 1,000): skip it
                continue
            with open(path, "rb") as fh:
                sampled = sample_frames(fh.read(), times)
            if sampled is None:
                continue
            frames, w, h = sampled
            rows.append({SOURCE_INDEX: len(rows), "frames_b64": frames, "width": w, "height": h, "video": video,
                         "question": str(q["question"]).strip(), "answer": str(q["answer"]).strip()})
            if len(rows) >= self.corpus_size:
                break
        if len(rows) < self.corpus_size:
            raise DatasetError(f"{self.path}: only {len(rows)} videos last {times[-1]:g} s or more")
        return ArrowDS.from_list(rows)

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision), (self.video_repo, self.video_revision)]

    def corpus_id(self) -> str:
        return (f"video-qa:{self.path}@{self.revision}/{self.data_file}|videos={self.video_repo}@{self.video_revision}"
                f"|frames={self.frames}@{self.fps:g}fps+{self.start_sec:g}|n={self.corpus_size}|tpl={self.template}")

    def _turn(self, row: dict, request_id: str) -> Envelope:
        video = VideoPayload(frames_b64=list(row["frames_b64"]), fps=self.fps, width=row.get("width"),
                             height=row.get("height"))
        return Envelope(request_id=request_id,
                        contents=[video, TextPayload(text=self.template.format(question=row["question"]))],
                        metadata={"row_id": self.row_id(row), "input_modality": "video", "frames": self.frames})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),), ground_truth_turns=(str(row["answer"]),),
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"video-{split.value}" if self.lanes == 1 else f"video-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns, ground_truth_turns=tuple(str(r["answer"]) for r in lane),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j, "lanes": self.lanes})


class TextQADataset(ProvisionedRowsDataset):
    """Open-domain questions with short answers, text alone."""

    path: str = "google-research-datasets/nq_open"
    revision: str = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
    data_file: str = "nq_open/validation-00000-of-00001.parquet"
    corpus_size: int = 1200
    template: str = "Answer with a short phrase (no explanation): {question}?"
    corpus_seed: int = 0
    lanes: int = 1

    def corpus(self) -> "ArrowDataset":
        from datasets import Dataset as ArrowDS
        from datasets import load_dataset

        files = [f"hf://datasets/{self.path}@{self.revision}/{self.data_file}"]
        ds = load_dataset("parquet", data_files={"validation": files}, split="validation")
        rows = []
        for r in ds.select(range(min(self.corpus_size, len(ds)))):
            answers = list(r["answer"] or [])
            if not answers:
                continue
            rows.append({SOURCE_INDEX: len(rows), "question": str(r["question"]).strip(), "answer": str(answers[0])})
        return ArrowDS.from_list(rows)

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)]

    def corpus_id(self) -> str:
        return f"text-qa:{self.path}@{self.revision}/{self.data_file}|n={self.corpus_size}|tpl={self.template}"

    def _turn(self, row: dict, request_id: str) -> Envelope:
        return Envelope(request_id=request_id, contents=[TextPayload(text=self.template.format(question=row["question"]))],
                        metadata={"row_id": self.row_id(row), "input_modality": "text"})

    def _render_row(self, row: dict, idx: int, split: Split) -> DatasetItem | None:
        req_id = self.row_id(row)
        return DatasetItem(request_id=req_id, turns=(self._turn(row, req_id),), ground_truth_turns=(str(row["answer"]),),
                           metadata={"split": split.value, "index": idx})

    def items_at(self, mount_dir, split: Split) -> Iterator[DatasetItem]:
        rows = self._rows_at(mount_dir, split)
        for j, lane in enumerate(split_lanes(rows, self.lanes, f"{self.corpus_seed}:lanes:{split.value}")):
            session = f"text-{split.value}" if self.lanes == 1 else f"text-{split.value}-lane{j}"
            turns = tuple(self._turn(row, f"{session}.{k}") for k, row in enumerate(lane))
            yield DatasetItem(request_id=session, turns=turns, ground_truth_turns=tuple(str(r["answer"]) for r in lane),
                              metadata={"split": split.value, "n_turns": len(turns), "lane": j, "lanes": self.lanes})


__all__ = ["TextQADataset", "VideoQADataset", "sample_frames"]
