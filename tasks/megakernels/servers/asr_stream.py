"""Streaming speech-to-text: the interface every toolkit's streaming decoder implements, and the
lockstep decode the streaming oracle and the streaming baseline server both run.

A *stream* is one clip fed to the model in fixed chunks of ``chunk_ms`` of audio, in order; after
each chunk the model reports its transcript of the stream so far (the partial result), and after
the last one (``final``) its final transcript. A toolkit module (``asr_stream_<toolkit>.py``)
exports a ``StreamTranscriber``:

    class StreamTranscriber:
        def __init__(self, src: str, *, chunk_ms: int, language: str | None = "en",
                     device: str | None = None, **options) -> None
        chunk_samples: int                    # samples per full chunk at 16 kHz
        def open(self) -> object              # a fresh stream's decoder state
        def step(self, states: list, chunks: list, finals: list[bool]) -> list[Transcript]

``step`` advances every stream of the batch by its next chunk (a float32 array of at most
``chunk_samples``; only a stream's last chunk may be shorter) and returns each stream's cumulative
``Transcript`` (text so far, token ids so far). On a final chunk it also flushes whatever the model
holds back (right context, delayed text) and the returned transcript is the final one. States are
mutated in place and belong to one stream each; a batch may hold any subset of open streams, in any
order, so a server can batch whichever streams have a chunk waiting.

``decode_streams`` is the oracle's schedule: streams are taken ``batch_size`` at a time and stepped
in lockstep, chunk by chunk, a stream leaving the batch after its final chunk. The batch a stream is
decoded in is part of what it decodes to (batching reassociates floating-point work), so the
reference serializes its batch size.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

try:  # in the images the servers directory is flat (/app); in the repo it is a package
    from tasks.megakernels.servers.asr_hf import SAMPLE_RATE, Transcript
except ImportError:  # pragma: no cover - image layout
    from asr_hf import SAMPLE_RATE, Transcript  # type: ignore[no-redef]

#: Toolkit -> module holding its ``StreamTranscriber`` (each sits beside this file).
STREAM_MODULES: dict[str, str] = {
    "nemo": "asr_stream_nemo",
    "hf": "asr_stream_hf",
    "moshi": "asr_stream_moshi",
}


def load_module(name: str):
    """The module *name* of this directory, by its package path in the repo or flat in an image."""
    try:
        return importlib.import_module(f"tasks.megakernels.servers.{name}")
    except ImportError:
        return importlib.import_module(name)


def stream_transcriber(toolkit: str, src: str, *, chunk_ms: int, language: str | None = "en",
                       options: dict | None = None):
    try:
        module = STREAM_MODULES[toolkit]
    except KeyError:
        raise ValueError(f"no streaming toolkit {toolkit!r}; known: {sorted(STREAM_MODULES)}") from None
    return load_module(module).StreamTranscriber(src, chunk_ms=chunk_ms, language=language, **(options or {}))


def chunk_samples(chunk_ms: int) -> int:
    return SAMPLE_RATE * chunk_ms // 1000


def cut_chunks(clip: Any, chunk_ms: int) -> list[Any]:
    """*clip* cut into consecutive chunks of ``chunk_ms`` (the last one may be shorter)."""
    n = chunk_samples(chunk_ms)
    return [clip[i:i + n] for i in range(0, max(len(clip), 1), n)]


def decode_streams(st, streams: Sequence[Sequence[Any]], batch_size: int) -> list[list[Transcript]]:
    """Every stream's transcript after each of its chunks, the streams decoded ``batch_size`` at a
    time in lockstep (stream order kept), each leaving the batch after its last chunk."""
    out: list[list[Transcript]] = [[] for _ in streams]
    for start in range(0, len(streams), batch_size):
        group = list(range(start, min(start + batch_size, len(streams))))
        states = {i: st.open() for i in group}
        k = 0
        while True:
            live = [i for i in group if k < len(streams[i])]
            if not live:
                break
            outs = st.step([states[i] for i in live], [streams[i][k] for i in live],
                           [k == len(streams[i]) - 1 for i in live])
            for i, t in zip(live, outs):
                out[i].append(t)
            k += 1
    return out


__all__ = ["STREAM_MODULES", "Transcript", "chunk_samples", "cut_chunks", "decode_streams", "load_module",
           "stream_transcriber"]
