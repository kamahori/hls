"""Reference oracles of the ASR models transformers 5.17 does not serve: each model's own toolkit.

``ToolkitASRReference`` is the offline oracle: a clip in, the greedy transcript out, decoded by the
toolkit module in ``tasks/megakernels/servers`` (``asr_nemo``, ``asr_funasr``, ``asr_hf_next``, or
``asr_hf``) -- the module the toolkit baseline server (``server_asr_toolkit.py``) decodes through
too. It is ``HFASRReference`` with the toolkit named.

``StreamASRReference`` is the streaming oracle. The verifier hands it every chunk request of the
trace at once; it groups them by ``stream_id``, orders each stream by ``chunk_index``, decodes the
streams chunk by chunk through the toolkit's ``StreamTranscriber`` (``servers/asr_stream.py``:
``decode_streams``, ``batch_size`` streams in lockstep), and answers each chunk with the stream's
transcript after it. A chunk missing from a stream (a request the drive never sent) is decoded as
silence of a full chunk, so the chunks after it keep their place in time.

Both follow ``HFASRReference``: config here, engine loaded in the verify role from the mounted
snapshot, ``Generate`` only, greedy only, and the batch size serialized (batching is part of what an
oracle answers).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pydantic import Field

from hls.core.capabilities import Generate
from hls.core.decode import DecodeConfig, Sample
from hls.core.engine import Engine
from hls.core.model import ModelSpec
from hls.core.payloads import AudioPayload, Envelope, TextPayload
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference

if TYPE_CHECKING:
    from hls.spec.taskspec import TaskSpec

#: Toolkit -> module of its offline ``Transcriber`` (as ``server_asr_toolkit.OFFLINE_MODULES``).
OFFLINE_MODULES = {"hf": "asr_hf", "hfnext": "asr_hf_next", "nemo": "asr_nemo", "funasr": "asr_funasr"}


def _servers_module(name: str):
    from tasks.megakernels.servers.asr_stream import load_module
    return load_module(name)


def _clip(prompt: Envelope):
    from tasks.megakernels.servers.asr_hf import decode_clip

    audio = prompt.first_of("audio")
    if not isinstance(audio, AudioPayload):
        raise TypeError(f"an ASR oracle expects an AudioPayload, got {type(audio)!r}")
    return decode_clip(audio.audio_b64)


class ToolkitASREngine(ReferenceEngine, Generate):
    """Greedy transcription of each prompt's ``AudioPayload`` through a toolkit's ``Transcriber``."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, toolkit: str, options: dict[str, str],
                 max_new_tokens: int, language: str | None, batch_size: int, gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.toolkit = toolkit
        self.options = dict(options)
        self.max_new_tokens = max_new_tokens
        self.language = language
        self.batch_size = batch_size
        self._transcriber = None

    def _load(self) -> None:
        if self._model is not None:
            return
        module = _servers_module(OFFLINE_MODULES[self.toolkit])
        self._transcriber = module.Transcriber(self._weights_source(), language=self.language, **self.options)
        self._model = getattr(self._transcriber, "model", self._transcriber)

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if isinstance(self.decode, Sample):
            raise NotImplementedError("ToolkitASREngine decodes greedily only")
        if not prompts:
            return []
        self._load()

        def cap_of(prompt: Envelope) -> int:
            cap = prompt.metadata.get("max_tokens")
            return int(cap) if isinstance(cap, int) and cap > 0 else self.max_new_tokens

        groups: dict[int, list[int]] = {}
        for i, prompt in enumerate(prompts):
            groups.setdefault(cap_of(prompt), []).append(i)
        answers: dict[int, object] = {}
        for cap, idxs in groups.items():
            for start in range(0, len(idxs), self.batch_size):
                chunk = idxs[start:start + self.batch_size]
                outs = self._transcriber.transcribe([_clip(prompts[i]) for i in chunk], cap)  # type: ignore[union-attr]
                for i, out in zip(chunk, outs):
                    answers[i] = out
        return [Envelope(request_id=p.request_id,
                         contents=[TextPayload(text=answers[i].text, tokens=answers[i].token_ids or None,  # type: ignore[attr-defined]
                                               finish_reason="stop")],
                         metadata={"source": "reference"})
                for i, p in enumerate(prompts)]


class ToolkitASRReference(Reference):
    """Config of a toolkit's greedy offline ASR oracle (1:1 with ``ToolkitASREngine``)."""

    engine_cls: ClassVar[type[Engine]] = ToolkitASREngine
    #: The toolkit module that decodes (``OFFLINE_MODULES``).
    toolkit: str
    #: Constructor options of the toolkit's ``Transcriber``, as strings.
    options: dict[str, str] = Field(default_factory=dict)
    max_new_tokens: int = 440
    language: str | None = "en"
    #: Clips per decode call; serialized because batching is part of what the oracle answers.
    batch_size: int = 8

    def build_engine(self, task: "TaskSpec"):
        return ToolkitASREngine(model_spec=task.model, decode=self.decode, toolkit=self.toolkit, options=self.options,
                                max_new_tokens=self.max_new_tokens, language=self.language,
                                batch_size=self.batch_size, gpu_kind=task.hardware.accelerator.kind)


class StreamASREngine(ReferenceEngine, Generate):
    """The streaming decode of every stream the prompts belong to; each prompt (one chunk) answered
    with its stream's transcript after that chunk."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, toolkit: str, options: dict[str, str],
                 chunk_ms: int, language: str | None, batch_size: int, gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.toolkit = toolkit
        self.options = dict(options)
        self.chunk_ms = chunk_ms
        self.language = language
        self.batch_size = batch_size
        self._st = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from tasks.megakernels.servers.asr_stream import stream_transcriber
        self._st = stream_transcriber(self.toolkit, self._weights_source(), chunk_ms=self.chunk_ms,
                                      language=self.language, options=self.options)
        self._model = getattr(self._st, "model", self._st)

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        import numpy as np

        from tasks.megakernels.servers.asr_stream import chunk_samples, decode_streams

        if isinstance(self.decode, Sample):
            raise NotImplementedError("StreamASREngine decodes greedily only")
        if not prompts:
            return []
        self._load()
        # stream id -> {chunk index: prompt position}, streams in first-seen order.
        streams: dict[str, dict[int, int]] = {}
        for i, p in enumerate(prompts):
            sid = str(p.metadata.get("stream_id", p.request_id))
            idx = int(p.metadata.get("chunk_index", 0))
            if idx in streams.setdefault(sid, {}):
                raise ValueError(f"stream {sid!r} has chunk {idx} twice")
            streams[sid][idx] = i
        silence = np.zeros(chunk_samples(self.chunk_ms), dtype=np.float32)
        order = list(streams)
        audio = []
        for sid in order:
            chunks = streams[sid]
            audio.append([_clip(prompts[chunks[k]]) if k in chunks else silence for k in range(max(chunks) + 1)])
        decoded = decode_streams(self._st, audio, self.batch_size)
        answers: dict[int, object] = {}
        for sid, outs in zip(order, decoded):
            for k, i in streams[sid].items():
                answers[i] = outs[k]
        return [Envelope(request_id=p.request_id,
                         contents=[TextPayload(text=answers[i].text, tokens=answers[i].token_ids or None,  # type: ignore[attr-defined]
                                               finish_reason="stop")],
                         metadata={"source": "reference"})
                for i, p in enumerate(prompts)]


class StreamASRReference(Reference):
    """Config of a toolkit's greedy streaming ASR oracle (1:1 with ``StreamASREngine``)."""

    engine_cls: ClassVar[type[Engine]] = StreamASREngine
    toolkit: str
    options: dict[str, str] = Field(default_factory=dict)
    chunk_ms: int
    language: str | None = "en"
    #: Streams decoded in lockstep; serialized because batching is part of what the oracle answers.
    batch_size: int = 8

    def build_engine(self, task: "TaskSpec"):
        return StreamASREngine(model_spec=task.model, decode=self.decode, toolkit=self.toolkit, options=self.options,
                               chunk_ms=self.chunk_ms, language=self.language, batch_size=self.batch_size,
                               gpu_kind=task.hardware.accelerator.kind)


__all__ = ["OFFLINE_MODULES", "StreamASREngine", "StreamASRReference", "ToolkitASREngine", "ToolkitASRReference"]
