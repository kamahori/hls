"""The TTS oracle of the megakernel TTS tasks: one engine for every family ``tts_synth`` knows.

``TTSSynthReference`` is the config a verifier owns (the family and the frame cap); its engine,
``TTSSynthEngine``, loads ``tasks/megakernels/servers/tts_synth.py``'s backend for that family from
the mounted snapshot and provides:

- ``Generate``: the reference's own synthesis of each prompt's text (greedy for autoregressive
  families, seeded noise for the rest), as an ``AudioPayload`` carrying its codes when the family
  has them. The audio gate of a codeless family compares a reply against this.
- ``DecodeCodes``: the family's codec decoder alone, for the codec gate.
- ``TeacherForce``: per served code, the greedy gap under teacher forcing on the served prefix,
  for the greedy-codes gate. An item is an ``Envelope`` with the request's ``TextPayload`` and an
  ``AudioPayload`` carrying the served ``codec_codes``.

It follows ``HFASRReference`` (``references.py``): the config is serialized into provenance, the
engine loads in the verifying role's process from ``$HLS_WEIGHTS_DIR``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from hls.core.capabilities import DecodeCodes, Generate, TeacherForce
from hls.core.decode import DecodeConfig, Sample
from hls.core.engine import Engine
from hls.core.model import ModelSpec
from hls.core.payloads import AudioPayload, Envelope, TextPayload
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference

if TYPE_CHECKING:
    from hls.spec.taskspec import TaskSpec


class TTSSynthEngine(ReferenceEngine, Generate, DecodeCodes, TeacherForce):
    """A ``tts_synth`` backend behind HLS's capabilities."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, family: str, max_frames: int,
                 batch_size: int, gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.family = family
        self.max_frames = max_frames
        self.batch_size = batch_size
        self._synth = None

    def _load(self) -> None:
        if self._synth is not None:
            return
        from tasks.megakernels.servers import tts_synth
        self._synth = tts_synth.load(self.family, self._weights_source())
        self._model = getattr(self._synth, "model", self._synth)

    @staticmethod
    def _text(prompt: Envelope) -> str:
        tp = prompt.first_of("text")
        if not isinstance(tp, TextPayload) or not tp.text:
            raise TypeError(f"TTSSynthEngine expects a TextPayload on {prompt.request_id!r}")
        return tp.text

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if isinstance(self.decode, Sample):
            raise NotImplementedError("TTSSynthEngine decodes deterministically only")
        if not prompts:
            return []
        self._load()
        from tasks.megakernels.servers.tts_synth import wav_b64
        synth = self._synth
        step = self.batch_size if synth.batched else 1  # type: ignore[union-attr]
        out: list[Envelope] = []
        for start in range(0, len(prompts), step):
            chunk = prompts[start:start + step]
            utts = synth.synthesize([self._text(p) for p in chunk], self.max_frames)  # type: ignore[union-attr]
            for p, u in zip(chunk, utts):
                out.append(Envelope(request_id=p.request_id, contents=[AudioPayload(
                    audio_b64=wav_b64(u.audio, synth.sample_rate), sample_rate=synth.sample_rate,  # type: ignore[union-attr]
                    codec_codes=u.codes, finish_reason=u.finish,
                    duration_sec=len(u.audio) / synth.sample_rate)],  # type: ignore[union-attr]
                    metadata={"source": "reference"}))
        return out

    async def decode_codes(self, codes_list: list) -> list:
        self._load()
        return self._synth.decode([[list(r) for r in c] for c in codes_list])  # type: ignore[union-attr]

    async def teacher_force(self, items: list) -> list[list[float]]:
        self._load()
        texts, codes = [], []
        for item in items:
            ap = item.first_of("audio")
            if not isinstance(ap, AudioPayload) or ap.codec_codes is None:
                raise TypeError(f"TTSSynthEngine.teacher_force needs served codec_codes on {item.request_id!r}")
            texts.append(self._text(item))
            codes.append([list(r) for r in ap.codec_codes])
        return self._synth.teacher_force(texts, codes)  # type: ignore[union-attr]


class TTSSynthReference(Reference):
    """Config of the TTS oracle (1:1 with ``TTSSynthEngine``)."""

    engine_cls: ClassVar[type[Engine]] = TTSSynthEngine
    #: The ``tts_synth`` family that decodes this checkpoint.
    family: str
    #: Codec frames (80 ms units for a codeless family) one utterance may run to.
    max_frames: int = 1_000
    #: Texts per synthesize call for a family that batches; serialized because batching is part of
    #: what the oracle answers.
    batch_size: int = 8

    def build_engine(self, task: "TaskSpec"):
        return TTSSynthEngine(model_spec=task.model, decode=self.decode, family=self.family,
                              max_frames=self.max_frames, batch_size=self.batch_size,
                              gpu_kind=task.hardware.accelerator.kind)


__all__ = ["TTSSynthEngine", "TTSSynthReference"]
