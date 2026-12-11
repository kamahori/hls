"""Speech-to-text through FunASR's own model code, for SenseVoice (``FunAudioLLM/SenseVoiceSmall``).

One module, two users: the ASR reference engine and the toolkit baseline server
(``server_asr_toolkit.py --toolkit funasr``), so the oracle and the baseline decode alike.

The checkpoint directory (``model.pt``, ``config.yaml``, ``configuration.json``, ``am.mvn`` and
the BPE model) is loaded by ``funasr.AutoModel`` from its local path: a local path never reaches
ModelScope or the Hugging Face Hub, and ``disable_update`` skips FunASR's version check. No VAD
model is attached, so ``generate`` runs the plain batched path (``AutoModel.inference``): the clips
are features of one padded batch through the encoder, then CTC greedy (argmax, repeats collapsed,
blanks dropped) per clip.

SenseVoice is told the language and the text-normalization mode by query embeddings prepended to
the features: ``language`` (``"en"``) and ``use_itn`` (default True, as FunASR's SenseVoice demo
runs it: punctuation and casing in the text). Its output starts with tags
(``<|en|><|NEUTRAL|><|Speech|><|withitn|>``); the transcript is the text with every ``<|...|>``
tag removed (``rich_transcription_postprocess`` would put emoji in place of emotion/event tags),
and ``token_ids`` are the emitted ids, tag tokens included. A CTC model emits a whole clip in one
pass, so the token cap does not apply. Imports torch and funasr lazily.
"""

from __future__ import annotations

import re
from typing import Any

try:
    from tasks.megakernels.servers.asr_hf import Transcript
except ImportError:  # flat in an image's /app
    from asr_hf import Transcript  # type: ignore[no-redef]

SAMPLE_RATE = 16_000
_TAG = re.compile(r"<\|[^|]*\|>")


def strip_tags(text: str) -> str:
    """SenseVoice's text without its language/emotion/event/ITN tags."""
    return " ".join(_TAG.sub(" ", text).split())


def _as_bool(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")


class Transcriber:
    """A SenseVoice checkpoint directory that transcribes 16 kHz mono float32 arrays greedily."""

    def __init__(self, src: str, *, language: str | None = "en", device: str | None = None,
                 use_itn: bool | str = True, ncpu: int | str = 4) -> None:
        import torch  # type: ignore[import-untyped]
        from funasr import AutoModel  # type: ignore[import-untyped]

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.language = language or "auto"
        self.use_itn = _as_bool(use_itn)
        self.automodel = AutoModel(model=src, device=self.device, disable_update=True, disable_pbar=True,
                                   disable_log=True, ncpu=int(ncpu))
        self.model = self.automodel.model
        self.tokenizer = self.automodel.kwargs["tokenizer"]
        # SenseVoice's inference decodes each clip's emitted ids with the tokenizer, in batch
        # order, and returns only the text: record the ids on the way through. ``generate`` is
        # handed this tokenizer explicitly (AutoModel resets its kwargs to a deep copy per call).
        self._emitted: list[list[int]] | None = None
        decode = self.tokenizer.decode

        def recording_decode(ids, *args, **kwargs):
            if self._emitted is not None:
                self._emitted.append([int(i) for i in ids])
            return decode(ids, *args, **kwargs)

        self.tokenizer.decode = recording_decode

    def transcribe(self, clips: list[Any], max_new_tokens: int = 0) -> list[Transcript]:
        """Transcripts of *clips* (float32 arrays at 16 kHz), decoded as one FunASR batch.

        ``max_new_tokens`` is accepted for the interface; CTC emits a clip in one pass."""
        import numpy as np

        if not clips:
            return []
        inputs = [np.asarray(c, dtype=np.float32) for c in clips]
        self._emitted = []
        try:
            res = self.automodel.generate(input=inputs, cache={}, language=self.language, use_itn=self.use_itn,
                                          batch_size=len(inputs), fs=SAMPLE_RATE,
                                          tokenizer=self.tokenizer)
            emitted = self._emitted
        finally:
            self._emitted = None
        if len(res) != len(inputs) or len(emitted) != len(inputs):
            raise RuntimeError(f"FunASR returned {len(res)} results ({len(emitted)} decodes) for {len(inputs)} clips")
        return [Transcript(text=strip_tags(r["text"]), token_ids=ids) for r, ids in zip(res, emitted)]


__all__ = ["SAMPLE_RATE", "Transcriber", "strip_tags"]
