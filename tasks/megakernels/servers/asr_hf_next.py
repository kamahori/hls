"""Greedy speech-to-text for the checkpoints transformers 5.17 cannot load, on transformers 5.27.

The sibling of ``asr_hf`` (same ``Transcriber`` interface, same ``Transcript``), for the image that
pins transformers 5.27.0 (``locks/asr-hfnext-reference.in``). One module serves both the reference
engine and the generic baseline server (``server_asr_toolkit.py --toolkit hfnext``), so the oracle
and the baseline cannot drift apart on how a model is prompted or decoded.

How a model is driven depends on its ``config.json`` ``model_type``:

- ``omniasr_ctc`` (Omnilingual ASR CTC, native in 5.27): one forward pass, frame argmax, repeats
  collapsed and blank/pad dropped. Lower-case, unpunctuated, and it takes no language hint (the
  model card: "does not take a language hint"), so ``language`` is ignored.
- ``granite_speech_nar`` (Granite Speech 4.1 NAR, the checkpoint's own remote code, the only model
  loaded with ``trust_remote_code``): the encoder's CTC hypothesis is edited by a bidirectional LLM
  in one forward pass (``model.transcribe``); the clips of a batch are packed into one LLM sequence.
  It takes no language hint either. The model card asks for ``flash_attention_2``; transformers 5.27
  builds a block-diagonal packed mask for ``sdpa`` (the default here), and ``attn_implementation``
  is an option.
- ``nemo_speechlm`` / ``nemotron3_5_transcribe`` (Nemotron 3.5 Transcribe, native in 5.27): a chat
  prompt through ``apply_transcription_request`` (thinking off), then ``generate``. The prompt is
  the model card's verbatim-ASR prompt ("Language: as spoken", which vLLM's transcription endpoint
  also sends); ``name_language=true`` names ``language`` in it instead ("Language: English").

CTC and NAR models run no token loop, so ``max_new_tokens`` does not bound them (as ``asr_hf``'s
CTC path). Imports torch lazily, so importing this module costs nothing.
"""

from __future__ import annotations

import json
import os
from typing import Any

try:
    from tasks.megakernels.servers.asr_hf import SAMPLE_RATE, Transcriber as _HFTranscriber, Transcript, decode_clip
except ImportError:  # the image copies the servers dir flat into /app
    from asr_hf import SAMPLE_RATE, Transcriber as _HFTranscriber, Transcript, decode_clip  # type: ignore[no-redef]

#: Model types (config.json ``model_type``) by how they are driven.
FAMILIES: dict[str, str] = {
    "omniasr_ctc": "ctc",
    "granite_speech_nar": "nar_edit",
    "nemo_speechlm": "speechlm",
    "nemotron3_5_transcribe": "speechlm",
}

#: The only model types whose checkpoint code is run (``trust_remote_code``).
REMOTE_CODE = frozenset({"granite_speech_nar"})

#: Language names for Nemotron's prompt when ``name_language`` is set (ISO 639-1 -> English name).
LANGUAGE_NAMES: dict[str, str] = {
    "ar": "Arabic", "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "et": "Estonian", "fi": "Finnish", "fr": "French", "hi": "Hindi",
    "hr": "Croatian", "hu": "Hungarian", "it": "Italian", "ja": "Japanese", "ko": "Korean",
    "lt": "Lithuanian", "lv": "Latvian", "mt": "Maltese", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian",
    "sv": "Swedish", "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese",
}


def family_of(model_type: str) -> str:
    try:
        return FAMILIES[model_type]
    except KeyError:
        raise ValueError(f"no transformers-5.27 ASR path for model_type {model_type!r}; known: {sorted(FAMILIES)}") from None


def model_type_of(src: str) -> str:
    """``model_type`` of the checkpoint directory *src*, read without running any of its code."""
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        return json.load(f)["model_type"]


def _flag(value: Any) -> bool:
    # Server options arrive as strings ("--option name_language=true").
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class Transcriber(_HFTranscriber):
    """A loaded checkpoint that transcribes 16 kHz mono float32 arrays greedily, one batch at a time."""

    def __init__(self, src: str, *, language: str | None = "en", device: str | None = None,
                 dtype: str = "bfloat16", attn_implementation: str | None = None,
                 name_language: bool | str = False, prompt: str | None = None) -> None:
        import torch  # type: ignore[import-untyped]
        import transformers  # type: ignore[import-untyped]
        from transformers import AutoProcessor  # type: ignore[import-untyped]

        self.model_type = model_type_of(src)
        self.family = family_of(self.model_type)
        self.language = language
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = getattr(torch, dtype) if self.device != "cpu" else torch.float32
        remote = self.model_type in REMOTE_CODE
        # transformers 5.27 swaps layers for kernels fetched from the Hub at load time unless told not
        # to: code outside the image, at whatever version the Hub serves then. The reference runs
        # the model's own torch code.
        load: dict[str, Any] = {"local_files_only": True, "dtype": self.dtype, "device_map": self.device,
                                "use_kernels": False}
        if remote:
            load["trust_remote_code"] = True
            load["attn_implementation"] = attn_implementation or "sdpa"
            from transformers import AutoModel  # type: ignore[import-untyped]
            model_cls = AutoModel
        else:
            if attn_implementation:
                load["attn_implementation"] = attn_implementation
            from transformers import AutoConfig  # type: ignore[import-untyped]
            arch = (getattr(AutoConfig.from_pretrained(src, local_files_only=True), "architectures", None) or [""])[0]
            model_cls = getattr(transformers, arch, None)
            if model_cls is None:
                raise RuntimeError(f"transformers {transformers.__version__} has no class {arch!r}, which {src!r} declares")
        self.processor = AutoProcessor.from_pretrained(src, local_files_only=True, trust_remote_code=remote)
        self.model = model_cls.from_pretrained(src, **load).eval()

        self.prompt = prompt
        if self.family == "speechlm" and prompt is None:
            self.prompt = self.processor.default_transcription_prompt
            if _flag(name_language) and language:
                name = LANGUAGE_NAMES.get(language, language)
                self.prompt = self.prompt.replace("Language: as spoken", f"Language: {name}")
        tok = getattr(self.processor, "tokenizer", None)
        gen = getattr(self.model, "generation_config", None)
        #: Ids a batched decode pads a shorter sequence with; trailing ones are not emitted tokens.
        self.pad_ids = {i for i in (getattr(tok, "pad_token_id", None), getattr(gen, "pad_token_id", None))
                        if isinstance(i, int)}

    # -- one batch ---------------------------------------------------------------------------

    def transcribe(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        """Transcripts of *clips* (float32 arrays at 16 kHz), decoded as one batch.

        Batching reassociates floating-point work (and, for Granite NAR, the encoder's blocks see
        the padding of a shorter clip), so the batch a clip is decoded in is part of what it decodes
        to; the reference fixes its batch size and serializes it."""
        import torch  # type: ignore[import-untyped]

        if not clips:
            return []
        with torch.inference_mode():
            if self.family == "ctc":
                return self._omni_ctc(clips)
            if self.family == "nar_edit":
                return self._nar_edit(clips)
            return self._speechlm(clips, max_new_tokens)

    def _omni_ctc(self, clips: list[Any]) -> list[Transcript]:
        import torch  # type: ignore[import-untyped]

        inputs = self._to_device(self.processor(list(clips), sampling_rate=SAMPLE_RATE, return_tensors="pt"))
        # Frame argmax, padded frames set to pad_token_id.
        frames = self.model.generate(**inputs)
        dropped = {i for i in (getattr(self.model.config, "blank_token_id", None), self.model.config.pad_token_id)
                   if isinstance(i, int)}
        out = []
        for row in frames:
            collapsed = torch.unique_consecutive(row).tolist()
            emitted = [int(i) for i in collapsed if i not in dropped]
            text = self.processor.decode(row, skip_special_tokens=True)
            out.append(Transcript(text=text.strip(), token_ids=emitted))
        return out

    def _nar_edit(self, clips: list[Any]) -> list[Transcript]:
        import numpy as np
        import torch  # type: ignore[import-untyped]

        audio = [torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)) for c in clips]
        inputs = self.processor(audio, device=self.device)
        preds = self.model.transcribe(**inputs).preds
        texts = self.processor.batch_decode(preds)
        return [Transcript(text=t.strip(), token_ids=[int(i) for i in p.tolist()]) for t, p in zip(texts, preds)]

    def _speechlm(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        import numpy as np

        audio = [np.ascontiguousarray(c, dtype=np.float32) for c in clips]
        inputs = self._to_device(self.processor.apply_transcription_request(
            audio, prompt=self.prompt, processor_kwargs={"audio_kwargs": {"sampling_rate": SAMPLE_RATE}}))
        out = self.model.generate(**inputs, **self._greedy(max_new_tokens))
        seqs = out.sequences if hasattr(out, "sequences") else out
        seqs = seqs[:, inputs["input_ids"].shape[1]:]
        texts = self.processor.batch_decode(seqs, skip_special_tokens=True)
        return [Transcript(text=t.strip(), token_ids=self._ids(s)) for t, s in zip(texts, seqs)]


__all__ = ["FAMILIES", "LANGUAGE_NAMES", "REMOTE_CODE", "SAMPLE_RATE", "Transcriber", "Transcript", "decode_clip",
           "family_of", "model_type_of"]
