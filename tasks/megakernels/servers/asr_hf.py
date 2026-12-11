"""Greedy speech-to-text through transformers, for any architecture transformers 5.17 serves.

One module, two users: the ASR reference engine (``tasks.megakernels.common.references``) and the
transformers baseline server (``server_hf_asr.py``, which the baseline image holds beside this
file). Both decode through ``Transcriber.transcribe``, so the oracle and the baseline cannot drift
apart on how a model is prompted or decoded.

How a model is driven depends on its family, read from its ``config.json``:

- ``whisper``: features padded to the 30-second window, ``generate`` pinned to ``language`` and the
  transcribe task; above 30 s the sequential long-form path (timestamps on, full features).
- ``transcription_request``: models whose processor builds its own prompt
  (``apply_transcription_request``: Canary, Qwen3-ASR).
- ``chat``: audio LLMs prompted through their chat template with the audio token (Granite Speech).
- ``seq2seq``: other encoder-decoders (Moonshine): features in, ``generate`` out.
- ``ctc``: one forward pass, argmax, collapsed by the processor (Parakeet CTC).
- ``transducer``: RNN-T / TDT greedy decoding through the model's ``generate`` (Parakeet RNN-T,
  TDT), decoded without collapsing repeats.

Every path decodes greedily (``do_sample=False, num_beams=1``) and honours a per-request token cap.
Imports torch lazily, so importing this module costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SAMPLE_RATE = 16_000
#: Seconds of audio Whisper's encoder reads in one pass.
WHISPER_WINDOW_SEC = 30
#: What a chat-prompted audio LLM is asked (Granite Speech's model card).
CHAT_INSTRUCTION = "transcribe the speech with proper punctuation and capitalization."
#: Seconds of audio a chat-prompted audio LLM reads per prompt; longer clips are windowed.
CHAT_WINDOW_SEC = 30

#: Model types (config.json ``model_type``) by how they are driven.
FAMILIES: dict[str, str] = {
    "whisper": "whisper",
    "canary": "transcription_request",
    "qwen3_asr": "transcription_request",
    "granite_speech": "chat",
    "granite_speech_plus": "chat",
    "moonshine": "seq2seq",
    "parakeet_ctc": "ctc",
    "parakeet_rnnt": "transducer",
    "parakeet_tdt": "transducer",
}


def family_of(model_type: str) -> str:
    try:
        return FAMILIES[model_type]
    except KeyError:
        raise ValueError(f"no transformers ASR path for model_type {model_type!r}; known: {sorted(FAMILIES)}") from None


@dataclass
class Transcript:
    text: str
    token_ids: list[int]


class Transcriber:
    """A loaded checkpoint that transcribes 16 kHz mono float32 arrays greedily."""

    def __init__(self, src: str, *, language: str | None = "en", device: str | None = None,
                 dtype: str = "bfloat16", target_language: str | None = None) -> None:
        import torch  # type: ignore[import-untyped]
        import transformers  # type: ignore[import-untyped]
        from transformers import AutoConfig, AutoProcessor  # type: ignore[import-untyped]

        config = AutoConfig.from_pretrained(src, local_files_only=True)
        self.model_type = config.model_type
        self.family = family_of(self.model_type)
        arch = (getattr(config, "architectures", None) or [""])[0]
        model_cls = getattr(transformers, arch, None)
        if model_cls is None:
            raise RuntimeError(f"transformers {transformers.__version__} has no class {arch!r}, which {src!r} declares")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = getattr(torch, dtype) if self.device != "cpu" else torch.float32
        self.processor = AutoProcessor.from_pretrained(src, local_files_only=True)
        self.model = model_cls.from_pretrained(src, local_files_only=True)
        self.model.to(device=self.device, dtype=self.dtype).eval()
        self.language = language
        #: Speech translation: the language the text is written in (Canary); None transcribes.
        self.target_language = target_language
        if target_language is not None and self.model_type != "canary":
            raise ValueError(f"speech translation is wired for Canary only, not {self.model_type!r}")
        tok = getattr(self.processor, "tokenizer", None)
        gen = getattr(self.model, "generation_config", None)
        #: Ids a batched decode pads a shorter sequence with; trailing ones are not emitted tokens.
        self.pad_ids = {i for i in (getattr(tok, "pad_token_id", None), getattr(gen, "pad_token_id", None))
                        if isinstance(i, int)}

    def _ids(self, seq) -> list[int]:
        ids = [int(x) for x in seq.tolist()]
        while ids and ids[-1] in self.pad_ids:
            ids.pop()
        return ids

    # -- one batch ---------------------------------------------------------------------------

    def transcribe(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        """Transcripts of *clips* (float32 arrays at 16 kHz), decoded as one batch.

        Batching reassociates floating-point work, so the batch a clip is decoded in is part of
        what it decodes to; the reference fixes its batch size and serializes it."""
        import torch  # type: ignore[import-untyped]

        if not clips:
            return []
        with torch.inference_mode():
            if self.family == "whisper":
                return [self._whisper(c, max_new_tokens) for c in clips]
            if self.family == "ctc":
                return self._ctc(clips)
            if self.family == "transducer":
                return self._transducer(clips, max_new_tokens)
            if self.family == "chat" and any(len(c) > SAMPLE_RATE * CHAT_WINDOW_SEC for c in clips):
                return self._chunked(clips, max_new_tokens)
            return self._generate(clips, max_new_tokens)

    def _chunked(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        """Clips longer than ``CHAT_WINDOW_SEC`` cut into consecutive windows of that length, each
        transcribed as its own prompt (all windows of the batch decoded together), and joined in
        order: what vLLM's own speech-to-text path does for these models, which read at most 30 s
        per prompt and otherwise drop and repeat words."""
        width = SAMPLE_RATE * CHAT_WINDOW_SEC
        pieces, owner = [], []
        for i, c in enumerate(clips):
            for start in range(0, max(len(c), 1), width):
                pieces.append(c[start:start + width])
                owner.append(i)
        outs = self._generate(pieces, max_new_tokens)
        texts: list[list[str]] = [[] for _ in clips]
        ids: list[list[int]] = [[] for _ in clips]
        for i, out in zip(owner, outs):
            if out.text:
                texts[i].append(out.text)
            ids[i].extend(out.token_ids)
        return [Transcript(text=" ".join(t), token_ids=x[:max_new_tokens]) for t, x in zip(texts, ids)]

    def _greedy(self, max_new_tokens: int) -> dict:
        return {"max_new_tokens": max_new_tokens, "do_sample": False, "num_beams": 1}

    def _to_device(self, inputs):
        out = inputs.to(self.device)
        for key, value in out.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                out[key] = value.to(self.dtype)
        return out

    def _whisper(self, clip, max_new_tokens: int) -> Transcript:
        long_form = len(clip) > SAMPLE_RATE * WHISPER_WINDOW_SEC
        feats = self.processor(clip, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                               **({"truncation": False, "padding": "longest", "return_attention_mask": True}
                                  if long_form else {}))
        kwargs = self._greedy(max_new_tokens)
        if long_form:
            kwargs["return_timestamps"] = True
        if self.language is not None:
            kwargs.update(language=self.language, task="transcribe")
        out = self.model.generate(**self._to_device(feats), **kwargs)
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0].strip()
        return Transcript(text=text, token_ids=self._ids(out[0]))

    def _prompted_inputs(self, clips: list[Any]):
        if self.family == "transcription_request":
            lang = self.language or "en"
            if self.model_type == "canary":
                return self.processor.apply_transcription_request(audio=list(clips), source_language=lang,
                                                                  target_language=self.target_language)
            return self.processor.apply_transcription_request(audio=list(clips), language=lang)
        if self.family == "chat":
            tok = self.processor.tokenizer
            prompt = tok.apply_chat_template([{"role": "user", "content": "<|audio|>" + CHAT_INSTRUCTION}],
                                             tokenize=False, add_generation_prompt=True)
            prev = tok.padding_side
            tok.padding_side = "left"
            try:
                return self.processor([prompt] * len(clips), list(clips), return_tensors="pt", padding=True)
            finally:
                tok.padding_side = prev
        return self.processor(list(clips), sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True,
                              return_attention_mask=True)

    def _generate(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        inputs = self._to_device(self._prompted_inputs(clips))
        out = self.model.generate(**inputs, **self._greedy(max_new_tokens))
        seqs = out.sequences if hasattr(out, "sequences") else out
        # Decoder-only audio LLMs return the prompt ahead of the answer; encoder-decoders do not.
        prompt = inputs.get("input_ids")
        if self.family in ("chat", "transcription_request") and prompt is not None \
                and seqs.shape[1] > prompt.shape[1] and bool((seqs[:, :prompt.shape[1]] == prompt).all()):
            seqs = seqs[:, prompt.shape[1]:]
        texts = self.processor.batch_decode(seqs, skip_special_tokens=True)
        return [Transcript(text=t.strip(), token_ids=self._ids(s)) for t, s in zip(texts, seqs)]

    def _features(self, clips: list[Any]):
        return self._to_device(self.processor(list(clips), sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                              padding=True, return_attention_mask=True))

    def _ctc(self, clips: list[Any]) -> list[Transcript]:
        import torch  # type: ignore[import-untyped]

        inputs = self._features(clips)
        logits = self.model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)
        texts = self.processor.batch_decode(ids, skip_special_tokens=True)
        # The token ids a CTC model emits are its frames' argmax with blanks and repeats collapsed.
        blank = getattr(self.model.config, "pad_token_id", None)
        out = []
        for t, frame_ids in zip(texts, ids.tolist()):
            emitted = [i for k, i in enumerate(frame_ids) if i != blank and (k == 0 or i != frame_ids[k - 1])]
            out.append(Transcript(text=t.strip(), token_ids=emitted))
        return out

    def _transducer(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        out = self.model.generate(**self._features(clips), return_dict_in_generate=True)
        seqs = out.sequences if hasattr(out, "sequences") else out
        capped = [self._ids(s)[:max_new_tokens] for s in seqs]
        texts = self.processor.batch_decode(capped, skip_special_tokens=True)
        return [Transcript(text=t.strip(), token_ids=ids) for t, ids in zip(texts, capped)]


def decode_clip(audio_b64: str):
    """A base64 WAV as a float32 mono array at 16 kHz, resampled when it is not."""
    import base64
    import io

    import numpy as np
    import soundfile as sf  # type: ignore[import-untyped]

    if not audio_b64:
        return np.zeros(0, dtype=np.float32)
    array, sr = sf.read(io.BytesIO(base64.b64decode(audio_b64)), dtype="float32", always_2d=False)
    if array.ndim > 1:
        array = array.mean(axis=1)
    if sr != SAMPLE_RATE:
        import soxr  # type: ignore[import-untyped]
        array = soxr.resample(array, sr, SAMPLE_RATE).astype(np.float32)
    return array


__all__ = ["CHAT_INSTRUCTION", "FAMILIES", "SAMPLE_RATE", "Transcriber", "Transcript", "decode_clip", "family_of"]
