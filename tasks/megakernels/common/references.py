"""Reference oracles of the megakernel media tasks that HLS has no class for.

``HFASRReference`` is the greedy transformers oracle of every ASR checkpoint transformers serves:
Whisper, Canary, Qwen3-ASR, Granite Speech, Moonshine and the Parakeet CTC / RNN-T / TDT models.
Its engine decodes through ``tasks/megakernels/servers/asr_hf.py``, the module the transformers
baseline server runs too, so the oracle and that baseline prompt and decode a model identically.
It follows ``hls.reference.asr.WhisperReference`` (config here, engine loaded in the verify role
from the mounted snapshot, ``Generate`` only) and reads the model from ``task.model``.

``HFChatReference`` is the greedy transformers oracle of a multimodal chat model (Qwen3-VL,
SmolVLM2, Gemma 3n, Qwen2.5-Omni, ...): each prompt's images, audio and text become one user turn
of the checkpoint's own chat template (``processor.apply_chat_template``), and the answer is the
text generated after it. An omni model answers through its thinker (text only).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from hls.core.capabilities import Generate
from hls.core.decode import DecodeConfig, Sample
from hls.core.engine import Engine
from hls.core.model import ModelSpec
from hls.core.payloads import AudioPayload, Envelope, ImagePayload, TextPayload
from hls.core.video import VideoPayload
from hls.reference.engines import ReferenceEngine
from hls.reference.references import Reference

if TYPE_CHECKING:
    from hls.spec.taskspec import TaskSpec


class HFASREngine(ReferenceEngine, Generate):
    """Greedy transcription of each prompt's ``AudioPayload`` through ``asr_hf.Transcriber``."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, max_new_tokens: int,
                 language: str | None, batch_size: int, gpu_kind: str | None = None,
                 target_language: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.max_new_tokens = max_new_tokens
        self.language = language
        self.target_language = target_language
        self.batch_size = batch_size
        self._transcriber = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from tasks.megakernels.servers.asr_hf import Transcriber
        self._transcriber = Transcriber(self._weights_source(), language=self.language,
                                        target_language=self.target_language)
        self._model = self._transcriber.model

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if isinstance(self.decode, Sample):
            raise NotImplementedError("HFASREngine decodes greedily only")
        if not prompts:
            return []
        self._load()
        from tasks.megakernels.servers.asr_hf import decode_clip

        def cap_of(prompt: Envelope) -> int:
            cap = prompt.metadata.get("max_tokens")
            return int(cap) if isinstance(cap, int) and cap > 0 else self.max_new_tokens

        # One generate call takes one cap: group by it, then batch in arrival order.
        groups: dict[int, list[int]] = {}
        for i, prompt in enumerate(prompts):
            groups.setdefault(cap_of(prompt), []).append(i)
        answers: dict[int, object] = {}
        for cap, idxs in groups.items():
            for start in range(0, len(idxs), self.batch_size):
                chunk = idxs[start:start + self.batch_size]
                clips = []
                for i in chunk:
                    audio = prompts[i].first_of("audio")
                    if not isinstance(audio, AudioPayload):
                        raise TypeError(f"HFASREngine expects an AudioPayload, got {type(audio)!r}")
                    clips.append(decode_clip(audio.audio_b64))
                for i, out in zip(chunk, self._transcriber.transcribe(clips, cap)):  # type: ignore[union-attr]
                    answers[i] = out
        return [Envelope(request_id=p.request_id,
                         contents=[TextPayload(text=answers[i].text, tokens=answers[i].token_ids,  # type: ignore[attr-defined]
                                               finish_reason="stop")],
                         metadata={"source": "reference"})
                for i, p in enumerate(prompts)]


class HFASRReference(Reference):
    """Config of the greedy transformers ASR oracle (1:1 with ``HFASREngine``)."""

    engine_cls: ClassVar[type[Engine]] = HFASREngine
    max_new_tokens: int = 440
    #: ISO code the decode is pinned to (Whisper, Canary, Qwen3-ASR); None lets the model detect it.
    language: str | None = "en"
    #: Speech translation (Canary): the language the text is written in; None transcribes.
    target_language: str | None = None
    #: Clips per generate call. Part of what the oracle answers (batching reassociates
    #: floating-point work), so serialized rather than left as a private default.
    batch_size: int = 8

    def build_engine(self, task: "TaskSpec"):
        return HFASREngine(model_spec=task.model, decode=self.decode, max_new_tokens=self.max_new_tokens,
                           language=self.language, batch_size=self.batch_size,
                           gpu_kind=task.hardware.accelerator.kind, target_language=self.target_language)


#: Extra ``generate`` arguments by model type.
_CHAT_GENERATE: dict[str, dict] = {}


class HFChatEngine(ReferenceEngine, Generate):
    """Greedy answers of a transformers multimodal chat model, one batch of prompts at a time."""

    def __init__(self, *, model_spec: ModelSpec, decode: DecodeConfig, max_new_tokens: int, batch_size: int,
                 gpu_kind: str | None = None) -> None:
        super().__init__(model_spec=model_spec, decode=decode, gpu_kind=gpu_kind)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self._processor = None
        self._model_type = ""

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore[import-untyped]
        import transformers  # type: ignore[import-untyped]
        from transformers import AutoConfig, AutoProcessor  # type: ignore[import-untyped]

        src = self._weights_source()
        config = AutoConfig.from_pretrained(src, local_files_only=True)
        self._model_type = config.model_type
        model = None
        for auto in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            try:
                model = getattr(transformers, auto).from_pretrained(src, dtype="auto", local_files_only=True)
                break
            except (ValueError, KeyError, AttributeError):
                continue
        if model is None:
            arch = (getattr(config, "architectures", None) or [""])[0]
            cls = getattr(transformers, arch, None)
            if cls is None:
                raise RuntimeError(f"transformers {transformers.__version__} cannot load {src!r} ({arch!r})")
            model = cls.from_pretrained(src, dtype="auto", local_files_only=True)
        # An omni model answers text through its thinker: generate with it alone, so the speech
        # stages are neither loaded onto the GPU nor run.
        if getattr(model, "thinker", None) is not None:
            model = model.thinker
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = model.to(device).eval()
        self._processor = AutoProcessor.from_pretrained(src, local_files_only=True)

    @staticmethod
    def _parts(prompt: Envelope) -> list[dict]:
        import io

        from PIL import Image as PILImage  # type: ignore[import-untyped]

        from hls.core.image import decode_image_bytes
        from tasks.megakernels.servers.asr_hf import decode_clip

        parts: list[dict] = []
        for p in prompt.contents:
            if isinstance(p, ImagePayload):
                parts.append({"type": "image",
                              "image": PILImage.open(io.BytesIO(decode_image_bytes(p.image_b64))).convert("RGB")})
            elif isinstance(p, AudioPayload):
                parts.append({"type": "audio", "audio": decode_clip(p.audio_b64)})
            elif isinstance(p, VideoPayload):
                parts.append({"type": "video", "video": p})
            elif isinstance(p, TextPayload):
                parts.append({"type": "text", "text": p.text or ""})
        if not parts:
            raise TypeError(f"HFChatEngine got an empty prompt for {prompt.request_id!r}")
        return parts

    @staticmethod
    def _video(p: VideoPayload):
        """A video payload's frames as one (frames, height, width, 3) array, and their metadata: frame ``k``
        is at ``k / fps`` seconds, every frame kept (no resampling)."""
        import base64
        import io

        import numpy as np
        from PIL import Image as PILImage  # type: ignore[import-untyped]
        from transformers.video_utils import VideoMetadata  # type: ignore[import-untyped]

        frames = np.stack([np.asarray(PILImage.open(io.BytesIO(base64.b64decode(f))).convert("RGB"))
                           for f in p.frames_b64])
        n = len(p.frames_b64)
        meta = VideoMetadata(total_num_frames=n, fps=p.fps, width=int(frames.shape[2]), height=int(frames.shape[1]),
                             duration=n / p.fps, frames_indices=list(range(n)), video_backend="jpeg_sequence")
        return frames, meta

    def _inputs_with_video(self, convos: list[list[dict]]):
        """Processor inputs for conversations holding videos: the chat template renders the text with a
        placeholder per video, and the processor reads the frames with their own metadata, unsampled."""
        images, videos, metas = [], [], []
        for convo in convos:
            for part in convo[0]["content"]:
                if part["type"] == "image":
                    images.append(part["image"])
                elif part["type"] == "video":
                    frames, meta = self._video(part.pop("video"))
                    videos.append(frames)
                    metas.append(meta)
        texts = [self._processor.apply_chat_template(c, add_generation_prompt=True, tokenize=False)  # type: ignore[union-attr]
                 for c in convos]
        return self._processor(text=texts, images=images or None, videos=videos, video_metadata=metas,  # type: ignore[misc]
                               do_sample_frames=False, padding=True, return_tensors="pt")

    def answer(self, prompts: list[Envelope], max_new: int) -> list[str]:
        """Greedy answers to *prompts*, as one left-padded batch."""
        import torch  # type: ignore[import-untyped]

        convos = [[{"role": "user", "content": self._parts(p)}] for p in prompts]
        tok = getattr(self._processor, "tokenizer", None)
        prev = getattr(tok, "padding_side", None)
        if tok is not None:
            tok.padding_side = "left"
        try:
            if any(part["type"] == "video" for c in convos for part in c[0]["content"]):
                inputs = self._inputs_with_video(convos)
            else:
                inputs = self._processor.apply_chat_template(  # type: ignore[union-attr]
                    convos, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                    padding=True)
        finally:
            if tok is not None and prev is not None:
                tok.padding_side = prev
        inputs = inputs.to(self._model.device)  # type: ignore[union-attr]
        for key, value in inputs.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                inputs[key] = value.to(self._model.dtype)  # type: ignore[union-attr]
        kwargs = {"max_new_tokens": max_new, "do_sample": False, "num_beams": 1,
                  **_CHAT_GENERATE.get(self._model_type, {})}
        with torch.inference_mode():
            out = self._model.generate(**inputs, **kwargs)  # type: ignore[union-attr]
        out = out[0] if isinstance(out, (tuple, list)) else out
        seqs = out.sequences if hasattr(out, "sequences") else out
        gen = seqs[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self._processor.batch_decode(gen, skip_special_tokens=True)]  # type: ignore[union-attr]

    async def generate(self, prompts: list[Envelope]) -> list[Envelope]:
        if isinstance(self.decode, Sample):
            raise NotImplementedError("HFChatEngine decodes greedily only")
        if not prompts:
            return []
        self._load()

        def cap_of(prompt: Envelope) -> int:
            cap = prompt.metadata.get("max_tokens")
            return int(cap) if isinstance(cap, int) and cap > 0 else self.max_new_tokens

        groups: dict[int, list[int]] = {}
        for i, prompt in enumerate(prompts):
            groups.setdefault(cap_of(prompt), []).append(i)
        answers: dict[int, str] = {}
        for cap, idxs in groups.items():
            for start in range(0, len(idxs), self.batch_size):
                chunk = idxs[start:start + self.batch_size]
                for i, text in zip(chunk, self.answer([prompts[i] for i in chunk], cap)):
                    answers[i] = text
        return [Envelope(request_id=p.request_id, contents=[TextPayload(text=answers[i], finish_reason="stop")],
                         metadata={"source": "reference"})
                for i, p in enumerate(prompts)]


class HFChatReference(Reference):
    """Config of the greedy transformers multimodal chat oracle (1:1 with ``HFChatEngine``)."""

    engine_cls: ClassVar[type[Engine]] = HFChatEngine
    max_new_tokens: int = 256
    #: Prompts per generate call; serialized because batching is part of what the oracle answers.
    batch_size: int = 8

    def build_engine(self, task: "TaskSpec"):
        return HFChatEngine(model_spec=task.model, decode=self.decode, max_new_tokens=self.max_new_tokens,
                            batch_size=self.batch_size, gpu_kind=task.hardware.accelerator.kind)


__all__ = ["HFASREngine", "HFASRReference", "HFChatEngine", "HFChatReference"]
