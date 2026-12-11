"""Audio codec units: encode a batch of waveforms to codes, or decode codes to waveforms.

Every codec here is a transformers model (``DacModel``, ``EncodecModel``, ``MimiModel``,
``Xcodec2Model``, ``VibeVoiceAcousticTokenizerModel``). One call is one batch:

- ``op`` ``encode``: input ``audio`` float32 ``[B, 1, N]`` at the codec's sampling rate; output
  ``codes`` int64 ``[B, Q, F]`` (VibeVoice, a continuous tokenizer: ``latents`` float32
  ``[B, F, D]``, its posterior mean -- no sampling);
- ``op`` ``decode``: input ``codes`` (or ``latents``); output ``audio`` float32 ``[B, 1, N]``.

Variants (``tensor_wire``): ``reference`` runs the model in float32 with TF32 off; ``native``
the same model with TF32 on and cuDNN autotuning (a second implementation, with other kernels
and another reduction precision, that the tolerance is calibrated against); ``baseline`` is
``native`` with the encode / decode compiled by ``torch.compile`` (falling back to eager for a
model it cannot compile), which is how the model is served for speed.
"""

from __future__ import annotations

import torch

try:
    from tasks.megakernels.servers.tensor_wire import Call, set_precision
except ModuleNotFoundError:  # the baseline image, where this directory is the path
    from tensor_wire import Call, set_precision

#: model_type -> how the codec is driven. ``kw``: fixed keyword arguments of ``encode``.
KINDS = {
    "dac": {"cls": "DacModel", "kw": {}},
    "encodec": {"cls": "EncodecModel", "kw": {"bandwidth": 6.0}},
    "mimi": {"cls": "MimiModel", "kw": {}},
    "xcodec2": {"cls": "Xcodec2Model", "kw": {}},
    "vibevoice_acoustic_tokenizer": {"cls": "VibeVoiceAcousticTokenizerModel", "kw": {}},
}


class HFCodec:
    """A transformers codec as a tensor-step unit (module docstring)."""

    def __init__(self, weights: str, *, variant: str = "reference", device: str = "cuda", op: str = "encode",
                 compile: bool = True) -> None:
        import transformers
        from transformers import AutoConfig

        set_precision(variant)
        if variant != "reference" and device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True
        self.device = torch.device(device)
        self.variant = variant
        self.op = op
        cfg = AutoConfig.from_pretrained(weights, local_files_only=True)
        self.model_type = cfg.model_type
        spec = KINDS[self.model_type]
        self.kw = dict(spec["kw"])
        model = getattr(transformers, spec["cls"]).from_pretrained(weights, local_files_only=True, dtype=torch.float32)
        # ``control`` is a deliberately unfaithful variant (the model run in bfloat16), which the
        # calibration checks the tolerance rejects.
        self.compute_dtype = torch.bfloat16 if variant == "control" else torch.float32
        self.model = model.to(self.device, self.compute_dtype).eval()
        self.extractor = None
        if self.model_type == "xcodec2" and op == "encode":
            from transformers import AutoFeatureExtractor
            self.extractor = AutoFeatureExtractor.from_pretrained(weights, local_files_only=True)
        self._encode = self._encode_eager
        self._decode = self._decode_eager
        if variant == "baseline" and compile:
            try:
                self._encode = torch.compile(self._encode_eager, dynamic=False)
                self._decode = torch.compile(self._decode_eager, dynamic=False)
            except Exception:  # noqa: BLE001 -- a model torch.compile cannot take runs eager
                self._encode, self._decode = self._encode_eager, self._decode_eager

    # -- the codec's own calls --------------------------------------------------------------------
    def _encode_eager(self, audio: torch.Tensor, features=None):
        m, t = self.model, self.model_type
        if t == "vibevoice_acoustic_tokenizer":
            return m.encode(audio, sample=False).latents
        if t == "xcodec2":
            return m.encode(**features).audio_codes
        out = m.encode(audio, **self.kw)
        codes = out.audio_codes if hasattr(out, "audio_codes") else out[0]
        if t == "encodec":
            codes = codes[0]                  # [chunks=1, B, Q, F] -> [B, Q, F]
        return codes

    def _decode_eager(self, codes: torch.Tensor):
        m, t = self.model, self.model_type
        if t == "vibevoice_acoustic_tokenizer":
            return m.decode(codes).audio
        if t == "encodec":
            return m.decode(codes[None], [None]).audio_values
        return m.decode(audio_codes=codes).audio_values

    def _features(self, audio: torch.Tensor) -> dict:
        """X-Codec 2's own front end (its feature extractor): the padded waveform and the
        semantic encoder's filterbank features, as its ``encode`` takes them."""
        wav = [a[0].float().cpu().numpy() for a in audio]
        feats = self.extractor(wav, sampling_rate=self.extractor.sampling_rate, return_tensors="pt")
        return {k: v.to(self.device, self.compute_dtype if v.is_floating_point() else v.dtype)
                for k, v in feats.items() if k in ("input_values", "input_features", "input_features_mask")}

    def __call__(self, call: Call) -> dict[str, torch.Tensor]:
        op = call.op if call.op in ("encode", "decode") else self.op
        if op == "encode":
            audio = call.inputs["audio"].to(self.device, self.compute_dtype)
            args = (audio, self._features(audio)) if self.model_type == "xcodec2" else (audio,)
            try:
                out = self._encode(*args)
            except Exception:  # noqa: BLE001 -- a graph torch.compile cannot build runs eager
                if self._encode is self._encode_eager:
                    raise
                self._encode = self._encode_eager
                out = self._encode(*args)
            if self.model_type == "vibevoice_acoustic_tokenizer":
                return {"latents": out.float().contiguous()}
            return {"codes": out.to(torch.int64).contiguous()}
        if self.model_type == "vibevoice_acoustic_tokenizer":
            x = call.inputs["latents"].to(self.device, self.compute_dtype)
        else:
            x = call.inputs["codes"].to(self.device, torch.int64)
        try:
            audio = self._decode(x)
        except Exception:  # noqa: BLE001 -- as for encode
            if self._decode is self._decode_eager:
                raise
            self._decode = self._decode_eager
            audio = self._decode(x)
        if audio.dim() == 2:
            audio = audio[:, None]
        return {"audio": audio.float().contiguous()}


__all__ = ["HFCodec", "KINDS"]
