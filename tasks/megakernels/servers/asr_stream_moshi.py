"""Streaming speech-to-text with Kyutai's delayed-streams models (``kyutai/stt-*``) through the
``moshi`` PyTorch package: the toolkit's own batched Python streaming path.

The model: Mimi encodes each 80 ms frame (1920 samples at 24 kHz) to 32 codebooks, and the LM
steps once per frame, emitting one text token per frame (mostly padding), the text trailing the
audio by ``stt_config.audio_delay_seconds`` (0.5 s for stt-1b-en_fr). Decoding is greedy
(argmax, ``LMGen(use_sampling=False)``), as the checkpoint's ``lm_gen_config`` (temp 0) asks.

**Slots.** moshi's streaming state is batched and supports per-row execution masks and per-row
resets (``set_exec_mask`` / ``reset_streaming(mask)`` through Mimi's convolutions and both
transformers' KV caches); that is how its batched servers run desynchronized streams. This module
keeps one fixed-capacity batched state of ``slots`` rows (option, default 64) for Mimi and for the
LM. ``open()`` hands a stream a free slot (reset on its first step); ``step`` runs Mimi and the LM
on all ``slots`` rows with only the batch's rows executing (the others keep their state
untouched), and a final chunk frees the slot (so does garbage-collecting an abandoned state).
Every step therefore has the same tensor shapes whatever subset of streams it carries, and a
row's arithmetic does not depend on the other rows: a stream decodes to the same tokens alone or
among 63 others, in any slot. It may differ between two *different* ``slots`` capacities (other
GEMM shapes), so the oracle and the server must be built with the same ``slots``.

**Resampling.** Chunks arrive at 16 kHz; Mimi wants 24 kHz. Each stream carries a polyphase
3/2 resampler (a 144-tap Kaiser-windowed sinc FIR at 48 kHz, cutoff 8 kHz, 48 taps per phase)
whose input history is part of the stream state; output sample ``m`` is computed from the same
inputs with the same per-element operations however the clip is chunked, so chunked resampling
equals whole-clip resampling bit for bit. The 24 kHz samples queue until a full 1920-sample frame
is available; a 16 kHz 80 ms chunk is exactly one frame.

**Start and flush.** ``stt_config.audio_silence_prefix_seconds`` of silence is queued at open (0 s
for stt-1b-en_fr). A stream's first frame is stepped through the LM twice (Kyutai's
``stt_from_file`` scripts and moshi's ``run_inference`` do this: with all-zero delays the first
step's input is the initial token, so the frame would otherwise never be seen); the first step's
output is dropped. On a final chunk, ``audio_delay_seconds + flush_margin_s`` (default 1.0 s, as
``moshi.run_inference`` pads) of silence is appended at 16 kHz (it also flushes the resampler),
the 24 kHz tail is zero-padded to a whole frame, and every remaining frame is stepped, so the
delayed words come out.

Token ids are the emitted text tokens with the padding (``existing_text_padding_id``, 3) and the
end-of-padding marker (0) removed; text is their SentencePiece decode. The model (English/French)
has no language control: ``language`` is accepted and ignored.
"""

from __future__ import annotations

import json
import threading
import weakref
from pathlib import Path

try:  # in the images the servers directory is flat (/app); in the repo it is a package
    from tasks.megakernels.servers.asr_hf import SAMPLE_RATE, Transcript
except ImportError:  # pragma: no cover - image layout
    from asr_hf import SAMPLE_RATE, Transcript  # type: ignore[no-redef]

#: Mimi's sample rate.
MODEL_RATE = 24_000
#: FIR taps per polyphase branch of the 16 kHz -> 24 kHz resampler (filter length 3x this).
RESAMPLE_TAPS = 48
RESAMPLE_BETA = 8.0
RESAMPLE_CUTOFF_HZ = 8_000.0


def _resample_filter():
    """The polyphase branches ``H[r, j] = 3 * h[r + 3 j]`` of the 48 kHz anti-imaging lowpass."""
    import numpy as np

    n = 3 * RESAMPLE_TAPS
    fc = RESAMPLE_CUTOFF_HZ / (3 * SAMPLE_RATE)  # cycles per 48 kHz sample
    k = np.arange(n, dtype=np.float64) - (n - 1) / 2
    h = 2 * fc * np.sinc(2 * fc * k) * np.kaiser(n, RESAMPLE_BETA)
    h *= 3.0 / h.sum()  # unit DC gain after zero-stuffing by 3
    return np.stack([h[r::3] for r in range(3)])  # [3, RESAMPLE_TAPS]


class _Resampler:
    """Streaming 16 kHz -> 24 kHz (upsample 3, lowpass, downsample 2), chunking-invariant."""

    def __init__(self, bank) -> None:
        import numpy as np

        self.bank = bank
        self.hist = np.zeros(RESAMPLE_TAPS - 1, dtype=np.float64)
        self.n_in = 0
        self.n_out = 0

    def __call__(self, x):
        import numpy as np

        x = np.asarray(x, dtype=np.float64).reshape(-1)
        n0, n1 = self.n_in, self.n_in + len(x)
        ext = np.concatenate([self.hist, x])  # ext[i] = input[n0 - (T - 1) + i]
        m = np.arange(self.n_out, (3 * n1 + 1) // 2, dtype=np.int64)  # outputs with 2m < 3 n1
        q, r = (2 * m) // 3, (2 * m) % 3
        base = q - n0 + (RESAMPLE_TAPS - 1)
        acc = np.zeros(len(m), dtype=np.float64)
        for j in range(RESAMPLE_TAPS):  # fixed per-element order: chunking cannot change a sample
            acc += self.bank[r, j] * ext[base - j]
        self.hist = ext[len(ext) - (RESAMPLE_TAPS - 1):]
        self.n_in, self.n_out = n1, self.n_out + len(m)
        return acc.astype(np.float32)


class _Stream:
    """One stream's decoder state: its slot in the batched model state, its resampler, the 24 kHz
    samples not yet a whole frame, and the text tokens emitted so far."""

    def __init__(self, slot: int, bank, prefix: int, release) -> None:
        import numpy as np

        self.slot = slot
        self.fresh = True    # the slot's model state must be reset before the first frame
        self.started = False  # the first frame has been stepped (twice)
        self.closed = False
        self.resampler = _Resampler(bank)
        self.pending = np.zeros(prefix, dtype=np.float32)
        self.ids: list[int] = []
        self._release = weakref.finalize(self, release, slot)

    def close(self) -> None:
        self.closed = True
        self._release()


def _checkpoint(src: str):
    """``CheckpointInfo`` of a local moshi-format snapshot (config.json + weights + tokenizer),
    without touching the Hub."""
    from moshi.models import loaders  # type: ignore[import-untyped]

    root = Path(src)
    config = json.loads((root / "config.json").read_text())
    if config.get("mimi_config_name") or config.get("lora_name"):
        raise ValueError(f"{src}: mimi_config_name / lora_name checkpoints are not supported")
    return loaders.CheckpointInfo.from_hf_repo(
        str(root),
        moshi_weights=root / config.get("moshi_name", loaders.MOSHI_NAME),
        mimi_weights=root / config.get("mimi_name", loaders.MIMI_NAME),
        tokenizer=root / config.get("tokenizer_name", loaders.TEXT_TOKENIZER_NAME),
        config_path=root / "config.json",
    )


class StreamTranscriber:
    """A loaded Kyutai STT checkpoint decoding up to ``slots`` concurrent 16 kHz streams."""

    def __init__(self, src: str, *, chunk_ms: int = 80, language: str | None = "en",
                 device: str | None = None, slots: int | str = 64, flush_margin_s: float | str = 1.0,
                 dtype: str = "bfloat16") -> None:
        import torch  # type: ignore[import-untyped]
        from moshi.models import LMGen  # type: ignore[import-untyped]

        if int(chunk_ms) <= 0:
            raise ValueError("chunk_ms must be positive")
        self.chunk_ms = int(chunk_ms)
        self.chunk_samples = SAMPLE_RATE * self.chunk_ms // 1000
        self.language = language  # the en_fr model detects the language itself
        self.slots = int(slots)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.info = _checkpoint(src)
        if self.info.model_type != "stt":
            raise ValueError(f"{src}: model_type {self.info.model_type!r}, expected 'stt'")
        torch_dtype = getattr(torch, dtype) if self.device.type != "cpu" else torch.float32
        self.mimi = self.info.get_mimi(device=self.device)
        self.lm = self.info.get_moshi(device=self.device, dtype=torch_dtype)
        self.lm.eval()
        self.tokenizer = self.info.get_text_tokenizer()
        assert int(self.mimi.sample_rate) == MODEL_RATE, self.mimi.sample_rate
        self.frame = int(self.mimi.sample_rate / self.mimi.frame_rate)  # 1920
        stt = self.info.stt_config
        self.prefix = round(float(stt.get("audio_silence_prefix_seconds", 0.0)) * MODEL_RATE / self.frame) * self.frame
        self.flush = round((float(stt.get("audio_delay_seconds", 0.0)) + float(flush_margin_s)) * SAMPLE_RATE)
        self.skip = {int(self.lm.text_padding_token_id), int(self.lm.end_of_text_padding_id)}
        self.lm_gen = LMGen(self.lm, use_sampling=False, temp=0.0, temp_text=0.0,
                            support_out_of_sync=True)  # per-row offsets; outputs from step one
        self.mimi.streaming_forever(self.slots)
        self.lm_gen.streaming_forever(self.slots)
        self.bank = _resample_filter()
        self._free = list(range(self.slots - 1, -1, -1))
        self._lock = threading.Lock()

    def _release(self, slot: int) -> None:
        with self._lock:
            self._free.append(slot)

    def open(self) -> _Stream:
        with self._lock:
            if not self._free:
                raise RuntimeError(f"all {self.slots} stream slots are in use (raise the 'slots' option)")
            slot = self._free.pop()
        return _Stream(slot, self.bank, self.prefix, self._release)

    def _mask(self, streams):
        import torch  # type: ignore[import-untyped]

        mask = torch.zeros(self.slots, dtype=torch.bool)
        mask[[s.slot for s in streams]] = True
        return mask.to(self.device)

    def step(self, states: list, chunks: list, finals: list[bool]) -> list[Transcript]:
        import numpy as np
        import torch  # type: ignore[import-untyped]

        if len({id(s) for s in states}) != len(states):
            raise ValueError("a stream appears twice in one step")
        frames: list[list] = []
        for s, chunk, final in zip(states, chunks, finals):
            if s.closed:
                raise RuntimeError("step on a stream after its final chunk")
            chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if len(chunk) > self.chunk_samples:
                raise ValueError(f"chunk of {len(chunk)} samples > chunk_samples {self.chunk_samples}")
            parts = [s.pending, s.resampler(chunk)]
            if final:
                parts.append(s.resampler(np.zeros(self.flush, dtype=np.float32)))
            pcm = np.concatenate(parts)
            if final and len(pcm) % self.frame:
                pcm = np.concatenate([pcm, np.zeros(self.frame - len(pcm) % self.frame, dtype=np.float32)])
            n = len(pcm) // self.frame
            frames.append([pcm[i * self.frame:(i + 1) * self.frame] for i in range(n)])
            s.pending = pcm[n * self.frame:]

        with torch.no_grad():
            fresh = [s for s in states if s.fresh]
            if fresh:
                mask = self._mask(fresh)
                self.mimi.reset_streaming(mask)
                self.lm_gen.reset_streaming(mask)
                for s in fresh:
                    s.fresh = False
            k = 0
            while True:
                live = [(s, f[k]) for s, f in zip(states, frames) if k < len(f)]
                if not live:
                    break
                x = np.zeros((self.slots, 1, self.frame), dtype=np.float32)
                for s, pcm in live:
                    x[s.slot, 0] = pcm
                streams = [s for s, _ in live]
                mask = self._mask(streams)
                self.mimi.set_exec_mask(mask)
                codes = self.mimi.encode(torch.from_numpy(x).to(self.device))
                first = [s for s in streams if not s.started]
                if first:  # the first frame is stepped twice; the first output is dropped
                    self.lm_gen.set_exec_mask(self._mask(first))
                    self.lm_gen.step(codes)
                    for s in first:
                        s.started = True
                self.lm_gen.set_exec_mask(mask)
                out = self.lm_gen.step(codes)
                tokens = out[:, 0, 0].tolist()
                for s in streams:
                    t = int(tokens[s.slot])
                    if t >= 0 and t not in self.skip:
                        s.ids.append(t)
                k += 1

        outs = [Transcript(self.tokenizer.decode(list(s.ids)), list(s.ids)) for s in states]
        for s, final in zip(states, finals):
            if final:
                s.close()
        return outs


__all__ = ["StreamTranscriber"]
