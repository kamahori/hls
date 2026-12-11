"""Streaming speech-to-text through NVIDIA NeMo's cache-aware FastConformer (``StreamTranscriber``
of ``asr_stream.py``), fed chunk by chunk with one decoder state per stream.

NeMo's own streaming path (``examples/asr/asr_cache_aware_streaming/
speech_to_text_cache_aware_streaming_infer.py``) computes the mel features of a whole recording,
cuts them into encoder chunks with ``CacheAwareStreamingAudioBuffer`` (the first chunk
``streaming_cfg.chunk_size[0]`` frames, then ``chunk_size[1]``, each prefixed with
``pre_encode_cache_size`` frames of earlier features) and steps ``conformer_stream_step`` over a
fixed batch, keeping the encoder caches (``cache_last_channel``, ``cache_last_time``,
``cache_last_channel_len``) and the RNN-T partial hypotheses between steps. This module runs the
same steps, but incrementally and per stream:

- Features. A stream keeps the audio it has received. After each chunk it computes, with the
  model's own preprocessor (dither off, as the buffer does), every mel frame whose STFT window
  lies entirely inside the received audio (``center=True``: frame ``t`` needs samples up to
  ``t * hop + n_fft / 2``), over a window that starts two frames before the first new one, so
  the frames equal those of the whole recording; on the final chunk it computes the rest,
  right-padded as for the whole recording (including the zeroed frame past its length that the
  buffer also feeds). Features are computed one stream at a time, so they do not depend on the
  batch. A stream's final transcript equals NeMo's buffer-driven one (checked token for token).
- Encoder chunks. A stream runs an encoder step whenever it holds the frames of its next chunk;
  on the final chunk it runs every remaining one (the last with ``keep_all_outputs``), stopping
  as the buffer does when fewer than ``sampling_frames`` remain. The streams of a ``step`` call
  that have a chunk ready are batched (grouped by the step's scalar arguments:
  first-chunk-or-not, last-or-not), their caches concatenated along the batch axis and split
  back after; the encoder masks each stream's cache by its own ``cache_last_channel_len``.
- Decoding. NeMo's batched greedy RNN-T (label-looping, CUDA graphs on a GPU) continues each
  stream's partial hypothesis (CTC models: the per-frame argmax, collapsed).

Transcripts are cumulative. The model's end-of-utterance / end-of-backchannel tokens (``<EOU>``,
``<EOB>`` of parakeet_realtime_eou) stay in ``token_ids`` but are stripped from ``text`` (it is the
words alone; pass ``keep_eou=1`` to keep them as the tokenizer renders them, ``<EOU>``).

Options: ``att_context_size`` (``"70,1"``) for multi-lookahead models, ``dtype`` (``float32``).
Imports torch and NeMo lazily.
"""

from __future__ import annotations

from typing import Any

try:  # in the images the servers directory is flat (/app); in the repo it is a package
    from tasks.megakernels.servers.asr_hf import SAMPLE_RATE, Transcript
    from tasks.megakernels.servers.asr_nemo import _quiet_nemo, find_checkpoint, set_greedy
except ImportError:  # pragma: no cover - image layout
    from asr_hf import SAMPLE_RATE, Transcript  # type: ignore[no-redef]
    from asr_nemo import _quiet_nemo, find_checkpoint, set_greedy  # type: ignore[no-redef]

#: Special tokens stripped from the text (kept in the ids) unless ``keep_eou``.
EOU_TOKENS = ("<EOU>", "<EOB>")


def _pick(value, first: bool):
    """A streaming_cfg field: ``[first, rest]`` lists or one value for both."""
    if isinstance(value, (list, tuple)):
        return value[0] if first else value[1]
    return value


class _Stream:
    """One stream's decoder state."""

    def __init__(self, caches) -> None:
        import numpy as np

        self.audio = np.zeros(0, dtype=np.float32)  # received samples from ``audio_start`` on
        self.audio_start = 0
        self.n_samples = 0
        self.feats = None  # [F, T] torch tensor of global frames from ``feat_start`` on
        self.feat_start = 0
        self.n_frames = 0  # frames computed (global count)
        self.buffer_idx = 0  # next frame to feed the encoder
        self.steps = 0
        self.caches = caches  # (cache_last_channel, cache_last_time, cache_last_channel_len), batch 1
        self.hyp = None
        self.pred = None  # CTC: collapsed-later per-frame argmax so far
        self.final = False
        self.result = Transcript(text="", token_ids=[])


class StreamTranscriber:
    def __init__(self, src: str, *, chunk_ms: int, language: str | None = "en", device: str | None = None,
                 dtype: str = "float32", att_context_size: str | None = None, keep_eou: str | bool = False,
                 **_: Any) -> None:
        import torch  # type: ignore[import-untyped]
        from omegaconf import OmegaConf  # type: ignore[import-untyped]
        from nemo.collections.asr.models import ASRModel  # type: ignore[import-untyped]

        _quiet_nemo()
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        kind, path = find_checkpoint(src)
        if kind != "nemo":
            raise RuntimeError(f"{src!r} is not a .nemo cache-aware streaming checkpoint")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = getattr(torch, dtype)
        self.chunk_samples = SAMPLE_RATE * chunk_ms // 1000
        self.keep_eou = str(keep_eou).lower() in ("1", "true", "yes")
        model = ASRModel.restore_from(path, map_location="cpu")
        if att_context_size:
            model.encoder.set_default_att_context_size([int(x) for x in str(att_context_size).split(",")])
        self.kind = set_greedy(model)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        enc = self.model.encoder
        if not hasattr(enc, "cache_aware_stream_step"):
            raise RuntimeError(f"{type(enc).__name__} is not a cache-aware streaming encoder")
        if enc.streaming_cfg is None:
            enc.setup_streaming_params()
        self.cfg = enc.streaming_cfg
        frames = enc.pre_encode.get_sampling_frames() if hasattr(enc.pre_encode, "get_sampling_frames") else None
        self.sampling_frames = frames
        # The model's preprocessor as CacheAwareStreamingAudioBuffer builds it: no dither, no padding.
        pcfg = OmegaConf.create(OmegaConf.to_container(self.model.cfg.preprocessor, resolve=True))
        OmegaConf.set_struct(pcfg, False)
        pcfg.dither = 0.0
        pcfg.pad_to = 0
        if str(pcfg.get("normalize", "NA")) not in ("NA", "None", "none", ""):
            raise RuntimeError(f"preprocessor normalize={pcfg.normalize!r} needs the whole recording; not streamable")
        self.preprocessor = self.model.from_config_dict(pcfg).to(self.device).eval()
        fb = self.preprocessor.featurizer
        self.hop = int(fb.hop_length)
        self.n_fft = int(fb.n_fft)
        if getattr(fb, "exact_pad", False):
            raise RuntimeError("exact_pad preprocessors are not handled")
        self.n_mels = int(enc._feat_in)
        tok = self.model.tokenizer
        self.special_ids = set()
        for t in EOU_TOKENS:
            try:
                i = tok.token_to_id(t)
            except Exception:  # noqa: BLE001 -- tokenizer without the token
                i = None
            if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_id", None):
                self.special_ids.add(i)
        self.blank = getattr(self.model.decoding, "blank_id", None)

    # -- per-stream features -----------------------------------------------------------------

    def open(self) -> _Stream:
        return _Stream(self.model.encoder.get_initial_cache_state(batch_size=1))

    def _features(self, st: _Stream) -> None:
        """Computes the frames that the audio received so far fixes (all of them once final)."""
        import numpy as np
        import torch  # type: ignore[import-untyped]

        half = self.n_fft // 2
        if st.final:
            # Every STFT frame of the whole recording, as CacheAwareStreamingAudioBuffer holds them:
            # 1 + n // hop, the last past the preprocessor's seq_len and so zeroed by its mask.
            target = st.n_samples // self.hop + 1 if st.n_samples else 0
        else:
            target = (st.n_samples - half) // self.hop + 1 if st.n_samples >= half else 0
        if target <= st.n_frames:
            return
        # Window from two frames before the first new one: their STFT windows never reach the
        # window's left edge (zero padding, pre-emphasis start), so the new frames are exact.
        lead = 2 if st.n_frames >= 2 else st.n_frames
        start = (st.n_frames - lead) * self.hop
        wav = st.audio[start - st.audio_start:]
        x = torch.from_numpy(np.ascontiguousarray(wav)).unsqueeze(0).to(self.device)
        n = torch.tensor([x.shape[1]], device=self.device)
        feats, _ = self.preprocessor(input_signal=x, length=n)
        new = feats[0, :, lead:lead + target - st.n_frames]
        if new.shape[-1] != target - st.n_frames:
            raise RuntimeError(f"feature window short: {new.shape[-1]} of {target - st.n_frames} frames")
        keep_from = max(0, st.buffer_idx - self._pre_cache(False))
        if st.feats is None:
            st.feats, st.feat_start = new, st.n_frames
        else:
            st.feats = torch.cat((st.feats[:, keep_from - st.feat_start:], new), dim=-1)
            st.feat_start = keep_from
        st.n_frames = target
        # Keep audio from the next window's start on.
        next_start = max(0, (st.n_frames - 2) * self.hop)
        if next_start > st.audio_start:
            st.audio = st.audio[next_start - st.audio_start:]
            st.audio_start = next_start

    def _pre_cache(self, first: bool) -> int:
        return int(_pick(self.cfg.pre_encode_cache_size, first))

    def _next_chunk(self, st: _Stream):
        """The stream's next encoder input ``(features, n_valid, first, last)``, or None."""
        import torch  # type: ignore[import-untyped]

        first = st.buffer_idx == 0
        size = int(_pick(self.cfg.chunk_size, first))
        if not st.final and st.buffer_idx + size > st.n_frames:
            return None
        if st.buffer_idx >= st.n_frames:
            return None
        chunk = st.feats[:, st.buffer_idx - st.feat_start:min(st.buffer_idx + size, st.n_frames) - st.feat_start]
        if self.sampling_frames is not None and chunk.shape[-1] < int(_pick(self.sampling_frames, first)):
            return None
        pre = self._pre_cache(first)
        lo = max(0, st.buffer_idx - pre)
        cache = st.feats[:, lo - st.feat_start:st.buffer_idx - st.feat_start]
        x = torch.cat((cache, chunk), dim=-1)
        if cache.shape[-1] < pre:  # zeros where the recording has no earlier frames
            x = torch.cat((x.new_zeros(self.n_mels, pre - cache.shape[-1]), x), dim=-1)
        shift = int(_pick(self.cfg.shift_size, first))
        last = st.final and st.buffer_idx + shift >= st.n_frames
        return x, x.shape[-1], first, last, shift

    # -- one batch step -----------------------------------------------------------------------

    def step(self, states: list, chunks: list, finals: list[bool]) -> list[Transcript]:
        import numpy as np
        import torch  # type: ignore[import-untyped]

        with torch.inference_mode():
            for st, chunk, final in zip(states, chunks, finals):
                if st.final:
                    raise RuntimeError("a chunk after the stream's final one")
                a = np.asarray(chunk, dtype=np.float32).reshape(-1)
                st.audio = np.concatenate((st.audio, a))
                st.n_samples += len(a)
                st.final = bool(final)
                self._features(st)
            # Rounds: each stream's next ready encoder chunk, batched by the step's scalar arguments.
            while True:
                ready = [(st, c) for st in states if (c := self._next_chunk(st)) is not None]
                if not ready:
                    break
                groups: dict[tuple, list] = {}
                for st, c in ready:
                    groups.setdefault((c[2], c[3]), []).append((st, c))
                for (first, last), items in groups.items():
                    self._encode([st for st, _ in items], [c for _, c in items], first, last)
            return [self._transcript(st) for st in states]

    def _encode(self, streams: list[_Stream], items: list, first: bool, last: bool) -> None:
        import torch  # type: ignore[import-untyped]

        width = max(c[1] for c in items)
        x = torch.zeros(len(items), self.n_mels, width, device=self.device, dtype=self.dtype)
        for i, c in enumerate(items):
            x[i, :, :c[1]] = c[0].to(self.dtype)
        lengths = torch.tensor([c[1] for c in items], device=self.device, dtype=torch.int64)
        ch = torch.cat([st.caches[0] for st in streams], dim=1)
        tm = torch.cat([st.caches[1] for st in streams], dim=1)
        ln = torch.cat([st.caches[2] for st in streams], dim=0)
        drop = 0 if first else int(self.cfg.drop_extra_pre_encoded)
        out = self.model.conformer_stream_step(
            processed_signal=x, processed_signal_length=lengths,
            cache_last_channel=ch, cache_last_time=tm, cache_last_channel_len=ln,
            keep_all_outputs=last,
            previous_hypotheses=[st.hyp for st in streams] if self.kind == "rnnt" else None,
            previous_pred_out=[st.pred if st.pred is not None else torch.zeros(0, dtype=torch.long, device=self.device)
                               for st in streams] if self.kind == "ctc" else None,
            drop_extra_pre_encoded=drop, return_transcription=True)
        preds, _, ch, tm, ln, best = out[:6]
        for i, (st, c) in enumerate(zip(streams, items)):
            st.caches = (ch[:, i:i + 1], tm[:, i:i + 1], ln[i:i + 1])
            if self.kind == "rnnt":
                st.hyp = best[i]
            else:
                st.pred = preds[i]
            st.buffer_idx += c[4]
            st.steps += 1

    def _transcript(self, st: _Stream) -> Transcript:
        if self.kind == "rnnt":
            if st.hyp is None:
                return Transcript(text="", token_ids=[])
            seq = st.hyp.y_sequence
            ids = [int(i) for i in (seq.tolist() if hasattr(seq, "tolist") else seq)]
        else:
            if st.pred is None:
                return Transcript(text="", token_ids=[])
            p = st.pred.tolist()
            ids = [int(t) for k, t in enumerate(p) if t != self.blank and (k == 0 or t != p[k - 1])]
        words = ids if self.keep_eou else [i for i in ids if i not in self.special_ids]
        text = self.model.tokenizer.ids_to_text(words) if words else ""
        return Transcript(text=" ".join(text.split()), token_ids=ids)


__all__ = ["EOU_TOKENS", "StreamTranscriber"]
