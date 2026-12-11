"""Streaming speech-to-text through transformers 5.17: the ``hf`` toolkit of ``asr_stream.py``.

One ``StreamTranscriber`` for the natively streaming checkpoints transformers serves, dispatching on
``config.json``'s ``model_type``. Both engines step every stream of a batch by exactly the audio it
has been given (no look at the future beyond what the model's own algorithm needs), decode greedily,
and report the stream's cumulative transcript and emitted token ids after every chunk.

**Cache-aware FastConformer RNN-T** (``nemotron3_5_asr``, and the English-only predecessor
``nemotron_asr_streaming``): the encoder runs ``chunked_limited`` attention with a right context of
``r`` encoder frames (80 ms each), so it consumes audio in chunks of ``(r + 1) * 80`` ms and keeps
K/V and convolution caches between them. ``chunk_ms`` picks ``r = chunk_ms / 80 - 1``: 160 ms ->
``r = 1``, 560 ms -> 6, 1120 ms -> 13 (any right context NeMo trained, ``{0, 1, 3, 6, 13}``; the
transformers processor lists only ``[3, 0, 6, 13]`` but the encoder takes any). The log-mel frames
are those one offline pass over the whole clip computes (frame ``j`` is computed once the audio
reaches ``160 j + 200`` samples, the end of its window), cut into the encoder's chunk sizes: the
first holds ``1 + 8 r`` mel frames, later ones ``8 (r + 1)``. Because the first model chunk is 7 mel
frames short of a protocol chunk, every protocol chunk completes exactly one model chunk, and the
state holds back 1080 samples (67.5 ms: the 200-sample half window of the next frame plus the
unfinished hop) -- the only latency on top of the model's own chunk. A final chunk is padded with
zero mel frames (the value the feature extractor gives masked frames) to a whole model chunk and
only the encoder frames real audio produced are decoded. RNN-T greedy decoding is the transformers
one (``max_symbols_per_step`` non-blank symbols per frame, then a forced advance), run frame by
frame over each chunk's new encoder frames with the LSTM state carried across chunks; nothing is
held back, so ``final`` only flushes the padded last chunk. The language prompt comes from
``language`` (``None`` -> ``"auto"``). Default dtype float32 (a 0.6B model; keeps batching exact).

**Voxtral Realtime** (``voxtral_realtime``): a causal Whisper-style encoder (sliding window 750)
and a Mistral decoder that emits one token per 80 ms audio token, ``transcription_delay_ms`` (480 ms
= 6 tokens, from ``tekken.json``) behind the audio. The prompt is BOS plus ``[STREAMING_PAD]`` for the
32 left-pad tokens (silence prepended to the audio) and the 6 delay tokens; their 39 audio tokens
are prefilled together, then each decode step feeds the last token plus the next audio token's
embedding (8 mel frames through the conv/encoder caches), exactly as transformers' streaming
``generate`` does. Audio token ``k`` needs the audio through ``1280 k + 1320`` samples of the
left-padded signal (its frames' windows, 2.5 ms of look-ahead), so the prefill waits for the first
562.5 ms of audio: with 480 ms chunks the first chunk returns an empty transcript and the second
returns the first token -- 82.5 ms of buffering beyond the model's 480 ms delay -- after which every
chunk advances 6 tokens. ``final`` appends the right padding the offline transcription request adds
(silence to a whole token plus ``delay + 1 + 10`` tokens) and decodes to its end, stopping at EOS or
when the sequence reaches the padded audio's token count, as transformers' offline ``generate`` does.
The prompt is built from ``tekken.json`` directly, so ``mistral-common`` is not needed; the decoded
text skips control tokens, and the token ids exclude them and EOS. Default dtype bfloat16.

**Batching.** ``step`` advances any subset of open streams together. Streams whose caches have the
same shapes (same position: e.g. every stream of ``decode_streams``' lockstep groups) run as one
batched forward, caches concatenated along the batch and split back after; streams at different
positions run as separate sub-batches, so a server's batch is never padded.

Imports torch lazily, so importing this module costs nothing.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Sequence
from typing import Any

try:  # in the images the servers directory is flat (/app); in the repo it is a package
    from tasks.megakernels.servers.asr_hf import SAMPLE_RATE, Transcript
except ImportError:  # pragma: no cover - image layout
    from asr_hf import SAMPLE_RATE, Transcript  # type: ignore[no-redef]

#: Model types (config.json ``model_type``) -> engine.
ENGINES = {
    "nemotron3_5_asr": "rnnt",
    "nemotron_asr_streaming": "rnnt",
    "voxtral_realtime": "voxtral",
}

#: Right contexts (80 ms encoder frames) the cache-aware Nemotron encoders were trained with (NeMo's
#: ``att_context_size`` choices; ``chunk = (right + 1) * 80 ms``).
NEMOTRON_RIGHT_CONTEXTS = (0, 1, 3, 6, 13)


def _engine_of(model_type: str) -> str:
    try:
        return ENGINES[model_type]
    except KeyError:
        raise ValueError(f"no transformers streaming path for model_type {model_type!r}; known: {sorted(ENGINES)}") \
            from None


# -- per-stream caches, batched on demand ---------------------------------------------------------

_BATCH_ATTRS = ("keys", "values", "cache")


def _layer_items(cache) -> list:
    layers = cache.layers
    return sorted(layers.items()) if isinstance(layers, dict) else list(enumerate(layers))


def _batch_tensors(layer):
    import torch  # type: ignore[import-untyped]

    for name in _BATCH_ATTRS:
        t = getattr(layer, name, None)
        if isinstance(t, torch.Tensor) and t.dim() >= 2 and t.shape[0] >= 1:
            yield name, t


def _signature(cache) -> tuple:
    """What must agree for caches to run in one batch: every batch tensor's shape past the batch
    dimension and the scalar state the model reads (positions, first-chunk flags)."""
    if cache is None:
        return ()
    sig = []
    for key, layer in _layer_items(cache):
        sig.append((key, tuple((n, tuple(t.shape[1:])) for n, t in _batch_tensors(layer)),
                    getattr(layer, "cumulative_length", None), getattr(layer, "is_first_chunk", None),
                    getattr(layer, "is_initialized", None)))
    return tuple(sig)


def _merge(caches: list):
    """One cache holding *caches*' rows in order (each holds one stream)."""
    import torch  # type: ignore[import-untyped]

    if len(caches) == 1:
        return caches[0]
    out = copy.copy(caches[0])
    merged = {}
    for key, layer in _layer_items(caches[0]):
        new = copy.copy(layer)
        for name, _ in _batch_tensors(layer):
            setattr(new, name, torch.cat([getattr(c.layers[key], name) for c in caches], dim=0))
        merged[key] = new
    out.layers = merged if isinstance(caches[0].layers, dict) else [merged[i] for i in range(len(merged))]
    return out


def _split(cache, n: int) -> list:
    """*cache* (``n`` rows) as ``n`` one-row caches."""
    if n == 1:
        return [cache]
    outs = []
    for i in range(n):
        out = copy.copy(cache)
        rows = {}
        for key, layer in _layer_items(cache):
            new = copy.copy(layer)
            for name, t in _batch_tensors(layer):
                setattr(new, name, t[i:i + 1].clone())
            rows[key] = new
        out.layers = rows if isinstance(cache.layers, dict) else [rows[j] for j in range(len(rows))]
        outs.append(out)
    return outs


def _groups(keys: list) -> list[list[int]]:
    """Indices grouped by equal key, groups in order of first appearance."""
    out: dict = {}
    for i, k in enumerate(keys):
        out.setdefault(k, []).append(i)
    return list(out.values())


def _resolve_dtype(dtype: str | None, default: str, device: str):
    import torch  # type: ignore[import-untyped]

    if device == "cpu":
        return torch.float32
    return getattr(torch, dtype or default)


# -- cache-aware FastConformer RNN-T ---------------------------------------------------------------


class _RnntState:
    __slots__ = ("pre", "last", "n_raw", "mel_next", "first", "kv", "pad", "h", "c", "g", "ids", "enc_valid",
                 "enc_seen", "final")

    def __init__(self, center_pad: int) -> None:
        import numpy as np

        self.pre = np.zeros(center_pad, dtype=np.float32)  # preemphasized audio after the STFT's left pad
        self.last = None                                    # last raw sample (for preemphasis)
        self.n_raw = 0                                      # raw samples received
        self.mel_next = 0                                   # next mel frame to encode
        self.first = True
        self.kv = None
        self.pad = None
        self.h = self.c = self.g = None                     # prediction network state
        self.ids: list[int] = []
        self.enc_valid: int | None = None                   # encoder frames real audio gives (set on final)
        self.enc_seen = 0                                   # encoder frames produced so far
        self.final = False


class _Rnnt:
    def __init__(self, src: str, config, *, chunk_ms: int, language: str | None, device: str, dtype: str | None,
                 num_lookahead_tokens: int | str | None = None) -> None:
        import transformers  # type: ignore[import-untyped]
        from transformers import AutoProcessor  # type: ignore[import-untyped]

        arch = (getattr(config, "architectures", None) or [""])[0]
        model_cls = getattr(transformers, arch, None)
        if model_cls is None:
            raise RuntimeError(f"transformers {transformers.__version__} has no class {arch!r}, which {src!r} declares")
        self.device = device
        self.dtype = _resolve_dtype(dtype, "float32", device)
        self.processor = AutoProcessor.from_pretrained(src, local_files_only=True)
        self.model = model_cls.from_pretrained(src, local_files_only=True, dtype=self.dtype)
        self.model.to(device=device).eval()
        fe = self.processor.feature_extractor
        self.fe = fe
        enc = config.encoder_config
        self.sub = int(enc.subsampling_factor)
        frame_ms = self.sub * fe.hop_length * 1000 // fe.sampling_rate
        if num_lookahead_tokens is not None:
            right = int(num_lookahead_tokens)
        else:
            if chunk_ms % frame_ms:
                raise ValueError(f"chunk_ms={chunk_ms} is not a whole number of {frame_ms} ms encoder frames")
            right = chunk_ms // frame_ms - 1
        allowed = set(NEMOTRON_RIGHT_CONTEXTS) | set(getattr(enc, "supported_num_lookahead_tokens", None) or ())
        if right not in allowed:
            raise ValueError(f"right context {right} (chunk {chunk_ms} ms) is not one the model was trained with: "
                             f"{sorted(allowed)} (chunk = (right + 1) * {frame_ms} ms)")
        self.right = right
        self.first_frames = 1 + self.sub * right
        self.next_frames = self.sub * (right + 1)
        self.hop = fe.hop_length
        self.half_win = fe.win_length // 2
        self.center_pad = fe.n_fft // 2
        self.preemph = fe.preemphasis
        self.blank = int(config.blank_token_id)
        self.max_symbols = int(config.max_symbols_per_step)
        self.prompt_id = None
        if hasattr(self.model, "prompt_projector"):
            lang = language or "auto"
            table = self.processor.prompt_dictionary
            if lang not in table:
                raise ValueError(f"language {lang!r} is not in the model's prompt dictionary: {sorted(table)}")
            self.prompt_id = int(table[lang])
        self.pad_ids = {i for i in (self.blank, getattr(config, "pad_token_id", None)) if isinstance(i, int)}

    # -- features ---------------------------------------------------------------------------------

    def _append(self, st: _RnntState, chunk) -> None:
        import numpy as np

        x = np.asarray(chunk, dtype=np.float32)
        if x.size == 0:
            return
        if self.preemph:
            # y[n] = x[n] - a x[n-1] across chunk boundaries; the clip's first sample is kept as is.
            prev = np.empty_like(x)
            prev[0] = 0.0 if st.last is None else st.last
            prev[1:] = x[:-1]
            y = x - self.preemph * prev
        else:
            y = x
        st.last = x[-1]
        st.pre = np.concatenate([st.pre, y.astype(np.float32)])
        st.n_raw += x.size

    def _frames_ready(self, st: _RnntState) -> int:
        """Mel frames whose windows the received audio covers (all of them once final)."""
        if st.final:
            return st.n_raw // self.hop
        if st.n_raw < self.half_win:
            return 0
        return (st.n_raw - self.half_win) // self.hop + 1

    def _mel(self, st: _RnntState, n: int):
        """The next *n* mel frames of the stream, ``(n, mel)``; frames past the clip are zero."""
        import numpy as np
        import torch  # type: ignore[import-untyped]

        f0 = st.mel_next
        valid = max(0, min(n, self._frames_ready(st) - f0))
        out = torch.zeros(n, self.fe.feature_size, dtype=torch.float32)
        if valid:
            lo, hi = f0 * self.hop, (f0 + valid - 1) * self.hop + self.fe.n_fft
            seg = st.pre[lo:hi]
            if seg.size < hi - lo:
                seg = np.concatenate([seg, np.zeros(hi - lo - seg.size, dtype=np.float32)])
            mel = self.fe._torch_extract_fbank_features(torch.from_numpy(seg)[None], "cpu", center=False)
            out[:valid] = mel[0, :valid]
        st.mel_next = f0 + n
        return out

    def _need(self, st: _RnntState) -> int:
        return self.first_frames if st.first else self.next_frames

    def _ready(self, st: _RnntState) -> bool:
        if st.enc_valid is not None and st.enc_seen >= st.enc_valid:
            return False
        if st.final:
            return st.mel_next < st.n_raw // self.hop
        return self._frames_ready(st) >= st.mel_next + self._need(st)

    # -- one step ---------------------------------------------------------------------------------

    def open(self) -> _RnntState:
        return _RnntState(self.center_pad)

    def step(self, states: list, chunks: list, finals: list[bool]) -> list[Transcript]:
        import torch  # type: ignore[import-untyped]

        for st, chunk, fin in zip(states, chunks, finals):
            if st.final:
                raise RuntimeError("step on a stream after its final chunk")
            self._append(st, chunk)
            if fin:
                st.final = True
                st.enc_valid = int(self.model._get_subsampling_output_length(
                    torch.tensor([st.n_raw // self.hop])).item())
        new_frames: list[list] = [[] for _ in states]
        while True:
            live = [i for i, st in enumerate(states) if self._ready(st)]
            if not live:
                break
            for group in _groups([(states[i].first, _signature(states[i].kv), _signature(states[i].pad))
                                  for i in live]):
                idx = [live[j] for j in group]
                self._encode([states[i] for i in idx], [new_frames[i] for i in idx])
        encs = []
        for st, frames in zip(states, new_frames):
            enc = torch.cat(frames, dim=0) if frames else None
            if enc is not None and st.enc_valid is not None:
                keep = max(0, enc.shape[0] - max(0, st.enc_seen - st.enc_valid))
                enc = enc[:keep]
            encs.append(enc)
        self._decode(states, encs)
        return [self._transcript(st) for st in states]

    def _encode(self, sts: list[_RnntState], outs: list[list]) -> None:
        import torch  # type: ignore[import-untyped]

        n = self._need(sts[0])
        feats = torch.stack([self._mel(st, n) for st in sts]).to(self.device, self.dtype)
        kwargs: dict[str, Any] = {}
        if self.prompt_id is not None:
            kwargs["prompt_ids"] = torch.full((len(sts),), self.prompt_id, dtype=torch.long, device=self.device)
        first = sts[0].first
        res = self.model.get_audio_features(
            input_features=feats,
            past_key_values=None if first else _merge([st.kv for st in sts]),
            padding_cache=None if first else _merge([st.pad for st in sts]),
            num_lookahead_tokens=self.right, use_cache=True, output_attention_mask=False, **kwargs)
        pooled = res.pooler_output
        for st, kv, pad, row, out in zip(sts, _split(res.past_key_values, len(sts)), _split(res.padding_cache, len(sts)),
                                         pooled, outs):
            st.kv, st.pad, st.first = kv, pad, False
            st.enc_seen += row.shape[0]
            out.append(row)

    def _decoder_step(self, tokens: list[int], h, c):
        import torch  # type: ignore[import-untyped]

        dec = self.model.decoder
        emb = dec.embedding(torch.tensor(tokens, dtype=torch.long, device=self.device)[:, None])
        out, (h, c) = dec.lstm(emb, (h, c))
        return dec.decoder_projector(out[:, 0]), h, c

    def _decode(self, sts: list[_RnntState], encs: list) -> None:
        """Greedy RNN-T over each stream's new encoder frames (transformers' rule: a blank advances the
        frame; ``max_symbols_per_step`` non-blanks at one frame force an advance)."""
        import torch  # type: ignore[import-untyped]

        cfg = self.model.config
        fresh = [i for i, st in enumerate(sts) if st.g is None and encs[i] is not None and encs[i].shape[0]]
        if fresh:
            zeros = torch.zeros(cfg.num_decoder_layers, len(fresh), cfg.decoder_hidden_size, device=self.device,
                                dtype=self.dtype)
            g, h, c = self._decoder_step([self.blank] * len(fresh), zeros, zeros.clone())
            for j, i in enumerate(fresh):
                sts[i].g, sts[i].h, sts[i].c = g[j:j + 1], h[:, j:j + 1], c[:, j:j + 1]
        t = [0] * len(sts)
        sym = [0] * len(sts)
        lens = [0 if e is None else e.shape[0] for e in encs]
        while True:
            act = [i for i in range(len(sts)) if t[i] < lens[i]]
            if not act:
                break
            frames = torch.stack([encs[i][t[i]] for i in act])
            g = torch.cat([sts[i].g for i in act])
            logits = self.model.joint(decoder_hidden_states=g, encoder_hidden_states=frames)
            tokens = logits.argmax(dim=-1).tolist()
            emitted, emitted_tok = [], []
            for i, k in zip(act, tokens):
                if k == self.blank:
                    t[i] += 1
                    sym[i] = 0
                    continue
                sts[i].ids.append(int(k))
                emitted.append(i)
                emitted_tok.append(int(k))
                sym[i] += 1
                if sym[i] >= self.max_symbols:
                    t[i] += 1
                    sym[i] = 0
            if emitted:
                h = torch.cat([sts[i].h for i in emitted], dim=1)
                c = torch.cat([sts[i].c for i in emitted], dim=1)
                g, h, c = self._decoder_step(emitted_tok, h, c)
                for j, i in enumerate(emitted):
                    sts[i].g, sts[i].h, sts[i].c = g[j:j + 1], h[:, j:j + 1], c[:, j:j + 1]

    def _transcript(self, st: _RnntState) -> Transcript:
        ids = [i for i in st.ids if i not in self.pad_ids]
        text = self.processor.decode(ids, skip_special_tokens=True) if ids else ""
        return Transcript(text=text.strip(), token_ids=ids)


# -- Voxtral Realtime ------------------------------------------------------------------------------


class _VoxState:
    __slots__ = ("sig", "n_fed", "last", "ids", "lm", "enc", "pad", "done", "total_tokens", "n_raw")

    def __init__(self, left: int) -> None:
        import numpy as np

        self.sig = np.zeros(left, dtype=np.float32)  # STFT start pad + left-pad silence + audio (+ right pad)
        self.n_fed = 0                                # audio tokens consumed (= decoder positions)
        self.last: int | None = None                  # last generated token
        self.ids: list[int] = []
        self.lm = self.enc = self.pad = None
        self.done = False
        self.total_tokens: int | None = None          # audio tokens of the padded clip (set on final)
        self.n_raw = 0


class _Voxtral:
    #: Right-pad tokens the offline request adds past the delay and BOS (mistral-common's
    #: ``OFFLINE_STREAMING_BUFFER_TOKENS``).
    BUFFER_TOKENS = 10

    def __init__(self, src: str, config, *, chunk_ms: int, language: str | None, device: str, dtype: str | None,
                 transcription_delay_ms: int | str | None = None) -> None:
        import transformers  # type: ignore[import-untyped]
        from transformers import AutoFeatureExtractor, AutoTokenizer  # type: ignore[import-untyped]

        arch = (getattr(config, "architectures", None) or [""])[0]
        model_cls = getattr(transformers, arch, None)
        if model_cls is None:
            raise RuntimeError(f"transformers {transformers.__version__} has no class {arch!r}, which {src!r} declares")
        self.device = device
        self.dtype = _resolve_dtype(dtype, "bfloat16", device)
        self.model = model_cls.from_pretrained(src, local_files_only=True, dtype=self.dtype)
        self.model.to(device=device).eval()
        self.fe = AutoFeatureExtractor.from_pretrained(src, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
        with open(os.path.join(src, "tekken.json"), encoding="utf-8") as f:
            tekken = json.load(f)
        audio = tekken["audio"]
        n_special = int(tekken["config"].get("default_num_special_tokens", 1000))
        special = {t["token_str"]: int(t["rank"]) for t in tekken["special_tokens"]}
        self.bos, self.eos, self.stream_pad = special["<s>"], special["</s>"], special["[STREAMING_PAD]"]
        self.control = set(range(n_special))
        sr = int(audio["sampling_rate"])
        if sr != SAMPLE_RATE:
            raise ValueError(f"{src}: audio at {sr} Hz, the protocol carries {SAMPLE_RATE}")
        self.hop = self.fe.hop_length
        self.win = self.fe.win_length
        self.tok_samples = int(sr // float(audio["frame_rate"]))           # 1280 samples per audio token
        self.frames_per_tok = self.tok_samples // self.hop                 # 8 mel frames
        delay_ms = float(transcription_delay_ms if transcription_delay_ms is not None
                         else audio["transcription_delay_ms"])
        delay_len = int(delay_ms / 1000.0 * sr)
        frames = delay_len // self.hop if delay_len % self.hop == 0 else math.ceil(delay_len / self.hop - 1)
        self.delay_tokens = math.ceil(frames / self.frames_per_tok)
        self.left_tokens = int(audio["streaming_n_left_pad_tokens"])
        self.right_tokens = self.delay_tokens + 1 + self.BUFFER_TOKENS
        self.prompt = [self.bos] + [self.stream_pad] * (self.left_tokens + self.delay_tokens)
        # The signal starts with the STFT's half-window of (reflected) silence, then the left pad.
        self.lead = self.win // 2
        self.left = self.lead + self.left_tokens * self.tok_samples
        self.language = language

    def open(self) -> _VoxState:
        return _VoxState(self.left)

    def _tokens_ready(self, st: _VoxState) -> int:
        """Audio tokens whose mel windows the signal covers: token ``k``'s frames ``8k .. 8k+7`` read
        ``sig[tok k : tok (k + 1) + win - hop]`` (``tok = 1280``, ``win - hop = 240``)."""
        n = (st.sig.size - (self.win - self.hop)) // self.tok_samples
        return max(0, n) if st.total_tokens is None else min(max(0, n), st.total_tokens)

    def _ready(self, st: _VoxState) -> int:
        """How many audio tokens the stream's next forward consumes (0: none yet)."""
        if st.done:
            return 0
        n = len(self.prompt) if st.n_fed == 0 else 1
        end = st.n_fed + n                              # sequence length after the forward
        if st.total_tokens is not None and end + 1 > st.total_tokens:
            return 0
        return n if self._tokens_ready(st) >= end else 0

    def _features(self, st: _VoxState, n: int):
        import torch  # type: ignore[import-untyped]

        import numpy as np

        lo = st.n_fed * self.tok_samples
        seg = st.sig[lo:lo + n * self.tok_samples + self.win - self.hop]
        # The extractor drops its last STFT frame: give it one more hop (never read) to drop.
        seg = np.concatenate([seg, np.zeros(self.hop, dtype=np.float32)])
        mel = self.fe._torch_extract_fbank_features(torch.from_numpy(seg)[None], "cpu", center=False)
        return mel[0, :, :n * self.frames_per_tok]

    def step(self, states: list, chunks: list, finals: list[bool]) -> list[Transcript]:
        import numpy as np

        for st, chunk, fin in zip(states, chunks, finals):
            if st.total_tokens is not None:
                raise RuntimeError("step on a stream after its final chunk")
            x = np.asarray(chunk, dtype=np.float32)
            st.sig = np.concatenate([st.sig, x])
            st.n_raw += x.size
            if fin:
                # The offline request's right padding: to a whole token, then delay + BOS + buffer tokens;
                # the STFT's reflected end pad of silence is silence.
                align = (self.tok_samples - st.n_raw % self.tok_samples) % self.tok_samples
                pad = align + self.right_tokens * self.tok_samples + self.lead
                st.sig = np.concatenate([st.sig, np.zeros(pad, dtype=np.float32)])
                st.total_tokens = (st.sig.size - self.lead) // self.tok_samples
                if st.total_tokens < len(self.prompt) + 1:
                    st.done = True
        while True:
            need = [self._ready(st) for st in states]
            live = [i for i, n in enumerate(need) if n]
            if not live:
                break
            for group in _groups([(states[i].n_fed, _signature(states[i].lm), _signature(states[i].enc))
                                  for i in live]):
                idx = [live[j] for j in group]
                self._forward([states[i] for i in idx], need[idx[0]])
        for st, fin in zip(states, finals):
            if fin:
                st.done = True
        return [self._transcript(st) for st in states]

    def _forward(self, sts: list[_VoxState], n: int) -> None:
        import torch  # type: ignore[import-untyped]

        feats = torch.stack([self._features(st, n) for st in sts]).to(self.device, self.dtype)
        if sts[0].n_fed == 0:
            ids = torch.tensor([self.prompt] * len(sts), dtype=torch.long, device=self.device)
        else:
            ids = torch.tensor([[st.last] for st in sts], dtype=torch.long, device=self.device)
        first = sts[0].n_fed == 0
        out = self.model(input_ids=ids, input_features=feats,
                         past_key_values=None if first else _merge([st.lm for st in sts]),
                         encoder_past_key_values=None if first else _merge([st.enc for st in sts]),
                         padding_cache=None if first else _merge([st.pad for st in sts]),
                         use_cache=True, num_delay_tokens=self.delay_tokens, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(dim=-1).tolist()
        b = len(sts)
        for st, lm, enc, pad, k in zip(sts, _split(out.past_key_values, b), _split(out.encoder_past_key_values, b),
                                       _split(out.padding_cache, b), nxt):
            st.lm, st.enc, st.pad = lm, enc, pad
            st.n_fed += n
            st.last = int(k)
            if k == self.eos:
                st.done = True
            else:
                st.ids.append(int(k))

    def _transcript(self, st: _VoxState) -> Transcript:
        ids = [i for i in st.ids if i not in self.control]
        text = self.tokenizer.decode(st.ids, skip_special_tokens=True) if ids else ""
        return Transcript(text=text.strip(), token_ids=ids)


# -- the toolkit interface -------------------------------------------------------------------------


class StreamTranscriber:
    """A loaded streaming checkpoint that steps streams of 16 kHz audio chunks (``asr_stream.py``).

    Options: ``dtype`` (``float32`` / ``bfloat16``; defaults per engine), ``num_lookahead_tokens``
    (Nemotron: override the right context ``chunk_ms`` implies), ``transcription_delay_ms``
    (Voxtral: a multiple of 80 ms; defaults to ``tekken.json``'s 480)."""

    def __init__(self, src: str, *, chunk_ms: int, language: str | None = "en", device: str | None = None,
                 dtype: str | None = None, **options) -> None:
        import torch  # type: ignore[import-untyped]
        from transformers import AutoConfig  # type: ignore[import-untyped]

        chunk_ms = int(chunk_ms)
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        config = AutoConfig.from_pretrained(src, local_files_only=True)
        self.model_type = config.model_type
        self.engine_name = _engine_of(self.model_type)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cls = _Rnnt if self.engine_name == "rnnt" else _Voxtral
        self._engine = cls(src, config, chunk_ms=chunk_ms, language=language, device=device, dtype=dtype, **options)
        self.chunk_ms = chunk_ms
        self.chunk_samples = SAMPLE_RATE * chunk_ms // 1000
        self.model = self._engine.model
        self.device = device

    def open(self):
        return self._engine.open()

    def step(self, states: list, chunks: Sequence[Any], finals: Sequence[bool]) -> list[Transcript]:
        import torch  # type: ignore[import-untyped]

        if not (len(states) == len(chunks) == len(finals)):
            raise ValueError("states, chunks and finals differ in length")
        for c in chunks:
            if len(c) > self.chunk_samples:
                raise ValueError(f"a chunk of {len(c)} samples exceeds chunk_samples={self.chunk_samples}")
        if not states:
            return []
        with torch.inference_mode():
            return self._engine.step(list(states), list(chunks), [bool(f) for f in finals])


__all__ = ["ENGINES", "NEMOTRON_RIGHT_CONTEXTS", "StreamTranscriber"]
