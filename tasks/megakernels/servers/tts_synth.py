"""Per-family text-to-speech backends: the code the baseline server and the reference oracle share.

One ``Synth`` per model family (a toolkit, not a checkpoint): it loads a checkpoint from a local
snapshot directory and does three things, each deterministic under the decode the megakernel TTS
tasks pin (``tasks/megakernels/common/tts.py``):

- ``synthesize(texts, max_frames)``: the model's own decode of each text, batched where the family
  batches. Autoregressive families decode **greedily** (argmax on every codebook) and return the
  codec codes they chose beside the audio; non-autoregressive families draw their noise from a
  seeded generator (``SEED``) per utterance and return audio alone.
- ``decode(codes_list)``: codec codes -> waveform, the decoder half alone (``DecodeCodes``), so a
  gate can ask what served codes are supposed to sound like.
- ``teacher_force(texts, codes_list)``: per served code, the *greedy gap* -- the reference's
  log-probability of its own argmax minus that of the served code, under teacher forcing on the
  served prefix (0 where the served code is the argmax). The greedy-codes gate counts flips from it.

The server (``server_tts.py``) and the oracle engine (``tasks/megakernels/common/tts_reference.py``)
both import this module, so the baseline and the oracle prompt, decode and vocode identically. Each
family imports its own package lazily, so the module itself needs only numpy.

Families (``FAMILIES``): ``kokoro`` (StyleTTS2 / iSTFTNet, the ``kokoro`` package), ``csm``
(Sesame CSM through transformers), ``parler`` (the ``parler_tts`` package). See each class.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Seed of every stochastic part of a decode (a vocoder's noise source, a flow's initial noise),
#: reset per utterance, so a family's output is a function of the text alone.
SEED = 0


@dataclass
class Utterance:
    """One synthesized utterance: float32 mono audio at the family's rate, and the codec codes it
    was decoded from (``[frames][groups]``), None for a family that serves no codes."""

    audio: np.ndarray
    codes: list[list[int]] | None = None
    #: "stop" when the model ended the utterance, "length" when the frame cap did.
    finish: str = "stop"
    extra: dict = field(default_factory=dict)


class Synth:
    """A family's backend. Subclasses set the class facts and implement what they support."""

    family: str = ""
    #: Output sample rate, Hz.
    sample_rate: int = 24_000
    #: Codebook groups per codec frame; 0 for a family that serves no codes.
    groups: int = 0
    #: Ids per group: every served code lies in [0, codebook).
    codebook: int = 0
    #: Codec frames per second (0 when the family serves no codes).
    frame_rate: float = 0.0
    #: Whether ``synthesize`` decodes several texts in one batch.
    batched: bool = False

    def __init__(self, src: str, device: str | None = None) -> None:
        import torch

        self.src = str(src)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # -- what every family provides -----------------------------------------------------------
    def synthesize(self, texts: list[str], max_frames: int) -> list[Utterance]:
        raise NotImplementedError

    def decode(self, codes_list: list[list[list[int]]]) -> list[np.ndarray]:
        raise NotImplementedError(f"{self.family} serves no codec codes")

    def teacher_force(self, texts: list[str], codes_list: list[list[list[int]]]) -> list[list[float]]:
        raise NotImplementedError(f"{self.family} serves no codec codes")

    # -- helpers --------------------------------------------------------------------------------
    def frames_for(self, seconds: float) -> int:
        """Codec frames in *seconds* of audio (for a family with no codec: 80 ms units)."""
        return max(1, math.ceil(seconds * (self.frame_rate or 12.5)))

    @staticmethod
    def _seed() -> None:
        import torch

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)


def _transformers_view(src: str) -> str:
    """*src*, or, for a snapshot that keeps its transformers-format shards beside an original-format
    ``model.safetensors`` under ``transformers.safetensors.index.json`` (``sesame/csm-1b``), a
    directory of links that presents those shards under the names ``from_pretrained`` reads."""
    import tempfile

    root = Path(src)
    index = root / "transformers.safetensors.index.json"
    if not index.exists():
        return src
    view = Path(tempfile.mkdtemp(prefix="hf-view-"))
    for f in root.iterdir():
        if f.name in ("model.safetensors", "ckpt.pt", "transformers.safetensors.index.json"):
            continue
        (view / f.name).symlink_to(f.resolve())
    (view / "model.safetensors.index.json").symlink_to(index.resolve())
    return str(view)


def _greedy_gaps(logits, served) -> list[float]:
    """Per row of *logits* ``[N, V]`` (float), the log-softmax gap between its argmax and the
    served id (``served`` ``[N]``): 0.0 where the served id is the argmax."""
    import torch

    lp = torch.log_softmax(logits.float(), dim=-1)
    best = lp.max(dim=-1).values
    got = lp.gather(-1, served.view(-1, 1).long()).squeeze(-1)
    return (best - got).clamp_min(0.0).tolist()


# ---------------------------------------------------------------------------------------------
# Kokoro-82M: StyleTTS2-style duration + iSTFTNet vocoder, one utterance at a time
# ---------------------------------------------------------------------------------------------
class KokoroSynth(Synth):
    """``hexgrad/Kokoro-82M`` through the ``kokoro`` package (``KPipeline`` + ``KModel``).

    Non-autoregressive: misaki G2P on the CPU, then one forward pass (ALBERT, duration predictor,
    decoder, iSTFTNet). The vocoder's harmonic source draws a random initial phase and additive
    noise, so the waveform depends on the RNG: every utterance is synthesized after
    ``torch.manual_seed(SEED)``, and the audio gate compares log-mel spectra, which those draws
    barely move. Voice ``af_heart`` (American English), speed 1. Text is split into segments as
    ``KPipeline`` splits it (at most 510 phonemes each) and the segments' audio is concatenated."""

    family = "kokoro"
    sample_rate = 24_000
    voice = "af_heart"
    lang_code = "a"

    def __init__(self, src: str, device: str | None = None) -> None:
        super().__init__(src, device)
        from kokoro import KModel, KPipeline

        root = Path(self.src)
        weights = next(iter(sorted(root.glob("kokoro-v1_0.pth")) or sorted(root.glob("*.pth"))))
        self.model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(root / "config.json"),
                            model=str(weights)).to(self.device).eval()
        self.pipeline = KPipeline(lang_code=self.lang_code, repo_id="hexgrad/Kokoro-82M", model=False)
        self.pack = self.pipeline.load_single_voice(str(root / "voices" / f"{self.voice}.pt"))

    def synthesize(self, texts: list[str], max_frames: int) -> list[Utterance]:
        import torch
        from kokoro import KPipeline

        out = []
        for text in texts:
            pieces = []
            with torch.inference_mode():
                for result in self.pipeline(text, voice=self.pack, model=False):
                    ps = result.phonemes
                    if not ps:
                        continue
                    self._seed()
                    o = KPipeline.infer(self.model, ps, self.pack.to(self.device), 1)
                    pieces.append(o.audio.detach().float().cpu().numpy().reshape(-1))
            audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
            cap = int(max_frames / 12.5 * self.sample_rate)
            finish = "length" if len(audio) > cap else "stop"
            out.append(Utterance(audio=audio[:cap].astype(np.float32), finish=finish))
        return out


# ---------------------------------------------------------------------------------------------
# Sesame CSM-1B: Llama backbone per frame + depth decoder over 32 Mimi codebooks (transformers)
# ---------------------------------------------------------------------------------------------
class CsmSynth(Synth):
    """``sesame/csm-1b`` through transformers' ``CsmForConditionalGeneration``.

    Each 80 ms frame is one backbone step (codebook 0 from its head) and 31 depth-decoder steps
    (codebooks 1..31), all greedy. Speaker 0, no context. The utterance ends at the first all-zero
    frame (``codebook_eos_token_id``), which is not served. Audio is the checkpoint's own Mimi
    decode of the served frames, at 24 kHz."""

    family = "csm"
    sample_rate = 24_000
    groups = 32
    codebook = 2048
    frame_rate = 12.5
    batched = True
    speaker = "0"

    def __init__(self, src: str, device: str | None = None) -> None:
        super().__init__(src, device)
        import torch
        from transformers import AutoProcessor, CsmForConditionalGeneration

        src = _transformers_view(self.src)
        self.processor = AutoProcessor.from_pretrained(src)
        self.model = CsmForConditionalGeneration.from_pretrained(src, dtype="auto").to(self.device).eval()
        self.dtype = next(self.model.parameters()).dtype
        self.eos = int(self.model.config.codebook_eos_token_id)
        torch.backends.cuda.matmul.allow_tf32 = False

    def _inputs(self, texts: list[str]):
        convs = [[{"role": self.speaker, "content": [{"type": "text", "text": t}]}] for t in texts]
        tok = self.processor.tokenizer
        tok.padding_side = "left"
        return self.processor.apply_chat_template(convs, tokenize=True, return_dict=True,
                                                  processor_kwargs={"padding": True}).to(self.device)

    def synthesize(self, texts: list[str], max_frames: int) -> list[Utterance]:
        import torch

        inputs = self._inputs(texts)
        with torch.inference_mode():
            seqs = self.model.generate(**inputs, do_sample=False, depth_decoder_do_sample=False,
                                       max_new_tokens=max_frames)
        out = []
        codes_list = []
        finishes = []
        for row in seqs:
            row = row.cpu()
            eos = (row == self.eos).all(dim=-1).nonzero()
            cut = int(eos.min()) if eos.numel() else row.shape[0]
            finishes.append("stop" if eos.numel() else "length")
            codes_list.append(row[:cut].tolist())
        for codes, audio, finish in zip(codes_list, self.decode(codes_list), finishes):
            out.append(Utterance(audio=audio, codes=codes, finish=finish))
        return out

    def decode(self, codes_list: list[list[list[int]]]) -> list[np.ndarray]:
        import torch

        out = []
        with torch.inference_mode():
            for codes in codes_list:
                if not codes:
                    out.append(np.zeros(0, np.float32))
                    continue
                t = torch.tensor(codes, dtype=torch.long, device=self.device)  # [T, 32]
                wav = self.model.codec_model.decode(t.transpose(0, 1).unsqueeze(0)).audio_values[0, 0]
                out.append(wav.float().cpu().numpy())
        return out

    def teacher_force(self, texts: list[str], codes_list: list[list[list[int]]]) -> list[list[float]]:
        """Backbone over the prompt then the served frames; codebook 0 of frame t is read at the
        position before it, codebooks 1..31 from the depth decoder fed that position's hidden
        state and the frame's own lower codebooks (the order generation produced them in)."""
        import torch

        out = []
        with torch.inference_mode():
            for text, codes in zip(texts, codes_list):
                if not codes:
                    out.append([])
                    continue
                inputs = self._inputs([text])
                ids = inputs["input_ids"]
                frames = torch.tensor(codes, dtype=torch.long, device=self.device)  # [T, 32]
                text_emb = self.model.embed_text_tokens(ids)
                frame_emb = self.model.backbone_model.embed_tokens(frames[None])  # [1, T, H]
                emb = torch.cat([text_emb, frame_emb[:, :-1]], dim=1)
                bb = self.model.backbone_model(inputs_embeds=emb, use_cache=False)
                hidden = bb.last_hidden_state[0, ids.shape[1] - 1:]  # [T, H]: the state before each frame
                logits0 = self.model.lm_head(hidden)  # [T, V]
                gaps0 = _greedy_gaps(logits0, frames[:, 0])
                dd_in = torch.cat([torch.zeros_like(frames[:, :1]), frames[:, :-1]], dim=1)  # [T, 32]
                dd = self.model.depth_decoder(input_ids=dd_in, backbone_last_hidden_state=hidden,
                                              use_cache=False)
                # The codebook head scores positions 1..31 only: logits[:, j] predicts codebook j + 1.
                lg = dd.logits[:, -(self.groups - 1):]
                gaps_rest = _greedy_gaps(lg.reshape(-1, lg.shape[-1]), frames[:, 1:].reshape(-1))
                rest = np.asarray(gaps_rest).reshape(len(codes), self.groups - 1)
                row_gaps = []
                for t in range(len(codes)):
                    row_gaps.append(gaps0[t])
                    row_gaps.extend(rest[t].tolist())
                out.append(row_gaps)
        return out


# ---------------------------------------------------------------------------------------------
# Parler-TTS: T5 description encoder + decoder over 9 DAC codebooks (delay pattern)
# ---------------------------------------------------------------------------------------------
class ParlerSynth(Synth):
    """``parler-tts/parler-tts-mini-v1`` through the ``parler_tts`` package.

    The voice is set by a fixed description (``DESCRIPTION``); the text is the prompt. The decoder
    emits the 9 DAC codebooks under a delay pattern (codebook ``k`` of frame ``t`` at step ``t + k``),
    greedy. Served codes are the undelayed frames ``[T][9]`` the package hands its DAC decoder (the
    frames before the end of speech), 86 per second at 44.1 kHz; the audio is that decode."""

    family = "parler"
    sample_rate = 44_100
    groups = 9
    codebook = 1024
    frame_rate = 44_100 / 512
    batched = True
    DESCRIPTION = ("Jon's voice is monotone yet slightly fast in delivery, with a very close recording "
                   "that almost has no background noise.")

    def __init__(self, src: str, device: str | None = None) -> None:
        super().__init__(src, device)
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration

        # DAC's snake activation is a TorchScript function; its GPU fuser compiles with NVRTC at run
        # time, which needs NVRTC's builtins library on the loader path. Run it unfused (the same
        # arithmetic, eagerly) so the decode does not depend on that.
        torch._C._jit_set_texpr_fuser_enabled(False)
        torch._C._jit_override_can_fuse_on_gpu(False)
        from transformers import AutoTokenizer

        self.model = ParlerTTSForConditionalGeneration.from_pretrained(self.src).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.src)
        self.sample_rate = int(self.model.config.sampling_rate)
        self.frame_rate = float(self.model.audio_encoder.config.frame_rate)
        self.groups = int(self.model.decoder.num_codebooks)
        self.codebook = int(self.model.audio_encoder.config.codebook_size)
        self.bos = int(self.model.generation_config.bos_token_id)

    def _inputs(self, texts: list[str]):
        desc = self.tokenizer([self.DESCRIPTION] * len(texts), return_tensors="pt", padding=True).to(self.device)
        prompt = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        return dict(input_ids=desc.input_ids, attention_mask=desc.attention_mask,
                    prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask)

    def synthesize(self, texts: list[str], max_frames: int) -> list[Utterance]:
        import torch

        enc = self.model.audio_encoder
        seen: list = []
        original = enc.decode

        def capture(audio_codes, *args, **kwargs):
            seen.append(audio_codes.detach().clone())
            return original(audio_codes, *args, **kwargs)

        enc.decode = capture
        try:
            with torch.inference_mode():
                gen = self.model.generate(**self._inputs(texts), do_sample=False,
                                          max_new_tokens=max_frames + self.groups, return_dict_in_generate=True)
        finally:
            enc.decode = original
        # One decode of the whole batch ([1, B, 9, T] or [B, 9, T]) or one per sample ([1, 9, T_i]).
        per = [c for t in seen for c in t.reshape(-1, self.groups, t.shape[-1])]
        if len(per) != len(texts):
            raise RuntimeError(f"parler decoded {len(per)} code matrices for {len(texts)} texts")
        out = []
        lengths = getattr(gen, "audios_length", None)
        for i in range(len(texts)):
            n = int(lengths[i]) if lengths is not None else gen.sequences.shape[-1]
            audio = gen.sequences[i].reshape(-1)[:n].float().cpu().numpy()
            codes = per[i].transpose(0, 1).cpu().tolist()
            finish = "length" if len(codes) >= max_frames else "stop"
            out.append(Utterance(audio=audio, codes=codes, finish=finish))
        return out

    def decode(self, codes_list: list[list[list[int]]]) -> list[np.ndarray]:
        import torch

        out = []
        with torch.inference_mode():
            for codes in codes_list:
                t = torch.tensor(codes, dtype=torch.long, device=self.device).transpose(0, 1)[None]  # [1, 9, T]
                wav = self.model.audio_encoder.decode(audio_codes=t[None] if self.model.use_4dim_audio_codes else t,
                                                      audio_scales=[None]).audio_values
                out.append(wav.reshape(-1).float().cpu().numpy())
        return out

    def teacher_force(self, texts: list[str], codes_list: list[list[list[int]]]) -> list[list[float]]:
        """The delayed decoder input built from the served frames (BOS before each codebook's first
        frame), one forward; codebook ``k`` of frame ``t`` is scored at decoder position ``t + k``."""
        import torch

        out = []
        with torch.inference_mode():
            for text, codes in zip(texts, codes_list):
                T, K = len(codes), self.groups
                if T == 0:
                    out.append([])
                    continue
                frames = torch.tensor(codes, dtype=torch.long, device=self.device).transpose(0, 1)  # [9, T]
                S = T + K - 1
                dec = torch.full((K, S + 1), self.bos, dtype=torch.long, device=self.device)
                for k in range(K):
                    dec[k, 1 + k:1 + k + T] = frames[k]
                    dec[k, 1 + k + T:] = self.model.generation_config.pad_token_id
                inputs = self._inputs([text])
                o = self.model(**inputs, decoder_input_ids=dec[:, :S].reshape(K, S), return_dict=True)
                logits = o.logits.reshape(K, -1, o.logits.shape[-1])[:, -S:]  # [9, S, V]
                gaps = torch.zeros(T, K)
                for k in range(K):
                    g = _greedy_gaps(logits[k, k:k + T], frames[k])
                    gaps[:, k] = torch.tensor(g)
                out.append(gaps.reshape(-1).tolist())
        return out


FAMILIES: dict[str, type[Synth]] = {"kokoro": KokoroSynth, "csm": CsmSynth, "parler": ParlerSynth}


def load(family: str, src: str | None = None, device: str | None = None) -> Synth:
    """The *family*'s backend on the snapshot at *src* (default ``$HLS_WEIGHTS_DIR``)."""
    try:
        cls = FAMILIES[family]
    except KeyError:
        raise ValueError(f"no TTS family {family!r}; known: {sorted(FAMILIES)}") from None
    return cls(src or os.environ["HLS_WEIGHTS_DIR"], device)


# ---------------------------------------------------------------------------------------------
# WAV helpers (no HLS import: the server image carries this module alone)
# ---------------------------------------------------------------------------------------------
def wav_b64(audio: np.ndarray, sample_rate: int) -> str:
    """PCM16 mono WAV, base64."""
    import base64
    import io
    import wave

    pcm = (np.clip(np.asarray(audio, np.float32), -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode()


__all__ = ["FAMILIES", "SEED", "Synth", "Utterance", "load", "wav_b64"]
