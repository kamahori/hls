"""Moshi-family full-duplex backend: the code the duplex baseline server and the oracle share.

``kyutai/moshiko-pytorch-bf16`` (and the checkpoints the ``moshi`` package loads the same way:
PersonaPlex, Hibiki) through the ``moshi`` package: Mimi encodes each 80 ms frame of the user's
audio into 8 codes, one ``LMGen`` step (Helium temporal transformer + depth transformer) produces the
model's text token and 8 audio codes, Mimi decodes the model's audio.

**The session decode the duplex tasks pin** (``Session``): for every input frame, in order,

1. ``codes = mimi.encode(frame)`` on the session's streaming Mimi state (no reset after the first
   frame);
2. one ``lm_gen.step(codes)``, **greedy** (``use_sampling=False``: argmax text token, argmax on all 8
   depth-transformer codebooks); the step's sampled ids -- its text token, then the 8 audio codes
   in the order the depth transformer emits them (each codebook at its own delay) -- are the frame's
   ``codes`` row (9 ids);
3. the step's output (the model's tokens of ``max_delay`` steps ago, undelayed) is decoded by the
   session's streaming Mimi decoder into the frame's audio; while the step has no output yet (the
   first ``max_delay`` steps), the frame's audio is silence.

``teacher_force(user_audio, rows)`` replays a session through ``LMModel.forward`` (the model's
training forward, all timesteps at once): the user's codes come from the reference's own streaming
Mimi encode of the user's audio, the model's from the served rows undelayed, and each served id gets
its greedy gap (the reference's log-probability of its argmax minus that of the served id).

Batched sessions share one ``LMGen`` / Mimi streaming state of ``slots`` rows; a step runs every
slot that has a frame waiting, masking the others (``exec_mask``), and a new session resets its
slot.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 1_920
#: Ids per frame: the text token, then the 8 audio codebooks.
GROUPS = 9
TEXT_CARD = 32_000


def _checkpoint(src: str):
    """``moshi.models.loaders.CheckpointInfo`` of a local snapshot, read as ``from_hf_repo`` reads a
    repo (its ``config.json`` when it has one, Moshi 7B's defaults otherwise), with no network."""
    from moshi.models import loaders

    root = Path(src)
    cfg_path = root / "config.json"
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        lm = dict(raw)
        names = {k: lm.pop(k, d) for k, d in (("moshi_name", loaders.MOSHI_NAME), ("mimi_name", loaders.MIMI_NAME),
                                              ("tokenizer_name", loaders.TEXT_TOKENIZER_NAME))}
        mimi_cfg_name = lm.pop("mimi_config_name", None)
        lm.pop("lora_name", None)
        model_type = lm.pop("model_type", "moshi")
        gen = lm.pop("lm_gen_config", {})
        tts = lm.pop("tts_config", {})
        stt = lm.pop("stt_config", {})
        mid = lm.pop("model_id", {})
        mimi_cfg = json.loads((root / mimi_cfg_name).read_text()) if mimi_cfg_name else None
        return loaders.CheckpointInfo(root / names["moshi_name"], root / names["mimi_name"],
                                      root / names["tokenizer_name"], lm, raw, mimi_cfg, model_type,
                                      lm_gen_config=gen, tts_config=tts, stt_config=stt, model_id=mid)
    return loaders.CheckpointInfo(root / loaders.MOSHI_NAME, root / loaders.MIMI_NAME,
                                  root / loaders.TEXT_TOKENIZER_NAME)


class MoshiModel:
    """The loaded checkpoint: Mimi, the LM and the text tokenizer."""

    def __init__(self, src: str | None = None, device: str | None = None) -> None:
        import torch

        src = src or os.environ["HLS_WEIGHTS_DIR"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.info = _checkpoint(src)
        self.mimi = self.info.get_mimi(device=self.device)
        self.lm = self.info.get_moshi(device=self.device, dtype=torch.bfloat16)
        self.lm.eval()
        self.tokenizer = self.info.get_text_tokenizer()
        self.delays = list(self.lm.delays)
        self.dep_q = int(self.lm.dep_q)
        self.max_delay = max(self.delays)

    def piece(self, token: int) -> str:
        if token in (0, 3) or token >= self.tokenizer.vocab_size():
            return ""
        return self.tokenizer.id_to_piece(int(token)).replace("▁", " ")


class Sessions:
    """``slots`` concurrent sessions on one batched streaming state (see the module)."""

    def __init__(self, model: MoshiModel, slots: int, sampling: bool = False) -> None:
        import torch
        from moshi.models import LMGen

        self.m = model
        self.slots = slots
        # ``sampling`` (the package's default temperatures) is for checking that the gate tells a sampled
        # decode from the pinned greedy one; the tasks never set it.
        self.lm_gen = (LMGen(model.lm, use_sampling=True, support_out_of_sync=True) if sampling else
                       LMGen(model.lm, use_sampling=False, temp=0.0, temp_text=0.0, support_out_of_sync=True))
        self._step_codes: list | None = None
        self.lm_gen.on_text_hook = self._on_text
        self.lm_gen.on_audio_hook = self._on_audio
        from contextlib import ExitStack

        self._stack = ExitStack()
        self._stack.enter_context(self.m.mimi.streaming(slots))
        self._stack.enter_context(self.lm_gen.streaming(slots))
        self.dev = model.device
        self._torch = torch
        self.steps = [0] * slots

    def _on_text(self, tok):
        self._text = tok.detach()

    def _on_audio(self, toks):
        self._audio = toks.detach()

    def warmup(self, steps: int = 4) -> None:
        """Run every slot on silence (capturing the CUDA graphs the step uses), then reset them all."""
        for _ in range(steps):
            self.step({s: np.zeros(FRAME_SAMPLES, np.float32) for s in range(self.slots)})
        for s in range(self.slots):
            self.reset(s)

    def close(self) -> None:
        """Leave streaming, so another ``Sessions`` (another batch size) can be built on the model."""
        self._stack.close()

    def reset(self, slot: int) -> None:
        torch = self._torch
        mask = torch.zeros(self.slots, dtype=torch.bool, device=self.dev)
        mask[slot] = True
        self.m.mimi.reset_streaming(mask)
        self.lm_gen.reset_streaming(mask)
        self.steps[slot] = 0

    def step(self, frames: dict[int, np.ndarray]) -> dict[int, tuple[np.ndarray, int, list[int]]]:
        """One step of every slot in *frames* (slot -> FRAME_SAMPLES float samples); the others are
        masked. Returns slot -> (output audio frame, the frame's text token, its 9-id codes row)."""
        torch = self._torch
        active = torch.zeros(self.slots, dtype=torch.bool, device=self.dev)
        pcm = torch.zeros(self.slots, 1, FRAME_SAMPLES, device=self.dev)
        for s, f in frames.items():
            active[s] = True
            pcm[s, 0] = torch.from_numpy(np.asarray(f, dtype=np.float32)).to(self.dev)
        # A slot's output is real once it has run past the delays; before that the LM hands back
        # ungenerated ids, which its decoder never sees (its streaming state starts at the first
        # real frame).
        ready = torch.zeros(self.slots, dtype=torch.bool, device=self.dev)
        for s in frames:
            ready[s] = self.steps[s] >= self.m.max_delay
        with torch.no_grad():
            self.m.mimi.set_exec_mask(active)
            self.lm_gen.set_exec_mask(active)
            codes = self.m.mimi.encode(pcm)
            out = self.lm_gen.step(codes)
            text = self._text.cpu().tolist()
            audio = self._audio.reshape(self.slots, -1).cpu().tolist()
            wav = None
            if out is not None and bool(ready.any()):
                tokens = torch.where(ready[:, None, None], out[:, 1:], torch.zeros_like(out[:, 1:]))
                self.m.mimi.set_exec_mask(ready)
                wav = self.m.mimi.decode(tokens).float()
        res = {}
        for s in frames:
            frame = wav[s, 0].cpu().numpy() if wav is not None and bool(ready[s]) else np.zeros(FRAME_SAMPLES, np.float32)
            self.steps[s] += 1
            res[s] = (frame, int(text[s]), [int(text[s])] + [int(a) for a in audio[s]])
        return res


def user_codes(model: MoshiModel, audio: np.ndarray) -> np.ndarray:
    """The user's Mimi codes, ``[8, n_frames]``: the streaming encode the session runs, frame by
    frame from a fresh state (the last frame zero-padded)."""
    import torch

    n = -(-len(audio) // FRAME_SAMPLES)
    audio = np.pad(np.asarray(audio, np.float32), (0, n * FRAME_SAMPLES - len(audio)))
    out = []
    with torch.no_grad(), model.mimi.streaming(1):
        for k in range(n):
            x = torch.from_numpy(audio[k * FRAME_SAMPLES:(k + 1) * FRAME_SAMPLES]).to(model.device)[None, None]
            out.append(model.mimi.encode(x)[0, :, 0].cpu().numpy())
    return np.stack(out, axis=1)


def teacher_force(model: MoshiModel, audio: np.ndarray, rows: list[list[int]]) -> list[float]:
    """Greedy gaps of a session's served rows (see the module), flat in (step, id) order over the
    steps the forward can score; ids the forward masks (initial / delayed-out positions) are not
    returned."""
    import torch

    lm = model.lm
    S = len(rows)
    user = user_codes(model, audio)[:, :S]
    delays = model.delays
    dq = model.dep_q
    T = S - 1  # timesteps every stream is known at (the user stream runs one step ahead)
    if T < 1:
        return []
    served = np.asarray(rows, dtype=np.int64)  # [S, 1 + dq]
    K = lm.num_codebooks
    codes = np.zeros((K, T), dtype=np.int64)
    valid = np.zeros((1 + dq, T), dtype=bool)
    for k in range(1 + dq):
        d = delays[k]
        for tau in range(T):
            if tau + d < S:
                codes[k, tau] = served[tau + d, k]
                valid[k, tau] = True
            else:
                codes[k, tau] = lm.zero_token_id
    n_user = K - 1 - dq
    for k in range(n_user):
        codes[1 + dq + k, :] = user[k, 1:T + 1] if user.shape[1] >= T + 1 else np.pad(user[k, 1:], (0, T + 1 - user.shape[1]))
    with torch.no_grad():
        out = lm.forward(torch.from_numpy(codes)[None].to(model.device))
    gaps: list[float] = []
    text_lp = torch.log_softmax(out.text_logits[0, 0].float(), dim=-1)  # [T, V]
    audio_lp = torch.log_softmax(out.logits[0].float(), dim=-1)  # [dq, T, card]
    for tau in range(T):
        for k in range(1 + dq):
            if not valid[k, tau]:
                continue
            lp = text_lp[tau] if k == 0 else audio_lp[k - 1, tau]
            if torch.isnan(lp).any():
                continue
            gaps.append(float((lp.max() - lp[int(codes[k, tau])]).clamp_min(0.0)))
    return gaps


__all__ = ["FRAME_SAMPLES", "GROUPS", "SAMPLE_RATE", "MoshiModel", "Sessions", "teacher_force", "user_codes"]
