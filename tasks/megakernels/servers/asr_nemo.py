"""Greedy speech-to-text through NVIDIA NeMo, for the checkpoints transformers does not serve.

One module, two users, like ``asr_hf.py``: the ASR reference engine and the NeMo baseline server
(``server_asr_toolkit.py --toolkit nemo``) both decode through ``Transcriber.transcribe``, so the
oracle and the baseline cannot drift apart on how a model is prompted or decoded.

What ``src`` (a downloaded snapshot directory) holds decides the path:

- a ``*.nemo`` file: a NeMo 1.0 ``ASRModel`` (CTC, RNN-T/TDT, hybrid RNN-T+CTC), restored with
  ``ASRModel.restore_from`` (the class is the one the checkpoint's config names). It decodes
  through NeMo's own batched ``transcribe``, the clips of a call in one batch, with the decoding
  strategy set explicitly to ``greedy_batch`` (CTC argmax; RNN-T/TDT label-looping greedy, which
  NeMo runs with CUDA graphs on a GPU) and timestamps/alignments off.
- a ``config.json`` of a speechlm2 SALM (``audio_locator_tag`` in it; Canary-Qwen): ``SALM`` built
  from that config and ``model.safetensors``, prompted as its model card says (Qwen chat template,
  user turn ``"Transcribe the following: <audio>"``) and decoded by ``SALM.generate`` with a
  greedy ``GenerationConfig`` (``do_sample=False, num_beams=1``), cut at the first EOS, like NeMo's
  ``examples/speechlm2/salm_generate.py``. A SALM checkpoint names its LLM by hub id
  (``pretrained_llm``) and builds it from that LLM's config and tokenizer (no LLM weights are
  read: they are in ``model.safetensors``). Pass ``llm=<dir>`` (a snapshot of that LLM repo
  holding at least ``config.json`` and the tokenizer files), else ``src/llm_backbone`` is used
  when present (NeMo's own layout), else the hub id resolves through the HF cache.

Multitask AED models (Canary-1B .nemo) and SALMs on NeMo Automodel (``use_nemo_automodel``:
Nemotron-3.5-Transcribe) are refused: neither is validated here.

Token ids are the model's emitted ids: CTC frames collapsed with blanks dropped, RNN-T labels, a
SALM's answer tokens before EOS. CTC and RNN-T have no token cap of their own: past
``max_new_tokens`` the ids are cut and the text re-detokenized from the kept ids.
Imports torch and NeMo lazily, so importing this module costs nothing.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any

try:  # in the images the servers directory is flat (/app); in the repo it is a package
    from tasks.megakernels.servers.asr_hf import SAMPLE_RATE, Transcript, decode_clip
except ImportError:  # pragma: no cover - image layout
    from asr_hf import SAMPLE_RATE, Transcript, decode_clip  # type: ignore[no-redef]

#: The user turn Canary-Qwen's model card prompts English transcription with (audio tag appended).
SALM_ASR_PROMPT = "Transcribe the following: "


def find_checkpoint(src: str) -> tuple[str, str]:
    """``("nemo", path)`` for a snapshot holding one ``.nemo`` file, ``("salm", src)`` for a
    speechlm2 SALM checkpoint (``config.json`` + ``model.safetensors``)."""
    if os.path.isfile(src) and src.endswith(".nemo"):
        return "nemo", src
    nemo_files = sorted(glob.glob(os.path.join(src, "*.nemo")))
    if len(nemo_files) == 1:
        return "nemo", nemo_files[0]
    if len(nemo_files) > 1:
        raise RuntimeError(f"{src!r} holds several .nemo files: {[os.path.basename(f) for f in nemo_files]}")
    cfg_path = os.path.join(src, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        if "audio_locator_tag" in cfg and "perception" in cfg:
            if cfg.get("use_nemo_automodel"):
                raise RuntimeError(f"{src!r} is a NeMo Automodel SALM (use_nemo_automodel); not served by this module")
            return "salm", src
    raise RuntimeError(f"{src!r} holds neither a .nemo file nor a speechlm2 SALM config.json")


def greedy_decoding_cfg(model):
    """The model's decoding config with the strategy pinned to batched greedy, no alignments or
    timestamps (what NeMo's ``transcribe`` runs by default for these models, set explicitly)."""
    from omegaconf import OmegaConf, open_dict  # type: ignore[import-untyped]

    cfg = OmegaConf.create(OmegaConf.to_container(model.cfg.decoding, resolve=True))
    with open_dict(cfg):
        cfg.strategy = "greedy_batch"
        cfg.preserve_alignments = False
        cfg.compute_timestamps = False
        if cfg.get("greedy") is not None:
            for key in ("preserve_alignments", "compute_timestamps"):
                if key in cfg.greedy:
                    cfg.greedy[key] = False
    return cfg


def set_greedy(model) -> str:
    """Pins *model* to batched greedy decoding; returns its kind (``ctc`` or ``rnnt``)."""
    from nemo.collections.asr.models import (  # type: ignore[import-untyped]
        EncDecCTCModel, EncDecHybridRNNTCTCModel, EncDecRNNTModel)

    if isinstance(model, EncDecHybridRNNTCTCModel):  # an RNN-T and a CTC head: decode with the RNN-T
        model.change_decoding_strategy(greedy_decoding_cfg(model), decoder_type="rnnt", verbose=False)
        return "rnnt"
    if isinstance(model, EncDecRNNTModel):
        model.change_decoding_strategy(greedy_decoding_cfg(model), verbose=False)
        return "rnnt"
    if isinstance(model, EncDecCTCModel):
        model.change_decoding_strategy(greedy_decoding_cfg(model), verbose=False)
        return "ctc"
    raise RuntimeError(f"no greedy decoding path for NeMo model class {type(model).__name__}")


def _quiet_nemo() -> None:
    try:
        from nemo.utils import logging as nemo_logging  # type: ignore[import-untyped]
        nemo_logging.setLevel(nemo_logging.ERROR)
    except Exception:  # noqa: BLE001 -- cosmetic
        pass


class Transcriber:
    """A loaded NeMo checkpoint that transcribes 16 kHz mono float32 arrays greedily."""

    def __init__(self, src: str, *, language: str | None = "en", device: str | None = None,
                 dtype: str = "bfloat16", llm: str | None = None) -> None:
        import torch  # type: ignore[import-untyped]

        _quiet_nemo()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.language = language
        self.kind, path = find_checkpoint(src)
        if self.kind == "salm":
            if language not in (None, "en"):
                raise ValueError(f"the SALM path prompts English transcription only, not {language!r}")
            self._load_salm(path, llm, dtype)
        else:
            from nemo.collections.asr.models import ASRModel  # type: ignore[import-untyped]

            self.model = ASRModel.restore_from(path, map_location="cpu")
            self.model.to(self.device).eval()
            self.kind = set_greedy(self.model)
            self.tokenizer = getattr(self.model, "tokenizer", None)

    # -- loading -----------------------------------------------------------------------------

    def _load_salm(self, src: str, llm: str | None, dtype: str) -> None:
        import torch  # type: ignore[import-untyped]
        from safetensors.torch import load_model  # type: ignore[import-untyped]
        from nemo.collections.speechlm2.models import SALM  # type: ignore[import-untyped]

        with open(os.path.join(src, "config.json")) as f:
            cfg = json.load(f)
        # As SALM.from_pretrained does: build the architecture only, then load the trained weights.
        cfg["pretrained_weights"] = False
        if llm is None and os.path.isfile(os.path.join(src, "llm_backbone", "config.json")):
            llm = os.path.join(src, "llm_backbone")
            if os.path.isfile(os.path.join(src, "tokenizer_config.json")):
                cfg["tokenizer_path"] = src
        if llm is not None:
            cfg["pretrained_llm"] = llm
            cfg.setdefault("tokenizer_path", llm)
        model = SALM(cfg)
        missing, unexpected = load_model(model, os.path.join(src, "model.safetensors"), strict=False, device="cpu")
        # A tied LM head (Qwen3-1.7B) is saved once, as ``embed_tokens.weight``: a key sharing
        # storage with a loaded one is not missing.
        sd = model.state_dict()
        loaded = {sd[k].data_ptr() for k in sd if k not in set(missing)}
        missing = [k for k in missing if sd[k].data_ptr() not in loaded and not k.startswith("perception.preprocessor")]
        if unexpected or missing:
            raise RuntimeError(f"SALM weights do not match the architecture: missing {list(missing)[:8]}, "
                               f"unexpected {list(unexpected)[:8]}")
        torch_dtype = getattr(torch, dtype) if self.device != "cpu" else torch.float32
        # salm_generate.py casts the whole model to the inference dtype.
        self.model = model.to(torch_dtype).to(self.device).eval()
        self.tokenizer = self.model.tokenizer

    # -- one batch ---------------------------------------------------------------------------

    def transcribe(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        """Transcripts of *clips* (float32 arrays at 16 kHz), decoded as one batch.

        Batching reassociates floating-point work, so the batch a clip is decoded in is part of
        what it decodes to; the reference fixes its batch size and serializes it."""
        import torch  # type: ignore[import-untyped]

        if not clips:
            return []
        with torch.inference_mode():
            if self.kind == "salm":
                return self._salm(clips, max_new_tokens)
            return self._asr(clips, max_new_tokens)

    def _asr(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        import numpy as np

        audio = [np.ascontiguousarray(c, dtype=np.float32) for c in clips]
        hyps = self.model.transcribe(audio, batch_size=len(audio), return_hypotheses=True, num_workers=0,
                                     verbose=False)
        if isinstance(hyps, tuple):  # (best, all) from models that return n-best lists
            hyps = hyps[0]
        out = []
        for hyp in hyps:
            ids = self._emitted(hyp)
            text = hyp.text if isinstance(hyp.text, str) else self.tokenizer.ids_to_text(ids)
            if len(ids) > max_new_tokens:
                ids = ids[:max_new_tokens]
                text = self.tokenizer.ids_to_text(ids)
            out.append(Transcript(text=" ".join(text.split()), token_ids=ids))
        return out

    def _emitted(self, hyp) -> list[int]:
        seq = hyp.y_sequence
        if self.kind == "ctc" and getattr(seq, "ndim", 1) == 2:  # greedy_batch keeps the frames' log-probs
            seq = seq.argmax(dim=-1)
        seq = seq.tolist() if hasattr(seq, "tolist") else list(seq)
        if self.kind == "rnnt":
            return [int(i) for i in seq]
        # CTC: the per-frame argmax; collapse repeats and drop blanks.
        if hyp.length is not None and int(hyp.length) > 0:
            seq = seq[:int(hyp.length)]
        blank = self.model.decoding.blank_id
        return [int(p) for k, p in enumerate(seq) if p != blank and (k == 0 or p != seq[k - 1])]

    def _salm(self, clips: list[Any], max_new_tokens: int) -> list[Transcript]:
        import torch  # type: ignore[import-untyped]
        from transformers import GenerationConfig  # type: ignore[import-untyped]

        m = self.model
        lens = [len(c) for c in clips]
        audios = torch.zeros(len(clips), max(max(lens), 1), dtype=torch.float32)
        for i, c in enumerate(clips):
            audios[i, :len(c)] = torch.as_tensor(c, dtype=torch.float32)
        prompts = [[{"role": "user", "content": SALM_ASR_PROMPT + m.audio_locator_tag}] for _ in clips]
        eos = m.text_eos_id
        answers = m.generate(
            prompts=prompts,
            audios=audios.to(m.device),
            audio_lens=torch.tensor(lens, dtype=torch.int64, device=m.device),
            generation_config=GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                               bos_token_id=m.text_bos_id, eos_token_id=eos,
                                               pad_token_id=m.text_pad_id),
        ).cpu()
        out = []
        for row in answers.tolist():
            ids = row[:row.index(eos)] if eos in row else row
            out.append(Transcript(text=m.tokenizer.ids_to_text(ids).strip(), token_ids=[int(i) for i in ids]))
        return out


__all__ = ["SALM_ASR_PROMPT", "SAMPLE_RATE", "Transcriber", "Transcript", "decode_clip", "find_checkpoint",
           "greedy_decoding_cfg", "set_greedy"]
