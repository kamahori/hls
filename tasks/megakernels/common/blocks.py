"""The building blocks megakernel bundles are assembled from, by name.

Every bundle (``manifest.Bundle.blocks``) names one block per role: a contract, a dataset, its
verifiers, a scorer, a baseline and an image set. A block is either *available* -- it has a
factory that builds the HLS object from the model card, the bundle and the kind's plan -- or
*pending*, with what it is waiting for. A bundle is ready (gets a ``task.py``) exactly when
every block it names is available and its model has no prerequisite left.

To change how a whole class of tasks is graded or served, change the block here (or point the
bundles at another block by name in the generator); no task module changes. Kinds
(``serve``, ``layer``, the non-LLM domains) are in ``assemble.py``; the serving plan a block
reads (strata, budgets, lanes) comes from the kind.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ROLES = ("contract", "dataset", "verifier", "scorer", "baseline", "images")


@dataclass(frozen=True)
class Block:
    role: str
    name: str
    #: What it is in HLS terms: the classes it builds, or what it would be.
    hls: str
    #: Builds the HLS object: ``make(card, bundle, plan)``. None for a pending block.
    make: Callable[..., Any] | None = None
    #: For a pending block, what is missing before it can be built.
    needs: str = ""

    @property
    def available(self) -> bool:
        return self.make is not None


@dataclass
class Registry:
    blocks: dict[tuple[str, str], Block] = field(default_factory=dict)

    def add(self, block: Block) -> Block:
        if block.role not in ROLES:
            raise ValueError(f"unknown role {block.role!r}")
        if (block.role, block.name) in self.blocks:
            raise ValueError(f"block {block.role}/{block.name} defined twice")
        self.blocks[(block.role, block.name)] = block
        return block

    def get(self, role: str, name: str) -> Block:
        try:
            return self.blocks[(role, name)]
        except KeyError:
            raise KeyError(f"no {role} block {name!r}; known: "
                           f"{sorted(n for r, n in self.blocks if r == role)}") from None

    def provide(self, role: str, name: str, hls: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: register *fn* as the factory of an available block."""
        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.add(Block(role=role, name=name, hls=hls, make=fn))
            return fn
        return wrap

    def pending(self, role: str, name: str, hls: str, needs: str) -> None:
        self.add(Block(role=role, name=name, hls=hls, needs=needs))

    def missing(self, blocks) -> list[str]:
        """What the blocks a bundle names are waiting for, one line each."""
        out = []
        for role, name in (("contract", blocks.contract), ("dataset", blocks.dataset),
                           *(("verifier", v) for v in blocks.verifiers), ("scorer", blocks.scorer),
                           ("baseline", blocks.baseline), ("images", blocks.images)):
            b = self.get(role, name)
            if not b.available:
                out.append(f"{role} {name}: {b.needs}")
        return out


BLOCKS = Registry()

# ---------------------------------------------------------------------------------------------
# Pending blocks: declared so bundles can name them now and become tasks when they land.
# The available ones are registered by the kinds that build them (serve.py).
# ---------------------------------------------------------------------------------------------
_P = BLOCKS.pending

# contracts
_P("contract", "tensor_step", "a new ArtifactContract: tensors in, tensors out, state resident in the server",
   "a tensor-step contract, wire protocol and driver in HLS (inputs and seeds per call, outputs compared by "
   "tolerance; caches and weights stay resident)")
_P("contract", "audio_transcription_stream", "AudioTranscriptionProtocol extended with chunked upload",
   "a streaming mode for the ASR contract (audio sent chunk by chunk, partial results per chunk)")
_P("contract", "tts_stream", "RequestResponseContract + TTSStreamProtocol (tasks/multimodal_tts)",
   "a reference wrapper and baseline server for this model (HLS's TTS contract exists)")
_P("contract", "chat_vision", "RequestResponseContract + OpenAIChatProtocol with image parts",
   "a vision-language reference wrapper for the token gate")
_P("contract", "omni_speech_out", "the omni chat wire with a spoken reply (text and audio out)",
   "a contract whose reply carries the model's speech (its talker's codec codes or waveform) beside the text, "
   "and a reference that runs the talker")
_P("contract", "duplex_session", "DuplexSessionContract", "DuplexSessionContract is a stub in HLS (NotImplementedError)")

# datasets
_P("dataset", "captured_layer_io", "a provisioned dataset of one layer's inputs, caches and outputs",
   "a capture run of the full model (multi-GPU) dumping the chosen layer's inputs, KV/recurrent state and "
   "outputs on PG-19 windows, and the layer's weights sliced from the checkpoint")
_P("dataset", "ast_audio", "speech with reference translations at fixed lengths (e.g. FLEURS, CoVoST 2)",
   "a speech-translation dataset at clip lengths")
_P("dataset", "asr_audio_stream", "speech streams cut into chunks", "a streaming-audio dataset")
_P("dataset", "tts_text", "text prompts at fixed speech lengths (e.g. LibriTTS)", "a TTS prompt dataset")
_P("dataset", "duplex_dialogue", "two-sided conversations as audio streams", "a duplex dialogue dataset")
_P("dataset", "audio_clips", "audio at fixed lengths for codecs, encoders, VAD and diarization", "an audio dataset")
_P("dataset", "image_prompts", "image questions and documents for VLMs and OCR", "a VLM prompt dataset")
_P("dataset", "vision_inputs", "images and videos at fixed resolutions", "a vision input dataset")
_P("dataset", "generation_prompts", "prompts with fixed noise seeds and captured latents per step",
   "a generation dataset with per-step captured inputs")
_P("dataset", "robot_episodes", "observations from recorded episodes (cameras, proprioception)", "an episode dataset")
_P("dataset", "science_inputs", "proteins, sequences, atmospheric states, structures, meshes", "a domain input dataset")
_P("dataset", "time_series", "series at fixed context lengths", "a time-series dataset")

# verifiers
_P("verifier", "tensor_tolerance", "a Verifier comparing output tensors to the reference within calibrated rtol/atol",
   "a tensor-tolerance verifier calibrated across two reference implementations")
_P("verifier", "exact_tokens", "exact greedy token ids against the reference (CTC/RNN-T/TDT/AED, codec codes)",
   "an exact-token verifier for non-chat outputs")
_P("verifier", "wer_vs_domain_reference", "ReferenceRelativeVerifier over WER against the model's own toolkit",
   "a reference engine for a checkpoint transformers does not load (NeMo, FunASR, fairseq2, moshi, ...)")
_P("verifier", "bleu_vs_reference", "ReferenceRelativeVerifier over BLEU for speech translation", "a translation metric and dataset")
_P("verifier", "answer_vs_domain_reference", "the omni gate against a reference for this checkpoint",
   "a route in servers/chat_remote.py for this checkpoint's own code or package, validated on the checkpoint "
   "(Kimi-Audio: the kimia_infer package; BAGEL: its GitHub code; Janus-Pro: the janus package; LFM3-Omni: "
   "remote code needing transformers >= 5.19, the newer lock stack; Nemotron-3-Nano-Omni: remote code, a 66 GB "
   "checkpoint not yet validated)")
_P("verifier", "answer_vs_reference_omni_video", "the omni gate with a Qwen3-Omni oracle that reads video",
   "Qwen3-Omni's oracle (hls.reference.omni.Qwen3OmniReference) reads image, audio and text parts only: a video "
   "path for it, validated on the 30B checkpoint (70 GB)")
_P("verifier", "codec_fidelity", "CodecFidelityVerifier + TtsReportFaithfulnessVerifier", "a reference for this model")
_P("verifier", "denoising_oracle", "a verifier for diffusion LMs: the served denoising trajectory replayed through the reference",
   "an oracle for a block-denoising schedule (teacher forcing does not apply to a non-autoregressive model)")
_P("verifier", "token_faithfulness_seq2seq", "TokenFaithfulnessVerifier with an encoder-decoder HF reference",
   "teacher forcing through an encoder-decoder reference (HFReference is decoder-only)")
_P("verifier", "metric_vs_reference", "ReferenceRelativeVerifier over the domain's metric (DER, IoU, RMSD, RMSE, ...)",
   "the domain metric")

# scorers
_P("scorer", "call_latency", "latency per call against the baseline's, geometric mean",
   "a per-call latency scorer for the tensor-step contract")
_P("scorer", "stream_latency", "per-chunk latency of live streams against a real-time budget", "a streaming scorer")

# baselines
_P("baseline", "vllm_next", "stock vLLM newer than 0.22.1", "a lock stack with a vLLM release that serves this architecture")
_P("baseline", "other_server", "a baseline server other than vLLM", "a baseline for an architecture vLLM does not serve")
_P("baseline", "vllm_layer", "the layer's module from vLLM, replayed with CUDA graphs",
   "a harness that runs one vLLM layer module under CUDA graphs")
_P("baseline", "vllm_draft", "stock vLLM with --speculative-config naming a draft checkpoint",
   "ModelSpec holds one checkpoint: the task needs a second, mounted for the artifact and the baseline")
_P("baseline", "vllm_lora", "stock vLLM with --enable-lora and the adapter", "a second checkpoint mount for the adapter")
_P("baseline", "nemo_server", "NeMo's own inference for a .nemo checkpoint", "a baseline image with NeMo")
_P("baseline", "domain_server", "the domain's reference server (NeMo, moshi, diffusers, lerobot, physicsnemo, ...)",
   "a baseline image for the domain's serving stack")

# images
_P("images", "megakernels_tf_next", "the family's images on a newer transformers + vLLM lock stack",
   "a second lock directory (transformers >= the model's minimum, a vLLM that serves it)")
_P("images", "megakernels_remote_code", "the family's images allowing the checkpoint's remote code",
   "an image policy for trust_remote_code models")
_P("images", "megakernels_quant", "the family's images with compressed-tensors / AWQ / ModelOpt / BitNet kernels",
   "the quantization library in the reference image (the HF reference must load the format)")
_P("images", "layer_torch", "torch + the model's layer code for the reference and the baseline", "a layer image")
_P("images", "domain_stack", "the domain's locked stack (NeMo, moshi, diffusers, lerobot, physicsnemo, ...)",
   "a lock directory for the domain's stack")

__all__ = ["BLOCKS", "Block", "ROLES", "Registry"]
