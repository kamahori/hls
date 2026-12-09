"""The models megakernel tasks serve, one directory each under ``tasks/megakernels/``.

Each entry is a real checkpoint at a pinned commit, served in its native precision, chosen for a
distinct megakernel problem (``axes``). ``docs/megakernel-tasks.md`` has the catalog with the
reasoning, and the models not yet served with what each is waiting for;
``scripts/generate_megakernel_tasks.py`` writes a task directory for every (model, shape) pair
``TASKS`` lists.

Every model here runs on the shared server stack (``tasks/megakernels/locks``: vLLM 0.22.1, the
HF reference on transformers 5.13.1); a model that needs a newer transformers, or a quantization
library in the reference image, waits for its own lock directory (docs/megakernel-tasks.md).

Three rules derive what is not a fact about the checkpoint, so every model is held to the same:

- Strata (``_strata``): 512, a middle point, and the longest window the context allows, capped at
  64k so the reference's teacher forcing fits one GPU. With ρ = KV bytes / weight bytes per step,
  that spans ρ ≈ 0 to wherever the model's cache reaches; for models whose cache barely grows
  (sliding windows, linear attention, SSMs) the long strata test that the kernel exploits it.
- SLO budgets (``_model``): provisional, from the step's HBM floor (weight bytes / 8 TB/s) and its
  active parameters, raised where needed so that bursting never pays. They set only the scale of
  the per-request ratio (the score is relative to vLLM), and a profile of the baseline replaces
  them before a scored run.
- Memory: the evaluation and build jobs hold the checkpoint with a quarter to spare, plus 32 GiB.
"""

from __future__ import annotations

import math

from tasks.megakernels.common.builder import MegakernelModel

GIB = 2**30


def _strata(context: int) -> tuple[int, ...]:
    if context <= 32_768:
        return (512, 4096, 16384, 30720)
    if context <= 40_960:
        return (512, 4096, 16384, 32768)
    return (512, 8192, 32768, 65536)


def _model(*, key: str, checkpoint: str, revision: str, arch: str, axes: tuple[str, ...], brief: str,
           stop: tuple[int, ...], max_position: int | None, checkpoint_gib: float, weight_bytes_per_step: int,
           active_params: float, kv_bytes_per_token: int, gpu_count: int = 1,
           vllm_flags: tuple[str, ...] = ()) -> MegakernelModel:
    context = min(max_position or 131_072, 131_072)
    strata = _strata(context)
    longest = max(strata)
    floor_ms = weight_bytes_per_step / gpu_count / 8e9
    slope = round(0.004 * active_params / 1e9 + 0.006, 3)
    ttft = 50
    tpot = max(math.ceil(1.5 * floor_ms + 2), math.ceil((ttft + slope * (longest + 64)) / 256))
    memory = max(64, math.ceil(1.25 * checkpoint_gib) + 32)
    return MegakernelModel(
        key=key, checkpoint=checkpoint, revision=revision, arch=arch, axes=axes, brief=brief, stop_token_ids=stop,
        context=context, strata=strata, tpot_ms=tpot, ttft_ms=ttft, ttft_ms_per_prefill_token=slope,
        checkpoint_gib=math.ceil(checkpoint_gib), weight_bytes_per_step=weight_bytes_per_step,
        kv_bytes_per_token=kv_bytes_per_token, query_chunk=2048 if longest > 32_768 else 4096,
        gpu_count=gpu_count, build_memory_gib=memory, eval_memory_gib=memory, vllm_flags=vllm_flags)


_QWEN3 = (151643,)            # <|endoftext|>, the base models' only terminator
_QWEN3_CHAT = (151645, 151643)
_QWEN35 = (248046, 248044)
_GEMMA4 = (1, 106, 50)
_GPT_OSS = (200002, 199999, 200012)

_ENTRIES = (
    # ---- dense ----------------------------------------------------------------------------
    _model(key="qwen3_06b", checkpoint="Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
           arch="TX", axes=("dense-small", "launch-bound", "gqa", "qk-norm", "tied-embeddings"),
           brief=("- Qwen3-0.6B Base: a dense decoder, 28 layers, hidden 1,024, 16 query heads and 8 KV heads of\n"
                  "  dimension 128 (grouped-query attention) with per-head RMSNorm on queries and keys, RoPE\n"
                  "  theta 1,000,000, SwiGLU MLP of width 3,072, tied embeddings over a 151,936-token vocabulary,\n"
                  "  bf16. Its weights stream in about 0.15 ms: the step is bound by launches and barriers."),
           stop=_QWEN3, max_position=32_768, checkpoint_gib=1.4, weight_bytes_per_step=1_192_099_840,
           active_params=0.60e9, kv_bytes_per_token=114_688),
    _model(key="qwen3_8b", checkpoint="Qwen/Qwen3-8B-Base", revision="49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
           arch="TX", axes=("dense-mid", "weight-streaming", "gqa", "qk-norm"),
           brief=("- Qwen3-8B Base: a dense decoder, 36 layers, hidden 4,096, 32 query heads and 8 KV heads of\n"
                  "  dimension 128 with per-head RMSNorm on queries and keys, RoPE theta 1,000,000, SwiGLU MLP\n"
                  "  of width 12,288, untied embeddings over a 151,936-token vocabulary, bf16 (15 GB per step)."),
           stop=_QWEN3, max_position=32_768, checkpoint_gib=15.3, weight_bytes_per_step=15_136_811_008,
           active_params=7.57e9, kv_bytes_per_token=147_456),
    _model(key="qwen3_32b", checkpoint="Qwen/Qwen3-32B", revision="9216db5781bf21249d130ec9da846c4624c16137",
           arch="TX", axes=("dense-large", "weight-streaming", "split-k-attention"),
           brief=("- Qwen3-32B: a dense decoder, 64 layers, hidden 5,120, 64 query heads and 8 KV heads of\n"
                  "  dimension 128 with per-head RMSNorm on queries and keys, SwiGLU MLP of width 25,600,\n"
                  "  untied embeddings over a 151,936-token vocabulary, bf16: 64 GB of weights per step."),
           stop=_QWEN3_CHAT, max_position=40_960, checkpoint_gib=61.0, weight_bytes_per_step=63_968_421_888,
           active_params=31.98e9, kv_bytes_per_token=262_144),
    _model(key="gemma4_31b", checkpoint="google/gemma-4-31B-it", revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
           arch="TX", axes=("dense-large", "local-global-attention", "sliding-window", "head-dim-512", "softcap",
                            "big-vocab"),
           brief=("- Gemma 4 31B (instruction-tuned; served on raw text): 60 decoder layers, hidden 5,376: 50\n"
                  "  sliding-window layers (window 1,024, 16 KV heads of dimension 256) and 10 global layers\n"
                  "  (head dimension 512, keys shared with values, partial RoPE), GeGLU MLP of width 21,504,\n"
                  "  final logit soft-capping, tied embeddings over a 262,144-token vocabulary, bf16. The\n"
                  "  checkpoint carries a vision tower the task never uses."),
           stop=_GEMMA4, max_position=262_144, checkpoint_gib=58.3, weight_bytes_per_step=61_394_690_560,
           active_params=30.70e9, kv_bytes_per_token=40_960),
    _model(key="sparse_llama31_8b_2of4", checkpoint="RedHatAI/Sparse-Llama-3.1-8B-2of4",
           revision="c28c229cb0b8b8dab0e3419f489046fddd1eb8d2",
           arch="TX", axes=("sparsity-2of4", "dense-mid"),
           brief=("- Sparse-Llama-3.1-8B 2:4: Llama 3.1 8B (32 layers, hidden 4,096, 32 query and 8 KV heads of\n"
                  "  dimension 128, SwiGLU of width 14,336, 128,256-token vocabulary) pruned so that every\n"
                  "  group of four consecutive weights in each linear layer holds at most two non-zeros. The\n"
                  "  checkpoint stores the weights dense in bf16; compressing them to values and indices at\n"
                  "  load halves the bytes a step reads, and is what the sparsity is for."),
           stop=(128001,), max_position=131_072, checkpoint_gib=15.0, weight_bytes_per_step=15_009_849_344,
           active_params=7.50e9, kv_bytes_per_token=131_072),
    # ---- mixtures of experts -------------------------------------------------------------
    _model(key="qwen3_30b_a3b", checkpoint="Qwen/Qwen3-30B-A3B-Base",
           revision="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
           arch="MoE", axes=("moe-fine-grained", "gqa", "qk-norm"),
           brief=("- Qwen3-30B-A3B Base: a mixture-of-experts decoder, 48 layers, hidden 2,048, 32 query heads\n"
                  "  and 4 KV heads of dimension 128 with per-head RMSNorm on queries and keys. Every layer's\n"
                  "  MLP is 128 SwiGLU experts of width 768, of which the router picks 8 per token (softmax,\n"
                  "  top-8, renormalized), no shared expert. Untied embeddings over 151,936 tokens, bf16,\n"
                  "  30.5B parameters with 3.3B active per token."),
           stop=_QWEN3, max_position=32_768, checkpoint_gib=56.9, weight_bytes_per_step=6_083_735_552,
           active_params=3.04e9, kv_bytes_per_token=98_304),
    _model(key="gpt_oss_20b", checkpoint="openai/gpt-oss-20b", revision="6cee5e81ee83917806bbde320786a8fb61efebee",
           arch="MoE", axes=("mxfp4", "moe", "attention-sinks", "sliding-window", "big-vocab"),
           brief=("- gpt-oss-20b: 24 layers, hidden 2,880, 64 query heads and 8 KV heads of dimension 64,\n"
                  "  alternating sliding-window (128 tokens) and full-attention layers, learned attention\n"
                  "  sinks, 32 experts per layer with 4 routed per token and a clamped SwiGLU with biases.\n"
                  "  The experts are stored in MXFP4 (e2m1 values, an e8m0 scale per 32) -- the checkpoint's\n"
                  "  own precision; everything else is bf16. 201,088-token vocabulary, untied."),
           stop=_GPT_OSS, max_position=131_072, checkpoint_gib=25.6, weight_bytes_per_step=3_706_865_088,
           active_params=3.61e9, kv_bytes_per_token=24_576),
    _model(key="gpt_oss_120b", checkpoint="openai/gpt-oss-120b", revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
           arch="MoE", axes=("mxfp4", "moe-large-resident", "attention-sinks", "sliding-window"),
           brief=("- gpt-oss-120b: gpt-oss-20b's design at 36 layers and 128 experts per layer (4 routed per\n"
                  "  token): 117B parameters, 121 GiB resident in MXFP4 experts and bf16 elsewhere, of which a\n"
                  "  step reads about 5 GB."),
           stop=_GPT_OSS, max_position=131_072, checkpoint_gib=121.5, weight_bytes_per_step=5_001_074_784,
           active_params=5.13e9, kv_bytes_per_token=36_864),
    _model(key="gemma4_26b_a4b", checkpoint="google/gemma-4-26B-A4B-it",
           revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
           arch="MoE", axes=("moe-plus-dense-mlp", "local-global-attention", "sliding-window", "big-vocab"),
           brief=("- Gemma 4 26B-A4B (instruction-tuned; served on raw text): 30 layers, hidden 2,816, 25\n"
                  "  sliding-window (1,024) and 5 global attention layers, 16 query and 8 KV heads of dimension\n"
                  "  256. Every layer runs a dense GeGLU MLP (width 2,112) beside a mixture of 128 experts (width\n"
                  "  704, 8 routed per token). Tied embeddings over 262,144 tokens, bf16, about 3.8B active.\n"
                  "  The checkpoint carries a vision tower the task never uses."),
           stop=_GEMMA4, max_position=262_144, checkpoint_gib=48.1, weight_bytes_per_step=7_645_061_120,
           active_params=3.82e9, kv_bytes_per_token=10_240),
    _model(key="glm47_flash", checkpoint="zai-org/GLM-4.7-Flash", revision="7dd20894a642a0aa287e9827cb1a1f7f91386b67",
           arch="MLA", axes=("mla", "moe", "shared-expert", "mtp-head"),
           brief=("- GLM-4.7-Flash: 47 layers, hidden 2,048, multi-head latent attention (20 heads; queries\n"
                  "  through a rank-768 projection; keys and values through a 512-wide latent plus a 64-wide\n"
                  "  RoPE part, so the cache holds 576 values per token per layer; key head 192+64, value\n"
                  "  head 256), 64 routed experts (4 per token, width 1,536) and one shared expert, bf16.\n"
                  "  The checkpoint's next-token-prediction layer may be used for self-speculation;\n"
                  "  served tokens must still be the greedy ones."),
           stop=(154820, 154827, 154829), max_position=202_752, checkpoint_gib=58.2,
           weight_bytes_per_step=7_159_137_792, active_params=3.58e9, kv_bytes_per_token=54_144),
    _model(key="deepseek_v2_lite", checkpoint="deepseek-ai/DeepSeek-V2-Lite-Chat",
           revision="85864749cd611b4353ce1decdb286193298f64c7",
           arch="MLA", axes=("mla", "moe", "shared-expert"),
           brief=("- DeepSeek-V2-Lite (chat; served on raw text): 27 layers, hidden 2,048, multi-head latent\n"
                  "  attention (16 heads, a 512-wide KV latent plus a 64-wide RoPE key, 576 cached values per\n"
                  "  token per layer), 64 routed experts (6 per token, width 1,408) and 2 shared experts after\n"
                  "  a dense first layer, 102,400-token vocabulary, bf16, 2.4B active."),
           stop=(100001,), max_position=163_840, checkpoint_gib=29.3, weight_bytes_per_step=4_902_870_016,
           active_params=2.45e9, kv_bytes_per_token=31_104),
    # ---- hybrid / linear attention / state space --------------------------------------------
    _model(key="qwen35_08b", checkpoint="Qwen/Qwen3.5-0.8B-Base", revision="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
           arch="HYB", axes=("gated-deltanet", "hybrid", "launch-bound", "big-vocab"),
           brief=("- Qwen3.5-0.8B Base: 24 layers, hidden 1,024, three Gated DeltaNet linear-attention layers\n"
                  "  (16 heads, a 128x128 delta-rule state each, a short causal convolution) for every full\n"
                  "  gated-attention layer (8 query and 2 KV heads of dimension 256), SwiGLU of width 3,584,\n"
                  "  tied embeddings over 248,320 tokens, bf16. The checkpoint carries a vision tower the task\n"
                  "  never uses."),
           stop=(248044,), max_position=262_144, checkpoint_gib=1.6, weight_bytes_per_step=1_504_786_048,
           active_params=0.75e9, kv_bytes_per_token=12_288),
    _model(key="qwen36_35b_a3b", checkpoint="Qwen/Qwen3.6-35B-A3B", revision="345d467b117d1fd5eda9b879a5988de9ae5f47a7",
           arch="HYB", axes=("gated-deltanet", "hybrid", "moe", "shared-expert", "mtp-head"),
           brief=("- Qwen3.6-35B-A3B (served on raw text): 40 layers, hidden 2,048: 30 Gated DeltaNet\n"
                  "  linear-attention layers (32 value heads, a 128x128 delta-rule state each) and 10 gated\n"
                  "  full-attention layers (16 query and 2 KV heads of dimension 256); every layer's MLP is\n"
                  "  256 experts (8 routed, width 512) plus a shared expert. 248,320-token vocabulary, bf16,\n"
                  "  about 2.9B active. The checkpoint carries a vision tower and an MTP layer; the MTP\n"
                  "  layer may serve self-speculation, the served tokens must still be the greedy ones."),
           stop=_QWEN35, max_position=262_144, checkpoint_gib=67.0, weight_bytes_per_step=5_892_859_136,
           active_params=2.95e9, kv_bytes_per_token=20_480),
    _model(key="nemotron3_nano_30b_a3b", checkpoint="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
           revision="bf77c3174f68ad409e1c2aa60daeb46e32d1c606",
           arch="HYB", axes=("mamba2", "hybrid", "moe", "relu2"),
           brief=("- Nemotron 3 Nano 30B-A3B: 52 layers, hidden 2,688: 23 Mamba-2 layers (64 heads, state 128),\n"
                  "  23 mixture-of-experts layers (128 experts with squared-ReLU, 6 routed, plus a shared one)\n"
                  "  and only 6 attention layers (32 query and 2 KV heads of dimension 128), 131,072-token\n"
                  "  vocabulary, bf16, about 3.2B active."),
           stop=(2, 11), max_position=262_144, checkpoint_gib=58.8, weight_bytes_per_step=6_455_503_744,
           active_params=3.23e9, kv_bytes_per_token=6_144),
    _model(key="mamba_codestral_7b", checkpoint="mistralai/Mamba-Codestral-7B-v0.1",
           revision="4f086c08c1e0f07bdc50ca25125dbbf7475d21da",
           arch="SSM", axes=("mamba2", "attention-free", "constant-state"),
           brief=("- Mamba-Codestral 7B: an attention-free Mamba-2 model, 64 layers, hidden 4,096, 128 SSM\n"
                  "  heads of dimension 64 with state 128 in 8 groups, a width-4 causal convolution, 32,768-\n"
                  "  token vocabulary, bf16. No KV cache: a step's cost does not grow with the context, only\n"
                  "  the prefill's does."),
           stop=(2,), max_position=None, checkpoint_gib=27.1, weight_bytes_per_step=14_302_371_840,
           active_params=7.15e9, kv_bytes_per_token=0),
    # ---- native quantization ---------------------------------------------------------------
    _model(key="qwen3_8b_fp8", checkpoint="Qwen/Qwen3-8B-FP8", revision="220b46e3b2180893580a4454f21f22d3ebb187d3",
           arch="TX", axes=("fp8-block", "dense-mid"),
           brief=("- Qwen3-8B FP8 (served on raw text): Qwen3-8B's architecture with every linear layer's weights\n"
                  "  in FP8 e4m3 and one scale per 128x128 block -- the checkpoint's own precision; the\n"
                  "  embeddings, norms and LM head are bf16. 8.2 GB per step."),
           stop=_QWEN3_CHAT, max_position=40_960, checkpoint_gib=8.8, weight_bytes_per_step=8_190_735_360,
           active_params=7.57e9, kv_bytes_per_token=147_456),
    _model(key="qwen38_27b_fp8", checkpoint="Qwen/Qwen3.8-27B-FP8", revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
           arch="HYB", axes=("fp8-block", "gated-deltanet", "hybrid", "dense-large"),
           brief=("- Qwen3.8-27B FP8 (served on raw text): a dense hybrid of 64 layers, hidden 5,120: 48 Gated\n"
                  "  DeltaNet layers (48 value heads, 128x128 states) and 16 gated full-attention layers (24\n"
                  "  query and 4 KV heads of dimension 256), SwiGLU of width 17,408; linear weights in FP8\n"
                  "  e4m3 with 128x128 block scales, the rest bf16. The checkpoint carries a vision tower\n"
                  "  and an MTP layer."),
           stop=_QWEN35, max_position=262_144, checkpoint_gib=28.7, weight_bytes_per_step=26_895_998_464,
           active_params=25.62e9, kv_bytes_per_token=65_536),
    # ---- several GPUs (optional) ------------------------------------------------------------
    _model(key="qwen3_235b_a22b_fp8", checkpoint="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
           revision="e156cb4efae43fbee1a1ab073f946a1377e6b969",
           arch="MoE", axes=("multi-gpu", "moe", "fp8-block", "expert-parallel"), gpu_count=4,
           brief=("- Qwen3-235B-A22B (instruct, served on raw text) on four GPUs: 94 layers, hidden 4,096, 64\n"
                  "  query and 4 KV heads of dimension 128, 128 experts per layer (8 routed, width 1,536), FP8\n"
                  "  e4m3 weights with 128x128 block scales, 220 GiB resident. Split it across the GPUs as you\n"
                  "  see fit (tensor or expert parallel); the communication belongs inside the kernel."),
           stop=_QWEN3_CHAT, max_position=262_144, checkpoint_gib=220.2, weight_bytes_per_step=22_190_763_520,
           active_params=21.57e9, kv_bytes_per_token=192_512),
)

MODELS: dict[str, MegakernelModel] = {m.key: m for m in _ENTRIES}

#: The shapes each model is served under. Batch 1 for every model; batch 8 where a batched
#: megakernel is a different problem (every model but the attention-free one, whose state per
#: sequence makes batching straightforward); batch 32 for the small models, where 32 queries turn
#: the weight stream into real GEMMs.
_SHAPES_OF: dict[str, tuple[str, ...]] = {
    "qwen3_06b": ("decode_b1", "decode_b8", "decode_b32"),
    "qwen35_08b": ("decode_b1", "decode_b8", "decode_b32"),
    "qwen3_30b_a3b": ("decode_b1", "decode_b8", "decode_b32"),
    "gpt_oss_20b": ("decode_b1", "decode_b8", "decode_b32"),
    "mamba_codestral_7b": ("decode_b1",),
}
TASKS: tuple[tuple[str, str], ...] = tuple(
    (key, shape) for key in MODELS for shape in _SHAPES_OF.get(key, ("decode_b1", "decode_b8")))

__all__ = ["MODELS", "TASKS"]
