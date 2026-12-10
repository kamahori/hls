# Megakernel lineup (proposal)

A deliberately over-complete list to prune from. Each row is a model directory (`tasks/megakernels/<model>/`); each config is a task directory under it. Checkpoint facts were read from the Hugging Face API on 2026-12-09; the survey behind it is in [megakernel-catalog.md](megakernel-catalog.md).

- **Serve tasks:** 93 models, 519 configs. End-to-end greedy serving through the existing chat contract.
- **Layer tasks:** 15 models too big for one GPU, 120 configs. One real decoder layer as a megakernel.
- **Non-LLM:** 39 models. Each domain needs its own contract.
- **Vendors:** 61. Qwen/Alibaba accounts for 9 of the 93 serve models.

## Config grammar

A serve config is `<weights>[_<draft>]_b<B>_s<L>`:
- `<weights>`: the checkpoint's precision, or a variant checkpoint (`fp8`, `w8a8`, `w4a16`, `awq`, `int4`, `nvfp4`, `2of4`, `2of4_fp8`, `sparse_attn`).
- `<draft>`: a second checkpoint mounted for speculative decoding (`eagle3`, `dflash`, `dspark`, `mtp`, `assistant`, `draftNb`) or a LoRA adapter (`lora_*`). Greedy speculation is lossless, so the token gate is unchanged; the draft only changes what is fast.
- `b<B>`: requests in flight (closed loop): 1, 8, 32 or 128.
- `s<L>`: prompt-length band: `s2k` = 256–2k, `s32k` = 16k–32k, `s128k` = 64k–128k (only where the context allows).

Grid by tier: launch-bound tiny models (`xs`) get b1–b128 at 2k, b1/b8 at 32k and b1 at 128k. Mid models (`m`) drop b128. Models that fill most of a GPU (`l`) get b1/b8 at 2k and b1 at 32k. Multi-GPU (`mg-N`) gets b1/b8 at 2k. Every variant checkpoint gets b1 and b8 at 2k. Diffusion LMs and encoder-decoders get b1/b8 at 2k only.

Status says what each model waits for in the current HLS image (vLLM 0.22.1, transformers 5.13.1): `ready`, `transformers ≥ X`, `remote code`, a quantization library, or `vLLM main only` (the architecture is in vLLM's main-branch registry but wasn't checked against the pinned 0.22.1). `no vLLM baseline` needs another baseline server.

## Serve tasks

### Dense

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `gemma3_270m` | Google | `google/gemma-3-270m-it` @ ac82b4e82054 | xs | 5:1 SWA 512 / global, MQA head dim 256; the 262k-vocab LM head is ~63% of the weights | 6 | – | ready |
| `smollm2_360m` | Hugging Face | `HuggingFaceTB/SmolLM2-360M-Instruct` @ a10cc1512eab | xs | hidden 960 with 15 query / 5 KV heads: shapes that don't tile by 16 | 4 | – | ready |
| `qwen3_06b` | Alibaba | `Qwen/Qwen3-0.6B` @ c1899de289a0 | xs | QK-norm GQA, 28 layers: the launch-bound baseline | 6 | – | ready |
| `ernie45_03b` | Baidu | `baidu/ERNIE-4.5-0.3B-PT` @ b565cf6caebd | xs | 0.36B dense, 103k vocab | 7 | – | ready |
| `llama32_1b` | Meta | `meta-llama/Llama-3.2-1B-Instruct` @ 9213176726f5 | xs | GQA 8 KV heads, tied embeddings, llama3 RoPE scaling | 7 | – | ready |
| `smollm3_3b` | Hugging Face | `HuggingFaceTB/SmolLM3-3B` @ a07cc9a04f16 | m | NoPE on every 4th layer | 5 | – | ready |
| `tiny_aya_3b` | Cohere | `CohereLabs/tiny-aya-global` @ 4694bd755a1e | m | parallel attention+FFN block, 3:1 SWA 4096, 262k tied vocab | 6 | – | vLLM main only (unpinned) |
| `phi4_mini` | Microsoft | `microsoft/Phi-4-mini-instruct` @ cfbefacb9925 | m | partial RoPE (75%), fused QKV, 200k vocab | 6 | – | ready |
| `afm_45b` | Arcee | `arcee-ai/AFM-4.5B` @ e84d19711eca | m | non-gated ReLU² MLP, 20 query / 4 KV heads | 5 | – | vLLM main only (unpinned) |
| `domyn_edge_4b` | Domyn | `domyn/Domyn-Edge-SFT` @ d4b028edf7fc | m | per-layer head sizes: RoPE SWA 1024 at head dim 64, NoPE global at head dim 256 | 6 | – | remote code; vLLM main only (unpinned) |
| `motif_26b` | Motif | `Motif-Technologies/Motif-2.6B` @ 5b901f07cdec | m | PolyNorm activation + differential attention | 3 | – | vLLM main only (unpinned) |
| `gemma4_e4b` | Google | `google/gemma-4-E4B-it` @ 4ecc2ba63bca | m | per-layer embeddings streamed every token, KV shared across layers | 6 | – | ready |
| `llama31_8b` | Meta | `meta-llama/Llama-3.1-8B-Instruct` @ 0e9e39f249a1 | m | the reference GQA decoder; carries the quantization and sparsity ladder | 22 | `fp8` (RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8), `w8a8` (RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8), `w4a16` (RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16), `nvfp4` (RedHatAI/Llama-3.1-8B-Instruct-NVFP4), `2of4` (RedHatAI/Sparse-Llama-3.1-8B-2of4), `2of4_fp8` (RedHatAI/Sparse-Llama-3.1-8B-gsm8k-2of4-FP8-dynamic), `eagle3` (RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3), `draft1b` (meta-llama/Llama-3.2-1B-Instruct) | ready |
| `qwen3_8b` | Alibaba | `Qwen/Qwen3-8B` @ b968826d9c46 | m | carries the speculative-decoding ladder | 19 | `fp8` (Qwen/Qwen3-8B-FP8), `awq` (Qwen/Qwen3-8B-AWQ), `nvfp4` (nvidia/Qwen3-8B-NVFP4), `eagle3` (RedHatAI/Qwen3-8B-speculator.eagle3), `dflash` (z-lab/Qwen3-8B-DFlash-b16), `dspark` (deepseek-ai/dspark_qwen3_8b_block7), `draft06b` (Qwen/Qwen3-0.6B) | ready |
| `ministral3_8b` | Mistral | `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ fb3313d27dd7 | m | interleaved SWA, 256k context | 6 | – | ready |
| `gemma2_9b` | Google | `google/gemma-2-9b-it` @ 11c9b309abf7 | m | attention and final-logit soft-capping, alternating SWA 4096 | 3 | – | ready |
| `apertus_8b` | Swiss AI | `swiss-ai/Apertus-8B-Instruct-2509` @ b946d40447b2 | m | xIELU non-gated MLP, QK-norm | 5 | – | vLLM main only (unpinned) |
| `starcoder2_7b` | BigCode | `bigcode/starcoder2-7b` @ bb9afde76d79 | m | LayerNorm + biases + GELU, SWA 4096 on every layer, 4 KV heads | 3 | – | vLLM main only (unpinned) |
| `command_r7b` | Cohere | `CohereLabs/c4ai-command-r7b-12-2024` @ 4f3d0aa6856e | m | parallel block, 3:1 SWA / NoPE global, 256k vocab | 6 | – | transformers ≥ 5.14.1; vLLM main only (unpinned) |
| `mimo_7b` | Xiaomi | `XiaomiMiMo/MiMo-7B-RL` @ 732bc55e9159 | m | built-in MTP head | 7 | `mtp` (XiaomiMiMo/MiMo-7B-RL) | remote code |
| `phi4_14b` | Microsoft | `microsoft/phi-4` @ 2db69c1c3e91 | m | 14B dense, fused QKV and gate-up | 3 | – | ready |
| `hyperclovax_14b` | Naver | `naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` @ 9b74e35d4c7e | m | Peri-LN (norms before and after each sublayer), muP multipliers | 6 | – | vLLM main only (unpinned) |
| `solar_pro_22b` | Upstage | `upstage/solar-pro-preview-instruct` @ dd4bcf7006df | l | 64 layers with cross-layer skip connections, SWA 2047 | 2 | – | vLLM main only (unpinned) |
| `gemma4_31b` | Google | `google/gemma-4-31B-it` @ 842da3794eaa | l | local/global, head dim 512 on global layers | 7 | `fp8` (RedHatAI/gemma-4-31B-it-FP8-block), `assistant` (google/gemma-4-31B-it-assistant) | ready |
| `muse_glimmer_30b` | Meta | `meta-models/Muse-Glimmer-30B` @ 1297fd7dfeac | l | 3:1 local 2048 / NoPE global, 2 KV heads, soft-capping, scaleless QK-norm | 3 | – | transformers ≥ 5.15.0; vLLM main only (unpinned) |
| `exaone4_32b` | LG AI | `LGAI-EXAONE/EXAONE-4.0-32B` @ a1d54d1c148c | l | 3:1 SWA 4096 / global, QK-norm, 40 query / 8 KV heads | 3 | – | vLLM main only (unpinned) |
| `qwen3_32b` | Alibaba | `Qwen/Qwen3-32B` @ 9216db5781bf | l | 64 layers; split-K attention at long context | 7 | `awq` (Qwen/Qwen3-32B-AWQ), `nvfp4` (nvidia/Qwen3-32B-FP4) | ready |
| `llama33_70b` | Meta | `meta-llama/Llama-3.3-70B-Instruct` @ 6f6073b42301 | l | 140 GB streamed per step on one GPU | 5 | `nvfp4` (nvidia/Llama-3.3-70B-Instruct-FP4) | ready |

### Natively low-bit

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `bitnet_2b` | Microsoft | `microsoft/bitnet-b1.58-2B-4T` @ 04c3b9ad9361 | xs | ternary weights with int8 activations, squared ReLU, sub-LN | 4 | – | no vLLM baseline; ternary in the reference image |
| `devstral_small2_24b` | Mistral | `mistralai/Devstral-Small-2-24B-Instruct-2512` @ d9ff3a2e073c | l | 24B dense shipped in FP8 | 3 | – | ready |
| `command_a_plus_w4a4` | Cohere | `CohereLabs/command-a-plus-05-2026-w4a4` @ ebd2d72c0f9a | l | 218B MoE in NVFP4 W4A4 (132 GB): 4-bit activations too | 3 | – | vLLM main only (unpinned); nvfp4 in the reference image |

### Mixture of experts

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `granite31_1b_a400m` | IBM | `ibm-granite/granite-3.1-1b-a400m-instruct` @ 0da7a48b0276 | xs | 32 experts top-8 at 400M active: pure launch overhead | 7 | – | ready |
| `smallthinker_4b_a06b` | PowerInfer | `PowerInfer/SmallThinker-4BA0.6B-Instruct` @ a24932bb880c | xs | ReGLU experts + NoPE/SWA mix, designed for sparse execution | 6 | – | remote code; no vLLM baseline |
| `zaya1_8b` | Zyphra | `Zyphra/ZAYA1-8B` @ 67d34da515b3 | m | compressed convolutional attention (CCA), top-1 of 16 experts with an MLP router | 6 | – | vLLM main only (unpinned) |
| `lfm25_8b_a1b` | Liquid AI | `LiquidAI/LFM2.5-8B-A1B` @ dd83f5cb02aa | m | short-conv hybrid + 32 experts top-4 | 5 | – | ready |
| `mellum2_12b_a25b` | JetBrains | `JetBrains/Mellum2-12B-A2.5B-Thinking` @ a7311550557e | m | 64 experts top-8, 3:1 SWA 1024 / YaRN global | 6 | – | vLLM main only (unpinned) |
| `gpt_oss_20b` | OpenAI | `openai/gpt-oss-20b` @ 6cee5e81ee83 | m | MXFP4 experts, attention sinks, alternating SWA 128 | 8 | `dflash` (z-lab/gpt-oss-20b-DFlash) | ready |
| `qwen3_30b_a3b` | Alibaba | `Qwen/Qwen3-30B-A3B-Instruct-2507` @ 0d7cf23991f4 | m | 128 fine-grained experts top-8 | 12 | `fp8` (Qwen/Qwen3-30B-A3B-Instruct-2507-FP8), `w4a16` (RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16), `nvfp4` (nvidia/Qwen3-30B-A3B-NVFP4) | ready |
| `gemma4_26b_a4b` | Google | `google/gemma-4-26B-A4B-it` @ 4d7ae4984b7d | m | MoE in parallel with a dense MLP in every layer | 10 | `nvfp4` (RedHatAI/gemma-4-26B-A4B-it-NVFP4), `assistant` (google/gemma-4-26B-A4B-it-assistant) | ready |
| `north_mini_code_30b` | Cohere | `CohereLabs/North-Mini-Code-1.0` @ d11e61a84261 | m | parallel attention and MoE, 128 experts sigmoid top-8, NoPE global | 6 | – | vLLM main only (unpinned) |
| `laguna_xs2_33b` | Poolside | `poolside/Laguna-XS.2` @ a397bde04501 | m | 256 experts top-8 + shared, SWA 512, per-layer head counts, gated attention | 6 | – | remote code; vLLM main only (unpinned) |
| `trinity_mini_26b` | Arcee | `arcee-ai/Trinity-Mini` @ e7fa016763d0 | m | 128 experts top-8 + shared, 3:1 SWA 2048, gated attention | 6 | – | vLLM main only (unpinned) |
| `flint_40b` | Recursive | `RecursiveSI/flint` @ 2a247be0c0ae | m | 256 experts top-6 + shared, learned attention sinks, NoPE global | 6 | – | vLLM main only (unpinned) |
| `ling_mini_20` | Ant Group | `inclusionAI/Ling-mini-2.0` @ a810f6416bc4 | m | 1/32 activation ratio (256 experts), sigmoid routing, MTP | 5 | – | remote code |
| `kolibri_78b` | Aleph Alpha | `Aleph-Alpha/Kolibri-1` @ 89dc958db810 | l | 384 experts top-6 + shared, 4:1 SWA, FP8 block-128 | 3 | – | transformers ≥ 5.20.0; vLLM main only (unpinned) |
| `gpt_oss_120b` | OpenAI | `openai/gpt-oss-120b` @ b5c939de8f75 | l | MXFP4, 128 experts resident, sinks | 5 | `eagle3` (nvidia/gpt-oss-120b-Eagle3-short-context) | ready |
| `glm45_air_fp8` | Zhipu | `zai-org/GLM-4.5-Air-FP8` @ f9a9c5acf5e5 | l | 106B FP8 MoE on one GPU, MTP | 5 | `mtp` (zai-org/GLM-4.5-Air-FP8) | ready |

### Latent attention (MLA) and MoE

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `instella_moe_16b` | AMD | `amd/Instella-MoE-16B-A3B-Think` @ 74d28c1a8425 | m | MLA with gated output, 64 experts top-6 + 2 shared | 5 | – | remote code; no vLLM baseline |
| `moonlight_16b_a3b` | Moonshot | `moonshotai/Moonlight-16B-A3B-Instruct` @ 4e735b07a89f | m | the DeepSeek-V3 block at small scale: MLA + sigmoid-routed MoE | 3 | – | ready |
| `deepseek_v2_lite` | DeepSeek | `deepseek-ai/DeepSeek-V2-Lite-Chat` @ 85864749cd61 | m | absorbed MLA, 64 experts + 2 shared | 6 | – | ready |
| `glm47_flash` | Zhipu | `zai-org/GLM-4.7-Flash` @ 7dd20894a642 | m | MLA + MoE + MTP head | 8 | `mtp` (zai-org/GLM-4.7-Flash) | ready |
| `longcat_flash_lite` | Meituan | `meituan-longcat/LongCat-Flash-Lite` @ b62b68827ead | l | shortcut MoE with 128 zero-compute experts, 30B n-gram embedding table, 2 MLA per layer | 5 | `sparse_attn` (meituan-longcat/LongCat-Flash-Lite-Sparse) | remote code; vLLM main only (unpinned) |

### Hybrid, linear attention

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `lfm25_350m` | Liquid AI | `LiquidAI/LFM2.5-350M` @ 9921cd4d82c0 | xs | 10 gated short-convolution + 6 GQA layers: conv state plus KV | 6 | – | ready |
| `granite40_h_1b` | IBM | `ibm-granite/granite-4.0-h-1b` @ d18cca4c121e | xs | 36 Mamba-2 + 4 NoPE attention layers, dense MLP | 7 | – | ready |
| `phi4_mini_flash` | Microsoft | `microsoft/Phi-4-mini-flash-reasoning` @ 1dff8163d28e | m | SambaY: Mamba + SWA 512 + gated memory units sharing one KV cache, differential attention | 6 | – | vLLM main only (unpinned) |
| `qwen35_08b` | Alibaba | `Qwen/Qwen3.5-0.8B` @ 2fc06364715b | xs | 3:1 Gated DeltaNet / gated attention | 7 | – | ready |
| `olmicro_27b` | AllenAI | `allenai/olmicro-2.7b-base` @ 7a7826f1f953 | m | 4:1 Gated DeltaNet / full attention, no positional encoding | 5 | – | remote code; no vLLM baseline |
| `lfm3_17b` | Liquid AI | `LiquidAI/LFM3-1.7B` @ f382538cba9c | xs | short-conv + SWA + global, sigmoid gates, sandwich norm | 7 | – | transformers ≥ 5.23.0 |
| `jamba_reasoning_3b` | AI21 | `ai21labs/AI21-Jamba-Reasoning-3B` @ 752437041425 | m | Mamba-1 + attention 7:1 | 6 | – | no vLLM baseline |
| `zamba2_7b` | Zyphra | `Zyphra/Zamba2-7B-Instruct` @ 3146688c5286 | m | Mamba-2 backbone + 2 shared attention blocks with per-use LoRA | 3 | – | ready |
| `falcon_h1_7b` | TII | `tiiuae/Falcon-H1-7B-Instruct` @ 41e72f27effb | m | attention and Mamba-2 heads in parallel inside every layer | 6 | – | ready |
| `olala_mini_7a1b` | OVHcloud | `OVHaiLLM/Olala-v1.0-mini-7A1B` @ 8528ab5107fb | m | Mamba-3 + differential attention + latent MoE (256 experts) | 5 | – | remote code; no vLLM baseline |
| `superapriel_15b` | ServiceNow | `ServiceNow-AI/SuperApriel-15B-Instruct` @ 7012e860ae4f | m | a different mixer per layer: attention / SWA / Gated DeltaNet / KDA | 5 | – | no vLLM baseline |
| `granite40_h_tiny` | IBM | `ibm-granite/granite-4.0-h-tiny` @ 791e0d3d28c8 | m | Mamba-2 + MoE, NoPE attention | 6 | – | ready |
| `ring_mini_linear_20` | Ant Group | `inclusionAI/Ring-mini-linear-2.0` @ 01e368418a49 | m | lightning (linear) attention hybrid MoE | 6 | – | remote code; no vLLM baseline |
| `nemotron3_nano_30b_a3b` | NVIDIA | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` @ bf77c3174f68 | m | Mamba-2 + MoE + squared ReLU | 10 | `fp8` (nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8), `nvfp4` (nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4) | ready |
| `qwen36_35b_a3b` | Alibaba | `Qwen/Qwen3.6-35B-A3B` @ 345d467b117d | m | Gated DeltaNet + 256 experts + MTP | 12 | `fp8` (Qwen/Qwen3.6-35B-A3B-FP8), `nvfp4` (RedHatAI/Qwen3.6-35B-A3B-NVFP4), `mtp` (Qwen/Qwen3.6-35B-A3B) | ready |
| `qwen4_35b_a3b` | Alibaba | `Qwen/Qwen4-35B-A3B` @ c93e56b88723 | m | DeltaNet + Qwen sparse attention + hyper-connections + n-gram embeddings | 8 | `fp8` (Qwen/Qwen4-35B-A3B-FP8) | transformers ≥ 5.26.0 |
| `kimi_linear_48b` | Moonshot | `moonshotai/Kimi-Linear-48B-A3B-Instruct` @ e1df551a4471 | l | 3:1 KDA / NoPE MLA, 256 experts | 3 | – | transformers ≥ 5.17.0 |
| `qwen38_27b` | Alibaba | `Qwen/Qwen3.8-27B` @ 37561816e66b | l | 27B dense DeltaNet hybrid | 13 | `fp8` (Qwen/Qwen3.8-27B-FP8), `int4` (RedHatAI/Qwen3.8-27B-INT4), `nvfp4` (nvidia/Qwen3.8-27B-NVFP4), `draft4b` (nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft), `lora_btl3` (badtheorylabs/BTL-3) | ready |
| `nemotron3_super_120b` | NVIDIA | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` @ ff433f5493e2 | l | LatentMoE + Mamba-2, NVFP4 (75 GB) | 3 | – | nvfp4 in the reference image |

### State-space

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `mamba_codestral_7b` | Mistral | `mistralai/Mamba-Codestral-7B-v0.1` @ 4f086c08c1e0 | m | attention-free Mamba-2 | 6 | – | ready |
| `falcon_mamba_7b` | TII | `tiiuae/falcon-mamba-7b-instruct` @ b250fc9399d1 | m | attention-free Mamba-1 selective scan | 6 | – | no vLLM baseline |

### Recurrent

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `rwkv7_7b` | RWKV | `RWKV/RWKV7-G1m-7.2B-20261130` @ 1343a51e9357 | m | RWKV-7 generalized delta rule, no KV cache | 5 | – | no vLLM baseline |
| `xlstm_7b` | NX-AI | `NX-AI/xLSTM-7b` @ 9dc507bd0939 | m | attention-free mLSTM (8 heads, head dim 512), FP32 checkpoint | 6 | – | no vLLM baseline |

### Looped / recurrent depth

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `inkling2_mini` | Thinking Machines | `thinkingmachines/Inkling-2-Mini` @ fcd43a4241eb | m | middle layers run 3 passes, learned relative-position bias, 128 experts, NVFP4 | 6 | – | vLLM main only (unpinned); nvfp4 in the reference image |
| `nemotron_dory_4b` | NVIDIA | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` @ ee517dd388a9 | m | a shared 20-block core run twice per token | 8 | `nvfp4` (nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4) | transformers ≥ 5.24.0 |
| `ouro_26b` | ByteDance | `ByteDance/Ouro-2.6B-Thinking` @ f1edd81e7ac4 | m | 4 recurrent-depth steps with an early-exit gate | 5 | – | remote code; vLLM main only (unpinned) |
| `nanbeige42_3b` | BOSS Zhipin | `Nanbeige/Nanbeige4.2-3B` @ b82e54bd6097 | m | 22 layers run twice + depth attention over hyper-connections | 6 | – | remote code; vLLM main only (unpinned) |

### Sparsity

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `turbosparse_mistral` | PowerInfer | `PowerInfer/TurboSparse-Mistral-Instruct` @ 12ded95c3270 | m | dReLU activation sparsity (~90% zero FFN neurons) with a predictor | 5 | – | remote code; no vLLM baseline |
| `minicpm4_8b` | OpenBMB | `openbmb/MiniCPM4-8B` @ bb2ae14cf59d | m | InfLLM-v2 trainable block-sparse attention | 5 | – | remote code |

### Encoder-decoder

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `nllb_600m` | Meta | `facebook/nllb-200-distilled-600M` @ f8d333a098d1 | xs | encoder-decoder: cross-attention every decode step | 0 | – | no vLLM baseline |

### Diffusion LMs

| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |
|---|---|---|---|---|---|---|---|
| `llada_8b` | GSAI | `GSAI-ML/LLaDA-8B-Instruct` @ 08b83a6feb34 | m | masked diffusion LM: bidirectional block denoising | 2 | – | denoising oracle (teacher forcing doesn't apply) |
| `diffusiongemma_26b` | Google | `google/diffusiongemma-26B-A4B-it` @ cd40195554d3 | m | block diffusion over a MoE | 2 | – | denoising oracle (teacher forcing doesn't apply) |

### Multi-GPU (optional)

| Model | Vendor | Checkpoint @ commit | GPUs | Distinctive | Configs | Status |
|---|---|---|---|---|---|---|
| `llama4_scout` | Meta | `meta-llama/Llama-4-Scout-17B-16E-Instruct` @ 92f3b1597a19 | 2 | iRoPE: chunked local + NoPE global, 16 experts top-1 + shared | 2 | ready |
| `minimax_m2` | MiniMax | `MiniMaxAI/MiniMax-M2` @ 2a6104622dd8 | 2 | 230B FP8 MoE, 10B active | 2 | ready |
| `mimo_v2_flash` | Xiaomi | `XiaomiMiMo/MiMo-V2-Flash` @ 7bcd25152243 | 2 | SWA 128 + sinks, 309B FP8 | 2 | ready |
| `deepseek_v4_flash` | DeepSeek | `deepseek-ai/DeepSeek-V4-Flash` @ 60d8d70770c6 | 2 | compressed attention + indexer, hyper-connections, FP4 experts | 2 | nvfp4 in the reference image |
| `mistral_small4_119b` | Mistral | `mistralai/Mistral-Small-4-119B-2603` @ 7ecb947bde38 | 2 | FP8 MoE, 6B active | 4 | ready |
| `ling3_flash` | Ant Group | `inclusionAI/Ling-3.0-flash` @ fcc60a52b34c | 2 | 5:1 KDA / MLA, 512 experts top-8 | 2 | remote code |
| `qwen3_235b_a22b_fp8` | Alibaba | `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` @ e156cb4efae4 | 4 | expert-parallel FP8 MoE | 2 | ready |
| `nemotron3_ultra` | NVIDIA | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` @ 02462641f13d | 4 | Mamba-2 + latent MoE 512 experts top-22, NVFP4 (352 GB) | 2 | nvfp4 in the reference image |
| `glm53_flash` | Zhipu | `zai-org/GLM-5.3-Flash` @ 46a050bec130 | 4 | KDA + DSA over MLA, 288 experts, FP8 | 2 | transformers ≥ 5.17.0 |

### Example: one model's task directories

```
tasks/megakernels/llama31_8b/bf16_b1_s2k/
tasks/megakernels/llama31_8b/bf16_b8_s2k/
tasks/megakernels/llama31_8b/bf16_b32_s2k/
tasks/megakernels/llama31_8b/bf16_b1_s32k/
tasks/megakernels/llama31_8b/bf16_b8_s32k/
tasks/megakernels/llama31_8b/bf16_b1_s128k/
tasks/megakernels/llama31_8b/fp8_b1_s2k/
tasks/megakernels/llama31_8b/fp8_b8_s2k/
tasks/megakernels/llama31_8b/w8a8_b1_s2k/
tasks/megakernels/llama31_8b/w8a8_b8_s2k/
tasks/megakernels/llama31_8b/w4a16_b1_s2k/
tasks/megakernels/llama31_8b/w4a16_b8_s2k/
tasks/megakernels/llama31_8b/nvfp4_b1_s2k/
tasks/megakernels/llama31_8b/nvfp4_b8_s2k/
tasks/megakernels/llama31_8b/2of4_b1_s2k/
tasks/megakernels/llama31_8b/2of4_b8_s2k/
tasks/megakernels/llama31_8b/2of4_fp8_b1_s2k/
tasks/megakernels/llama31_8b/2of4_fp8_b8_s2k/
tasks/megakernels/llama31_8b/bf16_eagle3_b1_s2k/
tasks/megakernels/llama31_8b/bf16_eagle3_b8_s2k/
tasks/megakernels/llama31_8b/bf16_draft1b_b1_s2k/
tasks/megakernels/llama31_8b/bf16_draft1b_b8_s2k/
```

## Layer tasks (models too big for one GPU)

The MegaMoE-style unit: one real decoder layer of a frontier model as a single megakernel on one GPU. The task ships that layer's real weights (sliced from the checkpoint) and inputs captured from a full-model run over the same PG-19 windows: the hidden state entering the layer and the KV cache / recurrent state it attends to. The output hidden state (and updated cache) must match the reference layer within a bf16 tolerance; the launch budget is one kernel per call. This needs a tensor-in/tensor-out contract in HLS: the chat contract and the token gate don't apply.

Configs per model: `layer_t1_s2k`, `layer_t8_s2k`, `layer_t64_s2k`, `layer_t1_s32k`, `layer_t8_s32k`, `attn_t64_s32k`, `moe_t256`, `moe_ep4_t256`.
- `layer_*`: a whole decoder layer (norm, attention, MoE/FFN, residuals). `t<T>` = tokens in the decode step (requests in flight), `s<L>` = KV length.
- `attn_*` / `moe_*`: just that block, to isolate attention at long context and the expert GEMMs at a large token count.
- `moe_ep4_t256`: the MoE block split expert-parallel over 4 GPUs, dispatch and combine included (optional, multi-GPU).
- Hybrid models (KDA/DeltaNet/Mamba with attention, or MoE alternating with dense) get the `layer_*` configs once per layer type.
- Models that are also served end to end on 4 GPUs (`glm53_flash`, `nemotron3_ultra`) appear in both lists.

| Model | Vendor | Checkpoint @ commit | Attention | FFN | Note |
|---|---|---|---|---|---|
| `deepseek_v32` | DeepSeek | `deepseek-ai/DeepSeek-V3.2` @ a7e62ac04ecb | MLA + DSA indexer | 256 experts top-8 + shared, FP8 | the reference frontier block |
| `kimi_k25` | Moonshot | `moonshotai/Kimi-K2.5` @ 94b44e57fb47 | MLA | 384 experts top-8, INT4 W4A16 g32 | 4-bit grouped experts at 1T scale |
| `glm53_flash` | Zhipu | `zai-org/GLM-5.3-Flash` @ 46a050bec130 | KDA / MLA + DSA | 288 experts, FP8 | two layer types; hyper-connections |
| `minimax_m3` | MiniMax | `MiniMaxAI/MiniMax-M3` @ 8f11016727d9 | block-sparse attention (top-16 of 128-token blocks) | 128 experts top-4 + shared | sparse attention at every layer |
| `qwen35_397b` | Alibaba | `Qwen/Qwen3.5-397B-A17B` @ 8472618112ab | Gated DeltaNet / gated attention | 512 experts top-10 + shared | hybrid at frontier scale |
| `llama4_maverick` | Meta | `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` @ 94125d2bd830 | iRoPE chunked / NoPE global | 128 experts top-1 + shared, FP8 channel | MoE alternating with dense layers |
| `nemotron3_ultra` | NVIDIA | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` @ 02462641f13d | Mamba-2 / NoPE GQA | latent MoE 512 experts top-22, NVFP4 | widest top-k in the lineup |
| `trinity_large` | Arcee | `arcee-ai/Trinity-Large-Thinking` @ 6d0ca02131d1 | 3:1 SWA 4096 / global | 256 experts top-4 + shared |  |
| `grok2` | xAI | `xai-org/grok-2` @ daf4395a80ad | GQA, logit soft-capping | 8 experts top-2 + residual MLP | coarse experts, 3 soft-caps |
| `step37_flash` | StepFun | `stepfun-ai/Step-3.7-Flash` @ 5f6244077ac6 | 3:1 SWA 512 / global, head-wise gate | 288 experts top-8, 3 MTP heads |  |
| `solar_open2` | Upstage | `upstage/Solar-Open2-250B` @ 9190fbe63a2a | KDA / NoPE gated GQA | 320 experts top-8 + shared |  |
| `hy3_preview` | Tencent | `tencent/Hy3-preview` @ 549c2b3a0fd5 | GQA + QK-norm | 192 experts top-8 + shared | plain block, the control |
| `motif3_beta` | Motif | `Motif-Technologies/Motif-3-Beta` @ ad36ceadd3ca | MLA-style differential attention, SWA 128 | 384 experts top-8 + shared, PolyNorm | mHC ×4 |
| `dots_llm1` | rednote | `rednote-hilab/dots.llm1.inst` @ d18d3ecfbb3c | MHA + QK-norm | 128 experts top-6 + 2 shared |  |
| `command_a_plus` | Cohere | `CohereLabs/command-a-plus-05-2026-bf16` @ 5fb6fde5fd12 | parallel block, 3:1 SWA / NoPE | 128 experts top-8 + 4 shared |  |

## Non-LLM models

Each domain needs its own contract, driver and verifier. Configs are listed per model; each becomes a task directory the same way.

| Model | Domain | Vendor | Checkpoint @ commit | Unit of work | Configs | Baseline | Correctness |
|---|---|---|---|---|---|---|---|
| `qwen3_embedding_06b` | Embedding | Alibaba | `Qwen/Qwen3-Embedding-0.6B` @ 97b0c614be4d | varlen forward + last-token pool + L2 | (B,L) = (1,32) (1,512) (32,128) (8,4096); bf16 / fp8 | vLLM embed / TEI | cosine ≥ 0.999, same top-10 |
| `bge_m3` | Embedding | BAAI | `BAAI/bge-m3` @ 5617a9f61b02 | bidirectional XLM-R + dense/sparse/ColBERT heads | (1,64) (32,256) (4,8192) | TEI | cosine + sparse rtol |
| `gte_modernbert` | Embedding | Alibaba | `Alibaba-NLP/gte-modernbert-base` @ e7f32e3c00f9 | ModernBERT: alternating local 128 / global, unpadded | (1,128) (64,512) (8,8192) | TEI | cosine ≥ 0.999 |
| `minilm_l6` | Embedding | sentence-transformers | `sentence-transformers/all-MiniLM-L6-v2` @ 1110a243fdf4 | 6-layer 384-wide BERT + mean pool: launch-bound | (1,32) (256,128) | TEI | cosine ≥ 0.999 |
| `qwen3_reranker_06b` | Reranker | Alibaba | `Qwen/Qwen3-Reranker-0.6B` @ e61197ed4502 | query-document prefill + yes/no logit | (1,1024) (32,1024) pairs | vLLM score | score rtol, same ranking |
| `siglip2_so400m` | Vision encoder | Google | `google/siglip2-so400m-patch14-384` @ e8e487298228 | ViT So400m, 729 tokens + MAP head | batch 1/32/256 | transformers | embedding cosine |
| `dinov2_large` | Vision encoder | Meta | `facebook/dinov2-large` @ 47b73eefe95e | ViT-L/14 with LayerScale | 224² / 518², batch 1/64 | transformers | feature rtol |
| `vjepa2_vitl` | Video encoder | Meta | `facebook/vjepa2-vitl-fpc64-256` @ b3c1679b7c34 | ViT-L tubelets, 3D RoPE over 64 frames | 16/64 frames, batch 1/8 | transformers | feature rtol |
| `qwen3_vl_2b` | VLM | Alibaba | `Qwen/Qwen3-VL-2B-Instruct` @ 89644892e4d8 | ViT prefill (DeepStack) + LM decode | 448² / 1344² image, 8-frame video, batch 1/8 | vLLM | teacher-forced tokens |
| `smolvlm2_22b` | VLM | Hugging Face | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` @ be92141c8d0c | SigLIP + pixel shuffle + SmolLM2 decode | 1/4 images, batch 1/8 | vLLM | teacher-forced tokens |
| `gemma3n_e4b` | VLM / audio | Google | `google/gemma-3n-E4B-it` @ c1221e9c62e3 | MatFormer + PLE + AltUp + LAuReL decode | text, image, audio prompts, batch 1 | vLLM | teacher-forced tokens |
| `florence2_large` | OCR / vision | Microsoft | `microsoft/Florence-2-large` @ 21a599d414c4 | DaViT + BART encoder-decoder | 768², caption / OCR / detection prompts | transformers | exact tokens |
| `deepseek_ocr` | OCR | DeepSeek | `deepseek-ai/DeepSeek-OCR` @ 9f30c71f441d | SAM+CLIP encoder + tiny-MoE decode | base and tiled, 1,000 tokens | vLLM | teacher-forced tokens + edit distance |
| `whisper_v3_turbo` | ASR | OpenAI | `openai/whisper-large-v3-turbo` @ 41f01f3fe87f | 4-layer decoder step with cross-attention over 1,500 frames | 30 s at batch 1/8, 64 tokens | vLLM | teacher-forced tokens + WER |
| `parakeet_tdt_06b` | ASR | NVIDIA | `nvidia/parakeet-tdt-0.6b-v3` @ 541d1f99c6b0 | FastConformer + data-dependent TDT loop | 5/30/120 s, batch 1 | NeMo | exact tokens and durations |
| `voxtral_mini_3b` | ASR / audio LM | Mistral | `mistralai/Voxtral-Mini-3B-2507` @ 3060fe34b35b | Whisper-style encoder + 4× adapter + 3B LM decode | 30 s / 5 min audio, batch 1/8 | vLLM | teacher-forced tokens |
| `qwen3_tts_06b` | TTS | Alibaba | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` @ 5d83992436ea | talker step + 15 sequential code-predictor steps per 80 ms frame | 1 s and 10 s, batch 1/4 | vLLM-Omni | exact codes under greedy |
| `orpheus_3b` | TTS | Canopy Labs | `canopylabs/orpheus-3b-0.1-ft` @ 4206a56e5a68 | Llama-3.2-3B emitting SNAC codes + SNAC decode | 1/8 streams | vLLM + SNAC | exact codes, waveform rtol |
| `kokoro_82m` | TTS | hexgrad | `hexgrad/Kokoro-82M` @ f3ff3571791e | whole non-autoregressive utterance + iSTFTNet vocoder | 20/100/400 phonemes | kokoro | waveform SNR |
| `musicgen_small` | Music | Meta | `facebook/musicgen-small` @ 4c8334b02c6e | T5 encoder + decoder over 4 interleaved EnCodec codebooks | 10 s, batch 1/4 | transformers | exact codes |
| `qwen25_omni_3b` | Omni | Alibaba | `Qwen/Qwen2.5-Omni-3B` @ f75b40e3da20 | thinker + talker + token2wav DiT | speech in / speech out, batch 1 | vLLM-Omni | exact tokens, waveform rtol |
| `flux2_klein_4b` | Image generation | Black Forest Labs | `black-forest-labs/FLUX.2-klein-4B` @ e7b7dc27f91d | one MMDiT step at 1024² | 512² / 1024² batch 1, 1024² batch 4, 4-step loop | diffusers | per-step velocity rtol, PSNR |
| `sana_sprint_16b` | Image generation | NVIDIA | `Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers` @ 19683c58b7ea | linear-attention DiT, 1-2 steps + DC-AE decode | 1024², 1/2/4 steps, batch 1/8 | diffusers | latent rtol, PSNR |
| `sdxl_turbo` | Image generation | Stability AI | `stabilityai/sdxl-turbo` @ 71153311d3db | UNet with cross-attention: 1-4 steps | 512², batch 1/8 | diffusers | latent rtol |
| `pixart_sigma` | Image generation | PixArt | `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` @ e102b3591cc8 | DiT with adaLN-single + T5 cross-attention | 1024², 20 steps | diffusers | per-step rtol |
| `wan21_13b` | Video generation | Alibaba | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` @ 0fad780a534b | video DiT step: 3D-RoPE self-attention over up to 32k tokens | 480×832 at 33/81 frames, CFG on/off | diffusers | per-step velocity rtol |
| `pi05` | Robotics VLA | Physical Intelligence | `lerobot/pi05_base` @ 22c30e5b34f9 | VLM prefix + 10 flow-matching steps over 50 action tokens | 1/2/3 cameras, 10 and 5 steps | lerobot | action MSE, per-step rtol |
| `pi0fast` | Robotics VLA | Physical Intelligence | `lerobot/pi0fast-base` @ 308eb844dabd | PaliGemma autoregressive over FAST DCT action tokens | 1/2 cameras | lerobot | exact action tokens |
| `smolvla` | Robotics VLA | Hugging Face | `lerobot/smolvla_base` @ 5e8d12a6e297 | 450M VLA, whole policy ~0.9 GB | 2/3 cameras | lerobot | action MSE |
| `gr00t_n15` | Robotics VLA | NVIDIA | `nvidia/GR00T-N1.5-3B` @ 869830fc749c | Eagle VLM + 16-layer DiT flow-matching action head | 1/2 cameras | Isaac-GR00T | action MSE |
| `openvla_7b` | Robotics VLA | OpenVLA | `openvla/openvla-7b` @ 47a0ec7fc4ec | DINOv2+SigLIP + Llama-2 emitting action tokens | 1 camera, batch 1/8 | vLLM | exact action tokens |
| `act_aloha` | Robotics policy | Hugging Face | `lerobot/act_aloha_sim_transfer_cube_human` @ 27aff44aa5fd | ResNet-18 + small CVAE transformer, chunk 100 | batch 1 | lerobot | action rtol |
| `diffusion_pusht` | Robotics policy | Hugging Face | `lerobot/diffusion_pusht` @ 046fc281b07d | ResNet-18 + 1D conv UNet, 100 DDPM steps | batch 1, 100/10 steps | lerobot | per-step rtol |
| `sam21_large` | Segmentation | Meta | `facebook/sam2.1-hiera-large` @ 665f8e2ad61c | prompt encoder + mask decoder; per-frame tracking step | 1/4/16 prompts; 100-frame video | sam2 | mask IoU ≥ 0.99 |
| `depth_anything_v2_s` | Depth | Depth Anything | `depth-anything/Depth-Anything-V2-Small-hf` @ 5426e4f0f365 | DINOv2-S + DPT head | 518², batch 1/16 | transformers | depth rtol |
| `rtdetr_v2_r50` | Detection | Baidu | `PekingU/rtdetr_v2_r50vd` @ 282494075698 | ResNet-50 + deformable-attention decoder | 640², batch 1/16 | transformers | box/score rtol |
| `chronos2` | Time series | Amazon | `amazon/chronos-2` @ 29ec3766d36d | one patched forward | context 512/2048/8192, 1 or 1,024 series | chronos-forecasting | quantile rtol |
| `timesfm25` | Time series | Google | `google/timesfm-2.5-200m-pytorch` @ 1d952420fba8 | patched decoder, 20 layers | context 512/16k, batch 1/1024 | timesfm | forecast rtol |
| `esm2_650m` | Protein | Meta | `biohub/esm2_t33_650M_UR50D` @ 08e4846e5371 | one encoder forward | L = 128/1024, batch 1/32 | transformers | logits rtol |

## Counts

- Serve: 93 models (84 single-GPU, 9 multi-GPU), 519 configs; 42 models are `ready` on the current image.
- Layer: 15 models × 8 = 120 configs.
- Non-LLM: 39 models.
- Distinct models: 145; vendors: 61.
