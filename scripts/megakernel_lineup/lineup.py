"""Render the proposed megakernel lineup (docs/megakernel-lineup.{md,csv}).

Usage: python scripts/megakernel_lineup/lineup.py [out_dir]   (default: docs/)
Edit the SERVE / LAYER / OTHER tables here and the config grids in configs.py, then rerun.

Three task kinds:
  serve  - end-to-end greedy serving through the existing HLS chat contract (fits 1 GPU, or N GPUs)
  layer  - one real decoder layer / block of a model too big for one GPU, tensor in -> tensor out
  other  - non-LLM models; each domain needs its own contract
"""
import csv, json, sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "docs"
sys.path.insert(0, str(HERE))
import configs as C
# Facts read from the Hugging Face API and config.json files on 2026-12-09 (trimmed to the repos used here).
_D = json.load(open(HERE / "lineup_data.json"))
SURVEY, EXTRA, DOC_SHAS = _D["survey"], _D["extra"], _D["doc_shas"]
TF_LOCK = (5, 13, 1)  # transformers in the HLS images
VLLM_MAIN = set(_D["vllm_main_archs"])  # vLLM main-branch registry
VLLM_PINNED = set(_D["vllm_pinned_archs"])  # architectures the pinned vLLM 0.22.1 serves
Q, SP, SPA, LORA = "quant", "spec", "sparse", "lora"

def ver(v):
    if not v: return None
    v = str(v).lstrip("v")
    nums = []
    for x in v.split(".")[:3]:
        d = "".join(ch for ch in x if ch.isdigit())
        if not d: break
        nums.append(int(d))
    return tuple(nums) if nums else None

# (key, vendor, family, tier, repo, axis, variants)
# family: dense | moe | mla | hybrid | ssm | rnn | looped | sparse | quant | enc-dec | diffusion-lm
# tier: xs (launch-bound) | m | l (big resident on one GPU) | mg-N (N GPUs)
SERVE = [
 # ---------------- dense, tiny / launch-bound
 ("gemma3_270m","Google","dense","xs","google/gemma-3-270m-it","5:1 SWA 512 / global, MQA head dim 256; the 262k-vocab LM head is ~63% of the weights",[]),
 ("smollm2_360m","Hugging Face","dense","xs","HuggingFaceTB/SmolLM2-360M-Instruct","hidden 960 with 15 query / 5 KV heads: shapes that don't tile by 16",[]),
 ("lfm25_350m","Liquid AI","hybrid","xs","LiquidAI/LFM2.5-350M","10 gated short-convolution + 6 GQA layers: conv state plus KV",[]),
 ("qwen3_06b","Alibaba","dense","xs","Qwen/Qwen3-0.6B","QK-norm GQA, 28 layers: the launch-bound baseline",[]),
 ("ernie45_03b","Baidu","dense","xs","baidu/ERNIE-4.5-0.3B-PT","0.36B dense, 103k vocab",[]),
 ("llama32_1b","Meta","dense","xs","meta-llama/Llama-3.2-1B-Instruct","GQA 8 KV heads, tied embeddings, llama3 RoPE scaling",[]),
 ("granite40_h_1b","IBM","hybrid","xs","ibm-granite/granite-4.0-h-1b","36 Mamba-2 + 4 NoPE attention layers, dense MLP",[]),
 ("bitnet_2b","Microsoft","quant","xs","microsoft/bitnet-b1.58-2B-4T","ternary weights with int8 activations, squared ReLU, sub-LN",[]),
 # ---------------- dense, small/mid
 ("smollm3_3b","Hugging Face","dense","m","HuggingFaceTB/SmolLM3-3B","NoPE on every 4th layer",[]),
 ("tiny_aya_3b","Cohere","dense","m","CohereLabs/tiny-aya-global","parallel attention+FFN block, 3:1 SWA 4096, 262k tied vocab",[]),
 ("phi4_mini","Microsoft","dense","m","microsoft/Phi-4-mini-instruct","partial RoPE (75%), fused QKV, 200k vocab",[]),
 ("phi4_mini_flash","Microsoft","hybrid","m","microsoft/Phi-4-mini-flash-reasoning","SambaY: Mamba + SWA 512 + gated memory units sharing one KV cache, differential attention",[]),
 ("afm_45b","Arcee","dense","m","arcee-ai/AFM-4.5B","non-gated ReLU² MLP, 20 query / 4 KV heads",[]),
 ("domyn_edge_4b","Domyn","dense","m","domyn/Domyn-Edge-SFT","per-layer head sizes: RoPE SWA 1024 at head dim 64, NoPE global at head dim 256",[]),
 ("motif_26b","Motif","dense","m","Motif-Technologies/Motif-2.6B","PolyNorm activation + differential attention",[]),
 ("gemma4_e4b","Google","dense","m","google/gemma-4-E4B-it","per-layer embeddings streamed every token, KV shared across layers",[]),
 ("llama31_8b","Meta","dense","m","meta-llama/Llama-3.1-8B-Instruct","the reference GQA decoder; carries the quantization and sparsity ladder",[
   (Q,"fp8","RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8"),(Q,"w8a8","RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8"),
   (Q,"w4a16","RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16"),(Q,"nvfp4","RedHatAI/Llama-3.1-8B-Instruct-NVFP4"),
   (SPA,"sparse24","RedHatAI/Sparse-Llama-3.1-8B-2of4"),(SPA,"sparse24_fp8","RedHatAI/Sparse-Llama-3.1-8B-gsm8k-2of4-FP8-dynamic"),
   (SP,"eagle3","RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3"),(SP,"draft1b","meta-llama/Llama-3.2-1B-Instruct")]),
 ("qwen3_8b","Alibaba","dense","m","Qwen/Qwen3-8B","carries the speculative-decoding ladder",[
   (Q,"fp8","Qwen/Qwen3-8B-FP8"),(Q,"awq","Qwen/Qwen3-8B-AWQ"),(Q,"nvfp4","nvidia/Qwen3-8B-NVFP4"),
   (SP,"eagle3","RedHatAI/Qwen3-8B-speculator.eagle3"),(SP,"dflash","z-lab/Qwen3-8B-DFlash-b16"),
   (SP,"dspark","deepseek-ai/dspark_qwen3_8b_block7"),(SP,"draft06b","Qwen/Qwen3-0.6B")]),
 ("ministral3_8b","Mistral","dense","m","mistralai/Ministral-3-8B-Instruct-2512-BF16","interleaved SWA, 256k context",[]),
 ("gemma2_9b","Google","dense","m","google/gemma-2-9b-it","attention and final-logit soft-capping, alternating SWA 4096",[]),
 ("apertus_8b","Swiss AI","dense","m","swiss-ai/Apertus-8B-Instruct-2509","xIELU non-gated MLP, QK-norm",[]),
 ("starcoder2_7b","BigCode","dense","m","bigcode/starcoder2-7b","LayerNorm + biases + GELU, SWA 4096 on every layer, 4 KV heads",[]),
 ("command_r7b","Cohere","dense","m","CohereLabs/c4ai-command-r7b-12-2024","parallel block, 3:1 SWA / NoPE global, 256k vocab",[]),
 ("mimo_7b","Xiaomi","dense","m","XiaomiMiMo/MiMo-7B-RL","built-in MTP head",[(SP,"mtp","XiaomiMiMo/MiMo-7B-RL")]),
 ("phi4_14b","Microsoft","dense","m","microsoft/phi-4","14B dense, fused QKV and gate-up",[]),
 ("hyperclovax_14b","Naver","dense","m","naver-hyperclovax/HyperCLOVAX-SEED-Think-14B","Peri-LN (norms before and after each sublayer), muP multipliers",[]),
 ("solar_pro_22b","Upstage","dense","l","upstage/solar-pro-preview-instruct","64 layers with cross-layer skip connections, SWA 2047",[]),
 # ---------------- dense, large on one GPU
 ("devstral_small2_24b","Mistral","quant","l","mistralai/Devstral-Small-2-24B-Instruct-2512","24B dense shipped in FP8",[]),
 ("gemma4_31b","Google","dense","l","google/gemma-4-31B-it","local/global, head dim 512 on global layers",[
   (Q,"fp8","RedHatAI/gemma-4-31B-it-FP8-block"),(SP,"assistant","google/gemma-4-31B-it-assistant")]),
 ("muse_glimmer_30b","Meta","dense","l","meta-models/Muse-Glimmer-30B","3:1 local 2048 / NoPE global, 2 KV heads, soft-capping, scaleless QK-norm",[]),
 ("exaone4_32b","LG AI","dense","l","LGAI-EXAONE/EXAONE-4.0-32B","3:1 SWA 4096 / global, QK-norm, 40 query / 8 KV heads",[]),
 ("qwen3_32b","Alibaba","dense","l","Qwen/Qwen3-32B","64 layers; split-K attention at long context",[(Q,"awq","Qwen/Qwen3-32B-AWQ"),(Q,"nvfp4","nvidia/Qwen3-32B-FP4")]),
 ("llama33_70b","Meta","dense","l","meta-llama/Llama-3.3-70B-Instruct","140 GB streamed per step on one GPU",[(Q,"nvfp4","nvidia/Llama-3.3-70B-Instruct-FP4")]),
 # ---------------- MoE on one GPU
 ("granite31_1b_a400m","IBM","moe","xs","ibm-granite/granite-3.1-1b-a400m-instruct","32 experts top-8 at 400M active: pure launch overhead",[]),
 ("smallthinker_4b_a06b","PowerInfer","moe","xs","PowerInfer/SmallThinker-4BA0.6B-Instruct","ReGLU experts + NoPE/SWA mix, designed for sparse execution",[]),
 ("zaya1_8b","Zyphra","moe","m","Zyphra/ZAYA1-8B","compressed convolutional attention (CCA), top-1 of 16 experts with an MLP router",[]),
 ("lfm25_8b_a1b","Liquid AI","moe","m","LiquidAI/LFM2.5-8B-A1B","short-conv hybrid + 32 experts top-4",[]),
 ("mellum2_12b_a25b","JetBrains","moe","m","JetBrains/Mellum2-12B-A2.5B-Thinking","64 experts top-8, 3:1 SWA 1024 / YaRN global",[]),
 ("instella_moe_16b","AMD","mla","m","amd/Instella-MoE-16B-A3B-Think","MLA with gated output, 64 experts top-6 + 2 shared",[]),
 ("moonlight_16b_a3b","Moonshot","mla","m","moonshotai/Moonlight-16B-A3B-Instruct","the DeepSeek-V3 block at small scale: MLA + sigmoid-routed MoE",[]),
 ("deepseek_v2_lite","DeepSeek","mla","m","deepseek-ai/DeepSeek-V2-Lite-Chat","absorbed MLA, 64 experts + 2 shared",[]),
 ("gpt_oss_20b","OpenAI","moe","m","openai/gpt-oss-20b","MXFP4 experts, attention sinks, alternating SWA 128",[(SP,"dflash","z-lab/gpt-oss-20b-DFlash")]),
 ("qwen3_30b_a3b","Alibaba","moe","m","Qwen/Qwen3-30B-A3B-Instruct-2507","128 fine-grained experts top-8",[
   (Q,"fp8","Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"),(Q,"w4a16","RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16"),(Q,"nvfp4","nvidia/Qwen3-30B-A3B-NVFP4")]),
 ("gemma4_26b_a4b","Google","moe","m","google/gemma-4-26B-A4B-it","MoE in parallel with a dense MLP in every layer",[
   (Q,"nvfp4","RedHatAI/gemma-4-26B-A4B-it-NVFP4"),(SP,"assistant","google/gemma-4-26B-A4B-it-assistant")]),
 ("glm47_flash","Zhipu","mla","m","zai-org/GLM-4.7-Flash","MLA + MoE + MTP head",[(SP,"mtp","zai-org/GLM-4.7-Flash")]),
 ("north_mini_code_30b","Cohere","moe","m","CohereLabs/North-Mini-Code-1.0","parallel attention and MoE, 128 experts sigmoid top-8, NoPE global",[]),
 ("laguna_xs2_33b","Poolside","moe","m","poolside/Laguna-XS.2","256 experts top-8 + shared, SWA 512, per-layer head counts, gated attention",[]),
 ("trinity_mini_26b","Arcee","moe","m","arcee-ai/Trinity-Mini","128 experts top-8 + shared, 3:1 SWA 2048, gated attention",[]),
 ("flint_40b","Recursive","moe","m","RecursiveSI/flint","256 experts top-6 + shared, learned attention sinks, NoPE global",[]),
 ("ling_mini_20","Ant Group","moe","m","inclusionAI/Ling-mini-2.0","1/32 activation ratio (256 experts), sigmoid routing, MTP",[(SP,"mtp","inclusionAI/Ling-mini-2.0")]),
 ("inkling2_mini","Thinking Machines","looped","m","thinkingmachines/Inkling-2-Mini","middle layers run 3 passes, learned relative-position bias, 128 experts, NVFP4",[]),
 ("kolibri_78b","Aleph Alpha","moe","l","Aleph-Alpha/Kolibri-1","384 experts top-6 + shared, 4:1 SWA, FP8 block-128",[]),
 ("longcat_flash_lite","Meituan","mla","l","meituan-longcat/LongCat-Flash-Lite","shortcut MoE with 128 zero-compute experts, 30B n-gram embedding table, 2 MLA per layer",[
   (SPA,"sparse_attn","meituan-longcat/LongCat-Flash-Lite-Sparse")]),
 ("gpt_oss_120b","OpenAI","moe","l","openai/gpt-oss-120b","MXFP4, 128 experts resident, sinks",[(SP,"eagle3","nvidia/gpt-oss-120b-Eagle3-short-context")]),
 ("glm45_air_fp8","Zhipu","moe","l","zai-org/GLM-4.5-Air-FP8","106B FP8 MoE on one GPU, MTP",[(SP,"mtp","zai-org/GLM-4.5-Air-FP8")]),
 ("command_a_plus_w4a4","Cohere","quant","l","CohereLabs/command-a-plus-05-2026-w4a4","218B MoE in NVFP4 W4A4 (132 GB): 4-bit activations too",[]),
 # ---------------- hybrid / linear attention / SSM / RNN
 ("qwen35_08b","Alibaba","hybrid","xs","Qwen/Qwen3.5-0.8B","3:1 Gated DeltaNet / gated attention",[]),
 ("olmicro_27b","AllenAI","hybrid","m","allenai/olmicro-2.7b-base","4:1 Gated DeltaNet / full attention, no positional encoding",[]),
 ("lfm3_17b","Liquid AI","hybrid","xs","LiquidAI/LFM3-1.7B","short-conv + SWA + global, sigmoid gates, sandwich norm",[]),
 ("jamba_reasoning_3b","AI21","hybrid","m","ai21labs/AI21-Jamba-Reasoning-3B","Mamba-1 + attention 7:1",[]),
 ("zamba2_7b","Zyphra","hybrid","m","Zyphra/Zamba2-7B-Instruct","Mamba-2 backbone + 2 shared attention blocks with per-use LoRA",[]),
 ("falcon_h1_7b","TII","hybrid","m","tiiuae/Falcon-H1-7B-Instruct","attention and Mamba-2 heads in parallel inside every layer",[]),
 ("olala_mini_7a1b","OVHcloud","hybrid","m","OVHaiLLM/Olala-v1.0-mini-7A1B","Mamba-3 + differential attention + latent MoE (256 experts)",[]),
 ("superapriel_15b","ServiceNow","hybrid","m","ServiceNow-AI/SuperApriel-15B-Instruct","a different mixer per layer: attention / SWA / Gated DeltaNet / KDA",[]),
 ("granite40_h_tiny","IBM","hybrid","m","ibm-granite/granite-4.0-h-tiny","Mamba-2 + MoE, NoPE attention",[]),
 ("ring_mini_linear_20","Ant Group","hybrid","m","inclusionAI/Ring-mini-linear-2.0","lightning (linear) attention hybrid MoE",[]),
 ("nemotron3_nano_30b_a3b","NVIDIA","hybrid","m","nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16","Mamba-2 + MoE + squared ReLU",[
   (Q,"fp8","nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8"),(Q,"nvfp4","nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4")]),
 ("qwen36_35b_a3b","Alibaba","hybrid","m","Qwen/Qwen3.6-35B-A3B","Gated DeltaNet + 256 experts + MTP",[
   (Q,"fp8","Qwen/Qwen3.6-35B-A3B-FP8"),(Q,"nvfp4","RedHatAI/Qwen3.6-35B-A3B-NVFP4"),(SP,"mtp","Qwen/Qwen3.6-35B-A3B")]),
 ("qwen4_35b_a3b","Alibaba","hybrid","m","Qwen/Qwen4-35B-A3B","DeltaNet + Qwen sparse attention + hyper-connections + n-gram embeddings",[(Q,"fp8","Qwen/Qwen4-35B-A3B-FP8"),(SP,"mtp","Qwen/Qwen4-35B-A3B")]),
 ("kimi_linear_48b","Moonshot","hybrid","l","moonshotai/Kimi-Linear-48B-A3B-Instruct","3:1 KDA / NoPE MLA, 256 experts",[]),
 ("qwen38_27b","Alibaba","hybrid","l","Qwen/Qwen3.8-27B","27B dense DeltaNet hybrid",[
   (Q,"fp8","Qwen/Qwen3.8-27B-FP8"),(Q,"int4","RedHatAI/Qwen3.8-27B-INT4"),(Q,"nvfp4","nvidia/Qwen3.8-27B-NVFP4"),
   (SP,"draft4b","nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft"),(SP,"mtp","Qwen/Qwen3.8-27B")]),
 ("nemotron3_super_120b","NVIDIA","hybrid","l","nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4","LatentMoE + Mamba-2, NVFP4 (75 GB)",[(SP,"mtp","nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4")]),
 ("mamba_codestral_7b","Mistral","ssm","m","mistralai/Mamba-Codestral-7B-v0.1","attention-free Mamba-2",[]),
 ("falcon_mamba_7b","TII","ssm","m","tiiuae/falcon-mamba-7b-instruct","attention-free Mamba-1 selective scan",[]),
 ("rwkv7_7b","RWKV","rnn","m","RWKV/RWKV7-G1m-7.2B-20261130","RWKV-7 generalized delta rule, no KV cache",[]),
 ("xlstm_7b","NX-AI","rnn","m","NX-AI/xLSTM-7b","attention-free mLSTM (8 heads, head dim 512), FP32 checkpoint",[]),
 # ---------------- looped / recurrent depth
 ("nemotron_dory_4b","NVIDIA","looped","m","nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16","a shared 20-block core run twice per token",[(Q,"nvfp4","nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4")]),
 ("ouro_26b","ByteDance","looped","m","ByteDance/Ouro-2.6B-Thinking","4 recurrent-depth steps with an early-exit gate",[]),
 ("nanbeige42_3b","BOSS Zhipin","looped","m","Nanbeige/Nanbeige4.2-3B","22 layers run twice + depth attention over hyper-connections",[]),
 # ---------------- sparsity
 ("turbosparse_mistral","PowerInfer","sparse","m","PowerInfer/TurboSparse-Mistral-Instruct","dReLU activation sparsity (~90% zero FFN neurons) with a predictor",[]),
 ("minicpm4_8b","OpenBMB","sparse","m","openbmb/MiniCPM4-8B","InfLLM-v2 trainable block-sparse attention",[]),
 # ---------------- other decoding regimes
 ("nllb_600m","Meta","enc-dec","xs","facebook/nllb-200-distilled-600M","encoder-decoder: cross-attention every decode step",[]),
 ("llada_8b","GSAI","diffusion-lm","m","GSAI-ML/LLaDA-8B-Instruct","masked diffusion LM: bidirectional block denoising",[]),
 ("diffusiongemma_26b","Google","diffusion-lm","m","google/diffusiongemma-26B-A4B-it","block diffusion over a MoE",[]),
 # ---------------- multi-GPU end-to-end (optional)
 ("llama4_scout","Meta","moe","mg-2","meta-llama/Llama-4-Scout-17B-16E-Instruct","iRoPE: chunked local + NoPE global, 16 experts top-1 + shared",[]),
 ("minimax_m2","MiniMax","moe","mg-2","MiniMaxAI/MiniMax-M2","230B FP8 MoE, 10B active",[]),
 ("mimo_v2_flash","Xiaomi","moe","mg-2","XiaomiMiMo/MiMo-V2-Flash","SWA 128 + sinks, 309B FP8",[]),
 ("deepseek_v4_flash","DeepSeek","mla","mg-2","deepseek-ai/DeepSeek-V4-Flash","compressed attention + indexer, hyper-connections, FP4 experts",[(SP,"mtp","deepseek-ai/DeepSeek-V4-Flash")]),
 ("mistral_small4_119b","Mistral","moe","mg-2","mistralai/Mistral-Small-4-119B-2603","FP8 MoE, 6B active",[(SP,"eagle","mistralai/Mistral-Small-4-119B-2603-eagle")]),
 ("ling3_flash","Ant Group","hybrid","mg-2","inclusionAI/Ling-3.0-flash","5:1 KDA / MLA, 512 experts top-8",[]),
 ("qwen3_235b_a22b_fp8","Alibaba","moe","mg-4","Qwen/Qwen3-235B-A22B-Instruct-2507-FP8","expert-parallel FP8 MoE",[]),
 ("nemotron3_ultra","NVIDIA","hybrid","mg-4","nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4","Mamba-2 + latent MoE 512 experts top-22, NVFP4 (352 GB)",[]),
 ("glm53_flash","Zhipu","hybrid","mg-4","zai-org/GLM-5.3-Flash","KDA + DSA over MLA, 288 experts, FP8",[]),
 ("qwen38_flash_next","Alibaba","hybrid","mg-4","Qwen/Qwen3.8-Flash-Next","3:1 Gated DeltaNet / Qwen sparse attention, 4 gated residual streams, n-gram embeddings, 512 experts top-10, 360 GB",[(SP,"mtp","Qwen/Qwen3.8-Flash-Next")]),
 ("deepseek_v41_flash","DeepSeek","mla","mg-4","deepseek-ai/DeepSeek-V4.1-Flash","causal encoder-decoder MoE: CSA2 with cross-layer KV sharing, Engram memory, 4-stream mHC; FP8 + 4-bit experts, 510 GB",[(SP,"mtp","deepseek-ai/DeepSeek-V4.1-Flash")]),
 ("kimi_k27_code","Moonshot","mla","mg-8","moonshotai/Kimi-K2.7-Code","1T MLA MoE, 384 experts, INT4 W4A16 g32 (595 GB): one 8×B200 node or 4×B300",[]),
]
# LoRA serving: one adapter over a hybrid base (BTL-3)
LORA_VARIANTS = {"qwen38_27b": [(LORA,"lora_btl3","badtheorylabs/BTL-3")]}

# Per-layer tasks for models that don't fit one GPU: (key, vendor, repo, attention, ffn, note)
LAYER = [
 ("deepseek_v32","DeepSeek","deepseek-ai/DeepSeek-V3.2","MLA + DSA indexer","256 experts top-8 + shared, FP8","the reference frontier block"),
 ("kimi_k3","Moonshot","moonshotai/Kimi-K3","3:1 KDA / gated MLA (NoPE), block attention residuals","Stable LatentMoE 896 experts top-16, 4-bit","2.8T; 1.56 TB on disk, fits only an 8×B300 node"),
 ("glm53_flash","Zhipu","zai-org/GLM-5.3-Flash","KDA / MLA + DSA","288 experts, FP8","two layer types; hyper-connections"),
 ("minimax_m3","MiniMax","MiniMaxAI/MiniMax-M3","block-sparse attention (top-16 of 128-token blocks)","128 experts top-4 + shared","sparse attention at every layer"),
 ("qwen35_397b","Alibaba","Qwen/Qwen3.5-397B-A17B","Gated DeltaNet / gated attention","512 experts top-10 + shared","hybrid at frontier scale"),
 ("llama4_maverick","Meta","meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8","iRoPE chunked / NoPE global","128 experts top-1 + shared, FP8 channel","MoE alternating with dense layers"),
 ("nemotron3_ultra","NVIDIA","nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4","Mamba-2 / NoPE GQA","latent MoE 512 experts top-22, NVFP4","widest top-k in the lineup"),
 ("trinity_large","Arcee","arcee-ai/Trinity-Large-Thinking","3:1 SWA 4096 / global","256 experts top-4 + shared",""),
 ("grok2","xAI","xai-org/grok-2","GQA, logit soft-capping","8 experts top-2 + residual MLP","coarse experts, 3 soft-caps"),
 ("step37_flash","StepFun","stepfun-ai/Step-3.7-Flash","3:1 SWA 512 / global, head-wise gate","288 experts top-8, 3 MTP heads",""),
 ("solar_open2","Upstage","upstage/Solar-Open2-250B","KDA / NoPE gated GQA","320 experts top-8 + shared",""),
 ("hy3_preview","Tencent","tencent/Hy3-preview","GQA + QK-norm","192 experts top-8 + shared","plain block, the control"),
 ("motif3_beta","Motif","Motif-Technologies/Motif-3-Beta","MLA-style differential attention, SWA 128","384 experts top-8 + shared, PolyNorm","mHC ×4"),
 ("dots_llm1","rednote","rednote-hilab/dots.llm1.inst","MHA + QK-norm","128 experts top-6 + 2 shared",""),
 ("command_a_plus","Cohere","CohereLabs/command-a-plus-05-2026-bf16","parallel block, 3:1 SWA / NoPE","128 experts top-8 + 4 shared",""),
]
LAYER_GRID = ["layer_t1_s2k","layer_t8_s2k","layer_t64_s2k","layer_t1_s32k","layer_t8_s32k","attn_t64_s32k","moe_t256","moe_ep4_t256"]

# Non-LLM: (key, domain, vendor, repo, unit of work, configs, baseline, correctness)
OTHER = [
 ("qwen3_embedding_06b","Embedding","Alibaba","Qwen/Qwen3-Embedding-0.6B","varlen forward + last-token pool + L2","(B,L) = (1,32) (1,512) (32,128) (8,4096); bf16 / fp8","vLLM embed / TEI","cosine ≥ 0.999, same top-10"),
 ("bge_m3","Embedding","BAAI","BAAI/bge-m3","bidirectional XLM-R + dense/sparse/ColBERT heads","(1,64) (32,256) (4,8192)","TEI","cosine + sparse rtol"),
 ("gte_modernbert","Embedding","Alibaba","Alibaba-NLP/gte-modernbert-base","ModernBERT: alternating local 128 / global, unpadded","(1,128) (64,512) (8,8192)","TEI","cosine ≥ 0.999"),
 ("minilm_l6","Embedding","sentence-transformers","sentence-transformers/all-MiniLM-L6-v2","6-layer 384-wide BERT + mean pool: launch-bound","(1,32) (256,128)","TEI","cosine ≥ 0.999"),
 ("qwen3_reranker_06b","Reranker","Alibaba","Qwen/Qwen3-Reranker-0.6B","query-document prefill + yes/no logit","(1,1024) (32,1024) pairs","vLLM score","score rtol, same ranking"),
 ("siglip2_so400m","Vision encoder","Google","google/siglip2-so400m-patch14-384","ViT So400m, 729 tokens + MAP head","batch 1/32/256","transformers","embedding cosine"),
 ("dinov2_large","Vision encoder","Meta","facebook/dinov2-large","ViT-L/14 with LayerScale","224² / 518², batch 1/64","transformers","feature rtol"),
 ("vjepa2_vitl","Video encoder","Meta","facebook/vjepa2-vitl-fpc64-256","ViT-L tubelets, 3D RoPE over 64 frames","16/64 frames, batch 1/8","transformers","feature rtol"),
 ("qwen3_vl_2b","VLM","Alibaba","Qwen/Qwen3-VL-2B-Instruct","ViT prefill (DeepStack) + LM decode","448² / 1344² image, 8-frame video, batch 1/8","vLLM","teacher-forced tokens"),
 ("smolvlm2_22b","VLM","Hugging Face","HuggingFaceTB/SmolVLM2-2.2B-Instruct","SigLIP + pixel shuffle + SmolLM2 decode","1/4 images, batch 1/8","vLLM","teacher-forced tokens"),
 ("gemma3n_e4b","VLM / audio","Google","google/gemma-3n-E4B-it","MatFormer + PLE + AltUp + LAuReL decode","text, image, audio prompts, batch 1","vLLM","teacher-forced tokens"),
 ("florence2_large","OCR / vision","Microsoft","microsoft/Florence-2-large","DaViT + BART encoder-decoder","768², caption / OCR / detection prompts","transformers","exact tokens"),
 ("deepseek_ocr","OCR","DeepSeek","deepseek-ai/DeepSeek-OCR","SAM+CLIP encoder + tiny-MoE decode","base and tiled, 1,000 tokens","vLLM","teacher-forced tokens + edit distance"),
 ("whisper_v3_turbo","ASR","OpenAI","openai/whisper-large-v3-turbo","4-layer decoder step with cross-attention over 1,500 frames","30 s at batch 1/8, 64 tokens","vLLM","teacher-forced tokens + WER"),
 ("parakeet_tdt_06b","ASR","NVIDIA","nvidia/parakeet-tdt-0.6b-v3","FastConformer + data-dependent TDT loop","5/30/120 s, batch 1","NeMo","exact tokens and durations"),
 ("parakeet_ctc_11b","ASR","NVIDIA","nvidia/parakeet-ctc-1.1b","42-layer FastConformer encoder + CTC head: one pass","5 / 30 / 120 s audio, batch 1 / 16","NeMo","exact greedy tokens"),
 ("parakeet_rnnt_11b","ASR","NVIDIA","nvidia/parakeet-rnnt-1.1b","FastConformer + RNN-T: LSTM prediction net and joint in a data-dependent loop","5 / 30 / 120 s audio, batch 1 / 16","NeMo","exact greedy tokens"),
 ("canary_1b_v2","ASR / translation","NVIDIA","nvidia/canary-1b-v2","attention encoder-decoder: 32-layer FastConformer + 8-layer transformer decoder","5 / 30 / 120 s audio, batch 1 / 16; ASR and AST prompts","NeMo","exact greedy tokens"),
 ("canary_qwen_25b","ASR (speech LLM)","NVIDIA","nvidia/canary-qwen-2.5b","FastConformer → projector → Qwen3-1.7B with LoRA","30 / 120 s, batch 1 / 8","NeMo","teacher-forced tokens + WER"),
 ("nemotron35_asr_streaming","Streaming ASR","NVIDIA","nvidia/nemotron-3.5-asr-streaming-0.6b","cache-aware FastConformer RNN-T: one 80–1120 ms chunk with encoder caches","80 / 560 / 1120 ms chunks, 1 / 64 streams","NeMo","exact tokens vs offline-chunked reference"),
 ("parakeet_eou_120m","Streaming ASR + turn-taking","NVIDIA","nvidia/parakeet_realtime_eou_120m-v1","cache-aware RNN-T that also emits an end-of-utterance token","160 ms chunks, 1 / 64 streams","NeMo","exact tokens incl. EOU"),
 ("multitalker_parakeet","Multi-talker ASR","NVIDIA","nvidia/multitalker-parakeet-streaming-0.6b-v1","speaker-kernel injection: one encoder instance per active speaker","2 / 4 speakers, streaming","NeMo","exact tokens per speaker"),
 ("nemotron35_transcribe","ASR (speech LLM)","NVIDIA","nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B","audio encoder + Mamba/attention hybrid MoE decoder","30 s / 10 min, batch 1 / 8","NeMo / vLLM","teacher-forced tokens"),
 ("citrinet_1024","ASR","NVIDIA","nvidia/stt_en_citrinet_1024_gamma_0_25","pure 1D separable convolutions with squeeze-excite, CTC, no attention","5 / 30 / 120 s audio, batch 1 / 16","NeMo","exact greedy tokens"),
 ("qwen3_asr_17b","ASR (speech LLM)","Alibaba","Qwen/Qwen3-ASR-1.7B-hf","AuT audio encoder + Qwen3-1.7B decode","5 / 30 s, batch 1 / 8","vLLM","teacher-forced tokens + WER"),
 ("voxtral_realtime_4b","Streaming ASR","Mistral","mistralai/Voxtral-Mini-4B-Realtime-2602","streaming speech LLM: causal encoder, 480 ms delay","live streams, 1 / 16","vLLM","teacher-forced tokens"),
 ("granite_speech_5","ASR (speech LLM)","IBM","ibm-granite/granite-speech-5.0-2b","conformer + Q-former window projector + Granite-4.0-1B","30 s, batch 1 / 8","transformers / vLLM","teacher-forced tokens"),
 ("granite_speech_nar","ASR (non-autoregressive)","IBM","ibm-granite/granite-speech-4.1-2b-nar","LLM edits a CTC hypothesis in a single non-autoregressive pass","30 s, batch 1 / 8","transformers (remote code)","exact tokens"),
 ("kyutai_stt_1b","Streaming ASR","Kyutai","kyutai/stt-1b-en_fr","delayed-streams decoder-only model over Mimi tokens, one 80 ms step","1 / 64 streams","moshi","exact tokens"),
 ("omniasr_ctc_1b","ASR (1600+ languages)","Meta","hf-audio/omniasr-ctc-1b-v2","wav2vec2 CNN feature encoder + transformer + CTC","5 / 30 / 120 s audio, batch 1 / 16","transformers / fairseq2","exact greedy tokens"),
 ("sensevoice_small","ASR + tagging","Alibaba","FunAudioLLM/SenseVoiceSmall","non-autoregressive SAN-M (FSMN memory blocks) + CTC with language/emotion/event tags","5 / 30 / 120 s audio, batch 1 / 16","FunASR","exact tokens"),
 ("moonshine_base","ASR (edge)","Useful Sensors","UsefulSensors/moonshine-base","RoPE encoder-decoder on raw audio with variable-length input (no 30 s padding)","2 / 10 / 30 s, batch 1","transformers","exact tokens"),
 ("moshiko","Full-duplex speech","Kyutai","kyutai/moshiko-pytorch-bf16","Helium-7B temporal step + depth transformer over 8 Mimi codebooks, user and model streams together","one 80 ms frame, 1 / 8 conversations","moshi","exact codes and text tokens"),
 ("personaplex_7b","Full-duplex speech","NVIDIA","nvidia/personaplex-7b-v1","Moshi architecture conditioned on persona and voice prompts","one 80 ms frame, 1 / 8 conversations","moshi","exact codes"),
 ("hibiki_zero_3b","Simultaneous speech translation","Kyutai","kyutai/hibiki-zero-3b-pytorch-bf16","multistream decoder translating speech to speech in real time","one 80 ms frame, 1 / 8 streams","hibiki","exact codes"),
 ("minicpm_o_45","Full-duplex omni","OpenBMB","openbmb/MiniCPM-o-4_5","Whisper-medium + SigLIP2 + Qwen3-8B + CosyVoice2 speech head, time-division duplex","1 s chunks, audio + video in, speech out","vLLM","teacher-forced tokens"),
 ("kyutai_tts_16b","TTS (streaming)","Kyutai","kyutai/tts-1.6b-en_fr","streaming frame: temporal LM step + depth transformer over 32 codebooks + Mimi decode","1 / 8 streams","moshi","exact codes + waveform rtol"),
 ("cosyvoice3","TTS","Alibaba","FunAudioLLM/Fun-CosyVoice3-0.5B-2512","0.5B LM over speech tokens → flow-matching DiT → HiFT vocoder","10 / 30 s, batch 1 / 8","cosyvoice","exact tokens, mel rtol at fixed noise"),
 ("spark_tts","TTS","SparkAudio","SparkAudio/Spark-TTS-0.5B","Qwen2.5-0.5B over BiCodec global + 50 Hz semantic tokens","10 s, batch 1 / 8","repo","exact codes"),
 ("llasa_1b","TTS","HKUST","HKUSTAudio/Llasa-1B","Llama-1B over one 65k-entry FSQ codebook (XCodec2)","10 s, batch 1 / 8","transformers / vLLM","exact codes"),
 ("dia2_2b","TTS (dialogue)","Nari Labs","nari-labs/Dia2-2B","streaming two-speaker dialogue over multi-codebook audio","20 s dialogue, batch 1","dia2","exact codes"),
 ("higgs_tts3","TTS","Boson AI","bosonai/higgs-tts-3-4b","Qwen3 LM with a delay-pattern RVQ audio head","10 / 60 s, batch 1 / 8","repo / sglang","exact codes"),
 ("vibevoice_15b","TTS (long-form)","Microsoft","microsoft/VibeVoice-1.5B","next-token diffusion: LM hidden state → small diffusion head → continuous 7.5 Hz latents","1 / 10 min, up to 4 speakers","repo","latent rtol at fixed noise"),
 ("indextts25","TTS","bilibili","IndexTeam/IndexTTS-2.5","AR GPT with explicit duration control → flow S2M → BigVGAN","10 s, batch 1 / 8","indextts","exact tokens, mel rtol"),
 ("chatterbox","TTS","Resemble AI","ResembleAI/chatterbox","T3 Llama LM → S3Gen flow matching → HiFT vocoder","10 s, batch 1 / 8","chatterbox","exact tokens, waveform rtol"),
 ("kani_tts2","TTS","nineninesix","nineninesix/kani-tts-2-en","LFM2 conv/attention hybrid LM + NanoCodec","10 s, batch 1 / 32","transformers / vLLM","exact codes"),
 ("zonos3_mini","TTS","Zyphra","Zyphra/ZONOS3-Mini","Gated DeltaNet + attention latent MoE (100M active) over a 15 Hz codec","10 s, batch 1 / 32","zonos3","exact codes"),
 ("fish_s2_pro","TTS","Fish Audio","fishaudio/s2-pro","dual AR: 4B slow transformer per frame + 0.4B fast transformer over 10 RVQ codebooks","10 s, batch 1 / 8","fish-speech / sglang","exact codes"),
 ("parler_mini","TTS","Hugging Face","parler-tts/parler-tts-mini-v1","T5 description encoder + cross-attention decoder over DAC codebooks (delay pattern)","10 s, batch 1 / 8","parler-tts","exact codes"),
 ("xtts_v2","TTS","Coqui","coqui/XTTS-v2","GPT-2 over DVAE codes + HiFiGAN decoder with speaker conditioning","10 s, batch 1","coqui-tts","exact codes"),
 ("maskgct","TTS (non-AR)","Amphion","amphion/MaskGCT","masked generative transformers: text→semantic then semantic→acoustic, iterative unmasking","10 s, 25 / 50 steps","Amphion","exact codes at fixed seed"),
 ("magpie_tts","TTS","NVIDIA","nvidia/magpie_tts_multilingual_357m","encoder-decoder + local transformer over NanoCodec frames","10 s, batch 1 / 32","NeMo","exact codes"),
 ("fastpitch_hifigan","TTS (parallel)","NVIDIA","nvidia/tts_en_fastpitch","FastPitch parallel mel + HiFiGAN vocoder (nvidia/tts_hifigan)","20 / 200 phonemes, batch 1 / 32","NeMo / Riva","mel rtol, waveform SNR"),
 ("f5_tts","TTS (flow matching)","SWivid","SWivid/F5-TTS","flow-matching DiT with ConvNeXt text encoder, 32 ODE steps","10 s, batch 1 / 8","f5-tts","mel rtol at fixed noise"),
 ("melotts","TTS (VITS)","MyShell","myshell-ai/MeloTTS-English","VITS2 with BERT features: flow + stochastic duration + GAN decoder","short / long sentences, batch 1","melo","waveform SNR at fixed noise"),
 ("csm_1b","TTS (conversational)","Sesame","sesame/csm-1b","Llama-1B backbone per frame + depth decoder over 32 Mimi codebooks","10 s with context, batch 1","transformers","exact codes"),
 ("dac_44k","Audio codec","Descript","descript/dac_44khz","conv encoder/decoder with snake activations, 9-codebook RVQ at 86 Hz","1 / 10 s, encode and decode","transformers","exact codes, waveform rtol"),
 ("encodec_24k","Audio codec","Meta","facebook/encodec_24khz","SEANet conv + LSTM + RVQ","1 / 10 s, encode and decode","transformers","exact codes, waveform rtol"),
 ("snac_24k","Audio codec","hubertsiuzdak","hubertsiuzdak/snac_24khz","multi-scale RVQ at 12 / 23 / 47 Hz","1 / 10 s","snac","exact codes"),
 ("xcodec2","Audio codec","HKUST","HKUSTAudio/xcodec2-hf","single 65k FSQ codebook at 50 Hz + Vocos decoder","1 / 10 s","transformers","exact codes"),
 ("nano_codec","Audio codec","NVIDIA","nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps","4-codebook FSQ at 12.5 fps","1 / 10 s, streaming decode","NeMo","exact codes"),
 ("mimi","Audio codec","Kyutai","kyutai/mimi","streaming decode of one frame: RVQ + 8-layer windowed transformer + transposed convolutions","1 / 12 / 120 frames","transformers","waveform rtol"),
 ("vibevoice_tokenizer","Audio codec (continuous)","Microsoft","microsoft/VibeVoice-AcousticTokenizer","continuous σ-VAE at 7.5 Hz, no quantizer","10 s / 10 min","transformers","latent and waveform rtol"),
 ("pyannote_community1","Speaker diarization","pyannote","pyannote/speaker-diarization-community-1","SincNet + BiLSTM segmentation, ResNet-34 embeddings, VBx clustering","1 / 10 / 60 min","pyannote","DER vs reference"),
 ("nemotron3_diarization","Speaker diarization","NVIDIA","nvidia/Nemotron-3-Diarization","Sortformer: streaming speaker cache + FIFO, up to 8 speakers","streaming chunks; 10 / 60 min","NeMo","DER, frame-level rtol"),
 ("titanet_large","Speaker embedding","NVIDIA","nvidia/speakerverification_en_titanet_large","1D separable convolutions + attentive statistics pooling","3 / 10 s, batch 1 / 256","NeMo","embedding cosine"),
 ("ecapa_voxceleb","Speaker embedding","SpeechBrain","speechbrain/spkrec-ecapa-voxceleb","ECAPA-TDNN: SE-Res2Net blocks + attentive pooling","3 / 10 s, batch 1 / 256","speechbrain","embedding cosine"),
 ("silero_vad","VAD","Silero","onnx-community/silero-vad","STFT conv + LSTM, one 32 ms frame with carried state","1 / 1,000 streams","onnxruntime (official on GitHub)","frame F1 / probability rtol"),
 ("marblenet_vad","VAD","NVIDIA","nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0","91k-parameter 1D separable conv frame classifier","1 / 1,000 streams","NeMo","frame F1"),
 ("wavlm_large","Speech SSL encoder","Microsoft","microsoft/wavlm-large","CNN feature encoder + transformer with gated relative-position bias","5 / 30 s, batch 1 / 32","transformers","feature rtol"),
 ("clap_htsat","Audio-text embedding","LAION","laion/clap-htsat-fused","HTSAT Swin over mel + RoBERTa text tower","10 s, batch 1 / 64","transformers","embedding cosine"),
 ("ast_audioset","Audio classification","MIT","MIT/ast-finetuned-audioset-10-10-0.4593","ViT-B over mel-spectrogram patches","10 s, batch 1 / 64","transformers","logits rtol"),
 ("sepformer","Speech separation","SpeechBrain","speechbrain/sepformer-wsj02mix","dual-path transformer over chunked mask-encoder features","4 / 30 s, 2 speakers","speechbrain","SI-SNR vs reference"),
 ("se_den_sb","Speech enhancement","NVIDIA","nvidia/se_den_sb_16k_small","Schrödinger-bridge denoising: iterative U-Net","4 / 30 s, 10 / 50 steps","NeMo","SI-SNR at fixed noise"),
 ("qwen3_tts_06b","TTS","Alibaba","Qwen/Qwen3-TTS-12Hz-0.6B-Base","talker step + 15 sequential code-predictor steps per 80 ms frame","1 s and 10 s, batch 1/4","vLLM-Omni","exact codes under greedy"),
 ("orpheus_3b","TTS","Canopy Labs","canopylabs/orpheus-3b-0.1-ft","Llama-3.2-3B emitting SNAC codes + SNAC decode","1/8 streams","vLLM + SNAC","exact codes, waveform rtol"),
 ("kokoro_82m","TTS","hexgrad","hexgrad/Kokoro-82M","whole non-autoregressive utterance + iSTFTNet vocoder","20/100/400 phonemes","kokoro","waveform SNR"),
 ("musicgen_small","Music","Meta","facebook/musicgen-small","T5 encoder + decoder over 4 interleaved EnCodec codebooks","10 s, batch 1/4","transformers","exact codes"),
 ("qwen25_omni_3b","Omni","Alibaba","Qwen/Qwen2.5-Omni-3B","thinker + talker + token2wav DiT","speech in / speech out, batch 1","vLLM-Omni","exact tokens, waveform rtol"),
 ("qwen3_omni_30b","Omni","Alibaba","Qwen/Qwen3-Omni-30B-A3B-Instruct","thinker MoE step + talker MoE step + 5-layer code predictor over 16 RVQ codebooks + code2wav","speech in / speech out, 10 s and 60 s, batch 1/4","vLLM-Omni","teacher-forced tokens + exact codes"),
 ("nemotron3_nano_omni","Omni","NVIDIA","nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16","Parakeet audio encoder + vision encoder prefill, Mamba-2/MoE hybrid decode","audio / image / video prompts, batch 1/8","vLLM","teacher-forced tokens"),
 ("kimi_audio_7b","Omni","Moonshot","moonshotai/Kimi-Audio-7B-Instruct","shared trunk splitting into parallel text and audio heads at layer 21 + flow-matching detokenizer","speech in / speech out, batch 1","vLLM (Kimia)","teacher-forced tokens + mel rtol"),
 ("lfm3_omni_2b","Omni","Liquid AI","LiquidAI/LFM3-Omni-2B","conv/attention hybrid step + 3-layer depth transformer over 12 audio codebooks (MaskGIT)","speech in / speech out, batch 1/8","vLLM","exact codes"),
 ("bagel_7b_mot","Unified generation","ByteDance","ByteDance-Seed/BAGEL-7B-MoT","mixture of transformers: separate understanding / generation weights with shared attention; rectified-flow image steps","understand: image+text; generate: 512² / 1024², 50 steps","vLLM-Omni / repo","per-step velocity rtol, teacher-forced tokens"),
 ("janus_pro_7b","Unified generation","DeepSeek","deepseek-ai/Janus-Pro-7B","Llama-7B decoding 576 VQ image tokens with classifier-free guidance (2 streams)","384² image, batch 1/8","transformers","exact image tokens"),
 ("ming_lite_omni","Omni","Ant Group","inclusionAI/Ming-Lite-Omni-1.5","64-expert MoE trunk + SD3 DiT image head + talker","image / speech generation, batch 1","repo","teacher-forced tokens, per-step rtol"),
 ("ming_flash_omni_2","Omni","Ant Group","inclusionAI/Ming-flash-omni-2.0","256-expert MoE trunk + 30-layer image DiT + talker (236 GB: 2 GPUs)","image / speech generation, batch 1 (2 GPUs)","repo","teacher-forced tokens"),
 ("self_forcing","Video generation (AR)","Self-Forcing","gdhe17/Self-Forcing","causal Wan-1.3B: 3-latent-frame chunk with KV cache, 4 DMD steps","480×832, 81 frames streamed chunk by chunk","repo / lightx2v","per-chunk latent rtol"),
 ("skyreels_v2_df","Video generation (AR)","Skywork","Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers","diffusion forcing: per-frame noise levels, autoregressive 17-frame chunks","540p, 97 / 257 frames","diffusers","per-step velocity rtol"),
 ("magi1_45b","Video generation (AR)","Sand AI","sand-ai/MAGI-1","chunk-wise autoregressive DiT with block-causal attention, ViT VAE","24-frame chunks, 480p / 720p","repo","per-step velocity rtol"),
 ("hunyuanvideo_15","Video generation","Tencent","tencent/HunyuanVideo-1.5","54-block DiT with SSTA sparse attention, Qwen2.5-VL + byT5 encoders","480p / 720p, 121 frames, 50 / 8 steps","diffusers / sglang","per-step velocity rtol"),
 ("cogvideox15_5b","Video generation","Zhipu","zai-org/CogVideoX1.5-5B","text and video tokens in one full-3D-attention sequence, expert adaLN","768×1360, 81 frames","diffusers","per-step velocity rtol"),
 ("wan22_ti2v_5b","Video generation","Alibaba","Wan-AI/Wan2.2-TI2V-5B-Diffusers","Wan DiT over a 16×16×4 high-compression VAE","720p, 121 frames, text or image conditioned","diffusers","per-step velocity rtol"),
 ("ltx25","Video + audio generation","Lightricks","Lightricks/LTX-2.5","~22B audio+video DiT, 8 distilled steps, latent upscaler","720p / 1080p, 5 s / 10 s with audio","LTX repo / diffusers","per-step velocity rtol"),
 ("mochi_1","Video generation","Genmo","Comfy-Org/Mochi-Preview","AsymmDiT: separate 3072-wide visual and 1536-wide text streams","480p, 85 / 163 frames","diffusers","per-step velocity rtol"),
 ("longcat_video","Video generation","Meituan","meituan-longcat/LongCat-Video","48-layer DiT with block-sparse attention (93.75% sparse), video continuation","720p, 93 frames; continuation","repo","per-step velocity rtol"),
 ("kandinsky6_lite","Video + audio generation","Kandinsky Lab","kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers","dual-stream video + audio with gated cross-attention, 10-step PiFlow","5 s at 512p / 768p","diffusers","per-step velocity rtol"),
 ("mova_360p","Video + audio generation","OpenMOSS","OpenMOSS-Team/MOVA-360p","two Wan-14B noise-level experts + 1.3B audio DiT joined by a bidirectional cross-attention bridge","360p, 5 s","repo","per-step velocity rtol"),
 ("minimax_h3","Video + audio generation","MiniMax","MiniMaxAI/MiniMax-H3","dense single-stream audio+video DiT (50 layers, hidden 5376) + causal VAE with a ViT decoder","720p, 5 s (133 GB: tight on one GPU)","diffusers","per-step velocity rtol"),
 ("magi2_preview","Video + audio generation","Sand AI","sand-ai/MAGI-2-preview","114B MoE DiT (6B active) with 4-stream mHC and attention sinks (228 GB: 2 GPUs)","720p chunks, with audio (2 GPUs)","repo","per-step velocity rtol"),
 ("qwen_image_edit","Image editing","Alibaba","Qwen/Qwen-Image-Edit-2511","60-layer MMDiT with reference-image latents concatenated into the sequence","1024² edit, 1 / 3 reference images","diffusers / vLLM-Omni","per-step velocity rtol"),
 ("flux2_klein_4b","Image generation","Black Forest Labs","black-forest-labs/FLUX.2-klein-4B","one MMDiT step at 1024²","512² / 1024² batch 1, 1024² batch 4, 4-step loop","diffusers","per-step velocity rtol, PSNR"),
 ("sana_sprint_16b","Image generation","NVIDIA","Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers","linear-attention DiT, 1-2 steps + DC-AE decode","1024², 1/2/4 steps, batch 1/8","diffusers","latent rtol, PSNR"),
 ("sdxl_turbo","Image generation","Stability AI","stabilityai/sdxl-turbo","UNet with cross-attention: 1-4 steps","512², batch 1/8","diffusers","latent rtol"),
 ("pixart_sigma","Image generation","PixArt","PixArt-alpha/PixArt-Sigma-XL-2-1024-MS","DiT with adaLN-single + T5 cross-attention","1024², 20 steps","diffusers","per-step rtol"),
 ("wan21_13b","Video generation","Alibaba","Wan-AI/Wan2.1-T2V-1.3B-Diffusers","video DiT step: 3D-RoPE self-attention over up to 32k tokens","480×832 at 33/81 frames, CFG on/off","diffusers","per-step velocity rtol"),
 ("pi05","Robotics VLA","Physical Intelligence","lerobot/pi05_base","VLM prefix + 10 flow-matching steps over 50 action tokens","1/2/3 cameras, 10 and 5 steps","lerobot","action MSE, per-step rtol"),
 ("pi0fast","Robotics VLA","Physical Intelligence","lerobot/pi0fast-base","PaliGemma autoregressive over FAST DCT action tokens","1/2 cameras","lerobot","exact action tokens"),
 ("smolvla","Robotics VLA","Hugging Face","lerobot/smolvla_base","450M VLA, whole policy ~0.9 GB","2/3 cameras","lerobot","action MSE"),
 ("gr00t_n15","Robotics VLA","NVIDIA","nvidia/GR00T-N1.5-3B","Eagle VLM + 16-layer DiT flow-matching action head","1/2 cameras","Isaac-GR00T","action MSE"),
 ("openvla_7b","Robotics VLA","OpenVLA","openvla/openvla-7b","DINOv2+SigLIP + Llama-2 emitting action tokens","1 camera, batch 1/8","vLLM","exact action tokens"),
 ("act_aloha","Robotics policy","Hugging Face","lerobot/act_aloha_sim_transfer_cube_human","ResNet-18 + small CVAE transformer, chunk 100","batch 1","lerobot","action rtol"),
 ("diffusion_pusht","Robotics policy","Hugging Face","lerobot/diffusion_pusht","ResNet-18 + 1D conv UNet, 100 DDPM steps","batch 1, 100/10 steps","lerobot","per-step rtol"),
 ("sam21_large","Segmentation","Meta","facebook/sam2.1-hiera-large","prompt encoder + mask decoder; per-frame tracking step","1/4/16 prompts; 100-frame video","sam2","mask IoU ≥ 0.99"),
 ("depth_anything_v2_s","Depth","Depth Anything","depth-anything/Depth-Anything-V2-Small-hf","DINOv2-S + DPT head","518², batch 1/16","transformers","depth rtol"),
 ("rtdetr_v2_r50","Detection","Baidu","PekingU/rtdetr_v2_r50vd","ResNet-50 + deformable-attention decoder","640², batch 1/16","transformers","box/score rtol"),
 ("chronos2","Time series","Amazon","amazon/chronos-2","one patched forward","context 512/2048/8192, 1 or 1,024 series","chronos-forecasting","quantile rtol"),
 ("timesfm25","Time series","Google","google/timesfm-2.5-200m-pytorch","patched decoder, 20 layers","context 512/16k, batch 1/1024","timesfm","forecast rtol"),
 ("esmfold_v1","Protein structure","Meta / Biohub","facebook/esmfold_v1","ESM-2 3B + 48 folding-trunk blocks with triangular attention/multiplication on the N×N pair + IPA structure module","N = 128 / 384 / 1024 residues","transformers (EsmForProteinFolding)","Cα-RMSD / lDDT vs reference, distogram rtol"),
 ("esmfold21","Protein structure","Biohub","biohub/ESMFold2.1","all-atom: sliding-window trunk looped 20× + 12-layer diffusion head","N = 256 / 1024 residues","esm / transformers 5.16-dev","RMSD / lDDT"),
 ("boltz2","Protein structure","Boltz","boltz-community/boltz-2","MSA module + Pairformer (triangle mult + attention) + atom-level diffusion steps + affinity head","N = 256 / 768 tokens, 200 diffusion steps","boltz","pair rtol at fixed noise, RMSD / lDDT"),
 ("rfdiffusion","Protein design","IPD","github:RosettaCommons/RFdiffusion","SE(3)-Transformer over residue frames, 50 denoising steps","100 / 300 residues","RFdiffusion repo","frame RMSD at fixed noise"),
 ("esm3_open","Protein generative","EvolutionaryScale","EvolutionaryScale/esm3-sm-open-v1","multi-track (sequence / structure / function) transformer with a geometric-attention first block","L = 256 / 1024, iterative unmasking","esm","per-track logits rtol"),
 ("evo2_7b","DNA LM","Arc Institute","arcinstitute/evo2_7b","StripedHyena 2: short / medium / long FFT convolutions + a few attention layers","8k / 131k bp prefill + decode","evo2 (vortex)","logits rtol, conv-state rtol"),
 ("hyenadna_1m","DNA LM","Hazy Research","LongSafari/hyenadna-large-1m-seqlen-hf","pure Hyena with implicit MLP-generated filters, no attention","32k / 1M bp","transformers (remote code)","logits rtol"),
 ("caduceus_ps","DNA LM","Kuleshov group","kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16","bidirectional Mamba with reverse-complement equivariance (7.7M params: all scan)","131k bp, batch 1/16","transformers (remote code)","logits rtol + RC equivariance"),
 ("borzoi","Genomics","Calico","johahi/borzoi-replicate-0","1D conv U-Net over 524 kb + attention at the bottleneck","524 kb, batch 1/4","borzoi-pytorch","track RMSE / Pearson"),
 ("aurora","Weather","Microsoft","microsoft/aurora","Perceiver encoder/decoder over pressure levels + 3D Swin U-Net over lat × lon × level","0.25° global, 1 and 40 rollout steps","microsoft-aurora","field RMSE / ACC per step"),
 ("fourcastnet3","Weather","NVIDIA","nvidia/fourcastnet3","spherical neural operator: forward / inverse spherical-harmonic transforms in every block","0.25° global, 1 / 60 steps","earth2studio + torch-harmonics","field RMSE, spectral rtol"),
 ("aifs_single_2","Weather","ECMWF","ecmwf/aifs-single-2.0","grid → icosahedral-mesh GNN encoder + sliding-window transformer processor + decoder","N320 grid, 1 / 40 steps","anemoi-inference","field RMSE / ACC"),
 ("corrdiff","Weather downscaling","NVIDIA","nvidia/corrdiff-era5-hrrr","UNet regression + EDM diffusion residual, 18 steps at 3 km","CONUS 3 km, batch 1 / 8 ensembles","physicsnemo","field RMSE / CRPS at fixed noise"),
 ("mace_mpa_0","Materials","MACE","mace-foundations/mace-mpa-0","E(3)-equivariant message passing: Clebsch-Gordan tensor products + symmetric contraction","64 / 1k / 10k atoms, MD step","mace-torch","energy / force MAE, irrep rtol"),
 ("mattergen","Materials","Microsoft","microsoft/mattergen","joint diffusion over coordinates, lattice and atom types with a periodic equivariant GNN","batch 64 crystals × 1000 steps","mattergen","coordinate / lattice RMSD at fixed noise"),
 ("fno_active_matter","PDE surrogate","Polymathic AI","polymathic-ai/FNO-active_matter","Fourier neural operator: FFT → 16³ mode mixing → inverse FFT","256² grid, 1 / 100 rollout steps","the_well / neuraloperator","field RMSE"),
 ("domino_drivaerml","CFD surrogate","NVIDIA","nvidia/domino_drivaerml","multiscale local point-cloud operator (no global attention)","100k / 1M surface points","physicsnemo","pressure / shear RMSE, Cd"),
 ("aion_base","Astronomy","Polymathic AI","polymathic-ai/aion-base","any-to-any transformer over ~40 VQ-tokenized modalities with ~10 small codecs","image + spectrum + catalog inputs","aion","per-modality logits rtol"),
]

# ---------------------------------------------------------------- shapes
CTX = {"s2k": 2048, "s8k": 8192, "s32k": 32768, "s128k": 131072}
GRID = {
    "xs": [(1,"s2k"),(8,"s2k"),(32,"s2k"),(128,"s2k"),(1,"s32k"),(8,"s32k"),(1,"s128k")],
    "m":  [(1,"s2k"),(8,"s2k"),(32,"s2k"),(1,"s32k"),(8,"s32k"),(1,"s128k")],
    "l":  [(1,"s2k"),(8,"s2k"),(1,"s32k")],
    "mg": [(1,"s2k"),(8,"s2k")],
}
VARIANT_GRID = [(1,"s2k"),(8,"s2k")]
#: Speculative variants also run at b32, where verifying several tokens per step lifts the
#: step's arithmetic intensity toward the ridge.
SPEC_GRID = [(1,"s2k"),(8,"s2k"),(32,"s2k")]
#: Prefill configs: long prompts and a short output, scored mostly on TTFT. A prefill of
#: thousands of tokens is compute-bound, the counterweight to the memory-bound decode grid.
PREFILL_GRID = {
    "xs": [(1,"s8k"),(8,"s8k"),(1,"s32k")],
    "m":  [(1,"s8k"),(8,"s8k"),(1,"s32k")],
    "l":  [(1,"s8k"),(1,"s32k")],
    "mg": [(1,"s8k")],
}
#: Decode at batch 512, only for models whose per-request state stays small (state-space,
#: recurrent, and hybrids that are mostly linear attention). Everywhere else a large batch's KV
#: reads grow with it and keep the step memory-bound (each request's cache is read for it alone),
#: so b512 would not change the regime; here the weight GEMMs dominate and the step reaches the ridge.
LARGE_BATCH = [(512,"s2k")]
LARGE_BATCH_MODELS = {"mamba_codestral_7b","falcon_mamba_7b","xlstm_7b","rwkv7_7b","jamba_reasoning_3b",
                      "nemotron3_nano_30b_a3b","superapriel_15b","granite40_h_tiny","qwen4_35b_a3b","gemma4_e4b"}
SHORT_ONLY = {"diffusion-lm","enc-dec"}

def rec(repo): return SURVEY.get(repo) or EXTRA.get(repo) or {}

def native(repo):
    r = rec(repo)
    p = " ".join(str(r.get(k) or "") for k in ("precision","quant","dtype","quantization_config")).lower()
    for k,v in [("w4a4","nvfp4"),("nvfp4","nvfp4"),("modelopt","nvfp4"),("mxfp4","mxfp4"),("fp4","nvfp4"),("fp8","fp8"),("awq","awq"),
                ("int4","int4"),("w4a16","int4"),("ternary","ternary"),("bitnet","ternary"),("f32","fp32"),("fp32","fp32")]:
        if k in p: return v
    return "bf16"

def maxpos(repo):
    r = rec(repo)
    return r.get("max_pos") or r.get("max_position_embeddings") or 10**9

def serve_configs(m):
    """Every serve config of model *m*, structured: name, batch, band, mode (decode / prefill),
    the weights variant (label, repo) and the draft (label, repo, axis), or None."""
    key, vendor, fam, tier, repo, note, variants = m
    variants = list(variants) + LORA_VARIANTS.get(key, [])
    base = native(repo)
    t = "mg" if tier.startswith("mg") else tier
    fits = lambda c: CTX[c] <= maxpos(repo)
    out = []
    def add(name, b, c, mode="decode", weights=None, draft=None):
        out.append(dict(name=name, batch=b, band=c, mode=mode, weights=weights, draft=draft))
    grid = GRID[t]
    if fam in SHORT_ONLY:
        grid = [g for g in grid if g[1]=="s2k" and g[0]<=8]
    for b, c in grid:
        if fits(c): add(f"{base}_b{b}_{c}", b, c)
    if key in LARGE_BATCH_MODELS:
        for b, c in LARGE_BATCH:
            add(f"{base}_b{b}_{c}", b, c)
    if fam not in SHORT_ONLY:
        prefill = [(b, c) for b, c in PREFILL_GRID[t] if fits(c)]
        # A context too short for the 8k band prefills at 2k: still ~2,000 tokens per weight read.
        for b, c in prefill or [(b, "s2k") for b, c in PREFILL_GRID[t] if c == "s8k"]:
            add(f"{base}_prefill_b{b}_{c}", b, c, mode="prefill")
    for axis, label, vrepo in variants:
        for b, c in (SPEC_GRID if axis == SP and t != "mg" else VARIANT_GRID):
            if axis in (SP, LORA):
                add(f"{base}_{label}_b{b}_{c}", b, c, draft=(label, vrepo, axis))
            else:
                add(f"{label}_b{b}_{c}", b, c, weights=(label, vrepo))
        if axis == Q:
            # A quantized checkpoint's prefill runs at the low-precision peak: its own counterpart.
            add(f"{label}_prefill_b1_s8k", 1, "s8k", mode="prefill", weights=(label, vrepo))
    return out

def serve_shapes(m):
    return [c["name"] for c in serve_configs(m)]

def status(repo, fam=None):
    if fam == "diffusion-lm": return "denoising oracle (teacher forcing doesn't apply)"
    r = rec(repo)
    if not r: return "unverified repo"
    why = []
    remote = r.get("trust_remote_code") or r.get("auto_map") or "custom code" in str(r.get("notes","")) or (r.get("tf_min") is None and repo in SURVEY)
    tf = ver(r.get("tf_min") or r.get("transformers_version"))
    if remote: why.append("remote code")
    elif tf and tf > TF_LOCK: why.append("transformers ≥ " + ".".join(map(str, tf)))
    vl = r.get("vllm")
    if repo not in SURVEY or vl is None:
        a = r.get("arch")
        if a in VLLM_PINNED: pass
        else: why.append("vLLM main only (unpinned)" if a and a in VLLM_MAIN else "no vLLM baseline")
    elif not ({"text_generation","multimodal","transformers_supported","speculative_decoding"} & set(vl)): why.append("no vLLM baseline")
    if native(repo) in ("nvfp4","awq","int4","ternary"): why.append(f"{native(repo)} in the reference image")
    return "; ".join(why) or "ready"

def sha(repo):
    r = rec(repo)
    if r.get("sha"): return r["sha"][:12]
    return DOC_SHAS.get(repo, "")

SECTIONS = [
    ("Speech recognition", ("ASR",)),
    ("Full-duplex and speech-to-speech", ("duplex", "speech translation")),
    ("Text-to-speech", ("TTS",)),
    ("Audio codecs", ("codec",)),
    ("Other speech and audio", ("diarization", "VAD", "Speaker", "SSL", "Audio-text", "Audio classification", "separation", "enhancement", "Music")),
    ("Omni and unified generation", ("Omni", "Unified")),
    ("Embedding and retrieval", ("Embedding", "Reranker")),
    ("Vision-language and OCR", ("VLM", "OCR")),
    ("Vision encoders and perception", ("encoder", "Segmentation", "Depth", "Detection")),
    ("Image and video generation", ("Image", "Video")),
    ("Robotics", ("Robotics",)),
    ("Biology", ("Protein", "DNA", "Genomics", "RNA", "cell")),
    ("Weather, physics and other science", ("Weather", "Materials", "PDE", "CFD", "Astronomy")),
    ("Time series", ("Time series",)),
]
def other_sections():
    left = list(OTHER); out = []
    for title, keys in SECTIONS:
        ms = [o for o in left if any(k.lower() in o[1].lower() for k in keys)]
        left = [o for o in left if o not in ms]
        if ms: out.append((title, ms))
    if left: out.append(("Other", left))
    return out

def access(repo):
    r = rec(repo)
    flags = []
    g = r.get("gated")
    if g and str(g).lower() not in ("false", "no", "none"): flags.append("gated")
    lic = str(r.get("license") or r.get("gated_license") or "").lower()
    if "nc" in lic.replace("-", " ").split() or "non-commercial" in lic or "noncommercial" in lic or "cc-by-nc" in lic or "cpml" in lic: flags.append("NC")
    if repo in NC_OVERRIDE and "NC" not in flags: flags.append("NC")
    return ", ".join(flags) or "open"
NC_OVERRIDE = {"coqui/XTTS-v2", "bosonai/higgs-tts-3-4b", "fishaudio/s2-pro", "black-forest-labs/FLUX.1-Kontext-dev"}

def compact(shapes):
    """bf16_b1_s2k, bf16_b8_s2k, fp8_b1_s2k -> 'bf16: b1·8 @2k · fp8: b1 @2k'"""
    groups = OrderedDict()
    for sh in shapes:
        head, b, c = sh.rsplit("_", 2)
        groups.setdefault(head, OrderedDict()).setdefault(c, []).append(b[1:])
    parts = []
    for head, by_ctx in groups.items():
        parts.append(f"`{head}` " + ", ".join(f"b{'·'.join(bs)} @{c[1:]}" for c, bs in by_ctx.items()))
    return "; ".join(parts)

def gpus(tier): return int(tier.split("-")[1]) if tier.startswith("mg") else 1

# ---------------------------------------------------------------- render
def main():
    rows = []
    md = []
    n_serve = sum(len(serve_shapes(m)) for m in SERVE)
    n_layer = sum(len(C.layer_configs(l[0])) for l in LAYER)
    n_other = sum(len(C.expand(C.OTHER_CONFIGS[o[0]])) for o in OTHER)
    vendors = sorted({m[1] for m in SERVE} | {l[1] for l in LAYER} | {o[2] for o in OTHER})
    md += ["# Megakernel lineup (proposal)", "",
      "A deliberately over-complete list to prune from. Each row is a model directory "
      "(`tasks/megakernels/<model>/`); each config is a task directory under it. "
      "Checkpoint facts were read from the Hugging Face API on 2026-12-09; the survey behind it "
      "is in [megakernel-catalog.md](megakernel-catalog.md). "
      "Generated by `scripts/megakernel_lineup/lineup.py` (models) and `configs.py` (config grids): edit those and rerun to prune.", "",
      f"- **Serve tasks:** {len(SERVE)} models, {n_serve} configs. End-to-end greedy serving through the existing chat contract.",
      f"- **Layer tasks:** {len(LAYER)} models too big for one GPU, {n_layer} configs. One real decoder layer as a megakernel.",
      f"- **Non-LLM:** {len(OTHER)} models, {n_other} configs. Each domain needs its own contract.",
      f"- **Total:** {n_serve + n_layer + n_other} configs (task directories) before pruning.",
      f"- **Vendors:** {len(vendors)}. Qwen/Alibaba accounts for {sum(m[1]=='Alibaba' for m in SERVE)} of the {len(SERVE)} serve models.", "",
      "## Config grammar", "",
      "A serve config is `<weights>[_<draft>]_b<B>_s<L>`:",
      "- `<weights>`: the checkpoint's precision, or a variant checkpoint (`fp8`, `w8a8`, `w4a16`, `awq`, `int4`, `nvfp4`, `sparse24` (2:4), `sparse24_fp8`, `sparse_attn`).",
      "- `<draft>`: a second checkpoint mounted for speculative decoding (`eagle3`, `dflash`, `dspark`, `mtp`, `assistant`, `draftNb`) or a LoRA adapter (`lora_*`). "
      "Greedy speculation is lossless, so the token gate is unchanged; the draft only changes what is fast.",
      "- `b<B>`: requests in flight (closed loop): 1, 8, 32 or 128.",
      "- `s<L>`: prompt-length band: `s2k` = 256–2k, `s8k` = 2k–8k, `s32k` = 16k–32k, `s128k` = 64k–128k (only where the context allows). "
      "A decode request generates 256 tokens; the band fixes the KV length the decode steps read.",
      "- `_prefill_`: a prefill config. Prompts in the band, 16 output tokens, scored on TTFT: the compute-bound counterpart of the decode grid "
      "(a prefill of thousands of tokens reads each weight once for thousands of tokens).", "",
      "In the tables, configs are written compactly: `bf16` b1·8·32 @2k; b1·8 @32k means `bf16_b1_s2k`, `bf16_b8_s2k`, `bf16_b32_s2k`, `bf16_b1_s32k`, `bf16_b8_s32k`. "
      "The CSV has one row per config.", "",
      "What is not a config axis, and why:",
      "- **KV-cache quantization** (FP8/FP4 KV): it changes the logits, so the teacher-forced token gate would have to be recalibrated per format. It could be added as its own weights-like axis with its own reference.",
      "- **Agent-chosen quantization**: the reference is the checkpoint as published. A task can only be as quantized as a published checkpoint, which is why the quantization axis lists checkpoints, not formats.",
      "- **Stacked variants** (a quantized checkpoint plus a draft, e.g. `fp8_eagle3`): left out to keep the grid small; drafts are paired with the base precision only. Any pair can be added where both checkpoints exist.",
      "- **Output length**: fixed at 256 tokens so a task's cost is predictable; the prompt band is what moves the KV length.", "",
      "Grid by tier: launch-bound tiny models (`xs`) get b1–b128 at 2k, b1/b8 at 32k and b1 at 128k. "
      "Mid models (`m`) drop b128. Models that fill most of a GPU (`l`) get b1/b8 at 2k and b1 at 32k. "
      "Multi-GPU (`mg-N`) gets b1/b8 at 2k. Every variant checkpoint gets b1 and b8 at 2k; speculative ones also b32. "
      "Diffusion LMs and encoder-decoders get b1/b8 at 2k only.",
      "",
      "Compute-bound counterparts (decode at batch ≤128 is memory-bound for every model here): "
      "prefill at b1/b8 over `s8k` and b1 over `s32k` (`l`: b1 only; `mg`: b1 at `s8k`); a prefill per quantized checkpoint (b1 at `s8k`, at that format's peak); "
      "and decode at b512 over `s2k` for the models whose decode state stays small (state-space, recurrent, mostly-linear hybrids). "
      "For every other model a larger batch doesn't change the regime: each request's KV cache is read for that request alone, so the KV reads grow with the batch "
      "and keep decode memory-bound (at b512 they are 50–98% of a dense model's step bytes).", "",
      "Status says what each model waits for in the current HLS image (vLLM 0.22.1, transformers 5.13.1): "
      "`ready`, `transformers ≥ X`, `remote code`, a quantization library, or `vLLM main only` (the architecture is in vLLM's main-branch registry but wasn't checked against the pinned 0.22.1). `no vLLM baseline` needs another baseline server.", "",
      "## Serve tasks", ""]
    fams = [("dense","Dense"),("quant","Natively low-bit"),("moe","Mixture of experts"),("mla","Latent attention (MLA) and MoE"),
            ("hybrid","Hybrid, linear attention"),("ssm","State-space"),("rnn","Recurrent"),("looped","Looped / recurrent depth"),
            ("sparse","Sparsity"),("enc-dec","Encoder-decoder"),("diffusion-lm","Diffusion LMs")]
    single = [m for m in SERVE if not m[3].startswith("mg")]
    multi = [m for m in SERVE if m[3].startswith("mg")]
    for fam, title in fams:
        ms = [m for m in single if m[2] == fam]
        if not ms: continue
        md += [f"### {title}", "", "| Model | Vendor | Checkpoint @ commit | Tier | Distinctive for a megakernel | Configs | Variants | Status |", "|---|---|---|---|---|---|---|---|"]
        for m in ms:
            key, vendor, f, tier, repo, note, variants = m
            sh = serve_shapes(m)
            var = ", ".join(f"`{l}` ({r})" for _,l,r in variants + LORA_VARIANTS.get(key, [])) or "–"
            md.append(f"| `{key}` | {vendor} | `{repo}` @ {sha(repo)} | {tier} | {note} | {len(sh)}: {compact(sh)} | {var} | {status(repo,f)} |")
            for s in sh: rows.append(["serve", key, s, vendor, f, tier, gpus(tier), repo, sha(repo), status(repo,f)])
        md.append("")
    md += ["### Multi-GPU (optional)", "", "| Model | Vendor | Checkpoint @ commit | GPUs | Distinctive | Configs | Status |", "|---|---|---|---|---|---|---|"]
    for m in multi:
        key, vendor, f, tier, repo, note, variants = m
        sh = serve_shapes(m)
        md.append(f"| `{key}` | {vendor} | `{repo}` @ {sha(repo)} | {gpus(tier)} | {note} | {len(sh)}: {compact(sh)} | {status(repo,f)} |")
        for s in sh: rows.append(["serve", key, s, vendor, f, tier, gpus(tier), repo, sha(repo), status(repo,f)])
    md += ["", "### Example: one model's task directories", "", "```"]
    md += [f"tasks/megakernels/llama31_8b/{s}/" for s in serve_shapes(next(m for m in SERVE if m[0]=="llama31_8b"))]
    md += ["```", "",
      "## Layer tasks (models too big for one GPU)", "",
      "The MegaMoE-style unit: one real decoder layer of a frontier model as a single megakernel on one GPU. "
      "The task ships that layer's real weights (sliced from the checkpoint) and inputs captured from a full-model run over the same "
      "PG-19 windows: the hidden state entering the layer and the KV cache / recurrent state it attends to. "
      "The output hidden state (and updated cache) must match the reference layer within a bf16 tolerance; the launch budget is one kernel per call. "
      "This needs a tensor-in/tensor-out contract in HLS: the chat contract and the token gate don't apply.", "",
      "Configs are generated per layer type, because a hybrid model's layers are different kernels:",
      "- attention layers (KV grows with context): `<type>_t<T>_s<L>` for T = 1, 8, 64 decode tokens and a 2,048-token prefill chunk at a 2k KV, and T = 1, 8 at a 32k KV;",
      "- recurrent layers (KDA, Gated DeltaNet, Mamba-2: constant state): `<type>_t<T>_s2k` for T = 1, 8, 64 and 2,048 (the KV length doesn't change their cost);",
      "- MoE: `moe_t256` and `moe_t4096` (the expert GEMMs at a decode-batch and at a prefill token count: fine-grained experts see ~8 tokens each at 256, real tiles at 4,096), "
      "and `moe_ep4_t256` / `moe_ep4_t4096` (the MoE block split expert-parallel over 4 GPUs, dispatch and combine included; optional). "
      "Nemotron's MoE is its own layer type, so it gets `latent_moe_t1/8/64/256/4096` and `latent_moe_ep4_t256/4096` instead.",
      "- The `t2048` and `t4096` configs are the compute-bound ones: every decode config of a layer is memory-bound (MLA attention at 32k comes close to the ridge).",
      "- `t<T>` is tokens in the decode step (requests in flight). Each config ships the layer's real weights plus captured inputs; the type names say what is fused (e.g. `kda_moe` = KDA mixer plus the MoE FFN).",
      "- Models that are also served end to end on 4 GPUs (`glm53_flash`, `nemotron3_ultra`) appear in both lists.",
      "- The multi-GPU serve list assumes a node of 8×B200 (1.44 TB) at most; `mg-8` models also fit 4×B300 (1.15 TB).",
      "", "| Model | Vendor | Checkpoint @ commit | Attention | FFN | Note | Configs |", "|---|---|---|---|---|---|---|"]
    for key, vendor, repo, att, ffn, note in LAYER:
        cf = C.layer_configs(key)
        md.append(f"| `{key}` | {vendor} | `{repo}` @ {sha(repo)} | {att} | {ffn} | {note} | {len(cf)}: " + ", ".join(f"`{c}`" for c in cf) + " |")
        for g in cf: rows.append(["layer", key, g, vendor, "layer", "layer", 4 if "ep4" in g else 1, repo, sha(repo), "needs a tensor contract"])
    md += ["", "## Non-LLM models", "",
      "Each domain needs its own contract, driver and verifier. Configs are listed per model; each becomes a task directory the same way. "
      "Some of these are tiny (VAD, speaker embedding, codecs): there the megakernel's job is the whole pipeline in one launch, and batch or stream count is the main config. "
      "Access flags: `gated` needs a click-through on Hugging Face; `NC` is a non-commercial licence, which may rule a checkpoint out of a public benchmark.", "",
      "Config axes (a name joins `<axis><value>` with `_`):",
      "- **Audio:** `a` = input audio length; `b` = batch of independent clips; `st` = concurrent live streams, each fed one chunk per call; `chunk` = streaming chunk size; "
      "`conv` = concurrent duplex conversations, one 80 ms frame each per call; `t` = length of speech to generate; `ph` = phonemes per utterance; `spk` = speakers; "
      "`enc` / `dec` / `decframe` = codec encode, decode, or streaming decode of one frame; `frame` = one streaming step; `task` = ASR or speech translation.",
      "- **Text / vision:** `bl` = batch × sequence length; `pairs` = query-document pairs × length; `r` = image resolution; `img` / `imgs` / `vid` = image size, image count, video frames; `inp` = input modality.",
      "- **Generation:** `step` = one denoising step (the megakernel unit); `loop` = the whole sampling loop in one launch; `steps` / `nfe` = sampling steps; `res`, `f`, `dur` = video resolution, frames, duration; "
      "`chunk` with `kv0` / `kvfull` = an autoregressive video chunk with an empty or a full KV cache; `cfg` = classifier-free guidance; `refs` = reference images; `cond` = text or image conditioning.",
      "- **Robotics:** `cam` = camera views; `steps` = flow-matching steps for the action chunk.",
      "- **Science:** `n` = residues; `len` = sequence length (bp or tokens); `atoms`, `pts`, `grid` = system size; `ens` = ensemble members; `rollout<N>` = N autoregressive steps in one call; `mdstep` / `denoisestep` / `diffstep` = one step of that loop.",
      "- **Precision:** native (bf16 or fp32) unless a `prec` value names a published lower-precision checkpoint (e.g. Nemotron-3.5-Transcribe's FP8 / NVFP4 siblings, MAGI-1's FP8 distill).",
      "- `gpus2` marks the two non-LLM models that need two GPUs.", ""]
    for title, ms in other_sections():
        md += [f"### {title}", "", "| Model | Domain | Vendor | Checkpoint @ commit | Unit of work | Configs | Baseline | Correctness | Access |", "|---|---|---|---|---|---|---|---|---|"]
        for key, dom, vendor, repo, unit, cfg, base, corr in ms:
            cf = C.expand(C.OTHER_CONFIGS[key])
            md.append(f"| `{key}` | {dom} | {vendor} | `{repo}` @ {sha(repo) or '(GitHub)'} | {unit} | {len(cf)}: " + ", ".join(f"`{c}`" for c in cf) + f" | {base} | {corr} | {access(repo)} |")
            for c in cf: rows.append(["other", key, c, vendor, dom, title, 2 if "gpus2" in c else 1, repo, sha(repo), f"needs a {dom} contract; {access(repo)}"])
        md.append("")
    ready = sum(1 for m in SERVE if status(m[4], m[2]) == "ready")
    md += ["", "## Counts", "",
      f"- Serve: {len(SERVE)} models ({len(single)} single-GPU, {len(multi)} multi-GPU), {n_serve} configs; {ready} models are `ready` on the current image.",
      f"- Layer: {len(LAYER)} models, {n_layer} configs.",
      f"- Non-LLM: {len(OTHER)} models, {n_other} configs: " + ", ".join(f"{t.lower()} {len(ms)}" for t, ms in other_sections()) + ".",
      f"- Distinct models: {len({m[0] for m in SERVE} | {l[0] for l in LAYER} | {o[0] for o in OTHER})}; vendors: {len(vendors)}.", ""]
    (OUT / "megakernel-lineup.md").write_text("\n".join(md))
    with open(OUT / "megakernel-lineup.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["kind","model","config","vendor","family","tier","gpus","checkpoint","commit","status"]); w.writerows(rows)
    print(len(SERVE), n_serve, len(LAYER), n_layer, len(OTHER), ready, len(vendors))

if __name__ == "__main__":
    main()
