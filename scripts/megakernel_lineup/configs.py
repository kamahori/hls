"""Explicit config sets for the non-LLM models and the per-layer tasks.

A model's spec is a list of blocks; each block is an ordered dict of axis -> values and expands
to the cartesian product. A config name joins `<axis><value>` with `_` (an empty axis name means
the value stands alone, e.g. the op `enc`).
"""
from itertools import product

def G(**axes):
    return [(k.rstrip("_"), [str(x) for x in (v if isinstance(v, (list, tuple)) else [v])]) for k, v in axes.items()]

import re
TASK_DIR = re.compile(r"[a-z][a-z0-9_]*")
def clean(name):
    """Make a config name a valid HLS task directory name."""
    n = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    n = re.sub(r"_+", "_", n)
    assert TASK_DIR.fullmatch(n), name
    return n

def expand(spec):
    out = []
    for block in spec:
        keys = [k for k, _ in block]
        for combo in product(*[vs for _, vs in block]):
            name = clean("_".join(f"{'' if k in ('op', 'mode') else k}{v}" for k, v in zip(keys, combo)))
            if name not in out: out.append(name)
    return out

def expand_axes(spec):
    """``expand``, with each config's axes: ``[(name, {axis: value})]``. Numeric values are ints."""
    out, seen = [], set()
    for block in spec:
        keys = [k for k, _ in block]
        for combo in product(*[vs for _, vs in block]):
            name = clean("_".join(f"{'' if k in ('op', 'mode') else k}{v}" for k, v in zip(keys, combo)))
            if name in seen:
                continue
            seen.add(name)
            out.append((name, {k: (int(v) if v.isdigit() else v) for k, v in zip(keys, combo)}))
    return out


# ---------------------------------------------------------------- domain templates
ASR_OFFLINE   = [G(a=["5s", "30s", "120s"], b=[1, 16])]
ASR_LLM       = [G(a=["30s"], b=[1, 8]), G(a=["10min"], b=[1])]
ASR_STREAM    = [G(chunk=["160ms", "560ms", "1120ms"], st=[1, 64])]
DUPLEX        = [G(op="frame80ms", conv=[1, 8, 32])]
TTS_AR        = [G(t=["10s", "60s"], b=[1, 8, 32])]
TTS_STREAM    = [G(op="frame", st=[1, 8, 32])]
CODEC         = [G(op=["enc", "dec"], a=["1s", "10s"], b=[1, 32])]
CODEC_STREAM  = CODEC + [G(op="decframe", st=[1, 64])]
SPK_EMB       = [G(a=["3s", "10s"], b=[1, 256])]
AUDIO_ENC     = [G(a=["10s", "30s"], b=[1, 64])]
VAD           = [G(op="frame", st=[1, 64, 1024])]
TEXT_EMB      = [G(bl=["1x32", "1x512", "32x128", "8x4096"])]
VIS_ENC       = [G(r=[224, 518], b=[1, 64, 256])]
VLM           = [G(img=[448, 1344], b=[1, 8]), G(vid="8f", b=[1])]
IMG_GEN       = [G(op="step", r=[512, 1024], b=[1, 4]), G(op="loop", r=[1024], b=[1])]
VID_GEN       = [G(op="step", res=["480p", "720p"], f=[33, 81]), G(op="loop", res=["480p"], f=[81])]
VID_AR        = [G(op="chunk", res=["480p"], kv=["0", "full"], b=[1, 4])]
VLA           = [G(cam=[1, 2, 3], b=[1, 8])]

# ---------------------------------------------------------------- per model
OTHER_CONFIGS = {
 # speech recognition
 "whisper_v3_turbo": [G(a=["30s"], b=[1, 8, 64]), G(op="decstep", b=[1, 64])],
 "parakeet_tdt_06b": ASR_OFFLINE, "parakeet_ctc_11b": ASR_OFFLINE, "parakeet_rnnt_11b": ASR_OFFLINE,
 "canary_1b_v2": [G(task=["asr", "ast"], a=["5s", "30s"], b=[1, 16])],
 "canary_qwen_25b": ASR_LLM, "nemotron35_transcribe": ASR_LLM + [G(prec=["fp8", "nvfp4"], a=["30s"], b=[8])],
 "nemotron35_asr_streaming": ASR_STREAM, "parakeet_eou_120m": [G(chunk=["160ms"], st=[1, 64, 256])],
 "multitalker_parakeet": [G(spk=[2, 4], st=[1, 16])],
 "citrinet_1024": ASR_OFFLINE, "omniasr_ctc_1b": ASR_OFFLINE, "sensevoice_small": ASR_OFFLINE,
 "qwen3_asr_17b": ASR_LLM, "granite_speech_5": ASR_LLM, "granite_speech_nar": [G(a=["5s", "30s"], b=[1, 8])],
 "voxtral_realtime_4b": [G(chunk=["480ms"], st=[1, 16])], "kyutai_stt_1b": [G(op="frame80ms", st=[1, 64])],
 "moonshine_base": [G(a=["2s", "10s", "30s"], b=[1, 16])],
 # duplex
 "moshiko": DUPLEX, "personaplex_7b": DUPLEX, "hibiki_zero_3b": DUPLEX,
 "minicpm_o_45": [G(op="chunk1s", inp=["audio", "audio+video"], conv=[1, 4])],
 # TTS
 "kyutai_tts_16b": TTS_STREAM, "csm_1b": TTS_STREAM, "dia2_2b": [G(t=["20s", "60s"], b=[1, 4])],
 "cosyvoice3": TTS_AR + [G(op="flowstep", t=["10s"], b=[1, 8])], "chatterbox": TTS_AR, "indextts25": TTS_AR,
 "spark_tts": TTS_AR, "llasa_1b": TTS_AR, "kani_tts2": TTS_AR, "zonos3_mini": TTS_AR, "higgs_tts3": TTS_AR,
 "fish_s2_pro": TTS_AR, "parler_mini": TTS_AR, "xtts_v2": [G(t=["10s"], b=[1, 8])], "magpie_tts": TTS_AR,
 "qwen3_tts_06b": TTS_STREAM + [G(t=["10s"], b=[1, 4])], "orpheus_3b": TTS_STREAM,
 "vibevoice_15b": [G(t=["60s", "10min"], spk=[1, 4])],
 "maskgct": [G(t=["10s"], steps=[25, 50], b=[1, 8])], "f5_tts": [G(t=["10s"], nfe=[16, 32], b=[1, 8])],
 "fastpitch_hifigan": [G(ph=[20, 200], b=[1, 32])], "melotts": [G(ph=[20, 200], b=[1, 32])],
 "kokoro_82m": [G(ph=[20, 100, 400], b=[1, 32])],
 # codecs
 "dac_44k": CODEC, "encodec_24k": CODEC, "snac_24k": CODEC, "xcodec2": CODEC, "vibevoice_tokenizer": CODEC,
 "nano_codec": CODEC_STREAM, "mimi": CODEC_STREAM,
 # other speech / audio
 "pyannote_community1": [G(a=["1min", "10min", "60min"])],
 "nemotron3_diarization": [G(a=["10min", "60min"]), G(chunk=["1s"], st=[1, 16])],
 "titanet_large": SPK_EMB, "ecapa_voxceleb": SPK_EMB, "silero_vad": VAD, "marblenet_vad": VAD,
 "wavlm_large": AUDIO_ENC, "clap_htsat": AUDIO_ENC, "ast_audioset": AUDIO_ENC,
 "sepformer": [G(a=["4s", "30s"], spk=[2], b=[1, 8])], "se_den_sb": [G(a=["4s", "30s"], steps=[10, 50])],
 "musicgen_small": [G(t=["10s", "30s"], b=[1, 4])],
 # omni / unified
 "qwen25_omni_3b": [G(inp=["speech10s", "speech60s"], b=[1, 4])], "qwen3_omni_30b": [G(inp=["speech10s", "speech60s", "video30s"], b=[1, 4])],
 "nemotron3_nano_omni": [G(inp=["audio30s", "image", "video30s"], b=[1, 8])], "kimi_audio_7b": [G(inp=["speech10s", "speech60s"], b=[1])],
 "lfm3_omni_2b": [G(inp=["speech10s"], b=[1, 8, 32])],
 "bagel_7b_mot": [G(op="understand", b=[1, 8]), G(op="genstep", r=[512, 1024], b=[1])],
 "janus_pro_7b": [G(op="genimg384", cfg=["on"], b=[1, 8]), G(op="understand", b=[1])],
 "ming_lite_omni": [G(op=["speechout", "imagegen"], b=[1])], "ming_flash_omni_2": [G(op=["speechout", "imagegen"], b=[1], gpus=[2])],
 # embedding / retrieval
 "qwen3_embedding_06b": TEXT_EMB + [G(prec="fp8", bl=["32x128"])], "bge_m3": [G(bl=["1x64", "32x256", "4x8192"], heads=["dense", "all"])],
 "gte_modernbert": [G(bl=["1x128", "64x512", "8x8192"])], "minilm_l6": [G(bl=["1x32", "256x128"])],
 "qwen3_reranker_06b": [G(pairs=["1x1024", "32x1024"])],
 # VLM / OCR
 "qwen3_vl_2b": VLM, "smolvlm2_22b": [G(imgs=[1, 4], b=[1, 8])], "gemma3n_e4b": [G(inp=["text", "image", "audio30s"], b=[1])],
 "florence2_large": [G(task=["caption", "ocr", "detect"], b=[1, 16])], "deepseek_ocr": [G(mode=["base", "tiled"], b=[1, 8])],
 # vision encoders / perception
 "siglip2_so400m": [G(r=[384], b=[1, 64, 256])], "dinov2_large": VIS_ENC, "vjepa2_vitl": [G(f=[16, 64], b=[1, 8])],
 "sam21_large": [G(op="mask", prompts=[1, 4, 16]), G(op="trackframe", objs=[1, 8])],
 "depth_anything_v2_s": [G(r=[518], b=[1, 16])], "rtdetr_v2_r50": [G(r=[640], b=[1, 16])],
 # image / video generation
 "flux2_klein_4b": IMG_GEN, "sana_sprint_16b": [G(op="loop", r=[1024], steps=[1, 2, 4], b=[1, 8])],
 "sdxl_turbo": [G(op="loop", r=[512], steps=[1, 4], b=[1, 8])], "pixart_sigma": IMG_GEN,
 "qwen_image_edit": [G(op="step", r=[1024], refs=[1, 3])],
 "wan21_13b": VID_GEN + [G(op="step", res=["480p"], f=[81], cfg=["off"])], "wan22_ti2v_5b": [G(op="step", res=["720p"], f=[121], cond=["text", "image"])],
 "hunyuanvideo_15": [G(op="step", res=["480p", "720p"], f=[121], attn=["dense", "ssta"])], "cogvideox15_5b": [G(op="step", res=["768x1360"], f=[81])],
 "mochi_1": [G(op="step", res=["480p"], f=[85, 163])], "longcat_video": [G(op="step", res=["720p"], f=[93], mode=["t2v", "continue"])],
 "self_forcing": VID_AR, "skyreels_v2_df": [G(op="chunk", res=["540p"], f=[97, 257])], "magi1_45b": VID_AR + [G(prec="fp8", op="chunk", res=["720p"])],
 "ltx25": [G(op="step", res=["720p", "1080p"], dur=["5s", "10s"])], "kandinsky6_lite": [G(op="step", res=["512p", "768p"], dur=["5s"])],
 "mova_360p": [G(op="step", res=["360p"], dur=["5s"])], "minimax_h3": [G(op="step", res=["720p"], dur=["5s"])],
 "magi2_preview": [G(op="chunk", res=["720p"], gpus=[2])],
 # robotics
 "pi05": [G(cam=[1, 2, 3], steps=[5, 10], b=[1, 8])], "pi0fast": VLA, "smolvla": [G(cam=[2, 3], b=[1, 8])],
 "gr00t_n15": VLA, "openvla_7b": [G(cam=[1], b=[1, 8])], "act_aloha": [G(cam=[1, 4], b=[1])],
 "diffusion_pusht": [G(steps=[10, 100], b=[1, 8])],
 # biology
 "esmfold_v1": [G(n=[128, 384, 1024])], "esmfold21": [G(n=[256, 1024])], "boltz2": [G(n=[256, 768], op=["trunk", "diffstep"])],
 "rfdiffusion": [G(n=[100, 300], op="denoisestep")], "esm3_open": [G(len_=[256, 1024], op=["forward", "unmask8"])],
 "evo2_7b": [G(op="prefill", len_=["8k", "131k"]), G(op="decode", len_=["8k", "131k"], b=[1, 8])],
 "hyenadna_1m": [G(len_=["32k", "1M"], b=[1])], "caduceus_ps": [G(len_=["131k"], b=[1, 16])], "borzoi": [G(len_=["524k"], b=[1, 4])],
 # weather / physics / other science
 "aurora": [G(op=["step", "rollout40"], ens=[1, 8])], "fourcastnet3": [G(op=["step", "rollout60"], ens=[1, 16])],
 "aifs_single_2": [G(op=["step", "rollout40"])], "corrdiff": [G(op=["step", "loop18"], ens=[1, 8])],
 "mace_mpa_0": [G(atoms=["64", "1k", "10k"], op="mdstep")], "mattergen": [G(b=[64], op=["step", "loop1000"])],
 "fno_active_matter": [G(grid=[256], op=["step", "rollout100"], b=[1, 16])], "domino_drivaerml": [G(pts=["100k", "1M"])],
 "aion_base": [G(inp=["image", "image+spectrum", "all"], b=[1, 32])],
 # time series
 "chronos2": [G(ctx=[512, 2048, 8192], series=[1, 1024])], "timesfm25": [G(ctx=["512", "16k"], series=[1, 1024])],
}

# ---------------------------------------------------------------- per-layer tasks
# layer types per model: (type, kind) where kind is "attn" (KV grows with context),
# "recurrent" (constant state), "moe" or "dense" (the FFN in that layer)
LAYER_TYPES = {
 "deepseek_v32": [("mla_dsa+moe", "attn"), ("mla_dsa+dense", "attn")],
 "kimi_k3": [("kda+moe", "recurrent"), ("gated_mla+moe", "attn")],
 "glm53_flash": [("kda+moe", "recurrent"), ("mla_dsa+moe", "attn")],
 "minimax_m3": [("sparse_attn+moe", "attn"), ("gqa+moe", "attn")],
 "qwen35_397b": [("gdn+moe", "recurrent"), ("gated_attn+moe", "attn")],
 "llama4_maverick": [("chunked_attn+moe", "attn"), ("nope_attn+dense", "attn")],
 "nemotron3_ultra": [("mamba2", "recurrent"), ("gqa", "attn"), ("latent_moe", "moe")],
 "trinity_large": [("swa+moe", "attn"), ("global+moe", "attn")],
 "grok2": [("gqa+moe", "attn")],
 "step37_flash": [("swa+moe", "attn"), ("global+moe", "attn")],
 "solar_open2": [("kda+moe", "recurrent"), ("gqa+moe", "attn")],
 "hy3_preview": [("gqa+moe", "attn")],
 "motif3_beta": [("swa_diff+moe", "attn"), ("full_diff+moe", "attn")],
 "dots_llm1": [("mha+moe", "attn")],
 "command_a_plus": [("swa_parallel+moe", "attn"), ("global_parallel+moe", "attn")],
}

def layer_configs(key):
    """Decode steps (t1/t8/t64; attention also at a 32k KV), a prefill chunk (t2048 over a 2k
    KV: compute-bound), and the MoE block at 256 and 4,096 tokens, alone and expert-parallel."""
    out = []
    for name, kind in LAYER_TYPES[key]:
        if kind == "moe":
            out += [clean(f"{name}_t{t}") for t in (1, 8, 64, 256, 4096)]
            out += [clean(f"{name}_ep4_t{t}") for t in (256, 4096)]
            continue
        out += [clean(f"{name}_t{t}_s2k") for t in (1, 8, 64, 2048)]
        if kind == "attn":
            out += [clean(f"{name}_t{t}_s32k") for t in (1, 8)]
    if any(n.endswith("+moe") or k == "moe" for n, k in LAYER_TYPES[key]) and not any(k == "moe" for _, k in LAYER_TYPES[key]):
        out += ["moe_t256", "moe_t4096", "moe_ep4_t256", "moe_ep4_t4096"]
    return out
