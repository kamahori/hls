"""Write every megakernel bundle the lineup lists, and remove the ones it no longer does.

    uv run python scripts/generate_megakernel_tasks.py          # write
    uv run python scripts/generate_megakernel_tasks.py --check  # exit 1 if anything would change

The lineup (``scripts/megakernel_lineup/lineup.py``: which models; ``configs.py``: which
configs) and the facts read from the hub (``hf_facts.json``: config.json and stop ids of the
served checkpoints; ``hf_access.json``: every checkpoint's commit, gate and licence;
``lineup_data.json``: the survey's counted roofline figures) make, under
``tasks/megakernels/<model>/``:

- ``model.json``: the model card (``tasks/megakernels/common/manifest.py``);
- ``<config>/bundle.json``: one config, the blocks it is assembled from, and its status;
- ``<config>/task.py`` and the packages' ``__init__.py``, only for bundles whose blocks all
  exist (``tasks/megakernels/common/blocks.py``): HLS's catalog sees exactly those.

``tasks/megakernels/common/tests`` runs ``--check``, so a lineup or block change that was not
generated fails the tests. Nothing here touches the network.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "megakernel_lineup"))

import configs as C  # noqa: E402
import lineup as L  # noqa: E402

from tasks.megakernels.common import assemble  # noqa: E402,F401  (registers the serve blocks)
from tasks.megakernels.common.asr import VLLM_ASR_ARCHS  # noqa: E402
from tasks.megakernels.common.asr_toolkit import PENDING as ASR_PENDING  # noqa: E402
from tasks.megakernels.common.asr_toolkit import TOOLKITS as ASR_TOOLKITS  # noqa: E402
from tasks.megakernels.common.blocks import BLOCKS  # noqa: E402
from tasks.megakernels.common import denoising  # noqa: E402
from tasks.megakernels.common.serve import UNQUANTIZED  # noqa: E402
from tasks.megakernels.common import tensor_step as TS  # noqa: E402
from tasks.megakernels.common import step as STEP  # noqa: E402
from tasks.megakernels.common.codec import CODECS  # noqa: E402
from tasks.megakernels.common.vision import ENCODERS  # noqa: E402
from tasks.megakernels.common.duplex import DUPLEX_MODELS, DUPLEX_PENDING  # noqa: E402
from tasks.megakernels.common.tts import TTS_MODELS, TTS_PENDING  # noqa: E402
from tasks.megakernels.servers.asr_hf import FAMILIES  # noqa: E402
from tasks.megakernels.servers.chat_remote import MODEL_TYPES as CHAT_REMOTE_TYPES  # noqa: E402
from tasks.megakernels.common.manifest import (BUNDLE_FILE, MODEL_FILE, Blocks, Bundle, Checkpoint, Draft,  # noqa: E402
                                               Hardware, ModelCard, Status, write_json)

FAMILY_DIR = ROOT / "tasks" / "megakernels"
DATA = ROOT / "scripts" / "megakernel_lineup"
#: Directories of the family that are not models.
NOT_MODELS = {"common", "locks", "servers", "__pycache__"}

FACTS: dict = json.loads((DATA / "hf_facts.json").read_text())
ACCESS: dict = json.loads((DATA / "hf_access.json").read_text())
#: model_type, architectures and library of the media models' checkpoints (their config.json).
MEDIA: dict = json.loads((DATA / "hf_media.json").read_text())
MEDIA_BYTES = {m["repo"]: m.get("bytes", 0) for m in MEDIA.values()}

TASK_PY = '''"""{model} / {config} (tasks/megakernels; written by scripts/generate_megakernel_tasks.py from bundle.json)."""

from tasks.megakernels.common.assemble import load

TASK, ARTIFACT, IMAGES, CONTRACT, LAUNCH_BUDGET = load(__file__)

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
'''

ARCH = {"dense": "TX", "moe": "MoE", "mla": "MLA", "hybrid": "HYB", "ssm": "SSM", "rnn": "RNN", "looped": "LOOP",
        "sparse": "SPARSE", "quant": "TX", "enc-dec": "ENCDEC", "diffusion-lm": "DLM", "layer": "MoE"}


# ---------------------------------------------------------------------------------------------
# checkpoints and facts
# ---------------------------------------------------------------------------------------------
def checkpoint(repo: str) -> Checkpoint:
    if repo.startswith("github:"):
        return Checkpoint(repo=repo, gated="none", source="https://github.com/" + repo.split(":", 1)[1])
    a = ACCESS.get(repo, {})
    g = a.get("gated")
    gate = "unknown" if not a or "error" in a else ("none" if not g else str(g))
    sha = a.get("sha") if a.get("sha") and re.fullmatch(r"[0-9a-f]{40}", a["sha"]) else None
    lic = a.get("license")
    lic = ", ".join(lic) if isinstance(lic, list) else lic
    return Checkpoint(repo=repo, revision=sha, gated=gate, license=lic,
                      bytes=int((FACTS.get(repo) or {}).get("bytes") or MEDIA_BYTES.get(repo) or 0))


def _cfg(repo: str) -> dict:
    return (FACTS.get(repo) or {}).get("config") or {}


def _experts(c: dict) -> tuple[int, int]:
    e = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts") or 0
    k = c.get("num_experts_per_tok") or c.get("moe_topk") or 0
    if isinstance(k, list):
        k = max(k)
    return int(e or 0), int(k or 0)


def _attention_layers(c: dict, family: str) -> int:
    n = int(c.get("num_hidden_layers") or 0)
    if family in ("ssm", "rnn"):
        return 0
    lt = c.get("layer_types")
    if isinstance(lt, dict):
        return sum(v for t, v in lt.items() if "attention" in t and "linear" not in t and "sliding" not in t
                   and "local" not in t)
    p = c.get("hybrid_override_pattern")
    if isinstance(p, dict):
        return int(p.get("*", 0))
    lb = c.get("layers_block_type")
    if isinstance(lb, dict):
        return int(lb.get("attention", 0))
    if c.get("full_attention_interval"):
        return n // int(c["full_attention_interval"])
    return n


def roofline(repo: str, family: str) -> tuple[int, int, int, bool]:
    """(weight bytes per step, KV bytes per token, active params, estimated?) of *repo*."""
    s = L.SURVEY.get(repo)
    if s and s.get("weight_bytes_step"):
        return int(s["weight_bytes_step"]), int(s.get("kv_per_tok") or 0), int(s.get("active_params") or 0), False
    c, f = _cfg(repo), FACTS.get(repo) or {}
    h, n, v = int(c.get("hidden_size") or 0), int(c.get("num_hidden_layers") or 0), int(c.get("vocab_size") or 0)
    nq = int(c.get("num_attention_heads") or 0)
    nkv = int(c.get("num_key_value_heads") or nq or 0)
    hd = int(c.get("head_dim") or (h // nq if nq else 0))
    e, k = _experts(c)
    im = int(c.get("moe_intermediate_size") or c.get("intermediate_size") or 0)
    attn = n * (2 * h * nq * hd + 2 * h * nkv * hd)
    emb = v * h
    if e and k:
        shared = int(c.get("n_shared_experts") or c.get("num_shared_experts") or 0) * 3 * h * im \
            + int(c.get("shared_expert_intermediate_size") or 0) * 3 * h
        total = attn + n * (e * 3 * h * im + shared) + 2 * emb
        active = attn + n * (k * 3 * h * im + shared) + emb
    else:
        total = attn + n * 3 * h * int(c.get("intermediate_size") or 0) + 2 * emb
        active = total - emb
    frac = min(1.0, max(0.02, active / total)) if total else 1.0
    params = int(f.get("params") or 0) or int(f.get("bytes", 0) / 2)
    weight = int((f.get("bytes") or params * 2) * frac)
    if c.get("kv_lora_rank"):
        kv = n * (int(c["kv_lora_rank"]) + int(c.get("qk_rope_head_dim") or 64)) * 2
    else:
        kv = _attention_layers(c, family) * 2 * nkv * hd * 2
    return weight, kv, int(params * frac), True


def stop_ids(repo: str) -> tuple[int, ...]:
    eos = (FACTS.get(repo) or {}).get("eos") or []
    return tuple(dict.fromkeys(int(x) for x in eos))


def brief(card_repo: str, family: str, note: str, precision: str) -> str:
    c = _cfg(card_repo)
    parts = []
    if c.get("num_hidden_layers"):
        parts.append(f"{c['num_hidden_layers']} layers")
    if c.get("hidden_size"):
        parts.append(f"hidden {c['hidden_size']:,}")
    if c.get("num_attention_heads"):
        nkv = c.get("num_key_value_heads") or c["num_attention_heads"]
        hd = c.get("head_dim") or (c["hidden_size"] // c["num_attention_heads"] if c.get("hidden_size") else None)
        parts.append(f"{c['num_attention_heads']} query and {nkv} KV heads" + (f" of dimension {hd}" if hd else ""))
    if c.get("kv_lora_rank"):
        parts.append(f"latent attention (KV rank {c['kv_lora_rank']})")
    e, k = _experts(c)
    if e:
        parts.append(f"{e} experts, top-{k}")
    lt = c.get("layer_types") or c.get("hybrid_override_pattern") or c.get("layers_block_type")
    if isinstance(lt, dict) and len(lt) > 1:
        parts.append("layer mix " + ", ".join(f"{v}x {t}" for t, v in lt.items()))
    if c.get("sliding_window"):
        parts.append(f"sliding window {c['sliding_window']:,}")
    if c.get("vocab_size"):
        parts.append(f"{c['vocab_size']:,}-token vocabulary")
    arch = (c.get("architectures") or ["?"])[0]
    return "\n".join([
        f"- Architecture: `{arch}` ({family}); " + ", ".join(parts) + f"; weights in {precision}.",
        f"- What makes it its own problem: {note}.",
        "- Read the checkpoint's `config.json` and its modeling code for the exact layer order, norms and "
        "position encoding: the reference runs that code."])


# ---------------------------------------------------------------------------------------------
# serve models
# ---------------------------------------------------------------------------------------------
def _reasons(repo: str, family: str) -> list[str]:
    s = L.status(repo, family)
    return [] if s == "ready" else [r.strip() for r in s.split(";")]


#: What the newer stack (vLLM 0.35.0, transformers 5.27.0) serves and loads, per checkpoint
#: (``scripts/megakernel_lineup/next_stack.py``).
NEXT: dict = json.loads((DATA / "next_stack.json").read_text())["models"]
#: (baseline stack, reference stack) -> images block.
STACK_IMAGES = {("vllm", "tf_5_13"): "megakernels_tf_5_13", ("vllm", "next"): "megakernels_quant",
                ("vllm_next", "next"): "megakernels_next", ("vllm_next", "tf_5_13"): "megakernels_next",
                ("hf_completions", "next"): "megakernels_hf", ("hf_completions", "tf_5_13"): "megakernels_hf"}


def reference_remote_code(repo: str) -> bool:
    """Whether the reference runs *repo*'s own modeling code: it ships code (``auto_map``) and the
    newer stack's transformers has no class for its ``model_type``."""
    n = NEXT.get(repo) or {}
    return bool(n.get("auto_map")) and not n.get("transformers")


def serve_blocks(repo: str, reasons: list[str], family: str, draft: Draft | None, quantized: bool) -> Blocks:
    """A serve config's blocks. The baseline is vLLM 0.22.1 where the lineup found it serves the
    architecture, else vLLM 0.35.0 where that does, else the transformers server; the reference is
    transformers 5.13.1 for an unquantized checkpoint it loads, else 5.27.0 (with remote code when
    the checkpoint's architecture is only in its own code)."""
    n = NEXT.get(repo) or {}
    old_vllm = not any(r.startswith("vLLM main") or r == "no vLLM baseline" for r in reasons)
    old_tf = not any(r.startswith("transformers") or r == "remote code" for r in reasons)
    baseline = "vllm" if old_vllm else ("vllm_next" if n.get("vllm") else "hf_completions")
    reference = "tf_5_13" if old_tf and not quantized else "next"
    images = STACK_IMAGES[(baseline, reference)]
    if reference == "next" and not n.get("transformers") and not n.get("auto_map"):
        images = "megakernels_no_reference"
    verifiers: tuple[str, ...] = ("token_faithfulness",)
    if family == "diffusion-lm":
        # The pinned denoising schedule, its trajectory on the wire, its replay oracle and a baseline
        # that reports a replayable trajectory (common/denoising.py).
        return Blocks(contract="openai_completions_denoising", dataset="pg19_decode_band",
                      verifiers=("denoising_oracle",), scorer="slo_latency", baseline="hf_denoising",
                      images="megakernels_denoising")
    if family == "enc-dec":
        verifiers = ("token_faithfulness_seq2seq",)
    if draft is not None and baseline in ("vllm", "vllm_next"):
        baseline = {"mtp": "vllm_mtp", "lora": "vllm_lora"}.get(draft.method, "vllm_draft")
    if draft is not None and draft.method == "lora":
        # The token gate's reference applies the adapter.
        verifiers = tuple("token_faithfulness_adapter" if v == "token_faithfulness" else v for v in verifiers)
    if draft is not None and draft.method == "dspark" and old_vllm and images in STACK_IMAGES.values():
        # vLLM 0.22.1 has no DSpark proposer; vLLM 0.35.0 does (Qwen3DSparkModel, method "dspark").
        images = STACK_IMAGES[("vllm_next", reference)]
    return Blocks(contract="openai_completions", dataset="pg19_decode_band", verifiers=verifiers,
                  scorer="slo_latency", baseline=baseline, images=images)


def draft_of(label: str, repo: str, axis: str) -> Draft:
    if axis == L.LORA:
        return Draft(method="lora", checkpoint=checkpoint(repo))
    method = "mtp" if label == "mtp" else ("draft" if label.startswith("draft") else label)
    return Draft(method=method, checkpoint=None if method == "mtp" else checkpoint(repo))


def serve_card(m, layer_types: dict | None = None) -> ModelCard:
    key, vendor, fam, tier, repo, note, variants = m
    weight, kv, active, est = roofline(repo, fam)
    precision = L.native(repo)
    maxpos = int(L.maxpos(repo))
    context = min(maxpos if maxpos < 10**8 else 131_072, 131_072)
    remote = "remote code" in _reasons(repo, fam)
    facts = {k: v for k, v in _cfg(repo).items() if k not in ("auto_map", "quant_detail")}
    facts["precision"] = precision
    if _reasons(repo, fam):
        facts["stack_notes"] = _reasons(repo, fam)
    if reference_remote_code(repo):
        facts["reference_remote_code"] = True
    return ModelCard(
        key=key, domain="llm", vendor=vendor, family=fam, checkpoint=checkpoint(repo), note=note, tier=tier,
        arch=ARCH.get(fam, "TX"), facts=facts, brief=brief(repo, fam, note, precision), stop_token_ids=stop_ids(repo),
        context=context, weight_bytes_per_step=weight, kv_bytes_per_token=kv, active_params=active, estimated=est,
        vllm_flags=("--trust-remote-code",) if remote else (), layer_types=layer_types or {},
        # The lineup's stack notes (vLLM main only, transformers >= x, remote code, ...) are what the
        # blocks route on (serve_blocks); nothing about the model itself is left waiting, except a
        # diffusion LM whose schedule is not yet validated on the real checkpoint.
        waiting_for=denoising.PREREQUISITES.get(repo, ()))


def task_id(model: str, config: str) -> str:
    return f"megakernel-{model}-{config}".replace("_", "-")


def serve_bundles(m, card: ModelCard) -> list[Bundle]:
    key, vendor, fam, tier, repo, note, variants = m
    out = []
    for c in L.serve_configs(m):
        weights = draft = None
        wlabel, wquant = "", None
        if c["weights"]:
            wlabel, wrepo = c["weights"]
            weights = checkpoint(wrepo)
            wquant = _cfg(wrepo).get("quant_method")
        if c["draft"]:
            draft = draft_of(*c["draft"])
        blocks = serve_blocks(card.checkpoint.repo, _reasons(repo, fam), fam, draft,
                              str(wlabel if weights is not None else card.facts.get("precision", "bf16")) not in UNQUANTIZED)
        waiting = BLOCKS.missing(blocks) + list(card.waiting_for)
        if not card.stop_token_ids:
            waiting.append("model: stop token ids unknown")
        if weights is not None and weights.revision is None:
            waiting.append(f"weights: no commit id for {weights.repo}")
        if card.checkpoint.revision is None:
            waiting.append(f"model: no commit id for {card.checkpoint.repo}")
        out.append(Bundle(
            key=f"megakernels.{key}.{c['name']}", task_id=task_id(key, c["name"]), model=key, config=c["name"],
            kind="serve", axes={"batch": c["batch"], "band": c["band"], "mode": c["mode"]}, weights=weights, weights_label=wlabel,
            draft=draft, blocks=blocks, hardware=Hardware(count=L.gpus(tier)),
            **(denoising.launch_budget(repo) if fam == "diffusion-lm" else {}),
            status=Status(ready=not waiting, waiting_for=tuple(waiting))))
    return out


# ---------------------------------------------------------------------------------------------
# step tasks: a serve config recast as one forward step over harness-owned tensors
# ---------------------------------------------------------------------------------------------
STEP_BLOCKS = Blocks(contract="step", dataset="step_sessions", verifiers=("step_tolerance",),
                     scorer="step_latency", baseline="step_graphed", images="megakernels_step")


def step_bundles(m, card: ModelCard, serve: list[Bundle]) -> list[Bundle]:
    """``step_<config>`` for every plain decode and prefill serve config of a model transformers
    5.13.1 loads unquantized (the agent layer's: its model code and ``StaticCache`` define the
    tensors): no draft or adapter, no quantized variant, not a diffusion or encoder-decoder LM."""
    key, vendor, fam, tier, repo, note, variants = m
    if fam in ("diffusion-lm", "enc-dec"):
        return []
    if any(r.startswith("transformers") or r == "remote code" for r in _reasons(repo, fam)):
        return []
    if str(card.facts.get("precision", "bf16")) not in UNQUANTIZED:
        return []
    out = []
    for b in serve:
        if b.draft is not None or b.weights is not None or b.axes.get("mode") not in ("decode", "prefill"):
            continue
        config = f"step_{b.config}"
        bundle = Bundle(key=f"megakernels.{key}.{config}", task_id=task_id(key, config), model=key, config=config,
                        kind="step", axes=dict(b.axes), blocks=STEP_BLOCKS, hardware=b.hardware,
                        launch_per_request=1, launch_per_token=1.0, status=Status(ready=False))
        waiting = BLOCKS.missing(STEP_BLOCKS) + STEP.pending(card, bundle)
        if card.checkpoint.revision is None:
            waiting.append(f"model: no commit id for {card.checkpoint.repo}")
        out.append(bundle.model_copy(update={"status": Status(ready=not waiting, waiting_for=tuple(waiting))}))
    return out


# ---------------------------------------------------------------------------------------------
# per-layer models
# ---------------------------------------------------------------------------------------------
LAYER_BLOCKS = Blocks(contract="tensor_step", dataset="captured_layer_io", verifiers=("tensor_tolerance",),
                      scorer="call_latency", baseline="vllm_layer", images="layer_torch")


def layer_card(l) -> ModelCard:
    key, vendor, repo, att, ffn, note = l
    return ModelCard(key=key, domain="llm", vendor=vendor, family="layer", checkpoint=checkpoint(repo),
                     note=note or f"{att}; {ffn}", tier="layer", arch="MoE",
                     facts={"attention": att, "ffn": ffn}, brief=f"- Attention: {att}.\n- FFN: {ffn}.",
                     layer_types=dict(C.LAYER_TYPES[key]))


def _layer_axes(name: str, types: dict) -> dict:
    t = re.search(r"_t(\d+)", name)
    s = re.search(r"_s(\d+k)$", name)
    lt = next((C.clean(x) for x in sorted(types, key=len, reverse=True) if name.startswith(C.clean(x) + "_")), "moe")
    return {"layer_type": lt, "tokens": int(t.group(1)) if t else None, "kv": s.group(1) if s else None,
            "expert_parallel": 4 if "_ep4_" in name else 1}


def tensor_status(card: ModelCard, bundle: Bundle) -> Bundle:
    """*bundle* with its status: its missing blocks, then what its tensor-step kind still waits for."""
    waiting = BLOCKS.missing(bundle.blocks)
    if not waiting and bundle.blocks.contract == "tensor_step":
        waiting = TS.pending(card, bundle)
    return bundle.model_copy(update={"status": Status(ready=not waiting, waiting_for=tuple(waiting))})


def layer_bundles(key: str, types: dict, card: ModelCard) -> list[Bundle]:
    out = []
    for name in C.layer_configs(key):
        axes = _layer_axes(name, types)
        out.append(tensor_status(card, Bundle(
            key=f"megakernels.{key}.{name}", task_id=task_id(key, name), model=key, config=name, kind="layer",
            axes=axes, blocks=LAYER_BLOCKS, hardware=Hardware(count=axes["expert_parallel"]), launch_per_request=1,
            launch_per_token=0.0, status=Status(ready=False))))
    return out


# ---------------------------------------------------------------------------------------------
# non-LLM models
# ---------------------------------------------------------------------------------------------
_STEP = dict(contract="tensor_step", verifiers=("tensor_tolerance",), scorer="call_latency", baseline="domain_server",
             images="domain_stack")
SECTION_KIND = {
    "Speech recognition": ("asr", dict(contract="audio_transcription", dataset="asr_clips",
                                       verifiers=("wer_vs_reference",), scorer="slo_latency",
                                       baseline="domain_server", images="domain_stack")),
    "Full-duplex and speech-to-speech": ("duplex", dict(contract="duplex_session", dataset="duplex_dialogue",
                                                        verifiers=("exact_tokens",), scorer="stream_latency",
                                                        baseline="domain_server", images="domain_stack")),
    "Text-to-speech": ("tts", dict(contract="tts_stream", dataset="tts_text", verifiers=("codec_fidelity",),
                                   scorer="slo_latency", baseline="domain_server", images="domain_stack")),
    "Audio codecs": ("codec", dict(_STEP, dataset="audio_clips")),
    "Other speech and audio": ("audio", dict(_STEP, dataset="audio_clips")),
    "Omni and unified generation": ("omni", dict(contract="omni_chat", dataset="multimodal_prompts",
                                                 verifiers=("exact_tokens",), scorer="slo_latency",
                                                 baseline="domain_server", images="domain_stack")),
    "Embedding and retrieval": ("embedding", dict(contract="embeddings", dataset="text_pairs",
                                                  verifiers=("embedding_cosine",), scorer="embed_latency",
                                                  baseline="vllm_embed", images="media_embed")),
    "Vision-language and OCR": ("vlm", dict(contract="chat_vision", dataset="image_prompts",
                                            verifiers=("token_faithfulness",), scorer="slo_latency",
                                            baseline="domain_server", images="domain_stack")),
    "Vision encoders and perception": ("vision", dict(_STEP, dataset="vision_inputs")),
    "Image and video generation": ("generation", dict(_STEP, dataset="generation_prompts")),
    "Robotics": ("robotics", dict(_STEP, dataset="robot_episodes")),
    "Biology": ("biology", dict(_STEP, dataset="science_inputs")),
    "Weather, physics and other science": ("science", dict(_STEP, dataset="science_inputs")),
    "Time series": ("timeseries", dict(_STEP, dataset="time_series")),
}
_METRIC_SECTIONS = {"Other speech and audio", "Biology", "Weather, physics and other science", "Time series",
                    "Robotics", "Vision encoders and perception"}


def asr_blocks(key: str, axes: dict, b: dict) -> None:
    """An offline ASR config's blocks: the transformers oracle and the media images when transformers
    loads the checkpoint, vLLM as the baseline when vLLM transcribes the architecture."""
    media = MEDIA.get(key, {})
    arch = (media.get("architectures") or [""])[0]
    if media.get("model_type") in FAMILIES:
        b.update(verifiers=("wer_vs_reference",), images="media",
                 baseline="vllm_asr" if arch in VLLM_ASR_ARCHS else "hf_asr")
    else:
        b.update(verifiers=("wer_vs_domain_reference",),
                 baseline="nemo_server" if media.get("library") == "nemo" else "domain_server")
        if key in ASR_TOOLKITS:
            b.update(images="asr_toolkit", baseline="nemo_server" if ASR_TOOLKITS[key].name == "nemo"
                     else "asr_toolkit_server")
    if key in ASR_PENDING:
        b.update(ASR_PENDING[key])
    if axes.get("task") == "ast":
        b.update(dataset="ast_audio", verifiers=("bleu_vs_reference",))
    if "prec" in axes:
        b.update(images="megakernels_quant")


#: Model types the chat kind serves: transformers 5.17 loads them (the oracle) and vLLM 0.28 serves them.
CHAT_MODEL_TYPES = {"qwen3_vl", "smolvlm", "gemma3n", "qwen2_5_omni", "qwen3_omni_moe"}
#: Model types served from the checkpoint's own code (servers/chat_remote.py) in the legacy-transformers images.
REMOTE_MODEL_TYPES = set(CHAT_REMOTE_TYPES)
#: Of those, the architectures vLLM 0.28 serves natively (the baseline; DeepSeek-OCR in its tiled mode only); the
#: rest get the transformers server.
VLLM_REMOTE_ARCHS = {"DeepseekOCRForCausalLM"}


def chat_blocks(key: str, axes: dict, b: dict) -> None:
    """A vision-language or omni config's blocks: the omni chat wire, the photo / document / speech
    inputs and the omni gate when transformers and vLLM both serve the model."""
    b.update(contract="omni_chat", dataset="chat_inputs", verifiers=("answer_vs_reference",), scorer="slo_latency",
             baseline="vllm_chat", images="media")
    model_type = MEDIA.get(key, {}).get("model_type")
    if model_type in REMOTE_MODEL_TYPES:
        arch = (MEDIA.get(key, {}).get("architectures") or [""])[0]
        vllm = arch in VLLM_REMOTE_ARCHS and axes.get("mode") in (None, "tiled")
        b.update(verifiers=("agreement_vs_remote_reference",), baseline="vllm_chat_remote" if vllm else "hf_chat_remote",
                 images="chat_remote_vllm" if vllm else "chat_remote_legacy")
    elif model_type not in CHAT_MODEL_TYPES:
        b.update(verifiers=("answer_vs_domain_reference",), baseline="domain_server", images="domain_stack")
    inp = str(axes.get("inp", ""))
    if "vid" in axes or inp.startswith("video"):
        b["dataset"] = "video_prompts"
        if b["images"] == "media":
            b["images"] = "media_video"
        if MEDIA.get(key, {}).get("model_type") == "qwen3_omni_moe":
            b["verifiers"] = ("answer_vs_reference_omni_video",)
    elif inp == "text":
        b["dataset"] = "text_prompts"
    elif not ({"img", "imgs"} & set(axes) or inp == "image" or inp.startswith(("speech", "audio"))):
        b["dataset"] = "multimodal_prompts"


def tts_blocks(key: str, b: dict) -> None:
    """A TTS config's blocks: the greedy-codes and codec-audio gates for a model that serves codes, the
    text-audio gate for one that does not, the model's own package as the baseline, its family's lock."""
    m = TTS_MODELS.get(key)
    if m is None:
        return
    b.update(verifiers=("tts_greedy_codes", "tts_codec_audio") if m.codes else ("tts_text_audio",),
             baseline="tts_server", images=f"tts_{m.family}")


def duplex_blocks(key: str, b: dict) -> None:
    """A duplex config's blocks: the teacher-forced token gate and the frame-lag scorer for every model;
    the moshi baseline and image for a checkpoint the moshi package serves the duplex decode of."""
    b.update(verifiers=("duplex_tokens",), scorer="duplex_latency")
    m = DUPLEX_MODELS.get(key)
    if m is not None:
        b.update(baseline=f"{m.backend}_duplex", images=f"duplex_{m.backend}")


def other_waiting(key: str) -> tuple[str, ...]:
    """Model-level prerequisites of a non-LLM model (the TTS and duplex models' per-model reasons)."""
    reason = TTS_PENDING.get(key) or DUPLEX_PENDING.get(key)
    return (reason,) if reason else ()


def other_blocks(section: str, axes: dict, key: str = "") -> tuple[str, Blocks]:
    kind, b = SECTION_KIND[section]
    b = dict(b)
    streaming = "chunk" in axes or "st" in axes or str(axes.get("op", "")).startswith(("frame", "decframe"))
    if kind == "asr" and streaming:
        b.update(contract="audio_transcription_stream", dataset="asr_audio_stream", scorer="chunk_latency",
                 verifiers=("wer_vs_stream_reference",))
        if key in ASR_TOOLKITS:
            b.update(baseline="asr_stream_server", images="asr_toolkit")
        b.update(ASR_PENDING.get(key, {}))
    elif kind == "asr" and "op" in axes:
        b.update(contract="tensor_step", dataset="captured_layer_io", verifiers=("tensor_tolerance",),
                 scorer="call_latency", baseline="domain_server", images="domain_stack")
    elif kind == "asr":
        asr_blocks(key, axes, b)
    if kind == "tts":
        tts_blocks(key, b)
    if kind == "duplex":
        duplex_blocks(key, b)
    generation = kind == "omni" and str(axes.get("op", "")) in ("genstep", "imagegen", "genimg384")
    if kind in ("vlm", "omni") and b["contract"] in ("omni_chat", "chat_vision") and not generation:
        chat_blocks(key, axes, b)
        kind = "chat"
    if generation:
        b.update(contract="tensor_step", dataset="generation_prompts", verifiers=("tensor_tolerance",),
                 scorer="call_latency")
    if kind == "chat" and str(axes.get("op", "")) == "speechout":
        b.update(contract="omni_speech_out")
    if section in _METRIC_SECTIONS and b["contract"] == "tensor_step":
        b["verifiers"] = ("tensor_tolerance", "metric_vs_reference")
    if kind == "codec" and key in CODECS and str(axes.get("op")) in ("enc", "dec"):
        b.update(dataset="codec_clips", baseline="tensor_server", images="tensor_media")
    if kind == "vision" and key in ENCODERS:
        # A deterministic encoder's per-output tolerance against the oracle is its domain check.
        b.update(dataset="image_batches", verifiers=("tensor_tolerance",), baseline="tensor_server",
                 images="tensor_media")
    return kind, Blocks(**b)


def other_card(o, section: str) -> ModelCard:
    key, dom, vendor, repo, unit, cfg, base, corr = o
    media = {k: v for k, v in MEDIA.get(key, {}).items() if k in ("model_type", "architectures", "library") and v}
    return ModelCard(key=key, domain=C.clean(section), vendor=vendor, family=dom, checkpoint=checkpoint(repo),
                     note=unit, tier="other", arch=dom, unit=unit, baseline=base, correctness=corr, facts=media,
                     brief=f"- {dom}: {unit}.\n- Reference: {base}. Correctness: {corr}.",
                     waiting_for=other_waiting(key))


def other_bundles(o, section: str) -> list[Bundle]:
    key = o[0]
    card = other_card(o, section)
    out = []
    for name, axes in C.expand_axes(C.OTHER_CONFIGS[key]):
        kind, blocks = other_blocks(section, axes, key)
        waiting = BLOCKS.missing(blocks) + list(other_waiting(key))
        token_stream = kind in ("asr", "chat", "tts", "omni", "vlm", "duplex")
        bundle = Bundle(key=f"megakernels.{key}.{name}", task_id=task_id(key, name), model=key, config=name,
                        kind=kind, axes=axes, blocks=blocks, hardware=Hardware(count=int(axes.get("gpus", 1))),
                        launch_per_request=8 if token_stream else 1, launch_per_token=1.0 if token_stream else 0.0,
                        status=Status(ready=not waiting, waiting_for=tuple(waiting)))
        out.append(tensor_status(card, bundle) if blocks.contract == "tensor_step" else bundle)
    return out


# ---------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------
def everything() -> list[tuple[ModelCard, list[Bundle]]]:
    out: dict[str, tuple[ModelCard, list[Bundle]]] = {}
    layer_keys = {l[0] for l in L.LAYER}
    for m in L.SERVE:
        types = dict(C.LAYER_TYPES[m[0]]) if m[0] in layer_keys else None
        card = serve_card(m, types)
        serve = serve_bundles(m, card)
        out[m[0]] = (card, serve + step_bundles(m, card, serve))
    for l in L.LAYER:
        types = dict(C.LAYER_TYPES[l[0]])
        if l[0] in out:
            card, bs = out[l[0]]
            out[l[0]] = (card, bs + layer_bundles(l[0], types, card))
        else:
            card = layer_card(l)
            out[l[0]] = (card, layer_bundles(l[0], types, card))
    for section, ms in L.other_sections():
        for o in ms:
            if o[0] in out:
                raise SystemExit(f"model key {o[0]} used twice")
            out[o[0]] = (other_card(o, section), other_bundles(o, section))
    return [out[k] for k in sorted(out)]


def wanted() -> dict[Path, str]:
    files: dict[Path, str] = {}
    for card, bs in everything():
        mdir = FAMILY_DIR / card.key
        files[mdir / MODEL_FILE] = write_json(mdir / MODEL_FILE, card)
        if any(b.status.ready for b in bs):
            files[mdir / "__init__.py"] = ""
        for b in bs:
            bdir = mdir / b.config
            files[bdir / BUNDLE_FILE] = write_json(bdir / BUNDLE_FILE, b)
            if b.status.ready:
                files[bdir / "__init__.py"] = ""
                files[bdir / "task.py"] = TASK_PY.format(model=card.key, config=b.config)
    return files


def stale(files: dict[Path, str]) -> list[Path]:
    """Files and directories under the model directories that nothing wants."""
    keep = set(files)
    keep_dirs = {p.parent for p in keep} | {p.parent.parent for p in keep}
    out: list[Path] = []
    for model_dir in sorted(p for p in FAMILY_DIR.iterdir() if p.is_dir() and p.name not in NOT_MODELS):
        if model_dir not in keep_dirs:
            out.append(model_dir)
            continue
        for p in sorted(model_dir.rglob("*")):
            if "__pycache__" in p.parts or any(p.is_relative_to(d) for d in out):
                continue
            if (p.is_dir() and p not in keep_dirs) or (p.is_file() and p not in keep):
                out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 if anything would change")
    args = parser.parse_args()
    files = wanted()
    changed = [p for p, text in files.items() if not p.is_file() or p.read_text() != text]
    removed = stale(files)
    if args.check:
        for p in changed + removed:
            print(f"out of date: {p.relative_to(FAMILY_DIR)}")
        return 1 if changed or removed else 0
    for p in removed:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    for p in changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(files[p])
    ready = sum(1 for p in files if p.name == "task.py")
    print(f"{sum(1 for p in files if p.name == BUNDLE_FILE)} bundles, {ready} task modules; "
          f"wrote {len(changed)}, removed {len(removed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
