"""Per-boundary source and mutation requirements. Planning needs no model runtime."""

from functools import lru_cache
import json

from ...plan import FAMILY
from ..catalog import V2, expand
from ..resolution import PIN

# Name the actual producer of correlated inputs, including intermediate model states.
# These keys are also the mandatory witnesses in the sensitivity report.
RECIPES = {
    "decode": ("text_prefix", "skip_block ignore_history"),
    "prefill": ("text_window", "skip_block ignore_context"),
    "adapter_decode": ("text_adapter", "skip_block ignore_history drop_adapter"),
    "propose": ("draft_prefix", "wrong_draft_context"),
    "verify_block": ("draft_chain", "ignore_ancestor"),
    "text_refine": ("masked_text", "wrong_mask"),
    "decoder_layer": ("layer_entry", "skip_branch"),
    "experts": ("router_dispatch", "drop_expert"),
    "embed": ("tokenized_document", "wrong_pooling"),
    "rerank": ("query_document", "swap_document"),
    "speech_encode": ("acoustic_features", "mute_audio"),
    "speech_decode": ("acoustic_memory", "drop_memory"),
    "speech_chunk": ("streaming_audio", "reset_history"),
    "transducer_join": ("encoder_predictor", "wrong_predictor"),
    "speech_frame": ("teacher_codes", "drop_conditioning"),
    "speech_refine": ("acoustic_trajectory", "wrong_timestep"),
    "audio_chunk": ("streaming_audio", "reset_history"),
    "audio_forward": ("audio_clip", "mute_audio"),
    "synthesize": ("aligned_phones", "wrong_durations"),
    "duplex_chunk": ("synchronized_streams", "mute_audio"),
    "codec_encode": ("audio_clip", "mute_audio"),
    "codec_decode": ("encoder_codes", "wrong_code"),
    "codec_frame": ("codec_history", "reset_history"),
    "vision_forward": ("processed_pixels", "blank_image"),
    "mask": ("image_prompts", "drop_prompt"),
    "track_frame": ("video_history", "reset_history"),
    "denoise": ("sampler_trajectory", "wrong_timestep"),
    "video_chunk": ("sampler_history", "reset_history"),
    "image_token": ("image_prefix", "wrong_prefix"),
    "image_refine": ("image_trajectory", "wrong_timestep"),
    "multimodal_prefill": ("paired_prompt", "drop_media"),
    "action_token": ("observation_history", "wrong_observation"),
    "action_chunk": ("observation", "wrong_observation"),
    "action_refine": ("action_trajectory", "wrong_timestep"),
    "field_update": ("field_history", "wrong_history"),
    "field_forward": ("measured_field", "wrong_features"),
    "energy_force": ("configuration", "wrong_neighbors"),
    "sequence_forward": ("recorded_sequence", "wrong_input"),
    "sequence_refine": ("recorded_mask", "wrong_mask"),
    "structure_trunk": ("recorded_features", "wrong_features"),
    "structure_refine": ("recorded_trajectory", "wrong_timestep"),
    "forecast": ("observed_series", "wrong_history"),
}


CAUSAL_TYPES = {
    "llama",
    "qwen2",
    "qwen3",
    "qwen3_moe",
    "qwen3_5_text",
    "granitemoe",
    "ernie4_5",
    "mistral",
    "phi3",
}


@lru_cache(maxsize=None)
def architecture(model):
    return json.loads((FAMILY / model / "model.json").read_text())["facts"].get("model_type")


def catalog():
    for path in sorted((V2 / "catalog").glob("*.json")):
        yield from expand(path.read_text())


def faults(spec):
    names = set(RECIPES[spec["unit"]][1].split())
    if spec["precision"]["weights"] not in {"bf16", "fp16", "fp32", "$config.precision"}:
        names.add("wrong_encoding")
    if spec["unit"] == "multimodal_prefill" and not {"pixels", "audio"} & spec["inputs"].keys():
        names = {"wrong_prefix"}
    if "router" in spec["measurement"]["cost"]:
        names.add("drop_expert")
    if any(s["kind"] in {"ssm", "linear", "recurrent"} for s in spec["state"]):
        names.add("reset_recurrent")
    return sorted(names)


def required_controls(spec):
    """Include output and persistent-state shortcuts in every case's checklist."""
    names = set(faults(spec)) | {"zero/" + k for k in spec["outputs"]}
    names.update("stale/" + g["group"] + "." + k for g in spec["state"] for k in g["tensors"])
    if "hidden_out" in spec["outputs"]:
        names.add("identity/hidden_out")
    return sorted(names)


def snapshot(hub, checkpoint):
    if not checkpoint.pinned:
        return None
    return hub / ("models--" + checkpoint.repo.replace("/", "--")) / "snapshots" / checkpoint.revision


def plan(d, hub=None):
    spec = d.model_dump()
    path = snapshot(hub, d.checkpoint) if hub else None
    pending = sorted(set(d.requires) & PIN)
    if hub:
        for name, ck in [("primary", d.checkpoint), ("auxiliary", d.auxiliary)]:
            if ck:
                p = snapshot(hub, ck)
                if not p or not p.is_dir() or not any(f.is_file() for f in p.glob("*.safetensors")):
                    pending.append(name + "_snapshot")
    native = (
        d.family == "llm"
        and architecture(d.model) in CAUSAL_TYPES | {"qwen3_5"}
        and d.unit in {"decode", "prefill", "verify_block"}
        and d.precision.weights in {"bf16", "awq"}
        and d.hardware.count == 1
        and {s.group for s in d.state} in ({"full"}, {"full", "linear"})
    )
    media = (
        d.unit == "vision_forward"
        and d.model in {"depth_anything_v2_s", "siglip2_so400m", "dinov2_large"}
        or d.model == "minilm_l6"
        or d.unit in {"codec_encode", "codec_decode"}
        and d.model in {"encodec_24k", "mimi", "dac_44k", "xcodec2", "vibevoice_tokenizer"}
    )
    fields = {k: RECIPES[d.unit][0] for k in d.inputs}
    for s in d.state:
        fields[s.read] = fields[s.write] = "physical_mapping"
        if s.window:
            fields[s.group + ".window_start"] = "schedule"
    if d.workload.context_capacity:
        for k in ("positions", "seq_lens", "qo_indptr", "logit_positions", "ancestor_mask"):
            if k in fields:
                fields[k] = "schedule"
    if native and path and "primary_snapshot" not in pending and not (path / "tokenizer.json").exists():
        pending.append("check_tokenizer")
    return dict(
        key=d.key,
        fingerprint=d.fingerprint,
        architecture=architecture(d.model),
        unit=d.unit,
        family=d.family,
        checkpoint=spec["checkpoint"],
        auxiliary=spec["auxiliary"],
        inputs=spec["inputs"],
        outputs=spec["outputs"],
        workload=spec["workload"],
        state=spec["state"],
        adapter="causal_lm" if native else "media" if media else "capture",
        producers=fields,
        prior={s.group: dict(kind=s.kind, layout=s.layout, tensors=sorted(s.tensors)) for s in d.state},
        accuracy_policy="pooled.v1",
        placement=d.hardware.model_dump(),
        required_mutations=faults(spec),
        required_controls=required_controls(spec),
        probes=d.workload.probes,
        graph=d.precision.graph,
        precision_rules=d.precision.rules,
        symbols=d.bindings,
        prerequisites=pending,
        status="planned",
    )
