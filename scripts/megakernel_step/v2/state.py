"""Select physical state families without inventing layer order from histograms."""

from .schema import State

# Entries describe concurrently required banks, not the order of the modules.
MIXES = {
    "falcon_h1_7b": ("full", "ssm"),
    "jamba_reasoning_3b": ("full", "ssm"),
    "nemotron3_ultra": ("full", "ssm"),
    "olala_mini_7a1b": ("full", "ssm"),
    "zamba2_7b": ("full", "ssm"),
    "kimi_linear_48b": ("linear", "mla"),
    "ling3_flash": ("linear", "mla"),
    "ring_mini_linear_20": ("linear", "full"),
    "superapriel_15b": ("full", "window", "linear"),
    "phi4_mini_flash": ("window", "ssm", "memory"),
    "zaya1_8b": ("conv", "full"),
    "deepseek_v4_flash": ("window", "compressed"),
    "deepseek_v41_flash": ("window", "compressed", "memory"),
    "evo2_7b": ("full", "conv", "recurrent"),
    "gemma2_9b": ("window", "full"),
    "mimo_v2_flash": ("window", "full"),
    "solar_pro_22b": ("window", "full"),
    "nemotron35_transcribe": ("full", "ssm"),
    "granite_speech_5": ("full", "ssm"),
    "kani_tts2": ("conv", "full"),
    "lfm3_omni_2b": ("conv", "full"),
    "nemotron3_nano_omni": ("ssm", "full"),
    "zonos3_mini": ("linear", "full"),
}
LABELS = {
    "full_attention": "full",
    "attention": "full",
    "sliding_attention": "window",
    "linear_attention": "linear",
    "mamba": "ssm",
    "conv": "conv",
    "deepseek_sparse_attention": "mla_indexed",
}
PAGED = {
    "draft": "paged_kv",
    "full": "paged_kv",
    "window": "window",
    "mla": "mla",
    "mla_indexed": "mla",
    "compressed": "compressed",
}


def banks(card, unit, axes):
    model, facts = card["key"], card["facts"]
    if unit == "decoder_layer":
        layer = axes["layer_type"]
        if layer == "latent_moe":
            return {}  # Only the routed sublayer, no sequence mixer.
        if layer.startswith(("kda_", "gdn_")):
            return {"linear": 1}
        if layer == "mamba2":
            return {"ssm": 1}
        if layer.startswith("swa_"):
            return {"window": 1}
        if "mla" in layer:
            return {"mla_indexed" if "dsa" in layer else "mla": 1}
        return {"full": 1}
    if unit == "propose":
        # A draft never inherits the target's layer counts or cache geometry.
        return {"draft": None}
    if model in MIXES:
        return dict.fromkeys(MIXES[model])
    if counts := facts.get("layer_types"):
        return {LABELS[k]: n for k, n in counts.items() if k != "mlp"}
    if counts := facts.get("hybrid_override_pattern"):
        return {"full": counts["*"], "ssm": counts["M"]}
    family = card["family"]
    if family == "hybrid":
        raise ValueError(f"unbound state family for {model}")
    kind = {"ssm": "ssm", "rnn": "recurrent", "mla": "mla"}.get(family, "full")
    if kind == "full" and facts.get("sliding_window"):
        kind = "window"
    return {kind: facts.get("num_hidden_layers")}


def slot_shapes(kind, dtype):
    cfg = "$config." + kind + "."
    conv = [dtype, cfg + "channels", cfg + "history"]
    if kind == "conv":
        return {"history": conv}
    if kind == "linear":
        return {"conv": conv, "matrix": ["f32", cfg + "heads", cfg + "key_width", cfg + "value_width"]}
    if kind == "ssm":
        return {"conv": conv, "ssm": ["f32", cfg + "heads", cfg + "head_dim", cfg + "state_dim"]}
    if kind == "predictor":
        return {k: ["f32", cfg + "layers", cfg + "width"] for k in ("hidden", "cell")}
    if kind == "tracking":
        return {"objects": [dtype, "$fixture.objects", cfg + "frames", cfg + "width"], "frame": ["i32", 1]}
    if kind == "temporal":
        return {"history": [dtype, cfg + "frames", cfg + "width"], "cursor": ["i32", 1]}
    if kind == "stream":
        return {"history": [dtype, cfg + "channels", cfg + "history"], "offset": ["i64", 1]}
    if kind in {"recurrent", "memory"}:
        # A flat logical arena per instance, subdivided by the checkpoint layout.
        return {"state": ["f32", cfg + "elements"]}
    raise ValueError(kind)


def allocate(card, unit, work, inputs, groups, dtype):
    facts = {} if unit == "propose" else card["facts"]
    batch = work.batch
    result = []
    for group, count in groups.items():
        instances = count or f"$layout.{group}.instances"
        layers = f"$layout.{group}.layers"
        if (
            count
            and len(groups) == 1
            and unit != "decoder_layer"
            and count == facts.get("num_hidden_layers")
            and card["family"] != "looped"
        ):
            layers = [0, count]
        if group not in PAGED:
            read = group + ".state_indices"
            write = group + ".destination_indices" if unit == "verify_block" else read
            inputs[read] = inputs[write] = ["i32", batch]
            shapes = slot_shapes(group, dtype)
            if group == "tracking":
                shapes["objects"][1] = work.axes["objs"]
            result.append(
                State(
                    group=group,
                    kind=group,
                    layers=layers,
                    instances=instances,
                    tensors={
                        k: [t, (2 * batch if write != read else batch) + 2, *dims]
                        for k, (t, *dims) in shapes.items()
                    },
                    read=read,
                    write=write,
                    update="shift" if group in {"conv", "stream", "temporal", "tracking"} else "replace",
                )
            )
            continue
        capacity = work.context_capacity
        pages = (capacity + 15) // 16 if isinstance(capacity, int) else "$layout.table_width"
        pool = batch * pages + 2 if isinstance(pages, int) else "$layout.pool_pages"
        read, write = group + ".block_table", group + ".slot_mapping"
        inputs[read] = ["i32", batch, pages]
        inputs[write] = ["i64", inputs["positions"][1]]
        window = None
        if group == "window":
            inputs[group + ".window_start"] = ["i32", batch]
            window = facts.get("sliding_window") or "$config.window"
        prefix = [dtype, pool, 16]
        cfg = "$config." + group + "."
        if group in {"mla", "mla_indexed", "compressed"}:
            tensors = {
                "latent": [*prefix, facts.get("kv_lora_rank") or cfg + "rank"],
                "rope": [*prefix, facts.get("qk_rope_head_dim") or cfg + "rope_width"],
            }
            if group != "mla":
                tensors["index_key"] = [*prefix, cfg + "index_width"]
        else:
            h, q = facts.get("hidden_size"), facts.get("num_attention_heads")
            dim = facts.get("head_dim") or (h // q if h and q and h % q == 0 else None)
            heads = facts.get("num_key_value_heads")
            if len(groups) > 1 and "window" in groups:
                # A global layer can use a different geometry from a local one.
                heads = dim = None
            tensors = {k: [*prefix, heads or cfg + "kv_heads", dim or cfg + "head_dim"] for k in ("k", "v")}
        transform = "post_rope" if facts.get("model_type") == "qwen3" else f"$graph.{group}.key_transform"
        result.append(
            State(
                group=group,
                kind=PAGED[group],
                layers=layers,
                instances=instances,
                tensors=tensors,
                read=read,
                write=write,
                layout="NHD",
                page_size=16,
                pool_pages=pool,
                update="provisional" if unit == "verify_block" else "append",
                key_transform=transform,
                window=window,
            )
        )
    return result
