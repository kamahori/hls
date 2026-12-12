"""One tensor boundary per operation. All shapes describe capacity in logical order."""

from dataclasses import dataclass, field

from .schema import Work
from .state import banks

LANGUAGE = {
    "decode",
    "prefill",
    "propose",
    "verify_block",
    "adapter_decode",
    "text_refine",
    "decoder_layer",
    "experts",
    "embed",
    "rerank",
}
AUDIO = {
    "speech_encode",
    "speech_decode",
    "speech_chunk",
    "transducer_join",
    "speech_frame",
    "speech_refine",
    "audio_chunk",
    "audio_forward",
    "synthesize",
    "duplex_chunk",
    "codec_encode",
    "codec_decode",
    "codec_frame",
}
VISUAL = {
    "vision_forward",
    "mask",
    "track_frame",
    "denoise",
    "video_chunk",
    "image_token",
    "image_refine",
    "multimodal_prefill",
    "action_token",
    "action_chunk",
    "action_refine",
}


def length(x):
    if isinstance(x, int):
        return x
    if x.endswith("k"):
        return {"131k": 131072, "524k": 524288}.get(x, int(x[:-1]) * 1024)
    if x.endswith("M"):
        return int(x[:-1]) * 1_000_000
    return int(x)


@dataclass
class Call:
    unit: str
    b: int
    a: dict
    card: dict
    dtype: str
    method: str | None
    inputs: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    costs: list = field(default_factory=list)
    calls: int = 1
    selection: str = "all_valid"
    context: dict = field(default_factory=dict)

    def ragged(self, capacity="$fixture.context", prefix=None, query=None):
        self.groups = banks(self.card, self.unit, self.a)
        if self.unit in {"speech_decode", "speech_frame", "image_token", "action_token"}:
            query = 1
        self.context = dict(
            context_capacity=capacity,
            initial_lengths=[prefix] * self.b if prefix is not None else "$fixture.prefix_lengths",
            query_lengths=[query] * self.b if query is not None else "$fixture.query_lengths",
        )
        n = self.b * query if query else "$fixture.tokens"
        self.inputs.update(positions=["i64", n], qo_indptr=["i32", self.b + 1], seq_lens=["i32", self.b])
        return n

    def work(self):
        probes = ["held_out", "fresh_scratch", "negative_controls"]
        if self.groups:
            probes += ["reset", "reorder", "reuse", "continuation", "inactive", "independent_trajectory"]
        if self.context and any(
            k in {"full", "window", "mla", "mla_indexed", "compressed", "draft"} for k in self.groups
        ):
            probes += ["ragged", "page_boundary", "shared_prefix"]
        if self.unit in {"prefill", "multimodal_prefill"}:
            probes.append("readback")
        return Work(
            batch=self.b,
            axes=self.a,
            generator=self.unit + ".fixtures.v1",
            calls=self.calls,
            selection=self.selection,
            probes=probes,
            **self.context,
        )


def language(c):
    u, b, a, f, t, x, y = c.unit, c.b, c.a, c.card["facts"], c.dtype, c.inputs, c.outputs
    h = f.get("hidden_size") or "$config.hidden_size"
    v = f.get("vocab_size") or "$config.vocab_size"
    c.costs = ["projections", "normalization", "activation"]
    if u in {"embed", "rerank"}:
        _, s = map(int, (a.get("bl") or a["pairs"]).split("x"))
        x.update(input_ids=["i64", b, s], valid=["bool", b, s])
        if u == "rerank":
            x["pair_offset"] = ["i32", b]
            y["score"] = ["f32", b, 1]
        else:
            y["embedding"] = ["f32", b, "$config.embedding_width"]
            if a.get("heads") == "all":
                y.update(lexical=["f32", b, s], late_interaction=["f32", b, s, "$config.late_width"])
        c.costs += ["embedding", "mask_pairs", "pooling"]
        return
    if u in {"experts", "decoder_layer"}:
        n = a["tokens"]
        x["hidden"] = [t, n, h]
        y["hidden_out"] = [t, n, h]
        if u == "experts":
            k = f.get("num_experts_per_tok") or "$config.top_k"
            x.update(expert_ids=["i32", n, k], mixing_weights=["f32", n, k])
            c.costs += ["fixed_dispatch", "expert_union", "combine"]
        elif a["layer_type"] == "latent_moe":
            c.costs += ["router", "expert_union", "latent_projection"]
        else:
            prefix = length(a["kv"])
            c.ragged(prefix + n // b, prefix, n // b)
            x["residual"] = [t, n, h]
            if "moe" in a["layer_type"]:
                c.costs += ["router", "expert_union"]
        return
    cap = length(a["band"][1:] if "band" in a else a["len"])
    c.costs += ["embedding", "selected_head"]
    if f.get("num_experts") or f.get("n_routed_experts") or c.card["family"] == "moe":
        c.costs += ["router", "expert_union"]
    if u == "text_refine":
        x.update(canvas=["i64", b, cap], masked=["bool", b, cap], time=["f32", b], selected=["i64", b, 8])
        y["logits"] = [t, b, 8, v]
        c.costs += ["mask_pairs"]
        c.selection = "eight_masked_per_row"
        return
    c.calls = 8 if u in {"decode", "adapter_decode"} else 1
    query = {"prefill": cap, "verify_block": 4, "propose": {"dspark": 7, "dflash": 16}.get(c.method, 1)}.get(
        u, 1
    )
    n = c.ragged(cap, cap - query * c.calls, query)
    x["input_ids"] = ["i64", n]
    p = n
    if u == "prefill":
        p = b * min(query, 8)
        x["logit_positions"] = ["i64", p]
        c.selection = "sorted_eight_per_row_including_last"
    if u == "verify_block":
        x["ancestor_mask"] = ["bool", b, query, query]
        c.selection = "causal_chain_all_provisional"
    if u == "adapter_decode":
        x["adapter_scale"] = ["f32", b]
        c.costs += ["unmerged_adapter"]
    if u == "propose":
        if c.method != "draft":
            x["target_features"] = [t, b, "$config.feature_taps", h]
        v = "$config.draft_vocab"
        c.costs = ["draft_graph", "selected_head"]
    y["logits"] = [t, p, v]


def codec(c):
    from tasks.megakernels.common.codec import CODECS, frames

    u, b, a, m, x, y = c.unit, c.b, c.a, c.card["key"], c.inputs, c.outputs
    seconds = int(a.get("a", "1s")[:-1])
    spec = CODECS.get(m)
    samples = "$fixture.samples"
    if spec:
        n = 1 if u == "codec_frame" else frames(spec, seconds)
        samples = spec.sample_rate * seconds if u == "codec_encode" else n * spec.hop
        codes = (
            {"codes": ["i64", b, spec.quantizers, n]}
            if spec.quantizers
            else {"latent": ["f32", b, n, spec.latent_dim]}
        )
    elif m == "snac_24k":
        codes = {f"codes_{i}": ["i64", b, f"$fixture.frames_{i}"] for i in range(3)}
    elif m == "nano_codec":
        codes = {"codes": ["i64", b, 4, 1 if u == "codec_frame" else "$fixture.frames"]}
    else:
        raise ValueError(m)
    waveform = {"waveform": ["f32", b, 1, samples]}
    x.update(waveform if u == "codec_encode" else codes)
    y.update(codes if u == "codec_encode" else waveform)
    if u == "codec_frame":
        c.groups = {"stream": None}
    c.costs = ["convolution", "codec_transform", "quantizer_or_latent"]


def audio(c):
    u, b, a, t, m, x, y = c.unit, c.b, c.a, c.dtype, c.card["key"], c.inputs, c.outputs
    v = "$config.vocab_size"
    frames = "$fixture.frames"
    features = [t, b, frames, "$config.encoder_width"]
    codes = "$config.codebooks"
    c.costs = ["acoustic_graph", "valid_samples", "projections"]
    if u.startswith("codec_"):
        return codec(c)
    if u == "speech_encode":
        if m in {"moonshine_base", "omniasr_ctc_1b"}:
            x["waveform"] = ["f32", b, "$fixture.samples"]
        else:
            x["features"] = ["f32", b, "$fixture.input_frames", "$config.feature_width"]
        x.update(lengths=["i32", b], task_ids=["i32", b])
        if m == "granite_speech_nar":
            x["hypothesis"] = ["i64", b, "$fixture.words"]
            y["edit_logits"] = [t, b, "$fixture.words", v]
        elif m in {"parakeet_ctc_11b", "citrinet_1024", "sensevoice_small", "omniasr_ctc_1b"}:
            y["frame_logits"] = [t, b, frames, v]
        else:
            y["memory"] = features
        y["valid_lengths"] = ["i32", b]
    elif u in {"speech_decode", "transducer_join"}:
        x["prior_id"] = ["i64", b]
        if u == "speech_decode":
            c.ragged()
            x.update(memory=features, memory_lengths=["i32", b])
            c.costs.append("encoder_memory")
        else:
            x["encoder_frame"] = [t, b, "$config.encoder_width"]
            c.groups = {"predictor": 1}
            if m == "parakeet_tdt_06b":
                y["duration_logits"] = [t, b, "$config.durations"]
        y["logits"] = [t, b, v]
    elif u in {"speech_chunk", "audio_chunk", "audio_forward"}:
        x.update(waveform=["f32", b, "$fixture.samples"], lengths=["i32", b])
        if u != "audio_forward":
            c.groups = {"stream": None}
            x["final"] = ["bool", b]
            y["valid_lengths"] = ["i32", b]
            if "spk" in a:
                x["speaker_kernel"] = [t, b, a["spk"], "$config.speaker_dim"]
            y["frame_scores"] = [t, b, frames, "$config.head_width"]
        elif m == "sepformer":
            y["sources"] = ["f32", b, a["spk"], "$fixture.samples"]
        elif m in {"pyannote_community1", "nemotron3_diarization"}:
            y["speaker_logits"] = [t, b, frames, "$config.speakers"]
        elif m == "ast_audioset":
            y["class_logits"] = [t, b, "$config.classes"]
        elif m == "wavlm_large":
            y["features"] = features
        else:
            y["embedding"] = ["f32", b, "$config.embedding_width"]
    elif u in {"speech_frame", "duplex_chunk"}:
        c.ragged()
        x["conditioning"] = [t, b, "$fixture.prompt", "$config.condition_width"]
        if u == "duplex_chunk":
            x.update(user_audio=["f32", b, "$fixture.samples"], prior_text=["i64", b])
            if a.get("inp") == "audio+video":
                x["video"] = [t, b, frames, 3, "$fixture.height", "$fixture.width"]
            y["text_logits"] = [t, b, v]
            c.groups["stream"] = None
        if m == "vibevoice_15b":
            x["prior_latent"] = [t, b, "$config.latent_width"]
            y["latent_parameters"] = [t, b, "$config.parameter_width"]
        else:
            x.update(previous_codes=["i64", b, codes], teacher_codes=["i64", b, codes])
            y["code_logits"] = [t, b, codes, "$config.code_vocab"]
        c.costs.append("temporal_and_depth_heads")
    elif u == "speech_refine":
        x.update(time=["f32", b], conditioning=[t, b, "$fixture.prompt", "$config.condition_width"])
        if m == "maskgct":
            x["canvas"] = ["i64", b, frames]
            y["mask_logits"] = [t, b, frames, v]
        else:
            x["noisy"] = [t, b, frames, "$config.latent_width"]
            y["prediction"] = x["noisy"]
        c.selection = "one_timestep_per_fixture"
    elif u == "synthesize":
        x.update(
            phones=["i64", b, a["ph"]], durations=["i32", b, a["ph"]], noise=["f32", b, "$fixture.samples"]
        )
        y["waveform"] = ["f32", b, "$fixture.samples"]
    else:
        raise ValueError(u)


def visual(c):
    u, b, a, t, m, x, y = c.unit, c.b, c.a, c.dtype, c.card["key"], c.inputs, c.outputs
    c.costs = ["visual_graph", "pixels_or_patches", "projections"]
    height, width = "$fixture.height", "$fixture.width"
    if u == "vision_forward":
        from tasks.megakernels.common.vision import ENCODERS, out_decl

        r = a.get("r", "$config.resolution")
        x["pixels"] = ["f32", b, *([a["f"]] if "f" in a else []), 3, r, r]
        if m in ENCODERS:
            out = out_decl(ENCODERS[m], r, b)
            y[out.name] = ["f32", *out.shape]
        elif m == "rtdetr_v2_r50":
            y.update(
                boxes=["f32", b, "$config.queries", 4],
                classes=["f32", b, "$config.queries", "$config.classes"],
            )
        elif m == "vjepa2_vitl":
            y["features"] = [t, b, "$fixture.patches", "$config.hidden_size"]
        else:
            raise ValueError(m)
    elif u in {"mask", "track_frame"}:
        prompts = a.get("objs", a.get("prompts"))
        x.update(pixels=["f32", b, 3, height, width], prompts=[t, b, prompts, "$config.prompt_width"])
        y["mask_logits"] = ["f32", b, prompts, "$config.mask_height", "$config.mask_width"]
        if u == "track_frame":
            c.groups = {"tracking": 1}
    elif u == "multimodal_prefill":
        n = c.ragged()
        x.update(input_ids=["i64", n], selected=["i64", b])
        modality = a.get("inp", "video" if a.get("vid") else "image")
        if modality != "text":
            x["placement"] = ["i32", "$fixture.placements", 2]
            if modality.startswith(("speech", "audio")):
                x["audio"] = ["f32", b, "$fixture.samples"]
            else:
                images = (
                    int(a["vid"][:-1])
                    if "vid" in a
                    else a.get(
                        "imgs", "$fixture.frames" if modality.startswith("video") else "$fixture.tiles"
                    )
                )
                x["pixels"] = [t, b, images, 3, a.get("img", height), a.get("img", width)]
        c.selection = "last_valid_per_row"
        y["logits"] = [t, b, "$config.vocab_size"]
        c.costs += (
            ["modality_encoder", "projector", "selected_head"] if modality != "text" else ["selected_head"]
        )
    elif u == "image_token":
        c.ragged()
        x.update(prior_image_id=["i64", b], conditioning=[t, b, "$config.hidden_size"])
        y["image_logits"] = [t, b, "$config.image_vocab"]
        c.costs += ["guidance_branches", "selected_head"]
    elif u in {"denoise", "image_refine", "video_chunk"}:
        c.selection = "one_timestep_per_fixture"
        x["time"] = ["f32", b]
        if m == "mattergen":
            x.update(
                coordinates=["f32", b, "$fixture.sites", 3],
                lattice=["f32", b, 3, 3],
                types=["i64", b, "$fixture.sites"],
            )
            y.update(
                coordinate_update=x["coordinates"],
                lattice_update=x["lattice"],
                type_logits=[t, b, "$fixture.sites", "$config.classes"],
            )
            c.costs = ["periodic_graph", "message_passing", "prediction_heads"]
            return
        if m == "corrdiff":
            x.update(
                noisy=[t, b, "$config.channels", height, width],
                coarse=[t, b, "$config.forcings", height, width],
            )
            y["residual"] = x["noisy"]
            c.costs = ["convolution", "grid_transform", "residual_head"]
            return
        x.update(
            noisy=[t, b, "$fixture.latent_tokens", "$config.channels"],
            conditioning=[t, b, "$fixture.prompt", "$config.condition_width"],
        )
        y["prediction"] = x["noisy"]
        if a.get("refs") or a.get("cond") == "image" or a.get("mode") == "continue":
            x["references"] = [t, b, a.get("refs", 1), "$fixture.reference_tokens", "$config.channels"]
        if m in {"ltx25", "kandinsky6_lite", "minimax_h3", "mova_360p"}:
            x["audio"] = [t, b, "$fixture.audio_frames", "$config.audio_channels"]
            y["audio_prediction"] = x["audio"]
        if u == "video_chunk":
            c.groups = {"temporal": None}
        c.costs += ["mask_pairs", "guidance_branches"]
    elif u in {"action_token", "action_chunk", "action_refine"}:
        x.update(
            cameras=[t, b, a.get("cam", "$fixture.cameras"), 3, height, width],
            observation=["f32", b, "$config.observation_width"],
        )
        if m not in {"act_aloha", "diffusion_pusht"}:
            x["instruction_ids"] = ["i64", b, "$fixture.prompt"]
        if u == "action_token":
            c.ragged()
            x["prior_action_id"] = ["i64", b]
            y["logits"] = [t, b, "$config.action_vocab"]
        else:
            actions = ["f32", b, "$config.horizon", "$config.action_width"]
            if u == "action_refine":
                c.selection = "one_timestep_per_fixture"
                x.update(noisy_actions=actions, time=["f32", b])
                y["vector_field"] = actions
            else:
                y["actions"] = actions
        c.costs.append("policy_head")
    else:
        raise ValueError(u)


def scientific(c):
    u, b, a, t, m, x, y = c.unit, c.b, c.a, c.dtype, c.card["key"], c.inputs, c.outputs
    if u == "field_update":
        grid = [a["grid"]] * 3 if "grid" in a else ["$fixture.grid_sites"]
        x.update(
            history=[t, b, "$config.history", *grid, "$config.channels"],
            forcing=[t, b, *grid, "$config.forcings"],
        )
        y["next_field"] = [t, b, *grid, "$config.channels"]
        c.costs = ["grid_transforms", "mesh_or_spectral_operator", "pointwise"]
    elif u == "field_forward":
        if m == "domino_drivaerml":
            n = 1_000_000 if a["pts"] == "1M" else 100_000
            x.update(points=["f32", b, n, 3], features=[t, b, n, "$config.channels"])
            y.update(pressure=["f32", b, n, 1], shear=["f32", b, n, 3])
            c.costs = ["neighborhood", "pointwise"]
        else:
            x.update(
                modality_ids=["i32", b, "$fixture.tokens"],
                observations=[t, b, "$fixture.tokens", "$config.channels"],
            )
            y["embedding"] = [t, b, "$config.hidden_size"]
            c.costs = ["modality_codecs", "mask_pairs", "projections"]
    elif u == "energy_force":
        n = {"1k": 1000, "10k": 10000}.get(a["atoms"], a["atoms"])
        x.update(
            positions=["f32", b, n, 3],
            cell=["f32", b, 3, 3],
            types=["i64", b, n],
            neighbors=["i32", b, "$fixture.edges", 2],
        )
        y.update(energy=["f32", b, 1], forces=["f32", b, n, 3])
        c.costs = ["edges", "message_passing", "derivative"]
    elif u in {"sequence_forward", "sequence_refine", "structure_trunk", "structure_refine"}:
        n = a.get("n") or length(a["len"])
        if u.startswith("sequence"):
            x.update(ids=["i64", b, n], mask=["bool", b, n])
            if u == "sequence_refine":
                x["selected"] = ["i64", b, 8]
                y["logits"] = [t, b, 8, "$config.vocab_size"]
            elif m.startswith("esmfold"):
                y["coordinates"] = ["f32", b, n, "$config.sites", 3]
            elif m == "borzoi":
                y["profile"] = [t, b, "$fixture.bins", "$config.channels"]
            else:
                y["logits"] = [t, b, n, "$config.vocab_size"]
        else:
            x.update(single=[t, b, n, "$config.width"], pair=[t, b, n, n, "$config.pair_width"])
            if u == "structure_trunk":
                y.update(single_out=x["single"], pair_out=x["pair"])
            else:
                x.update(coordinates=["f32", b, n, "$config.sites", 3], time=["f32", b])
                y["update"] = x["coordinates"]
                c.selection = "one_timestep_per_fixture"
        c.costs = ["sequence_graph", "interaction_terms", "prediction_heads"]
    elif u == "forecast":
        n = length(a["ctx"])
        x.update(
            context=["f32", b, n], observed=["bool", b, n], time_features=["f32", b, n, "$config.time_width"]
        )
        y["forecast"] = ["f32", b, "$config.patch", "$config.parameters"]
        c.costs = ["context_encoder", "distribution_head"]
    else:
        raise ValueError(u)


def interface(unit, axes, card, dtype, method):
    b = next((axes[k] for k in ("batch", "b", "st", "conv", "series", "ens") if k in axes), 1)
    if unit in {"embed", "rerank"}:
        b = int((axes.get("bl") or axes["pairs"]).split("x")[0])
    if unit == "decoder_layer" and axes.get("kv") and axes["tokens"] <= 256:
        b = axes["tokens"]
    if unit == "image_token" and axes.get("cfg") == "on":
        b *= 2
    call = Call(unit, b, axes, card, dtype, method)
    handler = (
        language if unit in LANGUAGE else audio if unit in AUDIO else visual if unit in VISUAL else scientific
    )
    handler(call)
    return call
