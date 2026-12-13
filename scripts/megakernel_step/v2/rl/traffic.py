"""Count logical bytes once per active checkpoint tensor or touched embedding row."""

from math import prod

from ..checks import Review

SIZE = dict(bf16=2, f32=4, i32=4, i64=8, bool=1)


def _rows(d, name, x):
    if d.unit == "embed":
        valid = x["valid"]
        if name in {"embed_tokens.weight", "embeddings.word_embeddings.weight"}:
            return x["input_ids"][valid].unique().numel()
        if name == "embeddings.position_embeddings.weight":
            return int(valid.sum())
        if name == "embeddings.token_type_embeddings.weight":
            return 1
    if d.unit == "codec_decode" and ".codebook." in name:
        layer = int(name.split(".codebook.")[0].split(".")[-1])
        if "acoustic_residual_vector_quantizer" in name:
            layer += 1  # Mimi uses the first stream for the semantic codebook.
        return x["codes"][:, layer].unique().numel()
    return None


def _active(d, name, streams):
    if d.model == "siglip2_so400m":
        return name.startswith("vision_model.")
    if d.model == "minilm_l6":
        return not name.startswith("pooler.") and name != "embeddings.position_ids"
    if not d.unit.startswith("codec_"):
        return True
    encoding = d.unit == "codec_encode"
    if not name.startswith("quantizer."):
        return name.startswith(
            ("encoder.", "encoder_transformer.", "downsample.")
            if encoding
            else ("decoder.", "decoder_transformer.", "upsample.")
        )
    if d.model == "encodec_24k":
        return name.endswith(".embed") and int(name.split(".")[2]) < streams
    if d.model == "mimi":
        return (".input_proj." if encoding else ".output_proj.") in name or name.endswith(
            (".embed_sum", ".cluster_usage")
        )
    if d.model == "dac_44k":
        return encoding or ".in_proj." not in name
    raise Review("unknown quantizer")


def kv_bytes(state, x):
    if not state:
        return 0
    if len(state) != 1 or state[0]["kind"] != "paged_kv" or state[0]["window"] is not None:
        raise Review("unsupported SOL state")
    group = state[0]
    page = group["page_size"]
    table = x[group["read"]].tolist()
    # Last pages may be partial. Shared physical prefix rows are read only once.
    live = {
        (row[j // page], j % page)
        for row, n in zip(table, x["seq_lens"].tolist(), strict=True)
        for j in range(n)
    }
    writes = x[group["write"]].numel()
    row_bytes = sum(SIZE[dtype] * prod(tail) for dtype, _, _, *tail in group["tensors"].values())
    return group["instances"] * (len(live) + writes) * row_bytes


def traffic(d, spec, entries, x):
    sizes = dict(io=0, weights=0, kv=kv_bytes(spec["state"], x))
    codes = (spec["inputs"] | spec["outputs"]).get("codes")
    streams = codes[2] if codes else 0
    for item in entries:
        name, shape, group = item["name"], item["shape"], item["group"]
        if group in ("state", "scratch"):
            continue
        if group == "weights":
            if not _active(d, name, streams):
                continue
            rows = _rows(d, name, x)
            if rows is not None:
                if not 0 < rows <= shape[0]:
                    raise Review("invalid embedding rows")
                shape = [rows, *shape[1:]]
        sizes["weights" if group == "weights" else "io"] += SIZE[item["dtype"]] * prod(shape)
    return sizes
