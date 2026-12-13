from miles_plugins.models.qwen3_8_next.model_provider import get_qwen3_8_next_model_provider
import re


def provider(pre_process=True, post_process=True, vp_stage=None, *, args):
    model = get_qwen3_8_next_model_provider(
        pre_process=pre_process, post_process=post_process, vp_stage=vp_stage, args=args
    )
    total = 0
    active = []
    for name, p in model.named_parameters():
        keep = bool(
            re.match(
                r"^(?:decoder\.layers\.(?:36|37|38|39)\.|decoder\.final_layernorm\.|output_layer\.)", name
            )
        )
        if not keep:
            p.requires_grad_(False)
        if p.requires_grad:
            total += p.numel()
            active.append(name)
    if "output_layer.weight" not in active or total <= 1_000_000_000:
        raise RuntimeError("Unexpected Qwen4 trainable parameter set")
    print("HLS trainable", total, len(active), active[:3], active[-3:], flush=True)
    return model
