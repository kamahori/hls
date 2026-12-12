"""Behavioral probes that can be run on a trusted boundary without model internals."""

from functools import partial

import torch

from .policy import faults

# Only perturb tensors the operation actually consumes. The producer supplies the
# other faults (skipping an internal module, changing an encoding or pooling, etc.).
INPUTS = {
    "drop_adapter": ("adapter_scale",),
    "wrong_draft_context": ("target_features", "input_ids"),
    "wrong_mask": ("masked", "mask"),
    "drop_expert": ("mixing_weights",),
    "mute_audio": ("waveform", "features", "user_audio"),
    "drop_memory": ("memory",),
    "wrong_predictor": ("prior_id",),
    "drop_conditioning": ("conditioning",),
    "wrong_timestep": ("time",),
    "wrong_durations": ("durations",),
    "wrong_code": ("codes", "codes_0", "latent"),
    "blank_image": ("pixels",),
    "drop_prompt": ("prompts",),
    "drop_media": ("pixels", "audio"),
    "wrong_prefix": ("prior_image_id", "input_ids"),
    "wrong_observation": ("observation",),
    "wrong_history": ("history", "context"),
    "wrong_features": ("features", "observations", "pair"),
    "wrong_input": ("ids",),
    "wrong_neighbors": ("neighbors",),
}


def intervention(native, name, key, inputs, state):
    x = inputs[key]
    if name == "drop_expert":
        x[..., 0] = 0
    elif name == "wrong_mask":
        x.logical_not_()
    elif name == "wrong_timestep":
        x.copy_((x == 0).to(x.dtype))
    elif name in {"wrong_durations", "wrong_history", "wrong_input", "wrong_neighbors"}:
        x.copy_(x.roll(1, dims=1))
    else:
        x.zero_()
    return native(inputs, state)


def reset(native, keys, inputs, state):
    for k in keys:
        state[k].zero_()
    return native(inputs, state)


def automatic(spec, native):
    controls = {}
    for name in faults(spec):
        key = next((k for k in INPUTS.get(name, ()) if k in spec["inputs"]), None)
        if key:
            controls[name] = partial(intervention, native, name, key)
        elif name in {"ignore_history", "reset_history", "reset_recurrent"}:
            groups = [
                g
                for g in spec["state"]
                if name == "reset_history"
                or name == "ignore_history"
                and g["layout"] == "NHD"
                or name == "reset_recurrent"
                and g["kind"] in {"ssm", "linear", "recurrent"}
            ]
            keys = [g["group"] + "." + k for g in groups for k in g["tensors"]]
            if keys:
                controls[name] = partial(reset, native, keys)
        elif name == "ignore_ancestor":

            def diagonal(x, state):
                mask = x["ancestor_mask"]
                mask.copy_(torch.eye(mask.shape[-1], dtype=torch.bool))
                return native(x, state)

            controls[name] = diagonal
    return controls
