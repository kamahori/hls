"""Adapters for trusted, caller-owned models. Never load a solution as a producer."""

from contextlib import contextmanager

import torch

from ..checks import Review
from .capture import Session, checked, freeze, targets
from .layout import DTYPES, allocate, install_prefix, locations, view
from .mutations import automatic


@contextmanager
def taps(module, select):
    """Record correlated tensors immediately before a real upstream module runs.

    select(args, kwargs) returns an ABI input mapping. Keep all invocations in order.
    """
    captures = []

    def record(_, args, kwargs):
        captures.append(freeze(select(args, kwargs)))

    handle = module.register_forward_pre_hook(record, with_kwargs=True)
    try:
        yield captures
    finally:
        handle.remove()


def _step(spec, func, x, state, *, gold):
    # Each callable reads logical inputs and state. Only returned rows are committed.
    # A model may use an in-place native cache. Its mutations must not leak
    # to the next call except through the validated logical write set.
    y = freeze(func(freeze(x), freeze(state)))
    desc = targets(spec, x)
    checked(y, desc, gold=gold)
    for k, (paged, _, dest) in locations(spec, x).items():
        value = y[k].to(state[k].dtype)
        view(state[k], paged).index_copy_(1, dest, value)
        if gold and value.is_floating_point():
            y[k] = value.float()
    return y


@torch.inference_mode()
def produce(spec, split, sources, seed, inputs, *, native, gold, mutants=None, prior=None, masks=None):
    """Turn a trusted input capture into a complete Session for any bound operation.

    Functions take (input_map, physical_state) and return outputs plus ONLY the written
    rows in logical order. Keep host tensors at the specified dtypes. A model wrapper
    can run on any device. Both trajectories start at the same real snapshot.
    """
    initial, schedule = allocate(spec, seed)
    if len(inputs) != len(schedule):
        raise Review("one input capture per call required")
    calls = []
    for x, meta in zip(inputs, schedule, strict=True):
        if x.keys() & meta.keys():
            raise Review("producer must not supply generated schedule fields")
        calls.append(freeze(x | meta))
        checked(calls[-1], spec["inputs"])
    if initial:
        prior = prior or {}
        for g in spec["state"]:
            if g["layout"] == "slot_major" or calls[0]["seq_lens"].any():
                if any(g["group"] + "." + k not in prior for k in g["tensors"]):
                    raise Review("missing captured prior state")
        install_prefix(spec, calls[0], initial, prior)
    controls = {}
    if split in {"validation", "sensitive"}:
        for name, f in (automatic(spec, native) | (mutants or {})).items():
            controls[name] = freeze(f(freeze(calls[0]), freeze(initial)))

    def run(f, fp32):
        state = freeze(initial)
        return [_step(spec, f, x, state, gold=fp32) for x in calls]

    standard = run(native, False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    ref = run(gold, True)
    result = Session(split, sources, calls, initial, ref, standard, controls, masks or [])
    result.validate(spec)
    return result


def direct(module, output_names, *, device, compute_dtype):
    """Wrap a stateless torch module whose argument names match a captured boundary."""
    if compute_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise Review("packed graph requires an explicit precision adapter")
    module = module.eval().to(device=device, dtype=compute_dtype)

    def step(x, state):
        if state:
            raise Review("state adapter required")
        inputs = {
            k: v.to(device=device, dtype=compute_dtype if v.is_floating_point() else v.dtype)
            for k, v in x.items()
        }
        y = module(**inputs)
        if isinstance(y, torch.Tensor):
            y = (y,)
        if isinstance(y, dict):
            if y.keys() != output_names.keys():
                raise Review("output names differ")
        else:
            y = dict(zip(output_names, y, strict=True))
        return {k: v.to(dtype=DTYPES[output_names[k][0]]) for k, v in y.items()}

    return step


def module_pair(module, spec, device):
    """Create both stateless roles from one original graph after verifying its precision.

    For a graph with internal QDQ, mixed storage, or a cache, provide explicit wrappers.
    """
    import copy

    p = spec["precision"]
    if (
        spec["state"]
        or p["weights"] not in {"bf16", "fp16", "fp32"}
        or p["activations"] not in {"bf16", "f16", "fp32", "f32"}
    ):
        raise Review("requires explicit state or precision boundary")
    dtype = {"bf16": torch.bfloat16, "f16": torch.float16, "fp32": torch.float32, "f32": torch.float32}[
        p["activations"]
    ]
    expected = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[p["weights"]]
    if expected != dtype or any(t.is_floating_point() and t.dtype != expected for t in module.parameters()):
        raise Review("mixed precision requires a verified cast policy")
    out = spec["outputs"]
    gold_out = {k: ["f32" if DTYPES[t].is_floating_point else t, *shape] for k, (t, *shape) in out.items()}
    return dict(
        native=direct(copy.deepcopy(module), out, device=device, compute_dtype=dtype),
        gold=direct(copy.deepcopy(module), gold_out, device=device, compute_dtype=torch.float32),
    )
