"""Compile the per-model inference configurations into step contracts."""

import json
from pathlib import Path

from .catalog import MODELS
from .interfaces import interface
from .schema import Accuracy, Artifact, Design, Hardware, Measurement, Precision
from .state import allocate

RULES = {
    "bf16": ["upcast"],
    "fp32": ["upcast"],
    "fp16": ["upcast"],
    "awq": ["affine_groups", "packed_order", "permutation"],
    "int4": ["affine_groups", "packed_order"],
    "w4a16": ["affine_groups", "packed_order"],
    "w8a8": ["integer_scales", "activation_qdq"],
    "fp8": ["fp8_codes", "scale_grid", "activation_graph"],
    "mxfp4": ["e2m1", "shared_exponent", "operand_map"],
    "nvfp4": ["e2m1", "block_scale", "tensor_scale", "activation_graph"],
    "ternary": ["ternary_codes", "weight_scale", "int8_activation_qdq"],
    "sparse24": ["two_of_four", "metadata"],
    "sparse24_fp8": ["two_of_four", "metadata", "fp8_codes", "scale_grid", "activation_qdq"],
    "sparse_attn": ["index_selection", "sparse_mask", "operand_map"],
    "$config.precision": ["operand_map"],
}


def precision(bundle, card, method):
    model = card["key"]
    fmt = (
        bundle["weights_label"]
        or bundle["axes"].get("prec")
        or card["facts"].get("precision")
        or "$config.precision"
    )
    if fmt not in RULES:
        raise ValueError(f"unmapped precision {fmt}")
    rules = list(RULES[fmt])
    act = {
        "bf16": "bf16",
        "fp32": "fp32",
        "fp16": "f16",
        "w8a8": "int8",
        "ternary": "int8",
        "sparse24_fp8": "fp8",
    }.get(fmt, "$graph.activations")
    if model == "command_a_plus_w4a4":
        act = "nvfp4"
        rules.append("activation_qdq")
    if model in {"deepseek_v4_flash", "deepseek_v41_flash"}:
        rules.append("mixed_expert_formats")
    if model == "qwen3_embedding_06b" and fmt == "fp8":
        rules += ["dynamic_from_dense", "activation_qdq"]
        act = "fp8"
    if method:
        rules.append("adapter_scale_no_merge" if method == "lora" else "draft_operand_map")
    dtype = {"fp32": "f32", "fp16": "f16"}.get(fmt, "bf16")
    return Precision(
        weights=fmt,
        activations=act,
        cache=dtype,
        graph=("checkpoint.v1" if fmt.startswith("$") else fmt + ".v1"),
        rules=rules,
    )


def artifact(source):
    return Artifact(**{k: source.get(k) for k in Artifact.model_fields})


def compile_design(bundle, card, unit, alias=""):
    axes, model = bundle["axes"], bundle["model"]
    draft = bundle.get("draft") or {}
    method = draft.get("method") if unit in {"propose", "adapter_decode"} else None
    aux = artifact(draft["checkpoint"]) if method and draft.get("checkpoint") else None
    primary = artifact(bundle["weights"] or card["checkpoint"])
    prec = precision(bundle, card, method)
    call = interface(unit, axes, card, prec.cache, method)
    if unit == "propose" and aux and aux.repo and "Qwen3.5" in aux.repo:
        call.groups["linear"] = None
    work = call.work()
    state = allocate(card, unit, work, call.inputs, call.groups, prec.cache)
    hw = bundle["hardware"]
    partition = (
        "single"
        if hw["count"] == 1
        else "expert_parallel"
        if axes.get("expert_parallel", 1) > 1
        else "checkpoint_plan"
    )
    if axes.get("expert_parallel", hw["count"]) != hw["count"]:
        raise ValueError("EP rank count mismatch")
    hardware = Hardware(kind=hw["gpu"], count=hw["count"], memory_gb=hw["memory_gb"], partition=partition)
    needs = [
        "tensor_inventory",
        "reference_graph",
        "fixture_commitments",
        "environment",
        "capacity_check",
        "error_bounds",
        "held_out_controls",
        "device_profile",
        "cost_trace",
        "trusted_audit",
        "baseline_run",
    ]
    if method == "mtp":
        needs.append("mtp_state_and_geometry")
    if not primary.pinned:
        needs.append("pin_checkpoint")
    if bundle["weights_label"] and not bundle["weights"]:
        raise ValueError("missing variant artifact")
    if axes.get("prec") and not bundle["weights"] and "dynamic_from_dense" not in prec.rules:
        needs.append("bind_variant_or_quantizer")
    if method and method != "mtp" and not (aux and aux.pinned):
        needs.append("pin_auxiliary")
    if method == "mtp":
        needs.append("embedded_head_inventory")
    if prec.rules != ["upcast"]:
        needs.append("operand_formats")
    if state:
        needs.append("state_layout_and_masks")
    if partition != "single":
        needs.append("rank_plan_and_fabric")
    if unit in {"decoder_layer", "experts"}:
        needs.append("layer_index_and_capture")
    costs = ["compulsory_bytes", *call.costs]
    for g in state:
        if g.page_size:
            costs.append("allowed_pairs")
        costs.append(g.kind + "_io_and_update")
    if partition != "single":
        costs.append("fabric_cuts")
    if prec.rules != ["upcast"]:
        costs.append("format_metadata")
    targets = dict(call.outputs)
    for g in state:
        targets.update({f"{g.group}.{k}": v for k, v in g.tensors.items()})
    rows = {
        k: (
            "exact"
            if shape[0] in {"i64", "i32", "bool", "u8"}
            else "token_head"
            if k.endswith((".k", ".v"))
            else "last_axis"
        )
        for k, shape in targets.items()
    }
    name = ".".join(filter(None, [model, unit, axes.get("layer_type"), method]))
    return Design(
        model=model,
        family=card["domain"],
        sources=[bundle["key"]] + ([alias] if alias else []),
        unit=unit,
        implementation=name + ".v1",
        slice=axes.get("layer_type", unit),
        checkpoint=primary,
        auxiliary=aux,
        method=method,
        hardware=hardware,
        workload=work,
        precision=prec,
        inputs=call.inputs,
        outputs=call.outputs,
        state=state,
        accuracy=Accuracy(gold=name + ".gold.fp32.v1", standard=name + ".standard." + prec.graph, rows=rows),
        measurement=Measurement(cost=list(dict.fromkeys(costs)), baseline=name + ".baseline.v1"),
        agent={
            "abi": "build_step.v2",
            "hardware": f"references/hardware/{hardware.kind}/README.md",
            "contract": "bundle.json",
            "brief": "AGENT.md",
        },
        requires=needs,
    )


def designs(root: Path = MODELS):
    """Expand explicit units, retaining historical aliases only for trace identity."""
    for path in sorted(root.glob("*.json")):
        card = json.loads(path.read_text())
        model = card["key"]
        if model != path.stem or not card["configs"]:
            raise ValueError(f"invalid model file {path}")
        sources = set()
        for config, case in sorted(card["configs"].items()):
            units = case["units"]
            if not isinstance(units, list) or not units or len(set(units)) != len(units):
                raise ValueError(f"invalid operations in {model}.{config}")
            names = [config] + ([case["alias"]] if "alias" in case else [])
            for name in names:
                if not name or "." in name or name in sources:
                    raise ValueError(f"invalid or duplicate source {model}.{name}")
                sources.add(name)
            prefix = f"megakernels.{model}."
            bundle = dict(
                model=model,
                key=prefix + config,
                hardware=case.get("hardware", card["hardware"]),
                axes=case["axes"],
                draft=case.get("draft"),
                weights=case.get("weights"),
                weights_label=case.get("weights_label", ""),
            )
            for unit in units:
                yield compile_design(bundle, card, unit, prefix + case["alias"] if "alias" in case else "")
