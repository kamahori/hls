"""Offline structural checks for a trusted resolver. No execution or approval side effects."""

import re

from .checks import Review
from .compiler import RULES
from .schema import Design, digest

VALIDATION = {"error_bounds", "held_out_controls"}
RANKING = {"cost_trace", "trusted_audit", "baseline_run"}
PIN = {"pin_checkpoint", "pin_auxiliary", "bind_variant_or_quantizer"}


def _substitute(value, bindings):
    if isinstance(value, dict):
        return {k: _substitute(v, bindings) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, bindings) for v in value]
    if isinstance(value, str) and value.startswith("$"):
        return bindings[value]
    return value


def bind(design: Design, bindings: dict):
    """Expand symbolic dimensions, ordered layer IDs and graph choices in a source design.

    Shape checks are structural. A trusted adapter must separately verify geometry,
    rank ownership and exact graph support against the real tensor inventory.
    """
    if set(design.bindings) != bindings.keys():
        raise Review("missing or unexpected binding")
    if set(design.requires) & PIN or not design.checkpoint.pinned:
        raise Review("source must be pinned or a specific quantizer declared first")
    values = design.model_dump(exclude={"sources", "agent", "requires", "status"})
    resolved = _substitute(values, bindings)
    for symbol, value in bindings.items():
        if symbol.startswith("$layout.") and symbol.endswith(".layers"):
            if not isinstance(value, list) or not value or any(type(i) is not int or i < 0 for i in value):
                raise Review("invalid layer IDs")
        elif symbol in {"$fixture.query_lengths", "$fixture.prefix_lengths"}:
            if not isinstance(value, list) or any(type(n) is not int or n < 0 for n in value):
                raise Review("invalid row lengths")
        elif symbol == "$config.precision":
            if value not in RULES or value.startswith("$"):
                raise Review("unrecognized precision")
        elif symbol.startswith("$graph."):
            if not isinstance(value, str) or not re.fullmatch("[a-z][a-z0-9_.]*", value):
                raise Review("invalid graph token")
        elif type(value) is not int or value <= 0:
            raise Review("invalid dimension")
    # Standardize explicit layer order and validate all other fields through the source schema.
    groups = []
    for src, g in zip(design.state, resolved["state"], strict=True):
        ids = list(range(*src.layers)) if isinstance(src.layers, list) else g["layers"]
        if len(ids) != g["instances"]:
            raise Review("layer count mismatch")
        groups.append(g | {"layers": [0, len(ids)]})
        g["layers"] = ids
    try:
        Design.model_validate(design.model_dump() | resolved | {"state": groups})
    except ValueError as exc:
        raise Review("inconsistent resolved shapes") from exc
    return resolved


def execution_id(design, bindings, artifacts):
    """Hash execution and grading commitments, excluding aliases, UI and evidence of a particular run."""
    resolved = bind(design, bindings)
    required = set(design.requires) - {"held_out_controls", "trusted_audit", "baseline_run"}
    if artifacts.keys() != required or any(
        not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in artifacts.values()
    ):
        raise Review("missing or malformed artifact commitments")
    # Loop length, historical mode and conditioning labels are provenance. The approved
    # fixture/graph hashes, shapes, controls and observed boundary define actual semantics.
    resolved["workload"].pop("axes")
    return digest({"contract": resolved, "artifacts": artifacts})


def outstanding(design, verified):
    """Group outstanding checks by transition. Only the trusted provisioner supplies verified keys."""
    needs = set(design.requires)
    if not set(verified) <= needs:
        raise Review("unknown evidence")
    pending = needs - set(verified)
    return {
        "resolved": sorted(pending - VALIDATION - RANKING),
        "validated": sorted(pending & VALIDATION),
        "ranked": sorted(pending & RANKING),
    }
