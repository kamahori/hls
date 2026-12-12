"""Verifier-side replay helpers. Supply a trusted transport to an isolated execution process."""

import torch

from ..checks import Review
from ..resolution import bind
from ..schema import digest
from .capture import checked, freeze, load, manifest, state_shapes
from .gate import Policy, metrics, ratio
from .layout import extract, permute


def replay(d, root, gate, commitment, runner):
    """Check all private sessions. No native model or candidate-dependent calibration.

    runner.reset(initial_state) starts a fresh session. runner.invoke(inputs) must
    return independent post-call snapshots of (inputs, outputs, state). Host transport
    is responsible for process isolation, pointer and weight integrity and launch audit.
    """
    if (
        digest(gate) != commitment
        or gate["status"] != "screened"
        or gate["design"] != d.fingerprint
        or gate["key"] != d.key
        or gate["holds"]
    ):
        raise Review("untrusted or held gate")
    report = {}
    for split in ("test", "validation", "sensitive", "structural"):
        for key in gate["splits"][split]:
            m = manifest(root, key)
            spec = bind(d, m["bindings"])
            if m["split"] != split or digest(spec) != gate["spec"]:
                raise Review("wrong replay contract")
            session = load(root, key, d, evaluation=True)
            probes = [(key, session.inputs, session.state)]
            if split == "test" and key == gate["splits"]["test"][0] and session.state:
                probes.append((key + "/remapped", *permute(spec, session.inputs, session.state)))
            for label, inputs, before in probes:
                runner.reset(freeze(before))
                trial = []
                for x in inputs:
                    observed, out, after = runner.invoke(freeze(x))
                    checked(observed, spec["inputs"])
                    checked(out, spec["outputs"])
                    checked(after, state_shapes(spec))
                    if any(
                        not torch.equal(x[k].view(torch.uint8), v.view(torch.uint8))
                        for k, v in observed.items()
                    ):
                        raise Review("input mutation")
                    trial.append(freeze(out) | extract(spec, x, before, after))
                    before = freeze(after)
                values = metrics(spec, session, trial, Policy(**gate["policy"]))
                report[label] = ratio(values, gate["bounds"])
                if report[label] > 1:
                    return False, report
    return True, report
