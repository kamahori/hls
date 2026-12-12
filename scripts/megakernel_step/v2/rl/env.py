"""One coding episode, with separate public, rotating training and held-out grading paths."""

import hashlib
import math
from pathlib import Path
import random
import statistics
import tempfile

from ..checks import Review
from ..schema import digest
from .runner import Rejected, compile_cuda, submission, worker
from .suite import IMAGE, contract, export, pilot, read, table, weights, write


def sessions(gate, split, seed):
    if split not in {"dev", "train", "test"}:
        raise ValueError("unknown evaluation pool")
    ids = gate["splits"][split]
    if not ids or len(ids) != len(set(ids)):
        raise Review("invalid session pool")
    if split == "train":
        if len(ids) < 2 or set(ids).intersection(
            k for group, v in gate["splits"].items() if group != "train" for k in v
        ):
            raise Review("overlapping or incomplete training pool")
        return random.Random(seed).sample(ids, 2)
    return list(ids)


def reward(samples, measured):
    values = []
    for h, times in measured.items():
        ref = samples[h]
        if not times or any(not math.isfinite(t) or t <= 0 for t in times):
            raise Review("invalid timing data")
        t = statistics.median(times)
        b = ref["median_ns"]
        if not (math.isfinite(t) and t > 0 and math.isfinite(b) and b > 0) or len(times) != len(ref["ns"]):
            raise Review("invalid or unmatched profile")
        values.append(b / (b + t))
    if not values:
        raise Review("empty measurement")
    return statistics.geometric_mean(values)


def verify(driver, spec, gate, s, remap=False):
    import torch
    from ..provision.capture import checked, freeze, state_shapes
    from ..provision.gate import metrics, ratio, Policy
    from ..provision.layout import extract, permute

    calls, state = permute(spec, s.inputs, s.state) if remap else (s.inputs, s.state)
    driver.reset(state)
    trial = []
    for x in calls:
        observed, y, after = driver.invoke(x)
        try:
            checked(observed, spec["inputs"])
            checked(y, spec["outputs"])
            checked(after, state_shapes(spec))
            if any(not torch.equal(x[k].view(torch.uint8), v.view(torch.uint8)) for k, v in observed.items()):
                raise Rejected("input_mutation")
            trial.append(freeze(y) | extract(spec, x, state, after))
            state = after
        except Review as e:
            raise Rejected("wrong_state_or_output", str(e)) from e
    try:
        error = ratio(metrics(spec, s, trial, Policy(**gate["policy"])), gate["bounds"])
    except Review as e:
        raise Rejected("wrong_answer", str(e)) from e
    if not math.isfinite(error) or error > 1:
        raise Rejected("wrong_answer", f"error ratio {error:.6g}")
    return error


def freeze_profiles(root):
    """Seal after provisioning. Keep this file and its digest outside the agent workspace."""
    commits = {}
    for k, d in pilot().items():
        _, gate, _ = contract(d, root)
        baseline = read(root / k / "baseline.json")
        if baseline["gate"] != digest(gate) or baseline["key"] != k:
            raise Review("profile drift")
        commits[k] = digest(baseline)
    write(root / "profiles.json", commits)
    return digest(commits)


class MegakernelEnv:
    """Trusted, one-action environment. An action is a CUDA source and launch configuration.

    Only the agent pack and the sanitized result cross the trainer boundary.
    Review or unexpected exceptions are infrastructure failures. Never label them zero.
    """

    def __init__(self, key, root, hub, *, commitment, split="train"):
        self.d = pilot()[key]
        self.root = Path(root)
        self.hub = Path(hub)
        self.bank = self.root / key
        self.split = split
        self.spec, self.gate, _ = contract(self.d, self.root)
        self.baseline = read(self.bank / "baseline.json")
        if (
            digest(self.baseline) != commitment
            or self.baseline["gate"] != digest(self.gate)
            or self.baseline["key"] != key
            or self.baseline["track"] != "cuda-device.v1"
            or self.baseline["warmups"] != 5
            or self.baseline["repeats"] != 30
        ):
            raise Review("profile mismatch")
        self.commitment = commitment
        self._ids = None

    def reset(self, seed, workspace=None):
        self._ids = sessions(self.gate, self.split, seed)
        if workspace is not None:
            export(self.d, self.root, self.hub, Path(workspace))
        return {"task": self.d.key, "profile": self.commitment, "split": self.split, "seed": seed}

    def step(self, solution, *, private=None):
        if self._ids is None:
            raise RuntimeError("reset required")
        ids, self._ids = self._ids, None
        log = {
            "key": self.d.key,
            "profile": self.commitment,
            "image": IMAGE,
            "sessions": ids,
            "split": self.split,
        }
        try:
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                try:
                    value = self._grade(Path(solution), ids, log, folder)
                finally:
                    if private:
                        for name in ("compile.log", "worker.log"):
                            if (folder / name).exists():
                                log[name] = (folder / name).read_bytes()[-4096:].decode(errors="replace")
            result = {"status": "passed", "reward": value, "done": True}
        except Rejected as e:
            result = {"status": e.status, "reward": 0.0, "done": True}
            log["failure"] = str(e)
            if self.split == "dev" or e.status == "compile_error":
                result["diagnostic"] = str(e)[:2048]
        finally:
            if private:
                write(Path(private), log)
        return result

    def _grade(self, solution, ids, log, folder):
        from ..provision.capture import file_hash, load, manifest

        src, launch = submission(solution)
        log.update(source=hashlib.sha256(src).hexdigest(), launch=launch)
        compile_cuda(src, folder, 90)
        log["compiled"] = True
        file = weights(self.d, self.hub)
        entries = table(self.spec, file)
        if file_hash(file) != self.baseline["weights"] or digest(entries) != self.baseline["table"]:
            raise Review("checkpoint drift")
        cfg = dict(
            table=entries, launch=launch, repeats=self.baseline["repeats"], warmups=self.baseline["warmups"]
        )
        measured = {}
        errors = []
        with worker(folder, cfg, file, self.baseline["device"]) as driver:
            for timed in (False, True):
                driver.timed = timed
                for i, key in enumerate(ids):
                    if manifest(self.bank, key)["split"] != self.split:
                        raise Review("unexpected session split")
                    s = load(self.bank, key, self.d, evaluation=True)
                    driver.times = []
                    errors.append(verify(driver, self.spec, self.gate, s))
                    if timed:
                        measured[key] = driver.times
                    elif i == 0 and s.state:
                        errors.append(verify(driver, self.spec, self.gate, s, True))
                    del s
        if set(measured) != set(ids):
            raise Review("incomplete evaluation")
        log.update(
            worst_ratio=max(errors),
            launches=driver.launches,
            peak_bytes=driver.peak,
            timings_ns=measured,
            device=self.baseline["device"],
        )
        return reward(self.baseline["samples"], measured)
