"""One coding episode, with separate public, rotating training and held-out grading paths."""

import hashlib
import math
from pathlib import Path
import random
import tempfile

from ..checks import Review
from ..schema import digest
from .sol import SCHEME, reward, validate
from .runner import Rejected, compile_cuda, submission, worker
from .suite import BASELINE_FILE, IMAGE, LAUNCH_POLICIES, contract, export, pilot, read, table, weights, write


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


def profiles(d, bank, gate):
    if not (bank / "sol.json").is_file():
        raise Review("missing SOL profile, run sol and seal")
    baseline = read(bank / BASELINE_FILE)
    sol = read(bank / "sol.json")
    return baseline, sol, validate(d, gate, baseline, sol)


def freeze_profiles(root):
    """Seal after provisioning. Keep this file and its digest outside the agent workspace."""
    commits = {}
    for k, d in pilot().items():
        _, gate, _ = contract(d, root)
        _, _, commits[k] = profiles(d, root / k, gate)
    write(root / "profiles.json", commits)
    return digest(commits)


class MegakernelEnv:
    """Trusted, one-action environment. An action is a CUDA source and launch configuration.

    Only the agent pack and the sanitized result cross the trainer boundary.
    Review or unexpected exceptions are infrastructure failures. Never label them zero.
    """

    def __init__(self, key, root, hub, *, commitment, split="train", launch_policy="single", gpu_uuid=None):
        if launch_policy not in LAUNCH_POLICIES:
            raise ValueError("unknown launch policy")
        self.launch_policy = launch_policy
        self.gpu_uuid = gpu_uuid
        self.d = pilot()[key]
        self.root = Path(root)
        self.hub = Path(hub)
        self.bank = self.root / key
        self.split = split
        self.spec, self.gate, _ = contract(self.d, self.root)
        self.baseline, self.sol, actual = profiles(self.d, self.bank, self.gate)
        if actual != commitment:
            raise Review("SOL commitment mismatch")
        self.commitment = commitment
        self._ids = None

    def reset(self, seed, workspace=None):
        self._ids = sessions(self.gate, self.split, seed)
        if workspace is not None:
            export(self.d, self.root, self.hub, Path(workspace), launch_policy=self.launch_policy)
        return {
            "task": self.d.key,
            "profile": self.commitment,
            "reward_scheme": SCHEME,
            "launch_policy": self.launch_policy,
            "split": self.split,
            "seed": seed,
        }

    def step(self, solution, *, private=None):
        if self._ids is None:
            raise RuntimeError("reset required")
        ids, self._ids = self._ids, None
        log = {
            "key": self.d.key,
            "profile": self.commitment,
            "reward_scheme": SCHEME,
            "launch_policy": self.launch_policy,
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

        src, launch = submission(solution, self.launch_policy)
        log.update(
            source=hashlib.sha256(src).hexdigest(),
            launch=launch,
            launches_per_call=len(launch.get("kernels", [None])),
        )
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
        with worker(folder, cfg, file, self.baseline["device"], gpu_uuid=self.gpu_uuid) as driver:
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
        return reward(self.sol["samples"], measured, evidence=log)
