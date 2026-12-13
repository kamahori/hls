"""One trusted GPU worker per episode. Submitted code only runs as a CUDA module."""

from contextlib import contextmanager
import json
import os
import re
import select
import subprocess
import time
import uuid

from ..checks import Review
from .suite import HERE, IMAGE, LAUNCH, LAUNCH_POLICIES, SCRATCH_BYTES, write


class Rejected(Exception):
    """Agent failure with a stable reason. Infrastructure exceptions stay separate."""

    def __init__(self, status, reason=""):
        self.status = status
        super().__init__(reason or status)


def configuration(x, launch_policy="single"):
    if launch_policy not in LAUNCH_POLICIES:
        raise ValueError("unknown launch policy")
    if launch_policy == "sequence" and isinstance(x, dict) and "kernels" in x:
        kernels = x["kernels"]
        if (
            x.keys() != {"scratch_bytes", "kernels"}
            or not isinstance(kernels, list)
            or not kernels
            or type(x["scratch_bytes"]) is not int
            or not 0 <= x["scratch_bytes"] <= SCRATCH_BYTES
        ):
            raise Rejected("invalid_launch")
        for item in kernels:
            if (
                not isinstance(item, dict)
                or not {"name", "blocks", "threads"} <= item.keys()
                or item.keys() - {"name", "blocks", "threads", "shared_bytes", "cooperative", "arg"}
                or not isinstance(item["name"], str)
                or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", item["name"])
                or type(item.get("arg", 0)) is not int
                or not -(2**31) <= item.get("arg", 0) < 2**31
            ):
                raise Rejected("invalid_launch")
            configuration(LAUNCH | {k: v for k, v in item.items() if k in LAUNCH})
        return x

    limits = {
        "blocks": (0, 2**31 - 1),
        "threads": (1, 1024),
        "shared_bytes": (0, 220 * 1024),
        "scratch_bytes": (0, SCRATCH_BYTES),
    }
    if not isinstance(x, dict) or x.keys() != LAUNCH.keys() or type(x["cooperative"]) is not bool:
        raise Rejected("invalid_launch")
    if any(type(x[k]) is not int or not a <= x[k] <= b for k, (a, b) in limits.items()) or (
        x["blocks"] == 0 and not x["cooperative"]
    ):
        raise Rejected("invalid_launch")
    return x


def submission(directory, launch_policy="single"):
    files = {}
    for name in ("step.cu", "launch.json"):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1048576:
            raise Rejected("invalid_submission")
        files[name] = path.read_bytes()
    try:
        return files["step.cu"], configuration(json.loads(files["launch.json"]), launch_policy)
    except (ValueError, RecursionError) as e:
        raise Rejected("invalid_launch") from e


def cleanup(name):
    subprocess.run(
        ["docker", "rm", "-f", name], timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def base(name):
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--name",
        name,
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--pids-limit=384",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=3g",
        "-w",
        "/tmp",
        "-e",
        "HOME=/tmp",
        "-e",
        "OMP_NUM_THREADS=2",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
    ]


def compile_cuda(src, build, timeout):
    name = "rl-build-" + uuid.uuid4().hex
    (build / "step.cu").write_bytes(src)
    args = base(name) + [
        "--memory=8g",
        "--cpus=4",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-v",
        f"{build}:/build:rw",
        "--entrypoint",
        "nvcc",
        IMAGE,
        "--cubin",
        "-arch=sm_103",
        "-std=c++17",
        "-O3",
        "/build/step.cu",
        "-o",
        "/build/step.cubin",
    ]
    try:
        with (build / "compile.log").open("wb") as stream:
            result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        cleanup(name)
        raise Rejected("compile_timeout") from e
    message = (build / "compile.log").read_bytes()[:4096].decode(errors="replace")
    if result.returncode in (125, 126, 127):
        raise Review("compiler unavailable: " + message)
    if result.returncode or not (build / "step.cubin").is_file():
        raise Rejected("compile_error", message)
    return message


def validate_activity(folder, windows, *, launches_per_call=1):
    from hls.launch_audit.records import KIND_KERNEL, load_audit

    audit = load_audit(folder)
    if len(audit.processes) != 1 or audit.malformed or audit.dropped or audit.overflowed or not windows:
        raise Review("incomplete CUPTI trace")
    events = [json.loads(line) for p in folder.glob("meta-*.jsonl") for line in p.read_text().splitlines()]
    exits = [e for e in events if e["event"] == "exit"]
    if (
        len(exits) != 1
        or exits[0]["records"] != len(audit.records)
        or any(e["event"] == "error" for e in events)
    ):
        raise Review("invalid CUPTI exit or record count")
    if exits[0]["pid"] != audit.processes[0] or (audit.records["pid"] != audit.processes[0]).any():
        raise Review("unexpected audit process")
    # The worker does setup and verification on the same GPU outside each window.
    # Sort once and slice by time, keeping long sequences linear in record count.
    import numpy as np

    previous = 0
    if type(launches_per_call) is not int or launches_per_call < 1:
        raise Review("invalid declared kernel count")
    ends = np.maximum.accumulate(audit.ends)
    for start, end in windows:
        if start < previous or end <= start:
            raise Review("invalid launch interval")
        previous = end
        lo, hi = audit.starts.searchsorted([start, end])
        if lo and ends[lo - 1] > start:
            raise Review("incomplete launch window")
        items = audit.records[lo:hi]
        if len(items) < launches_per_call:
            raise Review("missing launch activity")
        if len(items) > launches_per_call:
            raise Rejected("launch_violation")
        if (items["end_ns"] > end).any() or (items["start_ns"] >= items["end_ns"]).any():
            raise Review("incomplete launch window")
        if (
            (items["kind"] != KIND_KERNEL).any()
            or items["graph_id"].any()
            or items["device"].any()
            or (items["pid"] != audit.processes[0]).any()
        ):
            raise Rejected("launch_violation")
    return len(windows) * launches_per_call


def uuid_for_gpu(selected=None):
    ids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    if selected is not None:
        ids = [gpu for gpu in ids if gpu == selected]
    if len(ids) != 1 or not re.fullmatch("GPU-[0-9a-fA-F-]+", ids[0]):
        raise Review("allocate one visible GPU per worker")
    return ids[0]


class Driver:
    def __init__(self, proc, folder, timeout, config):
        self.proc = proc
        self.folder = folder
        self.deadline = time.monotonic() + 600
        self.timeout = timeout
        self.config = config
        self.windows = []
        self.timed = False
        self.times = []
        self.by_group = {
            g: [e["name"] for e in config["table"] if e["group"] == g] for g in ("inputs", "outputs", "state")
        }

    def expect(self, phase, command=None):
        if command:
            self.proc.stdin.write((command + "\n").encode())
            self.proc.stdin.flush()
        if not select.select(
            [self.proc.stdout], [], [], max(0, min(self.timeout, self.deadline - time.monotonic()))
        )[0]:
            if phase == "loaded":
                raise Review("worker startup timeout")
            raise Rejected("timeout")
        line = self.proc.stdout.readline()
        if not line:
            raise Review("GPU worker closed unexpectedly")
        msg = json.loads(line)
        if msg["phase"] == "failure" and phase != "loaded":
            raise Rejected("runtime_error", msg["error"])
        if msg["phase"] != phase:
            raise Review("worker startup or protocol failure: " + str(msg))
        return msg

    def reset(self, s):
        from safetensors.torch import save_file

        if s:
            save_file(s, str(self.folder / "state.safetensors"))
        self.expect("reset", "reset")

    def invoke(self, x):
        from safetensors.torch import load_file, save_file

        save_file(x, str(self.folder / "input.safetensors"))
        msg = self.expect("result", "invoke" if self.timed else "check")
        windows = msg["windows"]
        repeats = self.config["repeats"]
        if len(windows) != (1 + self.config["warmups"] + repeats if self.timed else 1):
            raise Review("incorrect measurement count")
        self.windows.extend(windows)
        if self.timed:
            self.times.extend(end - start for start, end in windows[-repeats:])
        path = self.folder / "out.safetensors"
        raw = load_file(str(path))
        path.unlink()
        return tuple({k: raw[k] for k in keys} for keys in self.by_group.values())


@contextmanager
def worker(build, config, weights, device, timeout=120, *, gpu_uuid=None):
    name = "rl-device-" + uuid.uuid4().hex
    bridge = build / "bridge"
    bridge.mkdir()
    write(build / "config.json", config)
    audit = HERE.parents[3] / "src/hls/launch_audit/injection"
    cmd = base(name) + [
        "--memory=32g",
        "--cpus=6",
        "--gpus",
        "device=" + uuid_for_gpu(gpu_uuid),
        "-i",
        "-v",
        f"{weights}:/model.safetensors:ro",
        "-v",
        f"{HERE / 'worker.py'}:/run.py:ro",
        "-v",
        f"{build / 'step.cubin'}:/binary:ro",
        "-v",
        f"{audit}:/audit:ro",
        "-v",
        f"{build / 'config.json'}:/config.json:ro",
        "-v",
        f"{bridge}:/bridge:rw",
        "--entrypoint",
        "/bin/bash",
        IMAGE,
        "-ec",
        "sh /audit/build.sh /tmp/audit.so >&2; cp /binary /tmp/step.cubin; "
        "export HLS_LAUNCH_AUDIT_DIR=/bridge CUDA_INJECTION64_PATH=/tmp/audit.so; exec python -u /run.py",
    ]
    with (build / "worker.log").open("wb") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
        runner = Driver(proc, bridge, timeout, config)
        try:
            if runner.expect("loaded")["device"] != device:
                raise Review("baseline device mismatch")
            runner.expect("ready")
            yield runner
            runner.peak = runner.expect("finished", "finish")["peak"]
            if proc.wait(timeout=45) != 0:
                raise Review("worker failed to close")
            runner.launches = validate_activity(
                bridge, runner.windows, launches_per_call=len(config["launch"].get("kernels", [None]))
            )
        finally:
            if proc.poll() is None:
                cleanup(name)
                proc.wait(timeout=30)
            proc.stdin.close()
            proc.stdout.close()
