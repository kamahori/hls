"""Run OpenCode in a disposable CPU container attached only to a sealed model service."""

from contextlib import ExitStack
import hashlib
import json
import shutil
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from ..checks import Review
from .suite import IMAGE, POLICY, write
from .training import collector, submission_digest

PROMPT = """You are writing CUDA code for a complete inference step. Read /task/TASK.md now.
Write /work/step.cu and /work/launch.json using the write/edit tools. No other files are submitted.
There is no GPU here. Compile with nvcc --cubin -arch=sm_103 -std=c++17 -O3 step.cu -o /tmp/test.cubin and fix errors.
Look up offsets in /task/indices.tsv. Follow the launch format in /task/TASK.md. Read only the relevant portions of large modeling files to conserve context.
Time is limited. Prefer a simple correct implementation and write files early. Do not query another model or the internet. Stop after your submission compiles."""


PRACTICE = """This is a CUDA completion exercise. Read /task/TASK.md and inspect /work/step.cu.
An incomplete step.cu and its matching launch.json are already in /work. Implement the missing TODOs
in the existing kernel. Keep the rest of the implementation and launch configuration unchanged.
There is no GPU here. Compile with nvcc --cubin -arch=sm_103 -std=c++17 -O3 step.cu -o /tmp/test.cubin
and fix errors. Stop when the submission compiles. Do not query another model or the internet."""


def config(model=POLICY, steps=18):
    return {
        "provider": {
            "rollout": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local policy",
                "options": {"baseURL": "http://127.0.0.1:8000/v1", "apiKey": "local"},
                "models": {
                    "policy": {
                        "id": model,
                        "name": model,
                        "tool_call": True,
                        "limit": {"context": 49152, "output": 12288},
                    }
                },
            }
        },
        "model": "rollout/policy",
        "small_model": "rollout/policy",
        "enabled_providers": ["rollout"],
        "autoupdate": False,
        "share": "disabled",
        "snapshot": False,
        "agent": {"build": {"steps": steps}, "title": {"disable": True}, "summary": {"disable": True}},
        "permission": {
            "*": "deny",
            "read": "allow",
            "list": "allow",
            "grep": "allow",
            "glob": "allow",
            "edit": "allow",
            "bash": "allow",
            "external_directory": {"/task": "allow", "/task/**": "allow", "/tmp/**": "allow"},
        },
    }


def verified_assets(task):
    """Check all public files before giving the agent read access."""
    manifest = task / "assets.json"
    actual = {}
    for p in task.rglob("*"):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise Review("unexpected agent asset")
        if p != manifest and p.is_file():
            with p.open("rb") as f:
                actual[str(p.relative_to(task))] = hashlib.file_digest(f, "sha256").hexdigest()
    data = manifest.read_bytes()
    if "TASK.md" not in actual or actual != json.loads(data):
        raise Review("agent pack changed after export")
    return hashlib.sha256(data).hexdigest()


def check_endpoint(service):
    info = json.loads(subprocess.check_output(["docker", "inspect", service]))[0]
    if not info["State"]["Running"] or info["HostConfig"]["NetworkMode"] != "none":
        raise Review("use a running policy container with network=none")
    return info["Id"]


def run_agent(
    task,
    out,
    *,
    binary,
    service,
    seconds=1200,
    model=POLICY,
    steps=18,
    record_tokens=False,
    policy_revision=None,
    disable_thinking=False,
):
    """Output is a submission directory and private trajectory. No Docker socket or verifier mounts."""
    asset_hash = verified_assets(task)
    endpoint = check_endpoint(service)
    if seconds <= 0 or steps <= 0:
        raise ValueError("positive budgets required")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    name = "rl-code-" + uuid.uuid4().hex
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
        settings = config(model, steps)
        if record_tokens:
            if not policy_revision:
                raise Review("token collection requires a policy revision")
            url = stack.enter_context(collector(endpoint, out / "records", model, disable_thinking))
            settings["provider"]["rollout"]["options"]["baseURL"] = url
        tmp = Path(scratch)
        write(tmp / "agent.json", settings)
        work = tmp / "work"
        work.mkdir()
        assisted = (task / "starter").exists()
        prompt = PRACTICE if assisted else PROMPT
        if assisted:
            for file in ("step.cu", "launch.json"):
                shutil.copyfile(task / "starter" / file, work / file)
        cmd = [
            "docker",
            "run",
            "--name",
            name,
            "--rm",
            "--network",
            "container:" + endpoint,
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--pids-limit=384",
            "--memory=6g",
            "--cpus=3",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=3g",
            "-v",
            f"{binary.resolve()}:/bin/opencode:ro",
            "-v",
            f"{task.resolve()}:/task:ro",
            "-v",
            f"{tmp}/agent.json:/config.json:ro",
            "-v",
            f"{work}:/work:rw",
            "-e",
            "HOME=/tmp",
            "-e",
            "OPENCODE_CONFIG=/config.json",
            "-e",
            "OPENCODE_DISABLE_MODELS_FETCH=1",
            "-e",
            "OPENCODE_DISABLE_AUTOUPDATE=1",
            "-e",
            "OPENCODE_DISABLE_LSP_DOWNLOAD=1",
            "-e",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS=1",
            "-e",
            "OPENCODE_DISABLE_PROJECT_CONFIG=1",
            "-e",
            "OPENCODE_DISABLE_SHARE=1",
            "-e",
            "DO_NOT_TRACK=1",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "-w",
            "/work",
            "--entrypoint",
            "/bin/opencode",
            IMAGE,
            "run",
            "--pure",
            "--model",
            "rollout/policy",
            "--format",
            "json",
            prompt,
        ]
        rg = shutil.which("rg")
        if rg:
            cmd[2:2] = ["-v", f"{Path(rg).resolve()}:/usr/local/bin/rg:ro"]
        with (out / "events.jsonl").open("wb") as stream, (out / "stderr.log").open("wb") as log:
            try:
                result = subprocess.run(cmd, timeout=seconds, stdout=stream, stderr=log)
                status = "completed" if result.returncode == 0 else "harness_error"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
        events = []
        for line in (out / "events.jsonl").read_text(errors="replace").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        if status == "completed" and (not events or any(e.get("type") == "error" for e in events)):
            status = "harness_error"
        for file in ("step.cu", "launch.json"):
            p = work / file
            if not p.is_symlink() and p.is_file() and p.stat().st_size <= 1048576:
                (out / file).write_bytes(p.read_bytes())
        if status == "completed" and not all((out / f).is_file() for f in ("step.cu", "launch.json")):
            status = "no_submission"
        finished = [e["part"] for e in events if e.get("type") == "step_finish"]
        tokens = out / "records/actions.jsonl"
        with binary.open("rb") as src:
            binary_hash = hashlib.file_digest(src, "sha256").hexdigest()
        report = dict(
            submission=submission_digest(out),
            policy_revision=policy_revision,
            disable_thinking=disable_thinking,
            actions=hashlib.sha256(tokens.read_bytes()).hexdigest() if tokens.exists() else None,
            binary=binary_hash,
            assets=asset_hash,
            ripgrep=bool(rg),
            status=status,
            policy=model,
            budget_seconds=seconds,
            step_cap=steps,
            elapsed=time.monotonic() - start,
            events=len(events),
            turns=len(finished),
            tool_calls=sum(e.get("type") == "tool_use" for e in events),
            tokens=[f.get("tokens") for f in finished],
            task=task.name,
            launch_policy="sequence"
            if "kernels" in json.loads((task / "launch.json").read_text())
            else "single",
            prompt=prompt,
            assisted=assisted,
            settings=config(model, steps),
            image=IMAGE,
        )
        write(out / "agent.json", report)
        return report
