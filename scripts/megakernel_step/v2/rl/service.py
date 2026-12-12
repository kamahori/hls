"""Local, single-GB300 policy service for the OpenCode sampling phase."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import time
import uuid

from ..checks import Review
from .runner import cleanup, uuid_for_gpu
from .suite import POLICY, REVISION, pilot

VLLM = "sha256:4b408d611f4b4ec2956a39e3eea489c4735c602b3923a2551e0fa58c036a3af8"
TOKENIZER_FILES = ("encoding_qwen4.py", "tokenization_qwen4.py", "processing_qwen4.py", "tiktoken.model")
PATTERNS = ("model*.safetensors", "*.json", "*.model", "*.txt", "*.jinja")


def fetch(hub, with_policy):
    """Explicit download step. Inference and grading work offline."""
    from huggingface_hub import snapshot_download

    sources = {(d.checkpoint.repo, d.checkpoint.revision) for d in pilot().values()}
    if with_policy:
        sources.add((POLICY, REVISION))
    for repo, revision in sorted(sources):
        files = PATTERNS + TOKENIZER_FILES if repo == POLICY else PATTERNS
        snapshot_download(repo, revision=revision, cache_dir=hub, allow_patterns=list(files), max_workers=4)


def service_args(hub, name, gpu):
    # Mount this repository's snapshot and backing blobs only. No user cache or credentials.
    parent = (Path(hub) / ("models--" + POLICY.replace("/", "--"))).resolve()
    snapshot = parent / "snapshots" / REVISION
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    for name_in_repo in (*TOKENIZER_FILES, *set(index["weight_map"].values())):
        if not (snapshot / name_in_repo).is_file():
            raise Review("incomplete pinned Qwen checkpoint: " + name_in_repo)
    return [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--shm-size=12g",
        "--gpus",
        "device=" + gpu,
        "--network",
        "none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-v",
        f"{parent}:/weights:ro",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "VLLM_NO_USAGE_STATS=1",
        "-e",
        "DO_NOT_TRACK=1",
        "-e",
        "VLLM_WORKER_MULTIPROC_METHOD=spawn",
        "--entrypoint",
        "vllm",
        VLLM,
        "serve",
        f"/weights/snapshots/{REVISION}",
        "--trust-remote-code",
        "--served-model-name",
        POLICY,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        # OpenCode compacts at the advertised 49,152 tokens. Large tool replies can
        # arrive in a single turn before it has a chance to compact the transcript.
        "98304",
        "--max-num-seqs",
        "12",
        "--gpu-memory-utilization",
        "0.88",
        "--enable-prefix-caching",
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype",
        "nvfp4",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
        "--language-model-only",
        "--enforce-eager",
    ]


@contextmanager
def local_qwen(hub, timeout=900):
    name = "rl-qwen4-" + uuid.uuid4().hex
    cmd = service_args(hub, name, uuid_for_gpu())
    subprocess.run(cmd, check=True)
    try:
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            alive = subprocess.check_output(
                ["docker", "inspect", "--format", "{{.State.Running}}", name], text=True
            )
            if alive.strip() != "true":
                subprocess.run(["docker", "logs", "--tail", "15", name])
                raise Review("policy server failed before startup")
            if (
                subprocess.run(
                    [
                        "docker",
                        "exec",
                        name,
                        "curl",
                        "-sf",
                        "--max-time",
                        "5",
                        "http://127.0.0.1:8000/health",
                    ],
                    stdout=subprocess.DEVNULL,
                ).returncode
                == 0
            ):
                yield name
                return
            time.sleep(5)
        raise Review("policy server startup timeout")
    finally:
        cleanup(name)
