"""Miles --custom-rm-path hls_rm.score, loaded inside the offline training container."""

import asyncio
import json
from pathlib import Path
import time
import uuid

IPC = Path("/ipc")
SAMPLES = Path("/exp/samples.jsonl")


def normalize(raw):
    text = raw.split("<|im_end|>")[0].strip()
    if text.startswith("`") and not text.startswith("``"):
        text = text[1:].rstrip("`")
    return text


async def score(args, sample, **kwargs):
    path = IPC / uuid.uuid4().hex
    raw = sample.response or ""
    req = dict(task=sample.label, response=normalize(raw))
    tmp = path.with_suffix(".tmp-in")
    tmp.write_text(json.dumps(req))
    tmp.replace(path.with_suffix(".req"))
    reply = path.with_suffix(".reply")
    limit = time.monotonic() + 3000
    while not reply.is_file():
        if time.monotonic() > limit:
            raise TimeoutError("HLS grader timeout")
        await asyncio.sleep(0.2)
    result = json.loads(reply.read_text())
    reply.unlink()
    if result.get("error"):
        raise RuntimeError(result["error"])
    entry = (
        req
        | result
        | dict(
            raw=raw,
            phase=(sample.metadata or {}).get("phase", "train"),
            idx=sample.index,
            group=sample.group_index,
            ts=time.time(),
            n=sample.response_length,
        )
    )
    with SAMPLES.open("a") as stream:
        stream.write(json.dumps(entry) + "\n")
    return float(result["reward"])
