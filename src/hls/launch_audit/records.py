"""Reading the launch audit's files.

The injection library writes two files per CUDA process into ``$HLS_LAUNCH_AUDIT_DIR``:

- ``kernels-<pid>.bin``: fixed 32-byte little-endian records, one per kernel execution::

      u64 start_ns   CLOCK_MONOTONIC, when the kernel started on the GPU
      u64 end_ns     CLOCK_MONOTONIC, when it ended
      u32 device     CUDA device ordinal
      u32 kind       1 = kernel (host- or graph-launched), 2 = device-launched (CDP)
      u32 graph_id   the CUDA graph it ran in, 0 for none
      u32 pid        the process that ran it

- ``meta-<pid>.jsonl``: one JSON object per line. ``{"event": "init", ...}`` when the
  library loads, ``{"event": "dropped", "count": n}`` whenever CUPTI reports records it
  could not buffer, ``{"event": "overflow"}`` once the per-process record cap is reached,
  and ``{"event": "exit", ...}`` at a clean exit. A server killed at the end of a drive
  writes no exit line, so none is required; the library flushes its buffers every
  ``HLS_LAUNCH_AUDIT_FLUSH_MS`` (default 500 ms) so a killed process loses at most that
  much, which is after its last request has been answered.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: One record's layout, as ``hls_launch_audit.c`` writes it.
RECORD_DTYPE = np.dtype([("start_ns", "<u8"), ("end_ns", "<u8"), ("device", "<u4"),
                         ("kind", "<u4"), ("graph_id", "<u4"), ("pid", "<u4")])
assert RECORD_DTYPE.itemsize == 32

KIND_KERNEL = 1
KIND_CDP = 2


@dataclass
class AuditRecords:
    """Every kernel the audited processes ran, sorted by start, plus what their metadata says
    about the records' completeness."""

    records: np.ndarray
    #: The pids that loaded the library (an ``init`` line).
    processes: list[int] = field(default_factory=list)
    #: Records CUPTI dropped, summed over processes. Anything above zero means a count is low.
    dropped: int = 0
    #: Pids that reached the record cap, past which nothing is recorded.
    overflowed: list[int] = field(default_factory=list)
    #: Lines of a metadata file that did not parse, or a record file whose size is not a
    #: whole number of records: the files were truncated or written by something else.
    malformed: list[str] = field(default_factory=list)

    @property
    def starts(self) -> np.ndarray:
        return self.records["start_ns"]

    @property
    def ends(self) -> np.ndarray:
        return self.records["end_ns"]


def load_audit(directory: str | Path) -> AuditRecords:
    """The records and metadata the injection library wrote into *directory*."""
    directory = Path(directory)
    chunks: list[np.ndarray] = []
    malformed: list[str] = []
    for path in sorted(directory.glob("kernels-*.bin")):
        raw = path.read_bytes()
        whole = len(raw) - len(raw) % RECORD_DTYPE.itemsize
        if whole != len(raw):
            # A killed process can leave half a record at the end; the whole ones stand.
            malformed.append(f"{path.name}: {len(raw) - whole} trailing bytes")
        chunks.append(np.frombuffer(raw[:whole], dtype=RECORD_DTYPE))
    records = (np.concatenate(chunks) if chunks else np.empty(0, dtype=RECORD_DTYPE))
    records = np.sort(records, order="start_ns", kind="stable")

    processes: list[int] = []
    dropped = 0
    overflowed: list[int] = []
    for path in sorted(directory.glob("meta-*.jsonl")):
        for n, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                malformed.append(f"{path.name}:{n}")
                continue
            event = entry.get("event")
            if event == "init":
                processes.append(int(entry["pid"]))
            elif event == "dropped":
                dropped += int(entry.get("count", 0))
            elif event == "overflow":
                overflowed.append(int(entry["pid"]))
    return AuditRecords(records=records, processes=processes, dropped=dropped,
                        overflowed=overflowed, malformed=malformed)


__all__ = ["AuditRecords", "KIND_CDP", "KIND_KERNEL", "RECORD_DTYPE", "load_audit"]
