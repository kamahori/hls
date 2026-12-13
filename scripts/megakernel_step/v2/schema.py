"""Serializable design records. No default can grant eligibility."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Symbol = Annotated[str, Field(pattern=r"^\$(config|fixture|graph|layout)\.[a-z][a-z0-9_.]*$")]
Dim = PositiveInt | Symbol
Shape = Annotated[list[Dim | Literal["bf16", "f16", "f32", "i64", "i32", "bool", "u8"]], Field(min_length=2)]
TensorMap = dict[str, Shape]


def digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def symbols(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from symbols(item)
    elif isinstance(value, list):
        for item in value:
            yield from symbols(item)
    elif isinstance(value, str) and value.startswith("$"):
        yield value


class Artifact(Record):
    repo: str | None
    revision: str | None
    license: str | None
    gated: str | None

    @property
    def pinned(self):
        return bool(self.repo and re.fullmatch("[0-9a-f]{40}", self.revision or ""))


class Work(Record):
    batch: PositiveInt
    axes: dict[str, str | int | None]
    generator: str
    calls: PositiveInt
    context_capacity: Dim | None = None
    initial_lengths: list[int] | Symbol | None = None
    query_lengths: list[PositiveInt] | Symbol | None = None
    selection: str
    dev_sessions: Literal[1] = 1
    test_sessions: Literal[4] = 4
    reset: Literal["fresh_session"] = "fresh_session"
    probes: list[str]

    @model_validator(mode="after")
    def check_lengths(self):
        lengths, queries = self.initial_lengths, self.query_lengths
        if isinstance(lengths, list) and isinstance(queries, list):
            if len(lengths) != self.batch or len(queries) != self.batch or min(lengths) < 0:
                raise ValueError("invalid row lengths")
            if isinstance(self.context_capacity, int) and any(
                n + self.calls * q > self.context_capacity for n, q in zip(lengths, queries, strict=True)
            ):
                raise ValueError("context overflow")
        elif (lengths, queries) != (None, None) and not (
            isinstance(lengths, str)
            and (isinstance(queries, str) or (isinstance(queries, list) and len(queries) == self.batch))
        ):
            raise ValueError("inconsistent ragged workload")
        return self


class State(Record):
    group: str
    kind: Literal[
        "paged_kv",
        "window",
        "mla",
        "compressed",
        "linear",
        "ssm",
        "conv",
        "recurrent",
        "stream",
        "tracking",
        "predictor",
        "temporal",
        "memory",
    ]
    layers: list[int] | Symbol
    instances: Dim
    tensors: TensorMap
    read: str
    write: str
    update: Literal["append", "provisional", "replace", "shift"]
    page_size: Literal[16] | None = None
    pool_pages: Dim | None = None
    layout: Literal["NHD", "slot_major"] = "slot_major"
    key_transform: str | None = None
    window: Dim | None = None


class Precision(Record):
    weights: str
    activations: str
    cache: str
    graph: str
    rules: list[str]
    reference: Literal["fp32"] = "fp32"
    tf32: Literal[False] = False


class Accuracy(Record):
    policy: Literal["reference_relative.v1"] = "reference_relative.v1"
    gold: str
    standard: str
    rows: dict[str, Literal["exact", "last_axis", "token_head"]]
    bounds: Literal["required_per_output_and_bucket"] = "required_per_output_and_bucket"
    unchanged: Literal["bitwise"] = "bitwise"


class Hardware(Record):
    kind: str
    count: PositiveInt
    memory_gb: PositiveInt
    partition: Literal["single", "expert_parallel", "checkpoint_plan"]
    outputs: Literal["replicated"] = "replicated"


class Measurement(Record):
    cost: list[str]
    baseline: str
    score: Literal["sol"] = "sol"
    score_status: Literal["unranked"] = "unranked"
    max_launches_per_gpu: Literal[1] | None = 1
    warmup: Literal[5] = 5
    repeats: Literal[30] = 30
    timer: Literal["synchronized_wall"] = "synchronized_wall"
    workspace_cap_bytes: PositiveInt = 20 * 2**30
    audit: Literal["trusted_device_trace"] = "trusted_device_trace"


class Design(Record):
    version: Literal[2] = 2
    status: Literal["design"] = "design"
    model: str
    family: str
    sources: list[str]
    unit: str
    implementation: str
    slice: str
    checkpoint: Artifact
    auxiliary: Artifact | None
    method: str | None
    hardware: Hardware
    workload: Work
    precision: Precision
    weights: Literal["read_only_named_tensors_and_metadata"] = "read_only_named_tensors_and_metadata"
    inputs: TensorMap
    outputs: TensorMap
    state: list[State]
    accuracy: Accuracy
    measurement: Measurement
    agent: dict[str, str]
    requires: list[str]

    @property
    def key(self):
        return f"{self.sources[0].removeprefix('megakernels.')}.{self.unit}"

    @property
    def fingerprint(self):
        # A design identifier only. A resolved run also commits the actual artifacts.
        return digest(self.model_dump(exclude={"sources", "agent"}))

    @property
    def bindings(self):
        return sorted(set(symbols(self.model_dump())))

    @model_validator(mode="after")
    def invariants(self):
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError("invalid sources")
        if not self.inputs or not self.outputs or not self.requires or not self.measurement.cost:
            raise ValueError("incomplete contract")
        if self.inputs.keys() & self.outputs.keys():
            raise ValueError("input/output alias")
        if (self.hardware.count == 1) != (self.hardware.partition == "single"):
            raise ValueError("inconsistent rank layout")
        targets = dict(self.outputs)
        batch = self.workload.batch
        groups = set()
        for g in self.state:
            if g.group in groups or not g.tensors or g.read not in self.inputs or g.write not in self.inputs:
                raise ValueError("invalid state mapping")
            groups.add(g.group)
            if isinstance(g.layers, list) and g.layers != [0, g.instances]:
                raise ValueError("layer range mismatch")
            if (g.kind in {"paged_kv", "window", "mla", "compressed"}) != (g.layout == "NHD"):
                raise ValueError("state kind and layout disagree")
            if g.layout == "NHD":
                if not g.pool_pages or not g.page_size or g.update not in {"append", "provisional"}:
                    raise ValueError("incomplete paged state")
                table, slots = self.inputs[g.read], self.inputs[g.write]
                if (
                    table[:2] != ["i32", batch]
                    or len(table) != 3
                    or slots != ["i64", self.inputs["positions"][1]]
                ):
                    raise ValueError("bad page maps")
                if isinstance(table[2], int) and g.pool_pages != batch * table[2] + 2:
                    raise ValueError("missing guard pages")
                if (
                    isinstance(self.workload.context_capacity, int)
                    and table[2] != (self.workload.context_capacity + 15) // 16
                ):
                    raise ValueError("wrong table capacity")
                prefix = [g.pool_pages, g.page_size]
            else:
                if self.inputs[g.read] != ["i32", batch] or self.inputs[g.write] != ["i32", batch]:
                    raise ValueError("invalid slot map")
                prefix = [(2 * batch if g.read != g.write else batch) + 2]
            for name, shape in g.tensors.items():
                if shape[1 : 1 + len(prefix)] != prefix:
                    raise ValueError("pool shape mismatch")
                targets[f"{g.group}.{name}"] = shape
        if isinstance(self.workload.query_lengths, list) and self.inputs.get("positions") != [
            "i64",
            sum(self.workload.query_lengths),
        ]:
            raise ValueError("incorrect packed capacity")
        if targets.keys() != self.accuracy.rows.keys():
            raise ValueError("unchecked output or state")
        for name, shape in (self.inputs | targets).items():
            if not isinstance(shape[0], str) or any(
                isinstance(i, str) and not i.startswith("$") for i in shape[1:]
            ):
                raise ValueError(f"invalid dtype or dimensions for {name}")
            if name in targets and (self.accuracy.rows[name] == "exact") != (
                shape[0] in {"i64", "i32", "bool", "u8"}
            ):
                raise ValueError("wrong discrete policy")
        return self
