"""The second-checkpoint serve configs (``spec.py``) and the HLS core they rest on: auxiliary
checkpoints on ``ModelSpec``, provisioned and mounted beside the weights."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from hls.core.model import AuxCheckpoint, ModelSpec
from hls.core.poly import dump_spec
from hls.provision.model import Provisioned, Resolved, WeightsRef, weights_key
from hls.provision.mounts import copied_entries, data_mounts
from tasks.megakernels.common import spec
from tasks.megakernels.common.manifest import bundles

SHA, DSHA = "1" * 40, "2" * 40


def _draft_bundles():
    return [(c, b) for c, b in bundles() if b.draft is not None and b.draft.checkpoint is not None]


# ---- HLS core ---------------------------------------------------------------------------------
def test_a_model_without_aux_checkpoints_dumps_and_fingerprints_as_before():
    m = ModelSpec(base_checkpoint="org/m", revision=SHA, arch="TX")
    assert "aux_checkpoints" not in dump_spec(m)
    assert m.fingerprint == f"org/m@{SHA}#TX?"
    assert "aux_checkpoints" not in m.prompt_fields()
    assert ModelSpec.model_validate(dump_spec(m)) == m


def test_an_aux_checkpoint_is_part_of_the_model_identity():
    aux = AuxCheckpoint(name="draft", repo="org/d", revision=DSHA)
    m = ModelSpec(base_checkpoint="org/m", revision=SHA, arch="TX", aux_checkpoints=(aux,))
    assert m.fingerprint == f"org/m@{SHA}#TX+draft=org/d@{DSHA}?"
    assert ModelSpec.model_validate(dump_spec(m)) == m
    assert m.prompt_fields()["aux_checkpoints"][0]["env"] == "HLS_DRAFT_WEIGHTS_DIR"
    with pytest.raises(ValueError):
        ModelSpec(base_checkpoint="org/m", revision=SHA, arch="TX", aux_checkpoints=(aux, aux))


def test_records_without_aux_dump_as_before():
    w = WeightsRef(repo="org/m", revision=SHA, key=weights_key("org/m", SHA), entry_sha256="a" * 64, disk_bytes=1)
    assert "aux" not in json.loads(Provisioned(weights=w, rows=None, tools=[]).model_dump_json())
    r = Resolved(weights={"repo": "org/m", "revision": SHA}, rows_key=None, tenants=[], tools=None)
    assert "aux" not in json.loads(r.model_dump_json())


def test_every_role_that_mounts_the_weights_mounts_the_aux_checkpoints(tmp_path: Path):
    w = WeightsRef(repo="org/m", revision=SHA, key=weights_key("org/m", SHA), entry_sha256="a" * 64, disk_bytes=10)
    d = WeightsRef(repo="org/d", revision=DSHA, key=weights_key("org/d", DSHA), entry_sha256="b" * 64,
                   disk_bytes=3)
    prov = Provisioned(weights=w, aux={"draft": d}, rows=None, tools=[])
    for role in ("artifact", "agent", "build", "driver", "reference", "oracle", "calibration"):
        declared = copied_entries((role,), prov)
        assert declared == {f"weights/{w.key}": 10, f"weights/{d.key}": 3}
        mounts, env = data_mounts(role, prov, lambda kind, key, sha: tmp_path / key, declared=declared)
        assert {(m.source.name, m.target) for m in mounts} == {(w.key, "/data/weights"), (d.key, "/data/aux/draft")}
        assert env["HLS_WEIGHTS_DIR"] == "/data/weights" and env["HLS_DRAFT_WEIGHTS_DIR"] == "/data/aux/draft"
    # Without the weights, no aux either.
    mounts, env = data_mounts("reference", prov, lambda *a: tmp_path, declared={}, weights=False)
    assert mounts == [] and "HLS_DRAFT_WEIGHTS_DIR" not in env


def test_the_resolve_role_resolves_aux_checkpoints():
    from hls.provision.role import Refused, resolve
    task = importlib.import_module("tasks.megakernels.qwen3_8b.bf16_draft06b_b1_s2k.task").TASK
    resolved = resolve(task)
    assert resolved.aux["draft"].repo == "Qwen/Qwen3-0.6B"
    assert resolved.aux["draft"].revision == "c1899de289a04d12100db370d81485cdf75e47ca"
    unpinned = AuxCheckpoint(name="draft", repo="Qwen/Qwen3-0.6B", revision="main")
    with pytest.raises(Refused):
        resolve(task.model_copy(update={"model": task.model.model_copy(update={"aux_checkpoints": (unpinned,)})}))


# ---- the bundles ------------------------------------------------------------------------------
def test_every_draft_and_lora_bundle_is_ready():
    pending = [b.key for _, b in _draft_bundles() if not b.status.ready]
    assert len(_draft_bundles()) == 37 and not pending


@pytest.mark.parametrize("key", sorted(b.key for _, b in _draft_bundles()))
def test_a_second_checkpoint_bundle_mounts_its_checkpoint_and_serves_it(key):
    task = importlib.import_module(f"tasks.{key}.task").TASK
    [aux] = task.model.aux_checkpoints
    cmd = task.baseline.serve_command
    verifier = task.tenants[0].verifiers[0]
    if aux.name == "adapter":
        assert cmd[cmd.index("--served-model-name") + 1] == spec.LORA_BASE_NAME
        assert cmd[cmd.index("--lora-modules") + 1] == "served-model=/data/aux/adapter"
        assert type(verifier.reference).__name__ == "HFAdapterReference"
    else:
        assert aux.name == "draft"
        config = json.loads(cmd[cmd.index("--speculative-config") + 1])
        assert config["model"] == "/data/aux/draft" and config["method"] in spec.SPEC_METHOD.values()
        assert type(verifier.reference).__name__ != "HFAdapterReference"
    assert task.contract.protocol.model == "served-model"


def test_a_bundle_without_a_second_checkpoint_keeps_its_model():
    for card, b in bundles():
        if b.status.ready and b.kind == "serve" and (b.draft is None or b.draft.checkpoint is None):
            task = importlib.import_module(f"tasks.{b.key}.task").TASK
            assert task.model.aux_checkpoints == ()
            assert "aux_checkpoints" not in dump_spec(task.model)
            break


def test_the_brief_names_the_mount_and_the_gate():
    from tasks.megakernels.common.assemble import build
    for card, b in _draft_bundles():
        text = build(card, b).BRIEF.template_str
        assert spec.aux_checkpoint(b).name in text and "/data/aux/" in text, b.key
        assert ("greedy tokens" in text) if b.draft.method != "lora" else ("adapter" in text)


# ---- the LoRA reference -----------------------------------------------------------------------
def test_apply_lora_adds_the_unmerged_float32_path(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.proj = torch.nn.Linear(8, 6, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.model.proj(x)

    torch.manual_seed(0)
    m = M()
    a, b = torch.randn(4, 8), torch.randn(6, 4)
    save_file({"base_model.model.model.proj.lora_A.weight": a, "base_model.model.model.proj.lora_B.weight": b},
              str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["proj"]}))
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    base = m(x)
    assert spec.apply_lora(m, tmp_path) == 1
    want = (base.float() + 2.0 * (x.float() @ a.T @ b.T)).to(torch.bfloat16)
    assert torch.equal(m(x), want)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "use_dora": True}))
    with pytest.raises(ValueError):
        spec.apply_lora(M(), tmp_path)
