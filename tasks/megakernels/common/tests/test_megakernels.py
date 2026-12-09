"""The megakernel family: its dataset, builder, registries and generated task directories.

    uv run pytest tasks/megakernels/common/tests
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hls.recipes import catalog
from hls.spec.datasets import SOURCE_INDEX, Split
from hls.spec.workload import PREFILL_TOKENS_EXTRA
from tasks.megakernels.common.builder import MegakernelModel, MegakernelShape, megakernel_task
from tasks.megakernels.common.datasets import DecodeStrataDataset
from tasks.megakernels.common.models import MODELS, TASKS
from tasks.megakernels.common.shapes import SHAPES

ROOT = Path(__file__).resolve().parents[4]


def _dataset(**kw) -> DecodeStrataDataset:
    return DecodeStrataDataset(revision="r", tokenizer_id="t", tokenizer_revision="r", strata=(512, 4096, 16384), **kw)


def _rows(counts: dict[int, int]) -> list[dict]:
    rows = []
    for stratum, n in counts.items():
        for _ in range(n):
            rows.append({SOURCE_INDEX: len(rows), "text": f"doc {len(rows)}", "stratum": stratum,
                         "prompt_tokens": stratum + 1, "doc": 0, "offset": 0})
    return rows


def _mount(tmp_path: Path, rows: list[dict], split: str = "test") -> Path:
    (tmp_path / split).mkdir()
    (tmp_path / split / "rows.json").write_text(json.dumps(rows))
    return tmp_path


def test_one_lane_is_one_serial_session_balanced_across_strata(tmp_path: Path) -> None:
    mount = _mount(tmp_path, _rows({512: 5, 4096: 3, 16384: 4}))
    (item,) = list(_dataset().items_at(mount, Split.TEST))
    # Three per stratum (the smallest stratum's count), interleaved in strata order.
    assert len(item.turns) == 9 and item.metadata["per_stratum"] == 3
    assert [t.metadata["stratum"] for t in item.turns] == [512, 4096, 16384] * 3
    assert [t.request_id for t in item.turns] == [f"decode-test.{k}" for k in range(9)]
    first = item.turns[0]
    # The turn's own one-message conversation, sent alone under raw conditioning, and the
    # harness-counted prompt length a context-linear TTFT budget reads.
    assert first.metadata["messages"] == [{"role": "user", "content": first.contents[0].text}]
    assert first.metadata[PREFILL_TOKENS_EXTRA] == 513
    assert len(item.ground_truth_turns) == len(item.turns)


def test_lanes_split_the_balanced_rows_into_concurrent_sessions(tmp_path: Path) -> None:
    mount = _mount(tmp_path, _rows({512: 8, 4096: 8, 16384: 8}))
    items = list(_dataset(lanes=4).items_at(mount, Split.TEST))
    assert [i.request_id for i in items] == [f"decode-test-lane{j}" for j in range(4)]
    served = [t.metadata["row_id"] for i in items for t in i.turns]
    assert sorted(served, key=int) == [str(k) for k in range(24)]  # every row once
    assert all(len(i.turns) == 6 for i in items)
    # Lanes mix strata, so a batch is ragged.
    assert any(len({t.metadata["stratum"] for t in i.turns}) > 1 for i in items)
    # Lanes are rendering only: the provisioned corpus is the same.
    assert _dataset(lanes=4).corpus_id() == _dataset().corpus_id()


def test_split_missing_a_stratum_is_refused(tmp_path: Path) -> None:
    mount = _mount(tmp_path, _rows({512: 5, 4096: 3}))
    with pytest.raises(Exception, match="16384"):
        list(_dataset().items_at(mount, Split.TEST))


def test_corpus_id_names_everything_that_changes_the_rows() -> None:
    a = _dataset()
    assert a.corpus_id() != a.model_copy(update={"strata": (512, 4096)}).corpus_id()
    assert a.corpus_id() != a.model_copy(update={"tokenizer_revision": "s"}).corpus_id()
    assert a.corpus_id() != a.model_copy(update={"windows_per_doc": 2}).corpus_id()
    assert ("t", "r") in a.hub_revisions()


def test_generated_task_directories_match_the_registry() -> None:
    result = subprocess.run([sys.executable, "scripts/generate_megakernel_tasks.py", "--check"], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_catalog_finds_every_registered_task_by_its_nested_key() -> None:
    keys = {k for k in catalog.task_keys() if k.startswith("megakernels.")}
    assert keys == {f"megakernels.{m}.{s}" for m, s in TASKS}
    for key in keys:
        module = catalog.task_module(key)
        assert module == f"tasks.{key}.task" and catalog.catalog_task(module) == key


@pytest.mark.parametrize("model, shape", TASKS)
def test_every_task_module_builds(model: str, shape: str) -> None:
    m = importlib.import_module(f"tasks.megakernels.{model}.{shape}.task")
    assert m.TASK.contract.transport == "http-sse"
    (tenant,) = m.TASK.tenants
    assert tenant.data_source.dataset.lanes == SHAPES[shape].lanes
    assert m.TASK.hardware.accelerator.count == MODELS[model].gpu_count
    assert m.LAUNCH_BUDGET == SHAPES[shape].launch_budget
    # The brief names no GPU generation of its own: it reads the task's hardware.
    assert "B200" not in m.ARTIFACT.brief.template_str
    images = catalog.task_images(f"megakernels.{model}.{shape}")
    assert {d.name for d in images.decls} >= {"megakernels-baseline", "megakernels-reference"}


def _model(**overrides) -> MegakernelModel:
    base = dict(key="m", checkpoint="c", revision="0" * 40, arch="TX", brief="- m", stop_token_ids=(1,), context=32_768,
                strata=(512, 4096), tpot_ms=3, ttft_ms=40, ttft_ms_per_prefill_token=0.01, checkpoint_gib=2,
                weight_bytes_per_step=10**9, kv_bytes_per_token=10**5)
    return MegakernelModel(**{**base, **overrides})


def test_builder_refuses_budgets_that_reward_bursting() -> None:
    # 40 + 0.5 * 4160 ms of TTFT budget is more than 256 tokens at 3 ms each.
    with pytest.raises(ValueError, match="burst"):
        megakernel_task(_model(ttft_ms_per_prefill_token=0.5), MegakernelShape(key="s"))


def test_builder_refuses_strata_past_the_context() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        megakernel_task(_model(strata=(512, 32_700)), MegakernelShape(key="s"))


def test_brief_states_the_numbers_it_is_built_from() -> None:
    text = megakernel_task(_model(), MegakernelShape(key="s")).ARTIFACT.brief.template_str
    assert "512, 4,096" in text and "3 ms" in text and "per further decode step" in text
    assert "batch-1 decode" in text
    batched = megakernel_task(_model(), MegakernelShape(key="s", lanes=8, tpot_scale=1.5)).ARTIFACT.brief.template_str
    assert "fixed concurrency of 8" in batched and "/ 4 ms" in batched
    assert "@" not in text.replace("`@", "")
