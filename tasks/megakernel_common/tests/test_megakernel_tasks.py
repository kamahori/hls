"""The megakernel tasks' dataset, builder and modules. Run by path:

    uv run pytest tasks/megakernel_common/tests
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from hls.spec.datasets import SOURCE_INDEX, Split
from hls.spec.workload import PREFILL_TOKENS_EXTRA
from tasks.megakernel_common.builder import MegakernelConfig, megakernel_task
from tasks.megakernel_common.datasets import DecodeStrataDataset

TASK_MODULES = ["tasks.megakernel_qwen3_06b.task", "tasks.megakernel_qwen3_30b_a3b.task"]


def _dataset() -> DecodeStrataDataset:
    return DecodeStrataDataset(revision="r", tokenizer_id="t", tokenizer_revision="r", strata=(512, 4096, 16384))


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


def test_split_is_one_serial_session_balanced_across_strata(tmp_path: Path) -> None:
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


@pytest.mark.parametrize("module", TASK_MODULES)
def test_task_module_declares_a_megakernel_task(module: str) -> None:
    m = importlib.import_module(module)
    assert m.TASK.hardware.accelerator.kind == "B200"
    assert m.TASK.contract.transport == "http-sse"
    (tenant,) = m.TASK.tenants
    assert isinstance(tenant.data_source.dataset, DecodeStrataDataset)
    assert m.LAUNCH_BUDGET.per_token == 1.0
    assert m.TASK.baseline is not None and "--max-num-seqs" in m.TASK.baseline.serve_command
    assert "megakernel" in (m.ARTIFACT.brief.template_str or "")


def _config(**overrides) -> MegakernelConfig:
    base = dict(task_id="t", directory="megakernel_qwen3_06b", checkpoint="c", revision="r", arch="TX",
                model_brief="- m", eos_token_id=1, strata=(512, 4096), test_per_stratum=10, dev_per_stratum=2,
                tpot_ms=3.0, ttft_ms=40.0, ttft_ms_per_prefill_token=0.01, checkpoint_gib=2)
    return MegakernelConfig(**{**base, **overrides})


def test_builder_refuses_budgets_that_reward_bursting() -> None:
    # 40 + 0.5 * 4160 ms of TTFT budget is more than 256 tokens at 3 ms each.
    with pytest.raises(ValueError, match="burst"):
        megakernel_task(_config(ttft_ms_per_prefill_token=0.5))


def test_builder_refuses_strata_past_the_context() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        megakernel_task(_config(strata=(512, 32_700)))


def test_brief_states_the_numbers_it_is_built_from() -> None:
    text = megakernel_task(_config()).ARTIFACT.brief.template_str
    assert "512, 4,096" in text and "3 ms" in text and "per further decode step" in text
    assert "@" not in text.replace("`@", "")
