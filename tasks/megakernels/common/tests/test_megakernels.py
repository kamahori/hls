"""The megakernel family: its dataset, its bundles and blocks, and the generated task directories.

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
from tasks.megakernels.common import serve
from tasks.megakernels.common.assemble import KINDS, build
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.datasets import DecodeStrataDataset
from tasks.megakernels.common.manifest import (Blocks, Bundle, Checkpoint, Draft, FAMILY_DIR, ModelCard, Status,
                                               bundles)

ROOT = Path(__file__).resolve().parents[4]
BUNDLES = bundles()
READY = [(c, b) for c, b in BUNDLES if b.status.ready]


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


def test_generated_bundles_match_the_lineup() -> None:
    result = subprocess.run([sys.executable, "scripts/generate_megakernel_tasks.py", "--check"], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_catalog_sees_exactly_the_ready_bundles() -> None:
    keys = {k for k in catalog.task_keys() if k.startswith("megakernels.")}
    assert keys == {b.key for _, b in READY}
    for key in keys:
        module = catalog.task_module(key)
        assert module == f"tasks.{key}.task" and catalog.catalog_task(module) == key
    for _, b in BUNDLES:
        bundle_dir = FAMILY_DIR / b.model / b.config
        assert (bundle_dir / "task.py").is_file() == b.status.ready, b.key


def test_a_bundle_is_ready_exactly_when_its_blocks_exist() -> None:
    for card, b in BUNDLES:
        missing = BLOCKS.missing(b.blocks)
        assert all(w in b.status.waiting_for for w in missing), b.key
        if b.status.ready:
            assert not missing and b.kind in KINDS and not card.waiting_for, b.key


def test_every_checkpoint_records_its_gate() -> None:
    for card, b in BUNDLES:
        for ck in (card.checkpoint, b.weights, b.draft and b.draft.checkpoint):
            if ck is not None:
                assert ck.gated != "unknown" or ck.repo.startswith("github:"), ck.repo
                assert ck.revision or ck.source, ck.repo


@pytest.mark.parametrize("key", [b.key for _, b in READY])
def test_every_ready_task_module_builds(key: str) -> None:
    m = importlib.import_module(f"tasks.{key}.task")
    bundle = next(b for _, b in READY if b.key == key)
    (tenant,) = m.TASK.tenants
    assert m.TASK.id == bundle.task_id
    assert m.TASK.hardware.accelerator.count == bundle.hardware.count
    assert m.TASK.model.base_checkpoint == (bundle.weights or next(c for c, b in READY if b.key == key).checkpoint).repo
    # The brief names no GPU generation of its own: it reads the task's hardware.
    assert "B200" not in m.ARTIFACT.brief.template_str
    # Every file an image copies in exists, and the images resolve in HLS's catalog.
    images = catalog.task_images(key)
    if bundle.kind == "serve":
        assert m.TASK.contract.transport == "http-sse"
        assert tenant.data_source.dataset.lanes == bundle.axes["batch"]
        names = {d.name for d in images.decls}
        expected = {"megakernels_tf_5_13": {"megakernels-baseline", "megakernels-reference"},
                    "megakernels_quant": {"megakernels-baseline", "megakernels-next-reference"},
                    "megakernels_next": {"megakernels-next-baseline", "megakernels-next-reference"},
                    "megakernels_hf": {"megakernels-hf-baseline", "megakernels-next-reference"},
                    "megakernels_denoising": {"megakernels-denoising-baseline", "megakernels-next-reference"}}
        assert names >= expected[bundle.blocks.images]
    elif bundle.kind == "step":
        # The harness's step host serves the submission's step.py; tested in test_step.py.
        assert m.TASK.contract.path == "/v1/step" and m.LAUNCH_BUDGET.per_request == 1
        assert m.ARTIFACT.producer.fixed_files == m.TASK.contract.fixed_files()
        assert {d.name for d in images.decls} >= {"megakernels-step", "megakernels-step-baseline",
                                                  "megakernels-reference"}
    elif bundle.blocks.contract == "tensor_step":
        # A tensor-step call carries its whole batch: one lane, one call at a time.
        assert m.TASK.contract.path == "/v1/tensor_step" and m.LAUNCH_BUDGET.per_request == 1
        assert {d.name for d in images.decls} >= {"megakernels-media-reference"}
    elif bundle.kind in ("tts", "duplex"):
        # Their own images (tasks/megakernels/common/{tts,duplex}.py); tested in test_tts.py.
        assert m.TASK.contract.transport == ("http-sse" if bundle.kind == "tts" else "websocket")
        assert tenant.data_source.dataset.lanes == bundle.axes.get("b", bundle.axes.get("st", bundle.axes.get("conv", 1)))
        assert images.decls
    else:
        assert m.TASK.contract.transport == "http"
        assert tenant.data_source.dataset.lanes == bundle.axes.get("b", bundle.axes.get("st", 1))
        if bundle.blocks.images == "media":
            assert {d.name for d in images.decls} >= {"megakernels-media-baseline", "megakernels-media-reference"}
        else:  # the kind's own images (asr_toolkit, chat_remote, embed)
            assert {m.IMAGES.baseline.image.name, m.IMAGES.reference.name} <= {d.name for d in images.decls}
        assert "@" not in m.ARTIFACT.brief.template_str.replace("@ ", "")


def _card(**overrides) -> ModelCard:
    base = dict(key="m", domain="llm", vendor="v", family="dense", note="n", tier="m", arch="TX",
                checkpoint=Checkpoint(repo="o/m", revision="0" * 40, gated="none", bytes=2 * 2**30),
                brief="- m", stop_token_ids=(1,), context=40_960, weight_bytes_per_step=10**9,
                kv_bytes_per_token=10**5, active_params=10**9, facts={"precision": "bf16"})
    return ModelCard(**{**base, **overrides})


def _bundle(batch: int = 1, band: str = "s2k", **overrides) -> Bundle:
    base = dict(key=f"megakernels.m.bf16_b{batch}_{band}", task_id="megakernel-m", model="m",
                config=f"bf16_b{batch}_{band}", kind="serve", axes={"batch": batch, "band": band},
                blocks=Blocks(contract="openai_completions", dataset="pg19_decode_band", verifiers=("token_faithfulness",),
                              scorer="slo_latency", baseline="vllm", images="megakernels_tf_5_13"),
                status=Status(ready=True))
    return Bundle(**{**base, **overrides})


def test_long_bands_are_lowered_to_fit_the_context() -> None:
    assert serve.strata(_card(), "s32k") == (16384, 24576, 32768)
    assert max(serve.strata(_card(context=32_768), "s32k")) == 32_768 - 320 - 192
    with pytest.raises(ValueError, match="no room"):
        serve.strata(_card(context=4096), "s32k")


def test_plan_refuses_budgets_that_reward_bursting() -> None:
    p = serve.plan(_card(), _bundle())
    with pytest.raises(ValueError, match="burst"):
        serve.check(_card(), p.__class__(**{**p.__dict__, "ttft_ms_per_prefill_token": 0.5}))


def test_a_pending_bundle_does_not_build() -> None:
    pending = _bundle(status=Status(ready=False, waiting_for=("contract tensor_step: missing",)))
    with pytest.raises(ValueError, match="pending"):
        build(_card(), pending)


def test_brief_states_the_numbers_it_is_built_from() -> None:
    text = build(_card(), _bundle()).ARTIFACT.brief.template_str
    p = serve.plan(_card(), _bundle())
    assert "256, 512, 1,024, 2,048" in text and f"{p.tpot_ms:g} ms" in text and "per further decode step" in text
    assert "batch-1 decode" in text and "Speculation" not in text
    assert "@" not in text.replace("`@", "")
    batched = build(_card(), _bundle(batch=8)).ARTIFACT.brief.template_str
    assert "fixed concurrency of 8" in batched
    mtp = _bundle(draft=Draft(method="mtp"), blocks=_bundle().blocks.model_copy(update={"baseline": "vllm_mtp"}))
    built = build(_card(), mtp)
    assert "multi-token-prediction head" in built.ARTIFACT.brief.template_str
    assert any('"method":"mtp"' in a for a in built.TASK.baseline.serve_command)


def test_a_weights_variant_is_the_served_checkpoint() -> None:
    variant = Checkpoint(repo="o/m-fp8", revision="1" * 40, gated="none", bytes=2**30)
    built = build(_card(), _bundle(weights=variant, weights_label="fp8"))
    assert built.TASK.model.base_checkpoint == "o/m-fp8" and built.TASK.model.revision == "1" * 40
    assert "fp8 variant" in built.ARTIFACT.brief.template_str
    assert built.PLAN.tpot_ms <= serve.plan(_card(), _bundle()).tpot_ms


def test_a_prefill_config_is_scored_on_ttft() -> None:
    bundle = _bundle(band="s8k", axes={"batch": 1, "band": "s8k", "mode": "prefill"}, config="bf16_prefill_b1_s8k",
                     key="megakernels.m.bf16_prefill_b1_s8k")
    built = build(_card(), bundle)
    p = built.PLAN
    assert p.mode == "prefill" and p.output_cap == serve.PREFILL_OUTPUT_CAP and p.strata == (2048, 4096, 8192)
    # The TPOT budget is wide enough that the few decode steps never decide r, and bursting still never pays.
    worst_ttft = p.ttft_ms + p.ttft_ms_per_prefill_token * (max(p.strata) + 64)
    assert p.output_cap * p.tpot_ms >= worst_ttft
    (tenant,) = built.TASK.tenants
    assert tenant.workload.output_length_cap.cap_tokens == serve.PREFILL_OUTPUT_CAP
    text = built.ARTIFACT.brief.template_str
    assert "The workload is prefill" in text and "@" not in text.replace("`@", "")


def test_every_serve_model_has_a_compute_bound_prefill_config() -> None:
    served = {c.key for c, b in BUNDLES if b.kind == "serve"}
    prefill = {c.key for c, b in BUNDLES if b.kind == "serve" and b.axes.get("mode") == "prefill"}
    short_only = {c.key for c, b in BUNDLES if c.family in ("diffusion-lm", "enc-dec")}
    assert served - short_only == prefill


# ---------------------------------------------------------------------------------------------
# media kinds
# ---------------------------------------------------------------------------------------------
def test_media_kinds_have_task_modules() -> None:
    kinds = {b.kind for _, b in READY}
    assert {"serve", "asr", "chat"} <= kinds


def test_clip_lengths_parse() -> None:
    from tasks.megakernels.common.asr import clip_seconds
    assert [clip_seconds(x) for x in ("2s", "30s", "120s", "10min")] == [2, 30, 120, 600]
    with pytest.raises(ValueError):
        clip_seconds("30")


def test_chat_inputs_follow_the_axes() -> None:
    from tasks.megakernels.common.chat import input_of
    assert input_of({"img": 448, "b": 1}) == ("photo", 1, 0.0)
    assert input_of({"img": 1344, "b": 8}) == ("document", 1, 0.0)
    assert input_of({"imgs": 4, "b": 1}) == ("photo", 4, 0.0)
    assert input_of({"inp": "speech60s", "b": 4}) == ("speech", 0, 60.0)
    with pytest.raises(ValueError):
        input_of({"inp": "hologram"})


def test_asr_baseline_follows_what_vllm_serves() -> None:
    by_model = {c.key: b.blocks.baseline for c, b in READY if b.kind == "asr"}
    assert by_model["whisper_v3_turbo"] == "vllm_asr" and by_model["parakeet_tdt_06b"] == "hf_asr"


def test_audio_lanes_keep_every_row_and_its_transcript(tmp_path: Path) -> None:
    from tasks.megakernels.common.datasets import AudioClipDataset
    rows = [{SOURCE_INDEX: i, "audio_b64": "", "sample_rate": 16000, "text": f"t{i}", "seconds": 1.0,
             "utterances": 1} for i in range(10)]
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "rows.json").write_text(json.dumps(rows))
    items = list(AudioClipDataset(clip_sec=5, lanes=3, instruction="say it").items_at(tmp_path, Split.TEST))
    assert len(items) == 3 and sum(len(i.turns) for i in items) == 10
    texts = sorted(t for i in items for t in i.ground_truth_turns)
    assert texts == sorted(f"t{i}" for i in range(10))
    turn = items[0].turns[0]
    assert turn.metadata["input_modality"] == "audio" and turn.contents[-1].text == "say it"


def test_image_requests_ask_about_the_first_of_several_images(tmp_path: Path) -> None:
    from tasks.megakernels.common.datasets import ImageQADataset
    rows = [{SOURCE_INDEX: i, "images_b64": ["aa", "bb"], "mime_types": ["image/png"] * 2, "question": "q?",
             "answer": "a"} for i in range(4)]
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "rows.json").write_text(json.dumps(rows))
    ds = ImageQADataset(path="p", revision="r", source_split="s", images=2)
    (item,) = list(ds.items_at(tmp_path, Split.TEST))
    turn = item.turns[0]
    assert [p.modality for p in turn.contents] == ["image", "image", "text"]
    assert turn.contents[-1].text.startswith("The question is about the first image.")


def test_the_generator_keeps_the_shared_directories() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_megakernel_tasks as g
    assert {"common", "locks", "servers"} <= g.NOT_MODELS
    assert (FAMILY_DIR / "servers" / "asr_hf.py").is_file()
