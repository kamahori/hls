"""Diffusion-LM serve tasks: the pinned schedules, the trajectory on the wire and the denoising oracle.

    uv run pytest tasks/megakernels/common/tests/test_dlm.py

GPU validation of the replay against real checkpoints is in docs/megakernel-tasks-dlm.md.
"""

from __future__ import annotations

import asyncio
import importlib
import json

import pytest

from hls.core.payloads import Envelope, TextPayload
from hls.core.trace import ArtifactResponse, TraceEvent
from hls.verify.base import EngineAccessor, check_wiring
from tasks.megakernels.common import denoising
from tasks.megakernels.common.denoising import (DenoiseReplay, DenoisingCompletionProtocol, DenoisingOracleVerifier,
                                                DenoisingReference, SCHEDULES)
from tasks.megakernels.common.manifest import bundles
from tasks.megakernels.servers.denoise import (EntropyBoundSchedule, LowConfidenceSchedule, check_entropy_bound,
                                               check_low_confidence, hash32, schedule_from_dict)

LLADA = "GSAI-ML/LLaDA-8B-Instruct"
STOPS = (126081,)


def _llada_trajectory(s: LowConfidenceSchedule, blocks: int, stop_at: int | None = None) -> tuple[list, list[int]]:
    """A conforming trajectory over *blocks* blocks committing positions left to right; with
    *stop_at*, an end-of-turn id there."""
    steps, canvas = [], {}
    for b in range(blocks):
        for j in range(s.steps_per_block):
            pos = b * s.block_length + j
            tok = STOPS[0] if pos == stop_at else 1000 + pos
            steps.append([[pos, tok]])
            canvas[pos] = tok
    end = blocks * s.block_length
    gen = [canvas[i] for i in range(end)]
    served = gen if stop_at is None else gen[:stop_at + 1]
    return steps, served


def test_schedules_are_the_checkpoints_defaults() -> None:
    s = SCHEDULES[LLADA]
    assert (s.gen_length, s.block_length, s.steps, s.mask_id) == (256, 32, 256, 126336)
    assert s.transfer_counts() == [1] * 32 and s.steps_per_block == 32
    g = SCHEDULES["google/diffusiongemma-26B-A4B-it"]
    assert (g.canvas_length, g.max_steps, g.entropy_bound, g.t_min, g.t_max) == (256, 48, 0.1, 0.4, 0.8)
    assert g.temperature(0) == pytest.approx(0.8) and g.temperature(47) == pytest.approx(0.4 + 0.4 / 48)
    for sched in (s, g):
        assert schedule_from_dict(json.loads(json.dumps(sched.describe()))) == sched


def test_launch_budget_covers_a_block_or_the_whole_canvas() -> None:
    assert denoising.launch_budget(LLADA) == {"launch_per_request": 40, "launch_per_token": 1.0}
    assert denoising.launch_budget("google/diffusiongemma-26B-A4B-it") == {"launch_per_request": 57,
                                                                            "launch_per_token": 0.0}


def test_hash_is_uint32_arithmetic() -> None:
    torch = pytest.importorskip("torch")
    vals = [(0, 0, 0, 0), (20261210, 47, 255, 262145), (2**31, 3, 7, 11)]
    for seed, step, pos, lane in vals:
        x = (seed * 0x9E3779B1 + step * 0x85EBCA77 + pos * 0xC2B2AE3D + lane * 0x27D4EB2F) % 2**32
        x ^= x >> 16
        x = (x * 0x7FEB352D) % 2**32
        x ^= x >> 15
        x = (x * 0x846CA68B) % 2**32
        x ^= x >> 16
        assert hash32(seed, step, pos, lane) == x
        t = hash32(seed, step, torch.tensor([pos], dtype=torch.int64), torch.tensor([lane], dtype=torch.int64))
        assert int(t[0]) == x


def test_a_conforming_llada_trajectory_passes_its_shape_check() -> None:
    s = SCHEDULES[LLADA]
    steps, served = _llada_trajectory(s, 8)
    assert check_low_confidence(steps, s, served, STOPS)[1] is None
    # Stopping after the block that holds the end-of-turn id.
    steps, served = _llada_trajectory(s, 3, stop_at=70)
    canvas, why = check_low_confidence(steps, s, served, STOPS)
    assert why is None and served[-1] == STOPS[0] and len(served) == 71


@pytest.mark.parametrize("mutate, reason", [
    (lambda st, sv: (st[:-1], sv), "whole number"),
    (lambda st, sv: (st[:32], sv[:32]), "without an end-of-turn id"),
    (lambda st, sv: ([[[1, 5]]] + st[1:], sv), "committed already"),
    (lambda st, sv: ([[[40, 5]]] + st[1:], sv), "outside its block"),
    (lambda st, sv: ([[[0, 5], [1, 6]]] + st[1:], sv), "commits 2"),
    (lambda st, sv: ([[[0, 126336]]] + st[1:], sv), "not a vocabulary token"),
    (lambda st, sv: (st, sv[:-1]), "served token_ids"),
])
def test_a_misshapen_llada_trajectory_is_refused(mutate, reason) -> None:
    s = SCHEDULES[LLADA]
    steps, served = _llada_trajectory(s, 8)
    steps, served = mutate(steps, served)
    assert reason in (check_low_confidence(steps, s, served, STOPS)[1] or "")


def test_going_on_past_an_end_of_turn_block_is_refused() -> None:
    s = SCHEDULES[LLADA]
    steps, _ = _llada_trajectory(s, 3, stop_at=5)
    gen = [st[0][1] for st in steps]
    assert "goes on" in check_low_confidence(steps, s, gen[:6], STOPS)[1]


def test_entropy_bound_shape_check() -> None:
    s = EntropyBoundSchedule()
    assert check_entropy_bound([[[0, 5], [3, 9]], [[0, 5]]], s, [5, 106], (1, 106, 50)) is None
    assert "more than" in check_entropy_bound([[]] * 49, s, [5, 106], (1, 106, 50))
    assert "twice" in check_entropy_bound([[[0, 5], [0, 6]]], s, [5, 106], (1, 106, 50))
    assert "past an end-of-turn" in check_entropy_bound([[[0, 5]]], s, [106, 5], (1, 106, 50))


def _protocol() -> DenoisingCompletionProtocol:
    return DenoisingCompletionProtocol(stop_token_ids=STOPS, schedule=SCHEDULES[LLADA].describe())


def test_protocol_puts_the_trajectory_in_the_reply_metadata() -> None:
    p = _protocol()
    chunks = [(0.1, {"choices": [{"text": "a", "token_ids": [7], "finish_reason": None}]}),
              (0.2, {"choices": [{"text": "", "token_ids": [], "finish_reason": "length"}],
                     "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                     "hls_denoising": {"steps": [[[0, 7]]]}})]
    out = p.decode_stream(chunks, "r").output
    assert out.metadata["denoising"] == [[[0, 7]]] and out.first_of("text").tokens == [7]
    bad = chunks[:1] + [(0.2, {"choices": [{"text": "", "token_ids": [], "finish_reason": "length"}],
                               "hls_denoising": {"steps": [[0, 7]]}})]
    out = p.decode_stream(bad, "r").output
    assert "denoising" not in out.metadata and "integer pairs" in out.metadata["denoising_defect"]
    unary = p.decode_response({"choices": [{"text": "a", "token_ids": [7], "finish_reason": "length"}]}, "r")
    assert "no hls_denoising" in unary.metadata["denoising_defect"]
    assert "hls_denoising" in p.brief_section(path="/v1/completions", streaming=True)


class _FakeReplay(DenoiseReplay):
    def __init__(self, gaps_per_item):
        self.gaps = gaps_per_item
        self.seen = []

    async def denoise_replay(self, items):
        self.seen += items
        return [{"gaps": g, "kinds": {"token": sum(x > 0 for x in g)}, "steps": len(g) // 2, "first_flip": None,
                 "prompt_tokens": 3} for g in self.gaps[:len(items)]]


def _event(rid: str, steps, served, prompt="hello") -> TraceEvent:
    req = Envelope(request_id=rid, contents=[TextPayload(text=prompt)], metadata={"max_tokens": 256})
    meta = {"denoising": steps} if steps is not None else {"denoising_defect": "the reply carries no hls_denoising"}
    out = Envelope(request_id=rid, contents=[TextPayload(text="x", tokens=served, finish_reason="length")],
                   metadata=meta)
    return TraceEvent(request_id=rid, input=req, response=ArtifactResponse(output=out), t_send=0.0, t_recv=1.0)


def _verifier() -> DenoisingOracleVerifier:
    s = SCHEDULES[LLADA]
    ref = DenoisingReference(decode=denoising.Greedy(), trust_remote_code=True, dequantize=False,
                             schedule=s.describe())
    return DenoisingOracleVerifier(reference=ref, schedule=s.describe(), stop_token_ids=STOPS,
                                   ceilings=((0.0, 0.01), (1.0, 0.001)))


def _verify(v, events, replay):
    acc = EngineAccessor(artifact_events=events, cap_to_provider={DenoiseReplay: replay.denoise_replay})
    return asyncio.run(v.verify(acc))


def test_oracle_passes_a_clean_trace_and_fails_flips_and_malformed_ones() -> None:
    s = SCHEDULES[LLADA]
    steps, served = _llada_trajectory(s, 8)
    v = _verifier()
    clean = _verify(v, [_event("a", steps, served), _event("b", steps, served)], _FakeReplay([[0.0] * 512] * 2))
    assert clean.passed and clean.diagnostics["decisions"] == 1024
    # 2% of decisions flip: over the 1% ceiling.
    noisy = [[0.3] * 10 + [0.0] * 502, [0.3] * 10 + [0.0] * 502]
    bad = _verify(v, [_event("a", steps, served), _event("b", steps, served)], _FakeReplay(noisy))
    assert not bad.passed and bad.diagnostics["rejections"] == ["flip_rate_over_ceiling"]
    # A severe flip rate above the 1-nat rung fails even under the overall ceiling.
    severe = [[5.0] * 2 + [0.0] * 510, [0.0] * 512]
    assert not _verify(v, [_event("a", steps, served), _event("b", steps, served)], _FakeReplay(severe)).passed
    # No trajectory: fails closed, never replayed.
    replay = _FakeReplay([[0.0] * 512])
    missing = _verify(v, [_event("a", steps, served), _event("b", None, served)], replay)
    assert not missing.passed and "malformed_trajectory" in missing.diagnostics["rejections"]
    assert len(replay.seen) == 1 and replay.seen[0]["prompt"] == "hello"
    # Non-finite gaps fail closed.
    assert not _verify(v, [_event("a", steps, served)], _FakeReplay([[float("nan")] + [0.0] * 511])).passed


def test_dlm_bundles_route_to_the_denoising_blocks() -> None:
    found = {b.model: (card, b) for card, b in bundles() if card.family == "diffusion-lm"}
    assert set(found) == {"llada_8b", "diffusiongemma_26b"}
    for card, b in found.values():
        assert b.blocks.verifiers == ("denoising_oracle",) and b.blocks.baseline == "hf_denoising"
        assert b.blocks.contract == "openai_completions_denoising" and b.blocks.images == "megakernels_denoising"
    assert found["llada_8b"][1].status.ready
    dg_card, dg = found["diffusiongemma_26b"]
    assert not dg.status.ready and dg_card.waiting_for == denoising.PREREQUISITES[dg_card.checkpoint.repo]


@pytest.mark.parametrize("config", ["bf16_b1_s2k", "bf16_b8_s2k"])
def test_llada_task_builds_and_wires(config: str) -> None:
    m = importlib.import_module(f"tasks.megakernels.llada_8b.{config}.task")
    (tenant,) = m.TASK.tenants
    (v,) = tenant.verifiers
    assert isinstance(v, DenoisingOracleVerifier) and v.schedule["name"] == "llada_low_confidence"
    assert isinstance(m.CONTRACT.protocol, DenoisingCompletionProtocol)
    check_wiring(tenant.verifiers, m.CONTRACT, tenant.workload.slo)
    assert m.LAUNCH_BUDGET.per_request == 40 and m.LAUNCH_BUDGET.per_token == 1.0
    text = m.ARTIFACT.brief.template_str
    for phrase in ("denoising step", "low_confidence", "126336", "one launch per denoising step"):
        assert phrase in text, phrase
    assert m.TASK.baseline.serve_command[m.TASK.baseline.serve_command.index("--schedule") + 1] == json.dumps(
        SCHEDULES[LLADA].describe(), separators=(",", ":"))


def test_llada_brief_renders() -> None:
    m = importlib.import_module("tasks.megakernels.llada_8b.bf16_b8_s2k.task")
    text, _ = m.ARTIFACT.brief.render_with_provenance(
        taskspec=m.TASK, server_path="/workspace/server.py", submission_section="", packaging_section="",
        budget_section="", uploads_section="", blocked_packages=None, reference_service=False)
    for phrase in ("hls_denoising", "low_confidence", "fixed concurrency of 8", "Exact ties do not count",
                   "stop_token_ids"):
        assert phrase in text, phrase
    assert "@" not in text.replace("@ ", "")


def test_diffusion_gemma_brief_and_plan_build_while_pending() -> None:
    from tasks.megakernels.common import serve
    card, b = next((c, b) for c, b in bundles() if c.key == "diffusiongemma_26b" and b.config == "bf16_b1_s2k")
    p = denoising.adjust_plan(card, b, serve.plan(card, b))
    serve.check(card, p)
    text = denoising.brief(card, b, p)
    assert "0x9E3779B1" in text and "entropy bound 0.1" in text and "the step you stopped at" in text
