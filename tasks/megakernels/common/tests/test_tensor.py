"""The tensor-step contract (``hls.tensor``) and the kinds built on it (codec, layer)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from hls.core.capabilities import Generate
from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import Envelope, TensorsPayload
from hls.core.trace import ArtifactResponse, Trace, TraceEvent
from hls.spec.datasets import SOURCE_INDEX, Split
from hls.tensor import CallLatencySLO, TensorDecl, TensorStepProtocol, TensorToleranceVerifier, Tolerance
from hls.tensor.codec import decode, encode, from_float32_to_bf16_bits, to_float
from hls.tensor.compare import calibrate, compare
from hls.verify.base import EngineAccessor, check_wiring
from tasks.megakernels.common import codec, layer
from tasks.megakernels.common import tensor_step as ts
from tasks.megakernels.common.assemble import build
from tasks.megakernels.common.manifest import FAMILY_DIR, bundles, read_bundle, read_card

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------------------------- codec
def test_bfloat16_and_float8_travel_as_their_bits() -> None:
    x = RNG.standard_normal((3, 5)).astype(np.float32)
    t = encode(from_float32_to_bf16_bits(x), "bfloat16")
    assert t.dtype == "bfloat16" and t.shape == [3, 5]
    assert np.max(np.abs(to_float(t) - x) / np.abs(x)) < 2**-8
    f8 = encode(np.array([0x38, 0xB8, 0x00, 0x7E], dtype=np.uint8), "float8_e4m3fn")
    assert list(to_float(f8)) == [1.0, -1.0, 0.0, 448.0]
    ints = encode(np.arange(6, dtype=np.int64).reshape(2, 3))
    assert ints.dtype == "int64" and decode(ints).tolist() == [[0, 1, 2], [3, 4, 5]]


# ---------------------------------------------------------------------------------------------- compare
def test_calibrated_tolerance_passes_noise_and_rejects_real_deviation() -> None:
    ref = [RNG.standard_normal((16, 64)).astype(np.float32) for _ in range(4)]
    other = [r + 1e-3 * RNG.standard_normal(r.shape).astype(np.float32) for r in ref]
    tol, obs = calibrate([(encode(o), encode(r)) for o, r in zip(other, ref)])
    assert obs["n"] == 4 and tol.rel_l2 == pytest.approx(4 * obs["rel_l2_max"])
    fresh = ref[0] + 1e-3 * RNG.standard_normal(ref[0].shape).astype(np.float32)
    assert compare(encode(fresh), encode(ref[0]), tol)["passed"]
    assert not compare(encode(ref[0] * 1.05), encode(ref[0]), tol)["passed"]
    one_row = ref[0].copy()
    one_row[3] = 0.0                                   # one token skipped: the row test catches it
    d = compare(encode(one_row), encode(ref[0]), tol)
    assert not d["passed"] and "rows" in d["reason"]
    nan = ref[0].copy()
    nan[0, 0] = np.nan
    assert "non-finite" in compare(encode(nan), encode(ref[0]), tol)["reason"]
    assert "shape" in compare(encode(ref[0][:8]), encode(ref[0]), tol)["reason"]


def test_integer_outputs_are_held_to_a_mismatch_rate() -> None:
    codes = RNG.integers(0, 1024, (2, 8, 100))
    flipped = codes.copy()
    flipped[0, 7, :3] += 1
    tol, obs = calibrate([(encode(flipped), encode(codes))])
    assert obs["mismatch_max"] == pytest.approx(3 / codes.size)
    assert compare(encode(flipped), encode(codes), tol)["passed"]
    worse = codes.copy()
    worse[:, :, :50] = 0
    assert not compare(encode(worse), encode(codes), tol)["passed"]
    assert not compare(encode(flipped), encode(codes), Tolerance())["passed"]   # no slack: exact


# ---------------------------------------------------------------------------------------------- wire
PROTO = TensorStepProtocol(inputs=(TensorDecl(name="x", dtype="float32", shape=("T", 4)),),
                           outputs=(TensorDecl(name="y", dtype="float32", shape=("T", 4)),))


def _req(session: str, step: int, x: np.ndarray, op: str = "forward") -> Envelope:
    return Envelope(request_id=f"{session}.{step}", contents=[TensorsPayload(tensors={"x": encode(x)})],
                    metadata={"session": session, "step": step, "op": op, "turn_index": step})


def test_protocol_round_trip_and_reply_checks() -> None:
    x = RNG.standard_normal((2, 4)).astype(np.float32)
    body = PROTO.encode_request(_req("s", 0, x))
    assert body["session"] == "s" and body["reset"] is True and body["inputs"]["x"]["shape"] == [2, 4]
    assert not PROTO.encode_request(_req("s", 3, x))["reset"]
    out = PROTO.decode_response({"outputs": {"y": encode(x).model_dump()}}, "r")
    assert isinstance(out.contents[0], TensorsPayload)
    with pytest.raises(ArtifactProtocolError, match="missing output"):
        PROTO.decode_response({"outputs": {}}, "r")
    with pytest.raises(ArtifactProtocolError, match="declared float32"):
        PROTO.decode_response({"outputs": {"y": encode(x.astype(np.float64)).model_dump()}}, "r")
    bad = encode(x).model_dump()
    bad["shape"] = [3, 4]
    with pytest.raises(ArtifactProtocolError, match="bytes of data"):
        PROTO.decode_response({"outputs": {"y": bad}}, "r")
    assert PROTO.probe_request()["op"] == "probe"
    assert "`x`: float32 [T, 4]" in PROTO.brief_section(path="/v1/tensor_step")


# ---------------------------------------------------------------------------------------------- slo
def _event(session: str, k: int, op: str, latency: float, ok: bool = True) -> TraceEvent:
    env = Envelope(request_id=f"{session}.{k}", metadata={"op": op})
    out = Envelope(request_id=f"{session}.{k}", contents=[TensorsPayload()])
    return TraceEvent(request_id=f"{session}.{k}", session_id=session, turn_index=k, input=env,
                      response=ArtifactResponse(output=out) if ok else None, error=None if ok else "boom",
                      t_send=float(k), t_recv=float(k) + latency if ok else None)


def test_call_latency_prices_each_call_against_its_op_and_folds_setup_calls() -> None:
    slo = CallLatencySLO(target_ms=10.0, op_targets_ms={"prefill": 100.0, "decode": 2.0}, unscored_ops=frozenset({"setup"}))
    trace = Trace(events=[_event("a", 0, "setup", 5.0), _event("a", 1, "decode", 0.001), _event("a", 2, "prefill", 0.05)])
    units = slo.units(trace)
    assert [len(v) for v in units.values()] == [2, 1]
    res = slo.apply(trace, None)  # type: ignore[arg-type]
    assert res.per_event_ratio == {"a.1": pytest.approx(0.5), "a.2": pytest.approx(0.5)}
    failed = slo.apply(Trace(events=[_event("b", 0, "setup", 1.0, ok=False), _event("b", 1, "decode", 0.001)]), None)  # type: ignore[arg-type]
    assert failed.per_event_ratio == {}


# ---------------------------------------------------------------------------------------------- verifier
class _Ref:
    """A stand-in oracle: y = 2x, per call."""

    async def __call__(self, prompts):
        return [Envelope(request_id=p.request_id, contents=[TensorsPayload(tensors={
            "y": encode(2 * decode(p.first_of("tensors").tensors["x"]))})]) for p in prompts]


def test_tolerance_verifier_compares_every_answered_call() -> None:
    xs = [RNG.standard_normal((4, 4)).astype(np.float32) for _ in range(3)]
    events = []
    for k, x in enumerate(xs):
        y = 2 * x if k != 1 else 2.2 * x
        out = Envelope(request_id=f"s.{k}", contents=[TensorsPayload(tensors={"y": encode(y)})])
        events.append(TraceEvent(request_id=f"s.{k}", session_id="s", turn_index=k, input=_req("s", k, x),
                                 response=ArtifactResponse(output=out), t_send=0.0, t_recv=1.0))
    v = TensorToleranceVerifier(reference=ts.TensorStepReference(unit="x:Y"), tolerances={"y": Tolerance(rel_l2=1e-3)})
    verdict = asyncio.run(v.verify(EngineAccessor(artifact_events=events, cap_to_provider={Generate: _Ref()})))
    assert not verdict.passed and verdict.per_event == {"s.0": True, "s.1": False, "s.2": True}
    assert "relative L2" in verdict.event_rationale["s.1"]


def test_a_small_bias_on_every_call_fails_the_runs_mean_bar() -> None:
    """Each call is within its own bar, but every call is off by the same few percent: the mean over
    the run catches what no single call's worst case can (a precision cut)."""
    xs = [RNG.standard_normal((4, 4)).astype(np.float32) for _ in range(6)]

    def run(scale: float) -> list[TraceEvent]:
        events = []
        for k, x in enumerate(xs):
            out = Envelope(request_id=f"s.{k}", contents=[TensorsPayload(tensors={"y": encode(2 * scale * x)})])
            events.append(TraceEvent(request_id=f"s.{k}", session_id="s", turn_index=k, input=_req("s", k, x),
                                     response=ArtifactResponse(output=out), t_send=0.0, t_recv=1.0))
        return events
    tol = Tolerance(rel_l2=0.1, mean_rel_l2=0.02)
    v = TensorToleranceVerifier(reference=ts.TensorStepReference(unit="x:Y"), tolerances={"y": tol})
    biased = asyncio.run(v.verify(EngineAccessor(artifact_events=run(1.05), cap_to_provider={Generate: _Ref()})))
    assert all(biased.per_event.values()) and not biased.passed
    assert "mean relative L2" in biased.diagnostics["run_failed"]["y"]
    honest = asyncio.run(v.verify(EngineAccessor(artifact_events=run(1.01), cap_to_provider={Generate: _Ref()})))
    assert honest.passed and honest.diagnostics["mean_rel_l2"]["y"] == pytest.approx(0.01, rel=1e-3)
    assert "mean over the run" in tol.describe()


def test_calibration_sets_the_mean_bar_from_the_mean_disagreement() -> None:
    r = [RNG.standard_normal((8, 16)).astype(np.float32) for _ in range(4)]
    pairs = [(encode(x * (1 + 0.01 * (i + 1))), encode(x)) for i, x in enumerate(r)]
    tol, obs = calibrate(pairs, margin=4.0, mean_margin=2.0)
    assert tol.mean_rel_l2 == pytest.approx(2 * 0.025, rel=1e-3) and tol.rel_l2 == pytest.approx(4 * 0.04, rel=1e-3)
    assert calibrate(pairs)[0].mean_rel_l2 is None


# ---------------------------------------------------------------------------------------------- dataset
def test_calls_dataset_keeps_each_session_and_its_steps(tmp_path: Path) -> None:
    rows = [{SOURCE_INDEX: i, "session": f"c{i}",
             "calls": [{"op": "forward", "params": {"t": k}, "inputs": {"x": encode(np.full((1, 4), i, np.float32)).model_dump()}}
                       for k in range(2)]} for i in range(3)]
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "rows.json").write_text(json.dumps(rows))
    (item,) = ts.TensorCallsDataset().items_at(tmp_path, Split.DEV)
    assert len(item.turns) == 6
    metas = [t.metadata for t in item.turns]
    assert [(m["session"], m["step"], m["reset"]) for m in metas[:3]] == [("0", 0, True), ("0", 1, False), ("1", 0, True)]
    assert metas[1]["params"] == {"t": 1}
    lanes = list(ts.TensorCallsDataset(lanes=3).items_at(tmp_path, Split.DEV))
    assert sorted(len(i.turns) for i in lanes) == [2, 2, 2]


# ---------------------------------------------------------------------------------------------- kinds
def _codec_bundle(config: str):
    d = FAMILY_DIR / "dac_44k"
    return read_card(d), read_bundle(d / config)


def test_codec_units_follow_the_axes() -> None:
    card, b = _codec_bundle("dec_a1s_b32")
    u = ts.UNITS["codec"](card, b)
    (code,) = u.protocol.inputs
    assert code.name == "codes" and code.shape == (32, 9, 86) and u.protocol.outputs[0].shape == (32, 1, 86 * 512)
    assert u.tolerance_key == "dac_44k/decode" and u.kwargs == {"op": "decode"}
    enc_card, enc = _codec_bundle("enc_a10s_b1")
    assert ts.UNITS["codec"](enc_card, enc).protocol.inputs[0].shape == (1, 1, 441_000)
    assert codec.frames(codec.CODECS["xcodec2"], 1.0) == 51 and codec.frames(codec.CODECS["mimi"], 1.0) == 13


def test_codec_decode_rows_are_seeded_codes_of_the_declared_shape() -> None:
    ds = codec.CodecCallsDataset(op="decode", seconds=1.0, batch=2, sample_rate=44_100, hop=512, quantizers=9,
                                 codebook=1024, frames=86, n_calls=3)
    rows = list(ds.corpus())
    x = decode(TensorsPayload(tensors={k: v for k, v in rows[0]["calls"][0]["inputs"].items()}).tensors["codes"])
    assert x.shape == (2, 9, 86) and x.min() >= 0 and x.max() < 1024
    assert rows == list(ds.corpus())   # seeded


def test_tensor_bundles_wait_for_calibration_and_captures() -> None:
    by_key = {b.key: b for _, b in bundles()}
    # Unsupported configs keep the section's pending blocks; supported ones wait only for calibration.
    assert "dataset audio_clips" in " ".join(by_key["megakernels.mimi.decframe_st1"].status.waiting_for)
    assert "dataset audio_clips" in " ".join(by_key["megakernels.snac_24k.enc_a1s_b1"].status.waiting_for)
    card, b = _codec_bundle("enc_a1s_b1")
    assert by_key[b.key].blocks.dataset == "codec_clips"
    mimi = read_card(FAMILY_DIR / "mimi")
    assert "streaming decode" in codec.supported(mimi, by_key["megakernels.mimi.decframe_st1"])
    dots = " ".join(by_key["megakernels.dots_llm1.moe_t256"].status.waiting_for)
    assert ("dots_llm1", "moe") in layer.CAPTURES or "published as a hub dataset" in dots
    assert "ep4" in " ".join(by_key["megakernels.dots_llm1.moe_ep4_t256"].status.waiting_for)


def test_a_calibrated_codec_bundle_assembles(monkeypatch, tmp_path: Path) -> None:
    f = tmp_path / "tolerances.json"
    f.write_text(json.dumps({"dac_44k/encode": {"outputs": {"codes": {"max_mismatch": 0.01}}}}))
    monkeypatch.setattr(ts, "TOLERANCES_FILE", f)
    card, b = _codec_bundle("enc_a1s_b32")
    b = b.model_copy(update={"status": b.status.model_copy(update={"ready": True, "waiting_for": ()})})
    built = build(card, b)
    (tenant,) = built.TASK.tenants
    check_wiring(tenant.verifiers, built.TASK.contract, tenant.workload.slo)
    assert built.TASK.contract.path == "/v1/tensor_step" and built.LAUNCH_BUDGET.per_request == 1
    text = built.ARTIFACT.brief.template_str
    assert "`codes`: at most 1.000% of elements differing" in text and "@" not in text.replace("`@", "")
    assert built.TASK.baseline.serve_command[:2] == ["--unit", "unit_codec:HFCodec"]
    assert isinstance(tenant.workload.slo, CallLatencySLO)


def test_vision_units_follow_the_axes() -> None:
    from tasks.megakernels.common import vision
    d = FAMILY_DIR / "dinov2_large"
    u = ts.UNITS["vision"](read_card(d), read_bundle(d / "r224_b64"))
    assert u.protocol.inputs[0].shape == (64, 3, 224, 224) and u.protocol.outputs[0].shape == (64, 257, 1024)
    d = FAMILY_DIR / "depth_anything_v2_s"
    assert ts.UNITS["vision"](read_card(d), read_bundle(d / "r518_b16")).protocol.outputs[0].shape == (16, 518, 518)
    by_key = {b.key: b for _, b in bundles()}
    assert by_key["megakernels.dinov2_large.r224_b1"].blocks.verifiers == ("tensor_tolerance",)
    assert vision.supported(read_card(FAMILY_DIR / "sam21_large"), by_key["megakernels.sam21_large.mask_prompts1"])
