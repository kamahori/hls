"""The tts and duplex kinds: assembly, the gates' arithmetic, the duplex wire and its client."""

from __future__ import annotations

import asyncio
import base64
import json
import types

import numpy as np
import pytest

from hls.artifact.artifact_client import WebSocketDuplexClient, make_artifact_client, packet_wire_bytes, trace_growth
from hls.core.audio import decode_wav_b64
from hls.core.capabilities import DecodeCodes, Generate, TeacherForce
from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import AudioPayload, Envelope, TextPayload
from hls.spec.contracts import DuplexSessionContract
from hls.spec.duplex import FRAME_LAG_KEY, DuplexFrameLagSLO, DuplexStreamProtocol, pcm16_b64
from hls.verify.base import EngineAccessor, check_wiring
from tasks.megakernels.common import duplex, tts
from tasks.megakernels.common.assemble import KINDS, build
from tasks.megakernels.common.manifest import FAMILY_DIR, bundles, read_card
from tasks.megakernels.common.tts_gates import CodecAudioVerifier, GreedyCodesVerifier, TextAudioVerifier
from tasks.megakernels.common.tts_reference import TTSSynthReference
from tasks.megakernels.servers.tts_synth import FAMILIES, wav_b64
from hls.core.decode import Greedy


def _ready(kind: str):
    return [b for _, b in bundles() if b.kind == kind and b.status.ready]


def test_kinds_are_registered() -> None:
    assert KINDS["tts"] is tts.assemble and KINDS["duplex"] is duplex.assemble


@pytest.mark.parametrize("key", sorted(tts.TTS_MODELS))
def test_every_served_tts_model_has_a_backend_and_a_locked_stack(key: str) -> None:
    m = tts.TTS_MODELS[key]
    assert m.family in FAMILIES
    assert m.family in tts.TTS_STACKS
    assert (FAMILY_DIR / "locks" / tts.TTS_STACKS[m.family][0]).exists()
    assert key not in tts.TTS_PENDING


def test_tts_and_duplex_bundles_are_ready_exactly_for_the_served_models() -> None:
    for _, b in bundles():
        if b.kind == "tts":
            assert b.status.ready == (b.model in tts.TTS_MODELS and b.config.split("_")[0] != "flowstep"), b.key
        if b.kind == "duplex":
            assert b.status.ready == (b.model in duplex.DUPLEX_MODELS), b.key
            assert b.blocks.verifiers == ("duplex_tokens",) and b.blocks.scorer == "duplex_latency"


@pytest.mark.parametrize("kind", ["tts", "duplex"])
def test_ready_bundles_build_and_wire(kind: str) -> None:
    ready = _ready(kind)
    assert ready, f"no ready {kind} bundle"
    for b in ready:
        built = build(read_card(FAMILY_DIR / b.model), b)
        tenant = built.TASK.tenants[0]
        check_wiring(tenant.verifiers, built.TASK.contract, tenant.workload.slo)
        assert built.BRIEF.template_str and "@" not in built.BRIEF.template_str.replace("@ ", "")


def test_tts_lengths_and_caps() -> None:
    assert tts.length_of({"t": "60s"}) == ("seconds", 60.0)
    assert tts.length_of({"t": "10min"}) == ("seconds", 600.0)
    assert tts.length_of({"ph": 200}) == ("chars", 200.0)
    assert tts.length_of({"op": "frame", "st": 8}) == ("seconds", 10.0)
    card = read_card(FAMILY_DIR / "csm_1b")
    b = next(b for _, b in bundles() if b.key == "megakernels.csm_1b.frame_st32")
    p = tts.plan(card, b)
    assert p.lanes == 32 and p.max_frames == round((10 * tts.CAP_FACTOR + tts.CAP_EXTRA_SEC) * 12.5)


def test_tts_contract_follows_the_model() -> None:
    for key in tts.TTS_MODELS:
        b = next(b for b in _ready("tts") if b.model == key)
        built = build(read_card(FAMILY_DIR / key), b)
        proto = built.TASK.contract.protocol
        m = tts.TTS_MODELS[key]
        assert proto.return_codec_codes == m.codes
        if m.codes:
            assert (proto.codec_groups, proto.codec_codebook_size) == (m.groups, m.codebook)
        names = [type(v).__name__ for v in built.TASK.tenants[0].verifiers]
        assert names == (["GreedyCodesVerifier", "CodecAudioVerifier"] if m.codes else ["TextAudioVerifier"])


# ---------------------------------------------------------------------------------------------
# gates, with a fake engine
# ---------------------------------------------------------------------------------------------
def _ev(rid: str, text: str, audio: np.ndarray, sr: int, codes=None):
    out = Envelope(request_id=rid, contents=[AudioPayload(audio_b64=wav_b64(audio, sr), sample_rate=sr,
                                                          codec_codes=codes)])
    return types.SimpleNamespace(request_id=rid, input=Envelope(request_id=rid, contents=[TextPayload(text=text)]),
                                 response=types.SimpleNamespace(output=out))


def _ref():
    return TTSSynthReference(decode=Greedy(), family="csm", max_frames=100)


def test_greedy_codes_gate_counts_flips_past_the_tolerance() -> None:
    sig = np.sin(np.arange(24_000) / 7.0).astype(np.float32) * 0.3
    evs = [_ev(f"r{i}", "hello", sig, 24_000, codes=[[1, 2]] * 50) for i in range(4)]

    async def tf_clean(items):
        return [[0.0] * 100 for _ in items]

    async def tf_near_ties(items):
        return [[0.3] * 100 for _ in items]

    async def tf_flips(items):
        return [[2.0 if j % 10 == 0 else 0.0 for j in range(100)] for _ in items]

    gate = GreedyCodesVerifier(reference=_ref())
    def run(tf):
        return asyncio.run(gate.verify(EngineAccessor(artifact_events=evs, cap_to_provider={TeacherForce: tf})))
    assert run(tf_clean).passed
    assert run(tf_near_ties).passed
    bad = run(tf_flips)
    assert not bad.passed and bad.diagnostics["flip_rate"] == pytest.approx(0.1)
    # A reply with no codes fails closed.
    evs.append(_ev("r9", "hello", sig, 24_000, codes=None))
    assert not run(tf_clean).passed


def test_audio_gates_compare_against_the_reference_audio() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(48_000) / 24_000
    ref = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    ref += 0.01 * rng.standard_normal(len(ref)).astype(np.float32)

    async def decode(codes_list):
        return [ref for _ in codes_list]

    async def generate(prompts):
        return [Envelope(request_id=p.request_id, contents=[AudioPayload(audio_b64=wav_b64(ref, 24_000),
                                                                         sample_rate=24_000)]) for p in prompts]

    for gate, caps, codes in ((CodecAudioVerifier(reference=_ref(), sample_rate=24_000, min_logmel_psnr_db=25.0),
                               {DecodeCodes: decode}, [[1, 2]]),
                              (TextAudioVerifier(reference=_ref(), sample_rate=24_000, min_logmel_psnr_db=25.0),
                               {Generate: generate}, None)):
        def run(evs, gate=gate, caps=caps):
            return asyncio.run(gate.verify(EngineAccessor(artifact_events=evs, cap_to_provider=caps)))
        assert run([_ev("a", "x", ref, 24_000, codes)]).passed
        noisy = ref + 0.1 * rng.standard_normal(len(ref)).astype(np.float32)
        assert not run([_ev("a", "x", noisy, 24_000, codes)]).passed
        short = ref[: len(ref) // 2]
        assert not run([_ev("a", "x", short, 24_000, codes)]).passed
        assert not run([]).passed


# ---------------------------------------------------------------------------------------------
# the duplex wire
# ---------------------------------------------------------------------------------------------
def _frame(k: int, n: int = 1920, codes=None, **kw) -> dict:
    msg = {"type": "frame", "index": k, "audio": pcm16_b64(np.zeros(n, np.float32)), "text": "a", "text_token": 5}
    if codes is not None:
        msg["codes"] = codes
    msg.update(kw)
    return msg


def test_duplex_session_decodes_frames_and_lags() -> None:
    proto = DuplexStreamProtocol(return_codec_codes=True, codec_groups=3, codec_codebook_size=10)
    timed = [(1.0 + 0.08 * k + 0.01, _frame(k, codes=[k, 1, 2])) for k in range(5)]
    sent = [1.0 + 0.08 * k for k in range(5)]
    resp = proto.decode_session(timed, sent, "s")
    ap = resp.output.first_of("audio")
    assert ap.codec_codes == [[k, 1, 2] for k in range(5)]
    assert resp.output.first_of("text").text == "aaaaa"
    assert resp.output.metadata[FRAME_LAG_KEY] == pytest.approx([10.0] * 5)
    wav, sr = decode_wav_b64(ap.audio_b64)
    assert sr == 24_000 and len(wav) == 5 * 1920
    slo = DuplexFrameLagSLO(target_ms=80.0)
    ev = types.SimpleNamespace(response=resp, error=None, t_recv=2.0, t_send=1.0)
    assert slo._r(ev) == pytest.approx(10.0 / 80.0)


@pytest.mark.parametrize("bad", [
    lambda: [(0.0, _frame(1))],                                   # index out of order
    lambda: [(0.0, _frame(0, n=100))],                            # short frame
    lambda: [(0.0, _frame(0, codes=[1, 2]))],                     # codes of the wrong width
    lambda: [(0.0, _frame(0, codes=[1, 2, 99]))],                 # a code out of range
    lambda: [(0.0, {"type": "nope"})],
])
def test_duplex_malformed_sessions_are_protocol_faults(bad) -> None:
    proto = DuplexStreamProtocol(return_codec_codes=True, codec_groups=3, codec_codebook_size=10)
    with pytest.raises(ArtifactProtocolError):
        proto.decode_session(bad(), None, "s")


def test_duplex_session_must_answer_every_frame() -> None:
    proto = DuplexStreamProtocol()
    with pytest.raises(ArtifactProtocolError):
        proto.decode_session([(0.0, _frame(0))], [0.0, 0.08], "s")


def test_duplex_contract_has_a_client_and_drive_bounds() -> None:
    c = DuplexSessionContract(protocol=DuplexStreamProtocol(return_codec_codes=True))
    assert isinstance(make_artifact_client(c, "http://127.0.0.1:1"), WebSocketDuplexClient)
    assert packet_wire_bytes(c) and trace_growth(c) >= 2.0
    assert "WEBSOCKET /v1/duplex" in c.brief_section()


def test_duplex_client_runs_a_session_in_real_time() -> None:
    """A loopback websocket server answering each frame at once: every frame comes back, in order,
    with its lag, and the session takes about its audio's duration."""
    from websockets.asyncio.server import serve

    proto = DuplexStreamProtocol(return_codec_codes=True, codec_groups=2, codec_codebook_size=100)
    contract = DuplexSessionContract(protocol=proto)

    async def handler(ws):
        start = json.loads(await ws.recv())
        assert start["type"] == "start" and start["frame_samples"] == 1920
        k = 0
        async for raw in ws:
            msg = json.loads(raw)
            if msg["type"] == "end":
                break
            assert msg["index"] == k and len(base64.b64decode(msg["audio"])) == 2 * 1920
            await ws.send(json.dumps(_frame(k, codes=[k % 100, 0])))
            k += 1
        await ws.send(json.dumps({"type": "done"}))

    async def main():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            client = make_artifact_client(contract, f"http://127.0.0.1:{port}", request_timeout_sec=30)
            audio = np.zeros(int(0.5 * 24_000), np.float32)
            env = Envelope(request_id="s", contents=[AudioPayload(audio_b64=wav_b64(audio, 24_000),
                                                                  sample_rate=24_000)])
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            resp = await client.submit(env)
            return resp, loop.time() - t0

    resp, took = asyncio.run(main())
    frames = -(-12_000 // 1920)
    assert len(resp.output.first_of("audio").codec_codes) == frames
    assert len(resp.output.metadata[FRAME_LAG_KEY]) == frames
    assert took >= (frames - 1) * 0.08 * 0.9
