"""The chat workstream's pieces: the embeddings wire and gate, the video payload on the omni wire, the
embedding / video / text bundles' assembly."""

from __future__ import annotations

import asyncio
import importlib
import json
from pathlib import Path

import pytest

from hls.core.capabilities import Generate
from hls.core.embedding import EmbeddingPayload
from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import Envelope, TextPayload
from hls.core.trace import ArtifactResponse, TraceEvent
from hls.core.video import VideoPayload
from hls.spec.embeddings import EmbeddingsProtocol
from hls.spec.wire import OmniChatProtocol
from hls.verify import check_wiring
from hls.verify.base import ArtifactRollout
from hls.verify.embeddings import EmbeddingAgreementVerifier, _topk_agreement
from tasks.megakernels.common import chat, embed
from tasks.megakernels.common.manifest import read_bundle, read_card

FAMILY = Path(__file__).resolve().parents[2]


def _env(*texts: str) -> Envelope:
    return Envelope(request_id="r", contents=[TextPayload(text=t) for t in texts])


def test_embeddings_protocol_round_trip():
    p = EmbeddingsProtocol(model="m")
    assert p.encode_request(_env("a", "b")) == {"model": "m", "input": ["a", "b"], "encoding_format": "float"}
    out = p.decode_response({"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]}, "r")
    assert out.contents[0].dense == [[1.0, 0.0], [0.0, 1.0]]
    for bad in ({"data": []}, {"data": [{"index": 0, "embedding": ["x"]}]},
                {"data": [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [1]}]},
                {"data": [{"index": 0, "embedding": [1, 2]}, {"index": 1, "embedding": [1]}]}):
        with pytest.raises(ArtifactProtocolError):
            p.decode_response(bad, "r")


def test_embeddings_protocol_heads_and_rerank():
    p = EmbeddingsProtocol(model="m", heads=("dense", "sparse", "colbert"))
    body = p.encode_request(_env("q", "t0", "t1"))
    assert body["query"] == "q" and body["input"] == ["t0", "t1"] and body["heads"] == ["dense", "sparse", "colbert"]
    reply = {"data": [{"index": i, "embedding": [1.0], "sparse": {"7": 0.5}, "colbert_score": 0.3} for i in range(2)]}
    pay = p.decode_response(reply, "r").contents[0]
    assert pay.sparse == [{"7": 0.5}] * 2 and pay.multi_scores == [0.3, 0.3]
    with pytest.raises(ArtifactProtocolError):
        p.decode_response({"data": [{"index": 0, "embedding": [1.0], "sparse": {"x": 1}, "colbert_score": 0}]}, "r")
    r = EmbeddingsProtocol(model="m", mode="score")
    assert r.path == "/v1/rerank" and r.encode_request(_env("q", "d")) == {"model": "m", "query": "q", "documents": ["d"]}
    assert r.decode_response({"results": [{"index": 0, "relevance_score": 0.9}]}, "r").contents[0].scores == [0.9]
    with pytest.raises(ValueError):
        EmbeddingsProtocol(mode="score", heads=("dense", "sparse"))


def test_embedding_payload_round_trips_through_envelope():
    env = Envelope(request_id="x", contents=[EmbeddingPayload(dense=[[1.0, 2.0]], scores=None)])
    back = Envelope.model_validate_json(env.model_dump_json())
    assert isinstance(back.contents[0], EmbeddingPayload) and back.contents[0].dense == [[1.0, 2.0]]


class _Ref:
    def __init__(self, outs):
        self.outs = outs

    async def __call__(self, inputs):
        return self.outs


class _Accessor:
    def __init__(self, events, outs):
        self.events, self.ref = events, _Ref(outs)

    def __getitem__(self, key):
        return self.events if key is ArtifactRollout else self.ref


def _event(i: int, payload: EmbeddingPayload | None) -> TraceEvent:
    out = Envelope(request_id=f"e{i}", contents=[payload] if payload else [])
    return TraceEvent(request_id=f"e{i}", input=_env("t"), response=ArtifactResponse(output=out), t_send=0.0, t_recv=1.0)


def _verifier(**kw) -> EmbeddingAgreementVerifier:
    return EmbeddingAgreementVerifier(reference=embed.HFEmbedReference(decode=embed.Greedy()), **kw)


def _run(v, arts, refs):
    events = [_event(i, a) for i, a in enumerate(arts)]
    outs = [Envelope(request_id=f"e{i}", contents=[r]) for i, r in enumerate(refs)]
    return asyncio.run(v.verify(_Accessor(events, outs)))


def test_embedding_gate():
    import random
    rng = random.Random(0)
    refs = [EmbeddingPayload(dense=[[rng.gauss(0, 1) for _ in range(16)]]) for _ in range(30)]
    scaled = [EmbeddingPayload(dense=[[2 * x + 1e-4 * rng.gauss(0, 1) for x in r.dense[0]]]) for r in refs]
    v = _verifier(min_cosine=0.999, top_k=5, min_topk_agreement=0.9)
    assert _run(v, scaled, refs).passed
    bad = list(scaled)
    bad[3] = EmbeddingPayload(dense=[[-x for x in refs[3].dense[0]]])
    verdict = _run(v, bad, refs)
    assert not verdict.passed and verdict.per_event["e3"] is False
    assert not _run(v, [EmbeddingPayload(dense=[[1.0] * 16, [1.0] * 16])] + scaled[1:], refs).passed
    assert not _run(v, [None] + scaled[1:], refs).passed
    assert Generate in v.requires


def test_score_gate_and_topk():
    v = _verifier(score_atol=0.02)
    ref = EmbeddingPayload(scores=[0.9, 0.5, 0.1])
    assert _run(v, [EmbeddingPayload(scores=[0.91, 0.49, 0.1])], [ref]).passed
    assert not _run(v, [EmbeddingPayload(scores=[0.9, 0.5, 0.2])], [ref]).passed
    assert not _run(v, [EmbeddingPayload(scores=[0.5, 0.9, 0.1])], [ref]).passed
    assert _topk_agreement([[1, 0], [0.9, 0.1], [0, 1]], [[1, 0], [0.9, 0.1], [0, 1]], 1) == 1.0


def test_video_payload_on_omni_wire():
    v = VideoPayload(frames_b64=["AAA", "BBB"], fps=2.0)
    body = OmniChatProtocol(model="m").encode_request(Envelope(request_id="r", contents=[v, TextPayload(text="q")]))
    part = body["messages"][0]["content"][0]
    assert part == {"type": "video_url", "video_url": {"url": "data:video/jpeg;base64,AAA,BBB"}}
    back = Envelope.model_validate_json(Envelope(request_id="r", contents=[v]).model_dump_json())
    assert isinstance(back.contents[0], VideoPayload)


def test_chat_inputs_of_new_axes():
    assert chat.input_of({"vid": "8f", "b": 1}) == ("video", 8, 0.0)
    assert chat.input_of({"inp": "video30s"}) == ("video", 0, 30.0)
    assert chat.input_of({"inp": "text"}) == ("text", 0, 0.0)


def _bundles(kind: str):
    for path in sorted(FAMILY.glob("*/*/bundle.json")):
        b = json.loads(path.read_text())
        if b["kind"] == kind and b["status"]["ready"]:
            yield path.parent


@pytest.mark.parametrize("bundle_dir", list(_bundles("embedding")), ids=lambda p: f"{p.parent.name}.{p.name}")
def test_embedding_bundles_assemble(bundle_dir):
    card, bundle = read_card(bundle_dir.parent), read_bundle(bundle_dir)
    built = embed.assemble(card, bundle)
    t = built.TASK
    check_wiring(t.tenants[0].verifiers, t.contract, t.tenants[0].workload.slo)
    p = built.PLAN
    assert t.contract.output_modalities == frozenset({"embedding"})
    assert built.IMAGES.baseline.entrypoint == ["python", "/app/server_vllm_embed.py"]
    ds = t.tenants[0].data_source.dataset
    assert ds.texts == p.texts and ds.length == p.length and ds.rows == p.test + p.dev


def test_video_and_text_bundles_assemble():
    m = importlib.import_module("tasks.megakernels.qwen3_vl_2b.vid8f_b1.task")
    ds = m.TASK.tenants[0].data_source.dataset
    assert (ds.frames, ds.fps, ds.times()[-1]) == (8, 0.25, 30.0)
    assert m.IMAGES.harness_on_reference
    assert "--media-io-kwargs" in m.TASK.baseline.serve_command
    t = importlib.import_module("tasks.megakernels.gemma3n_e4b.inptext_b1.task")
    assert t.TASK.contract.input_modalities == frozenset({"text"})


def test_oracle_agreement_tokens():
    from tasks.megakernels.common.chat_remote import agreement
    assert agreement("a red car<loc_1><loc_2>", "A red car <loc_1><loc_2>") == 1.0
    assert agreement("", "") == 1.0 and agreement("x", "") == 0.0
    assert 0.0 < agreement("a red car", "a blue car") < 1.0
    assert agreement("<loc_1>", "<loc_2>") == 0.0


def test_remote_code_bundles_assemble():
    f = importlib.import_module("tasks.megakernels.florence2_large.taskdetect_b16.task")
    ds = f.TASK.tenants[0].data_source.dataset
    assert ds.template == "<OD>" and ds.lanes == 16
    assert f.IMAGES.baseline.entrypoint == ["python", "/app/server_hf_chat.py"]
    assert f.IMAGES.reference.pip_lock == "chat-remote-legacy.txt"
    d = importlib.import_module("tasks.megakernels.deepseek_ocr.tiled_b1.task")
    v = d.TASK.tenants[0].verifiers[0]
    assert v.reference.mode == "tiled" and v.reference.max_new_tokens == 1024
    assert "--mm-processor-kwargs" not in d.TASK.baseline.serve_command  # vLLM's default mode is the tiled one
    assert d.IMAGES.reference.pip_lock == "chat-remote-legacy.txt"
