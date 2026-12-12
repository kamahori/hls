"""The asr workstream: the streaming ASR mode (protocol, real-time pacing, per-chunk latency, stream
metric, stream dataset, streaming oracle), speech translation (protocol, metric) and the toolkit
blocks. Everything here runs on CPU without a checkpoint; the toolkits themselves were validated on
their real checkpoints (docs/megakernel-tasks-asr.md)."""

from __future__ import annotations

import asyncio
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pytest

from hls.core.audio import encode_wav_b64
from hls.core.dataitem import DatasetItem
from hls.core.decode import Greedy
from hls.core.payloads import AudioPayload, Envelope, TextPayload
from hls.core.trace import ArtifactResponse, Trace, TraceEvent
from hls.spec.datasets import SOURCE_INDEX, Split
from hls.spec.drivers import Driver
from hls.spec.wire import AudioStreamProtocol, AudioTranscriptionProtocol
from hls.spec.workload import (AllAtOnce, NoDelay, RealTimeChunks, ShortOutputCap, StreamChunkLatencySLO,
                               Workload)
from hls.verify.metrics import BLEUMetric, StreamWERMetric
from hls.verify.metrics.asr import prefix_accuracy
from tasks.megakernels.common.asr_datasets import AudioStreamDataset, _pack
from tasks.megakernels.common.asr_references import StreamASREngine
from tasks.megakernels.common.asr_toolkit import TOOLKITS, chunk_ms_of
from tasks.megakernels.common.manifest import bundles
from tasks.megakernels.servers.asr_hf import Transcript
from tasks.megakernels.servers.asr_stream import cut_chunks, decode_streams

SR = 16_000


# ---- protocol -----------------------------------------------------------------------------------
def test_stream_protocol_carries_the_stream_and_reads_the_partial() -> None:
    proto = AudioStreamProtocol(chunk_ms=160, language="en")
    env = Envelope(request_id="r", contents=[AudioPayload(audio_b64="QUJD", sample_rate=SR)],
                   metadata={"stream_id": "lane0.s3", "chunk_index": 7, "final": False})
    body = proto.encode_request(env)
    assert body["stream_id"] == "lane0.s3" and body["chunk_index"] == 7 and body["final"] is False
    assert body["audio_b64"] == "QUJD" and body["language"] == "en"
    out = proto.decode_response({"text": "hello wor", "token_ids": [1, 2]}, "r")
    assert out.first_of("text").text == "hello wor" and out.first_of("text").tokens == [1, 2]
    assert proto.probe_request()["audio_b64"] == ""
    assert "160 ms" in proto.brief_section(path="/v1/audio/stream")


def test_translation_protocol_sends_the_target_language() -> None:
    plain = AudioTranscriptionProtocol(language="en")
    ast = AudioTranscriptionProtocol(language="en", target_language="de")
    env = Envelope(request_id="r", contents=[AudioPayload(audio_b64="QUJD", sample_rate=SR)])
    assert "target_language" not in plain.model_dump()
    assert ast.model_dump()["target_language"] == "de"
    assert "target_language" not in plain.encode_request(env)
    assert ast.encode_request(env)["target_language"] == "de"
    assert "target_language" in ast.brief_section(path="/x") and "target_language" not in plain.brief_section(path="/x")


# ---- pacing and latency -------------------------------------------------------------------------
def test_real_time_chunks_are_due_on_the_stream_clock() -> None:
    d = RealTimeChunks(chunk_sec=0.16)
    clock: dict = {}
    assert d.due_at(0, now=10.0, turn_metadata={"chunk_index": 0}, clock=clock) == 10.0
    assert d.due_at(1, now=10.05, turn_metadata={"chunk_index": 1}, clock=clock) == pytest.approx(10.16)
    # A late reply does not move the clock: chunk 5 is due at 10.8 whenever chunk 4 came back.
    assert d.due_at(5, now=11.5, turn_metadata={"chunk_index": 5}, clock=clock) == pytest.approx(10.8)
    # The next stream starts its own clock at once.
    assert d.due_at(6, now=12.0, turn_metadata={"chunk_index": 0}, clock=clock) == 12.0
    assert NoDelay().due_at(1, now=1.0, turn_metadata={}, clock={}) is None


class _Echo:
    def __init__(self, service_sec: float = 0.0) -> None:
        self.service_sec = service_sec
        self.sent: list[float] = []

    async def submit(self, env: Envelope, *, attempt=None) -> ArtifactResponse:
        self.sent.append(time.monotonic())
        await asyncio.sleep(self.service_sec)
        return ArtifactResponse(output=Envelope(request_id=env.request_id, contents=[TextPayload(text="a")]))


def _chunk_item(n_streams: int, chunks: int) -> DatasetItem:
    turns = []
    for s in range(n_streams):
        for j in range(chunks):
            turns.append(Envelope(request_id=f"x.s{s}.c{j}", contents=[TextPayload(text="")],
                                  metadata={"stream_id": f"x.s{s}", "chunk_index": j, "final": j == chunks - 1,
                                            "messages": [{"role": "user", "content": ""}]}))
    return DatasetItem(request_id="x", turns=tuple(turns), ground_truth_turns=tuple("" for _ in turns))


def test_driver_paces_chunks_in_real_time_and_stamps_their_due_time() -> None:
    wl = Workload(arrival=AllAtOnce(), inter_turn_delay=RealTimeChunks(chunk_sec=0.05),
                  output_length_cap=ShortOutputCap(cap_tokens=8), slo=StreamChunkLatencySLO(target_ms=50))
    client, events = _Echo(), []
    t0 = time.monotonic()
    asyncio.run(Driver(request_timeout_sec=30)._session(wl, 0, t0, _chunk_item(2, 4), "t0", 8, client,
                                                        events.append, seed=0))
    sent = [t - t0 for t in client.sent]
    # Stream 0: chunks at 0, 50, 100, 150 ms; stream 1 starts right after (150 ms) and keeps its own clock.
    assert sent[3] == pytest.approx(0.15, abs=0.03) and sent[4] == pytest.approx(0.15, abs=0.03)
    assert sent[7] == pytest.approx(0.30, abs=0.04)
    for ev in events[1:4]:
        assert ev.t_planned_send is not None and ev.t_send >= ev.t_planned_send - 1e-3


def test_chunk_latency_counts_the_backlog_from_when_the_chunk_was_due() -> None:
    def ev(rid, due, send, recv):
        return TraceEvent(request_id=rid, input=Envelope(request_id=rid), t_send=send, t_recv=recv,
                          t_planned_send=due, response=ArtifactResponse(output=Envelope(request_id=rid)))
    slo = StreamChunkLatencySLO(target_ms=100)
    wl = Workload(arrival=AllAtOnce(), inter_turn_delay=RealTimeChunks(chunk_sec=0.1),
                  output_length_cap=ShortOutputCap(cap_tokens=8), slo=slo)
    res = slo.apply(Trace(events=[ev("a", 1.0, 1.0, 1.05), ev("b", 1.1, 1.3, 1.35)]), wl)
    assert res.per_event_ratio["a"] == pytest.approx(0.5) and res.per_event_ratio["b"] == pytest.approx(2.5)


# ---- metrics ------------------------------------------------------------------------------------
def _ev(rid: str, pred: str, truth: str, final: bool) -> TraceEvent:
    return TraceEvent(request_id=rid, input=Envelope(request_id=rid, metadata={"final": final}), t_send=0.0,
                      t_recv=0.1, ground_truth=truth,
                      response=ArtifactResponse(output=Envelope(request_id=rid, contents=[TextPayload(text=pred)])))


def test_prefix_accuracy_ignores_words_still_being_spoken() -> None:
    assert prefix_accuracy("the cat sat on the", "the cat sat") == 1.0
    assert prefix_accuracy("the cat", "the cat sat") == pytest.approx(2 / 3)
    assert prefix_accuracy("anything", "") is None


def test_stream_metric_fails_a_server_that_holds_its_words_back() -> None:
    truth = "the quick brown fox jumps over the lazy dog"
    live = [_ev("p1", "the quick brown", "the quick brown", False), _ev("p2", "the quick brown fox jumps", "the quick", False),
            _ev("f", truth, truth, True)]
    held = [_ev("p1", "", "the quick brown", False), _ev("p2", "", "the quick", False), _ev("f", truth, truth, True)]
    m = StreamWERMetric()
    assert m.score(live).value == pytest.approx(1.0)
    r = m.score(held)
    assert r.value == pytest.approx(0.5) and r.diagnostics["final_accuracy"] == 1.0
    # An unscored partial (no utterance finished yet) passes and counts for nothing.
    r = m.score([_ev("p0", "", "", False), _ev("f", truth, truth, True)])
    assert r.value == 1.0 and r.per_event["p0"].passed and r.per_event["p0"].score is None


def test_bleu_metric_scores_translations() -> None:
    m = BLEUMetric()
    ref = "Der schnelle braune Fuchs springt über den faulen Hund."
    assert m.score([_ev("a", ref, ref, True)]).value == pytest.approx(1.0)
    assert m.score([_ev("a", "Ein Hund.", ref, True)]).value < 0.3


# ---- datasets -----------------------------------------------------------------------------------
def test_pack_joins_utterances_and_records_their_ends() -> None:
    utts = [(np.ones(SR * 2, np.float32), "a", None), (np.ones(SR * 2, np.float32), "b", None),
            (np.ones(SR * 9, np.float32), "long", None), (np.ones(SR * 3, np.float32), "c", None)]
    clips = _pack(utts, SR, clip_sec=5.0, min_fill=0.5, gap_sec=0.25)
    assert [c["texts"] for c in clips] == [["a", "b"], ["c"]]
    assert clips[0]["ends"] == [2.0, 4.25] and len(clips[0]["audio"]) == int(4.25 * SR)


def _stream_rows(tmp_path: Path, n: int, seconds: float) -> Path:
    rows = []
    for i in range(n):
        audio = np.zeros(int(seconds * SR), np.float32)
        rows.append({"audio_b64": encode_wav_b64(audio, SR), "sample_rate": SR, "text": f"one two three {i}",
                     "seconds": seconds, "utterances": 2, "utterance_texts": ["one two", f"three {i}"],
                     "utterance_ends": [1.0, seconds], SOURCE_INDEX: i})
    split_dir = tmp_path / "test"
    split_dir.mkdir(parents=True)
    (split_dir / "rows.json").write_text(json.dumps(rows))
    return tmp_path


def test_stream_dataset_cuts_streams_into_chunks_in_lanes(tmp_path: Path) -> None:
    mount = _stream_rows(tmp_path, 4, 1.0)
    ds = AudioStreamDataset(clip_sec=30, chunk_ms=160, lanes=2, lag_sec=0.5)
    items = list(ds.items_at(mount, Split.TEST))
    assert len(items) == 2
    turns = items[0].turns
    # 1.0 s at 160 ms: 6 full chunks and a 40 ms one, per stream; two streams per lane.
    assert len(turns) == 14 and items[0].metadata["n_streams"] == 2
    assert [t.metadata["chunk_index"] for t in turns[:7]] == list(range(7))
    assert [t.metadata["final"] for t in turns[:7]] == [False] * 6 + [True]
    assert turns[0].metadata["stream_id"] != turns[7].metadata["stream_id"]
    truths = items[0].ground_truth_turns
    # "one two" ends at 1.0 s: due once 1.5 s were sent, i.e. never before the final chunk.
    assert truths[5] == "" and truths[6].startswith("one two three")
    assert all(t.metadata["messages"] == [{"role": "user", "content": ""}] for t in turns)


# ---- streaming oracle ---------------------------------------------------------------------------
class _CountingStream:
    """A fake StreamTranscriber: the transcript is the number of samples heard, per stream."""

    chunk_samples = SR * 160 // 1000

    def __init__(self) -> None:
        self.batches: list[int] = []

    def open(self):
        return {"n": 0}

    def step(self, states, chunks, finals):
        self.batches.append(len(states))
        for st, c in zip(states, chunks):
            st["n"] += len(c)
        return [Transcript(text=str(st["n"]) + ("." if f else ""), token_ids=[st["n"]]) for st, f in zip(states, finals)]


def test_decode_streams_steps_streams_in_lockstep() -> None:
    fake = _CountingStream()
    streams = [cut_chunks(np.zeros(SR // 2, np.float32), 160), cut_chunks(np.zeros(SR // 4, np.float32), 160)]
    outs = decode_streams(fake, streams, batch_size=2)
    assert [t.text for t in outs[0]] == ["2560", "5120", "7680", "8000."]
    assert [t.text for t in outs[1]] == ["2560", "4000."]
    assert fake.batches == [2, 2, 1, 1]


def test_stream_engine_answers_each_chunk_with_its_stream_so_far() -> None:
    from hls.core.model import ModelSpec

    eng = StreamASREngine(model_spec=ModelSpec(base_checkpoint="x/y", revision="0" * 40, arch="ASR", chat_format="none"),
                          decode=Greedy(), toolkit="fake", options={}, chunk_ms=160, language="en", batch_size=4)
    eng._st = _CountingStream()
    eng._model = object()
    chunk = encode_wav_b64(np.zeros(SR * 160 // 1000, np.float32), SR)
    prompts = [Envelope(request_id=f"{s}{j}", contents=[AudioPayload(audio_b64=chunk, sample_rate=SR)],
                        metadata={"stream_id": s, "chunk_index": j})
               for s, j in (("b", 1), ("a", 0), ("b", 0), ("a", 1), ("a", 2))]
    outs = asyncio.run(eng.generate(prompts))
    assert [o.first_of("text").text for o in outs] == ["5120.", "2560", "2560", "5120", "7680."]


# ---- bundles ------------------------------------------------------------------------------------
def test_every_ready_asr_toolkit_bundle_names_a_wired_toolkit() -> None:
    for card, bundle in bundles():
        if bundle.kind != "asr" or not bundle.status.ready:
            continue
        if bundle.blocks.images == "asr_toolkit":
            assert card.key in TOOLKITS
        if bundle.blocks.contract == "audio_transcription_stream":
            m = importlib.import_module(f"tasks.{bundle.key}.task")
            assert m.TASK.contract.protocol.chunk_ms == chunk_ms_of(bundle)
            assert isinstance(m.TASK.tenants[0].workload.inter_turn_delay, RealTimeChunks)


def test_every_toolkit_has_its_locks_and_modules() -> None:
    root = Path(__file__).resolve().parents[2]
    for key, tk in TOOLKITS.items():
        for lock in {tk.reference_lock, tk.baseline_lock or tk.reference_lock}:
            assert (root / "locks" / f"{lock}.txt").is_file(), (key, lock)
