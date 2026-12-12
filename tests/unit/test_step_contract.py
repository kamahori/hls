"""The step contract (``hls.step``): the fixed server stub, the host's reply and the step-time SLO."""

from __future__ import annotations

from pathlib import Path

import pytest

from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import Envelope
from hls.core.trace import ArtifactResponse, Trace, TraceEvent
from hls.spec.submission import SubmissionContract, SubmissionError
from hls.step import SERVER_STUB, StepContract, StepLatencySLO, StepProtocol
from hls.tensor import TensorDecl


def _proto() -> StepProtocol:
    return StepProtocol(outputs=(TensorDecl(name="lse", dtype="float32", shape=(2,)),), ops=("decode",))


def _wire(values: list[float]) -> dict:
    import base64
    import struct
    return {"dtype": "float32", "shape": [len(values)],
            "data": base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()}


def test_the_stub_is_a_fixed_file_of_the_submission(tmp_path: Path) -> None:
    contract = SubmissionContract(fixed_files=tuple(StepContract().fixed_files().items()))
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "server.py").write_text("print('my own server')\n")
    with pytest.raises(SubmissionError, match="server.py must be exactly"):
        contract.validate(tmp_path)
    (tmp_path / "server.py").write_text(SERVER_STUB)
    contract.validate(tmp_path)
    assert SERVER_STUB in contract.brief_section()


def test_a_reply_carries_its_step_time_into_the_envelope() -> None:
    env = _proto().decode_response({"outputs": {"lse": _wire([1.0, 2.0])}, "step_ms": 0.25,
                                    "window": [10.0, 10.00025]}, "r0", "decode")
    assert env.metadata["step_ms"] == 0.25 and env.metadata["window"] == [10.0, 10.00025]
    assert set(env.first_of("tensors").tensors) == {"lse"}


@pytest.mark.parametrize("bad", [None, -1.0, float("nan"), True, "0.1"])
def test_a_reply_without_a_valid_step_time_is_a_protocol_error(bad) -> None:
    body = {"outputs": {"lse": _wire([1.0, 2.0])}}
    if bad is not None:
        body["step_ms"] = bad
    with pytest.raises(ArtifactProtocolError, match="step_ms"):
        _proto().decode_response(body, "r0", "decode")


def test_the_brief_documents_the_python_interface_not_the_wire() -> None:
    text = StepContract(protocol=_proto()).brief_section()
    assert "def build(spec: dict, weights" in text and "`decode`" in text
    assert "POST" not in text and "base64" not in text


def _event(rid: str, op: str, ms: float | None, t: float, session: str = "s") -> TraceEvent:
    meta = {"step_ms": ms} if ms is not None else {}
    out = Envelope(request_id=rid, contents=[], metadata=meta)
    inp = Envelope(request_id=rid, contents=[], metadata={"op": op})
    return TraceEvent(request_id=rid, session_id=session, turn_index=int(rid[1:]), input=inp, t_send=t,
                      t_recv=t + 1.0, response=ArtifactResponse(output=out))


def test_the_slo_prices_the_reported_step_not_the_round_trip() -> None:
    slo = StepLatencySLO(target_ms=2.0, op_targets_ms={"decode": 2.0}, unscored_ops=frozenset({"setup"}))
    trace = Trace(events=[_event("r0", "setup", 0.0, 0.0), _event("r1", "decode", 1.0, 2.0),
                          _event("r2", "decode", 4.0, 4.0)])
    res = slo.apply(trace, workload=None)
    # The setup joins the first step's unit; each ratio is step_ms / 2 ms, though every round
    # trip took a whole second.
    assert res.per_event_ratio == {"r1": 0.5, "r2": 2.0}
    assert res.diagnostics["p99_call_ms"] == pytest.approx(1000.0)


def test_a_step_without_a_reported_time_has_no_ratio() -> None:
    slo = StepLatencySLO(target_ms=2.0, unscored_ops=frozenset({"setup"}))
    res = slo.apply(Trace(events=[_event("r1", "decode", None, 0.0)]), workload=None)
    assert res.per_event_ratio == {}
