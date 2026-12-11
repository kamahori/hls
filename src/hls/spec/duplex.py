"""L1 -- the full-duplex speech session: wire protocol of ``DuplexSessionContract``.

A full-duplex speech model (Moshi, PersonaPlex, Hibiki, ...) listens and speaks at once: every
audio frame the user sends (80 ms at 24 kHz for the Mimi-based models) is answered by one frame of
the model's own audio, with the text the model is saying. One *session* is one conversation, and it
is one request to the harness: the user's side of the conversation is the request's
``AudioPayload``, the model's side is the reply.

The transport is a websocket at the contract's path. The session, in JSON text messages:

client -> server
    ``{"type": "start", "model": M, "sample_rate": R, "frame_samples": N, "return_codec_codes": b}``
    then one ``{"type": "audio", "index": k, "audio": <base64 PCM16 LE mono, N samples>}`` per
    frame, frame ``k`` sent at ``t0 + k * N / R`` (real time: the user talks at the speed of
    speech, whatever the server does), then ``{"type": "end"}``.

server -> client
    one ``{"type": "frame", "index": k, "audio": <base64 PCM16 LE mono, N samples>, "text": "...",
    "text_token": id, "codes": [ids]}`` per input frame, in order (``codes`` only under
    ``return_codec_codes``; ``text`` may be empty), then ``{"type": "done"}`` once every input frame
    is answered.

What the harness measures per frame is the *lag*: the time from sending input frame ``k`` to
receiving output frame ``k``. A server faster than real time idles between frames, so its lag is its
own per-frame compute; a server slower than real time falls behind and its lag grows frame by frame.
The reply records every lag (``Envelope.metadata["frame_lag_ms"]``), which a latency objective reads.

Readiness: a ``POST`` of ``probe_request()`` to the path must be answered below 500 (the duplex
servers answer 400, empty session), as for every contract (``hls.drive.readiness``).
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import Field

from hls.core.faults import ArtifactProtocolError
from hls.core.payloads import AudioPayload, Envelope, TextPayload
from hls.core.trace import ArtifactResponse, PartialOutput
from hls.spec.wire import WireProtocol
from hls.spec.workload import RequestLatencySLO

#: Metadata key of the per-frame lags on a decoded session (ms, one per input frame).
FRAME_LAG_KEY = "frame_lag_ms"


def pcm16_b64(samples: Any) -> str:
    """float samples in [-1, 1] -> base64 of raw PCM16 little-endian."""
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).round().astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode()


def pcm16_samples(b64: str) -> Any:
    """base64 raw PCM16 LE -> float32 samples (raises ValueError on a malformed frame)."""
    import numpy as np

    raw = base64.b64decode(b64, validate=True)
    if len(raw) % 2:
        raise ValueError("odd PCM16 byte count")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


class DuplexStreamProtocol(WireProtocol):
    """The duplex session codec (see the module)."""

    model: str = "served-model"
    #: The audio rate of both directions, Hz.
    sample_rate: int = 24_000
    #: Samples per frame, both directions (1,920 = 80 ms at 24 kHz).
    frame_samples: int = Field(default=1_920, ge=1)
    #: Ask every output frame for the ids the model chose at that step (``codes``): the text token
    #: then the audio codebooks, ``codec_groups`` ids, every one below ``codec_codebook_size``.
    return_codec_codes: bool = False
    codec_groups: int = Field(default=9, ge=1)
    codec_codebook_size: int = Field(default=32_000, ge=1)

    @property
    def frame_sec(self) -> float:
        return self.frame_samples / self.sample_rate

    @property
    def emits_codec_codes(self) -> bool:
        return self.return_codec_codes

    # -- the client's side ------------------------------------------------------------------
    def encode_request(self, env: Envelope, *, stream: bool = False) -> dict:
        return {"type": "start", "model": self.model, "sample_rate": self.sample_rate,
                "frame_samples": self.frame_samples, "return_codec_codes": self.return_codec_codes}

    def input_frames(self, env: Envelope) -> list[str]:
        """The user's side of the session as wire frames: the request's audio at the protocol's
        rate, cut into ``frame_samples`` frames, the last zero-padded."""
        import numpy as np

        from hls.core.audio import decode_wav_b64

        ap = env.first_of("audio")
        if not isinstance(ap, AudioPayload) or not ap.audio_b64:
            return []
        wav, rate = decode_wav_b64(ap.audio_b64)
        wav = np.asarray(wav, dtype=np.float32)
        if rate != self.sample_rate:
            import soxr
            wav = np.asarray(soxr.resample(wav, rate, self.sample_rate), dtype=np.float32)
        n = -(-len(wav) // self.frame_samples)
        wav = np.pad(wav, (0, n * self.frame_samples - len(wav)))
        return [pcm16_b64(wav[k * self.frame_samples:(k + 1) * self.frame_samples]) for k in range(n)]

    # -- the reply ----------------------------------------------------------------------------
    def decode_response(self, data: dict, request_id: str) -> Envelope:
        frames = data.get("frames") if isinstance(data, dict) else None
        if not isinstance(frames, list):
            raise ArtifactProtocolError("a duplex session reply carries a list of 'frames'")
        return self.decode_session([(0.0, f) for f in frames], None, request_id).output

    def decode_stream(self, timed_chunks: list[tuple[float, dict]], request_id: str) -> ArtifactResponse:
        return self.decode_session(timed_chunks, None, request_id)

    def decode_session(self, timed_frames: list[tuple[float, dict]], sent: list[float] | None,
                       request_id: str) -> ArtifactResponse:
        """The model's side of one session from its output frames (``(receive time, message)``),
        and, when *sent* holds each input frame's send time, the lag of every frame.

        A frame out of order, a repeated or missing index, a frame of another length, a code out
        of range or a missing ``codes`` list under ``return_codec_codes`` is a protocol fault: the
        session as a whole is the request, so a malformed one fails it."""
        import numpy as np

        from hls.core.audio import pcm16_wav_b64

        audio: list = []
        texts: list[str] = []
        tokens: list[int] = []
        codes: list[list[int]] = []
        stamps: list[float] = []
        for k, (t, msg) in enumerate(timed_frames):
            try:
                if msg.get("type") != "frame":
                    raise ValueError(f"message {k} is not a frame: {msg.get('type')!r}")
                if msg.get("index") != k:
                    raise ValueError(f"frame {k} carries index {msg.get('index')!r}")
                samples = pcm16_samples(msg.get("audio") or "")
                if len(samples) != self.frame_samples:
                    raise ValueError(f"frame {k} has {len(samples)} samples, not {self.frame_samples}")
                text = msg.get("text") or ""
                if not isinstance(text, str):
                    raise ValueError(f"frame {k}: text is not a string")
                tok = msg.get("text_token")
                if tok is not None:
                    if isinstance(tok, bool) or not isinstance(tok, int):
                        raise ValueError(f"frame {k}: text_token is not an integer")
                    tokens.append(tok)
                if self.return_codec_codes:
                    row = msg.get("codes")
                    if (not isinstance(row, list) or len(row) != self.codec_groups
                            or any(isinstance(c, bool) or not isinstance(c, int)
                                   or not 0 <= c < self.codec_codebook_size for c in row)):
                        raise ValueError(f"frame {k}: codes must be {self.codec_groups} ids below "
                                         f"{self.codec_codebook_size}")
                    codes.append(list(row))
            except (AttributeError, TypeError, ValueError) as e:
                raise ArtifactProtocolError(f"malformed duplex frame: {e}") from e
            audio.append(samples)
            texts.append(text)
            stamps.append(t)
        if sent is not None and len(stamps) != len(sent):
            raise ArtifactProtocolError(f"the session answered {len(stamps)} of its {len(sent)} input frames")
        wav = np.concatenate(audio) if audio else np.zeros(0, np.float32)
        pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
        meta: dict = {"frames": len(stamps)}
        if sent is not None:
            meta[FRAME_LAG_KEY] = [round((r - s) * 1000.0, 3) for r, s in zip(stamps, sent)]
        env = Envelope(request_id=request_id, metadata=meta, contents=[
            AudioPayload(audio_b64=pcm16_wav_b64(pcm, self.sample_rate), sample_rate=self.sample_rate,
                         duration_sec=len(wav) / self.sample_rate, tokens=tokens or None,
                         codec_codes=codes if self.return_codec_codes else None, finish_reason="stop"),
            TextPayload(text="".join(texts), tokens=tokens or None)])
        return ArtifactResponse(output=env, t_first_packet=stamps[0] if stamps else None,
                                packet_timestamps=stamps or None, t_complete=stamps[-1] if stamps else None)

    def decode_partial(self, timed_chunks: list[tuple[float, dict]]) -> PartialOutput | None:
        return None

    def stream_token_count(self, chunk: dict) -> int:
        return 1 if isinstance(chunk, dict) and chunk.get("type") == "frame" else 0

    @staticmethod
    def smallest_frame() -> dict:
        return {"type": "frame", "index": 0, "audio": ""}

    def stream_packet_bytes(self, frame_bytes: Callable[[Mapping[str, Any]], int]) -> int | None:
        return frame_bytes(self.smallest_frame())

    def trace_growth(self, *, stream: bool) -> float:
        """The frames' samples are kept as one PCM16 WAV, base64, as they arrived (x1); the codes and
        text as JSON values written again (``ESCAPE_GROWTH``); a timestamp and a lag per frame,
        against the smallest frame's JSON."""
        from hls.trace.store import ESCAPE_GROWTH, TIMESTAMP_JSON_BYTES
        if not stream:
            return float(ESCAPE_GROWTH)
        packet = 2 * TIMESTAMP_JSON_BYTES / len(json.dumps(self.smallest_frame(), separators=(",", ":")))
        return max(float(ESCAPE_GROWTH), 2.0, packet)

    def body_schema(self) -> dict:
        frame: dict = {"type": "frame", "index": 0, "audio": "<b64 PCM16 frame>", "text": " Hello",
                       "text_token": 1234}
        if self.return_codec_codes:
            frame["codes"] = [0] * self.codec_groups
        return {"start": self.encode_request(Envelope(request_id="x", contents=[])),
                "audio": {"type": "audio", "index": 0, "audio": "<b64 PCM16 frame>"}, "end": {"type": "end"},
                "frame": frame, "done": {"type": "done"}}

    def brief_section(self, *, path: str, streaming: bool = False) -> str:
        s = self.body_schema()
        codes = (f"\n- `codes`: the {self.codec_groups} ids the model chose at that step (its text token, then "
                 f"its audio codebooks), every one below {self.codec_codebook_size}." if self.return_codec_codes else "")
        return (f"### WEBSOCKET {path}\n"
                f"One full-duplex conversation per websocket session, JSON text messages. Audio both ways is "
                f"raw PCM16 little-endian mono at {self.sample_rate} Hz, base64, in frames of exactly "
                f"{self.frame_samples} samples ({self.frame_sec * 1000:g} ms).\n\n"
                f"The client sends `{json.dumps(s['start'])}`, then one `{json.dumps(s['audio'])}` per frame "
                f"of the user's audio, in real time (frame k at k x {self.frame_sec * 1000:g} ms after the "
                f"first), then `{json.dumps(s['end'])}`.\n\n"
                f"Answer every input frame k with exactly one `{json.dumps(s['frame'])}`, in order: your "
                f"model's next {self.frame_sec * 1000:g} ms of audio and the text it emitted at that step "
                f"(empty when it emitted padding).{codes}\n"
                f"After the last frame is answered, send `{json.dumps(s['done'])}` and close.\n\n"
                f"Latency is measured per frame, from the client sending input frame k to receiving your "
                f"frame k. Also answer `POST {path}` with 400 (empty session): it is the readiness probe.")

    def probe_request(self) -> dict:
        return {"type": "probe"}


class DuplexFrameLagSLO(RequestLatencySLO):
    """Per-session SLO-normalized frame lag: ``r = mean over the session's frames of lag_ms /
    target_ms``, the lag of frame ``k`` being the time from sending input frame ``k`` to receiving
    output frame ``k`` (``DuplexStreamProtocol.decode_session``). A normalizer, as
    ``RequestLatencySLO`` is: ``target_ms`` cancels out of a ``SloLatencyScorer``'s speedup.

    A session's wall time is its audio's duration whatever the server does (the user talks in real
    time), so the session's JCT says nothing; the lag says how far behind the conversation the
    model runs. A session with no recorded lags (failed, or not a duplex reply) gets no ratio, which
    the scorer refuses as it refuses any unanswered request. ``target_ms`` is also the credit bar:
    a session is credited when its mean lag is under it."""

    def describe(self) -> str:
        return f"mean frame lag < {self.target_ms:.0f}ms (per session)"

    @staticmethod
    def _lags(ev) -> "list[float] | None":
        if ev.response is None or ev.error or ev.t_recv is None:
            return None
        lags = (ev.response.output.metadata or {}).get(FRAME_LAG_KEY)
        return [float(x) for x in lags] if lags else None

    def _r(self, ev) -> "float | None":
        lags = self._lags(ev)
        return None if lags is None else (sum(lags) / len(lags)) / self.target_ms

    def _meets(self, ev) -> bool:
        r = self._r(ev)
        return r is not None and r < 1.0


__all__ = ["FRAME_LAG_KEY", "DuplexFrameLagSLO", "DuplexStreamProtocol", "pcm16_b64", "pcm16_samples"]
