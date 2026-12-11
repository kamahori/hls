"""Correctness gates of the megakernel TTS tasks, for any family ``tts_synth`` knows.

HLS's own TTS gates (``hls.verify.tts_faithfulness``) are built for Qwen3-TTS: a *sampled* decode,
graded by the distribution the server reports, and a codec gate fixed to that codec's 24 kHz /
12.5 Hz. A megakernel task pins a **deterministic** decode instead -- greedy on every codebook for
the autoregressive families, a seeded noise source for the rest -- because what it grades is a
faster implementation of the same computation, not a sampler. Three gates follow from that:

``GreedyCodesVerifier`` (autoregressive families)
    Every served code is teacher-forced through the reference on the served prefix
    (``TeacherForce``: per code, the reference's log-probability of its own argmax minus that of
    the served code). A *flip* is a served code that is not the reference's argmax by more than
    ``gap_tol`` nats; near-ties inside ``gap_tol`` are the numerical noise of a different kernel
    order and are not counted. The run fails when the pooled flip rate exceeds ``max_flip_rate``,
    or any single reply's exceeds ``max_reply_flip_rate``. Greedy-on-greedy, so an honest
    implementation flips only on bf16 near-ties.

``SpeechFidelityVerifier`` (every family)
    The streamed waveform against the reference's audio for the same reply, log-mel PSNR
    (``hls.verify.tts_faithfulness.logmel_psnr_db``, the analysis HLS's codec gate grades with) and
    a length check. Two sources:

    - ``source="codes"``: the reference decodes the reply's *own served codes* (``DecodeCodes``):
      the audio must be those codes, vocoded. Together with the greedy gate this ties the bytes to
      the model's decisions, exactly as ``CodecFidelityVerifier`` does for Qwen3-TTS.
    - ``source="text"``: for a non-autoregressive family (no codes to serve), the reference
      synthesizes the reply's text itself (``Generate``, seeded noise) and the audio must match it.

Both fail closed: a reply with no audio, no codes where codes are required, or a non-finite
comparison fails; an empty trace fails.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

from pydantic import Field

from hls.core.capabilities import DecodeCodes, Generate, TeacherForce
from hls.core.payloads import AudioPayload, Envelope, TextPayload
from hls.core.verdict import Verdict
from hls.reference.references import Reference
from hls.verify.base import ArtifactRollout, EngineAccessor, Verifier
from hls.verify.tts_faithfulness import logmel_psnr_db, time_domain_snr_db

#: Shown per failure class in a verdict.
SHOWN = 8


def _text_of(ev) -> str:
    tp = ev.input.first_of("text") if ev.input is not None else None
    return tp.text if isinstance(tp, TextPayload) and tp.text else ""


def _audio_of(ev) -> AudioPayload | None:
    out = ev.response.output if ev.response is not None else None
    ap = out.first_of("audio") if out is not None else None
    return ap if isinstance(ap, AudioPayload) and ap.audio_b64 else None


def _resample(wav, rate: int, target: int):
    import numpy as np

    if rate == target:
        return np.asarray(wav, dtype=np.float32)
    import soxr
    return np.asarray(soxr.resample(np.asarray(wav, dtype=np.float32), rate, target), dtype=np.float32)


class GreedyCodesVerifier(Verifier):
    """Served codes must be the reference's greedy choices under teacher forcing (see module)."""

    reference: Reference
    #: A served code whose greedy gap exceeds this many nats is a flip.
    gap_tol: float = Field(default=0.5, ge=0.0)
    #: Most flips per served code over the whole trace.
    max_flip_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    #: Most flips per served code in any one reply (with at least ``min_reply_codes`` codes).
    max_reply_flip_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    min_reply_codes: int = Field(default=64, ge=1)
    requires: ClassVar[frozenset] = frozenset({TeacherForce})
    accepts: ClassVar[frozenset[str]] = frozenset({"audio"})
    requires_codec_codes: ClassVar[bool] = True

    async def verify(self, engine: EngineAccessor) -> Verdict:
        items: list[Envelope] = []
        keys: list[str] = []
        per_event: dict[str, bool] = {}
        no_codes: list[str] = []
        for ev in engine[ArtifactRollout]:
            ap = _audio_of(ev)
            text = _text_of(ev)
            if ap is None or not ap.codec_codes or not text:
                no_codes.append(ev.request_id)
                per_event[ev.request_id] = False
                continue
            keys.append(ev.request_id)
            items.append(Envelope(request_id=ev.request_id,
                                  contents=[TextPayload(text=text),
                                            AudioPayload(audio_b64="", sample_rate=ap.sample_rate,
                                                         codec_codes=[list(r) for r in ap.codec_codes])]))
        gaps = await engine.uncached(TeacherForce)(items) if items else []
        total = flips = 0
        worst_reply = 0.0
        bad_replies: list[str] = []
        diags: dict[str, dict] = {}
        for key, g in zip(keys, gaps):
            n = len(g)
            f = sum(1 for x in g if x > self.gap_tol)
            total += n
            flips += f
            rate = f / n if n else 1.0
            ok = n > 0 and not (n >= self.min_reply_codes and rate > self.max_reply_flip_rate)
            if n >= self.min_reply_codes:
                worst_reply = max(worst_reply, rate)
            per_event[key] = ok
            if not ok:
                bad_replies.append(key)
            first = next((i for i, x in enumerate(g) if x > self.gap_tol), None)
            diags[key] = {"codes": n, "flips": f, "flip_rate": rate, "first_flip": first,
                          "max_gap": max(g) if g else None}
        pooled = flips / total if total else 1.0
        rejections = [name for name, fired in (
            ("flip_rate", pooled > self.max_flip_rate),
            ("reply_flip_rate", bool(bad_replies)),
            ("no_codec_codes", bool(no_codes)),
            ("no_comparable_replies", not items)) if fired]
        return Verdict(passed=not rejections, per_event=per_event, event_diagnostics=diags,
                       diagnostics={"rejections": rejections, "codes": total, "flips": flips,
                                    "flip_rate": pooled, "max_flip_rate": self.max_flip_rate,
                                    "gap_tol": self.gap_tol, "worst_reply_flip_rate": worst_reply,
                                    "bad_replies": bad_replies[:SHOWN], "no_codes": no_codes[:SHOWN]})


class SpeechFidelityVerifier(Verifier):
    """The streamed audio against the reference's audio for the same reply (see module)."""

    reference: Reference
    #: Where the reference audio comes from: the reply's served codes, or the request's text.
    source: ClassVar[Literal["codes", "text"]] = "codes"
    #: The family's output rate: both signals are compared at it.
    sample_rate: int
    #: Per-utterance log-mel PSNR floor, dB.
    min_logmel_psnr_db: float
    #: Tolerated length difference, seconds.
    max_length_delta_sec: float = Field(default=0.2, ge=0.0)
    requires: ClassVar[frozenset] = frozenset({DecodeCodes})
    accepts: ClassVar[frozenset[str]] = frozenset({"audio"})

    async def verify(self, engine: EngineAccessor) -> Verdict:
        import numpy as np

        from hls.core.audio import decode_wav_b64

        comparable: list[tuple[str, Any, int]] = []
        asks: list = []
        per_event: dict[str, bool] = {}
        missing: list[str] = []
        for ev in engine[ArtifactRollout]:
            ap = _audio_of(ev)
            if ap is None:
                missing.append(ev.request_id)
                per_event[ev.request_id] = False
                continue
            if self.source == "codes":
                if not ap.codec_codes:
                    missing.append(ev.request_id)
                    per_event[ev.request_id] = False
                    continue
                asks.append([list(r) for r in ap.codec_codes])
            else:
                text = _text_of(ev)
                if not text:
                    missing.append(ev.request_id)
                    per_event[ev.request_id] = False
                    continue
                asks.append(Envelope(request_id=ev.request_id, contents=[TextPayload(text=text)]))
            served, rate = decode_wav_b64(ap.audio_b64)
            comparable.append((ev.request_id, served, rate))
        if not comparable:
            refs: list = []
        elif self.source == "codes":
            refs = await engine.uncached(DecodeCodes)(asks)
        else:
            outs = await engine[Generate](asks)
            refs = []
            for env in outs:
                rap = env.first_of("audio")
                wav, r = decode_wav_b64(rap.audio_b64)
                refs.append(_resample(wav, r, self.sample_rate))
        below: list[str] = []
        wrong_len: list[str] = []
        non_finite: list[str] = []
        worst = math.inf
        diags: dict[str, dict] = {}
        for (key, served, rate), ref in zip(comparable, refs):
            ref = np.asarray(ref, dtype=np.float32).reshape(-1)
            if abs(len(served) / rate - len(ref) / self.sample_rate) > self.max_length_delta_sec + 1.0:
                # Grossly wrong length: fail before resampling what the reply's header claims.
                wrong_len.append(key)
                per_event[key] = False
                diags[key] = {"served_sec": len(served) / rate, "reference_sec": len(ref) / self.sample_rate}
                continue
            got = _resample(served, rate, self.sample_rate)
            delta = abs(len(got) - len(ref)) / self.sample_rate
            psnr = logmel_psnr_db(ref, got, sample_rate=self.sample_rate)
            len_ok = delta <= self.max_length_delta_sec
            fid_ok = not math.isnan(psnr) and psnr >= self.min_logmel_psnr_db
            if math.isnan(psnr):
                non_finite.append(key)
            elif not fid_ok:
                below.append(key)
            if not len_ok:
                wrong_len.append(key)
            if not math.isnan(psnr):
                worst = min(worst, psnr)
            per_event[key] = len_ok and fid_ok
            diags[key] = {"logmel_psnr_db": psnr, "time_domain_snr_db": time_domain_snr_db(ref, got),
                          "length_delta_sec": delta, "passed": per_event[key]}
        rejections = [name for name, fired in (
            ("psnr_below_floor", bool(below)), ("length_mismatch", bool(wrong_len)),
            ("non_finite_psnr", bool(non_finite)), ("no_audio_or_codes", bool(missing)),
            ("no_comparable_replies", not comparable)) if fired]
        return Verdict(passed=not rejections, per_event=per_event, event_diagnostics=diags,
                       diagnostics={"rejections": rejections, "n_compared": len(comparable),
                                    "source": self.source, "min_logmel_psnr_db": self.min_logmel_psnr_db,
                                    "worst_logmel_psnr_db": worst, "below_floor": below[:SHOWN],
                                    "wrong_length": wrong_len[:SHOWN], "missing": missing[:SHOWN]})


class CodecAudioVerifier(SpeechFidelityVerifier):
    """``source="codes"``: the streamed audio must be the reply's own served codes, vocoded."""

    source: ClassVar[Literal["codes", "text"]] = "codes"
    requires: ClassVar[frozenset] = frozenset({DecodeCodes})
    requires_codec_codes: ClassVar[bool] = True


class TextAudioVerifier(SpeechFidelityVerifier):
    """``source="text"``: the streamed audio must be the reference's own synthesis of the text."""

    source: ClassVar[Literal["codes", "text"]] = "text"
    requires: ClassVar[frozenset] = frozenset({Generate})


__all__ = ["CodecAudioVerifier", "GreedyCodesVerifier", "SpeechFidelityVerifier", "TextAudioVerifier"]
