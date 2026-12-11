"""The ``codec`` kind on the tensor-step contract: an audio codec's encode or decode of a batch.

A codec bundle is ``<op>_a<seconds>_b<batch>``: one call encodes ``batch`` clips of ``seconds`` of
speech to codes (``enc``), or decodes ``batch`` clips' worth of codes back to waveforms (``dec``).
The codecs transformers 5.17 implements are supported (``CODECS``): DAC 44 kHz, EnCodec 24 kHz
(6 kbps, 8 codebooks), Mimi (all 32 codebooks), X-Codec 2 (one FSQ codebook of 65,536) and the
VibeVoice acoustic tokenizer (a continuous VAE: latents instead of codes, its posterior mean).

**Inputs.** ``enc`` calls carry real speech: LibriSpeech's test sets (the commit
``tasks/multimodal_asr`` reads) joined into one stream in corpus order and cut into windows of
exactly the clip length, resampled from 16 kHz to the codec's rate (soxr), ``batch`` consecutive
windows per call. ``dec`` calls carry codes drawn uniformly at random from the codebooks (or, for
VibeVoice, latents from its standard-normal prior) with a seeded generator at provision time: a
decoder's work does not depend on which codes it is given, and provisioning runs without torch, so
it cannot encode the speech itself. Either way every call has the same static shape.

**Correctness.** ``codes`` must match the float32 reference code for code, up to the mismatch rate
two implementations of the model show (``tolerances.json``); ``audio`` and ``latents`` are held
to calibrated relative errors.

The baseline is the same transformers model compiled with ``torch.compile`` behind
``servers/server_tensor_step.py`` (``tensor_server``); the images are the family's media lock
(torch 2.11 + transformers 5.17), the baseline server copied in (``tensor_media``).

The streaming ``decframe`` configs (Mimi, NeMo nano codec) and the codecs transformers does not
load (SNAC, the NeMo nano codec) stay pending (docs/megakernel-tasks-tensor.md).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from hls.core.faults import DatasetError
from hls.recipes.catalog import SERVER_ENV, ImageSet, Served
from hls.recipes.model import LayerImage
from hls.spec.baseline import Baseline
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.tensor import TensorDecl, TensorStepProtocol
from tasks.megakernels.common import tensor_step as ts
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.manifest import Bundle, ModelCard
from tasks.megakernels.common.serve import FAMILY

IMPL = "tasks.megakernels.servers.unit_codec:HFCodec"


@dataclass(frozen=True)
class Codec:
    """What the dataset and the brief need to know of a codec (checked against its config.json)."""

    model_type: str
    sample_rate: int
    #: Samples per code frame.
    hop: int
    #: Codebooks the encode emits (0 for a continuous tokenizer).
    quantizers: int
    codebook: int
    #: Latent width of a continuous tokenizer.
    latent_dim: int = 0
    note: str = ""
    #: Whether a clip that is not a whole number of frames gets a padded last frame (else it is cut).
    ceil: bool = True
    #: Samples the codec's front end pads a clip with before framing it.
    pad: int = 0


#: Model key -> codec. Only these get the codec blocks; the rest of the section stays pending.
CODECS: dict[str, Codec] = {
    "dac_44k": Codec("dac", 44_100, 512, 9, 1024, note="9 codebooks of 1,024 at 86 frames/s", ceil=False),
    "encodec_24k": Codec("encodec", 24_000, 320, 8, 1024, note="6 kbps: 8 codebooks of 1,024 at 75 frames/s"),
    "mimi": Codec("mimi", 24_000, 1920, 32, 2048, note="32 codebooks of 2,048 at 12.5 frames/s"),
    "xcodec2": Codec("xcodec2", 16_000, 320, 1, 65_536, note="one FSQ codebook of 65,536 at 50 frames/s", pad=320),
    "vibevoice_tokenizer": Codec("vibevoice_acoustic_tokenizer", 24_000, 3200, 0, 0, latent_dim=64,
                                 note="continuous 64-dim latents at 7.5 frames/s", ceil=False),
}

#: LibriSpeech test-clean + test-other (``tasks/multimodal_asr``'s commit of the ESB config).
LIBRISPEECH = ("hf-audio/open-asr-leaderboard", "librispeech", "b6bdcd0beb34f8975dc659796176d88f43aff502")
#: Calls per split (test, dev): fewer when a call is large.
CALLS = {"small": (32, 8), "large": (12, 4)}
#: Provisional budgets: a fixed part and a part per second of audio in the call.
BUDGET_MS, BUDGET_MS_PER_SEC = 5.0, 1.0


def axes_of(bundle: Bundle) -> tuple[str, float, int]:
    op = {"enc": "encode", "dec": "decode"}[str(bundle.axes["op"])]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(bundle.axes["a"]))
    if not m:
        raise ValueError(f"{bundle.key}: not a clip length: {bundle.axes['a']!r}")
    return op, float(m.group(1)), int(bundle.axes.get("b", 1))


def frames(c: Codec, seconds: float) -> int:
    n = round(seconds * c.sample_rate) + c.pad
    return math.ceil(n / c.hop) if c.ceil else n // c.hop


class CodecCallsDataset(ts.TensorCallsDataset):
    """Calls of one codec op on ``batch`` clips of ``seconds`` each (module docstring)."""

    path: str = LIBRISPEECH[0]
    subset: str | None = LIBRISPEECH[1]
    revision: str = LIBRISPEECH[2]
    source_split: str = "test.clean+test.other"
    audio_col: str = "audio"
    op: str
    seconds: float
    batch: int
    sample_rate: int
    hop: int
    quantizers: int
    codebook: int
    latent_dim: int = 0
    #: Code frames a decode call carries.
    frames: int = 0
    #: Rows (calls) built: the splits draw from them.
    n_calls: int = 64

    def corpus(self):
        import numpy as np
        from datasets import Dataset as ArrowDS

        from hls.core.payloads import WireTensor  # noqa: F401  (the rows carry its fields)
        from hls.tensor.codec import encode

        n = round(self.seconds * self.sample_rate)
        rows = []
        if self.op == "encode":
            for i, clips in enumerate(self._windows(n)):
                audio = np.stack(clips)[:, None, :].astype(np.float32)
                rows.append({"session": f"c{i}", "calls": [{"op": "encode", "params": {},
                                                            "inputs": {"audio": encode(audio).model_dump()}}]})
                if len(rows) == self.n_calls:
                    break
        else:
            rng = np.random.default_rng(self.corpus_seed)
            f = self.frames or math.ceil(n / self.hop)
            for i in range(self.n_calls):
                if self.latent_dim:
                    x = encode(rng.standard_normal((self.batch, f, self.latent_dim), dtype=np.float32))
                    name = "latents"
                else:
                    x = encode(rng.integers(0, self.codebook, (self.batch, self.quantizers, f), dtype=np.int64))
                    name = "codes"
                rows.append({"session": f"c{i}", "calls": [{"op": "decode", "params": {},
                                                            "inputs": {name: x.model_dump()}}]})
        if len(rows) < self.n_calls:
            raise DatasetError(f"{self.path}: only {len(rows)} calls of {self.batch} x {self.seconds:g} s")
        return self._indexed(ArrowDS.from_list(rows))

    def _windows(self, n: int):
        """Consecutive *n*-sample windows of the corpus's speech, as one stream, ``batch`` at a time."""
        import numpy as np
        from datasets import Audio, load_dataset

        from hls.core.audio import decode_audio_bytes

        ds = load_dataset(self.path, self.subset, revision=self.revision, split=self.source_split)
        ds = ds.cast_column(self.audio_col, Audio(decode=False))
        buf = np.zeros(0, dtype=np.float32)
        batch: list = []
        for example in ds:
            clip = example[self.audio_col]
            blob = clip.get("bytes")
            if blob is None:
                with open(clip["path"], "rb") as fh:
                    blob = fh.read()
            array, _ = decode_audio_bytes(blob, self.sample_rate)
            buf = np.concatenate([buf, np.asarray(array, dtype=np.float32)])
            while len(buf) >= n:
                batch.append(buf[:n])
                buf = buf[n:]
                if len(batch) == self.batch:
                    yield batch
                    batch = []

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)] if self.op == "encode" else []

    def corpus_id(self) -> str:
        src = (f"{self.path}:{self.subset}@{self.revision}|src={self.source_split}" if self.op == "encode"
               else f"uniform-codes|seed={self.corpus_seed}")
        return (f"codec-calls:{src}|op={self.op}|sec={self.seconds:g}|b={self.batch}|sr={self.sample_rate}"
                f"|hop={self.hop}|q={self.quantizers}|cb={self.codebook}|lat={self.latent_dim}|f={self.frames}"
                f"|n={self.n_calls}")


def unit(card: ModelCard, bundle: Bundle) -> ts.Unit:
    c = CODECS[card.key]
    op, sec, b = axes_of(bundle)
    n = round(sec * c.sample_rate)
    f = frames(c, sec)
    audio = TensorDecl(name="audio", dtype="float32", shape=(b, 1, n if op == "encode" else f * c.hop),
                       doc=f"{b} mono waveform{'s' if b > 1 else ''} at {c.sample_rate:,} Hz, in [-1, 1]")
    if c.latent_dim:
        code = TensorDecl(name="latents", dtype="float32", shape=(b, f, c.latent_dim),
                          doc="the acoustic latents (the encoder's posterior mean; no sampling)")
    else:
        code = TensorDecl(name="codes", dtype="int64", shape=(b, c.quantizers, f),
                          doc=f"codebook indices, {c.quantizers} codebook{'s' if c.quantizers > 1 else ''} "
                              f"of {c.codebook:,}, {f} frames")
    ins, outs = ((audio,), (code,)) if op == "encode" else ((code,), (audio,))
    proto = TensorStepProtocol(inputs=ins, outputs=outs, ops=(op,), stateful=False)
    what = "speech" if op == "encode" else ("codes drawn uniformly from the codebooks" if not c.latent_dim
                                            else "latents drawn from the standard-normal prior")
    desc = (f"`{card.checkpoint.repo}` ({c.model_type}, {c.note}): one call "
            f"{'encodes' if op == 'encode' else 'decodes'} a batch of {b} clip{'s' if b > 1 else ''} of {sec:g} s "
            f"({'waveforms to ' + ('latents' if c.latent_dim else 'codes') if op == 'encode' else ('latents' if c.latent_dim else 'codes') + ' to waveforms'}), "
            f"exactly as the checkpoint's transformers `{'encode' if op == 'encode' else 'decode'}` does"
            + (" with `bandwidth=6.0`" if c.model_type == "encodec" else "")
            + (" with `sample=False`" if c.latent_dim and op == "encode" else "")
            + f". The inputs are {what}.")
    in_bytes = b * (n * 4 if op == "encode" else (f * c.latent_dim * 4 if c.latent_dim else c.quantizers * f * 8))
    out_bytes = b * (n * 4 if op == "decode" else (f * c.latent_dim * 4 if c.latent_dim else c.quantizers * f * 8))
    large = b * sec >= 64
    test, dev = CALLS["large" if large else "small"]
    return ts.Unit(impl=IMPL, kwargs={"op": op}, protocol=proto, description=desc,
                   budgets_ms={op: round(BUDGET_MS + BUDGET_MS_PER_SEC * sec * b, 1)},
                   test_sessions=test, dev_sessions=dev, request_bytes=int(in_bytes * 4 / 3) + 4096,
                   reply_bytes=int(out_bytes * 4 / 3) + 4096, tolerance_key=f"{card.key}/{op}",
                   reference_extra_gib=8)


def supported(card: ModelCard, bundle: Bundle) -> str | None:
    """None when the kind builds *bundle*, else what it waits for."""
    if card.key not in CODECS:
        return (f"codec: a reference for {card.checkpoint.repo} (transformers 5.17 does not load it; its own "
                "package in the reference image)")
    if str(bundle.axes.get("op")) not in ("enc", "dec"):
        return ("codec: streaming decode of one frame per call (a session holding the decoder's streaming state; "
                "the stream_latency scorer)")
    return None


ts.UNITS["codec"] = unit
ts.SUPPORT["codec"] = supported


@BLOCKS.provide("dataset", "codec_clips",
                "CodecCallsDataset: LibriSpeech windows (encode) or seeded uniform codes (decode), a batch per call")
def _dataset(card: ModelCard, bundle: Bundle, p: ts.Plan) -> DataSource:
    c = CODECS[card.key]
    op, sec, b = axes_of(bundle)
    u = p.unit
    total = u.test_sessions + u.dev_sessions
    ds = CodecCallsDataset(op=op, seconds=sec, batch=b, sample_rate=c.sample_rate, hop=c.hop,
                           quantizers=c.quantizers, codebook=c.codebook, latent_dim=c.latent_dim,
                           frames=frames(c, sec), n_calls=int(total * 1.5) + 2)
    return DataSource(dataset=ds, split=SplitSpec(dev=Count(value=u.dev_sessions), test=Count(value=u.test_sessions)))


def tensor_server_baseline(card: ModelCard, bundle: Bundle, p: ts.Plan) -> Baseline:
    return Baseline(image=f"hls-baseline-{bundle.task_id}",
                    serve_command=server_command(p.unit, p.unit.impl.rsplit(".", 1)[-1], p.unit.kwargs))


def server_command(u: ts.Unit, unit: str, kwargs: dict) -> list[str]:
    """``server_tensor_step.py``'s arguments for *u*: the unit, its kwargs and a warm-up call of
    each op at the declared shapes (compilation and graph capture before the first scored call)."""
    import json
    warm = [{"op": op, "inputs": {t.name: {"dtype": t.dtype, "shape": list(t.shape)} for t in u.protocol.inputs
                                  if not t.ops or op in t.ops}}
            for op in u.protocol.ops if all(isinstance(d, int) for t in u.protocol.inputs for d in t.shape)]
    return ["--unit", unit, "--kwargs", json.dumps(kwargs, sort_keys=True, separators=(",", ":")),
            "--warmup", json.dumps(warm, separators=(",", ":"))]


BLOCKS.provide("baseline", "tensor_server",
               "the unit's baseline variant (the model compiled with torch.compile, or the domain's kernels) behind "
               "servers/server_tensor_step.py")(tensor_server_baseline)
ts.BASELINE_NAMES["tensor_server"] = "the checkpoint's own transformers model compiled with `torch.compile`"

#: Files of the baseline server, copied into its image beside each other.
SERVER_FILES = {"/app/server_tensor_step.py": "servers/server_tensor_step.py",
                "/app/tensor_wire.py": "servers/tensor_wire.py",
                "/app/unit_codec.py": "servers/unit_codec.py",
                "/app/unit_vision.py": "servers/unit_vision.py",
                "/app/unit_moe.py": "servers/unit_moe.py"}


def tensor_images(lock: str = "media-reference.txt", name: str = "megakernels-tensor-baseline") -> ImageSet:
    """The baseline server on *lock*, and the media reference image for the oracle."""
    baseline = LayerImage(name=name, parent="cuda", pip_lock=lock, owner=FAMILY, server=True,
                          files=SERVER_FILES, env=SERVER_ENV)
    reference = LayerImage(name="megakernels-media-reference", parent="cuda", pip_lock="media-reference.txt",
                           owner=FAMILY, server=True, env=SERVER_ENV)
    return ImageSet(layer="s-a-tf-5-13-1",
                    baseline=Served(image=baseline, entrypoint=["python", "/app/server_tensor_step.py"]),
                    reference=reference)


@BLOCKS.provide("images", "tensor_media",
                "tasks/megakernels/locks/media-reference: torch 2.11 + transformers 5.17 for the oracle and the "
                "tensor-step baseline server")
def _images(card: ModelCard, bundle: Bundle, p: ts.Plan) -> ImageSet:
    return tensor_images()


__all__ = ["CODECS", "Codec", "CodecCallsDataset", "IMPL", "LIBRISPEECH", "SERVER_FILES", "axes_of", "server_command", "frames",
           "tensor_images", "tensor_server_baseline", "unit"]
