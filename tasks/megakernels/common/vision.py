"""The ``vision`` kind on the tensor-step contract: an image encoder's forward on a batch of images.

A vision bundle is ``r<R>_b<B>``: one call runs ``B`` images of ``R`` x ``R`` pixels through the
network. Supported (``ENCODERS``): DINOv2-L (the backbone's last hidden state), SigLIP 2 So400m
(the pooled image embedding) and Depth Anything V2 Small (the predicted depth map) -- transformers
models whose output is a deterministic function of the pixels, so the per-output tolerance against
the float32 oracle is the domain check (these bundles keep ``tensor_tolerance`` alone).

**Inputs.** Real photos: VQAv2's validation images (COCO; the commit the chat kind reads), each
resized so its shorter side is ``R`` (bicubic), center-cropped to ``R`` x ``R`` and normalized with
the model's processor mean and std at provision time (numpy and Pillow only), so the call carries
the tensor the network takes and the unit is the network alone.

The baseline is the transformers model compiled with ``torch.compile`` (``tensor_server``), on the
media lock (``tensor_media``). The detection, segmentation and video models of the section (RT-DETR
v2, SAM 2.1, V-JEPA 2) stay pending.
"""

from __future__ import annotations

from dataclasses import dataclass

from hls.core.faults import DatasetError
from hls.spec.datasource import Count, DataSource, SplitSpec
from hls.tensor import TensorDecl, TensorStepProtocol
from tasks.megakernels.common import tensor_step as ts
from tasks.megakernels.common.blocks import BLOCKS
from tasks.megakernels.common.chat import VQAV2
from tasks.megakernels.common.manifest import Bundle, ModelCard

IMPL = "tasks.megakernels.servers.unit_vision:HFVision"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


@dataclass(frozen=True)
class Encoder:
    output: str
    mean_std: tuple
    #: Output shape per image, as a function of the resolution.
    patch: int
    dim: int
    note: str


ENCODERS: dict[str, Encoder] = {
    "dinov2_large": Encoder("features", IMAGENET, 14, 1024, "ViT-L/14: the CLS token and one token per 14x14 patch"),
    "siglip2_so400m": Encoder("embedding", HALF, 14, 1152, "So400m/14 vision tower: the pooled image embedding"),
    "depth_anything_v2_s": Encoder("depth", IMAGENET, 14, 0, "ViT-S/14 + DPT head: relative depth per pixel"),
}
#: Calls per split (test, dev).
CALLS = {"small": (32, 8), "large": (12, 4)}
#: Provisional budgets: a fixed part and a part per megapixel in the call.
BUDGET_MS, BUDGET_MS_PER_MPIX = 3.0, 2.0


def axes_of(bundle: Bundle) -> tuple[int, int]:
    return int(bundle.axes["r"]), int(bundle.axes.get("b", 1))


def out_decl(e: Encoder, r: int, b: int) -> TensorDecl:
    n = (r // e.patch) ** 2
    if e.output == "features":
        return TensorDecl(name="features", dtype="float32", shape=(b, n + 1, e.dim),
                          doc="the last hidden state (after the final layer norm): CLS, then the patch tokens")
    if e.output == "embedding":
        return TensorDecl(name="embedding", dtype="float32", shape=(b, e.dim),
                          doc="the pooled image embedding (`get_image_features`)")
    return TensorDecl(name="depth", dtype="float32", shape=(b, r, r), doc="the predicted relative depth")


class ImageCallsDataset(ts.TensorCallsDataset):
    """Calls of ``batch`` preprocessed photos of ``resolution`` pixels (module docstring)."""

    path: str = VQAV2["path"]
    revision: str = VQAV2["revision"]
    source_split: str = VQAV2["source_split"]
    data_files: tuple[str, ...] = VQAV2["data_files"]
    image_col: str = "image"
    resolution: int
    batch: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    n_calls: int = 64

    def corpus(self):
        import io

        import numpy as np
        from datasets import Dataset as ArrowDS
        from datasets import Image as HFImage
        from datasets import load_dataset
        from PIL import Image

        from hls.tensor.codec import encode

        files = [f"hf://datasets/{self.path}@{self.revision}/{f}" for f in self.data_files]
        ds = load_dataset("parquet", data_files={self.source_split: files}, split=self.source_split)
        ds = ds.cast_column(self.image_col, HFImage(decode=False))
        r = self.resolution
        mean, std = np.array(self.mean, np.float32)[:, None, None], np.array(self.std, np.float32)[:, None, None]
        seen: set[bytes] = set()
        batch, rows = [], []
        for ex in ds:
            blob = ex[self.image_col]["bytes"]
            if blob in seen:
                continue
            seen.add(blob)
            img = Image.open(io.BytesIO(blob)).convert("RGB")
            s = r / min(img.size)
            img = img.resize((max(r, round(img.width * s)), max(r, round(img.height * s))), Image.BICUBIC)
            left, top = (img.width - r) // 2, (img.height - r) // 2
            img = img.crop((left, top, left + r, top + r))
            x = (np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
            batch.append(x)
            if len(batch) == self.batch:
                rows.append({"session": f"c{len(rows)}", "calls": [{"op": "forward", "params": {},
                             "inputs": {"pixels": encode(np.stack(batch).astype(np.float32)).model_dump()}}]})
                batch = []
                if len(rows) == self.n_calls:
                    break
        if len(rows) < self.n_calls:
            raise DatasetError(f"{self.path}: only {len(rows)} calls of {self.batch} distinct images")
        return self._indexed(ArrowDS.from_list(rows))

    def hub_revisions(self) -> list[tuple[str, str]]:
        return [(self.path, self.revision)]

    def corpus_id(self) -> str:
        return (f"image-calls:{self.path}@{self.revision}|files={','.join(self.data_files)}|r={self.resolution}"
                f"|b={self.batch}|mean={self.mean}|std={self.std}|n={self.n_calls}")


def unit(card: ModelCard, bundle: Bundle) -> ts.Unit:
    e = ENCODERS[card.key]
    r, b = axes_of(bundle)
    pixels = TensorDecl(name="pixels", dtype="float32", shape=(b, 3, r, r),
                        doc=f"{b} RGB image{'s' if b > 1 else ''}, resized and center-cropped to {r}x{r}, "
                            f"normalized with mean {e.mean_std[0]} and std {e.mean_std[1]}")
    out = out_decl(e, r, b)
    proto = TensorStepProtocol(inputs=(pixels,), outputs=(out,), ops=("forward",))
    desc = (f"`{card.checkpoint.repo}` ({e.note}): one call is one forward of the network on {b} photo"
            f"{'s' if b > 1 else ''} at {r}x{r}, exactly as the checkpoint's transformers model computes "
            f"`{out.name}` from `pixel_values`.")
    in_bytes = b * 3 * r * r * 4
    import math
    out_bytes = 4 * math.prod(d for d in out.shape if isinstance(d, int))
    large = b * r * r >= 64 * 224 * 224
    test, dev = CALLS["large" if large else "small"]
    return ts.Unit(impl=IMPL, kwargs={"output": e.output}, protocol=proto, description=desc,
                   budgets_ms={"forward": round(BUDGET_MS + BUDGET_MS_PER_MPIX * b * r * r / 1e6, 1)},
                   test_sessions=test, dev_sessions=dev, request_bytes=int(in_bytes * 4 / 3) + 4096,
                   reply_bytes=int(out_bytes * 4 / 3) + 4096, tolerance_key=f"{card.key}/forward",
                   reference_extra_gib=8)


def supported(card: ModelCard, bundle: Bundle) -> str | None:
    if card.key not in ENCODERS:
        return (f"vision: a unit for {card.checkpoint.repo} (detection, promptable segmentation or video: its inputs "
                "and outputs are not one image batch to one tensor)")
    return None


ts.UNITS["vision"] = unit
ts.SUPPORT["vision"] = supported


@BLOCKS.provide("dataset", "image_batches",
                "ImageCallsDataset: VQAv2 photos resized, cropped and normalized at provision, a batch per call")
def _dataset(card: ModelCard, bundle: Bundle, p: ts.Plan) -> DataSource:
    e = ENCODERS[card.key]
    r, b = axes_of(bundle)
    u = p.unit
    ds = ImageCallsDataset(resolution=r, batch=b, mean=e.mean_std[0], std=e.mean_std[1],
                           n_calls=int((u.test_sessions + u.dev_sessions) * 1.5) + 2)
    return DataSource(dataset=ds, split=SplitSpec(dev=Count(value=u.dev_sessions), test=Count(value=u.test_sessions)))


__all__ = ["ENCODERS", "Encoder", "IMPL", "ImageCallsDataset", "supported", "unit"]
