"""Vision encoder units: one forward of a transformers image model on a batch of images.

One call is ``pixels`` float32 ``[B, 3, R, R]`` (the image already resized and normalized the way
the model's processor does, so the unit is the network alone) to the model's outputs:

- ``features``: an image backbone's last hidden state, float32 ``[B, tokens, D]`` (DINOv2);
- ``embedding``: an image-text model's pooled image embedding, float32 ``[B, D]`` (SigLIP 2);
- ``depth``: a depth model's predicted depth, float32 ``[B, R', R']`` (Depth Anything V2).

Variants (``tensor_wire``): ``reference`` float32 with TF32 off; ``native`` the checkpoint's
precision with TF32 on (the second implementation); ``baseline`` ``native`` compiled with
``torch.compile``; ``control`` the model in bfloat16 for a float32 checkpoint, or with its last
block skipped for a bfloat16 one.
"""

from __future__ import annotations

import torch

try:
    from tasks.megakernels.servers.tensor_wire import Call, set_precision
except ModuleNotFoundError:  # the baseline image
    from tensor_wire import Call, set_precision

#: output name -> how the model is built and read.
TASKS = {"features": "AutoModel", "embedding": "AutoModel", "depth": "AutoModelForDepthEstimation"}


class HFVision:
    def __init__(self, weights: str, *, variant: str = "reference", device: str = "cuda", output: str = "features",
                 compile: bool = True) -> None:
        import transformers

        set_precision(variant)
        self.device = torch.device(device)
        self.output = output
        model = getattr(transformers, TASKS[output]).from_pretrained(weights, local_files_only=True,
                                                                      dtype=torch.float32)
        if output == "embedding" and hasattr(model, "vision_model"):
            self._embed = model.get_image_features
        self.dtype = torch.bfloat16 if variant == "control" else torch.float32
        self.model = model.to(self.device, self.dtype).eval()
        self._fwd = self._forward
        if variant == "baseline" and compile:
            self._fwd = torch.compile(self._forward, dynamic=False)

    def _forward(self, pixels: torch.Tensor) -> torch.Tensor:
        m = self.model
        if self.output == "embedding":
            out = m.get_image_features(pixel_values=pixels)
            return out.pooler_output if hasattr(out, "pooler_output") else out
        if self.output == "depth":
            return m(pixel_values=pixels).predicted_depth
        return m(pixel_values=pixels).last_hidden_state

    def __call__(self, call: Call) -> dict[str, torch.Tensor]:
        x = call.inputs["pixels"].to(self.device, self.dtype)
        try:
            y = self._fwd(x)
        except Exception:  # noqa: BLE001 -- a graph torch.compile cannot build runs eager
            if self._fwd is self._forward:
                raise
            self._fwd = self._forward
            y = self._fwd(x)
        return {self.output: y.float().contiguous()}


__all__ = ["HFVision", "TASKS"]
