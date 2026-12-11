"""Greedy answers of multimodal checkpoints that ship their own modeling code (``trust_remote_code``).

Used by the reference engine (``tasks/megakernels/common/chat_remote.py``) and by the batching
transformers baseline (``server_hf_chat.py``), so the oracle and that baseline prompt and decode a model
identically. The code runs from the provisioned snapshot itself (``local_files_only``; the role sets
``HF_HUB_OFFLINE``), at the snapshot's pinned commit: nothing is fetched at load.

Routed by the checkpoint's ``model_type``:

- ``florence2`` (Microsoft Florence-2): the request's text is the task prompt (``<CAPTION>``, ``<OD>``,
  ``<OCR>``, ...), the image is the input; greedy ``generate`` (one beam, where the model card's example
  uses three), and the answer is the decoded sequence with its location tokens and without ``<s>``,
  ``</s>`` and padding.
- ``deepseek_vl_v2`` (DeepSeek-OCR): the checkpoint's own ``infer`` (its image tiling, prompt format and
  greedy ``generate`` with its ``no_repeat_ngram_size``), one prompt at a time, with ``<image>\n`` before the
  request's text and the request's token cap in place of its 8,192; ``options`` choose the resolution mode
  (``base``: one 1024x1024 view; ``tiled``, the model card's "Gundam": a 1024 view plus 640 tiles).

The image these run in pins the transformers its code was written for (``locks/chat-remote-legacy``).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

#: Model types this module answers for.
MODEL_TYPES = ("florence2", "deepseek_vl_v2")
#: DeepSeek-OCR's resolution modes: (base_size, image_size, crop_mode).
DEEPSEEK_OCR_MODES = {"base": (1024, 1024, False), "tiled": (1024, 640, True)}


def model_type(src: str) -> str:
    return str(json.loads((Path(src) / "config.json").read_text()).get("model_type", ""))


def decode_image(image_b64: str):
    from PIL import Image  # type: ignore[import-untyped]

    return Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")


class Answerer:
    """``answer(prompts, max_new)``: a batch of (images, text) prompts -> greedy answers."""

    def __init__(self, src: str, device: str | None = None, mode: str | None = None) -> None:
        import torch  # type: ignore[import-untyped]
        from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer  # type: ignore[import-untyped]

        self.kind = model_type(src)
        if self.kind not in MODEL_TYPES:
            raise ValueError(f"{src}: no remote-code route for model type {self.kind!r}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mode = mode
        if self.kind == "deepseek_vl_v2":
            if mode not in DEEPSEEK_OCR_MODES:
                raise ValueError(f"DeepSeek-OCR needs a mode among {sorted(DEEPSEEK_OCR_MODES)}, got {mode!r}")
            # Its infer() moves tensors to CUDA itself: this route needs a GPU.
            self.tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=True, local_files_only=True)
            self.model = AutoModel.from_pretrained(src, trust_remote_code=True, local_files_only=True,
                                                   use_safetensors=True, torch_dtype=torch.bfloat16).cuda().eval()
            return
        self.model = AutoModelForCausalLM.from_pretrained(src, trust_remote_code=True, local_files_only=True,
                                                          torch_dtype="auto").to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(src, trust_remote_code=True, local_files_only=True)

    def _deepseek_ocr(self, image, text: str, max_new: int) -> str:
        import tempfile

        base_size, image_size, crop = DEEPSEEK_OCR_MODES[self.mode]  # type: ignore[index]
        generate = self.model.generate

        def capped(*args, **kwargs):  # infer() hard-codes max_new_tokens=8192: hold it to the request's cap
            return generate(*args, **{**kwargs, "max_new_tokens": max_new})

        self.model.generate = capped
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = f"{tmp}/page.png"
                image.save(path)
                return str(self.model.infer(self.tokenizer, prompt="<image>\n" + text, image_file=path, output_path=tmp,
                                            base_size=base_size, image_size=image_size, crop_mode=crop,
                                            save_results=False, test_compress=False, eval_mode=True)).strip()
        finally:
            self.model.generate = generate

    def answer(self, prompts: list[tuple[list, str]], max_new: int) -> list[str]:
        import torch  # type: ignore[import-untyped]

        if self.kind == "deepseek_vl_v2":
            return [self._deepseek_ocr(imgs[0], text, max_new) for imgs, text in prompts]

        images = [imgs[0] for imgs, _ in prompts]
        texts = [text for _, text in prompts]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        with torch.inference_mode():
            out = self.model.generate(input_ids=inputs["input_ids"].to(self.device),
                                      pixel_values=inputs["pixel_values"].to(self.device, self.model.dtype),
                                      max_new_tokens=max_new, do_sample=False, num_beams=1)
        decoded = self.processor.batch_decode(out, skip_special_tokens=False)
        return [clean(d, self.processor.tokenizer) for d in decoded]


def clean(text: str, tokenizer) -> str:
    """A decoded sequence without its start, end and padding tokens (location tokens stay)."""
    for tok in {tokenizer.bos_token, tokenizer.eos_token, tokenizer.pad_token, "<s>", "</s>", "<pad>"} - {None}:
        text = text.replace(tok, "")
    return text.strip()


__all__ = ["MODEL_TYPES", "Answerer", "clean", "decode_image", "model_type"]
