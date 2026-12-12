"""Reuse original encoders and codecs for native and reference captures."""

from pathlib import Path
import json

import torch
import transformers

from ..checks import Review
from ..schema import digest
from .capture import file_hash
from .policy import snapshot
from .producer import produce


class Media:
    def __init__(self, d, hub, device):
        self.checkpoint = d.checkpoint
        path = snapshot(hub, d.checkpoint)
        self.device = device
        self.model = d.model
        self.weights = digest(
            {
                str(p.relative_to(path)): file_hash(p)
                for p in sorted(path.rglob("*"))
                if p.suffix in {".json", ".safetensors", ".model", ".txt"}
            }
        )
        if self.model == "minilm_l6":
            self.kind = "text"
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.module = (
                transformers.AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32)
                .to(device)
                .eval()
            )
            if not json.loads((path / "1_Pooling/config.json").read_text())["pooling_mode_mean_tokens"]:
                raise Review("unverified pooling")
        elif d.unit == "vision_forward":
            from tasks.megakernels.common.vision import ENCODERS
            from tasks.megakernels.servers.unit_vision import HFVision

            self.kind = "image"
            enc = ENCODERS[d.model]
            self.mean, self.std = (torch.tensor(t)[:, None, None] for t in enc.mean_std)
            self.unit = HFVision(str(path), variant="reference", device=device, output=enc.output)
        elif d.unit in {"codec_encode", "codec_decode"}:
            from tasks.megakernels.common.codec import CODECS
            from tasks.megakernels.servers.unit_codec import HFCodec

            self.kind = "audio"
            self.codec = CODECS[d.model]
            self.unit = HFCodec(str(path), variant="reference", device=device)
        else:
            raise Review("unsupported media boundary")

    def bindings(self, d):
        v = {"$config.precision": "fp32", "$graph.activations": "fp32"}
        if self.kind == "text":
            v["$config.embedding_width"] = self.module.config.hidden_size
        return {k: v[k] for k in d.bindings}

    def evidence(self, d, dataset):
        return dict(
            producer=file_hash(Path(__file__)),
            weights=self.weights,
            graph=d.precision.graph,
            runtime=dict(
                torch=str(torch.__version__),
                transformers=transformers.__version__,
                device=torch.cuda.get_device_name() if self.device.startswith("cuda") else self.device,
            ),
            dataset=dataset,
        )

    def decode(self, spec, path):
        import numpy as np

        if self.kind == "image":
            from PIL import Image

            r = spec["inputs"]["pixels"][-1]
            with Image.open(path) as src:
                im = src.convert("RGB")
                scale = r / min(im.size)
                im = im.resize(tuple(max(r, round(v * scale)) for v in im.size), Image.Resampling.BICUBIC)
                i, j = (im.width - r) // 2, (im.height - r) // 2
                t = torch.from_numpy(np.array(im.crop((i, j, i + r, j + r)))).permute(2, 0, 1) / 255.0
                return (t - self.mean) / self.std
        if self.kind == "audio":
            import soundfile
            import soxr

            raw, hz = soundfile.read(path, dtype="float32", always_2d=True)
            samples = soxr.resample(raw.mean(axis=1), hz, self.codec.sample_rate)
            return torch.from_numpy(samples)
        return path.read_text()

    def prepare(self, spec, files):
        if self.kind == "text":
            _, b, n = spec["inputs"]["input_ids"]
            if len(files) < b:
                raise Review("need a distinct document per row")
            text = [self.decode(spec, p)[: n * 12] for _, p in files[:b]]
            ids = self.tokenizer(
                text, max_length=n, truncation=True, padding="max_length", return_tensors="pt"
            )
            return {"input_ids": ids.input_ids, "valid": ids.attention_mask.bool()}
        b = spec["workload"]["batch"]
        if self.kind == "image":
            if len(files) < b:
                raise Review("need a distinct image per row")
            return {"pixels": torch.stack([self.decode(spec, p) for _, p in files[:b]])}
        n = (spec["inputs"] | spec["outputs"])["waveform"][-1]
        parts = []
        total = 0
        for _, p in files:
            parts.append(self.decode(spec, p))
            total += len(parts[-1])
            if total >= b * n:
                break
        if total < b * n:
            raise Review("insufficient disjoint audio")
        audio = torch.cat(parts)[: b * n].reshape(b, 1, n)
        if spec["unit"] == "codec_encode":
            return {"waveform": audio}
        # Always take decoder inputs from a real encoder invocation.
        return self.codec_call("encode", {"waveform": audio})

    def codec_call(self, op, x):
        from tasks.megakernels.servers.tensor_wire import Call

        aliases = {"waveform": "audio", "latent": "latents"}
        inv = {v: k for k, v in aliases.items()}
        y = self.unit(Call("reference", 0, op, True, {aliases.get(k, k): v for k, v in x.items()}))
        return {inv.get(k, k): v.cpu() for k, v in y.items()}

    @torch.inference_mode()
    def capture(self, spec, split, files, seed):
        from tasks.megakernels.servers.tensor_wire import Call

        x = self.prepare(spec, files)

        def run(inputs, state, broken=False):
            if self.kind == "text":
                valid = inputs["valid"].to(self.device)
                out = self.module(input_ids=inputs["input_ids"].to(self.device), attention_mask=valid)
                h = out.last_hidden_state
                pooled = h[:, 0] if broken else (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
                return {"embedding": torch.nn.functional.normalize(pooled, dim=-1)}
            if broken:
                inputs = {k: torch.zeros_like(v) for k, v in inputs.items()}
            if self.kind == "image":
                return self.unit(Call("reference", 0, "forward", True, inputs))
            return self.codec_call(spec["unit"].removeprefix("codec_"), inputs)

        def native(inputs, state):
            # Preserve the checkpoint precision. Exercise the normal PyTorch backend.
            return run(inputs, state)

        def gold(inputs, state):
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                return run(inputs, state)

        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        fault = {
            "embed": "wrong_pooling",
            "vision_forward": "blank_image",
            "codec_encode": "mute_audio",
            "codec_decode": "wrong_code",
        }[spec["unit"]]
        return produce(
            spec,
            split,
            [h for h, _ in files],
            seed,
            [x],
            native=native,
            gold=gold,
            mutants={fault: lambda inputs, state: run(inputs, state, True)},
        )
