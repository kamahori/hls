"""Pinned text, image and codec inference over resident tensors."""

from pathlib import Path
import json

import torch
import transformers

from ..checks import Review
from ..media_shapes import CODECS, ENCODERS
from ..schema import digest
from .capture import file_hash
from .policy import snapshot
from .producer import produce


CODEC_MODELS = {
    "dac_44k": "DacModel",
    "encodec_24k": "EncodecModel",
    "mimi": "MimiModel",
    "xcodec2": "Xcodec2Model",
    "vibevoice_tokenizer": "VibeVoiceAcousticTokenizerModel",
}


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
            self.kind = "image"
            enc = ENCODERS[d.model]
            self.output = enc.output
            self.mean, self.std = (torch.tensor(t)[:, None, None] for t in enc.mean_std)
            cls = (
                transformers.AutoModelForDepthEstimation if self.output == "depth" else transformers.AutoModel
            )
        elif d.unit in {"codec_encode", "codec_decode"}:
            self.kind = "audio"
            self.codec = CODECS[d.model]
            cls = getattr(transformers, CODEC_MODELS[d.model])
            if d.model == "xcodec2":
                self.extractor = transformers.AutoFeatureExtractor.from_pretrained(
                    path, local_files_only=True
                )
        else:
            raise Review("unsupported media boundary")
        if self.kind != "text":
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            self.module = (
                cls.from_pretrained(path, local_files_only=True, dtype=torch.float32).to(device).eval()
            )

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
        return {k: v.cpu() for k, v in self.encode(audio.to(self.device)).items()}

    def encode(self, audio):
        if self.model == "vibevoice_tokenizer":
            z = self.module.encode(audio, sample=False).latents
            return {"latent": z.float().contiguous()}
        if self.model == "xcodec2":
            features = self.extractor(
                [a[0].float().cpu().numpy() for a in audio],
                sampling_rate=self.extractor.sampling_rate,
                return_tensors="pt",
            )
            out = self.module.encode(
                **{
                    k: v.to(self.device)
                    for k, v in features.items()
                    if k in {"input_values", "input_features", "input_features_mask"}
                }
            )
        else:
            options = {"bandwidth": 6.0} if self.model == "encodec_24k" else {}
            out = self.module.encode(audio, **options)
        codes = out.audio_codes if hasattr(out, "audio_codes") else out[0]
        if self.model == "encodec_24k":
            codes = codes[0]  # singleton chunk axis
        return {"codes": codes.long().contiguous()}

    def forward(self, x, *, broken=False):
        if self.kind == "text":
            valid = x["valid"]
            h = self.module(input_ids=x["input_ids"], attention_mask=valid).last_hidden_state
            pooled = h[:, 0] if broken else (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
            return {"embedding": torch.nn.functional.normalize(pooled, dim=-1)}
        if broken:
            x = {k: torch.zeros_like(v) for k, v in x.items()}
        if self.kind == "image":
            if self.output == "embedding":
                y = self.module.get_image_features(pixel_values=x["pixels"])
                y = y.pooler_output if hasattr(y, "pooler_output") else y
            else:
                y = self.module(pixel_values=x["pixels"])
                y = y.predicted_depth if self.output == "depth" else y.last_hidden_state
            return {self.output: y.float().contiguous()}
        if "waveform" in x:
            return self.encode(x["waveform"])
        if self.model == "vibevoice_tokenizer":
            audio = self.module.decode(x["latent"]).audio
        elif self.model == "encodec_24k":
            audio = self.module.decode(x["codes"][None], [None]).audio_values
        else:
            audio = self.module.decode(audio_codes=x["codes"]).audio_values
        return {"waveform": (audio[:, None] if audio.ndim == 2 else audio).float().contiguous()}

    @torch.inference_mode()
    def capture(self, spec, split, files, seed):
        x = self.prepare(spec, files)

        def run(inputs, state, broken=False):
            return self.forward({k: v.to(self.device) for k, v in inputs.items()}, broken=broken)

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
