"""Pinned embedding and AudioSet adapters for the pilot."""

import json
from pathlib import Path

import torch
import transformers

from ..checks import Review
from ..schema import digest
from ..provision.capture import file_hash
from ..provision.media import Media
from ..provision.policy import snapshot
from ..provision.producer import produce


class Extended(Media):
    def __init__(self, d, hub, device):
        path = snapshot(hub, d.checkpoint)
        self.model, self.device, self.checkpoint = d.model, device, d.checkpoint
        self.weights = digest(
            {
                str(p.relative_to(path)): file_hash(p)
                for p in path.rglob("*")
                if p.suffix in {".json", ".safetensors", ".model", ".txt"}
            }
        )
        if d.model == "qwen3_embedding_06b" and d.precision.weights == "$config.precision":
            self.kind = "text"
            if not json.loads((path / "1_Pooling/config.json").read_text())["pooling_mode_lasttoken"]:
                raise Review("expected last-token pooling")
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.tokenizer.padding_side = "right"
            self.module = (
                transformers.AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
                .to(device)
                .eval()
            )
            self.oracle = (
                transformers.AutoModel.from_pretrained(path, dtype=torch.float32, local_files_only=True)
                .to(device)
                .eval()
            )
        elif d.key == "ast_audioset.a10s_b1.audio_forward":
            self.kind = "ast"
            self.processor = transformers.ASTFeatureExtractor.from_pretrained(path, local_files_only=True)
            self.module = (
                transformers.AutoModelForAudioClassification.from_pretrained(
                    path, local_files_only=True, dtype=torch.float32
                )
                .to(device)
                .eval()
            )
        else:
            raise Review("unsupported extra adapter")

    def bindings(self, d):
        if self.kind == "text":
            v = {
                "$config.precision": "bf16",
                "$graph.activations": "bf16",
                "$config.embedding_width": self.module.config.hidden_size,
            }
        else:
            v = {
                "$config.precision": "fp32",
                "$graph.activations": "fp32",
                "$fixture.samples": 160000,
                "$config.classes": self.module.config.num_labels,
            }
        return {k: v[k] for k in d.bindings}

    def evidence(self, d, dataset):
        return super().evidence(d, dataset) | {"producer": file_hash(Path(__file__))}

    def prepare(self, spec, files):
        if self.kind == "text":
            # Source files may share a boilerplate copyright header. Draw a body window
            # from each document, using its content hash before tokenization.
            _, b, n = spec["inputs"]["input_ids"]
            if len(files) < b:
                raise Review("one source document per row required")
            texts = []
            for sha, path in files[:b]:
                body = path.read_text()
                start = int(sha[:12], 16) % max(1, len(body) - n * 12)
                texts.append(body[start : start + n * 12])
            ids = self.tokenizer(
                texts, max_length=n, truncation=True, padding="max_length", return_tensors="pt"
            )
            return {"input_ids": ids.input_ids, "valid": ids.attention_mask.bool()}
        import soundfile
        import soxr

        parts = []
        for _, path in files:
            raw, hz = soundfile.read(path, dtype="float32", always_2d=True)
            parts.append(torch.from_numpy(soxr.resample(raw.mean(axis=1), hz, 16000)))
        waveform = torch.cat(parts)[:160000].reshape(1, -1)
        if waveform.numel() != 160000:
            raise Review("insufficient speech for AST")
        return {"waveform": waveform, "lengths": torch.tensor([160000], dtype=torch.int32)}

    def forward(self, x, gold=False, broken=False):
        if self.kind == "text":
            mask = x["valid"].to(self.device)
            model = self.oracle if gold else self.module
            y = model(
                input_ids=x["input_ids"].to(self.device), attention_mask=mask, use_cache=False
            ).last_hidden_state
            z = y[:, 0] if broken else y[torch.arange(len(y), device=y.device), mask.long().sum(1) - 1]
            return {"embedding": torch.nn.functional.normalize(z.float(), dim=-1)}
        wave = x["waveform"][0, : int(x["lengths"][0])]
        signal = torch.zeros_like(wave) if broken else wave
        f = self.processor(signal.cpu().numpy(), sampling_rate=16000, return_tensors="pt").input_values
        y = self.module(input_values=f.to(self.device)).logits
        return {"class_logits": y.float() if gold else y.bfloat16()}

    @torch.inference_mode()
    def capture(self, spec, split, files, seed):
        x = self.prepare(spec, files)
        name = "wrong_pooling" if self.kind == "text" else "mute_audio"
        return produce(
            spec,
            split,
            [h for h, _ in files],
            seed,
            [x],
            native=lambda a, s: self.forward(a),
            gold=lambda a, s: self.forward(a, gold=True),
            mutants={name: lambda a, s: self.forward(a, broken=True)},
        )
