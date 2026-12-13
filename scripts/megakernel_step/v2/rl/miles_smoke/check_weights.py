from pathlib import Path
import pickle
import torch
import io
import os
import json
from safetensors import safe_open

p = Path("/ckpt/smoke_last4") / f"iter_{int(os.environ.get('STEPS', 6)) - 1:07d}"
meta = pickle.loads((p / ".metadata").read_bytes())
q = Path(os.environ["Q"])
idx = json.loads((q / "model.safetensors.index.json").read_text())["weight_map"]
tok = next(n for n in idx if n.endswith("embed_tokens.weight") and "mtp" not in n)
print("frozen embedding", tok)
torch.set_num_threads(6)
sizes = {f.name: f.stat().st_size for f in p.glob("*.distcp")}
assert all(
    0 <= v.offset and v.offset + v.length <= sizes[v.relative_path] for v in meta.storage_data.values()
)
print("bounds ok", len(meta.storage_data), sizes)
for name, key, changed in [
    ("embedding.word_embeddings.weight", tok, False),
    ("output_layer.weight", "lm_head.weight", True),
]:
    (v,) = [v for k, v in meta.storage_data.items() if k.fqn == name]
    with (p / v.relative_path).open("rb") as f:
        f.seek(v.offset)
        w = torch.load(io.BytesIO(f.read(v.length)), map_location="cpu", weights_only=True)
    with safe_open(q / idx[key], framework="pt", device="cpu") as src:
        base = src.get_tensor(key)
        count = 0
        for i in range(0, len(base), 8192):
            new = w[i : i + 8192]
            assert torch.isfinite(new).all()
            count += int((new != base[i : i + 8192]).sum())
        print(name, w.shape, base.shape, w.dtype, count, "changed")
        assert (count > 0) == changed
print("verified")
