"""Capture the inputs of one layer's MoE block on PG-19 text, for the ``captured_layer_io`` dataset.

    python scripts/megakernel_tensor/capture_layer.py --weights DIR --layer 1 --out capture.safetensors

The checkpoint's own transformers model, cut to its first ``layer + 1`` layers (``unit_moe``: only
those layers' tensors are read), runs ``--windows`` windows of 2,048 tokens cut from PG-19's test
books (the corpus and commit the serve tasks read) with the checkpoint's tokenizer, and a hook
records what enters ``model.layers[layer].mlp``. Running only the first layers is exact for a causal
LM. The file holds, as bfloat16:

- ``hidden_t256`` ``[calls, 256, H]``: each call 256 tokens at random positions of 256 distinct
  windows (a decode batch of 256 sequences);
- ``hidden_t4096`` ``[calls, 4096, H]``: each call two whole consecutive windows (a prefill chunk);

and in its metadata the corpus, the commit, the layer, the seed and the windows' (book, offset).
Publish the file as a hub dataset and name its commit in ``tasks/megakernels/common/layer.py``
``CAPTURES``. Run it in a Slurm GPU job.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

PG19 = ("emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4")
WINDOW = 2048


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=256)
    ap.add_argument("--t256", type=int, default=48)
    ap.add_argument("--t4096", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    from tasks.megakernels.servers.unit_moe import truncated_model

    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.weights, local_files_only=True)
    books = load_dataset(PG19[0], revision=PG19[1], split="test")
    windows, where = [], []
    for b, ex in enumerate(books):
        ids = tok(ex["text"], add_special_tokens=False)["input_ids"]
        for _ in range(4):
            if len(ids) <= WINDOW or len(windows) >= a.windows:
                break
            off = rng.randrange(0, len(ids) - WINDOW)
            windows.append(ids[off:off + WINDOW])
            where.append((b, off))
        if len(windows) >= a.windows:
            break
    print(f"{len(windows)} windows of {WINDOW} tokens", flush=True)

    model = truncated_model(a.weights, a.layer, dtype=torch.bfloat16).cuda()
    captured: list[torch.Tensor] = []
    block = model.model.layers[a.layer].mlp
    h = block.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach().to("cpu")))
    with torch.inference_mode():
        for i in range(0, len(windows), a.batch):
            x = torch.tensor(windows[i:i + a.batch], device="cuda")
            model.model(input_ids=x, use_cache=False)
    h.remove()
    acts = torch.cat([c.reshape(-1, WINDOW, c.shape[-1]) for c in captured])    # [W, 2048, H]
    print("captured", tuple(acts.shape), acts.dtype, flush=True)

    w = acts.shape[0]
    t256 = []
    for _ in range(a.t256):
        ws = rng.sample(range(w), 256)
        pos = [rng.randrange(WINDOW) for _ in ws]
        t256.append(acts[ws, pos])
    t4096 = [acts[2 * i:2 * i + 2].reshape(-1, acts.shape[-1]) for i in range(min(a.t4096, w // 2))]
    meta = {"corpus": f"{PG19[0]}@{PG19[1]}", "layer": str(a.layer), "seed": str(a.seed), "window": str(WINDOW),
            "windows": json.dumps(where), "weights": str(a.weights)}
    save_file({"hidden_t256": torch.stack(t256).contiguous(), "hidden_t4096": torch.stack(t4096).contiguous()},
              a.out, metadata=meta)
    print(f"wrote {a.out}: t256 {len(t256)} calls, t4096 {len(t4096)} calls", flush=True)


if __name__ == "__main__":
    main()
