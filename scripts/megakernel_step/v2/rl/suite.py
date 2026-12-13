"""Frozen task selection and the agent-visible half of a training episode."""

from functools import lru_cache
import json
from pathlib import Path
import shutil

from ..checks import Review
from ..provision.policy import catalog, snapshot
from ..resolution import bind
from ..schema import digest

HERE = Path(__file__).parent
KEYS = tuple(json.loads((HERE / "pilot.json").read_text()))
POLICY = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
IMAGE = "sha256:2207e32ab09acb8ee120abd9a6ef0dba17c1570d19117f306b08b9e3faf42cc6"
BASELINE_FILE = "baseline.json"
SCRATCH_BYTES = 64 * 2**30
LAUNCH = dict(blocks=1, threads=256, shared_bytes=0, scratch_bytes=0, cooperative=False)


@lru_cache(maxsize=1)
def pilot():
    by_key = {d.key: d for d in catalog() if d.key in KEYS}
    if set(by_key) != set(KEYS) or len(KEYS) != len(set(KEYS)):
        raise Review("pilot catalog drift")
    return {k: by_key[k] for k in KEYS}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def contract(d, root):
    from ..provision.capture import manifest

    bank = root / d.key
    gate = read(bank / "gate.json")
    if (
        gate["key"] != d.key
        or gate["status"] != "screened"
        or gate["holds"]
        or gate["design"] != d.fingerprint
    ):
        raise Review("not screened")
    if len(gate["splits"].get("train", [])) < 2 or len(gate["splits"]["test"]) != 4:
        raise Review("incomplete RL splits")
    m = manifest(bank, gate["splits"]["dev"][0])
    spec = bind(d, m["bindings"])
    if digest(spec) != gate["spec"] or m["split"] != "dev" or m["key"] != d.key:
        raise Review("wrong dev contract")
    return spec, gate, m


def weights(d, hub):
    path = snapshot(hub, d.checkpoint)
    file = path / "model.safetensors"
    if not file.is_file():
        raise Review("pilot requires a single safetensors checkpoint")
    return file.resolve()


def table(spec, checkpoint):
    from safetensors import safe_open
    from ..provision.capture import state_shapes

    entries = []
    for group, desc in [
        ("inputs", spec["inputs"]),
        ("outputs", spec["outputs"]),
        ("state", state_shapes(spec)),
    ]:
        for name, (dtype, *shape) in sorted(desc.items()):
            entries.append(dict(group=group, name=name, dtype=dtype, shape=shape))
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            v = f.get_slice(name)
            entries.append(dict(group="weights", name=name, dtype=v.get_dtype().lower(), shape=v.get_shape()))
    entries.append(dict(group="scratch", name="scratch", dtype="u8", shape=["scratch_bytes"]))
    return entries


NOTES = {
    "minilm_l6": "BERT encoder, absolute positions and zero token types. Use the valid key mask, masked mean over output tokens, then L2 normalization.",
    "qwen3_embedding_06b": "Causal Qwen3. Right padding. Gather the final valid token in each row, convert to FP32, and L2 normalize.",
    "dinov2_large": "DINOv2 ViT-L. Use the final normalized hidden states, including CLS. Interpolate the patch position table at the given resolution.",
    "siglip2_so400m": "SigLIP2 vision tower including the learned attention pooling head. Return the pooled image vector before similarity normalization.",
    "ast_audioset": "AudioSet AST. Input is 10 seconds at 16 kHz. Extract 128-bin Kaldi log-mel filterbanks with the checkpoint preprocessor, then return BF16 classifier logits before sigmoid.",
    "smollm2_360m": "Llama decoder with tied LM head. Use RoPE, RMSNorm and gated SiLU. Write post-RoPE K and unrotated V for every layer.",
    "ernie45_03b": "ERNIE 4.5 decoder. Use the checkpoint's RoPE and norms. Write post-RoPE K and unrotated V for every layer.",
    "encodec_24k": "EnCodec at 24 kHz with bandwidth=6.0. Omit the singleton chunk axis. Decode without amplitude scales.",
    "dac_44k": "DAC at 44.1 kHz. Use all nine residual codebooks and the complete cropped waveform length.",
    "mimi": "Mimi at 24 kHz. Use all residual codebooks, the semantic branch and the acoustic branch. This is a whole-window call.",
    "vibevoice_tokenizer": "Continuous VibeVoice acoustic tokenizer. Use the posterior mean without noise. Preserve the [batch,frames,channels] latent layout.",
}


LAUNCH_POLICIES = ("single", "sequence")
SEQUENCE = dict(scratch_bytes=0, kernels=[dict(name="step", blocks=1, threads=256, arg=0)])


def launch_brief(policy):
    if policy == "sequence":
        return f"""Submit only step.cu and launch.json. You can use as many CUDA kernels per step as needed. The host launches the kernels in list order on one stream. Each launch completes before the next, so intermediate results can be shared via scratch. No host code. The grader times the entire sequence. There is no separate kernel-count penalty.

```cuda
#include <cuda_bf16.h>
extern "C" __global__ void step(void **t, int arg) {{
    // Cast the device pointers in t to the types in tensors.json.
}}
```

Write /work/launch.json using /task/launch.json as a template.

```json
{json.dumps(SEQUENCE)}
```

Set scratch_bytes once. Provide a nonempty kernels list. Each item requires name (an extern C kernel in step.cu), blocks and threads. Optional shared_bytes and cooperative default to 0 and false. If arg is present the signature is void name(void **t, int arg), with a signed 32-bit integer such as a layer or operation index. Omit arg for void name(void **t). You may reuse a kernel with different arguments and generate the list with Python. You can also use the original single-kernel format with void step(void **t) and the five top-level fields blocks, threads, cooperative, shared_bytes and scratch_bytes."""
    if policy != "single":
        raise ValueError("unknown launch policy")
    return f"""Submit only step.cu and launch.json. Use exactly one CUDA launch per inference step. No host code or extra launches. Use this exact CUDA entry point.

```cuda
#include <cuda_bf16.h>
extern "C" __global__ void step(void **t) {{
    // Cast the device pointers in t to the types in tensors.json.
}}
```

Write /work/launch.json with exactly these five keys and types. Use /task/launch.json as a template and set the values to match your kernel.

```json
{json.dumps(LAUNCH)}
```"""


def brief(d, spec, entries, launch_policy="single"):
    io = "\n".join(
        f"- t[{i}] {e['group']}.{e['name']} {e['dtype']} {e['shape']}"
        for i, e in enumerate(entries)
        if e["group"] != "weights"
    )
    boundary = {
        "codec_encode": "Return encoder codes or the continuous latent.",
        "codec_decode": "Return decoded audio.",
        "decode": "For sequence b and absolute token j, physical row = 16*block_table[b,j/16]+j%16. seq_lens excludes the new token. Append to slot_mapping and include the new token in attention. Only those rows in each layer may change. The state carries over for eight calls.",
    }.get(d.unit, "")
    return f"""# One inference step on CUDA

Implement {d.key} from checkpoint {d.checkpoint.repo} at {d.checkpoint.revision}.
{NOTES[d.model]} Compute the complete {d.unit} for the shapes below.
{boundary}

{io}

{launch_brief(launch_policy)}

The device pointer table contains the named inputs, outputs, state, checkpoint weights in lexical order, then one zeroed scratch region. All tensors are contiguous row major. bf16 is __nv_bfloat16, f32 is float, i64 is int64_t. Index by the array offsets in tensors.json. Inputs, weights and the pointer table are read-only. Overwrite every output. Scratch is cleared once before each inference step. The grader runs nvcc --cubin -O3 -std=c++17 -arch=sm_103 step.cu on GB300. You can run that command with -o /tmp/test.cubin for compiler diagnostics. The editing container has no GPU.

Use integer blocks and threads for a 1D grid and block. Use 1..1024 threads, up to {SCRATCH_BYTES // 2**30} GiB scratch and up to 220 KiB dynamic shared memory. Use 64-bit arithmetic for large byte offsets. Only the requested scratch size is allocated. Use cooperative=true for grid.sync() and blocks=0 to choose the maximum resident cooperative grid. No includes outside standard CUDA or system headers.

See spec.json for all shapes and state. The precision contract is {spec["precision"]["weights"]} weights and {spec["precision"]["activations"]} activations. Read indices.tsv for one-line tensor offsets. Use the actual storage dtypes from tensors.json and apply any required conversions.

See config.json and the local modeling source for the graph. The dev/ directory contains public examples in safetensors. Gold entries for cache tensors include only newly written rows. The model weights are resident at launch. Correctness checks individual tensors, changed rows and protected bytes against calibrated FP32 references. Discrete outputs are exact. Wrong or noncompiling submissions get zero. A passing submission earns the geometric mean of min(1, SOL time / measured time) over the graded calls. SOL is the GB300 speed-of-light estimate for each reference step, using the slowest of streaming memory, dense BF16 and FP32 work. Measured time is the synchronized median of 30 repeats per call. Optimize for correctness first.
"""


def install_starter(out, starter):
    """Include just the instructor-supplied incomplete CUDA pair in a training pack."""
    source = Path(starter)
    files = [source / name for name in ("step.cu", "launch.json")]
    if any(f.is_symlink() or not f.is_file() or not 0 < f.stat().st_size <= 1048576 for f in files):
        raise Review("invalid starter pair")
    destination = out / "starter"
    destination.mkdir()
    for f in files:
        shutil.copyfile(f, destination / f.name)


def agent_spec(spec, launch_policy):
    """Describe the pilot worker without modifying the sealed numerical fixture."""
    if launch_policy not in LAUNCH_POLICIES:
        raise ValueError("unknown launch policy")
    return spec | {
        "hardware": spec["hardware"] | dict(kind="GB300", memory_gb=288),
        "measurement": spec["measurement"]
        | dict(
            workspace_cap_bytes=SCRATCH_BYTES,
            max_launches_per_gpu=1 if launch_policy == "single" else None,
        ),
    }


def export(d, root, hub, out, *, starter=None, launch_policy="single"):
    import transformers
    from ..provision.capture import file_hash

    spec, gate, m = contract(d, root)
    path = snapshot(hub, d.checkpoint)
    inventory = table(spec, weights(d, hub))
    out.mkdir(parents=True, exist_ok=False)
    spec = agent_spec(spec, launch_policy)
    write(out / "spec.json", spec)
    write(out / "launch.json", SEQUENCE if launch_policy == "sequence" else LAUNCH)
    write(out / "tensors.json", inventory)
    (out / "indices.tsv").write_text(
        "index\tgroup\tname\tdtype\tshape\n"
        + "".join(
            f"{i}\t{v['group']}\t{v['name']}\t{v['dtype']}\t{v['shape']}\n" for i, v in enumerate(inventory)
        )
    )
    (out / "TASK.md").write_text(brief(d, spec, inventory, launch_policy))
    for name in ("config.json", "preprocessor_config.json"):
        if (path / name).is_file():
            shutil.copyfile(path / name, out / name)
    typ = read(path / "config.json")["model_type"].replace("-", "_")
    graph = Path(transformers.__file__).parent / "models" / typ / ("modeling_" + typ + ".py")
    if graph.is_file():
        shutil.copyfile(graph, out / graph.name)
    dev = out / "dev"
    dev.mkdir()
    for name, ids in [
        ("inputs", m["inputs"]),
        ("gold", m["gold"]),
        ("initial", [m["state"]]),
        ("masks", m["masks"]),
    ]:
        for i, h in enumerate(ids):
            if h:
                source = root / d.key / (h + ".safetensors")
                if file_hash(source) != h:
                    raise Review("corrupt dev example")
                shutil.copyfile(source, dev / f"{name}-{i}.safetensors")
    if starter is not None:
        install_starter(out, starter)
    write(out / "assets.json", {str(f.relative_to(out)): file_hash(f) for f in out.rglob("*") if f.is_file()})
