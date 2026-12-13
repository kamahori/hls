"""Trusted device-only launcher. Mounted separately in a fresh container per submission.

No submitted host code, modules, launch callbacks or reported timings are accepted.
"""

import ctypes as C
import json
from pathlib import Path
import sys
import time

import torch
from safetensors.torch import load_file, save_file

DTYPE = dict(
    bf16=torch.bfloat16,
    f16=torch.float16,
    f32=torch.float32,
    i32=torch.int32,
    i64=torch.int64,
    bool=torch.bool,
    u8=torch.uint8,
)
P = C.c_void_p
BRIDGE = Path("/bridge")


def emit(**obj):
    print(json.dumps(obj), flush=True)


def check(err):
    if err:
        raise ValueError(f"CUDA driver error {err}")


def launcher(launch, table):
    """Bind all entry points and host argument storage once, before timing."""
    lib = C.CDLL("libcuda.so.1")
    module = P()
    check(lib.cuModuleLoad(C.byref(module), b"/tmp/step.cubin"))
    kernels = launch.get("kernels", [launch])
    # Dynamic shared memory is a function attribute, shared by every launch
    # of that entry point. Set it to the maximum before querying occupancy.
    limits = {}
    for item in kernels:
        name = item.get("name", "step")
        limits[name] = max(limits.get(name, 0), item.get("shared_bytes", 0))
    functions = {}
    for name, limit in limits.items():
        fn = P()
        check(lib.cuModuleGetFunction(C.byref(fn), module, name.encode("ascii")))
        if limit:
            check(lib.cuFuncSetAttribute(fn, 8, limit))
        functions[name] = fn
    bound = [_bind(lib, functions[k.get("name", "step")], table, k) for k in kernels]
    if len(bound) == 1:
        return bound[0]

    def sequence():
        for invoke in bound:
            invoke()

    return sequence


def _bind(lib, fn, table, launch):
    launch = {"cooperative": False, "shared_bytes": 0} | launch
    grid, threads, smem = launch["blocks"], launch["threads"], launch["shared_bytes"]
    if launch["cooperative"]:
        active = C.c_int()
        check(lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(C.byref(active), fn, threads, C.c_size_t(smem)))
        capacity = active.value * torch.cuda.get_device_properties(0).multi_processor_count
        grid = grid or capacity
        if not (1 <= grid <= capacity):
            raise ValueError("invalid cooperative grid")
    addr = P(table.data_ptr())
    # Keep the host argument storage alive as long as the driver can read it.
    values = [addr]
    if "arg" in launch:
        values.append(C.c_int(launch["arg"]))
    # Reject ABI mistakes before the driver can read past a host argument.
    offset, size = C.c_size_t(), C.c_size_t()
    for i, value in enumerate(values):
        check(lib.cuFuncGetParamInfo(fn, C.c_size_t(i), C.byref(offset), C.byref(size)))
        if size.value != C.sizeof(value):
            raise ValueError("CUDA argument size mismatch")
    if lib.cuFuncGetParamInfo(fn, C.c_size_t(len(values)), C.byref(offset), C.byref(size)) != 1:
        raise ValueError("unexpected CUDA argument count")
    args = (P * len(values))(*(C.cast(C.pointer(v), P) for v in values))
    stream = P(torch.cuda.current_stream().cuda_stream)
    params = (fn, grid, 1, 1, threads, 1, 1, smem, stream, args)

    def run():
        if launch["cooperative"]:
            check(lib.cuLaunchCooperativeKernel(*params))
        else:
            check(lib.cuLaunchKernel(*params, None))

    return run


def same(x, y):
    return torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def fill(dst, src):
    if dst.keys() != src.keys():
        raise RuntimeError("transport mismatch")
    for k, t in dst.items():
        t.copy_(src[k])


def resident_weights():
    # Keep every pointer 256-byte aligned. One contiguous allocation permits
    # a single bytewise comparison after every step, outside its time window.
    source = load_file("/model.safetensors", device="cuda:0")
    size = sum((t.nbytes + 255) // 256 * 256 for t in source.values())
    storage = torch.zeros(size, dtype=torch.uint8, device="cuda")
    offset = 0
    values = {}
    for k, t in source.items():
        dest = storage[offset : offset + t.nbytes].view(t.dtype).reshape(t.shape)
        dest.copy_(t)
        values[k] = dest
        offset += (t.nbytes + 255) // 256 * 256
    return values, storage


@torch.inference_mode()
def main():
    cfg = json.loads(Path("/config.json").read_text())
    desc = cfg["table"]
    cfg_launch = cfg["launch"]
    weights, storage = resident_weights()
    values = {
        "inputs": {},
        "outputs": {},
        "state": {},
        "weights": weights,
        "scratch": {
            "scratch": torch.empty(max(1, cfg_launch["scratch_bytes"]), device="cuda", dtype=torch.uint8)
        },
    }
    pointers = []
    for e in desc:
        g, k = e["group"], e["name"]
        if g not in ("weights", "scratch"):
            values[g][k] = torch.empty(e["shape"], device="cuda", dtype=DTYPE[e["dtype"]])
        pointers.append(values[g][k].data_ptr())
    table = torch.tensor(pointers, dtype=torch.int64, device="cuda")
    original = table.clone()
    inputs, outputs, state = values["inputs"], values["outputs"], values["state"]
    pristine = storage.clone()
    torch.cuda.synchronize()
    emit(phase="loaded", device=torch.cuda.get_device_name())
    run = launcher(cfg_launch, table)
    emit(phase="ready")
    for line in sys.stdin:
        op = line.strip()
        if op == "reset":
            if state:
                fill(state, load_file(str(BRIDGE / "state.safetensors")))
            emit(phase="reset")
            continue
        if op == "finish":
            emit(phase="finished", peak=torch.cuda.max_memory_allocated())
            return
        if op not in ("check", "invoke"):
            raise RuntimeError("invalid operation")
        x = load_file(str(BRIDGE / "input.safetensors"))
        expected = {k: v.cuda() for k, v in x.items()}
        fill(inputs, expected)
        before = {k: v.clone() for k, v in state.items()}
        windows = []
        first = {}
        results = outputs | state
        for i in range(1 if op == "check" else 1 + cfg["warmups"] + cfg["repeats"]):
            if i:
                fill(state, before)
            for v in outputs.values():
                v.fill_(float("nan") if v.is_floating_point() else -1)
            values["scratch"]["scratch"].zero_()
            torch.cuda.synchronize()
            start = time.monotonic_ns()
            run()
            torch.cuda.synchronize()
            windows.append((start, time.monotonic_ns()))
            if not same(storage, pristine):
                raise ValueError("weight mutation")
            if not same(table, original) or any(not same(t, expected[k]) for k, t in inputs.items()):
                raise ValueError("read-only input mutation")
            if i == 0:
                first = {k: v.clone() for k, v in results.items()}
                for t in outputs.values():
                    if t.is_floating_point() and not torch.isfinite(t).all():
                        raise ValueError("missing or nonfinite output")
            elif any(not same(t, first[k]) for k, t in results.items()):
                raise ValueError("inconsistent output or state across repeats")
        save_file({k: v.cpu() for k, v in (inputs | results).items()}, str(BRIDGE / "out.safetensors"))
        emit(phase="result", windows=windows)
    raise RuntimeError("incomplete protocol")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit(phase="failure", error=str(exc)[:512])
        sys.exit(2)
