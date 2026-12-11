"""Arrays <-> ``WireTensor``: the tensor-step wire's one encoding.

A tensor travels as its dtype name, its shape and base64 of its elements' little-endian bytes in
C order. numpy has no bfloat16 or float8, so those travel as their bits and decode to the bit
pattern (``decode``) or widened to float (``to_float``); everything here needs numpy alone, so the
harness side never imports torch. A server converts with ``numpy`` or straight from the bytes
(``torch.frombuffer(base64.b64decode(data), dtype=...)``).
"""

from __future__ import annotations

import base64
import math

import numpy as np

from hls.core.payloads import WireTensor

#: Wire dtype name -> numpy dtype holding its elements' bytes. bfloat16 and the float8 formats
#: are carried as their bit patterns (uint16 / uint8).
DTYPES: dict[str, np.dtype] = {
    "float64": np.dtype("<f8"), "float32": np.dtype("<f4"), "float16": np.dtype("<f2"),
    "bfloat16": np.dtype("<u2"), "float8_e4m3fn": np.dtype("u1"), "float8_e5m2": np.dtype("u1"),
    "int64": np.dtype("<i8"), "int32": np.dtype("<i4"), "int16": np.dtype("<i2"), "int8": np.dtype("i1"),
    "uint8": np.dtype("u1"), "bool": np.dtype("?"),
}
#: Dtypes whose numpy view is their bits, not their values.
BIT_DTYPES = frozenset({"bfloat16", "float8_e4m3fn", "float8_e5m2"})
FLOAT_DTYPES = frozenset({"float64", "float32", "float16", "bfloat16", "float8_e4m3fn", "float8_e5m2"})


def itemsize(dtype: str) -> int:
    try:
        return DTYPES[dtype].itemsize
    except KeyError:
        raise ValueError(f"unknown tensor dtype {dtype!r}; known: {sorted(DTYPES)}") from None


def nbytes(dtype: str, shape: list[int] | tuple[int, ...]) -> int:
    return itemsize(dtype) * math.prod(shape)


def b64_len_bytes(data: str) -> int:
    """How many bytes the base64 string *data* decodes to, without decoding it."""
    n = len(data)
    if n % 4:
        return -1
    return n // 4 * 3 - (data.endswith("==") + data.endswith("="))


def encode_bytes(raw: bytes | memoryview, dtype: str, shape: list[int] | tuple[int, ...]) -> WireTensor:
    want = nbytes(dtype, shape)
    if len(raw) != want:
        raise ValueError(f"{len(raw)} bytes for a {dtype} tensor of shape {list(shape)} ({want} expected)")
    return WireTensor(dtype=dtype, shape=[int(d) for d in shape], data=base64.b64encode(raw).decode("ascii"))


def encode(array: np.ndarray, dtype: str | None = None) -> WireTensor:
    """*array* as a ``WireTensor``. *dtype* names a bit dtype (``bfloat16``, ...) when *array*
    holds its bits; otherwise it is the array's own dtype."""
    a = np.ascontiguousarray(array)
    if dtype is None:
        dtype = {np.dtype(v).newbyteorder("<"): k for k, v in DTYPES.items() if k not in BIT_DTYPES}.get(
            a.dtype.newbyteorder("<"))
        if dtype is None:
            raise ValueError(f"no wire dtype for numpy dtype {a.dtype}")
    a = a.astype(DTYPES[dtype], copy=False)
    return encode_bytes(a.tobytes(), dtype, a.shape)


def raw(t: WireTensor) -> bytes:
    data = base64.b64decode(t.data, validate=True)
    if len(data) != nbytes(t.dtype, t.shape):
        raise ValueError(f"a {t.dtype} tensor of shape {t.shape} carries {len(data)} bytes, "
                         f"not {nbytes(t.dtype, t.shape)}")
    return data


def decode(t: WireTensor) -> np.ndarray:
    """The tensor's elements as a numpy array (a bit dtype as its bits)."""
    return np.frombuffer(raw(t), dtype=DTYPES[t.dtype]).reshape(t.shape)


_E4M3 = None
_E5M2 = None


def _fp8_table(dtype: str) -> np.ndarray:
    """The float value of each of the 256 bit patterns of an OCP float8 format."""
    exp_bits, man_bits, bias = (4, 3, 7) if dtype == "float8_e4m3fn" else (5, 2, 15)
    out = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> man_bits) & ((1 << exp_bits) - 1)
        m = b & ((1 << man_bits) - 1)
        if dtype == "float8_e4m3fn" and e == 15 and m == 7:
            out[b] = np.nan
        elif dtype == "float8_e5m2" and e == 31:
            out[b] = np.inf * s if m == 0 else np.nan
        elif e == 0:
            out[b] = s * m / (1 << man_bits) * 2.0 ** (1 - bias)
        else:
            out[b] = s * (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
    return out


def to_float(t: WireTensor) -> np.ndarray:
    """The tensor's values as float64 (exact for every wire dtype up to float64 and int32)."""
    a = decode(t)
    if t.dtype == "bfloat16":
        return (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if t.dtype in ("float8_e4m3fn", "float8_e5m2"):
        return _fp8_table(t.dtype)[a]
    return a.astype(np.float64)


#: safetensors dtype names -> wire dtype names.
SAFETENSORS_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
                      "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "I64": "int64", "I32": "int32",
                      "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def read_safetensors(path: str) -> tuple[dict[str, tuple[str, list[int], np.ndarray]], dict[str, str]]:
    """Every tensor of a safetensors file as ``(wire dtype, shape, array)`` -- a bit dtype as its
    bits -- and the file's metadata, with numpy alone (``safetensors.numpy`` cannot read
    bfloat16). The arrays are memory-mapped views."""
    import json
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    meta = header.pop("__metadata__", {}) or {}
    out = {}
    for name, h in header.items():
        dtype = SAFETENSORS_DTYPES[h["dtype"]]
        a, b = h["data_offsets"]
        out[name] = (dtype, list(h["shape"]), data[a:b].view(DTYPES[dtype]).reshape(h["shape"]))
    return out, meta


def from_float32_to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """Round float32 values to bfloat16 (nearest even) and return the bits, for tests and
    torch-free producers."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


__all__ = ["BIT_DTYPES", "DTYPES", "FLOAT_DTYPES", "SAFETENSORS_DTYPES", "read_safetensors", "b64_len_bytes", "decode", "encode", "encode_bytes",
           "from_float32_to_bf16_bits", "itemsize", "nbytes", "raw", "to_float"]
