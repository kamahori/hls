"""The dequantizing loaders' arithmetic, on tensors packed here by the formats' own rules."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tasks.megakernels.common import quant  # noqa: E402


def _pack_rows(q, bits):  # q: [rows, cols] ints -> int32 [rows*bits/32, cols], LSB first along rows
    per = 32 // bits
    q = q.to(torch.int64).reshape(q.shape[0] // per, per, q.shape[1])
    out = torch.zeros(q.shape[0], q.shape[2], dtype=torch.int64)
    for i in range(per):
        out |= q[:, i] << (bits * i)
    return out.to(torch.int32) if bits == 32 else ((out + 2**31) % 2**32 - 2**31).to(torch.int32)


def _pack_cols(q, bits, order=None):
    per = 32 // bits
    q = q.to(torch.int64).reshape(q.shape[0], q.shape[1] // per, per)
    if order is not None:
        q = q[..., list(order)]
    out = torch.zeros(q.shape[0], q.shape[1], dtype=torch.int64)
    for i in range(per):
        out |= q[..., i] << (bits * i)
    return ((out + 2**31) % 2**32 - 2**31).to(torch.int32)


def test_gptq_v1_layout() -> None:
    g = torch.Generator().manual_seed(0)
    n_in, n_out, group = 64, 16, 32
    q = torch.randint(0, 16, (n_in, n_out), generator=g)
    z = torch.randint(1, 16, (n_in // group, n_out), generator=g)
    s = torch.rand(n_in // group, n_out, generator=g) + 0.1
    g_idx = torch.arange(n_in) // group
    w = quant.dequantize_gptq(_pack_rows(q, 4), _pack_cols(z - 1, 4), s, g_idx, 4)
    assert torch.allclose(w, ((q - z[g_idx]) * s[g_idx]).t().float())


def test_awq_gemm_layout() -> None:
    g = torch.Generator().manual_seed(1)
    n_in, n_out, group = 64, 16, 32
    q = torch.randint(0, 16, (n_in, n_out), generator=g)
    z = torch.randint(0, 16, (n_in // group, n_out), generator=g)
    s = torch.rand(n_in // group, n_out, generator=g) + 0.1
    awq_order = (0, 2, 4, 6, 1, 3, 5, 7)
    w = quant.dequantize_awq(_pack_cols(q, 4, awq_order), _pack_cols(z, 4, awq_order), s)
    rows = torch.arange(n_in) // group
    assert torch.allclose(w, ((q - z[rows]) * s[rows]).t().float())


def test_modelopt_nvfp4() -> None:
    lut = torch.tensor(quant._E2M1)
    g = torch.Generator().manual_seed(2)
    nib = torch.randint(0, 16, (4, 32), generator=g)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    scale = (torch.rand(4, 2, generator=g) + 0.5).to(torch.float8_e4m3fn)
    w = quant.dequantize_modelopt_nvfp4(packed, scale, torch.tensor(0.25))
    expect = lut[nib] * scale.float().repeat_interleave(16, -1) * 0.25
    assert torch.equal(w, expect)


def test_formats_are_recognized() -> None:
    assert quant.format_of({"quant_method": "fp8"}) == "fp8"
    assert quant.format_of({"quant_algo": "NVFP4", "producer": {"name": "modelopt"}}) == quant.MODELOPT
    assert quant.format_of({"quant_method": "gptq", "checkpoint_format": "gptq"}) == quant.GPTQ
    assert quant.format_of({"quant_method": "awq", "version": "gemm"}) == quant.AWQ
    with pytest.raises(ValueError):
        quant.format_of({"quant_method": "gptq", "is_marlin_format": True})
