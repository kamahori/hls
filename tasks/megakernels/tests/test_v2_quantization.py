"""Optional FP32 PyTorch gold vectors. No checkpoint download."""

import importlib

import pytest

torch = pytest.importorskip("torch")
q = importlib.import_module("scripts.megakernel_step.v2.quantization")


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


def test_packed_affine_activation_and_cache(device):
    weights = q.affine4(
        torch.tensor([[0x21, 0xF0]], device=device, dtype=torch.uint8),
        torch.tensor([[1.0, 2.0]], device=device),
        torch.tensor([[2.0, 0.5]], device=device),
        torch.tensor([0, 0, 1, 1], device=device),
    )
    torch.testing.assert_close(weights, torch.tensor([[0.0, 2.0, -1.0, 6.5]], device=device))
    x = torch.tensor([[0.25, 0.75, -0.75, 1000.0]], device=device)
    codes, decoded = q.qdq(x, 0.5, encoding="int8")
    assert codes.tolist() == [[0, 2, -2, 127]]
    torch.testing.assert_close(q.linear(decoded, weights), torch.tensor([[415.75]], device=device))
    code, stored = q.qdq(x, 0.25, encoding="e4m3fn")
    assert code.dtype == torch.float8_e4m3fn
    assert stored.tolist() == [[0.25, 0.75, -0.75, 112.0]]
    assert torch.equal(stored, q.scaled(code, 0.25))
    assert not torch.equal(stored, q.scaled(code, 0.5))
    with pytest.raises(ValueError):
        q.qdq(x, 0.0, encoding="e4m3fn")


def test_two_level_fp4_and_mx(device):
    packed = torch.full((1, 16), 0xF1, dtype=torch.uint8, device=device)
    nv = q.fp4(
        packed,
        torch.tensor([[1.0, 2.0]], device=device).to(torch.float8_e4m3fn),
        tensor_scale=2.0,
        encoding="nv",
    )
    assert nv.tolist() == [[1.0, -12.0] * 8 + [2.0, -24.0] * 8]
    mx = q.fp4(packed, torch.tensor([[128]], dtype=torch.uint8, device=device), encoding="mx")
    assert mx.tolist() == [[1.0, -12.0] * 16]
    with pytest.raises(ValueError):
        q.fp4(packed, torch.tensor([[255]], dtype=torch.uint8, device=device), encoding="mx")


def test_sparse_and_ternary(device):
    a = torch.tensor([[[1.0, -2.0]]], device=device)
    assert q.sparse24(a, torch.tensor([[[0, 3]]], device=device)).tolist() == [[1.0, 0.0, 0.0, -2.0]]
    with pytest.raises(ValueError):
        q.sparse24(a, torch.tensor([[[1, 1]]], device=device))
    codes = torch.tensor([[-1, 0, 1]], device=device, dtype=torch.int8)
    assert q.ternary(codes, 2.0).tolist() == [[-2.0, 0.0, 2.0]]
    with pytest.raises(ValueError):
        q.ternary(codes * 2, 2.0)


def test_e2m1_rounding_saturation_and_scale(device):
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -7.0], device=device)
    codes, decoded = q.qdq(2 * x, 2.0, encoding="e2m1")
    assert codes.tolist() == [0, 2, 2, 4, 4, 6, 6, 15]
    assert decoded.tolist() == [0.0, 2.0, 2.0, 4.0, 4.0, 8.0, 8.0, -12.0]


def _pack_cols(q, bits, order=None):
    per = 32 // bits
    q = q.to(torch.int64).reshape(q.shape[0], q.shape[1] // per, per)
    if order is not None:
        q = q[..., list(order)]
    out = torch.zeros(q.shape[0], q.shape[1], dtype=torch.int64)
    for i in range(per):
        out |= q[..., i] << (bits * i)
    return ((out + 2**31) % 2**32 - 2**31).to(torch.int32)


def test_awq_gemm_layout() -> None:
    from scripts.megakernel_step.v2 import quantization as qmod

    g = torch.Generator().manual_seed(1)
    n_in, n_out, group = 64, 16, 32
    q = torch.randint(0, 16, (n_in, n_out), generator=g)
    z = torch.randint(0, 16, (n_in // group, n_out), generator=g)
    s = torch.rand(n_in // group, n_out, generator=g) + 0.1
    awq_order = (0, 2, 4, 6, 1, 3, 5, 7)
    w = qmod.dequantize_awq(_pack_cols(q, 4, awq_order), _pack_cols(z, 4, awq_order), s)
    rows = torch.arange(n_in) // group
    assert torch.allclose(w, ((q - z[rows]) * s[rows]).t().float())
