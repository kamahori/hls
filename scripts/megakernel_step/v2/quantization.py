"""FP32 PyTorch conformance primitives. Import only with the optional torch environment.

These are explicit encodings for test vectors. A checkpoint adapter must first
map its physical packing, scale orientation and permutations to these forms.
"""

import torch


def finite(x):
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite reference")
    return x


def scaled(x, scale):
    s = torch.as_tensor(scale, dtype=torch.float32, device=x.device)
    if not torch.all(s > 0):
        raise ValueError("invalid scale")
    out = finite(x.float() * finite(s))
    if out.shape != x.shape:
        raise ValueError("scale broadcast changed geometry")
    return out


def unpack(packed):
    """Two low-first nibbles per uint8, adjacent along the reduction dimension."""
    if packed.dtype != torch.uint8:
        raise ValueError("expected bytes")
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def affine4(packed, zeros, scales, groups):
    """Unsigned 4-bit values with group index per column and parameters [rows,groups]."""
    q = unpack(packed).float()
    if q.ndim != 2 or zeros.shape != scales.shape or scales.ndim != 2 or scales.shape[0] != q.shape[0]:
        raise ValueError("affine parameter shape")
    if (
        groups.shape != (q.shape[1],)
        or groups.dtype != torch.int64
        or groups.min() < 0
        or groups.max() >= scales.shape[1]
    ):
        raise ValueError("invalid group indices")
    return scaled(q - zeros.float()[:, groups], scales[:, groups])


def fp4(packed, blocks, *, encoding, tensor_scale=None):
    """E2M1 with E8M0 (MX) or positive E4M3FN block scale and a global multiplier (NV)."""
    q = unpack(packed).long()
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=q.device, dtype=torch.float32)
    values = torch.where(q < 8, 1.0, -1.0) * lut[q % 8]
    if encoding == "mx":
        if blocks.dtype != torch.uint8 or (blocks == 255).any() or tensor_scale is not None:
            raise ValueError("invalid MX scale")
        width = 32
        scales = torch.exp2(blocks.float() - 127)
    elif encoding == "nv":
        if (
            blocks.dtype != torch.float8_e4m3fn
            or tensor_scale is None
            or torch.as_tensor(tensor_scale).numel() != 1
        ):
            raise ValueError("invalid NV scale")
        width = 16
        scales = scaled(blocks, tensor_scale)
    else:
        raise ValueError("unsupported format")
    if scales.shape[:-1] != q.shape[:-1] or scales.shape[-1] * width != q.shape[-1]:
        raise ValueError("invalid scale grid")
    return scaled(values, scales.repeat_interleave(width, dim=-1))


def qdq(x, scale, *, encoding):
    """Symmetric, saturating, nearest-even. Scale is a dequantization multiplier."""
    values = finite(x.float())
    scale = torch.as_tensor(scale, device=x.device, dtype=torch.float32)
    scaled(torch.ones_like(values), scale)
    z = values / scale
    if encoding == "int8":
        codes = z.round().clamp(-127, 127).to(torch.int8)
    elif encoding == "e2m1":
        # At a midpoint, choose the code with even low bit. Return unpacked nibbles.
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32)
        edges = (levels[:-1] + levels[1:]) * 0.5
        a = z.abs().clamp_max(6.0)
        idx = torch.bucketize(a, edges)
        odd_ties = (idx % 2 == 1) & (a == edges[idx.clamp_max(6)])
        idx = idx + odd_ties.long()
        codes = (idx + 8 * torch.signbit(z)).to(torch.uint8)
        return codes, scaled(torch.copysign(levels[idx], z), scale)
    elif encoding == "e4m3fn":
        bound = torch.finfo(torch.float8_e4m3fn).max
        codes = z.clamp(-bound, bound).to(torch.float8_e4m3fn)
    else:
        raise ValueError("unsupported quantizer")
    return codes, scaled(codes, scale)


def sparse24(values, indices):
    """Two distinct stored columns per logical group of four."""
    if values.shape != indices.shape or values.shape[-1] != 2 or indices.dtype != torch.int64:
        raise ValueError("sparse layout")
    if (indices < 0).any() or (indices >= 4).any() or (indices[..., 0] == indices[..., 1]).any():
        raise ValueError("invalid mask")
    out = torch.zeros(*values.shape[:-1], 4, device=values.device, dtype=torch.float32)
    return out.scatter_(-1, indices, finite(values.float())).flatten(-2)


def ternary(codes, scale):
    if codes.dtype != torch.int8 or (codes < -1).any() or (codes > 1).any():
        raise ValueError("invalid ternary")
    return scaled(codes, scale)


def linear(x, weights):
    """FP32 matmul after any prescribed Q/DQ. Reject accidental autocast or TF32."""
    if torch.is_autocast_enabled(x.device.type) or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 reference requires highest precision and no autocast")
    return finite(finite(x.float()) @ finite(weights.float()).T)


def dequantize_awq(qweight, qzeros, scales):
    """AWQ GEMM packs eight permuted 4-bit columns in each signed word."""
    import torch

    order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=qweight.device)
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)

    def decode(x):
        nibbles = (x.to(torch.int32).unsqueeze(-1) >> shifts) & 15
        return nibbles[..., order].flatten(1).float()

    q, z = decode(qweight), decode(qzeros)
    if (
        not scales.shape[0]
        or q.shape[0] % scales.shape[0]
        or z.shape != scales.shape
        or q.shape[1] != z.shape[1]
    ):
        raise ValueError("invalid AWQ grouping")
    rows = torch.arange(q.shape[0], device=q.device) // (q.shape[0] // scales.shape[0])
    return ((q - z[rows]) * scales.float()[rows]).t().contiguous()
