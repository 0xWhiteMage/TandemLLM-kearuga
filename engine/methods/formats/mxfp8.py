"""MXFP8 weights ([32, 32] block float8_e4m3fn + uint8 ue8m0 exponent scales): format strategy & CPU reference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props

BLOCK_M = 32
BLOCK_K = 32


def dequant_mxfp8_block32(q: torch.Tensor, scale_ue8m0: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize a 2D [N, K] float8_e4m3fn tensor with [N, K//32] ([1,32] block) or [ceil(N/32), ceil(K/32)] ([32,32] block) ue8m0 scales."""
    N, K = q.shape
    qf = q.float()
    sc_raw = scale_ue8m0.to(torch.uint8) if scale_ue8m0.dtype != torch.uint8 else scale_ue8m0
    if sc_raw.dtype != torch.uint8:
        sc_raw = sc_raw.view(torch.uint8)
    # Row-wise [1, 32] block scaling (used by real Inkling-2-Mini MXFP8 experts)
    if sc_raw.shape[0] == N:
        pad_k = (-K) % BLOCK_K
        if pad_k:
            qf = F.pad(qf, (0, pad_k))
        kb = qf.shape[1] // BLOCK_K
        exp = sc_raw[:, :kb].to(torch.int32) - 127
        scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
        scale = torch.where(sc_raw[:, :kb] == 255, torch.zeros_like(scale), scale)
        out = (qf.view(N, kb, BLOCK_K) * scale[:, :, None]).view(N, kb * BLOCK_K)[:, :K]
        return out.to(out_dtype)
    pad_n = (-N) % BLOCK_M
    pad_k = (-K) % BLOCK_K
    if pad_n or pad_k:
        qf = F.pad(qf, (0, pad_k, 0, pad_n))
    nb, kb = qf.shape[0] // BLOCK_M, qf.shape[1] // BLOCK_K
    # IEEE-754 E8M0: value = 2**(u8 - 127); 255 is NaN sentinel (treated cleanly via ldexp).
    exp = sc_raw[:nb, :kb].to(torch.int32) - 127
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    scale = torch.where(sc_raw[:nb, :kb] == 255, torch.zeros_like(scale), scale)
    out = qf.view(nb, BLOCK_M, kb, BLOCK_K) * scale[:, None, :, None]
    out = out.view(nb * BLOCK_M, kb * BLOCK_K)[:N, :K]
    return out.to(out_dtype)


@dataclass
class MXFP8Weight:
    """Packed MXFP8 linear weight ([N, K] e4m3fn + [ceil(N/32), ceil(K/32)] ue8m0 scales)."""
    weight: torch.Tensor
    scale_inv: torch.Tensor
    bias: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.weight.shape)

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequant_mxfp8_block32(self.weight, self.scale_inv, out_dtype=dtype)

    def matmul(self, x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
        if x.is_cuda:
            from tools.k_mxfp8_moe import mxfp8_linear
            return mxfp8_linear(x, self.weight, self.scale_inv, bias=self.bias, out=out, f32=f32)
        w = self.dequant(dtype=torch.float32 if f32 else x.dtype)
        xi = x.float() if f32 else x
        bi = self.bias.to(w.dtype) if self.bias is not None else None
        y = F.linear(xi, w, bi)
        if f32:
            y = y.float()
        return y if out is None else out.copy_(y)


@dataclass
class MXFP8MoEBank:
    """3D MXFP8 expert bank: w13 [E, 2I, H] & w2 [E, H, I] with ue8m0 scales."""
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    E: int
    clamp: tuple[float, float] | None = None
    interleaved: bool = False

    def dequant_expert(self, ex: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        return (dequant_mxfp8_block32(self.w13[ex], self.w13_scale[ex], out_dtype=dtype),
                dequant_mxfp8_block32(self.w2[ex], self.w2_scale[ex], out_dtype=dtype))


class MXFP8Linear(Format):
    name = "mxfp8"

    def handles(self, w) -> bool:
        return isinstance(w, MXFP8Weight)

    def bind(self, w: MXFP8Weight, regime: str, device=None, rows: int | None = None) -> Product:
        def run(x2, out=None, f32=False):
            return w.matmul(x2, out=out, f32=f32)
        props = Props(False, "G", False) if regime == "chunk" else Props(True, "R", True)
        return Product(run, props, launches=("MXFP8Weight.matmul",),
                       scalars={"format": self.name, "shape": list(w.shape)})


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert positive power-of-two FP32 MXFP8 scales into uint8 E8M0 exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16/FP32 weight `[N, K]` using its precomputed FP32 or UE8M0 block scale `[m, n]`."""
    m, n = int(scale.shape[0]), int(scale.shape[1])
    if weight.shape[0] % m != 0 or weight.shape[1] % n != 0:
        raise ValueError(f"weight shape {tuple(weight.shape)} not divisible by scale shape {(m, n)}")
    if scale.dtype == torch.uint8:
        e8m0 = scale.contiguous()
        # UE8M0 is an exponent byte, not an FP32 bit pattern: byte 0 is 2**-127 and
        # byte 255 is the sentinel decoded as a zero scale by the dequantizer.
        exp = e8m0.to(torch.int32) - 127
        scale_f32 = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
        scale_f32 = torch.where(e8m0 == 255, torch.zeros_like(scale_f32), scale_f32)
    else:
        scale_f32 = scale.float().contiguous()
        e8m0 = mxfp8_scale_exponents(scale_f32)
    # A zero/sentinel scale quantizes to zero rather than dividing by zero.
    inv_scale = torch.where(scale_f32 == 0, torch.zeros_like(scale_f32), scale_f32.reciprocal())
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.float().view(m, bm, n, bn) * inv_scale.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(torch.float8_e4m3fn)
    qweight = scaled.clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn).contiguous()
    return qweight, e8m0


__all__ = [
    "BLOCK_K",
    "BLOCK_M",
    "MXFP8Linear",
    "MXFP8MoEBank",
    "MXFP8Weight",
    "dequant_mxfp8_block32",
    "mxfp8_scale_exponents",
    "quantize_weight_to_mxfp8",
]
