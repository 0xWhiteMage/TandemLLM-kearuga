"""MXFP4 weights ([1, 32]-block E2M1 packed uint8 + uint8 UE8M0 exponent scales): format strategy & reference.

Storage layout (OCP MXFP4):
  - `weight` (or `packed`): `uint8 [..., K // 2]` — two FP4 E2M1 codes per byte, low nibble = even K index,
    high nibble = odd K index (`[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`).
  - `scale`: `uint8 [..., K // 32]` — IEEE-754 E8M0 unbiased exponent (`2**(u8 - 127)`; `255` = NaN sentinel
    treated as zero scale, `0` = `2**-127`).

Shared across every model family that ships native MXFP4 linear layers or routed expert banks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props

BLOCK_K = 32

_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def ue8m0_to_float(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 E8M0 exponent bytes into FP32 power-of-two scales (255 sentinel -> 0.0)."""
    sc = scale_u8.to(torch.uint8) if scale_u8.dtype != torch.uint8 else scale_u8
    exp = sc.to(torch.int32) - 127
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    return torch.where(sc == 255, torch.zeros_like(scale), scale)


def dequant_mxfp4_block32(
    packed: torch.Tensor,
    scale_ue8m0: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference dequantizer for `[1, 32]`-block MXFP4 weights.

    Args:
        packed: `uint8 [..., K // 2]` (low nibble = even K, high nibble = odd K).
        scale_ue8m0: `uint8 [..., K // 32]` E8M0 exponent scales.
        out_dtype: output floating-point dtype.
    """
    lut = _E2M1_LUT.to(device=packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    K = vals.shape[-1]
    kb = scale_ue8m0.shape[-1]
    if kb * BLOCK_K < K:
        raise ValueError(f"MXFP4 scale blocks {kb} * {BLOCK_K} < K={K}")
    scale = ue8m0_to_float(scale_ue8m0[..., : (K + BLOCK_K - 1) // BLOCK_K])
    pad_k = (-K) % BLOCK_K
    if pad_k:
        vals = F.pad(vals, (0, pad_k))
    out = (vals.reshape(*vals.shape[:-1], vals.shape[-1] // BLOCK_K, BLOCK_K) * scale.unsqueeze(-1)).reshape(
        *vals.shape
    )[..., :K]
    return out.to(out_dtype)


def quantize_mxfp4_block32(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference MXFP4 (`[1, 32]` block E2M1 + UE8M0) quantizer for synthetic tests and fixtures."""
    wf = weight.float()
    K = wf.shape[-1]
    if K % BLOCK_K != 0:
        raise ValueError(f"MXFP4 requires K divisible by {BLOCK_K}, got {K}")
    blocks = wf.reshape(*wf.shape[:-1], K // BLOCK_K, BLOCK_K)
    amax = blocks.abs().amax(dim=-1)
    # Choose upward power-of-two scale so max(abs(x)) / scale <= 6.0 (E2M1 max)
    raw = (amax / 6.0).clamp(min=2.0**-126)
    bits = raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (((bits & 0x7FFFFF) != 0).to(torch.int32))
    exp = exp.clamp(1, 254)
    scale_u8 = torch.where(amax == 0, torch.zeros_like(exp), exp).to(torch.uint8)
    scale = ue8m0_to_float(scale_u8)
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    scaled = (blocks * inv.unsqueeze(-1)).clamp(-6.0, 6.0)
    lut = _E2M1_LUT.to(device=wf.device)
    # Nearest E2M1 code (prefer positive zero for 0.0)
    pos_lut = lut[:8]
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    idx = (mag.unsqueeze(-1) - pos_lut).abs().argmin(dim=-1).to(torch.uint8)
    codes = torch.where(idx == 0, torch.zeros_like(idx), (sign << 3) | idx)
    codes = codes.reshape(*wf.shape[:-1], K // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    return packed, scale_u8.contiguous()


@dataclass
class MXFP4Weight:
    """Packed 2D MXFP4 linear weight (`[N, K // 2]` uint8 + `[N, K // 32]` uint8 UE8M0 scales)."""

    weight: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.weight.shape[0]), int(self.weight.shape[1]) * 2)

    @property
    def nbytes(self) -> int:
        b = int(self.weight.numel()) * int(self.weight.element_size())
        b += int(self.scale.numel()) * int(self.scale.element_size())
        if self.bias is not None:
            b += int(self.bias.numel()) * int(self.bias.element_size())
        return b

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequant_mxfp4_block32(self.weight, self.scale, out_dtype=dtype)

    def matmul(self, x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
        if x.is_cuda:
            from tools.k_mxfp4_moe import mxfp4_linear
            return mxfp4_linear(x, self.weight, self.scale, bias=self.bias, out=out, f32=f32)
        w = self.dequant(dtype=torch.float32 if f32 else x.dtype)
        xi = x.float() if f32 else x
        bi = self.bias.to(w.dtype) if self.bias is not None else None
        if xi.shape[0] <= 1:
            y = F.linear(xi, w, bi)
        else:
            y = torch.cat([F.linear(xi[i:i + 1], w, bi) for i in range(xi.shape[0])], dim=0)
        if f32:
            y = y.float()
        return y if out is None else out.copy_(y)


@dataclass
class MXFP4MoEBank:
    """3D MXFP4 expert bank for gated (`w13 [E, 2I, H//2]`) or non-gated (`w1 [E, I, H//2]`) experts.

    Attributes:
        w1: `uint8 [E, N1, H // 2]` packed E2M1 weights (`N1 = I` for non-gated, `2*I` for gated).
        w1_scale: `uint8 [E, N1, H // 32]` UE8M0 scales.
        w2: `uint8 [E, H_out, I // 2]` packed E2M1 down-projection weights.
        w2_scale: `uint8 [E, H_out, I // 32]` UE8M0 scales.
        E: number of experts.
        gated: True if `w1` packs `[gate | up]` (`2*I` rows), False for non-gated single projection (`I` rows).
        activation: `"swiglu"`, `"relu2"`, or `"clamped_relu2"`.
        clamp_scale: tanh clamp scale for `"clamped_relu2"` (e.g. `16.0`), or None.
    """

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    E: int
    gated: bool = False
    activation: str = "clamped_relu2"
    clamp_scale: float | None = 16.0

    @property
    def intermediate_size(self) -> int:
        n1 = int(self.w1.shape[1])
        return n1 // 2 if self.gated else n1

    @property
    def hidden_size(self) -> int:
        return int(self.w1.shape[2]) * 2

    @property
    def out_size(self) -> int:
        return int(self.w2.shape[1])

    @property
    def nbytes(self) -> int:
        return (
            int(self.w1.numel())
            + int(self.w1_scale.numel())
            + int(self.w2.numel())
            + int(self.w2_scale.numel())
        )

    def dequant_expert(self, ex: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            dequant_mxfp4_block32(self.w1[ex], self.w1_scale[ex], out_dtype=dtype),
            dequant_mxfp4_block32(self.w2[ex], self.w2_scale[ex], out_dtype=dtype),
        )


class MXFP4Linear(Format):
    name = "mxfp4"

    def handles(self, w) -> bool:
        return isinstance(w, MXFP4Weight)

    def bind(self, w: MXFP4Weight, regime: str, device=None, rows: int | None = None) -> Product:
        def run(x2, out=None, f32=False):
            return w.matmul(x2, out=out, f32=f32)

        return Product(
            run,
            Props(True, "R", True),
            launches=("MXFP4Weight.matmul",),
            scalars={"format": self.name, "shape": list(w.shape)},
        )


__all__ = [
    "BLOCK_K",
    "MXFP4Linear",
    "MXFP4MoEBank",
    "MXFP4Weight",
    "dequant_mxfp4_block32",
    "quantize_mxfp4_block32",
    "ue8m0_to_float",
]
