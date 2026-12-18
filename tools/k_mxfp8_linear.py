"""Shared SM121a/SM89+ bit-exact row-invariant W8A16 MXFP8 linear CUDA extension."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F


_DEQ_BUF: dict[torch.device, torch.Tensor] = {}


def _scratch_bf16(dev: torch.device, N: int, K: int) -> torch.Tensor:
    need = N * K
    buf = _DEQ_BUF.get(dev)
    if buf is None or buf.numel() < need:
        buf = _DEQ_BUF[dev] = torch.empty((need,), dtype=torch.bfloat16, device=dev)
    return buf[:need].view(N, K)


@functools.lru_cache(maxsize=1)
def _load_ext():
    from engine import native_build as nb
    from tools import gpu as _gpu

    cu = nb.source(__file__, "mxfp8_linear.cu")
    cpp = nb.source(__file__, "mxfp8_linear.cpp")
    # Deliberately omit --use_fast_math so UE8M0 subnormal code 0 (2^-127) is preserved exact!
    return nb.load(
        name=f"tandem_k_mxfp8_linear_{nb.tag(cu, cpp)}",
        cpp_sources=cpp,
        cuda_sources=cu,
        functions=["mxfp8_linear_sm121_cuda", "mxfp8_dequant_bf16_cuda"],
        extra_cuda_cflags=["-O3", *_gpu.arch_flags("nvfp4_skinny")],
        verbose=False,
    )


def mxfp8_linear_sm121(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    f32: bool = False,
) -> torch.Tensor:
    """Bit-exact row-invariant W8A16 MXFP8 linear (`M<=64` direct SM121a MMA; `M>64` fast CUDA dequant + cuBLAS)."""
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(weight.shape[0])
    dt = torch.float32 if f32 else torch.bfloat16
    if M == 0 or N == 0:
        y = torch.empty((M, N), dtype=dt, device=x.device)
        return y if out is None else out.copy_(y)

    xc = x.contiguous()
    wc = weight.contiguous()
    sc = (scale_inv.view(torch.uint8) if scale_inv.dtype != torch.uint8 else scale_inv).contiguous()
    row_scale = int(sc.shape[0]) == N
    bc = None if bias is None else bias.to(dtype=torch.bfloat16, device=x.device).contiguous()
    ext = _load_ext()
    if M > 64 and not f32:
        w_bf = _scratch_bf16(x.device, N, K)
        ext.mxfp8_dequant_bf16_cuda(wc, sc, w_bf, row_scale)
        y = F.linear(xc, w_bf, bc)
        return y if out is None else out.copy_(y)

    y = (
        out
        if (out is not None and out.is_contiguous() and out.dtype == dt and out.shape == (M, N))
        else torch.empty((M, N), dtype=dt, device=x.device)
    )
    ext.mxfp8_linear_sm121_cuda(xc, wc, sc, bc, y, row_scale)
    return y if (out is None or y is out) else out.copy_(y)


__all__ = ["mxfp8_linear_sm121"]
