"""Plain BF16 weights with a row-invariant projection for short blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.formats.bf16 import Plain


def _host_bf16_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None,
                    f32: bool = False) -> torch.Tensor:
    """Accumulate each row in FP32 so the reduction order is independent of the block size."""
    if x.shape[0] == 0:
        y = x.new_empty((0, w.shape[0]), dtype=torch.float32 if f32 else x.dtype)
    else:
        wf = w.float()
        y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(x.shape[0])])
        if not f32:
            y = y.to(x.dtype)
    return y if out is None else out.copy_(y)


def _cuda_bf16_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None,
                    f32: bool = False) -> torch.Tensor:
    if x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
        # The existing row dispatcher owns device and alignment checks.
        from tools.k_nvfp4_moe import bf16_linear_rows_cuda

        return bf16_linear_rows_cuda(x, w, out=out, f32=f32)
    return _host_bf16_rows(x, w, out=out, f32=f32)


def row_invariant_bf16(device: torch.device, rows_max: int) -> Plain:
    """Bind the block limit once. CUDA prompt chunks retain the library projection."""
    if not 1 <= rows_max <= 64:
        raise ValueError(f"row-invariant BF16 supports 1 to 64 rows, got {rows_max}")
    # PyTorch also calls a HIP device "cuda". The native extension targets NVIDIA.
    if device.type == "cuda" and not getattr(torch.version, "hip", None):
        return Plain(rows=_cuda_bf16_rows, rows_max=rows_max, chunk="linear")
    return Plain(rows=_host_bf16_rows, rows_max=rows_max, cast=True)
