"""Cascade-3 SM121a fused deterministic Residual+RMSNorm and FP32 Router+Top-k kernels.

Strictly family-local under `engine/models/cascade3/` (`csrc/kernels/{residual.cu, router.cu, bindings.cpp}`).
Compiled with `-O3 -lineinfo` (never `--use_fast_math`) for exact IEEE-754 bitwise row invariance
(`M=1 == M=k` for all `M=1..16384`) and exact two-rounding BF16 MoE residual seam semantics.
"""

from __future__ import annotations

import functools
import os
import sys

import torch

from tools import gpu as _gpu


def _ensure_toolchain_on_path() -> None:
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep) if cur else []
    for d in (
        os.path.dirname(sys.executable),
        os.path.dirname(os.path.realpath(sys.executable)),
        "/usr/local/cuda/bin",
    ):
        if d and os.path.isdir(d) and d not in parts:
            parts.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(parts)


@functools.lru_cache(maxsize=1)
def _cuda_ext():
    """Compile and cache `engine/models/cascade3/csrc/kernels/{residual.cu,router.cu,bindings.cpp}`."""
    _ensure_toolchain_on_path()
    from engine import native_build as nb

    cu_res = nb.source(__file__, "residual.cu")
    cu_rtr = nb.source(__file__, "router.cu")
    cpp = nb.source(__file__, "bindings.cpp")
    tag = nb.tag(cpp, cu_res, cu_rtr)
    return nb.load(
        f"cascade3_ops_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[cu_res, cu_rtr],
        functions=[
            "cascade3_rmsnorm_cuda",
            "cascade3_add_rms_cuda",
            "cascade3_add2_rms_cuda",
            "cascade3_router_gemv_cuda",
            "cascade3_router_topk_renorm_cuda",
        ],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("fn_seq_kernels")],
        verbose=False,
    )


def _as_bf16_2d(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.bfloat16:
        t = t.to(torch.bfloat16)
    if t.dim() != 2 or t.stride(1) != 1:
        t = t.reshape(-1, t.shape[-1]).contiguous()
    return t


def _as_norm_w(w: torch.Tensor) -> torch.Tensor:
    if w.dtype not in (torch.bfloat16, torch.float32):
        w = w.float()
    return w.reshape(-1).contiguous()


def rmsnorm_cuda(h: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused deterministic SM121a RMSNorm (`RMS_ONLY`, preserves `h` untouched)."""
    orig_shape = h.shape
    h2 = _as_bf16_2d(h)
    w1 = _as_norm_w(w)
    out_norm = torch.empty_like(h2)
    if h2.shape[0] > 0:
        _cuda_ext().cascade3_rmsnorm_cuda(h2, w1, out_norm, float(eps))
    return out_norm.view(orig_shape)


def add_rms_cuda(
    h: torch.Tensor,
    d: torch.Tensor | None,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused deterministic SM121a single-addend residual seam (`ADD_RMS` or `RMS_ONLY`)."""
    if d is None:
        h_bf = h if h.dtype == torch.bfloat16 else h.to(torch.bfloat16)
        return h_bf, rmsnorm_cuda(h_bf, w, eps)
    orig_shape = h.shape
    h2 = _as_bf16_2d(h)
    d2 = _as_bf16_2d(d)
    w1 = _as_norm_w(w)
    out_h = torch.empty_like(h2)
    out_norm = torch.empty_like(h2)
    if h2.shape[0] > 0:
        _cuda_ext().cascade3_add_rms_cuda(h2, d2, w1, out_h, out_norm, float(eps))
    return out_h.view(orig_shape), out_norm.view(orig_shape)


def add2_rms_cuda(
    h: torch.Tensor,
    d_routed: torch.Tensor,
    d_shared: torch.Tensor,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused deterministic SM121a 2-rounding MoE residual seam (`ADD2_RMS`)."""
    orig_shape = h.shape
    h2 = _as_bf16_2d(h)
    dr2 = _as_bf16_2d(d_routed)
    ds2 = _as_bf16_2d(d_shared)
    w1 = _as_norm_w(w)
    out_h = torch.empty_like(h2)
    out_norm = torch.empty_like(h2)
    if h2.shape[0] > 0:
        _cuda_ext().cascade3_add2_rms_cuda(h2, dr2, ds2, w1, out_h, out_norm, float(eps))
    return out_h.view(orig_shape), out_norm.view(orig_shape)


def router_gemv_cuda(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    apply_sigmoid: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bitwise row-invariant FP32 router GEMV (`M=1 == M=k`), optional fused sigmoid."""
    if x.dtype not in (torch.bfloat16, torch.float32):
        x = x.to(torch.bfloat16)
    x2 = x if (x.dim() == 2 and x.stride(1) == 1) else x.reshape(-1, x.shape[-1]).contiguous()
    wc = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    M, E = int(x2.shape[0]), int(wc.shape[0])
    if out is None:
        out = torch.empty((M, E), dtype=torch.float32, device=x2.device)
    if M > 0 and E > 0:
        _cuda_ext().cascade3_router_gemv_cuda(x2, wc, out, bool(apply_sigmoid))
    return out


def router_topk_renorm_cuda(
    scores_or_logits: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    *,
    scale: float = 2.5,
    eps: float = 1e-20,
    apply_sigmoid: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic warp-level top-k with lower-index tie-break and ordered FP32 renorm."""
    x2 = (
        scores_or_logits
        if (scores_or_logits.dtype == torch.float32 and scores_or_logits.dim() == 2 and scores_or_logits.stride(1) == 1)
        else scores_or_logits.float().reshape(-1, scores_or_logits.shape[-1]).contiguous()
    )
    bf = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    M = int(x2.shape[0])
    out_ids = torch.empty((M, int(k)), dtype=torch.int32, device=x2.device)
    out_wts = torch.empty((M, int(k)), dtype=torch.float32, device=x2.device)
    if M > 0:
        _cuda_ext().cascade3_router_topk_renorm_cuda(
            x2, bf, out_ids, out_wts, int(k), float(scale), float(eps), bool(apply_sigmoid)
        )
    return out_ids, out_wts


def router_forward_cuda(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    bias: torch.Tensor,
    k: int = 6,
    *,
    scale: float = 2.5,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2-launch CUDA router: Stage 1 `router_gemv_cuda(..., apply_sigmoid=True)` -> Stage 2 `router_topk_renorm_cuda(..., apply_sigmoid=False)`."""
    scores = router_gemv_cuda(x, w_gate, apply_sigmoid=True)
    return router_topk_renorm_cuda(scores, bias, k, scale=scale, eps=eps, apply_sigmoid=False)


__all__ = [
    "add2_rms_cuda",
    "add_rms_cuda",
    "rmsnorm_cuda",
    "router_forward_cuda",
    "router_gemv_cuda",
    "router_topk_renorm_cuda",
]
