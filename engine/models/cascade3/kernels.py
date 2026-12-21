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


def resolve_backend_kernels(
    cfg,
    loaded,
    dev: torch.device,
    max_len: int,
    block_rows: int,
    *,
    sm121_flag: bool,
    mamba_bf16_bmm: bool,
    fp8_prefill_flag: bool,
    fp8_dense_skip: frozenset[str],
    fp8_dense_skip_all: frozenset[str],
    fp8_moe_prefill: bool | None,
    fp8_moe_flag: bool,
    dense_fp8_cache_on: bool,
    mamba_kernels=None,
    attn_kernels=None,
    exl3_kernels=None,
    make_exl3_kernels_fn=None,
):
    """Resolve CUDA backend availability and shared per-family kernel workspaces off the model description."""
    is_cuda = dev.type == "cuda"
    sm121_on = is_cuda and sm121_flag
    fp8_prefill_on = is_cuda and fp8_prefill_flag
    fp8_moe_on = (is_cuda and fp8_moe_flag) if fp8_moe_prefill is None else (is_cuda and bool(fp8_moe_prefill))

    if mamba_kernels is None and sm121_on:
        from tools.k_mamba2_sm121 import Mamba2SM121Kernels

        # Single shared instance across all 23 Mamba-2 layers (required by MixMamba2.commit_layers_multi).
        mamba_kernels = Mamba2SM121Kernels(n_groups=cfg.n_groups, bf16_bmm=mamba_bf16_bmm)
    if attn_kernels is None and sm121_on:
        from tools.k_nope_gqa import NoPEGQAKernels

        # Pass the concrete tensor device (`cuda:0`, not indexless `cuda`) so init & runtime share one key.
        emb = loaded.W["embeddings.weight"]
        ws_dev = emb.device if emb.is_cuda else dev
        attn_kernels = NoPEGQAKernels(
            hq=cfg.num_attention_heads,
            hk=cfg.num_key_value_heads,
            d=cfg.head_dim,
            max_rows=block_rows,
            max_len=max_len,
            device=ws_dev,
        )
    if exl3_kernels is None and (sm121_on or fp8_prefill_on) and make_exl3_kernels_fn is not None:
        any_fp8_dense = fp8_prefill_on and (fp8_dense_skip != fp8_dense_skip_all)
        exl3_kernels = make_exl3_kernels_fn(
            sm121_rows=sm121_on,
            fp8_prefill=any_fp8_dense,
            dense_fp8_cache=(dense_fp8_cache_on and any_fp8_dense),
        )
    return is_cuda, sm121_on, fp8_prefill_on, fp8_moe_on, mamba_kernels, attn_kernels, exl3_kernels


def precapture(srv, drafter, block_rows: int, exl3_weight_cls) -> None:
    """Prewarm DenseFP8Cache (dense projections only) and pre-capture C1 `{1, 2, 4, 8, 16}` graphs."""
    rt = srv.fn
    if rt.device.type != "cuda":
        return
    loaded = getattr(srv, "loaded", None)
    exl3_k = getattr(loaded, "_exl3_kernels", None) if loaded is not None else None
    cache = getattr(exl3_k, "fp8_cache", None) if exl3_k is not None else None
    if cache is not None and cache.enabled and loaded is not None:
        skip_tags = getattr(loaded, "_fp8_dense_skip", frozenset()) or frozenset()

        def _key_skipped(k: str) -> bool:
            if not skip_tags:
                return False
            if k.endswith(".mixer.in_proj"):
                return "mamba_in" in skip_tags
            if k.endswith(".mixer.out_proj"):
                return "mamba_out" in skip_tags
            if k.endswith(".mixer.qkv"):
                return "attn_qkv" in skip_tags
            if k.endswith(".mixer.o_proj"):
                return "attn_o" in skip_tags
            if ".mixer.shared_experts." in k:
                return "shared" in skip_tags
            return False

        dense_ws = []
        for k, w in loaded.W.items():
            if _key_skipped(k):
                continue
            if isinstance(w, exl3_weight_cls) and not w.out_fp32:
                dense_ws.append(w)
            elif isinstance(w, (list, tuple)):
                for p in w:
                    if isinstance(p, exl3_weight_cls) and not p.out_fp32:
                        dense_ws.append(p)
        if dense_ws:
            cache.prewarm(dense_ws)

    if srv.gc is None:
        return
    srv._in_precapture = True
    try:
        srv.restart()
        srv._ensure(block_rows + 8)
        rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
        for b in (2, 4, 8, 16):
            if b <= block_rows:
                rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
        srv.restart()
    finally:
        srv._in_precapture = False


__all__ = [
    "add2_rms_cuda",
    "add_rms_cuda",
    "precapture",
    "resolve_backend_kernels",
    "rmsnorm_cuda",
    "router_forward_cuda",
    "router_gemv_cuda",
    "router_topk_renorm_cuda",
]
