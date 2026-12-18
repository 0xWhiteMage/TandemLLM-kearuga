"""Shared CUDA/Triton kernels for multi-stream static-logit wide residuals (`residual.wide`).

One CTA per token row (`Props(True, "R", True)` — strictly row-invariant across M=1..4096+):
  - `wide_read_rmsnorm(R, read_logit, norm_w, eps, [read_logit2, norm_w2])`:
      Fuses 1 or 2 independent wide-residual stream reads + RMSNorm in a single launch.
  - `wide_write(R, update, write_logit, retention_logit, max_forget)`:
      Fuses retention scaling + write update across all S streams in a single launch.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _wide_read_rmsnorm_kernel(
        R_ptr,
        rl1_ptr,
        w1_ptr,
        out1_ptr,
        rl2_ptr,
        w2_ptr,
        out2_ptr,
        stride_r_m,
        stride_r_s,
        stride_o1,
        stride_o2,
        eps,
        S: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        READ2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        r_base = R_ptr + row * stride_r_m

        mix1 = tl.zeros([BLOCK_H], dtype=tl.float32)
        mix2 = tl.zeros([BLOCK_H], dtype=tl.float32)

        for s in tl.static_range(S):
            x = tl.load(r_base + s * stride_r_s + cols, mask=mask, other=0.0)
            l1 = tl.load(rl1_ptr + s).to(tl.float32)
            f1 = (1.0 / (1.0 + tl.exp(-l1))).to(x.dtype).to(tl.float32)
            mix1 += f1 * x.to(tl.float32)
            if READ2:
                l2 = tl.load(rl2_ptr + s).to(tl.float32)
                f2 = (1.0 / (1.0 + tl.exp(-l2))).to(x.dtype).to(tl.float32)
                mix2 += f2 * x.to(tl.float32)

        w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0)
        x1 = mix1.to(w1.dtype).to(tl.float32)
        var1 = tl.sum(x1 * x1, axis=0) / H
        o1 = (x1 * tl.rsqrt(var1 + eps) * w1.to(tl.float32)).to(w1.dtype)
        tl.store(out1_ptr + row * stride_o1 + cols, o1, mask=mask)

        if READ2:
            w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0)
            x2 = mix2.to(w2.dtype).to(tl.float32)
            var2 = tl.sum(x2 * x2, axis=0) / H
            o2 = (x2 * tl.rsqrt(var2 + eps) * w2.to(tl.float32)).to(w2.dtype)
            tl.store(out2_ptr + row * stride_o2 + cols, o2, mask=mask)

    @triton.jit
    def _wide_write_kernel(
        R_ptr,
        U_ptr,
        wl_ptr,
        retl_ptr,
        out_ptr,
        stride_r_m,
        stride_r_s,
        stride_u,
        stride_o_m,
        stride_o_s,
        max_forget,
        S: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        u = tl.load(U_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        r_base = R_ptr + row * stride_r_m
        o_base = out_ptr + row * stride_o_m
        for s in tl.static_range(S):
            x = tl.load(r_base + s * stride_r_s + cols, mask=mask, other=0.0)
            wl = tl.load(wl_ptr + s).to(tl.float32)
            retl = tl.load(retl_ptr + s).to(tl.float32)
            w = tl.sigmoid(wl) * 2.0
            a = 1.0 - max_forget * tl.sigmoid(-retl)
            y = (x.to(tl.float32) * a + u * w).to(x.dtype)
            tl.store(o_base + s * stride_o_s + cols, y, mask=mask)

    @triton.jit
    def _wide_write_and_read_rmsnorm_kernel(
        R_ptr,
        U_ptr,
        wl_ptr,
        retl_ptr,
        out_r_ptr,
        rl1_ptr,
        w1_ptr,
        out1_ptr,
        rl2_ptr,
        w2_ptr,
        out2_ptr,
        stride_r_m,
        stride_r_s,
        stride_u,
        stride_or_m,
        stride_or_s,
        stride_o1,
        stride_o2,
        max_forget,
        eps,
        S: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        READ2: tl.constexpr,
    ):
        """Bit-exact fused wide_write + next site wide_read_rmsnorm (avoids re-reading S-stream R_new)."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        u = tl.load(U_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        r_base = R_ptr + row * stride_r_m
        o_base = out_r_ptr + row * stride_or_m

        mix1 = tl.zeros([BLOCK_H], dtype=tl.float32)
        mix2 = tl.zeros([BLOCK_H], dtype=tl.float32)

        for s in tl.static_range(S):
            x = tl.load(r_base + s * stride_r_s + cols, mask=mask, other=0.0)
            wl = tl.load(wl_ptr + s).to(tl.float32)
            retl = tl.load(retl_ptr + s).to(tl.float32)
            w = tl.sigmoid(wl) * 2.0
            a = 1.0 - max_forget * tl.sigmoid(-retl)
            y = (x.to(tl.float32) * a + u * w).to(x.dtype)
            tl.store(o_base + s * stride_or_s + cols, y, mask=mask)

            l1 = tl.load(rl1_ptr + s).to(tl.float32)
            f1 = (1.0 / (1.0 + tl.exp(-l1))).to(y.dtype).to(tl.float32)
            mix1 += f1 * y.to(tl.float32)
            if READ2:
                l2 = tl.load(rl2_ptr + s).to(tl.float32)
                f2 = (1.0 / (1.0 + tl.exp(-l2))).to(y.dtype).to(tl.float32)
                mix2 += f2 * y.to(tl.float32)

        w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0)
        x1 = mix1.to(w1.dtype).to(tl.float32)
        var1 = tl.sum(x1 * x1, axis=0) / H
        o1 = (x1 * tl.rsqrt(var1 + eps) * w1.to(tl.float32)).to(w1.dtype)
        tl.store(out1_ptr + row * stride_o1 + cols, o1, mask=mask)

        if READ2:
            w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0)
            x2 = mix2.to(w2.dtype).to(tl.float32)
            var2 = tl.sum(x2 * x2, axis=0) / H
            o2 = (x2 * tl.rsqrt(var2 + eps) * w2.to(tl.float32)).to(w2.dtype)
            tl.store(out2_ptr + row * stride_o2 + cols, o2, mask=mask)

    @triton.jit
    def _clamped_relu2_kernel(
        X_ptr,
        O_ptr,
        N,
        inv_scale,
        scale,
        BLOCK: tl.constexpr,
    ):
        """Exact single-pass clamped-ReLU2 preserving BF16 rounding before squaring (`relu(bf16(s * tanh(x/s)))^2`)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
        pos = tl.maximum(x, 0.0)
        z = pos * inv_scale
        # Exact IEEE exp(-2z) -> tanh(z) = (1 - e) / (1 + e), zero for x <= 0
        e = tl.exp(-2.0 * z)
        th = tl.where(x > 0.0, (1.0 - e) / (1.0 + e), 0.0)
        c = (scale * th).to(O_ptr.dtype.element_ty)
        y = (c.to(tl.float32) * c.to(tl.float32)).to(O_ptr.dtype.element_ty)
        tl.store(O_ptr + offs, y, mask=m)

    @triton.jit
    def _rmsnorm_rows_kernel(
        X_ptr,
        W_ptr,
        O_ptr,
        stride_x,
        stride_o,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Strictly row-invariant 1-CTA-per-row RMSNorm (M=1 == M=K bitwise across all H)."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / H
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        o = (xf * tl.rsqrt(var + eps) * w).to(x.dtype)
        tl.store(O_ptr + row * stride_o + cols, o, mask=mask)


def rmsnorm_rows(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Strictly row-invariant RMSNorm `[M, H]` -> `[M, H]` on CUDA (CPU falls back to `rms_reference`)."""
    if not (HAVE_TRITON and x.is_cuda):
        from engine.methods.ops.norm_rms import rms_reference

        return rms_reference(x, w, eps)
    xc = x.contiguous()
    M = int(xc.shape[0])
    H = int(xc.shape[-1])
    out = torch.empty_like(xc)
    if M == 0:
        return out
    BLOCK_H = triton.next_power_of_2(H)
    _rmsnorm_rows_kernel[(M,)](
        xc,
        w.contiguous(),
        out,
        xc.stride(0),
        out.stride(0),
        float(eps),
        H=H,
        BLOCK_H=BLOCK_H,
        num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    return out


def wide_read_rmsnorm(
    R: torch.Tensor,
    read_logit: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    read_logit2: torch.Tensor | None = None,
    norm_w2: torch.Tensor | None = None,
):
    """Fused 1- or 2-reader wide-residual mix + RMSNorm on CUDA (falls back to reference on CPU)."""
    if not (HAVE_TRITON and R.is_cuda):
        from engine.methods.ops.residual_wide import wide_read_rmsnorm_reference

        o1 = wide_read_rmsnorm_reference(R, read_logit, norm_w, eps)
        if read_logit2 is None:
            return o1
        return o1, wide_read_rmsnorm_reference(R, read_logit2, norm_w2, eps)

    M, S, H = R.shape
    out1 = torch.empty((M, H), dtype=norm_w.dtype, device=R.device)
    read2 = read_logit2 is not None and norm_w2 is not None
    out2 = torch.empty((M, H), dtype=norm_w2.dtype, device=R.device) if read2 else out1
    if M == 0:
        return (out1, out2) if read2 else out1
    BLOCK_H = triton.next_power_of_2(H)
    _wide_read_rmsnorm_kernel[(M,)](
        R,
        read_logit,
        norm_w,
        out1,
        read_logit2 if read2 else read_logit,
        norm_w2 if read2 else norm_w,
        out2,
        R.stride(0),
        R.stride(1),
        out1.stride(0),
        out2.stride(0),
        float(eps),
        S=S,
        H=H,
        BLOCK_H=BLOCK_H,
        READ2=read2,
        num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    return (out1, out2) if read2 else out1


def wide_write(
    R: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    """Fused multi-stream wide-residual write + retention on CUDA (falls back to reference on CPU)."""
    if not (HAVE_TRITON and R.is_cuda):
        from engine.methods.ops.residual_wide import wide_write_reference

        return wide_write_reference(R, update, write_logit, retention_logit, max_forget)

    M, S, H = R.shape
    out = torch.empty_like(R)
    if M == 0:
        return out
    BLOCK_H = triton.next_power_of_2(H)
    _wide_write_kernel[(M,)](
        R,
        update,
        write_logit,
        retention_logit,
        out,
        R.stride(0),
        R.stride(1),
        update.stride(0),
        out.stride(0),
        out.stride(1),
        float(max_forget),
        S=S,
        H=H,
        BLOCK_H=BLOCK_H,
        num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    return out


def wide_write_and_read_rmsnorm(
    R: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    read_logit2: torch.Tensor | None = None,
    norm_w2: torch.Tensor | None = None,
):
    """Fused multi-stream wide_write + next wide_read_rmsnorm (0-bit identical to unfused pair)."""
    read2 = read_logit2 is not None and norm_w2 is not None
    if not (HAVE_TRITON and R.is_cuda):
        from engine.methods.ops.residual_wide import wide_read_rmsnorm_reference, wide_write_reference

        R_new = wide_write_reference(R, update, write_logit, retention_logit, max_forget)
        o1 = wide_read_rmsnorm_reference(R_new, read_logit, norm_w, eps)
        if not read2:
            return R_new, o1
        return R_new, o1, wide_read_rmsnorm_reference(R_new, read_logit2, norm_w2, eps)

    M, S, H = R.shape
    out_r = torch.empty_like(R)
    out1 = torch.empty((M, H), dtype=norm_w.dtype, device=R.device)
    out2 = torch.empty((M, H), dtype=norm_w2.dtype, device=R.device) if read2 else out1
    if M == 0:
        return (out_r, out1, out2) if read2 else (out_r, out1)
    BLOCK_H = triton.next_power_of_2(H)
    _wide_write_and_read_rmsnorm_kernel[(M,)](
        R,
        update,
        write_logit,
        retention_logit,
        out_r,
        read_logit,
        norm_w,
        out1,
        read_logit2 if read2 else read_logit,
        norm_w2 if read2 else norm_w,
        out2,
        R.stride(0),
        R.stride(1),
        update.stride(0),
        out_r.stride(0),
        out_r.stride(1),
        out1.stride(0),
        out2.stride(0),
        float(max_forget),
        float(eps),
        S=S,
        H=H,
        BLOCK_H=BLOCK_H,
        READ2=read2,
        num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    return (out_r, out1, out2) if read2 else (out_r, out1)


def clamped_relu2_cuda(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Single-pass vectorized Triton clamped-ReLU2 (`relu(bf16(scale * tanh(x / scale)))^2`), row-invariant."""
    xc = x.contiguous()
    n = int(xc.numel())
    out = torch.empty_like(xc)
    if n == 0:
        return out
    BLOCK = 1024
    _clamped_relu2_kernel[(triton.cdiv(n, BLOCK),)](
        xc,
        out,
        n,
        1.0 / float(clamp_scale),
        float(clamp_scale),
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out


__all__ = ["clamped_relu2_cuda", "rmsnorm_rows", "wide_read_rmsnorm", "wide_write", "wide_write_and_read_rmsnorm"]
