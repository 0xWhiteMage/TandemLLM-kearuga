"""Shared CUDA/Triton kernels for Gated DeltaProduct (`mix.gdp`: K-step Householder delta rule).

Supports any `num_householder >= 1` (`K_h = 3` for 3-step GDP, `K_h = 1` reduces to standard GDN):
  - `gdp_pre`: fused causal conv1d (k=4) + SiLU + FP32 softplus log-decay + FP32 sigmoid beta.
  - `gdp_rows`: register-resident FP32 state-tile kernel (`[BV, Dk]`, `BV=8/16`, `Dk=128`) running all
    `K_h` sequential Householder updates in registers with tree-walk `gctl` load/save scratch tiles,
    reading/writing the 24 MiB state ONCE per decode step (`Props(True, "R", False)`).
  - `gate_then_grouped_rmsnorm`: fused `rmsnorm_grouped(o * act(gate), eps) * weight` (gate BEFORE norm!).
  - `gdp_chunk_wy`: blocked WY chunked prefill (`B=16` tokens = `L=48` internal updates for `K_h=3`) using
    stable FP32 forward substitution in small triangular tiles (`(I + L) D = B`) so SM121a gets fast
    tensor-core prefill without cuDNN Frost (SM100-only) and without materializing a `3T` sequence!
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _ld

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


@functools.lru_cache(maxsize=1)
def _load_gdp_ext():
    from engine import native_build as nb
    from tools import gpu as _gpu

    cu = nb.source(__file__, "gdp.cu")
    cpp = nb.source(__file__, "gdp.cpp")
    return nb.load(
        name=f"tandem_k_gdp_{nb.tag(cu, cpp)}",
        cpp_sources=cpp,
        cuda_sources=cu,
        functions=[
            "gdp_seq_prefill_cuda",
            "gdp_wy_prefill_cuda",
            "gdp_conv_silu_multi_cuda",
            "gdp_rows_multi_cuda",
            "gdp_commit_indexed_cuda",
            "gdp_commit_layers_multi_cuda",
        ],
        extra_cuda_cflags=["-O3", *_gpu.arch_flags("fn_seq_kernels")],
        verbose=False,
    )


if HAVE_TRITON:

    @triton.jit
    def _gate_then_grouped_rmsnorm_kernel(
        o_ptr,
        z_ptr,
        w_ptr,
        out_ptr,
        stride_om,
        stride_zm,
        stride_outm,
        eps,
        D_TOTAL: tl.constexpr,
        GROUP: tl.constexpr,
        SIGMOID: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        grp = tl.program_id(1).to(tl.int64)
        offs = grp * GROUP + tl.arange(0, GROUP)
        o = tl.load(o_ptr + row * stride_om + offs).to(tl.float32)
        z = tl.load(z_ptr + row * stride_zm + offs).to(tl.float32)
        g = tl.sigmoid(z) if SIGMOID else (z * tl.sigmoid(z))
        xg = o * g
        var = tl.sum(xg * xg, axis=0) / GROUP
        inv = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs).to(tl.float32)
        y = (xg * inv * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_outm + offs, y)

    @triton.jit
    def _gdp_conv_silu_kernel(
        x_ptr,
        state_ptr,
        wc_ptr,
        src_ptr,
        out_ptr,
        out_x_ptr,
        stride_xm,
        stride_st_c,
        stride_wc_c,
        stride_src_m,
        stride_om,
        stride_oxm,
        C: tl.constexpr,
        S_TAPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAVE_X: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for j in tl.static_range(S_TAPS):
            s_idx = tl.load(src_ptr + row * stride_src_m + j).to(tl.int64)
            w_j = tl.load(wc_ptr + cols * stride_wc_c + j, mask=mask, other=0.0).to(tl.float32)
            if s_idx >= 0:
                v = tl.load(x_ptr + s_idx * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            else:
                st_col = -1 - s_idx
                v = tl.load(state_ptr + cols * stride_st_c + st_col, mask=mask, other=0.0).to(tl.float32)
            acc += w_j * v
        w_last = tl.load(wc_ptr + cols * stride_wc_c + S_TAPS, mask=mask, other=0.0).to(tl.float32)
        x_raw = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
        if SAVE_X:
            tl.store(out_x_ptr + row * stride_oxm + cols, x_raw.to(out_x_ptr.dtype.element_ty), mask=mask)
        x_cur = x_raw.to(tl.float32)
        acc += w_last * x_cur
        y = (acc * tl.sigmoid(acc)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_om + cols, y, mask=mask)

    @triton.jit
    def _gdp_conv_silu_chain3_kernel(
        x_ptr,
        state_ptr,
        wc_ptr,
        out_ptr,
        stride_xm,
        stride_st_c,
        stride_wc_c,
        stride_om,
        M,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BT: tl.constexpr,
    ):
        """Tiled causal depthwise conv1d (k=4, S_taps=3) + SiLU for contiguous prompt chains.
        Processes BT consecutive tokens per CTA, sliding the 3 history rows in registers (3.5x fewer X loads!)."""
        t0 = tl.program_id(0).to(tl.int64) * BT
        pid_c = tl.program_id(1).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C

        w0 = tl.load(wc_ptr + cols * stride_wc_c + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(wc_ptr + cols * stride_wc_c + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(wc_ptr + cols * stride_wc_c + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(wc_ptr + cols * stride_wc_c + 3, mask=mask, other=0.0).to(tl.float32)

        # Load initial 3 history taps for token t0: positions t0-3, t0-2, t0-1
        p0 = t0 - 3
        p1 = t0 - 2
        p2 = t0 - 1
        if p0 >= 0:
            h0 = tl.load(x_ptr + p0 * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            h0 = tl.load(state_ptr + cols * stride_st_c + (3 + p0), mask=mask, other=0.0).to(tl.float32)
        if p1 >= 0:
            h1 = tl.load(x_ptr + p1 * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            h1 = tl.load(state_ptr + cols * stride_st_c + (3 + p1), mask=mask, other=0.0).to(tl.float32)
        if p2 >= 0:
            h2 = tl.load(x_ptr + p2 * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            h2 = tl.load(state_ptr + cols * stride_st_c + (3 + p2), mask=mask, other=0.0).to(tl.float32)

        for dt in tl.static_range(BT):
            row = t0 + dt
            if row < M:
                cur = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
                acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur
                y = (acc * tl.sigmoid(acc)).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + row * stride_om + cols, y, mask=mask)
                h0 = h1
                h1 = h2
                h2 = cur

    @triton.jit
    def _gdp_rows_kernel(
        y_ptr,
        g_ptr,
        beta_ptr,
        S_ptr,
        tiles_ptr,
        ctl_ptr,
        out_ptr,
        stride_ym,
        stride_gm,
        stride_bm,
        stride_sh,
        stride_sv,
        stride_ts,
        stride_th,
        stride_tv,
        stride_om,
        stride_oh,
        M,
        H: tl.constexpr,
        K_H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BV: tl.constexpr,
        Q_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        WRITE_FINAL: tl.constexpr,
    ):
        """Register-resident `[BV, DK]` FP32 state kernel executing all `K_H` Householder steps per row."""
        h = tl.program_id(0).to(tl.int64)
        vt = tl.program_id(1).to(tl.int64)
        offs_v = vt * BV + tl.arange(0, BV)
        offs_k = tl.arange(0, DK)
        v_mask = offs_v < DV
        inv_sqrt_dk = 1.0 / tl.sqrt(float(DK))

        # Current state tile in registers: [BV, DK] fp32
        cur = tl.zeros([BV, DK], dtype=tl.float32)
        s_head_ptr = S_ptr + h * stride_sh

        for m in range(M):
            ld = tl.load(ctl_ptr + m * 2).to(tl.int64)
            sv = tl.load(ctl_ptr + m * 2 + 1).to(tl.int64)

            if ld == -2:
                cur = tl.load(
                    s_head_ptr + offs_v[:, None] * stride_sv + offs_k[None, :],
                    mask=v_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            elif ld >= 0:
                t_ptr = tiles_ptr + ld * stride_ts + h * stride_th
                cur = tl.load(
                    t_ptr + offs_v[:, None] * stride_tv + offs_k[None, :],
                    mask=v_mask[:, None],
                    other=0.0,
                ).to(tl.float32)

            # Decay once per token
            gm = tl.load(g_ptr + m * stride_gm + h).to(tl.float32)
            cur = cur * tl.exp(gm)

            y_row = y_ptr + m * stride_ym
            # K_H sequential Householder updates in registers
            for j in tl.static_range(K_H):
                k_off = Q_DIM + (h * K_H + j) * DK
                v_off = Q_DIM + K_DIM + (h * K_H + j) * DV
                kj = tl.load(y_row + k_off + offs_k).to(tl.float32)
                kj = kj * tl.rsqrt(tl.sum(kj * kj, axis=0) + 1e-6)
                vj = tl.load(y_row + v_off + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                bj = tl.load(beta_ptr + m * stride_bm + h * K_H + j).to(tl.float32)
                kv = tl.sum(cur * kj[None, :], axis=1)
                dj = (vj - kv) * bj
                cur = cur + dj[:, None] * kj[None, :]

            # Read output AFTER all K_H updates
            q_off = h * DK
            qm = tl.load(y_row + q_off + offs_k).to(tl.float32)
            qm = qm * tl.rsqrt(tl.sum(qm * qm, axis=0) + 1e-6) * inv_sqrt_dk
            om = tl.sum(cur * qm[None, :], axis=1).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + m * stride_om + h * stride_oh + offs_v, om, mask=v_mask)

            if sv >= 0:
                t_ptr = tiles_ptr + sv * stride_ts + h * stride_th
                tl.store(
                    t_ptr + offs_v[:, None] * stride_tv + offs_k[None, :],
                    cur,
                    mask=v_mask[:, None],
                )

        if WRITE_FINAL:
            tl.store(
                s_head_ptr + offs_v[:, None] * stride_sv + offs_k[None, :],
                cur,
                mask=v_mask[:, None],
            )

    @triton.jit
    def _gdp_commit_indexed_kernel(
        y_ptr,
        g_ptr,
        beta_ptr,
        idx_ptr,
        S_ptr,
        stride_ym,
        stride_gm,
        stride_bm,
        stride_sh,
        stride_sv,
        n,
        H: tl.constexpr,
        K_H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BV: tl.constexpr,
        Q_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
    ):
        """CUDA-Graph-safe indexed GDP state commit matching `_gdp_rows_kernel` bit-for-bit."""
        h = tl.program_id(0).to(tl.int64)
        vt = tl.program_id(1).to(tl.int64)
        offs_v = vt * BV + tl.arange(0, BV)
        offs_k = tl.arange(0, DK)
        v_mask = offs_v < DV

        s_head_ptr = S_ptr + h * stride_sh
        cur = tl.load(
            s_head_ptr + offs_v[:, None] * stride_sv + offs_k[None, :],
            mask=v_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        for i in range(n):
            r = tl.load(idx_ptr + i).to(tl.int64)
            gm = tl.load(g_ptr + r * stride_gm + h).to(tl.float32)
            cur = cur * tl.exp(gm)

            y_row = y_ptr + r * stride_ym
            for j in tl.static_range(K_H):
                k_off = Q_DIM + (h * K_H + j) * DK
                v_off = Q_DIM + K_DIM + (h * K_H + j) * DV
                kj = tl.load(y_row + k_off + offs_k).to(tl.float32)
                kj = kj * tl.rsqrt(tl.sum(kj * kj, axis=0) + 1e-6)
                vj = tl.load(y_row + v_off + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                bj = tl.load(beta_ptr + r * stride_bm + h * K_H + j).to(tl.float32)
                kv = tl.sum(cur * kj[None, :], axis=1)
                dj = (vj - kv) * bj
                cur = cur + dj[:, None] * kj[None, :]

        tl.store(
            s_head_ptr + offs_v[:, None] * stride_sv + offs_k[None, :],
            cur,
            mask=v_mask[:, None],
        )

    @triton.jit
    def _gdp_conv_shift_indexed_kernel(
        conv_ptr,
        x_ptr,
        idx_ptr,
        stride_cc,
        stride_cs,
        stride_xm,
        C,
        n,
        S_TAPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """In-place shift of causal conv1d ring `[C, S_TAPS]` by `n` indexed rows (CUDA-Graph safe)."""
        pid = tl.program_id(0).to(tl.int64)
        cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C
        # Ascending order `s = 0..S_TAPS-1`: reads `s + n > s`, so in-place shift has zero hazard.
        for s in tl.static_range(S_TAPS):
            pos = s + n
            if pos < S_TAPS:
                val = tl.load(conv_ptr + cols * stride_cc + pos * stride_cs, mask=mask, other=0.0)
            else:
                r = tl.load(idx_ptr + (pos - S_TAPS)).to(tl.int64)
                val = tl.load(x_ptr + r * stride_xm + cols, mask=mask, other=0.0)
            tl.store(conv_ptr + cols * stride_cc + s * stride_cs, val.to(conv_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gdp_decay_beta_kernel(
        ab_ptr,         # [M, H + H*K_H]
        alog_ptr,       # [H] fp32
        dtb_ptr,        # [H] fp32
        g_ptr,          # [M, H] fp32
        b_ptr,          # [M, H*K_H] fp32
        stride_ab,
        stride_g,
        stride_b,
        lower_bound,
        HAS_LB: tl.constexpr,
        H: tl.constexpr,
        HB: tl.constexpr,
        BH: tl.constexpr,
        BHB: tl.constexpr,
    ):
        """Single-launch fused FP32 decay `g` (softplus + clamp) and `beta` (sigmoid) across all rows."""
        row = tl.program_id(0).to(tl.int64)
        oh = tl.arange(0, BH)
        mh = oh < H
        dr = tl.load(ab_ptr + row * stride_ab + oh, mask=mh, other=0.0).to(tl.float32)
        al = tl.load(alog_ptr + oh, mask=mh, other=0.0).to(tl.float32)
        db = tl.load(dtb_ptr + oh, mask=mh, other=0.0).to(tl.float32)
        x = dr + db
        sp = tl.where(x > 20.0, x, _ld.log1p(_ld.exp(tl.minimum(x, 20.0))))
        g = -_ld.exp(al) * sp
        if HAS_LB:
            g = tl.maximum(g, lower_bound)
        tl.store(g_ptr + row * stride_g + oh, g, mask=mh)

        ob = tl.arange(0, BHB)
        mb = ob < HB
        br = tl.load(ab_ptr + row * stride_ab + H + ob, mask=mb, other=0.0).to(tl.float32)
        beta = tl.sigmoid(br)
        tl.store(b_ptr + row * stride_b + ob, beta, mask=mb)


def gate_then_grouped_rmsnorm(
    o: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    sigmoid: bool = False,
    group_size: int | None = None,
) -> torch.Tensor:
    """Fused `rmsnorm_grouped(o * act(z), eps) * w` on CUDA (falls back to exact reference on CPU)."""
    if not (HAVE_TRITON and o.is_cuda):
        from engine.methods.ops.norm_gated import gated_reference

        return gated_reference(o, z, w, eps, sigmoid, norm_before_gate=False, group_size=group_size)

    orig_shape = o.shape
    M = orig_shape[0]
    o2 = o.reshape(M, -1).contiguous()
    z2 = z.reshape(M, -1).contiguous()
    D = o2.shape[1]
    G = D if group_size is None else int(group_size)
    if D % G != 0:
        raise ValueError(f"group_size {G} does not divide total dim {D}")
    out = torch.empty_like(o2)
    if M == 0:
        return out.reshape(orig_shape)
    _gate_then_grouped_rmsnorm_kernel[(M, D // G)](
        o2,
        z2,
        w.reshape(-1).contiguous(),
        out,
        o2.stride(0),
        z2.stride(0),
        out.stride(0),
        float(eps),
        D_TOTAL=D,
        GROUP=G,
        SIGMOID=bool(sigmoid),
        num_warps=2 if G <= 64 else 4,
    )
    return out.reshape(orig_shape)


def gdp_decay_beta(
    ab: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_householder: int,
    *,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 `(g [M, H], beta [M, H, K_h])` in one fused row-invariant launch."""
    M = int(ab.shape[0])
    H = int(a_log.numel())
    K_h = int(num_householder)
    HB = H * K_h
    if HAVE_TRITON and ab.is_cuda and M > 0 and ab.stride(-1) == 1:
        g = torch.empty((M, H), dtype=torch.float32, device=ab.device)
        beta = torch.empty((M, HB), dtype=torch.float32, device=ab.device)
        _gdp_decay_beta_kernel[(M,)](
            ab,
            a_log,
            dt_bias,
            g,
            beta,
            ab.stride(0),
            g.stride(0),
            beta.stride(0),
            0.0 if lower_bound is None else float(lower_bound),
            HAS_LB=(lower_bound is not None),
            H=H,
            HB=HB,
            BH=triton.next_power_of_2(H),
            BHB=triton.next_power_of_2(HB),
            num_warps=2 if HB <= 128 else 4,
        )
        return g, beta.view(M, H, K_h)
    decay_raw = ab[:, :H].float()
    beta_raw = ab[:, H : H + HB].float()
    g = -torch.exp(a_log.float()) * F.softplus(decay_raw + dt_bias.float())
    if lower_bound is not None:
        g = g.clamp_min(float(lower_bound))
    beta = torch.sigmoid(beta_raw).reshape(M, H, K_h).contiguous()
    return g.contiguous(), beta


def gdp_conv_silu(
    x: torch.Tensor,
    state: torch.Tensor,
    wc: torch.Tensor,
    src: torch.Tensor,
    *,
    shift: bool = False,
    is_chain: bool = False,
    out_y: torch.Tensor | None = None,
    out_x: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal conv1d + SiLU on `x[:, :C]`, writing directly into `out_y` (and optional `out_x`) when supplied."""
    C = int(wc.shape[0])
    M = int(x.shape[0])
    S_taps = int(wc.shape[1]) - 1
    if x.is_cuda and x.dtype == torch.bfloat16 and 1 <= S_taps <= 4 and wc.dtype == torch.bfloat16 and state.dtype == torch.bfloat16:
        xc = x[:, :C] if x.stride(1) == 1 else x[:, :C].contiguous()
        wcc = wc if wc.is_contiguous() else wc.contiguous()
        y = out_y if out_y is not None else torch.empty((M, C), dtype=x.dtype, device=x.device)
        if M > 0:
            if HAVE_TRITON and is_chain and S_taps == 3 and M >= 32 and out_x is None:
                st = state[0] if state.is_contiguous() else state[0].contiguous()
                BT = 8
                BLOCK_C = 128
                _gdp_conv_silu_chain3_kernel[(triton.cdiv(M, BT), triton.cdiv(C, BLOCK_C))](
                    xc, st, wcc, y,
                    xc.stride(0), st.stride(0), wcc.stride(0), y.stride(0),
                    M, C=C, BLOCK_C=BLOCK_C, BT=BT, num_warps=4,
                )
                if shift:
                    state[0].copy_(xc[-S_taps:].T.to(state.dtype))
                return y
            srcc = src if (src.dtype == torch.int32 and src.is_contiguous()) else src.to(torch.int32).contiguous()
            ext = _load_gdp_ext()
            oxs = [out_x] if out_x is not None else []
            ext.gdp_conv_silu_multi_cuda(xc, wcc, [state], [srcc], [y], oxs, M, out_x is not None, bool(shift))
        return y
    if HAVE_TRITON and x.is_cuda:
        xc = x[:, :C] if x.stride(1) == 1 else x[:, :C].contiguous()
        st = state[0] if state.is_contiguous() else state[0].contiguous()
        wcc = wc if wc.is_contiguous() else wc.contiguous()
        y = out_y if out_y is not None else torch.empty((M, C), dtype=x.dtype, device=x.device)
        if M > 0:
            if is_chain and S_taps == 3 and M >= 32 and out_x is None:
                BT = 8
                BLOCK_C = 128
                _gdp_conv_silu_chain3_kernel[(triton.cdiv(M, BT), triton.cdiv(C, BLOCK_C))](
                    xc, st, wcc, y,
                    xc.stride(0), st.stride(0), wcc.stride(0), y.stride(0),
                    M, C=C, BLOCK_C=BLOCK_C, BT=BT, num_warps=4,
                )
            else:
                srcc = src if src.is_contiguous() else src.contiguous()
                BLOCK_C = 256
                ox = out_x if out_x is not None else y
                _gdp_conv_silu_kernel[(M, triton.cdiv(C, BLOCK_C))](
                    xc, st, wcc, srcc, y, ox,
                    xc.stride(0), st.stride(0), wcc.stride(0), srcc.stride(0), y.stride(0), ox.stride(0),
                    C=C, S_TAPS=S_taps, BLOCK_C=BLOCK_C, SAVE_X=(out_x is not None), num_warps=4,
                )
            if shift:
                if M >= S_taps:
                    state[0].copy_(xc[-S_taps:].T.to(state.dtype))
                else:
                    state[0].copy_(torch.cat([state[0, :, M:], xc.T.to(state.dtype)], dim=-1))
        return y
    if out_x is not None:
        out_x.copy_(x[:, :C])
    # Exact row-by-row CPU reference (bitwise row-invariant)
    xc_f = x[:, :C].float()
    w_f = wc.float()
    st_f = state[0].float()
    y_f = torch.empty((M, C), dtype=torch.float32, device=x.device)
    src_l = src.detach().cpu().tolist()
    for m in range(M):
        acc = torch.zeros(C, dtype=torch.float32, device=x.device)
        for j, s_idx in enumerate(src_l[m]):
            acc = acc + w_f[:, j] * (xc_f[s_idx] if s_idx >= 0 else st_f[:, -1 - s_idx])
        y_f[m] = F.silu(acc + w_f[:, -1] * xc_f[m])
    if shift and M > 0:
        if M >= S_taps:
            state[0].copy_(x[-S_taps:, :C].T.to(state.dtype))
        else:
            state[0].copy_(torch.cat([state[0, :, M:], x[:, :C].T.to(state.dtype)], dim=-1))
    y = y_f.to(x.dtype)
    if out_y is not None:
        out_y.copy_(y)
        return out_y
    return y


def gdp_pre(
    x: torch.Tensor,
    state: torch.Tensor,
    wc: torch.Tensor,
    src: torch.Tensor,
    ab: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_householder: int,
    *,
    shift: bool = False,
    lower_bound: float | None = None,
    is_chain: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal conv1d + SiLU on `x[:, :C]` and FP32 `(g [M, H], beta [M, H, K_h])`."""
    y = gdp_conv_silu(x, state, wc, src, shift=shift, is_chain=is_chain)
    g, beta = gdp_decay_beta(ab, a_log, dt_bias, num_householder, lower_bound=lower_bound)
    return y, g, beta


def gdp_rows_reference_ctl(
    y: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
    tiles: torch.Tensor,
    ctl: torch.Tensor,
    num_householder: int,
    *,
    write: bool = False,
) -> torch.Tensor:
    """Exact sequential reference for `K_h`-step GDP over a tree/chain (`S`: `[1, H, Dv, Dk]` fp32)."""
    M = int(y.shape[0])
    _, H, Dv, Dk = S.shape
    K_h = int(num_householder)
    q_dim = H * Dk
    k_dim = H * K_h * Dk
    v_dim = H * K_h * Dv
    inv_sqrt_dk = Dk**-0.5

    out = torch.empty((M, H, Dv), dtype=y.dtype, device=y.device)
    if M == 0:
        return out
    cur = None
    ctl_l = ctl.detach().cpu().tolist()
    for m in range(M):
        ld, sv = int(ctl_l[m][0]), int(ctl_l[m][1])
        if ld == -2:
            s = S[0].float().clone()
        elif ld == -1:
            s = cur
        else:
            s = tiles[ld].float().clone()
        row = y[m].float()
        qm = row[:q_dim].view(H, Dk)
        km = row[q_dim : q_dim + k_dim].view(H, K_h, Dk)
        vm = row[q_dim + k_dim : q_dim + k_dim + v_dim].view(H, K_h, Dv)
        qm = qm * torch.rsqrt((qm * qm).sum(-1, keepdim=True) + 1e-6) * inv_sqrt_dk
        km = km * torch.rsqrt((km * km).sum(-1, keepdim=True) + 1e-6)
        s = s * torch.exp(g[m].float()).view(H, 1, 1)
        for j in range(K_h):
            kj = km[:, j, :]  # [H, Dk]
            vj = vm[:, j, :]  # [H, Dv]
            bj = beta[m, :, j].float().view(H, 1)
            kv = torch.einsum("hvk,hk->hv", s, kj)
            dj = (vj - kv) * bj
            s = s + dj.unsqueeze(-1) * kj.unsqueeze(1)
        om = torch.einsum("hvk,hk->hv", s, qm)
        out[m] = om.to(y.dtype)
        cur = s
        if sv >= 0:
            tiles[sv].copy_(cur)
    if write and cur is not None:
        S[0].copy_(cur)
    return out


def gdp_verify_multi(
    qkvg: torch.Tensor,
    g_all: torch.Tensor,
    b_all: torch.Tensor,
    wc: torch.Tensor,
    o_all: torch.Tensor,
    states: list[torch.Tensor],
    srcs: list[torch.Tensor],
    rec_ys: list[torch.Tensor],
    rec_xs: list[torch.Tensor] | None,
    S_list: list[torch.Tensor],
    tiles_list: list[torch.Tensor],
    ctls: list[torch.Tensor],
    rec_gs: list[torch.Tensor] | None,
    rec_bs: list[torch.Tensor] | None,
    M: int,
    num_householder: int,
    *,
    write: bool = False,
) -> None:
    """Native C++ Ptr8 multi-lane GDP verify/decode across E=1..8 uniform lanes (zero device pointer tables)."""
    if M <= 0:
        return
    ext = _load_gdp_ext()
    xc = qkvg if qkvg.stride(1) == 1 else qkvg.contiguous()
    wcc = wc if wc.is_contiguous() else wc.contiguous()
    save_x = (not write) and (rec_xs is not None)
    save_gb = (not write) and (rec_gs is not None) and (rec_bs is not None)
    ext.gdp_conv_silu_multi_cuda(
        xc, wcc, states, srcs, rec_ys, rec_xs if save_x else [], int(M), save_x, bool(write)
    )
    gc = g_all.contiguous()
    bc = b_all.contiguous()
    ext.gdp_rows_multi_cuda(
        rec_ys, gc, bc, S_list, tiles_list, ctls,
        rec_gs if save_gb else [], rec_bs if save_gb else [],
        o_all, int(M), int(num_householder), save_gb, bool(write),
    )


def gdp_commit_layers_multi(
    rec_ys: list[torch.Tensor],
    rec_gs: list[torch.Tensor],
    rec_bs: list[torch.Tensor],
    rec_xs: list[torch.Tensor],
    Ss: list[torch.Tensor],
    convs: list[torch.Tensor],
    paths: list[list[int]],
    L: int,
    E: int,
    num_householder: int,
) -> None:
    """Native C++ multi-layer multi-lane fused S + conv commit (1 Python->C++ call, zero H2D staging)."""
    ext = _load_gdp_ext()
    ext.gdp_commit_layers_multi_cuda(
        rec_ys, rec_gs, rec_bs, rec_xs, Ss, convs, paths, int(L), int(E), int(num_householder)
    )


def gdp_rows(
    y: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
    tiles: torch.Tensor,
    ctl: torch.Tensor,
    num_householder: int,
    *,
    write: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast register-resident CUDA GDP kernel (exact C++ Ptr8 path for DK=128 bf16, Triton/CPU fallback)."""
    M = int(y.shape[0])
    _, H, Dv, Dk = S.shape
    if M == 0:
        return torch.empty((0, H, Dv), dtype=y.dtype, device=y.device)
    K_h = int(num_householder)
    if (
        y.is_cuda
        and y.dtype == torch.bfloat16
        and Dk == 128
        and 1 <= K_h <= 4
        and (Dv % 8) == 0
    ):
        yc = y if (y.stride(1) == 1 and (y.stride(0) % 4) == 0) else y.contiguous()
        gc = g.float().contiguous()
        bc = beta.float().contiguous()
        ctlc = ctl if (ctl.dtype == torch.int32 and ctl.is_contiguous()) else ctl.to(torch.int32).contiguous()
        out_flat = out if (out is not None and out.is_contiguous()) else torch.empty((M, H * Dv), dtype=y.dtype, device=y.device)
        ext = _load_gdp_ext()
        ext.gdp_rows_multi_cuda(
            [yc], gc, bc, [S], [tiles], [ctlc], [], [], out_flat, M, K_h, False, bool(write)
        )
        if out is not None and out_flat is not out:
            out.view(M, H, Dv).copy_(out_flat.view(M, H, Dv))
            return out.view(M, H, Dv)
        return out_flat.view(M, H, Dv)

    if not (HAVE_TRITON and y.is_cuda) or (Dk & (Dk - 1)) != 0:
        res = gdp_rows_reference_ctl(y, g, beta, S, tiles, ctl, num_householder, write=write)
        if out is not None:
            out.view(M, H, Dv).copy_(res)
            return out.view(M, H, Dv)
        return res

    q_dim = H * Dk
    k_dim = H * K_h * Dk
    yc = y.contiguous()
    gc = g.contiguous()
    bc = beta.reshape(M, H * K_h).contiguous()
    ctlc = ctl.contiguous()
    out_v = out.view(M, H, Dv) if out is not None else torch.empty((M, H, Dv), dtype=y.dtype, device=y.device)

    BV = 16 if Dv >= 16 else Dv
    _gdp_rows_kernel[(H, triton.cdiv(Dv, BV))](
        yc,
        gc,
        bc,
        S[0],
        tiles,
        ctlc,
        out_v,
        yc.stride(0),
        gc.stride(0),
        bc.stride(0),
        S[0].stride(0),
        S[0].stride(1),
        tiles.stride(0),
        tiles.stride(1),
        tiles.stride(2),
        out_v.stride(0),
        out_v.stride(1),
        M=M,
        H=H,
        K_H=K_h,
        DK=Dk,
        DV=Dv,
        BV=BV,
        Q_DIM=q_dim,
        K_DIM=k_dim,
        WRITE_FINAL=bool(write),
        num_warps=4,
    )
    return out_v


def gdp_commit_indexed(
    rec_y: torch.Tensor,
    rec_g: torch.Tensor,
    rec_b: torch.Tensor,
    rec_x: torch.Tensor,
    idx: torch.Tensor,
    S: torch.Tensor,
    conv_st: torch.Tensor,
    num_householder: int,
    n: int,
) -> None:
    """Fused CUDA-Graph-safe indexed commit of persistent `gdp.S` and `gdp.conv` along `idx[:n]`."""
    n = int(n)
    if n <= 0:
        return
    _, H, Dv, Dk = S.shape
    K_h = int(num_householder)
    S_taps = int(conv_st.shape[-1])
    if (
        rec_y.is_cuda
        and rec_y.dtype == torch.bfloat16
        and rec_x.dtype == torch.bfloat16
        and conv_st.dtype == torch.bfloat16
        and Dk == 128
        and 1 <= K_h <= 4
        and (Dv % 8) == 0
        and 1 <= S_taps <= 4
        and rec_y.stride(1) == 1
        and (rec_y.stride(0) % 4) == 0
        and rec_x.stride(1) == 1
        and rec_g.stride(1) == 1
        and rec_b.is_contiguous()
        and conv_st.stride(2) == 1
    ):
        ext = _load_gdp_ext()
        ext.gdp_commit_indexed_cuda(rec_y, rec_g, rec_b, rec_x, idx, S, conv_st, K_h, n)
        return
    if (
        HAVE_TRITON
        and rec_y.is_cuda
        and (Dk & (Dk - 1)) == 0
        and n <= 32
        and rec_y.stride(1) == 1
        and rec_x.stride(1) == 1
    ):
        q_dim = H * Dk
        k_dim = H * K_h * Dk
        BV = 16 if Dv >= 16 else Dv
        b2 = rec_b.view(rec_b.shape[0], H * K_h)
        _gdp_commit_indexed_kernel[(H, triton.cdiv(Dv, BV))](
            rec_y,
            rec_g,
            b2,
            idx,
            S[0],
            rec_y.stride(0),
            rec_g.stride(0),
            b2.stride(0),
            S[0].stride(0),
            S[0].stride(1),
            n,
            H=H,
            K_H=K_h,
            DK=Dk,
            DV=Dv,
            BV=BV,
            Q_DIM=q_dim,
            K_DIM=k_dim,
            num_warps=4,
        )
        C = int(conv_st.shape[1])
        BLOCK_C = 256
        _gdp_conv_shift_indexed_kernel[(triton.cdiv(C, BLOCK_C),)](
            conv_st[0],
            rec_x,
            idx,
            conv_st[0].stride(0),
            conv_st[0].stride(1),
            rec_x.stride(0),
            C,
            n,
            S_TAPS=S_taps,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return

    # CPU / fallback path
    idx_n = idx[:n]
    y_acc = rec_y.index_select(0, idx_n)
    g_acc = rec_g.index_select(0, idx_n)
    b_acc = rec_b.index_select(0, idx_n)
    x_acc = rec_x.index_select(0, idx_n)
    ctl = torch.full((n, 2), -1, dtype=torch.int32, device=S.device)
    ctl[0, 0] = -2
    tiles = torch.empty((1, H, Dv, Dk), dtype=torch.float32, device=S.device)
    gdp_rows(y_acc, g_acc, b_acc, S, tiles, ctl, K_h, write=True)
    if n >= S_taps:
        conv_st[0].copy_(x_acc[-S_taps:].T.to(conv_st.dtype))
    else:
        conv_st[0].copy_(torch.cat([conv_st[0, :, n:], x_acc.T.to(conv_st.dtype)], dim=-1))


def gdp_chunk_wy(
    y: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
    num_householder: int,
    *,
    block_tokens: int = 16,
    bv: int = 16,
) -> torch.Tensor:
    """Fast chunked prefill for `K_h`-step GDP (`S`: `[1, H, Dv, Dk]` fp32 updated in place).

    On CUDA with `Dk == 128`, `1 <= K_h <= 4`, `Dv % 8 == 0`, and `bf16` activations, dispatches to the
    fused persistent register-resident FP32 CUDA kernel (`tools/csrc/k_gdp/gdp.cu`) with zero intermediate
    workspace and exact sequential FP32 state updates. Falls back to blocked WY PyTorch reference otherwise.
    """
    T = int(y.shape[0])
    _, H, Dv, Dk = S.shape
    K_h = int(num_householder)
    if T == 0:
        return torch.empty((0, H, Dv), dtype=y.dtype, device=y.device)

    if (
        y.is_cuda
        and y.dtype == torch.bfloat16
        and Dk == 128
        and 1 <= K_h <= 4
        and (Dv % bv) == 0
        and bv in (8, 16)
    ):
        ext = _load_gdp_ext()
        yc = y if (y.stride(1) == 1 and (y.stride(0) % 4) == 0) else y.contiguous()
        gc = g.float().contiguous()
        bc = beta.float().contiguous()
        return ext.gdp_seq_prefill_cuda(yc, gc, bc, S, K_h, int(bv))

    return gdp_chunk_wy_reference(y, g, beta, S, K_h, block_tokens=block_tokens)


def gdp_chunk_wy_reference(
    y: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
    num_householder: int,
    *,
    block_tokens: int = 16,
) -> torch.Tensor:
    """Blocked WY PyTorch reference for `K_h`-step GDP (`S`: `[1, H, Dv, Dk]` fp32 updated in place)."""
    T = int(y.shape[0])
    _, H, Dv, Dk = S.shape
    K_h = int(num_householder)
    if T == 0:
        return torch.empty((0, H, Dv), dtype=y.dtype, device=y.device)

    q_dim = H * Dk
    k_dim = H * K_h * Dk
    v_dim = H * K_h * Dv
    inv_sqrt_dk = Dk**-0.5

    q_all = y[:, :q_dim].float().view(T, H, Dk)
    k_all = y[:, q_dim : q_dim + k_dim].float().view(T, H, K_h, Dk)
    v_all = y[:, q_dim + k_dim : q_dim + k_dim + v_dim].float().view(T, H, K_h, Dv)
    q_all = q_all * torch.rsqrt((q_all * q_all).sum(-1, keepdim=True) + 1e-6) * inv_sqrt_dk
    k_all = k_all * torch.rsqrt((k_all * k_all).sum(-1, keepdim=True) + 1e-6)

    out = torch.empty((T, H, Dv), dtype=y.dtype, device=y.device)
    state = S[0].float()  # [H, Dv, Dk]

    for t0 in range(0, T, block_tokens):
        t1 = min(t0 + block_tokens, T)
        B = t1 - t0
        L = B * K_h

        # Reshape internal updates: [H, L, Dk] and [H, L, Dv]
        k_blk = k_all[t0:t1].permute(1, 0, 2, 3).reshape(H, L, Dk)
        v_blk = v_all[t0:t1].permute(1, 0, 2, 3).reshape(H, L, Dv)
        b_blk = beta[t0:t1].float().permute(1, 0, 2).reshape(H, L)

        # Log decay applies ONLY on the first Householder update of each token
        g_step = torch.zeros((H, B, K_h), dtype=torch.float32, device=y.device)
        g_step[:, :, 0] = g[t0:t1].float().transpose(0, 1)
        g_cum = g_step.reshape(H, L).cumsum(dim=-1)  # [H, L]

        # Build strictly lower-triangular Gram matrix A_ij = beta_i * exp(G_i - G_j) * (k_i . k_j) for j < i
        # Compute in FP32 with causal mask
        kkt = torch.bmm(k_blk, k_blk.transpose(1, 2))  # [H, L, L]
        tril = torch.tril(torch.ones((L, L), dtype=torch.bool, device=y.device), diagonal=-1)
        g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).masked_fill(~tril, 0.0)
        M_mat = torch.where(tril, kkt * torch.exp(g_diff) * b_blk.unsqueeze(-1), torch.zeros_like(kkt))
        I_mat = torch.eye(L, dtype=torch.float32, device=y.device).unsqueeze(0).expand(H, L, L)

        # Solve (I + M) U = beta * v  and  (I + M) W = beta * exp(G) * k  via triangular solve!
        rhs_u = v_blk * b_blk.unsqueeze(-1)  # [H, L, Dv]
        rhs_w = k_blk * (b_blk * torch.exp(g_cum)).unsqueeze(-1)  # [H, L, Dk]
        # Combine both RHS into one triangular solve for speed!
        rhs = torch.cat((rhs_u, rhs_w), dim=-1)  # [H, L, Dv + Dk]
        sol = torch.linalg.solve_triangular(I_mat + M_mat, rhs, upper=False, unitriangular=True)
        U_blk = sol[:, :, :Dv]  # [H, L, Dv]
        W_blk = sol[:, :, Dv:]  # [H, L, Dk]

        # Apply state contribution: D = U - W @ S^T  (where state is [H, Dv, Dk] -> S^T is [H, Dk, Dv])
        D_blk = U_blk - torch.bmm(W_blk, state.transpose(1, 2))  # [H, L, Dv]

        # Output ONLY at original token positions (last Householder step of each token: idx = 2, 5, 8, ...)
        q_blk = q_all[t0:t1].transpose(0, 1)  # [H, B, Dk]
        q_pos = torch.arange(K_h - 1, L, K_h, device=y.device)
        g_q = g_cum[:, q_pos]  # [H, B]

        # Inter-chunk state read: exp(g_q) * (q_blk @ S^T) -> [H, B, Dv]
        o_inter = torch.bmm(q_blk, state.transpose(1, 2)) * torch.exp(g_q).unsqueeze(-1)

        # Intra-chunk contribution: sum_{j <= q_pos[b]} exp(g_q[b] - g_cum[j]) * (q_b . k_j) * D_j
        qk = torch.bmm(q_blk, k_blk.transpose(1, 2))  # [H, B, L]
        j_idx = torch.arange(L, device=y.device)[None, :]
        intra_mask = j_idx <= q_pos[:, None]  # [B, L]
        g_intra = (g_q.unsqueeze(-1) - g_cum.unsqueeze(1)).masked_fill(~intra_mask, 0.0)
        attn_intra = torch.where(intra_mask, qk * torch.exp(g_intra), torch.zeros_like(qk))
        o_intra = torch.bmm(attn_intra, D_blk)  # [H, B, Dv]

        out[t0:t1] = (o_inter + o_intra).transpose(0, 1).to(y.dtype)

        # Advance recurrent state to end of block: S_L = exp(G_L) * S_0 + sum_j exp(G_L - G_j) * D_j @ k_j^T
        g_end = g_cum[:, -1]  # [H]
        d_scaled = D_blk * torch.exp(g_end.unsqueeze(-1) - g_cum).unsqueeze(-1)  # [H, L, Dv]
        state = state * torch.exp(g_end).view(H, 1, 1) + torch.bmm(d_scaled.transpose(1, 2), k_blk)

    S[0].copy_(state)
    return out


__all__ = [
    "gate_then_grouped_rmsnorm",
    "gdp_chunk_wy",
    "gdp_commit_indexed",
    "gdp_commit_layers_multi",
    "gdp_conv_silu",
    "gdp_decay_beta",
    "gdp_pre",
    "gdp_rows",
    "gdp_rows_reference_ctl",
    "gdp_verify_multi",
]
