"""Model-neutral MXFP8 (`[1, 32]` / `[32, 32]` e4m3fn + ue8m0 exponent scales) reference & sm_121a CUDA/Triton dispatch."""

from __future__ import annotations

import functools
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from engine.methods.formats.mxfp8 import dequant_mxfp8_block32
from tools.k_nvfp4_moe import (
    HAVE_TRITON,
    _decode_ws,
    _load_sm121a_ext,
    _scratch_bf16,
    softcapped_swiglu,
)

if HAVE_TRITON:
    import triton
    import triton.language as tl
    from tools.k_nvfp4_moe import _fill_moe_tiles_kernel


try:
    import triton as _triton
    import triton.language as _tl

    _HAVE_TRITON_MXFP8 = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON_MXFP8 = False


if _HAVE_TRITON_MXFP8:

    @_triton.jit
    def _mxfp8_row_linear_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        b_ptr,
        out_ptr,
        stride_xm,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        N: _tl.constexpr,
        K: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        BLOCK_K: _tl.constexpr,
        HAS_BIAS: _tl.constexpr,
        ROW_SCALE: _tl.constexpr,
    ):
        """Strictly row-invariant W8A16 MXFP8 linear (`M=1 == M=K` bitwise, zero BF16 mirror)."""
        row = _tl.program_id(0).to(_tl.int64)
        pid_n = _tl.program_id(1).to(_tl.int64)
        offs_n = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        acc = _tl.zeros([BLOCK_N], dtype=_tl.float32)

        sn_idx = offs_n if ROW_SCALE else (offs_n // 32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + _tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            xv = _tl.load(x_ptr + row * stride_xm + offs_k, mask=k_mask, other=0.0).to(_tl.float32)
            wv = _tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(_tl.float32)
            sb = offs_k // 32
            sc_u8 = _tl.load(
                s_ptr + sn_idx[:, None] * stride_sn + sb[None, :] * stride_sk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=255,
            )
            sc = _tl.where(sc_u8 == 255, 0.0, (sc_u8.to(_tl.int32) << 23).to(_tl.float32, bitcast=True))
            acc += _tl.sum((wv * sc) * xv[None, :], axis=1)

        if HAS_BIAS:
            acc += _tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(_tl.float32)
        _tl.store(out_ptr + row * stride_om + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


def mxfp8_linear(x: torch.Tensor, weight: torch.Tensor, scale_inv: torch.Tensor,
                 bias: torch.Tensor | None = None, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Linear over [1, 32] or [32, 32] ue8m0 MXFP8 weight (bit-exact SM121a CUDA W8A16 for all M >= 1)."""
    M = int(x.shape[0])
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if M == 0:
        dt = torch.float32 if f32 else x.dtype
        y = torch.empty((0, N), dtype=dt, device=x.device)
        return y if out is None else out.copy_(y)
    if x.is_cuda and x.dtype == torch.bfloat16 and (K % 64) == 0:
        from tools.k_mxfp8_linear import mxfp8_linear_sm121

        return mxfp8_linear_sm121(x, weight, scale_inv, bias=bias, out=out, f32=f32)
    if _HAVE_TRITON_MXFP8 and x.is_cuda and M <= 64:
        xc = x.contiguous()
        sc = scale_inv.view(torch.uint8) if scale_inv.dtype != torch.uint8 else scale_inv
        dt = torch.float32 if f32 else x.dtype
        y = out if (out is not None and out.dtype == dt and out.shape == (M, N)) else torch.empty((M, N), dtype=dt, device=x.device)
        row_scale = int(sc.shape[0]) == N
        BLOCK_N = 64
        BLOCK_K = 64
        _mxfp8_row_linear_kernel[(M, _triton.cdiv(N, BLOCK_N))](
            xc,
            weight,
            sc,
            bias if bias is not None else xc,
            y,
            xc.stride(0),
            weight.stride(0),
            weight.stride(1),
            sc.stride(0),
            sc.stride(1),
            y.stride(0),
            N=N,
            K=K,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            HAS_BIAS=(bias is not None),
            ROW_SCALE=row_scale,
            num_warps=4,
        )
        return y if (out is None or y is out) else out.copy_(y)
    w = dequant_mxfp8_block32(weight, scale_inv, out_dtype=torch.float32 if f32 else x.dtype)
    xi = x.float() if f32 else x
    bi = None if bias is None else bias.to(w.dtype)
    y = F.linear(xi, w, bi)
    if f32:
        y = y.float()
    return y if out is None else out.copy_(y)


def mxfp8_moe_reference(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                        gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Exact block-32 MXFP8 MoE reference with softcapped SwiGLU and fp32 accumulation."""
    E = bank.E
    interleaved = bool(getattr(bank, "interleaved", False))
    out = torch.zeros_like(x, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index.long(), num_classes=E + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for ex_t in expert_hit:
        ex = int(ex_t[0].item())
        if ex >= E:
            continue
        pos_k, tok_idx = torch.where(expert_mask[ex])
        w13, w2 = bank.dequant_expert(ex, dtype=x.dtype)
        gu = F.linear(x[tok_idx], w13.to(x.dtype))
        if interleaved:
            g, u = gu.unflatten(-1, (-1, 2)).unbind(-1)
        else:
            g, u = gu.chunk(2, dim=-1)
        act = softcapped_swiglu(g, u, gate_cap=gate_cap, up_cap=up_cap)
        down = F.linear(act, w2.to(x.dtype))
        out.index_add_(0, tok_idx, (down * top_k_weights[tok_idx, pos_k, None]).float())
    return out.to(x.dtype)


@functools.lru_cache(maxsize=1)
def _load_mxfp8_ext():
    from engine import native_build as nb
    from tools.gpu import arch_flags

    src = nb.source(__file__, "mxfp8_moe.cu")
    cpp = nb.source(__file__, "mxfp8_moe.cpp")
    import os as _os, sys as _sys
    for _d in (_os.path.dirname(_os.path.realpath(_sys.executable)), _os.path.dirname(_sys.executable), "/usr/local/cuda/bin"):
        if _d and _d not in _os.environ.get("PATH", "").split(_os.pathsep) and _os.path.isdir(_d):
            _os.environ["PATH"] = f"{_d}{_os.pathsep}{_os.environ.get('PATH', '')}"
    return nb.load(
        name="k_mxfp8_moe_sm121a_v7",
        cpp_sources=cpp,
        cuda_sources=src,
        functions=["mxfp8_moe_cuda", "mxfp8_moe_grouped_body", "mxfp8_dequant_into"],
        extra_cuda_cflags=list(arch_flags("fn_seq_kernels")) + ["-O3", "--use_fast_math"],
    )


if HAVE_TRITON:

    @triton.jit
    def _ue8m0_to_bf16(sc_u8):
        bits = (sc_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        sc = tl.where(sc_u8 == 255, 0.0, tl.where(sc_u8 == 0, 5.877471754111438e-39, bits))
        return sc.to(tl.bfloat16)

    @triton.jit
    def _mxfp8_moe_w13_prefill_kernel(
        X_S, W13, S13, TILE_EX, TILE_M0, TILE_M1, ACT_S,
        I, K, s13_rows, stride_xs, stride_acts,
        S_ROW_DIV: tl.constexpr, gate_cap, up_cap,
        INTERLEAVED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        ex = tl.load(TILE_EX + pid_t).to(tl.int64)
        if ex < 0:
            return
        m0 = tl.load(TILE_M0 + pid_t).to(tl.int64)
        m1 = tl.load(TILE_M1 + pid_t).to(tl.int64)
        rm = m0 + tl.arange(0, BM).to(tl.int64)
        m_mask = (rm < m1)[:, None]
        rm_safe = tl.where(rm < m1, rm, m0)

        rn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        row_g = (2 * rn) if INTERLEAVED else rn
        row_u = (2 * rn + 1) if INTERLEAVED else (I + rn)

        stride_we = (2 * I) * K
        stride_se = s13_rows * (K // 32)
        s_row = K // 32
        wg_base = W13 + ex * stride_we + row_g[:, None] * K
        wu_base = W13 + ex * stride_we + row_u[:, None] * K
        sg_base = S13 + ex * stride_se + (row_g // S_ROW_DIV)[:, None] * s_row
        su_base = S13 + ex * stride_se + (row_u // S_ROW_DIV)[:, None] * s_row
        x_base = X_S + rm_safe[:, None] * stride_xs

        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        k_offs = tl.arange(0, BK)
        s_offs = k_offs // 32
        for k0 in range(0, K, BK):
            x_tile = tl.load(x_base + k0 + k_offs[None, :], mask=m_mask, other=0.0)
            wg_tile = tl.load(wg_base + k0 + k_offs[None, :]).to(tl.bfloat16)
            sg_tile = _ue8m0_to_bf16(tl.load(sg_base + (k0 // 32) + s_offs[None, :]))
            acc_g = tl.dot(x_tile, tl.trans(wg_tile * sg_tile), acc=acc_g)

            wu_tile = tl.load(wu_base + k0 + k_offs[None, :]).to(tl.bfloat16)
            su_tile = _ue8m0_to_bf16(tl.load(su_base + (k0 // 32) + s_offs[None, :]))
            acc_u = tl.dot(x_tile, tl.trans(wu_tile * su_tile), acc=acc_u)

        gp = (2.0 * tl.sigmoid(2.0 * (acc_g / gate_cap)) - 1.0) * gate_cap if gate_cap > 0.0 else acc_g
        sig = tl.sigmoid(acc_g)
        up = (2.0 * tl.sigmoid(2.0 * (acc_u / up_cap)) - 1.0) * up_cap if up_cap > 0.0 else acc_u
        act = (gp * sig * up).to(tl.bfloat16)
        tl.store(ACT_S + rm[:, None] * stride_acts + rn[None, :], act, mask=m_mask & (rn[None, :] < I))

    @triton.jit
    def _mxfp8_moe_w2_prefill_kernel(
        ACT_S, WT_S, W2, S2, TILE_EX, TILE_M0, TILE_M1, DOWN_S,
        H, I, s2_rows, stride_acts, stride_downs,
        S_ROW_DIV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        ex = tl.load(TILE_EX + pid_t).to(tl.int64)
        if ex < 0:
            return
        m0 = tl.load(TILE_M0 + pid_t).to(tl.int64)
        m1 = tl.load(TILE_M1 + pid_t).to(tl.int64)
        rm = m0 + tl.arange(0, BM).to(tl.int64)
        m_mask = (rm < m1)[:, None]
        rm_safe = tl.where(rm < m1, rm, m0)

        rn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        stride_we = H * I
        stride_se = s2_rows * (I // 32)
        s_row = I // 32
        w_base = W2 + ex * stride_we + rn[:, None] * I
        s_base = S2 + ex * stride_se + (rn // S_ROW_DIV)[:, None] * s_row
        x_base = ACT_S + rm_safe[:, None] * stride_acts

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k_offs = tl.arange(0, BK)
        s_offs = k_offs // 32
        for k0 in range(0, I, BK):
            x_tile = tl.load(x_base + k0 + k_offs[None, :], mask=m_mask, other=0.0)
            w_tile = tl.load(w_base + k0 + k_offs[None, :]).to(tl.bfloat16)
            s_tile = _ue8m0_to_bf16(tl.load(s_base + (k0 // 32) + s_offs[None, :]))
            acc = tl.dot(x_tile, tl.trans(w_tile * s_tile), acc=acc)

        wts = tl.load(WT_S + rm, mask=(rm < m1), other=0.0)
        tl.store(DOWN_S + rm[:, None] * stride_downs + rn[None, :], acc * wts[:, None], mask=m_mask & (rn[None, :] < H))


def _mxfp8_moe_prefill_triton(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                              gate_cap: float, up_cap: float) -> torch.Tensor:
    E = bank.E
    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    dev = x.device
    BM = 64
    BK = 64
    N_pairs = M * K_top
    MAX_TILES = N_pairs // BM + E + 4
    E_POW2 = max(16, triton.next_power_of_2(E))
    interleaved = bool(getattr(bank, "interleaved", False))

    flat_ex = top_k_index.reshape(-1)
    valid = (flat_ex >= 0) & (flat_ex < E)
    flat_idx = torch.where(valid, flat_ex.to(torch.int32), torch.full_like(flat_ex, E, dtype=torch.int32))
    order = flat_idx.argsort(stable=True)
    counts = torch.bincount(flat_idx.to(torch.int64), minlength=E + 1)[:E].to(torch.int32)
    offs = torch.cumsum(counts, 0, dtype=torch.int32) - counts

    flat_tok = torch.arange(M, device=dev, dtype=torch.int64).repeat_interleave(K_top)[order]
    x_sorted = x.index_select(0, flat_tok)
    wt_sorted = top_k_weights.reshape(-1).float()[order]

    tile_ex = torch.empty((MAX_TILES,), dtype=torch.int32, device=dev)
    tile_m0 = torch.empty((MAX_TILES,), dtype=torch.int32, device=dev)
    tile_m1 = torch.empty((MAX_TILES,), dtype=torch.int32, device=dev)
    _fill_moe_tiles_kernel[(E,)](
        counts, offs, tile_ex, tile_m0, tile_m1,
        E=E, BM=BM, MAX_TILES=MAX_TILES, E_POW2=E_POW2, num_warps=4,
    )

    s13_rows = int(bank.w13_scale.shape[1])
    s13_div = 1 if s13_rows == 2 * I else 32
    s2_rows = int(bank.w2_scale.shape[1])
    s2_div = 1 if s2_rows == H else 32

    act_s = torch.empty((N_pairs, I), dtype=torch.bfloat16, device=dev)
    BN1 = 32
    _mxfp8_moe_w13_prefill_kernel[(I // BN1, MAX_TILES)](
        x_sorted, bank.w13, bank.w13_scale, tile_ex, tile_m0, tile_m1, act_s,
        I, H, s13_rows, x_sorted.stride(0), act_s.stride(0),
        S_ROW_DIV=s13_div, gate_cap=float(gate_cap), up_cap=float(up_cap),
        INTERLEAVED=interleaved, BM=BM, BN=BN1, BK=BK, num_warps=4, num_stages=2,
    )

    down_s = torch.empty((N_pairs, H), dtype=torch.float32, device=dev)
    BN2 = 64
    _mxfp8_moe_w2_prefill_kernel[(H // BN2, MAX_TILES)](
        act_s, wt_sorted, bank.w2, bank.w2_scale, tile_ex, tile_m0, tile_m1, down_s,
        H, I, s2_rows, act_s.stride(0), down_s.stride(0),
        S_ROW_DIV=s2_div, BM=BM, BN=BN2, BK=BK, num_warps=4, num_stages=2,
    )
    from tools.k_nvfp4_moe import moe_prefill_gather_reduce_cuda
    inv_order = torch.empty((N_pairs,), dtype=torch.int32, device=dev)
    inv_order.scatter_(0, order, torch.arange(N_pairs, dtype=torch.int32, device=dev))
    return moe_prefill_gather_reduce_cuda(down_s, inv_order, flat_ex, M, E, K_top)


def _mxfp8_moe_prefill(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                       gate_cap: float, up_cap: float) -> torch.Tensor:
    M, H = x.shape
    I = bank.w13.shape[1] // 2
    if HAVE_TRITON and M > 64 and (H % 64) == 0 and (I % 64) == 0 and (I % 32) == 0 and (H % 64) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_prefill
        if is_sm12x_cuda(x.device):
            return mxfp8_moe_sm121_prefill(x, top_k_index, top_k_weights, bank, gate_cap, up_cap)
        return _mxfp8_moe_prefill_triton(x, top_k_index, top_k_weights, bank, gate_cap, up_cap)
    E = bank.E
    K_top = top_k_index.shape[1]
    interleaved = bool(getattr(bank, "interleaved", False))
    flat_ex = top_k_index.reshape(-1)
    valid = (flat_ex >= 0) & (flat_ex < E)
    flat_idx = torch.where(valid, flat_ex.to(torch.int64), torch.full_like(flat_ex, E, dtype=torch.int64))
    counts = torch.bincount(flat_idx, minlength=E + 1)[:E].tolist()
    order = flat_idx.argsort(stable=True)
    flat_tok = torch.arange(M, device=x.device).repeat_interleave(K_top)[order]
    flat_wt = top_k_weights.reshape(-1).float()[order]

    ext = _load_mxfp8_ext()
    ext4 = _load_sm121a_ext()
    w13_buf = _scratch_bf16(x.device, 2 * I, H)
    w2_buf = _scratch_bf16(x.device, H, I)
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    off = 0
    for ex, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tok_ex = flat_tok[off:off + cnt]
        wt_ex = flat_wt[off:off + cnt]
        off += cnt
        ext.mxfp8_dequant_into(bank.w13[ex], bank.w13_scale[ex], w13_buf)
        ext.mxfp8_dequant_into(bank.w2[ex], bank.w2_scale[ex], w2_buf)
        gu = F.linear(x[tok_ex], w13_buf)
        act = ext4.nvfp4_swiglu_bf16(gu, float(gate_cap), float(up_cap), interleaved)
        down = F.linear(act, w2_buf)
        out.index_add_(0, tok_ex, down.float() * wt_ex[:, None])
    return out.to(x.dtype)


def mxfp8_moe_forward(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                      gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Graph-safe, row-invariant expert-grouped MXFP8 MoE for M<=64; fused SM121a/Triton Tensor-Core prefill for M>64."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or (x.shape[1] % 32) != 0 or ((bank.w13.shape[1] // 2) % 32) != 0:
        return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    if x.shape[0] > 96:
        return _mxfp8_moe_prefill(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    M, H = x.shape
    I = bank.w13.shape[1] // 2
    K_top = top_k_index.shape[1]
    if bank.E > 512 or M * K_top == 0:
        return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    ext4 = _load_sm121a_ext()
    ext8 = _load_mxfp8_ext()
    ex_cnt, ex_tok, ex_ms, act_buf, down_buf = _decode_ws(x.device, bank.E, M * K_top, I, H)
    if (H % 128) == 0 and (I % 128) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_decode
        if is_sm12x_cuda(x.device):
            return mxfp8_moe_sm121_decode(
                x, top_k_index, top_k_weights, bank,
                ex_cnt, ex_tok, ex_ms, act_buf, down_buf, gate_cap, up_cap,
            )
    if M == 1:
        return ext8.mxfp8_moe_cuda(
            x, top_k_index, top_k_weights,
            bank.w13, bank.w13_scale, bank.w2, bank.w2_scale, act_buf,
            float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
        )
    idx32 = top_k_index.contiguous() if top_k_index.dtype == torch.int32 else top_k_index.to(torch.int32).contiguous()
    tw32 = top_k_weights.contiguous() if top_k_weights.dtype == torch.float32 else top_k_weights.to(torch.float32).contiguous()
    out = torch.empty((M, H), dtype=x.dtype, device=x.device)
    ext4.build_expert_map_cuda(idx32, ex_cnt, ex_tok, ex_ms, bank.E, K_top, ex_tok.size(1))
    ext8.mxfp8_moe_grouped_body(
        x, bank.w13, bank.w13_scale, bank.w2, bank.w2_scale,
        ex_cnt, ex_tok, ex_ms, act_buf, down_buf,
        float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
    )
    ext4.moe_weighted_reduce_cuda(down_buf, idx32, tw32, out, bank.E)
    return out


__all__ = ["dequant_mxfp8_block32", "mxfp8_linear", "mxfp8_moe_forward", "mxfp8_moe_reference"]
