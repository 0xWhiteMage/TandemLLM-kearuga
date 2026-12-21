"""Shared CUDA/Triton kernels & exact reference for DSA token-level FP8 lightning indexer (`index.dsa`).

Exact reference semantics:
  - Upward power-of-two UE8M0 FP8 scale: `scale = pow2_ceil(max(amax, 1e-10) / 448.0)`
  - `k_fp8 = clamp(k / scale, -448, 448).to(float8_e4m3fn)` stored with `k_scale` (FP32) per token (`132 B/tok`).
  - `q_fp8`, `q_scale` per `(token, head)`; `w_eff = weights * q_scale * (D**-0.5 * H**-0.5)`.
  - `score[m, j] = (sum_h w_eff[m, h] * ReLU(dot(q_fp8[m, h], k_fp8[j]))) * k_scale[j]`.
  - Tiled stripe scoring (never materializes `[T, T]`) + exact top-k selection with deterministic ties.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _ld

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

def long_key_bucket(rows: int) -> int:
    """Bound padding to less than 64 Ki keys after 64 Ki, with stable graph shapes."""
    return ((rows + 65535) // 65536) * 65536


FP8_MAX = 448.0
DEFAULT_AMAX_FLOOR = 1e-10


def ue8m0_ceil_scale(amax: torch.Tensor, amax_floor: float = DEFAULT_AMAX_FLOOR) -> torch.Tensor:
    """Upward power-of-two FP32 scale matching `_ue8m0_scale_from_amax` bit-for-bit."""
    a = torch.clamp(amax.float(), min=float(amax_floor))
    s = a / FP8_MAX
    bits = s.view(torch.int32)
    # Round mantissa up into next exponent bit: (bits + 0x7FFFFF) & 0x7F800000
    bits_u = bits.to(torch.int64) & 0xFFFFFFFF
    ceil_u = (bits_u + 0x007FFFFF) & 0x7F800000
    return ceil_u.to(torch.int32).view(torch.float32)


def quantize_fp8_ue8m0_rows(
    x: torch.Tensor,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., D]` rows to `(uint8 e4m3fn codes [..., D], fp32 power-of-2 scales [...])`."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1)
    scale = ue8m0_ceil_scale(amax, amax_floor=amax_floor)
    inv = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    q = (xf * inv.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8), scale


if HAVE_TRITON:

    @triton.jit
    def _dsa_score_stripe_tc_kernel(
        q_ptr,          # float8_e4m3fn [Q_ROWS, H, D]
        w_ptr,          # fp32 [Q_ROWS, H]
        k_ptr,          # float8_e4m3fn [N_KEYS, D]
        ks_ptr,         # fp32 [N_KEYS]
        out_ptr,        # fp32 [Q_ROWS, N_KEYS]
        stride_qm,
        stride_qh,
        stride_wm,
        stride_kn,
        stride_om,
        Q_ROWS,
        N_KEYS,
        q_start,
        causal_base,
        IS_CAUSAL: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Tiled FP8 Tensor-Core DSA scorer: shares each `[BLOCK_K, D]` K tile across `BLOCK_Q` queries."""
        q_blk = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1).to(tl.int64)
        offs_q = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        q_mask = offs_q < Q_ROWS
        k_mask = offs_k < N_KEYS

        # Causal CTA pruning: if every key in this tile is strictly after every query in this tile, write -inf directly!
        if IS_CAUSAL:
            q_max_in_tile = causal_base + q_start + tl.minimum((q_blk + 1) * BLOCK_Q - 1, Q_ROWS - 1)
            if k_blk * BLOCK_K > q_max_in_tile:
                neg_inf = tl.full([BLOCK_Q, BLOCK_K], -float("inf"), dtype=tl.float32)
                tl.store(
                    out_ptr + offs_q[:, None] * stride_om + offs_k[None, :],
                    neg_inf,
                    mask=q_mask[:, None] & k_mask[None, :],
                )
                return

        offs_d = tl.arange(0, D)
        k_tile = tl.load(
            k_ptr + offs_k[:, None] * stride_kn + offs_d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        ks = tl.load(ks_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)

        acc = tl.zeros([BLOCK_Q, BLOCK_K], dtype=tl.float32)
        for h in tl.static_range(H):
            qh = tl.load(
                q_ptr + offs_q[:, None] * stride_qm + h * stride_qh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            wh = tl.load(w_ptr + offs_q * stride_wm + h, mask=q_mask, other=0.0).to(tl.float32)
            dot = tl.dot(qh, tl.trans(k_tile), out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0) * wh[:, None]

        score = acc * ks[None, :]
        if IS_CAUSAL:
            max_pos = causal_base + q_start + offs_q[:, None]
            score = tl.where(offs_k[None, :] <= max_pos, score, -float("inf"))
        tl.store(
            out_ptr + offs_q[:, None] * stride_om + offs_k[None, :],
            score,
            mask=q_mask[:, None] & k_mask[None, :],
        )

    @triton.jit
    def _dsa_score_compact_tc_kernel(
        q_ptr,          # float8_e4m3fn [Q_ROWS, H, D]
        w_ptr,          # fp32 [Q_ROWS, H]
        k_ptr,          # float8_e4m3fn [N_KEYS, D]
        ks_ptr,         # fp32 [N_KEYS]
        tau_ptr,        # fp32 [Q_ROWS] threshold proposal
        cand_sc_ptr,    # fp32 [Q_ROWS, CAP]
        cand_id_ptr,    # int32 [Q_ROWS, CAP]
        cand_cnt_ptr,   # int32 [Q_ROWS] (zeroed before launch)
        stride_qm,
        stride_qh,
        stride_wm,
        stride_kn,
        stride_cm,
        Q_ROWS,
        N_KEYS,
        q_start,
        causal_base,
        CAP: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused FP8 Tensor-Core scorer + exact threshold compaction (zero [Q, N_KEYS] DRAM score buffer!)."""
        q_blk = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1).to(tl.int64)
        offs_q = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        q_mask = offs_q < Q_ROWS
        k_mask = offs_k < N_KEYS

        if IS_CAUSAL:
            q_max_in_tile = causal_base + q_start + tl.minimum((q_blk + 1) * BLOCK_Q - 1, Q_ROWS - 1)
            if k_blk * BLOCK_K > q_max_in_tile:
                return

        offs_d = tl.arange(0, D)
        k_tile = tl.load(
            k_ptr + offs_k[:, None] * stride_kn + offs_d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        ks = tl.load(ks_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)

        acc = tl.zeros([BLOCK_Q, BLOCK_K], dtype=tl.float32)
        for h in tl.static_range(H):
            qh = tl.load(
                q_ptr + offs_q[:, None] * stride_qm + h * stride_qh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            wh = tl.load(w_ptr + offs_q * stride_wm + h, mask=q_mask, other=0.0).to(tl.float32)
            dot = tl.dot(qh, tl.trans(k_tile), out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0) * wh[:, None]

        score = acc * ks[None, :]
        valid = q_mask[:, None] & k_mask[None, :]
        if IS_CAUSAL:
            max_pos = causal_base + q_start + offs_q[:, None]
            valid = valid & (offs_k[None, :] <= max_pos)

        tau = tl.load(tau_ptr + offs_q, mask=q_mask, other=float("inf")).to(tl.float32)
        passed = valid & (score >= tau[:, None])
        pass_i = passed.to(tl.int32)
        row_cnt = tl.sum(pass_i, axis=1)
        if tl.max(row_cnt, axis=0) == 0:
            return

        local_off = tl.cumsum(pass_i, axis=1) - 1
        base = tl.atomic_add(cand_cnt_ptr + offs_q, row_cnt, mask=q_mask & (row_cnt > 0))
        dst = base[:, None] + local_off
        st_mask = passed & (dst < CAP)
        tl.store(cand_sc_ptr + offs_q[:, None] * stride_cm + dst, score, mask=st_mask)
        tl.store(cand_id_ptr + offs_q[:, None] * stride_cm + dst, offs_k[None, :].to(tl.int32), mask=st_mask)

    @triton.jit
    def _dsa_bypass_rows_kernel(
        ctl_ptr,        # int32 [M, 2]: (vis, Lt)
        anc_ptr,        # int32 [M, A]
        out_ptr,        # int32 [M, TOPK]
        stride_ctl,
        stride_anc,
        stride_om,
        TOPK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_ANC: tl.constexpr,
    ):
        """Pure-GPU CUDA-graph-capturable top-k bypass when all visible keys fit inside TOPK."""
        q_idx = tl.program_id(0).to(tl.int64)
        vis = tl.load(ctl_ptr + q_idx * stride_ctl + 0).to(tl.int64)
        Lt = tl.load(ctl_ptr + q_idx * stride_ctl + 1).to(tl.int64)
        for j0 in range(0, TOPK, BLOCK_K):
            offs = j0 + tl.arange(0, BLOCK_K)
            in_t = offs < TOPK
            is_pref = offs < Lt
            is_anc = (offs >= Lt) & (offs < vis)
            if HAS_ANC:
                anc_pos = tl.where(is_anc, offs - Lt, 0)
                anc_slot = tl.load(anc_ptr + q_idx * stride_anc + anc_pos, mask=is_anc, other=-1).to(tl.int32)
                val = tl.where(is_pref, offs.to(tl.int32), tl.where(is_anc, anc_slot, -1))
            else:
                val = tl.where(is_pref | is_anc, offs.to(tl.int32), -1)
            tl.store(out_ptr + q_idx * stride_om + offs, val, mask=in_t)

    @triton.jit
    def _dsa_store_rank(score, slot, pos, ranks, ids, mask):
        # Same signed int64 order as _deterministic_topk_positions, including
        # negative scores and exact ties. Pack in registers before the first
        # global write instead of materializing several whole-bucket tensors.
        bits = score.to(tl.int32, bitcast=True)
        ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
        rank = (ordered << 32) | (0x7FFFFFFF - pos)
        tl.store(ranks, rank, mask=mask)
        tl.store(ids, tl.where(score == -float("inf"), -1, slot).to(tl.int32), mask=mask)

    @triton.jit
    def _dsa_score_rows_tree_kernel(
        q_ptr,          # float8_e4m3fn [M, H, D]
        w_ptr,          # fp32 [M, H]
        k_ptr,          # float8_e4m3fn [CAP, D]
        ks_ptr,         # fp32 [CAP]
        ctl_ptr,        # int32 [M, 2]: (vis, Lt)
        anc_ptr,        # int32 [M, A]
        ranks_ptr,      # int64 [M, K_BUCKET]
        ids_ptr,        # int32 [M, K_BUCKET]
        stride_qm,
        stride_qh,
        stride_wm,
        stride_kn,
        stride_ctl,
        stride_anc,
        stride_sm,
        stride_im,
        K_BUCKET,
        TOPK: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_ANC: tl.constexpr,
    ):
        """Pure-GPU CUDA-graph-capturable row scorer over committed prefix + tree ancestors.

        Rows with `vis <= TOPK` assign constant score `1.0` to every valid key so deterministic
        position-tie-broken top-k reproduces `_dsa_bypass_rows_kernel` bit-for-bit across bucket boundaries!
        """
        q_idx = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1).to(tl.int64)
        offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        in_b = offs_k < K_BUCKET
        vis = tl.load(ctl_ptr + q_idx * stride_ctl + 0).to(tl.int64)
        Lt = tl.load(ctl_ptr + q_idx * stride_ctl + 1).to(tl.int64)

        is_pref = offs_k < Lt
        is_anc = (offs_k >= Lt) & (offs_k < vis)
        valid = in_b & (is_pref | is_anc)

        if HAS_ANC:
            anc_pos = tl.where(is_anc, offs_k - Lt, 0)
            anc_slot = tl.load(anc_ptr + q_idx * stride_anc + anc_pos, mask=is_anc, other=0).to(tl.int64)
            slot = tl.where(is_pref, offs_k, tl.where(is_anc, anc_slot, -1))
        else:
            slot = tl.where(valid, offs_k, -1)

        if vis <= TOPK:
            score = tl.where(valid, 1.0, -float("inf"))
            _dsa_store_rank(score, slot, offs_k, ranks_ptr + q_idx * stride_sm + offs_k,
                            ids_ptr + q_idx * stride_im + offs_k, in_b)
            return

        safe_slot = tl.where(valid, slot, 0)
        offs_d = tl.arange(0, D)
        k_tile = tl.load(
            k_ptr + safe_slot[:, None] * stride_kn + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        ks = tl.load(ks_ptr + safe_slot, mask=valid, other=0.0).to(tl.float32)

        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        for h in tl.static_range(H):
            qh = tl.load(q_ptr + q_idx * stride_qm + h * stride_qh + offs_d).to(tl.float32)
            wh = tl.load(w_ptr + q_idx * stride_wm + h).to(tl.float32)
            dot = tl.sum(k_tile * qh[None, :], axis=1)
            acc += wh * tl.maximum(dot, 0.0)

        score = tl.where(valid, acc * ks, -float("inf"))
        _dsa_store_rank(score, slot, offs_k, ranks_ptr + q_idx * stride_sm + offs_k,
                        ids_ptr + q_idx * stride_im + offs_k, in_b)

    @triton.jit
    def _layernorm_rows_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        O_ptr,
        stride_x,
        stride_o,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Strictly row-invariant 1-CTA-per-row LayerNorm (M=1 == M=K bitwise across all H)."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        mean = tl.sum(xf, axis=0) / H
        diff = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / H
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        o = (diff * tl.rsqrt(var + eps) * w + b).to(x.dtype)
        tl.store(O_ptr + row * stride_o + cols, o, mask=mask)

    @triton.jit
    def _dsa_write_k_cache_kernel(
        k_ptr,          # [M, D] bf16/fp16/fp32
        w_ptr,          # [D]
        b_ptr,          # [D]
        kc_ptr,         # float8_e4m3fn [CAP, D]
        ksc_ptr,        # fp32 [CAP]
        slots_ptr,      # int64/int32 [M]
        stride_km,
        stride_kc,
        eps,
        amax_floor,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused row-invariant LayerNorm + bf16 rounding + UE8M0 FP8 quant + scatter write to indexer K cache."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(k_ptr + row * stride_km + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        mean = tl.sum(xf, axis=0) / D
        diff = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        # Preserve exact bf16 rounding point of `layernorm_rows` before FP8 quantization
        kn = (diff * tl.rsqrt(var + eps) * w + b).to(x.dtype).to(tl.float32)
        kn = tl.where(mask, kn, 0.0)

        amax = tl.maximum(tl.max(tl.abs(kn), axis=0), amax_floor)
        s = _ld.div_rn(amax, 448.0)
        bits = s.to(tl.uint32, bitcast=True)
        ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
        sc = ceil_bits.to(tl.float32, bitcast=True)
        inv = tl.where(sc == 0.0, 0.0, _ld.div_rn(1.0, sc))
        q = tl.clamp(kn * inv, -448.0, 448.0).to(tl.float8e4nv)

        slot = tl.load(slots_ptr + row).to(tl.int64)
        tl.store(kc_ptr + slot * stride_kc + cols, q, mask=mask)
        tl.store(ksc_ptr + slot, sc)

    @triton.jit
    def _pick8_i64(lane, p0, p1, p2, p3, p4, p5, p6, p7):
        a = tl.where(lane == 0, p0, tl.where(lane == 1, p1, tl.where(lane == 2, p2, p3)))
        b = tl.where(lane == 4, p4, tl.where(lane == 5, p5, tl.where(lane == 6, p6, p7)))
        return tl.where(lane < 4, a, b)

    @triton.jit
    def _dsa_bypass_rows_multi_kernel(
        ctl0, ctl1, ctl2, ctl3, ctl4, ctl5, ctl6, ctl7,
        anc0, anc1, anc2, anc3, anc4, anc5, anc6, anc7,
        out_ptr,        # int32 [E*m, TOPK]
        stride_ctl,
        stride_anc,
        stride_om,
        M_LANE: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_ANC: tl.constexpr,
    ):
        """Multi-lane Ptr8 bypass kernel (1 launch for E<=8 uniform lanes, 0-bit identical to per-lane)."""
        g_idx = tl.program_id(0).to(tl.int64)
        lane = g_idx // M_LANE
        l_idx = g_idx - lane * M_LANE
        ctl_p = _pick8_i64(lane, ctl0, ctl1, ctl2, ctl3, ctl4, ctl5, ctl6, ctl7).to(tl.pointer_type(tl.int32))
        vis = tl.load(ctl_p + l_idx * stride_ctl + 0).to(tl.int64)
        Lt = tl.load(ctl_p + l_idx * stride_ctl + 1).to(tl.int64)
        if HAS_ANC:
            anc_p = _pick8_i64(lane, anc0, anc1, anc2, anc3, anc4, anc5, anc6, anc7).to(tl.pointer_type(tl.int32))
        for j0 in range(0, TOPK, BLOCK_K):
            offs = j0 + tl.arange(0, BLOCK_K)
            in_t = offs < TOPK
            is_pref = offs < Lt
            is_anc = (offs >= Lt) & (offs < vis)
            if HAS_ANC:
                anc_pos = tl.where(is_anc, offs - Lt, 0)
                anc_slot = tl.load(anc_p + l_idx * stride_anc + anc_pos, mask=is_anc, other=-1).to(tl.int32)
                val = tl.where(is_pref, offs.to(tl.int32), tl.where(is_anc, anc_slot, -1))
            else:
                val = tl.where(is_pref | is_anc, offs.to(tl.int32), -1)
            tl.store(out_ptr + g_idx * stride_om + offs, val, mask=in_t)

    @triton.jit
    def _dsa_write_k_cache_multi_kernel(
        k_ptr,          # [E*m, D] bf16/fp16/fp32
        w_ptr,          # [D]
        b_ptr,          # [D]
        kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
        ksc0, ksc1, ksc2, ksc3, ksc4, ksc5, ksc6, ksc7,
        sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7,
        stride_km,
        stride_kc,
        eps,
        amax_floor,
        M_LANE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Multi-lane Ptr8 fused LayerNorm + FP8 quant + scatter write (1 launch for E<=8 uniform lanes)."""
        row = tl.program_id(0).to(tl.int64)
        lane = row // M_LANE
        l_row = row - lane * M_LANE
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(k_ptr + row * stride_km + cols, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        mean = tl.sum(xf, axis=0) / D
        diff = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        kn = (diff * tl.rsqrt(var + eps) * w + b).to(x.dtype).to(tl.float32)
        kn = tl.where(mask, kn, 0.0)

        amax = tl.maximum(tl.max(tl.abs(kn), axis=0), amax_floor)
        s = _ld.div_rn(amax, 448.0)
        bits = s.to(tl.uint32, bitcast=True)
        ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
        sc = ceil_bits.to(tl.float32, bitcast=True)
        inv = tl.where(sc == 0.0, 0.0, _ld.div_rn(1.0, sc))
        q = tl.clamp(kn * inv, -448.0, 448.0).to(tl.float8e4nv)

        sp_p = _pick8_i64(lane, sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7).to(tl.pointer_type(tl.int64))
        slot = tl.load(sp_p + l_row).to(tl.int64)
        kc_p = _pick8_i64(lane, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7).to(tl.pointer_type(tl.float8e4nv))
        ksc_p = _pick8_i64(lane, ksc0, ksc1, ksc2, ksc3, ksc4, ksc5, ksc6, ksc7).to(tl.pointer_type(tl.float32))
        tl.store(kc_p + slot * stride_kc + cols, q, mask=mask)
        tl.store(ksc_p + slot, sc)

    @triton.jit
    def _dsa_prep_q_kernel(
        q_ptr,          # [M, H, D]
        w_ptr,          # [M, H]
        qo_ptr,         # float8_e4m3fn [M, H, D]
        wo_ptr,         # fp32 [M, H]
        stride_qm,
        stride_qh,
        stride_wm,
        stride_qom,
        stride_qoh,
        stride_wom,
        w_scale,
        amax_floor,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused per-(token, head) UE8M0 FP8 query quantization + effective weight scaling."""
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        xf = tl.load(q_ptr + row * stride_qm + h * stride_qh + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xf), axis=0), amax_floor)
        s = _ld.div_rn(amax, 448.0)
        bits = s.to(tl.uint32, bitcast=True)
        ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
        sc = ceil_bits.to(tl.float32, bitcast=True)
        inv = tl.where(sc == 0.0, 0.0, _ld.div_rn(1.0, sc))
        q = tl.clamp(xf * inv, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(qo_ptr + row * stride_qom + h * stride_qoh + cols, q, mask=mask)
        wr = tl.load(w_ptr + row * stride_wm + h).to(tl.float32)
        tl.store(wo_ptr + row * stride_wom + h, wr * sc * w_scale)


def layernorm_rows(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Strictly row-invariant LayerNorm `[M, D]` -> `[M, D]` on CUDA (CPU falls back to FP32 `F.layer_norm`)."""
    D = int(x.shape[-1])
    if not (HAVE_TRITON and x.is_cuda):
        return F.layer_norm(x.float(), (D,), weight.float(), bias.float(), eps).to(x.dtype)
    xc = x.contiguous()
    M = int(xc.shape[0])
    out = torch.empty_like(xc)
    if M == 0:
        return out
    BLOCK_H = triton.next_power_of_2(D)
    _layernorm_rows_kernel[(M,)](
        xc,
        weight.contiguous(),
        bias.contiguous(),
        out,
        xc.stride(0),
        out.stride(0),
        float(eps),
        H=D,
        BLOCK_H=BLOCK_H,
        num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    return out


def dsa_write_k_cache(
    k_raw: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    eps: float,
    k_cache: torch.Tensor,
    ks_cache: torch.Tensor,
    slots: torch.Tensor,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> None:
    """LayerNorm `k_raw [M, D]`, cast to `k_raw.dtype`, quantize UE8M0 FP8, and write at `slots`."""
    M, D = int(k_raw.shape[0]), int(k_raw.shape[-1])
    if M == 0:
        return
    if HAVE_TRITON and k_raw.is_cuda and k_raw.stride(-1) == 1:
        kc_fp8 = k_cache.view(torch.float8_e4m3fn)
        BLOCK_D = triton.next_power_of_2(D)
        _dsa_write_k_cache_kernel[(M,)](
            k_raw,
            k_norm_w,
            k_norm_b,
            kc_fp8,
            ks_cache,
            slots,
            k_raw.stride(0),
            kc_fp8.stride(0),
            float(eps),
            float(amax_floor),
            D=D,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return
    kn = layernorm_rows(k_raw, k_norm_w, k_norm_b, eps)
    q_u8, sc = quantize_fp8_ue8m0_rows(kn, amax_floor=amax_floor)
    idx = slots.to(torch.long)
    k_cache.index_copy_(0, idx, q_u8)
    ks_cache.index_copy_(0, idx, sc)


def _pad8_ptrs(tensors: list[torch.Tensor]) -> tuple[int, ...]:
    ptrs = [int(t.data_ptr()) for t in tensors]
    while len(ptrs) < 8:
        ptrs.append(ptrs[-1])
    return tuple(ptrs)


def dsa_write_k_cache_multi(
    k_raw: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    eps: float,
    k_caches: list[torch.Tensor],
    ks_caches: list[torch.Tensor],
    slots_list: list[torch.Tensor],
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> bool:
    """Multi-lane Ptr8 indexer K write for `1 < E <= 8` uniform lanes (CUDA-graph safe). Returns True if fused."""
    E = len(k_caches)
    M_tot, D = int(k_raw.shape[0]), int(k_raw.shape[-1])
    if not (HAVE_TRITON and k_raw.is_cuda and 1 < E <= 8 and M_tot > 0 and M_tot % E == 0 and k_raw.stride(-1) == 1):
        return False
    m_lane = M_tot // E
    s_kc = int(k_caches[0].stride(0))
    if not (
        all(int(t.stride(0)) == s_kc and int(t.stride(1)) == 1 for t in k_caches)
        and all(int(t.stride(0)) == 1 for t in ks_caches)
        and all(s.dtype == torch.int64 and int(s.shape[0]) == m_lane and int(s.stride(0)) == 1 for s in slots_list)
    ):
        return False
    kc_p = _pad8_ptrs(k_caches)
    ksc_p = _pad8_ptrs(ks_caches)
    sp_p = _pad8_ptrs(slots_list)
    BLOCK_D = triton.next_power_of_2(D)
    _dsa_write_k_cache_multi_kernel[(M_tot,)](
        k_raw,
        k_norm_w,
        k_norm_b,
        *kc_p,
        *ksc_p,
        *sp_p,
        k_raw.stride(0),
        s_kc,
        float(eps),
        float(amax_floor),
        M_LANE=m_lane,
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return True


def dsa_bypass_rows_multi(
    ctls: list[torch.Tensor],
    ancs: list[torch.Tensor | None],
    topk: int,
) -> torch.Tensor | None:
    """Multi-lane Ptr8 bypass index fill for `1 < E <= 8` uniform short-context lanes. Returns None if ineligible."""
    E = len(ctls)
    if not (HAVE_TRITON and 1 < E <= 8 and ctls[0].is_cuda):
        return None
    m_lane = int(ctls[0].shape[0])
    if m_lane <= 0:
        return None
    ctls_c = [c.contiguous() for c in ctls]
    if not all(int(c.shape[0]) == m_lane and c.dtype == torch.int32 and int(c.stride(0)) == int(ctls_c[0].stride(0)) for c in ctls_c):
        return None
    has_anc = all(a is not None for a in ancs)
    if any(a is not None for a in ancs) and not has_anc:
        return None
    if has_anc:
        ancs_c = [a.contiguous() for a in ancs]
        s_anc = int(ancs_c[0].stride(0))
        if not all(int(a.shape[0]) == m_lane and a.dtype == torch.int32 and int(a.stride(0)) == s_anc for a in ancs_c):
            return None
    else:
        ancs_c = ctls_c
        s_anc = int(ctls_c[0].stride(0))
    out = torch.empty((E * m_lane, topk), dtype=torch.int32, device=ctls_c[0].device)
    ctl_p = _pad8_ptrs(ctls_c)
    anc_p = _pad8_ptrs(ancs_c)
    _dsa_bypass_rows_multi_kernel[(E * m_lane,)](
        *ctl_p,
        *anc_p,
        out,
        ctls_c[0].stride(0),
        s_anc,
        out.stride(0),
        M_LANE=m_lane,
        TOPK=topk,
        BLOCK_K=256,
        HAS_ANC=has_anc,
        num_warps=4,
    )
    return out


def dsa_prep_q(
    q_raw: torch.Tensor,
    weights_raw: torch.Tensor,
    n_heads: int,
    head_dim: int,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize indexer queries `[M, H, D]` to FP8 UE8M0 and fold `(q_scale * weights_scale)` into `weights`."""
    M = int(q_raw.shape[0])
    q = q_raw.view(M, n_heads, head_dim)
    w_scale = (head_dim**-0.5) * (n_heads**-0.5)
    if HAVE_TRITON and q.is_cuda and q.stride(-1) == 1 and M > 0:
        q_out = torch.empty((M, n_heads, head_dim), dtype=torch.uint8, device=q.device)
        w_eff = torch.empty((M, n_heads), dtype=torch.float32, device=q.device)
        qo_fp8 = q_out.view(torch.float8_e4m3fn)
        BLOCK_D = triton.next_power_of_2(head_dim)
        _dsa_prep_q_kernel[(M, n_heads)](
            q,
            weights_raw,
            qo_fp8,
            w_eff,
            q.stride(0),
            q.stride(1),
            weights_raw.stride(0),
            qo_fp8.stride(0),
            qo_fp8.stride(1),
            w_eff.stride(0),
            float(w_scale),
            float(amax_floor),
            D=head_dim,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return q_out, w_eff
    q_u8, q_sc = quantize_fp8_ue8m0_rows(q, amax_floor=amax_floor)
    w_eff = (weights_raw.float() * q_sc * w_scale).contiguous()
    return q_u8.contiguous(), w_eff


def _deterministic_topk_positions(scores: torch.Tensor, k_eff: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-k over FP32 `scores [Q, N]` where ties strictly prefer lower logical position."""
    N = int(scores.shape[1])
    bits = scores.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    inv_pos = (0x7FFFFFFF - torch.arange(N, dtype=torch.int64, device=scores.device)).unsqueeze(0)
    packed = (ordered << 32) | inv_pos
    _, top_pos = torch.topk(packed, k_eff, dim=-1, largest=True, sorted=True)
    top_vals = scores.gather(1, top_pos)
    return top_vals, top_pos


def _score_and_topk_stripe(
    q_u8: torch.Tensor,
    w_eff: torch.Tensor,
    k_cache: torch.Tensor,
    ks_cache: torch.Tensor,
    n_keys: int,
    topk: int,
    *,
    causal_base: int | None = None,
    q_start: int = 0,
) -> torch.Tensor:
    """Score `[Q, H, D]` against `k_cache[:n_keys]` and return `[Q, topk]` int32 indices."""
    Q, H, D = q_u8.shape
    if HAVE_TRITON and q_u8.is_cuda:
        scores = torch.empty((Q, n_keys), dtype=torch.float32, device=q_u8.device)
        BLOCK_Q = 64
        BLOCK_K = 64
        q_fp8 = q_u8.view(torch.float8_e4m3fn)
        k_fp8 = k_cache[:n_keys].view(torch.float8_e4m3fn)
        _dsa_score_stripe_tc_kernel[(triton.cdiv(Q, BLOCK_Q), triton.cdiv(n_keys, BLOCK_K))](
            q_fp8,
            w_eff,
            k_fp8,
            ks_cache[:n_keys],
            scores,
            q_fp8.stride(0),
            q_fp8.stride(1),
            w_eff.stride(0),
            k_fp8.stride(0),
            scores.stride(0),
            Q,
            n_keys,
            q_start,
            0 if causal_base is None else int(causal_base),
            IS_CAUSAL=(causal_base is not None),
            H=H,
            D=D,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )
    else:
        qf = q_u8.view(torch.float8_e4m3fn).float()  # [Q, H, D]
        kf = k_cache[:n_keys].view(torch.float8_e4m3fn).float()  # [N, D]
        dots = torch.einsum("qhd,nd->qhn", qf, kf)
        scores = torch.einsum("qhn,qh->qn", F.relu(dots), w_eff) * ks_cache[:n_keys].unsqueeze(0)
        if causal_base is not None:
            k_pos = torch.arange(n_keys, device=q_u8.device)[None, :]
            q_pos = (int(causal_base) + q_start + torch.arange(Q, device=q_u8.device))[:, None]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

    k_eff = min(topk, n_keys)
    top_vals, top_idx = torch.topk(scores, k_eff, dim=-1, largest=True, sorted=True)
    top_idx = torch.where(torch.isneginf(top_vals), torch.full_like(top_idx, -1), top_idx).to(torch.int32)
    if k_eff < topk:
        pad = torch.full((Q, topk - k_eff), -1, dtype=torch.int32, device=q_u8.device)
        top_idx = torch.cat((top_idx, pad), dim=-1)
    return top_idx


def _score_and_topk_stripe_compact(
    q_u8: torch.Tensor,
    w_eff: torch.Tensor,
    k_cache: torch.Tensor,
    ks_cache: torch.Tensor,
    n_keys: int,
    topk: int,
    *,
    causal_base: int | None = None,
    q_start: int = 0,
    cap: int = 6144,
    k_samp_cache: tuple[int, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact threshold-compacted FP8 Tensor-Core top-k for long context (`n_keys >= 16384`).

    1) Proposes a per-query threshold `tau` from a 1/S deterministic key sample.
    2) Scores every visible key with FP8 Tensor Cores and compacts ONLY `score >= tau` into `[Q, cap]`.
    3) Runs top-k over `[Q, cap]` (10x-42x smaller than `[Q, n_keys]`), with batched exact fallback
       for any rare underflow (`cnt < topk`) or overflow (`cnt > cap`) rows — 100% mathematically exact!
    """
    Q, H, D = q_u8.shape
    dev = q_u8.device
    q_fp8 = q_u8.view(torch.float8_e4m3fn)
    k_fp8 = k_cache[:n_keys].view(torch.float8_e4m3fn)

    # Stage 1: Deterministic strided key sample for threshold proposal (reuses pre-packed sample!)
    if k_samp_cache is not None:
        stride_s, k_samp_all, ks_samp_all = k_samp_cache
        n_samp = (n_keys + stride_s - 1) // stride_s
        k_samp = k_samp_all[:n_samp]
        ks_samp = ks_samp_all[:n_samp]
    else:
        stride_s = 16 if n_keys < 98304 else 32
        k_samp = k_fp8[::stride_s].contiguous()
        ks_samp = ks_cache[:n_keys:stride_s].contiguous()
        n_samp = int(k_samp.shape[0])

    s_scores = torch.empty((Q, n_samp), dtype=torch.float32, device=dev)
    BLOCK_Q_S, BLOCK_K_S = 64, 64
    _dsa_score_stripe_tc_kernel[(triton.cdiv(Q, BLOCK_Q_S), triton.cdiv(n_samp, BLOCK_K_S))](
        q_fp8, w_eff, k_samp, ks_samp, s_scores,
        q_fp8.stride(0), q_fp8.stride(1), w_eff.stride(0), k_samp.stride(0), s_scores.stride(0),
        Q, n_samp, 0, 0, IS_CAUSAL=False, H=H, D=D, BLOCK_Q=BLOCK_Q_S, BLOCK_K=BLOCK_K_S,
        num_warps=4, num_stages=2,
    )
    if causal_base is not None:
        s_pos = (torch.arange(n_samp, device=dev) * stride_s)[None, :]
        q_max = (int(causal_base) + q_start + torch.arange(Q, device=dev))[:, None]
        s_scores = s_scores.masked_fill(s_pos > q_max, float("-inf"))

    exp_rank = topk // stride_s
    r_samp = min(n_samp, max(exp_rank + 36, int(exp_rank * 1.35)))
    top_s, _ = torch.topk(s_scores, r_samp, dim=-1, largest=True, sorted=True)
    tau = top_s[:, -1].contiguous()

    # Stage 2: Full FP8 Tensor-Core scoring + in-register threshold compaction (zero [Q, n_keys] DRAM!)
    cand_sc = torch.full((Q, cap), float("-inf"), dtype=torch.float32, device=dev)
    cand_id = torch.full((Q, cap), -1, dtype=torch.int32, device=dev)
    cand_cnt = torch.zeros((Q,), dtype=torch.int32, device=dev)
    BLOCK_Q_C, BLOCK_K_C = 64, 64
    _dsa_score_compact_tc_kernel[(triton.cdiv(Q, BLOCK_Q_C), triton.cdiv(n_keys, BLOCK_K_C))](
        q_fp8, w_eff, k_fp8, ks_cache[:n_keys], tau,
        cand_sc, cand_id, cand_cnt,
        q_fp8.stride(0), q_fp8.stride(1), w_eff.stride(0), k_fp8.stride(0), cand_sc.stride(0),
        Q, n_keys, q_start, 0 if causal_base is None else int(causal_base),
        CAP=cap, IS_CAUSAL=(causal_base is not None), H=H, D=D, BLOCK_Q=BLOCK_Q_C, BLOCK_K=BLOCK_K_C,
        num_warps=4, num_stages=2,
    )

    # Stage 3: Exact top-k on compact [Q, cap] candidates
    top_vals, top_pos = torch.topk(cand_sc, topk, dim=-1, largest=True, sorted=True)
    out = cand_id.gather(1, top_pos)
    out = torch.where(torch.isneginf(top_vals), torch.full_like(out, -1), out)

    # Batched exact fallback for any rare underflow/overflow rows (guarantees 100% mathematical exactness!)
    bad_mask = (cand_cnt < topk) | (cand_cnt > cap)
    if bool(bad_mask.any().item()):
        bad_rows = torch.nonzero(bad_mask, as_tuple=False).reshape(-1)
        nb = int(bad_rows.numel())
        q_bad = q_u8.index_select(0, bad_rows).contiguous()
        w_bad = w_eff.index_select(0, bad_rows).contiguous()
        scores_b = torch.empty((nb, n_keys), dtype=torch.float32, device=dev)
        qb_fp8 = q_bad.view(torch.float8_e4m3fn)
        _dsa_score_stripe_tc_kernel[(triton.cdiv(nb, 64), triton.cdiv(n_keys, 64))](
            qb_fp8, w_bad, k_fp8, ks_cache[:n_keys], scores_b,
            qb_fp8.stride(0), qb_fp8.stride(1), w_bad.stride(0), k_fp8.stride(0), scores_b.stride(0),
            nb, n_keys, 0, 0, IS_CAUSAL=False, H=H, D=D, BLOCK_Q=64, BLOCK_K=64,
            num_warps=4, num_stages=2,
        )
        if causal_base is not None:
            k_pos = torch.arange(n_keys, device=dev)[None, :]
            q_max_b = (int(causal_base) + q_start + bad_rows)[:, None]
            scores_b = scores_b.masked_fill(k_pos > q_max_b, float("-inf"))
        tv_b, ti_b = torch.topk(scores_b, min(topk, n_keys), dim=-1, largest=True, sorted=True)
        ti_b = torch.where(torch.isneginf(tv_b), torch.full_like(ti_b, -1), ti_b).to(torch.int32)
        out.index_copy_(0, bad_rows, ti_b)
    return out


def dsa_select_chunk(
    q_u8: torch.Tensor,
    w_eff: torch.Tensor,
    k_cache: torch.Tensor,
    ks_cache: torch.Tensor,
    start: int,
    topk: int,
    *,
    stripe: int = 512,
) -> torch.Tensor:
    """Exact causal top-k selection for a prompt chunk `[T, H, D]` starting at `start` (bounded memory)."""
    T = int(q_u8.shape[0])
    dev = q_u8.device
    out = torch.full((T, topk), -1, dtype=torch.int32, device=dev)
    if T == 0:
        return out
    total_keys = start + T
    # Fast bypass: if the entire prefix fits in `topk`, every causal position is selected!
    if total_keys <= topk:
        cols = torch.arange(total_keys, dtype=torch.int32, device=dev)[None, :]
        q_max = (start + torch.arange(T, dtype=torch.int32, device=dev))[:, None]
        out[:, :total_keys] = torch.where(cols <= q_max, cols, torch.full_like(cols, -1))
        return out

    # Pre-pack strided sample ONCE across the entire chunk for threshold proposals
    use_compact = HAVE_TRITON and q_u8.is_cuda
    k_samp_cache = None
    if use_compact and total_keys >= 16384:
        stride_s = 16 if total_keys < 98304 else 32
        k_fp8_all = k_cache[:total_keys].view(torch.float8_e4m3fn)
        k_samp_cache = (stride_s, k_fp8_all[::stride_s].contiguous(), ks_cache[:total_keys:stride_s].contiguous())

    for q0 in range(0, T, stripe):
        q1 = min(q0 + stripe, T)
        n_keys_stripe = start + q1
        if n_keys_stripe <= topk:
            cols = torch.arange(n_keys_stripe, dtype=torch.int32, device=dev)[None, :]
            q_max = (start + q0 + torch.arange(q1 - q0, dtype=torch.int32, device=dev))[:, None]
            out[q0:q1, :n_keys_stripe] = torch.where(cols <= q_max, cols, torch.full_like(cols, -1))
        elif use_compact and n_keys_stripe >= 16384:
            out[q0:q1] = _score_and_topk_stripe_compact(
                q_u8[q0:q1],
                w_eff[q0:q1],
                k_cache,
                ks_cache,
                n_keys_stripe,
                topk,
                causal_base=start,
                q_start=q0,
                k_samp_cache=k_samp_cache,
            )
        else:
            out[q0:q1] = _score_and_topk_stripe(
                q_u8[q0:q1],
                w_eff[q0:q1],
                k_cache,
                ks_cache,
                n_keys_stripe,
                topk,
                causal_base=start,
                q_start=q0,
            )
    return out


def dsa_select_rows(
    q_u8: torch.Tensor | None,
    w_eff: torch.Tensor | None,
    k_cache: torch.Tensor,
    ks_cache: torch.Tensor,
    ctl: torch.Tensor,
    anc: torch.Tensor | None,
    topk: int,
    *,
    k_bucket: int | None = None,
) -> torch.Tensor:
    """Exact row-invariant top-k selection for decode (`M=1`) and verify trees (`M<=64`).

    Each row `m` sees committed prefix `0 .. Lt - 1` (`Lt = ctl[m, 1]`) plus its own tree path
    `anc[m, :depth + 1]` (`depth + 1 = ctl[m, 0] - Lt`). Speculative siblings are never visible.
    When `k_bucket` is provided on CUDA (0 = bypass, >0 = bucketed key capacity), executes purely
    on GPU with zero host syncs (CUDA-graph capturable). `q_u8` and `w_eff` may be `None` when
    bypassing (`k_bucket == 0` or `max_vis <= topk`).
    """
    M = int(ctl.shape[0])
    dev = ctl.device
    out = torch.full((M, topk), -1, dtype=torch.int32, device=dev)
    if M == 0:
        return out

    if HAVE_TRITON and ctl.is_cuda:
        ctl_c = ctl.contiguous()
        has_anc = anc is not None
        anc_c = anc.contiguous() if has_anc else ctl_c
        if k_bucket is None:
            max_vis = int(ctl_c[:, 0].max().item())
            k_bucket = 0 if max_vis <= topk else max_vis
        if k_bucket == 0:
            _dsa_bypass_rows_kernel[(M,)](
                ctl_c,
                anc_c,
                out,
                ctl_c.stride(0),
                anc_c.stride(0),
                out.stride(0),
                TOPK=topk,
                BLOCK_K=256,
                HAS_ANC=has_anc,
                num_warps=4,
            )
            return out
        assert q_u8 is not None and w_eff is not None, "q_u8 and w_eff required when k_bucket > 0"
        _, H, D = q_u8.shape
        K_B = int(k_bucket)
        ranks = torch.empty((M, K_B), dtype=torch.int64, device=dev)
        cand_ids = torch.empty((M, K_B), dtype=torch.int32, device=dev)
        BLOCK_K = 64
        q_fp8 = q_u8.view(torch.float8_e4m3fn)
        k_fp8 = k_cache.view(torch.float8_e4m3fn)
        _dsa_score_rows_tree_kernel[(M, triton.cdiv(K_B, BLOCK_K))](
            q_fp8,
            w_eff,
            k_fp8,
            ks_cache,
            ctl_c,
            anc_c,
            ranks,
            cand_ids,
            q_fp8.stride(0),
            q_fp8.stride(1),
            w_eff.stride(0),
            k_fp8.stride(0),
            ctl_c.stride(0),
            anc_c.stride(0),
            ranks.stride(0),
            cand_ids.stride(0),
            K_B,
            TOPK=topk,
            H=H,
            D=D,
            BLOCK_K=BLOCK_K,
            HAS_ANC=has_anc,
            num_warps=4,
        )
        k_eff = min(topk, K_B)
        _, top_pos = torch.topk(ranks, k_eff, dim=-1, largest=True, sorted=True)
        out[:, :k_eff] = cand_ids.gather(1, top_pos)
        return out

    ctl_cpu = ctl.detach().cpu().tolist()
    Lt = int(ctl_cpu[0][1])
    max_vis = max(int(r[0]) for r in ctl_cpu)

    # Fast bypass when every row's valid positions fit in `topk`
    if max_vis <= topk:
        prefix = torch.arange(Lt, dtype=torch.int32, device=dev)
        for m in range(M):
            vis = int(ctl_cpu[m][0])
            n_anc = vis - Lt
            if Lt > 0:
                out[m, :Lt] = prefix
            if n_anc > 0:
                if anc is not None:
                    out[m, Lt : Lt + n_anc] = anc[m, :n_anc].to(torch.int32)
                else:
                    out[m, Lt : Lt + n_anc] = torch.arange(Lt, Lt + n_anc, dtype=torch.int32, device=dev)
        return out

    # Score committed prefix `[0 .. Lt)` in one pass across all M rows
    if Lt > 0:
        qf = q_u8.view(torch.float8_e4m3fn).float()
        kf = k_cache[:Lt].view(torch.float8_e4m3fn).float()
        pref_scores = torch.einsum("qhn,qh->qn", F.relu(torch.einsum("qhd,nd->qhn", qf, kf)), w_eff) * ks_cache[:Lt].unsqueeze(0)
    else:
        pref_scores = torch.empty((M, 0), dtype=torch.float32, device=dev)

    # Combine each row's committed prefix scores with its tree ancestors (`anc[m, :n_anc]`)
    qf_all = q_u8.view(torch.float8_e4m3fn).float()
    for m in range(M):
        vis = int(ctl_cpu[m][0])
        n_anc = vis - Lt
        if n_anc > 0:
            anc_ids = anc[m, :n_anc].to(torch.long) if anc is not None else torch.arange(Lt, Lt + n_anc, dtype=torch.long, device=dev)
            ka = k_cache.index_select(0, anc_ids).view(torch.float8_e4m3fn).float()
            ksa = ks_cache.index_select(0, anc_ids)
            sa = torch.einsum("hn,h->n", F.relu(torch.einsum("hd,nd->hn", qf_all[m], ka)), w_eff[m]) * ksa
            all_sc = torch.cat((pref_scores[m], sa), dim=0)
            all_ids = torch.cat((torch.arange(Lt, dtype=torch.int32, device=dev), anc_ids.to(torch.int32)), dim=0)
        else:
            all_sc = pref_scores[m]
            all_ids = torch.arange(Lt, dtype=torch.int32, device=dev)
        k_eff = min(topk, int(all_sc.shape[0]))
        _, sel = torch.topk(all_sc, k_eff, largest=True, sorted=True)
        out[m, :k_eff] = all_ids.index_select(0, sel)
    return out


__all__ = [
    "DEFAULT_AMAX_FLOOR",
    "dsa_prep_q",
    "dsa_select_chunk",
    "dsa_select_rows",
    "dsa_write_k_cache",
    "layernorm_rows",
    "quantize_fp8_ue8m0_rows",
    "ue8m0_ceil_scale",
]
