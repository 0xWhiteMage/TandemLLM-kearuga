"""Shared CUDA/Triton kernels & exact reference for Sparse MQA (`attn.sparse_mqa`, 1 KV head, NoPE).

Supports BOTH:
  - FP8 KV cache (`fp8_kv_cache=True`): exact 528-byte per-128-group upward power-of-two FP8 K/V
    (`k_cache [ROWS, D] uint8`, `v_cache [ROWS, D] uint8`, `ks [ROWS, D//128] fp32`, `vs [ROWS, D//128] fp32`).
  - BF16 KV cache (`fp8_kv_cache=False`, e.g., MTP draft layer): `k_cache [ROWS, D] bf16`, `v_cache [ROWS, D] bf16`.

Exploits MQA directly on CUDA: loads each selected K/V row ONCE and multiplies against all 16 query heads
in one register tile (`BLOCK_H=16, BLOCK_N=32/64, HEAD_DIM=256`), with base-2 online FP32 softmax and
exact `-1` masked index skipping.
"""

from __future__ import annotations

import math

import torch

from tools.k_dsa import ue8m0_ceil_scale

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _ld

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

FP8_MAX = 448.0
KV_GROUP = 128
LOG2E = 1.4426950408889634


if HAVE_TRITON:

    @triton.jit
    def _write_kv_fp8_group128_kernel(
        k_ptr,
        v_ptr,
        kc_ptr,         # float8_e4m3fn [CAP, D]
        vc_ptr,         # float8_e4m3fn [CAP, D]
        ksc_ptr,        # fp32 [CAP, G]
        vsc_ptr,        # fp32 [CAP, G]
        slots_ptr,      # int64/int32 [M]
        stride_km,
        stride_vm,
        stride_kc,
        stride_vc,
        stride_ksc,
        stride_vsc,
        amax_floor,
        G: tl.constexpr,
        GROUP: tl.constexpr,
    ):
        """Single-launch fused FP8 E4M3 per-128-group upward pow2 quant + scatter write for K and V."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        is_v = blk >= G
        g = tl.where(is_v, blk - G, blk)
        slot = tl.load(slots_ptr + row).to(tl.int64)
        offs = g * GROUP + tl.arange(0, GROUP)

        if is_v:
            xf = tl.load(v_ptr + row * stride_vm + offs).to(tl.float32)
        else:
            xf = tl.load(k_ptr + row * stride_km + offs).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(xf), axis=0), amax_floor)
        s = _ld.div_rn(amax, 448.0)
        bits = s.to(tl.uint32, bitcast=True)
        ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
        sc = ceil_bits.to(tl.float32, bitcast=True)
        inv = tl.where(sc == 0.0, 0.0, _ld.div_rn(1.0, sc))
        q = tl.clamp(xf * inv, -448.0, 448.0).to(tl.float8e4nv)

        if is_v:
            tl.store(vc_ptr + slot * stride_vc + offs, q)
            tl.store(vsc_ptr + slot * stride_vsc + g, sc)
        else:
            tl.store(kc_ptr + slot * stride_kc + offs, q)
            tl.store(ksc_ptr + slot * stride_ksc + g, sc)


def write_kv_fp8_group128(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    ks_cache: torch.Tensor,
    vs_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize `[M, D]` K and V into per-128-group upward power-of-two FP8 E4M3 and store at `slots`."""
    M, D = k.shape
    if M == 0:
        return
    G = D // KV_GROUP
    amax_floor = FP8_MAX * float(scale_floor)

    if HAVE_TRITON and k.is_cuda and D % KV_GROUP == 0 and k.stride(1) == 1 and v.stride(1) == 1:
        kc_fp8 = k_cache.view(torch.float8_e4m3fn)
        vc_fp8 = v_cache.view(torch.float8_e4m3fn)
        _write_kv_fp8_group128_kernel[(M, 2 * G)](
            k,
            v,
            kc_fp8,
            vc_fp8,
            ks_cache,
            vs_cache,
            slots,
            k.stride(0),
            v.stride(0),
            kc_fp8.stride(0),
            vc_fp8.stride(0),
            ks_cache.stride(0),
            vs_cache.stride(0),
            float(amax_floor),
            G=G,
            GROUP=KV_GROUP,
            num_warps=4,
        )
        return

    idx = slots.to(torch.long)
    for src, dst_q, dst_s in ((k, k_cache, ks_cache), (v, v_cache, vs_cache)):
        xf = src.float().view(M, G, KV_GROUP)
        amax = xf.abs().amax(dim=-1)
        sc = ue8m0_ceil_scale(amax, amax_floor=amax_floor)
        inv = torch.where(sc == 0.0, torch.zeros_like(sc), 1.0 / sc)
        q = (xf * inv.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(M, D).view(torch.uint8)
        dst_q.index_copy_(0, idx, q)
        dst_s.index_copy_(0, idx, sc)


if HAVE_TRITON:

    @triton.jit
    def _sparse_mqa_fwd_kernel(
        q_ptr,          # [M, H, D] bf16
        k_ptr,          # [CAP, D] bf16 or fp8_e4m3
        v_ptr,          # [CAP, D] bf16 or fp8_e4m3
        ks_ptr,         # [CAP, G] fp32 (unused if not FP8)
        vs_ptr,         # [CAP, G] fp32 (unused if not FP8)
        idx_ptr,        # [M, TOPK] int32 (-1 padded)
        out_ptr,        # [M, H, D] bf16
        stride_qm,
        stride_qh,
        stride_kc,
        stride_vc,
        stride_ks,
        stride_vs,
        stride_im,
        stride_om,
        stride_oh,
        sm_scale_log2,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        D: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP8: tl.constexpr,
    ):
        """Sparse MQA forward: one CTA per query token processes all H heads sharing 1 KV head."""
        q_idx = tl.program_id(0).to(tl.int64)
        offs_h = tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        offs_d0 = tl.arange(0, 128)
        offs_d1 = 128 + offs_d0

        # Load Q in its native BF16/FP16 dtype split into two 128-dim halves so exact power-of-two
        # FP8 group scales factor cleanly outside the BF16 Tensor-Core dot products!
        q0 = tl.load(
            q_ptr + q_idx * stride_qm + offs_h[:, None] * stride_qh + offs_d0[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )
        q1 = tl.load(
            q_ptr + q_idx * stride_qm + offs_h[:, None] * stride_qh + offs_d1[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)

        idx_base = idx_ptr + q_idx * stride_im
        # Selected indices are packed contiguously with `-1` strictly at the tail, so stopping at the first
        # all-`-1` tile skips scanning dead tail blocks on short contexts while remaining 0-bit identical.
        n0 = 0
        more = 1
        while n0 < TOPK and more != 0:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_in = offs_n < TOPK
            kv_ids = tl.load(idx_base + offs_n, mask=n_in, other=-1).to(tl.int64)
            valid = n_in & (kv_ids >= 0)
            has_any = tl.max(valid.to(tl.int32), axis=0)
            if has_any != 0:
                safe_ids = tl.where(valid, kv_ids, 0)
                k0 = tl.load(
                    k_ptr + safe_ids[:, None] * stride_kc + offs_d0[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                k1 = tl.load(
                    k_ptr + safe_ids[:, None] * stride_kc + offs_d1[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                if IS_FP8:
                    ks0 = tl.load(ks_ptr + safe_ids * stride_ks + 0, mask=valid, other=0.0).to(tl.float32)
                    ks1 = tl.load(ks_ptr + safe_ids * stride_ks + 1, mask=valid, other=0.0).to(tl.float32)
                    qk = (
                        tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) * ks0[None, :]
                        + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32) * ks1[None, :]
                    ) * sm_scale_log2
                else:
                    qk = (
                        tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
                        + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
                    ) * sm_scale_log2
                qk = tl.where(h_mask[:, None] & valid[None, :], qk, -float("inf"))

                tile_max = tl.max(qk, axis=1)
                n_max = tl.maximum(tile_max, e_max)
                safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
                rescale = tl.exp2(e_max - safe_max)
                p = tl.where(h_mask[:, None] & valid[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
                e_sum = e_sum * rescale + tl.sum(p, axis=1)
                e_max = n_max

                v0 = tl.load(
                    v_ptr + safe_ids[:, None] * stride_vc + offs_d0[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                v1 = tl.load(
                    v_ptr + safe_ids[:, None] * stride_vc + offs_d1[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                if IS_FP8:
                    vs0 = tl.load(vs_ptr + safe_ids * stride_vs + 0, mask=valid, other=0.0).to(tl.float32)
                    vs1 = tl.load(vs_ptr + safe_ids * stride_vs + 1, mask=valid, other=0.0).to(tl.float32)
                    p0 = (p * vs0[None, :]).to(q0.dtype)
                    p1 = (p * vs1[None, :]).to(q0.dtype)
                else:
                    p0 = p.to(q0.dtype)
                    p1 = p0

                acc0 = acc0 * rescale[:, None] + tl.dot(p0, v0, out_dtype=tl.float32)
                acc1 = acc1 * rescale[:, None] + tl.dot(p1, v1, out_dtype=tl.float32)
            else:
                more = 0
            n0 += BLOCK_N

        inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
        o0 = (acc0 * inv_sum[:, None]).to(out_ptr.dtype.element_ty)
        o1 = (acc1 * inv_sum[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + q_idx * stride_om + offs_h[:, None] * stride_oh + offs_d0[None, :], o0, mask=h_mask[:, None])
        tl.store(out_ptr + q_idx * stride_om + offs_h[:, None] * stride_oh + offs_d1[None, :], o1, mask=h_mask[:, None])


    @triton.jit
    def _pick8_i64(lane, p0, p1, p2, p3, p4, p5, p6, p7):
        a = tl.where(lane == 0, p0, tl.where(lane == 1, p1, tl.where(lane == 2, p2, p3)))
        b = tl.where(lane == 4, p4, tl.where(lane == 5, p5, tl.where(lane == 6, p6, p7)))
        return tl.where(lane < 4, a, b)

    @triton.jit
    def _write_kv_fp8_group128_multi_kernel(
        k_ptr,
        v_ptr,
        kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        ksc0, ksc1, ksc2, ksc3, ksc4, ksc5, ksc6, ksc7,
        vsc0, vsc1, vsc2, vsc3, vsc4, vsc5, vsc6, vsc7,
        sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7,
        stride_km,
        stride_vm,
        stride_kc,
        stride_vc,
        stride_ksc,
        stride_vsc,
        amax_floor,
        M_LANE: tl.constexpr,
        G: tl.constexpr,
        GROUP: tl.constexpr,
    ):
        """Multi-lane Ptr8 FP8 E4M3 per-128-group KV scatter write (1 launch for E<=8 uniform lanes)."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        lane = row // M_LANE
        l_row = row - lane * M_LANE
        is_v = blk >= G
        g = tl.where(is_v, blk - G, blk)
        sp_p = _pick8_i64(lane, sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7).to(tl.pointer_type(tl.int64))
        slot = tl.load(sp_p + l_row).to(tl.int64)
        offs = g * GROUP + tl.arange(0, GROUP)

        if is_v:
            xf = tl.load(v_ptr + row * stride_vm + offs).to(tl.float32)
        else:
            xf = tl.load(k_ptr + row * stride_km + offs).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(xf), axis=0), amax_floor)
        s = _ld.div_rn(amax, 448.0)
        bits = s.to(tl.uint32, bitcast=True)
        ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
        sc = ceil_bits.to(tl.float32, bitcast=True)
        inv = tl.where(sc == 0.0, 0.0, _ld.div_rn(1.0, sc))
        q = tl.clamp(xf * inv, -448.0, 448.0).to(tl.float8e4nv)

        if is_v:
            vc_p = _pick8_i64(lane, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7).to(tl.pointer_type(tl.float8e4nv))
            vsc_p = _pick8_i64(lane, vsc0, vsc1, vsc2, vsc3, vsc4, vsc5, vsc6, vsc7).to(tl.pointer_type(tl.float32))
            tl.store(vc_p + slot * stride_vc + offs, q)
            tl.store(vsc_p + slot * stride_vsc + g, sc)
        else:
            kc_p = _pick8_i64(lane, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7).to(tl.pointer_type(tl.float8e4nv))
            ksc_p = _pick8_i64(lane, ksc0, ksc1, ksc2, ksc3, ksc4, ksc5, ksc6, ksc7).to(tl.pointer_type(tl.float32))
            tl.store(kc_p + slot * stride_kc + offs, q)
            tl.store(ksc_p + slot * stride_ksc + g, sc)

    @triton.jit
    def _write_kv_bf16_multi_kernel(
        k_ptr,
        v_ptr,
        kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7,
        stride_km,
        stride_vm,
        stride_kc,
        stride_vc,
        M_LANE: tl.constexpr,
        D: tl.constexpr,
    ):
        """Multi-lane Ptr8 BF16 KV scatter write (1 launch for E<=8 uniform lanes, e.g. SequentialMTPHead)."""
        row = tl.program_id(0).to(tl.int64)
        is_v = tl.program_id(1)
        lane = row // M_LANE
        l_row = row - lane * M_LANE
        sp_p = _pick8_i64(lane, sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7).to(tl.pointer_type(tl.int64))
        slot = tl.load(sp_p + l_row).to(tl.int64)
        offs = tl.arange(0, D)
        if is_v == 1:
            x = tl.load(v_ptr + row * stride_vm + offs).to(tl.bfloat16)
            vc_p = _pick8_i64(lane, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7).to(tl.pointer_type(tl.bfloat16))
            tl.store(vc_p + slot * stride_vc + offs, x)
        else:
            x = tl.load(k_ptr + row * stride_km + offs).to(tl.bfloat16)
            kc_p = _pick8_i64(lane, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7).to(tl.pointer_type(tl.bfloat16))
            tl.store(kc_p + slot * stride_kc + offs, x)

    @triton.jit
    def _sparse_mqa_fwd_multi_kernel(
        q_ptr,          # [E*m, H, D] bf16
        k0, k1, k2, k3, k4, k5, k6, k7,
        v0, v1, v2, v3, v4, v5, v6, v7,
        ks0, ks1, ks2, ks3, ks4, ks5, ks6, ks7,
        vs0, vs1, vs2, vs3, vs4, vs5, vs6, vs7,
        idx_ptr,        # [E*m, TOPK] int32 (-1 padded)
        out_ptr,        # [E*m, H, D] bf16
        stride_qm,
        stride_qh,
        stride_kc,
        stride_vc,
        stride_ks,
        stride_vs,
        stride_im,
        stride_om,
        stride_oh,
        sm_scale_log2,
        M_LANE: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        D: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP8: tl.constexpr,
    ):
        """Multi-lane Ptr8 Sparse MQA forward: launches all E*m query CTAs in one wave (0-bit identical)."""
        q_idx = tl.program_id(0).to(tl.int64)
        lane = q_idx // M_LANE
        offs_h = tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        offs_d0 = tl.arange(0, 128)
        offs_d1 = 128 + offs_d0

        if IS_FP8:
            k_p = _pick8_i64(lane, k0, k1, k2, k3, k4, k5, k6, k7).to(tl.pointer_type(tl.float8e4nv))
            v_p = _pick8_i64(lane, v0, v1, v2, v3, v4, v5, v6, v7).to(tl.pointer_type(tl.float8e4nv))
            ks_p = _pick8_i64(lane, ks0, ks1, ks2, ks3, ks4, ks5, ks6, ks7).to(tl.pointer_type(tl.float32))
            vs_p = _pick8_i64(lane, vs0, vs1, vs2, vs3, vs4, vs5, vs6, vs7).to(tl.pointer_type(tl.float32))
        else:
            k_p = _pick8_i64(lane, k0, k1, k2, k3, k4, k5, k6, k7).to(tl.pointer_type(tl.bfloat16))
            v_p = _pick8_i64(lane, v0, v1, v2, v3, v4, v5, v6, v7).to(tl.pointer_type(tl.bfloat16))

        q0 = tl.load(
            q_ptr + q_idx * stride_qm + offs_h[:, None] * stride_qh + offs_d0[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )
        q1 = tl.load(
            q_ptr + q_idx * stride_qm + offs_h[:, None] * stride_qh + offs_d1[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )

        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)

        idx_base = idx_ptr + q_idx * stride_im
        n0 = 0
        more = 1
        while n0 < TOPK and more != 0:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_in = offs_n < TOPK
            kv_ids = tl.load(idx_base + offs_n, mask=n_in, other=-1).to(tl.int64)
            valid = n_in & (kv_ids >= 0)
            has_any = tl.max(valid.to(tl.int32), axis=0)
            if has_any != 0:
                safe_ids = tl.where(valid, kv_ids, 0)
                k0_t = tl.load(
                    k_p + safe_ids[:, None] * stride_kc + offs_d0[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                k1_t = tl.load(
                    k_p + safe_ids[:, None] * stride_kc + offs_d1[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                if IS_FP8:
                    ks0_t = tl.load(ks_p + safe_ids * stride_ks + 0, mask=valid, other=0.0).to(tl.float32)
                    ks1_t = tl.load(ks_p + safe_ids * stride_ks + 1, mask=valid, other=0.0).to(tl.float32)
                    qk = (
                        tl.dot(q0, tl.trans(k0_t), out_dtype=tl.float32) * ks0_t[None, :]
                        + tl.dot(q1, tl.trans(k1_t), out_dtype=tl.float32) * ks1_t[None, :]
                    ) * sm_scale_log2
                else:
                    qk = (
                        tl.dot(q0, tl.trans(k0_t), out_dtype=tl.float32)
                        + tl.dot(q1, tl.trans(k1_t), out_dtype=tl.float32)
                    ) * sm_scale_log2
                qk = tl.where(h_mask[:, None] & valid[None, :], qk, -float("inf"))

                tile_max = tl.max(qk, axis=1)
                n_max = tl.maximum(tile_max, e_max)
                safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
                rescale = tl.exp2(e_max - safe_max)
                p = tl.where(h_mask[:, None] & valid[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
                e_sum = e_sum * rescale + tl.sum(p, axis=1)
                e_max = n_max

                v0_t = tl.load(
                    v_p + safe_ids[:, None] * stride_vc + offs_d0[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                v1_t = tl.load(
                    v_p + safe_ids[:, None] * stride_vc + offs_d1[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(q0.dtype)
                if IS_FP8:
                    vs0_t = tl.load(vs_p + safe_ids * stride_vs + 0, mask=valid, other=0.0).to(tl.float32)
                    vs1_t = tl.load(vs_p + safe_ids * stride_vs + 1, mask=valid, other=0.0).to(tl.float32)
                    p0 = (p * vs0_t[None, :]).to(q0.dtype)
                    p1 = (p * vs1_t[None, :]).to(q0.dtype)
                else:
                    p0 = p.to(q0.dtype)
                    p1 = p0

                acc0 = acc0 * rescale[:, None] + tl.dot(p0, v0_t, out_dtype=tl.float32)
                acc1 = acc1 * rescale[:, None] + tl.dot(p1, v1_t, out_dtype=tl.float32)
            else:
                more = 0
            n0 += BLOCK_N

        inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
        o0 = (acc0 * inv_sum[:, None]).to(out_ptr.dtype.element_ty)
        o1 = (acc1 * inv_sum[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + q_idx * stride_om + offs_h[:, None] * stride_oh + offs_d0[None, :], o0, mask=h_mask[:, None])
        tl.store(out_ptr + q_idx * stride_om + offs_h[:, None] * stride_oh + offs_d1[None, :], o1, mask=h_mask[:, None])


def sparse_mqa_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    *,
    scaling: float,
    fp8: bool,
    ks_cache: torch.Tensor | None = None,
    vs_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact row-by-row FP32 Sparse MQA reference (`[M, H, D]`, `[M, topk]` -> `[M, H, D]`)."""
    M, H, D = q.shape
    out = torch.zeros((M, H, D), dtype=q.dtype, device=q.device)
    if M == 0:
        return out
    G = D // KV_GROUP
    for m in range(M):
        ids = topk_idx[m]
        valid = ids >= 0
        sel = ids[valid].to(torch.long)
        if sel.numel() == 0:
            continue
        if fp8:
            kf = k_cache.index_select(0, sel).view(torch.float8_e4m3fn).float().view(-1, G, KV_GROUP)
            ks = ks_cache.index_select(0, sel).unsqueeze(-1)
            k = (kf * ks).view(-1, D)
            vf = v_cache.index_select(0, sel).view(torch.float8_e4m3fn).float().view(-1, G, KV_GROUP)
            vs = vs_cache.index_select(0, sel).unsqueeze(-1)
            v = (vf * vs).view(-1, D)
        else:
            k = k_cache.index_select(0, sel).float()
            v = v_cache.index_select(0, sel).float()
        qm = q[m].float()  # [H, D]
        logits = torch.matmul(qm, k.T) * float(scaling)  # [H, K_sel]
        probs = torch.softmax(logits, dim=-1)
        out[m] = torch.matmul(probs, v).to(q.dtype)
    return out


def sparse_mqa_fwd(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    *,
    scaling: float,
    fp8: bool,
    ks_cache: torch.Tensor | None = None,
    vs_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton Sparse MQA on CUDA (D=256), exact FP32 reference fallback on CPU or other head dims."""
    M, H, D = q.shape
    if M == 0:
        return torch.empty((0, H, D), dtype=q.dtype, device=q.device)
    if not (HAVE_TRITON and q.is_cuda) or D != 256 or q.dtype not in (torch.bfloat16, torch.float16):
        return sparse_mqa_reference(
            q, k_cache, v_cache, topk_idx, scaling=scaling, fp8=fp8, ks_cache=ks_cache, vs_cache=vs_cache
        )

    qc = q.contiguous()
    ic = topk_idx.contiguous()
    out = torch.empty_like(qc)
    k_view = k_cache.view(torch.float8_e4m3fn) if fp8 else k_cache
    v_view = v_cache.view(torch.float8_e4m3fn) if fp8 else v_cache
    ks_t = ks_cache if fp8 else q  # dummy when not fp8
    vs_t = vs_cache if fp8 else q
    BLOCK_H = max(16, triton.next_power_of_2(H))
    TOPK = int(ic.shape[1])
    BLOCK_N = 64 if TOPK >= 64 else max(16, triton.next_power_of_2(TOPK))

    _sparse_mqa_fwd_kernel[(M,)](
        qc,
        k_view,
        v_view,
        ks_t,
        vs_t,
        ic,
        out,
        qc.stride(0),
        qc.stride(1),
        k_view.stride(0),
        v_view.stride(0),
        ks_t.stride(0) if fp8 else 0,
        vs_t.stride(0) if fp8 else 0,
        ic.stride(0),
        out.stride(0),
        out.stride(1),
        float(scaling) * LOG2E,
        H=H,
        BLOCK_H=BLOCK_H,
        D=D,
        TOPK=TOPK,
        BLOCK_N=BLOCK_N,
        IS_FP8=bool(fp8),
        num_warps=4,
    )
    return out


def _pad8_ptrs(tensors: list[torch.Tensor]) -> tuple[int, ...]:
    ptrs = [int(t.data_ptr()) for t in tensors]
    while len(ptrs) < 8:
        ptrs.append(ptrs[-1])
    return tuple(ptrs)


def write_kv_fp8_group128_multi(
    k: torch.Tensor,
    v: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    ks_caches: list[torch.Tensor],
    vs_caches: list[torch.Tensor],
    slots_list: list[torch.Tensor],
    *,
    scale_floor: float = 0.0,
) -> bool:
    """Multi-lane Ptr8 FP8 per-128-group KV write for `1 < E <= 8` uniform lanes. Returns True if fused."""
    E = len(k_caches)
    M_tot, D = int(k.shape[0]), int(k.shape[1])
    if not (
        HAVE_TRITON and k.is_cuda and 1 < E <= 8 and M_tot > 0 and M_tot % E == 0
        and D % KV_GROUP == 0 and k.stride(1) == 1 and v.stride(1) == 1
    ):
        return False
    m_lane = M_tot // E
    s_kc, s_vc = int(k_caches[0].stride(0)), int(v_caches[0].stride(0))
    s_ksc, s_vsc = int(ks_caches[0].stride(0)), int(vs_caches[0].stride(0))
    if not (
        all(int(t.stride(0)) == s_kc and int(t.stride(1)) == 1 for t in k_caches)
        and all(int(t.stride(0)) == s_vc and int(t.stride(1)) == 1 for t in v_caches)
        and all(int(t.stride(0)) == s_ksc and int(t.stride(1)) == 1 for t in ks_caches)
        and all(int(t.stride(0)) == s_vsc and int(t.stride(1)) == 1 for t in vs_caches)
        and all(s.dtype == torch.int64 and int(s.shape[0]) == m_lane and int(s.stride(0)) == 1 for s in slots_list)
    ):
        return False
    G = D // KV_GROUP
    _write_kv_fp8_group128_multi_kernel[(M_tot, 2 * G)](
        k,
        v,
        *_pad8_ptrs(k_caches),
        *_pad8_ptrs(v_caches),
        *_pad8_ptrs(ks_caches),
        *_pad8_ptrs(vs_caches),
        *_pad8_ptrs(slots_list),
        k.stride(0),
        v.stride(0),
        s_kc,
        s_vc,
        s_ksc,
        s_vsc,
        float(FP8_MAX * float(scale_floor)),
        M_LANE=m_lane,
        G=G,
        GROUP=KV_GROUP,
        num_warps=4,
    )
    return True


def write_kv_bf16_multi(
    k: torch.Tensor,
    v: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    slots_list: list[torch.Tensor],
) -> bool:
    """Multi-lane Ptr8 BF16 KV scatter write for `1 < E <= 8` uniform lanes. Returns True if fused."""
    E = len(k_caches)
    M_tot, D = int(k.shape[0]), int(k.shape[1])
    if not (
        HAVE_TRITON and k.is_cuda and 1 < E <= 8 and M_tot > 0 and M_tot % E == 0
        and (D & (D - 1)) == 0 and k.stride(1) == 1 and v.stride(1) == 1
        and k_caches[0].dtype == torch.bfloat16 and v_caches[0].dtype == torch.bfloat16
    ):
        return False
    m_lane = M_tot // E
    s_kc, s_vc = int(k_caches[0].stride(0)), int(v_caches[0].stride(0))
    if not (
        all(t.dtype == torch.bfloat16 and int(t.stride(0)) == s_kc and int(t.stride(1)) == 1 for t in k_caches)
        and all(t.dtype == torch.bfloat16 and int(t.stride(0)) == s_vc and int(t.stride(1)) == 1 for t in v_caches)
        and all(s.dtype == torch.int64 and int(s.shape[0]) == m_lane and int(s.stride(0)) == 1 for s in slots_list)
    ):
        return False
    _write_kv_bf16_multi_kernel[(M_tot, 2)](
        k,
        v,
        *_pad8_ptrs(k_caches),
        *_pad8_ptrs(v_caches),
        *_pad8_ptrs(slots_list),
        k.stride(0),
        v.stride(0),
        s_kc,
        s_vc,
        M_LANE=m_lane,
        D=D,
        num_warps=4,
    )
    return True


def sparse_mqa_fwd_multi(
    q: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    topk_idx: torch.Tensor,
    *,
    scaling: float,
    fp8: bool,
    ks_caches: list[torch.Tensor] | None = None,
    vs_caches: list[torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Multi-lane Ptr8 Sparse MQA forward (`1 < E <= 8`, uniform `m` per lane, `D=256`). Returns None if ineligible."""
    E = len(k_caches)
    M_tot, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if not (
        HAVE_TRITON and q.is_cuda and 1 < E <= 8 and M_tot > 0 and M_tot % E == 0
        and D == 256 and q.dtype == torch.bfloat16
    ):
        return None
    m_lane = M_tot // E
    s_kc, s_vc = int(k_caches[0].stride(0)), int(v_caches[0].stride(0))
    if not (
        all(int(t.stride(0)) == s_kc and int(t.stride(1)) == 1 for t in k_caches)
        and all(int(t.stride(0)) == s_vc and int(t.stride(1)) == 1 for t in v_caches)
    ):
        return None
    if fp8:
        if ks_caches is None or vs_caches is None:
            return None
        s_ks, s_vs = int(ks_caches[0].stride(0)), int(vs_caches[0].stride(0))
        if not (
            all(int(t.stride(0)) == s_ks and int(t.stride(1)) == 1 for t in ks_caches)
            and all(int(t.stride(0)) == s_vs and int(t.stride(1)) == 1 for t in vs_caches)
        ):
            return None
        ks_p = _pad8_ptrs(ks_caches)
        vs_p = _pad8_ptrs(vs_caches)
    else:
        if not all(t.dtype == torch.bfloat16 for t in k_caches) or not all(t.dtype == torch.bfloat16 for t in v_caches):
            return None
        s_ks = s_vs = 1
        ks_p = vs_p = _pad8_ptrs(k_caches)

    qc = q.contiguous()
    ic = topk_idx.contiguous()
    out = torch.empty_like(qc)
    BLOCK_H = max(16, triton.next_power_of_2(H))
    TOPK = int(ic.shape[1])
    BLOCK_N = 64 if TOPK >= 64 else max(16, triton.next_power_of_2(TOPK))
    _sparse_mqa_fwd_multi_kernel[(M_tot,)](
        qc,
        *_pad8_ptrs(k_caches),
        *_pad8_ptrs(v_caches),
        *ks_p,
        *vs_p,
        ic,
        out,
        qc.stride(0),
        qc.stride(1),
        s_kc,
        s_vc,
        s_ks,
        s_vs,
        ic.stride(0),
        out.stride(0),
        out.stride(1),
        float(scaling) * LOG2E,
        M_LANE=m_lane,
        H=H,
        BLOCK_H=BLOCK_H,
        D=D,
        TOPK=TOPK,
        BLOCK_N=BLOCK_N,
        IS_FP8=fp8,
        num_warps=4,
    )
    return out


__all__ = [
    "KV_GROUP",
    "sparse_mqa_fwd",
    "sparse_mqa_fwd_multi",
    "sparse_mqa_reference",
    "write_kv_bf16_multi",
    "write_kv_fp8_group128",
    "write_kv_fp8_group128_multi",
]
