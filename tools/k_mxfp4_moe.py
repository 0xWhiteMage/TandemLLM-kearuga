"""Shared CUDA/Triton W4A16 MXFP4 (`[1, 32]` E2M1 + UE8M0) linear & grouped MoE kernels.

Zero permanent BF16 expert mirrors — weights remain packed in native MXFP4 (`uint8 [E, N, K//2]` +
`uint8 [E, N, K//32]` UE8M0) and are unpacked in registers on the fly:
  - `mxfp4_linear`: row-invariant 2D MXFP4 linear (`M=1..64` GEMV/MMA + chunk GEMM).
  - `mxfp4_moe_rows`: strictly row-invariant (`M=1 == M=K`) W4A16 expert pass for decode & verify blocks,
    supporting `clamped_relu2`, `relu2`, and `swiglu` activations.
  - `mxfp4_moe_chunk`: GPU-sorted grouped expert prefill (zero CPU `.tolist()` synchronization, zero
    Python loop over experts!) using tiled Triton W4A16 grouped GEMMs.
"""

from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


@functools.lru_cache(maxsize=1)
def _load_mxfp4_ext():
    from engine import native_build as nb
    from tools import gpu as _gpu

    cu = nb.source(__file__, "mxfp4_moe.cu")
    cpp = nb.source(__file__, "mxfp4_moe.cpp")
    # Omit --use_fast_math so UE8M0 code 0 (2^-127) and clamped_relu2 expf stay exact.
    return nb.load(
        name=f"tandem_k_mxfp4_moe_{nb.tag(cu, cpp)}",
        cpp_sources=cpp,
        cuda_sources=cu,
        functions=["mxfp4_moe_rows_sm121_cuda", "mxfp4_moe_prefill_sm121_cuda"],
        extra_cuda_cflags=["-O3", *_gpu.arch_flags("nvfp4_skinny")],
        verbose=False,
    )


_MXFP4_DEC_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_MXFP4_PF_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _get_decode_ws(dev: torch.device, E: int, M: int, P: int, I: int):
    """Fixed-capacity CUDA-graph-safe decode/verify workspace (never reallocated during graph capture)."""
    cap_e = max(512, E)
    cap_m = 64 if M <= 64 else max(256, M)
    cap_p = max(cap_m * 16, P)
    key = (dev, cap_e, cap_m, I)
    ws = _MXFP4_DEC_WS.get(key)
    if ws is None or ws[4].shape[0] < cap_p:
        ws = _MXFP4_DEC_WS[key] = (
            torch.empty((cap_e,), dtype=torch.int32, device=dev),          # ex_cnt
            torch.empty((cap_e, cap_m), dtype=torch.int32, device=dev),    # ex_pairs (CAP=cap_m)
            torch.empty((cap_e,), dtype=torch.int32, device=dev),          # active_ex
            torch.empty((1,), dtype=torch.int32, device=dev),              # active_n
            torch.empty((cap_p, I), dtype=torch.bfloat16, device=dev),     # mid
        )
    return ws[0][:E], ws[1][:E], ws[2][:E], ws[3], ws[4][:P]


def _get_prefill_ws(dev: torch.device, E: int, P: int):
    """Reusable zero-sync prefill metadata workspace (sized for max_tiles = ceil(P/64) + E)."""
    max_tiles = (P + 63) // 64 + E
    key = (dev, E)
    ws = _MXFP4_PF_WS.get(key)
    if ws is None or ws[2].shape[0] < P or ws[4].shape[0] < max_tiles:
        cap_p = max(P, 4096 * 10)
        cap_t = (cap_p + 63) // 64 + E
        ws = _MXFP4_PF_WS[key] = (
            torch.empty((E,), dtype=torch.int32, device=dev),          # ex_cnt
            torch.empty((E,), dtype=torch.int32, device=dev),          # ex_off
            torch.empty((cap_p,), dtype=torch.int32, device=dev),      # pair_slot
            torch.empty((cap_p,), dtype=torch.int32, device=dev),      # sorted_pairs
            torch.empty((cap_t,), dtype=torch.int32, device=dev),      # tile_ex
            torch.empty((cap_t,), dtype=torch.int32, device=dev),      # tile_start
            torch.empty((cap_t,), dtype=torch.int32, device=dev),      # tile_cnt
            torch.empty((1,), dtype=torch.int32, device=dev),          # total_tiles
        )
    return ws[0], ws[1], ws[2][:P], ws[3][:P], ws[4][:max_tiles], ws[5][:max_tiles], ws[6][:max_tiles], ws[7]


if HAVE_TRITON:
    _INT64_MIN = tl.constexpr(-(2**63))

    @triton.jit
    def _unpack_e2m1_nibbles(nib: tl.tensor) -> tl.tensor:
        """Exact branchless IEEE E2M1 4-bit nibble -> FP32 decode."""
        sign = tl.where((nib & 8) != 0, -1.0, 1.0)
        mag = nib & 7
        # 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
        val = tl.where(
            mag == 0,
            0.0,
            tl.where(
                mag == 1,
                0.5,
                tl.where(
                    mag == 2,
                    1.0,
                    tl.where(
                        mag == 3,
                        1.5,
                        tl.where(
                            mag == 4,
                            2.0,
                            tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                        ),
                    ),
                ),
            ),
        )
        return sign * val

    @triton.jit
    def _ue8m0_scale(sc_u8: tl.tensor) -> tl.tensor:
        """IEEE E8M0 uint8 exponent -> FP32 scale (`255` sentinel -> 0.0)."""
        bits = sc_u8.to(tl.int32) << 23
        s = bits.to(tl.float32, bitcast=True)
        return tl.where(sc_u8 == 255, 0.0, s)

    @triton.jit
    def _mxfp4_dequant_tile(
        w_ptr,
        s_ptr,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        offs_n,
        k0,
        N,
        K,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Dequantize a `[BLOCK_N, BLOCK_K]` (`BLOCK_K % 32 == 0`) MXFP4 tile into FP32/BF16."""
        # Packed bytes along K: BLOCK_K // 2
        offs_kb = tl.arange(0, BLOCK_K // 2)
        n_mask = offs_n < N
        kb_mask = (k0 // 2 + offs_kb) < (K // 2)
        packed = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + (k0 // 2 + offs_kb)[None, :] * stride_wk,
            mask=n_mask[:, None] & kb_mask[None, :],
            other=0,
        ).to(tl.int32)
        lo = _unpack_e2m1_nibbles(packed & 0x0F)
        hi = _unpack_e2m1_nibbles((packed >> 4) & 0x0F)
        # Scale blocks: 1 scale per 32 values = 16 bytes
        offs_sb = offs_kb // 16
        sc_u8 = tl.load(
            s_ptr + offs_n[:, None] * stride_sn + (k0 // 32 + offs_sb)[None, :] * stride_sk,
            mask=n_mask[:, None] & ((k0 // 32 + offs_sb) < (K // 32))[None, :],
            other=255,
        )
        sc = _ue8m0_scale(sc_u8)
        lo_s = lo * sc
        hi_s = hi * sc
        # Interleave [BLOCK_N, BLOCK_K//2] lo/hi -> [BLOCK_N, BLOCK_K]
        return tl.reshape(tl.join(lo_s, hi_s), (BLOCK_N, BLOCK_K))

    @triton.jit
    def _mxfp4_gemv_pair_kernel(
        x_ptr,
        ids_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        stride_xm,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_om,
        S_TOPK: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ACT_KIND: tl.constexpr,  # 0=none, 1=relu2, 2=clamped_relu2
        CLAMP_SCALE: tl.constexpr,
        INPUT_IS_PAIR: tl.constexpr,
    ):
        """Row-invariant per-(pair, N-tile) W4A16 MXFP4 projection for decode & verify blocks."""
        pair_idx = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        ex = tl.load(ids_ptr + pair_idx).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        if ex < 0:
            tl.store(out_ptr + pair_idx * stride_om + offs_n, 0.0, mask=n_mask)
            return

        x_row = pair_idx if INPUT_IS_PAIR else (pair_idx // S_TOPK)
        w_e = w_ptr + ex * stride_we
        s_e = s_ptr + ex * stride_se
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + x_row * stride_xm + offs_k, mask=offs_k < K, other=0.0).to(tl.float32)
            w_tile = _mxfp4_dequant_tile(
                w_e, s_e, stride_wn, stride_wk, stride_sn, stride_sk,
                offs_n, k0, N, K, BLOCK_N, BLOCK_K,
            )
            acc += tl.sum(w_tile * xv[None, :], axis=1)

        if ACT_KIND == 1:
            r = tl.maximum(acc, 0.0)
            acc = r * r
        elif ACT_KIND == 2:
            inv_c = 1.0 / CLAMP_SCALE
            # Triton tanh via exp: tanh(z) = (1 - exp(-2z))/(1 + exp(-2z)) for z>=0 (overflow-free!)
            pos = tl.maximum(acc, 0.0)
            z = pos * inv_c
            e = tl.exp(-2.0 * z)
            th = (1.0 - e) / (1.0 + e)
            r = (CLAMP_SCALE * th).to(out_ptr.dtype.element_ty)
            acc = r * r

        tl.store(out_ptr + pair_idx * stride_om + offs_n, acc, mask=n_mask)

    @triton.jit
    def _mxfp4_grouped_gemm_kernel(
        x_ptr,
        sorted_pairs_ptr,
        tile_expert_ptr,
        tile_start_ptr,
        tile_count_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        stride_xm,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_om,
        S_TOPK: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ACT_KIND: tl.constexpr,  # 0=none, 1=relu2, 2=clamped_relu2
        CLAMP_SCALE: tl.constexpr,
        INPUT_IS_PAIR: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
    ):
        """Tiled W4A16 Tensor-Core grouped MXFP4 GEMM for prompt prefill (zero CPU sync)."""
        tile_id = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        ex = tl.load(tile_expert_ptr + tile_id).to(tl.int64)
        start = tl.load(tile_start_ptr + tile_id).to(tl.int64)
        cnt = tl.load(tile_count_ptr + tile_id).to(tl.int64)

        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < cnt
        pairs = tl.load(sorted_pairs_ptr + start + offs_m, mask=m_mask, other=0).to(tl.int64)
        x_rows = pairs if INPUT_IS_PAIR else (pairs // S_TOPK)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N

        w_e = w_ptr + ex * stride_we
        s_e = s_ptr + ex * stride_se
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            a_tile = tl.load(
                x_ptr + x_rows[:, None] * stride_xm + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            w_tile = _mxfp4_dequant_tile(
                w_e, s_e, stride_wn, stride_wk, stride_sn, stride_sk,
                offs_n, k0, N, K, BLOCK_N, BLOCK_K,
            ).to(tl.bfloat16)
            acc = tl.dot(a_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)

        if ACT_KIND == 1:
            r = tl.maximum(acc, 0.0)
            acc = r * r
        elif ACT_KIND == 2:
            inv_c = 1.0 / CLAMP_SCALE
            pos = tl.maximum(acc, 0.0)
            z = pos * inv_c
            e = tl.exp(-2.0 * z)
            th = (1.0 - e) / (1.0 + e)
            r = (CLAMP_SCALE * th).to(tl.bfloat16) if OUT_IS_BF16 else (CLAMP_SCALE * th)
            acc = r * r

        out_vals = acc.to(tl.bfloat16) if OUT_IS_BF16 else acc
        tl.store(
            out_ptr + pairs[:, None] * stride_om + offs_n[None, :],
            out_vals,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _sigmoid_bias_topk_kernel(
        logits_ptr,
        bias_ptr,
        ids_ptr,
        wts_ptr,
        stride_lm,
        routed_scale,
        NUM_EXPERTS: tl.constexpr,
        TOPK: tl.constexpr,
        BIAS_ON_LOGITS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Row-invariant deterministic sigmoid + bias top-k routing (lower expert id wins ties)."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_lm
        cols = tl.arange(0, BLOCK_E)
        col_mask = cols < NUM_EXPERTS
        logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        scores = tl.sigmoid(logits)
        keys = (logits + bias) if BIAS_ON_LOGITS else (scores + bias)
        keys = tl.where(keys != keys, float("inf"), keys)
        bits = keys.to(tl.int32, bitcast=True)
        ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        # Pack (ordered_key, inverted_id) into int64 so highest key + lowest expert id wins!
        packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
        packed = tl.where(col_mask, packed, _INT64_MIN)

        k_cols = tl.arange(0, BLOCK_K)
        k_mask = k_cols < TOPK
        topk_ids = tl.zeros([BLOCK_K], dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

        chosen_logits = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
        weights = tl.where(k_mask, tl.sigmoid(chosen_logits), 0.0)
        weights = weights / tl.sum(weights, axis=0) * routed_scale
        tl.store(ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
        tl.store(wts_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float = 1.0,
    *,
    bias_space: str = "score",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-invariant normalized-sigmoid + bias top-k selection -> `(ids int32 [M, k], wts fp32 [M, k])`."""
    M, E = logits.shape
    if M == 0:
        return (
            torch.empty((0, topk), dtype=torch.int32, device=logits.device),
            torch.empty((0, topk), dtype=torch.float32, device=logits.device),
        )
    if HAVE_TRITON and logits.is_cuda:
        lc = logits.float().contiguous()
        bc = bias.float().contiguous()
        ids = torch.empty((M, topk), dtype=torch.int32, device=logits.device)
        wts = torch.empty((M, topk), dtype=torch.float32, device=logits.device)
        BLOCK_E = triton.next_power_of_2(E)
        BLOCK_K = max(2, triton.next_power_of_2(topk))
        _sigmoid_bias_topk_kernel[(M,)](
            lc,
            bc,
            ids,
            wts,
            lc.stride(0),
            float(routed_scale),
            NUM_EXPERTS=E,
            TOPK=int(topk),
            BIAS_ON_LOGITS=(bias_space == "logit"),
            BLOCK_E=BLOCK_E,
            BLOCK_K=BLOCK_K,
            num_warps=4 if M <= 256 else 1,
        )
        return ids, wts

    lf = logits.float()
    scores = torch.sigmoid(lf)
    keys = (lf + bias.float()) if bias_space == "logit" else (scores + bias.float())
    order = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :topk]
    w = torch.gather(scores, 1, order)
    w = w / w.sum(dim=-1, keepdim=True) * float(routed_scale)
    return order.to(torch.int32), w.float()


def _act_code(activation: str) -> int:
    if activation == "relu2":
        return 1
    if activation == "clamped_relu2":
        return 2
    raise ValueError(f"k_mxfp4_moe supports non-gated relu2/clamped_relu2, got {activation!r}")


def mxfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    f32: bool = False,
) -> torch.Tensor:
    """2D MXFP4 linear (`[M, K] @ [N, K]^T`) on CUDA or CPU."""
    from engine.methods.formats.mxfp4 import dequant_mxfp4_block32

    w = dequant_mxfp4_block32(weight, scale, out_dtype=torch.float32 if f32 else x.dtype)
    xi = x.float() if f32 else x
    bi = bias.to(w.dtype) if bias is not None else None
    y = F.linear(xi, w, bi)
    if f32:
        y = y.float()
    return y if out is None else out.copy_(y)


def mxfp4_moe_rows(
    x: torch.Tensor,
    ids: torch.Tensor,
    bank,
    *,
    activation: str = "clamped_relu2",
    clamp_scale: float | None = 16.0,
) -> torch.Tensor:
    """Row-invariant W4A16 MXFP4 MoE for decode & verify blocks (`[M, H]`, `[M, S]` -> `[M*S, H_out]` fp32)."""
    if not (HAVE_TRITON and x.is_cuda) or bank.gated:
        from engine.methods.formats.expert_bank import _reference_expert_rows

        return _reference_expert_rows(
            x, ids, bank, gated=bank.gated, activation=activation, clamp_scale=clamp_scale
        )

    M, H = x.shape
    _, S = ids.shape
    P = M * S
    I = bank.intermediate_size
    H_out = bank.out_size
    if P == 0:
        return torch.empty((0, H_out), dtype=torch.float32, device=x.device)

    act_code = _act_code(activation)
    cs = float(clamp_scale if clamp_scale is not None else 16.0)

    if x.is_cuda and x.dtype == torch.bfloat16 and M <= 256 and (H % 64) == 0 and (I % 64) == 0:
        xc = x.contiguous()
        ids_flat = ids.reshape(-1).to(torch.int32).contiguous()
        ex_cnt, ex_pairs, active_ex, active_n, mid = _get_decode_ws(x.device, bank.E, M, P, I)
        out = torch.empty((P, H_out), dtype=torch.float32, device=x.device)
        _load_mxfp4_ext().mxfp4_moe_rows_sm121_cuda(
            xc, ids_flat, bank.w1, bank.w1_scale, bank.w2, bank.w2_scale,
            ex_cnt, ex_pairs, active_ex, active_n, mid, out,
            int(S), int(act_code), float(cs),
        )
        return out

    ids_flat = ids.reshape(-1).contiguous()
    xc = x.contiguous()
    mid = torch.empty((P, I), dtype=x.dtype, device=x.device)
    out = torch.empty((P, H_out), dtype=torch.float32, device=x.device)

    BLOCK_N1 = 64
    BLOCK_K1 = 64
    _mxfp4_gemv_pair_kernel[(P, triton.cdiv(I, BLOCK_N1))](
        xc, ids_flat, bank.w1, bank.w1_scale, mid,
        xc.stride(0),
        bank.w1.stride(0), bank.w1.stride(1), bank.w1.stride(2),
        bank.w1_scale.stride(0), bank.w1_scale.stride(1), bank.w1_scale.stride(2),
        mid.stride(0),
        S_TOPK=S, N=I, K=H,
        BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
        ACT_KIND=act_code, CLAMP_SCALE=cs, INPUT_IS_PAIR=False,
        num_warps=4,
    )

    BLOCK_N2 = 64
    BLOCK_K2 = 64
    _mxfp4_gemv_pair_kernel[(P, triton.cdiv(H_out, BLOCK_N2))](
        mid, ids_flat, bank.w2, bank.w2_scale, out,
        mid.stride(0),
        bank.w2.stride(0), bank.w2.stride(1), bank.w2.stride(2),
        bank.w2_scale.stride(0), bank.w2_scale.stride(1), bank.w2_scale.stride(2),
        out.stride(0),
        S_TOPK=S, N=H_out, K=I,
        BLOCK_N=BLOCK_N2, BLOCK_K=BLOCK_K2,
        ACT_KIND=0, CLAMP_SCALE=cs, INPUT_IS_PAIR=True,
        num_warps=4,
    )
    return out


def _build_grouped_tiles(ids_flat: torch.Tensor, E: int, block_m: int):
    """Build GPU-resident `(sorted_pairs, tile_expert, tile_start, tile_count)` with minimal sync."""
    # Filter any negative/masked expert IDs before sorting
    valid_mask = (ids_flat >= 0) & (ids_flat < E)
    valid_pairs = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    if valid_pairs.numel() == 0:
        empty = torch.empty(0, dtype=torch.int32, device=ids_flat.device)
        return empty, empty, empty, empty
    valid_ex = ids_flat.index_select(0, valid_pairs).to(torch.int64)
    local_order = torch.argsort(valid_ex, stable=True)
    order = valid_pairs.index_select(0, local_order)
    sorted_ex = valid_ex.index_select(0, local_order)
    counts = torch.bincount(sorted_ex, minlength=E)
    starts = torch.cumsum(counts, dim=0) - counts
    n_tiles = (counts + block_m - 1) // block_m
    total_tiles = int(n_tiles.sum().item())
    if total_tiles == 0:
        empty = torch.empty(0, dtype=torch.int32, device=ids_flat.device)
        return order.to(torch.int32), empty, empty, empty
    tile_ex = torch.repeat_interleave(torch.arange(E, device=ids_flat.device, dtype=torch.int32), n_tiles)
    tile_base = torch.cumsum(n_tiles, dim=0) - n_tiles
    local_tile = torch.arange(total_tiles, device=ids_flat.device, dtype=torch.int64) - tile_base.index_select(
        0, tile_ex.to(torch.int64)
    )
    tile_start = (starts.index_select(0, tile_ex.to(torch.int64)) + local_tile * block_m).to(torch.int32)
    rem = counts.index_select(0, tile_ex.to(torch.int64)) - local_tile * block_m
    tile_count = rem.clamp(max=block_m).to(torch.int32)
    return order.to(torch.int32), tile_ex, tile_start, tile_count


def mxfp4_moe_chunk(
    x: torch.Tensor,
    ids: torch.Tensor,
    bank,
    *,
    activation: str = "clamped_relu2",
    clamp_scale: float | None = 16.0,
) -> torch.Tensor:
    """Tiled Tensor-Core grouped W4A16 MXFP4 MoE for prompt chunks (`[T, H]`, `[T, S]` -> `[T*S, H_out]` fp32)."""
    if not (HAVE_TRITON and x.is_cuda) or bank.gated:
        from engine.methods.formats.expert_bank import _reference_expert_chunk

        return _reference_expert_chunk(
            x, ids, bank, gated=bank.gated, activation=activation, clamp_scale=clamp_scale
        )

    T, H = x.shape
    _, S = ids.shape
    P = T * S
    I = bank.intermediate_size
    H_out = bank.out_size
    if P == 0:
        return torch.empty((0, H_out), dtype=torch.float32, device=x.device)

    # Short chunks with sparse expert occupancy reuse row-invariant grouped decode cleanly
    # (eliminates the BM=64 MMA occupancy cliff at T=65..192 when E >= 256, 0-bit identical arithmetic!).
    cut = int(os.environ.get("QWEN38_MXFP4_PREFILL_CUT", "192" if bank.E >= 256 else "64"))
    if T <= cut:
        return mxfp4_moe_rows(x, ids, bank, activation=activation, clamp_scale=clamp_scale)

    if x.is_cuda and x.dtype == torch.bfloat16 and (H % 64) == 0 and (I % 64) == 0:
        xc = x.contiguous()
        ids_flat = ids.reshape(-1).to(torch.int32).contiguous()
        act_code = _act_code(activation)
        cs = float(clamp_scale if clamp_scale is not None else 16.0)
        ex_cnt, ex_off, pair_slot, sorted_pairs, tile_ex, tile_start, tile_cnt, total_tiles = _get_prefill_ws(
            x.device, bank.E, P
        )
        mid = torch.empty((P, I), dtype=torch.bfloat16, device=x.device)
        out = torch.empty((P, H_out), dtype=torch.float32, device=x.device)
        _load_mxfp4_ext().mxfp4_moe_prefill_sm121_cuda(
            xc, ids_flat, bank.w1, bank.w1_scale, bank.w2, bank.w2_scale,
            ex_cnt, ex_off, pair_slot, sorted_pairs, tile_ex, tile_start, tile_cnt, total_tiles,
            mid, out, int(S), int(act_code), float(cs),
        )
        return out

    BLOCK_M = 32 if T < 512 else 64
    ids_flat = ids.reshape(-1).contiguous()
    sorted_pairs, tile_ex, tile_start, tile_count = _build_grouped_tiles(ids_flat, bank.E, BLOCK_M)
    num_tiles = int(tile_ex.shape[0])
    if num_tiles == 0:
        return torch.zeros((P, H_out), dtype=torch.float32, device=x.device)

    xc = x.contiguous()
    mid = torch.empty((P, I), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((P, H_out), dtype=torch.float32, device=x.device)
    act_code = _act_code(activation)
    cs = float(clamp_scale if clamp_scale is not None else 16.0)

    BLOCK_N1, BLOCK_K1 = 64, 64
    _mxfp4_grouped_gemm_kernel[(num_tiles, triton.cdiv(I, BLOCK_N1))](
        xc, sorted_pairs, tile_ex, tile_start, tile_count,
        bank.w1, bank.w1_scale, mid,
        xc.stride(0),
        bank.w1.stride(0), bank.w1.stride(1), bank.w1.stride(2),
        bank.w1_scale.stride(0), bank.w1_scale.stride(1), bank.w1_scale.stride(2),
        mid.stride(0),
        S_TOPK=S, N=I, K=H,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
        ACT_KIND=act_code, CLAMP_SCALE=cs, INPUT_IS_PAIR=False, OUT_IS_BF16=True,
        num_warps=4,
    )

    BLOCK_N2, BLOCK_K2 = 64, 64
    _mxfp4_grouped_gemm_kernel[(num_tiles, triton.cdiv(H_out, BLOCK_N2))](
        mid, sorted_pairs, tile_ex, tile_start, tile_count,
        bank.w2, bank.w2_scale, out,
        mid.stride(0),
        bank.w2.stride(0), bank.w2.stride(1), bank.w2.stride(2),
        bank.w2_scale.stride(0), bank.w2_scale.stride(1), bank.w2_scale.stride(2),
        out.stride(0),
        S_TOPK=S, N=H_out, K=I,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N2, BLOCK_K=BLOCK_K2,
        ACT_KIND=0, CLAMP_SCALE=cs, INPUT_IS_PAIR=True, OUT_IS_BF16=False,
        num_warps=4,
    )
    return out
