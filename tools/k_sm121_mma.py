"""SM121a (Blackwell GB10) hardware block-scaled MMA kernels for NVFP4 & MXFP8 MoE,
row-invariant BF16 Tensor Core linear, and fast message-gate / RMSNorm kernels.

v4 highlights:
- NVFP4 MoE Prefill (`M > 64`): FlashInfer SM120/SM121 CUTLASS TMA persistent
  `group_gemm_nvfp4_nt_groupwise` (`tn=64, tk=256/128, swap=False`) backed by zero-sync,
  sort-free custom CUDA glue (`count_and_assign` -> `build_padded_layout` ->
  `quant_scatter_swizzled` -> `swiglu_quant_swizzled` -> `gather_reduce_bf16`).
- MXFP8 MoE Prefill (`M > 64`): `BM=64, BK=128` dynamic-SMEM SM121a MMA with 0-bank-conflict
  XOR swizzle `c ^ ((r & 7) << 4)` and 100% async `cp_async_16` + `cp_async_4` scales.
- NVFP4 & MXFP8 MoE Decode (`M <= 64`): 0-bank-conflict, 100% async `cp.async`, bit-exact
  row-invariant (`M=1 == M=2..64`) SM121a hardware MMA.
- Fast `inv_rms_pair_cuda` for zero-temp algebraic BF16 message gating in chunk prefill.
"""

from __future__ import annotations

import functools
import os
import sys

import torch


def is_sm12x_cuda(device: torch.device | str | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    from tools import gpu as _gpu
    cap = _gpu.capability(dev)
    return cap is not None and cap[0] >= 12


@functools.lru_cache(maxsize=1)
def _have_flashinfer_group_nvfp4() -> bool:
    try:
        import flashinfer
        return hasattr(flashinfer.gemm, "group_gemm_nvfp4_nt_groupwise") and hasattr(
            flashinfer, "nvfp4_block_scale_interleave"
        )
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _load_sm121_mma_ext():
    from engine import native_build as nb
    from tools import gpu as _gpu

    for _d in (os.path.dirname(os.path.realpath(sys.executable)), os.path.dirname(sys.executable), "/usr/local/cuda/bin"):
        if _d and _d not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(_d):
            os.environ["PATH"] = f"{_d}{os.pathsep}{os.environ.get('PATH', '')}"
    src = nb.source(__file__, "sm121_mma.cu")
    return nb.load(
        name=f"tandem_sm121_mma_{nb.tag(src)}",
        cpp_sources="",
        cuda_sources=src,
        extra_cuda_cflags=["-O3", "--use_fast_math", *_gpu.arch_flags("nvfp4_skinny")],
        verbose=False,
    )


_NVFP4_DEC_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_MXFP8_DEC_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_FI_NVFP4_PF_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_MXFP8_PF_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_BF16_SK_WS: dict[torch.device, torch.Tensor] = {}
_MSG_PSQ_WS: dict[torch.device, torch.Tensor] = {}


def _get_nvfp4_dec_ws(dev: torch.device, M: int, n_pairs: int, E: int, H: int, I: int):
    cap_m = max(96, M)
    cap_p = max(96 * 8, n_pairs)
    cap_e = max(128, E)
    key = (dev, H, I)
    ws = _NVFP4_DEC_WS.get(key)
    if ws is None or ws[0].shape[0] < cap_m or ws[3].shape[0] < cap_p or ws[6].shape[0] < cap_e:
        ws = _NVFP4_DEC_WS[key] = (
            torch.empty((cap_m, H // 2), dtype=torch.uint8, device=dev),
            torch.empty((cap_m, H // 16), dtype=torch.uint8, device=dev),
            torch.empty((cap_m,), dtype=torch.float32, device=dev),
            torch.empty((cap_p, I // 2), dtype=torch.uint8, device=dev),
            torch.empty((cap_p, I // 16), dtype=torch.uint8, device=dev),
            torch.empty((cap_p,), dtype=torch.float32, device=dev),
            torch.empty((cap_e,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((cap_p, H), dtype=torch.bfloat16, device=dev),
            torch.empty((cap_e,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
        )
    return (
        ws[0][:M], ws[1][:M], ws[2][:M], ws[3][:n_pairs], ws[4][:n_pairs], ws[5][:n_pairs],
        ws[6][:E], ws[7], ws[8][:n_pairs], ws[9][:E], ws[10],
    )


def _get_bf16_sk_ws(dev: torch.device) -> torch.Tensor:
    buf = _BF16_SK_WS.get(dev)
    if buf is None:
        buf = _BF16_SK_WS[dev] = torch.empty((16, 96, 512), dtype=torch.float32, device=dev)
    return buf


def _get_msg_psq_ws(dev: torch.device) -> torch.Tensor:
    buf = _MSG_PSQ_WS.get(dev)
    if buf is None:
        buf = _MSG_PSQ_WS[dev] = torch.empty((3 * 96 * 64,), dtype=torch.float32, device=dev)
    return buf


def _get_mxfp8_dec_ws(dev: torch.device, M: int, n_pairs: int, E: int, H: int, I: int):
    cap_m = max(96, M)
    cap_p = max(96 * 8, n_pairs)
    cap_e = max(128, E)
    key = (dev, H, I)
    ws = _MXFP8_DEC_WS.get(key)
    if ws is None or ws[0].shape[0] < cap_m or ws[2].shape[0] < cap_p or ws[4].shape[0] < cap_e:
        ws = _MXFP8_DEC_WS[key] = (
            torch.empty((cap_m, H), dtype=torch.uint8, device=dev),
            torch.empty((cap_m, H // 32), dtype=torch.uint8, device=dev),
            torch.empty((cap_p, I), dtype=torch.uint8, device=dev),
            torch.empty((cap_p, I // 32), dtype=torch.uint8, device=dev),
            torch.empty((cap_e,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((cap_p, H), dtype=torch.bfloat16, device=dev),
            torch.empty((cap_e,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
        )
    return (
        ws[0][:M], ws[1][:M], ws[2][:n_pairs], ws[3][:n_pairs],
        ws[4][:E], ws[5], ws[6][:n_pairs], ws[7][:E], ws[8],
    )


def _get_fi_nvfp4_pf_ws(dev: torch.device, M: int, N_pairs: int, E: int, H: int, I: int):
    cum_cap = ((N_pairs + 4 * E + 127) // 128) * 128
    cum_sf = ((cum_cap + E * 128 + 127) // 128) * 128
    key = (dev, E, H, I)
    ws = _FI_NVFP4_PF_WS.get(key)
    if (
        ws is None
        or ws[0].shape[0] < M
        or ws[3].shape[0] < N_pairs
        or ws[8].shape[0] < cum_cap
        or ws[9].shape[0] < cum_sf
    ):
        ws = _FI_NVFP4_PF_WS[key] = (
            torch.empty((M, H // 2), dtype=torch.uint8, device=dev),          # 0: x_q0
            torch.empty((M, H // 16), dtype=torch.uint8, device=dev),         # 1: x_sf0
            torch.empty((E,), dtype=torch.int32, device=dev),                 # 2: counts
            torch.empty((N_pairs,), dtype=torch.int32, device=dev),           # 3: pos_in_ex
            torch.empty((E + 1,), dtype=torch.int32, device=dev),             # 4: m_indptr
            torch.empty((E,), dtype=torch.int32, device=dev),                 # 5: sf_m_offset
            torch.empty((E,), dtype=torch.float32, device=dev),               # 6: alpha13
            torch.empty((E,), dtype=torch.float32, device=dev),               # 7: alpha2
            torch.empty((cum_cap, H // 2), dtype=torch.uint8, device=dev),    # 8: a_fp4
            torch.empty((cum_sf, H // 16), dtype=torch.uint8, device=dev),    # 9: a_sf_swiz
            torch.empty((N_pairs,), dtype=torch.int32, device=dev),           # 10: pair_to_dst
            torch.empty((cum_cap,), dtype=torch.int32, device=dev),           # 11: dst_ex_pos
            torch.empty((cum_cap, 2 * I), dtype=torch.bfloat16, device=dev),  # 12: gu
            torch.empty((cum_cap, I // 2), dtype=torch.uint8, device=dev),    # 13: act_fp4
            torch.empty((cum_sf, I // 16), dtype=torch.uint8, device=dev),    # 14: act_sf_swiz
            torch.empty((cum_cap, H), dtype=torch.bfloat16, device=dev),      # 15: down
            torch.empty((1,), dtype=torch.float32, device=dev),               # 16: amax_buf
        )
    return (
        ws[0][:M], ws[1][:M], ws[2], ws[3][:N_pairs], ws[4], ws[5], ws[6], ws[7],
        ws[8][:cum_cap], ws[9][:cum_sf], ws[10][:N_pairs], ws[11][:cum_cap],
        ws[12][:cum_cap], ws[13][:cum_cap], ws[14][:cum_sf], ws[15][:cum_cap], ws[16],
    )


def _ensure_fi_swizzled_bank_scales(bank):
    """Lazily pre-interleave NVFP4 expert weight scales ONCE for FlashInfer SM121 group_gemm."""
    w13_sw = getattr(bank, "_fi_w13_sf_swiz", None)
    if w13_sw is not None:
        return w13_sw, bank._fi_w2_sf_swiz
    import flashinfer
    E = bank.E
    N1, sf_k1 = bank.w13_scale.shape[1], bank.w13_scale.shape[2]
    N2, sf_k2 = bank.w2_scale.shape[1], bank.w2_scale.shape[2]
    w13_sw = torch.stack(
        [flashinfer.nvfp4_block_scale_interleave(bank.w13_scale[e].view(torch.uint8)).view(N1, sf_k1) for e in range(E)],
        dim=0,
    ).contiguous()
    w2_sw = torch.stack(
        [flashinfer.nvfp4_block_scale_interleave(bank.w2_scale[e].view(torch.uint8)).view(N2, sf_k2) for e in range(E)],
        dim=0,
    ).contiguous()
    bank._fi_w13_sf_swiz = w13_sw
    bank._fi_w2_sf_swiz = w2_sw
    return w13_sw, w2_sw


def _get_mxfp8_pf_ws(dev: torch.device, M: int, N_pairs: int, E: int, H: int, I: int, MAX_TILES: int):
    key = (dev, E, H, I)
    ws = _MXFP8_PF_WS.get(key)
    if ws is None or ws[0].shape[0] < M or ws[2].shape[0] < N_pairs or ws[4].shape[0] < MAX_TILES:
        ws = _MXFP8_PF_WS[key] = (
            torch.empty((M, H), dtype=torch.uint8, device=dev),               # 0: x_q0
            torch.empty((M, H // 32), dtype=torch.uint8, device=dev),         # 1: x_sf0
            torch.empty((N_pairs, I), dtype=torch.uint8, device=dev),         # 2: act_q
            torch.empty((N_pairs, I // 32), dtype=torch.uint8, device=dev),   # 3: act_sf
            torch.empty((MAX_TILES,), dtype=torch.int32, device=dev),         # 4: tile_ex
            torch.empty((MAX_TILES,), dtype=torch.int32, device=dev),         # 5: tile_m0
            torch.empty((MAX_TILES,), dtype=torch.int32, device=dev),         # 6: tile_m1
            torch.empty((N_pairs, H), dtype=torch.bfloat16, device=dev),      # 7: down_bf16
            torch.empty((E,), dtype=torch.int32, device=dev),                 # 8: counts
            torch.empty((N_pairs,), dtype=torch.int32, device=dev),           # 9: pos_in_ex
            torch.empty((E,), dtype=torch.int32, device=dev),                 # 10: offs
            torch.empty((N_pairs,), dtype=torch.int32, device=dev),           # 11: tok_s
            torch.empty((N_pairs,), dtype=torch.int32, device=dev),           # 12: pair_to_dst
        )
    return (
        ws[0][:M], ws[1][:M], ws[2][:N_pairs], ws[3][:N_pairs],
        ws[4][:MAX_TILES], ws[5][:MAX_TILES], ws[6][:MAX_TILES],
        ws[7][:N_pairs], ws[8], ws[9][:N_pairs], ws[10], ws[11][:N_pairs], ws[12][:N_pairs],
    )


def nvfp4_moe_sm121_decode(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
    ex_cnt: torch.Tensor, ex_tok: torch.Tensor, ex_ms: torch.Tensor,
    act_buf: torch.Tensor, down_buf: torch.Tensor,
    gate_cap: float, up_cap: float,
) -> torch.Tensor:
    """Graph-safe, row-invariant SM121a hardware NVFP4 MoE for M <= 64 (M=1 == M=2..64 bitwise)."""
    from tools.k_nvfp4_moe import _load_sm121a_ext

    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    ext4 = _load_sm121a_ext()
    mma = _load_sm121_mma_ext()

    xc = x.contiguous()
    idx32 = top_k_index.contiguous() if top_k_index.dtype == torch.int32 else top_k_index.to(torch.int32).contiguous()
    tw32 = top_k_weights.contiguous() if top_k_weights.dtype == torch.float32 else top_k_weights.to(torch.float32).contiguous()

    x_q, x_sf, x_rs, act_q, act_sf, act_rs, active_ex, active_n, down_bf16, big_ex, big_n = _get_nvfp4_dec_ws(
        x.device, M, M * K_top, bank.E, H, I
    )
    mma.quant_nvfp4_rows(xc, x_q, x_sf, x_rs)
    ext4.build_expert_map_cuda(idx32, ex_cnt, ex_tok, ex_ms, bank.E, K_top, ex_tok.size(1))
    out = torch.empty((M, H), dtype=x.dtype, device=x.device)
    did_fast = mma.nvfp4_moe_decode_body(
        x_q, x_sf, x_rs, ex_cnt, ex_tok, ex_ms, active_ex, active_n, big_ex, big_n,
        bank.w13, bank.w13_scale, bank.w13_scale_2,
        bank.w2, bank.w2_scale, bank.w2_scale_2,
        act_buf[:M * K_top], act_q, act_sf, act_rs, down_buf[:M * K_top], down_bf16,
        idx32, tw32, out,
        float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
    )
    if not did_fast:
        ext4.moe_weighted_reduce_cuda(down_buf, idx32, tw32, out, bank.E)
    return out


def nvfp4_moe_sm121_prefill(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
    gate_cap: float, up_cap: float,
) -> torch.Tensor:
    """SM121a NVFP4 MoE prefill (M > 64) powered by FlashInfer CUTLASS TMA group_gemm_nvfp4_nt_groupwise."""
    import flashinfer

    E = bank.E
    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    N_pairs = M * K_top
    dev = x.device

    mma = _load_sm121_mma_ext()
    xc = x.contiguous()
    idx32 = top_k_index.contiguous() if top_k_index.dtype == torch.int32 else top_k_index.to(torch.int32).contiguous()
    tw32 = top_k_weights.contiguous() if top_k_weights.dtype == torch.float32 else top_k_weights.to(torch.float32).contiguous()

    w13_sw, w2_sw = _ensure_fi_swizzled_bank_scales(bank)
    (x_q0, x_sf0, counts, pos_in_ex, m_indptr, sf_m_offset, alpha13, alpha2,
     a_fp4, a_sf_swiz, pair_to_dst, dst_ex_pos, gu, act_fp4, act_sf_swiz, down, amax_buf) = _get_fi_nvfp4_pf_ws(
        dev, M, N_pairs, E, H, I
    )

    act_bound = (float(gate_cap) * float(up_cap)) if (gate_cap > 0 and up_cap > 0) else 100.0
    gs_act = (448.0 * 6.0) / max(act_bound, 1.0)

    mma.fi_nvfp4_prep(
        xc, idx32, amax_buf, gs_act, bank.w13_scale_2, bank.w2_scale_2,
        x_q0, x_sf0, counts, pos_in_ex, m_indptr, sf_m_offset,
        alpha13, alpha2, a_fp4, a_sf_swiz, pair_to_dst, dst_ex_pos, E,
    )

    tn = 128 if M >= 2048 else 64
    flashinfer.gemm.group_gemm_nvfp4_nt_groupwise(
        a_fp4, bank.w13, a_sf_swiz, w13_sw, m_indptr,
        alpha=alpha13, tile_m=128, tile_n=tn, tile_k=256, swap_ab=False, out=gu, out_dtype=torch.bfloat16,
    )

    mma.fi_swiglu_quant_nvfp4(
        gu, m_indptr, sf_m_offset, dst_ex_pos, act_fp4, act_sf_swiz,
        E, gs_act, float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
    )

    flashinfer.gemm.group_gemm_nvfp4_nt_groupwise(
        act_fp4, bank.w2, act_sf_swiz, w2_sw, m_indptr,
        alpha=alpha2, tile_m=128, tile_n=tn, tile_k=128, swap_ab=False, out=down, out_dtype=torch.bfloat16,
    )

    return mma.fi_gather_reduce_bf16(down, pair_to_dst, tw32.reshape(-1), M, K_top)


def mxfp8_moe_sm121_decode(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
    ex_cnt: torch.Tensor, ex_tok: torch.Tensor, ex_ms: torch.Tensor,
    act_buf: torch.Tensor, down_buf: torch.Tensor,
    gate_cap: float, up_cap: float,
) -> torch.Tensor:
    """Graph-safe, row-invariant SM121a hardware MXFP8 MoE for M <= 64 (M=1 == M=2..64 bitwise)."""
    from tools.k_nvfp4_moe import _load_sm121a_ext

    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    ext4 = _load_sm121a_ext()
    mma = _load_sm121_mma_ext()

    xc = x.contiguous()
    idx32 = top_k_index.contiguous() if top_k_index.dtype == torch.int32 else top_k_index.to(torch.int32).contiguous()
    tw32 = top_k_weights.contiguous() if top_k_weights.dtype == torch.float32 else top_k_weights.to(torch.float32).contiguous()

    x_q, x_sf, act_q, act_sf, active_ex, active_n, down_bf16, big_ex, big_n = _get_mxfp8_dec_ws(
        x.device, M, M * K_top, bank.E, H, I
    )
    mma.quant_mxfp8_rows(xc, x_q, x_sf)
    ext4.build_expert_map_cuda(idx32, ex_cnt, ex_tok, ex_ms, bank.E, K_top, ex_tok.size(1))
    out = torch.empty((M, H), dtype=x.dtype, device=x.device)
    did_fast = mma.mxfp8_moe_decode_body(
        x_q, x_sf, ex_cnt, ex_tok, ex_ms, active_ex, active_n, big_ex, big_n,
        bank.w13, bank.w13_scale, bank.w2, bank.w2_scale,
        act_buf[:M * K_top], act_q, act_sf, down_buf[:M * K_top], down_bf16,
        idx32, tw32, out,
        float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
    )
    if not did_fast:
        ext4.moe_weighted_reduce_cuda(down_buf, idx32, tw32, out, bank.E)
    return out


def mxfp8_moe_sm121_prefill(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
    gate_cap: float, up_cap: float,
) -> torch.Tensor:
    """SM121a hardware MXFP8 MoE prefill (M > 64): sort-free, 2 CTAs/SM, 3-stage cp.async, fused SMEM SwiGLU->MXFP8."""
    E = bank.E
    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    dev = x.device
    BM = 64
    N_pairs = M * K_top
    MAX_TILES = N_pairs // BM + E + 4

    mma = _load_sm121_mma_ext()
    xc = x.contiguous()
    idx32 = top_k_index.contiguous() if top_k_index.dtype == torch.int32 else top_k_index.to(torch.int32).contiguous()
    tw32 = top_k_weights.contiguous() if top_k_weights.dtype == torch.float32 else top_k_weights.to(torch.float32).contiguous()

    (x_q0, x_sf0, act_q, act_sf, tile_ex, tile_m0, tile_m1, down_bf16,
     counts, pos_in_ex, offs, tok_s, pair_to_dst) = _get_mxfp8_pf_ws(dev, M, N_pairs, E, H, I, MAX_TILES)

    mma.mx_prefill_prep(
        xc, idx32, x_q0, x_sf0, counts, pos_in_ex, offs,
        tile_ex, tile_m0, tile_m1, tok_s, pair_to_dst, E, BM,
    )
    mma.mxfp8_moe_prefill_body(
        x_q0, x_sf0, tok_s,
        tile_ex, tile_m0, tile_m1,
        bank.w13, bank.w13_scale, bank.w2, bank.w2_scale,
        act_q, act_sf, down_bf16,
        float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
    )
    return mma.fi_gather_reduce_bf16(down_bf16, pair_to_dst, tw32.reshape(-1), M, K_top)


def bf16_linear_mma_rows_cuda(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False, softcap: float = 0.0
) -> torch.Tensor:
    """Row-invariant SM121a BF16 Tensor Core linear (`M <= 64`, `K % 64 == 0`, `M=1 == M=2..64` bitwise)."""
    M, N = x.shape[0], w.shape[0]
    dt = torch.float32 if f32 else x.dtype
    y = torch.empty((M, N), dtype=dt, device=x.device) if out is None else out
    if M == 0 or N == 0:
        return y
    return _load_sm121_mma_ext().bf16_linear_mma_rows(
        x, w, y, _get_bf16_sk_ws(x.device), bool(f32), float(softcap)
    )


def fp8_linear_mma_rows_cuda(
    x: torch.Tensor, w_u8: torch.Tensor, scale_w: torch.Tensor,
    out: torch.Tensor | None = None, f32: bool = False, softcap: float = 0.0,
) -> torch.Tensor:
    """Row-invariant SM121a W8A16 per-channel FP8 E4M3 Tensor Core linear (`M <= 64`, `K % 64 == 0`)."""
    M, N = x.shape[0], w_u8.shape[0]
    dt = torch.float32 if f32 else x.dtype
    y = torch.empty((M, N), dtype=dt, device=x.device) if out is None else out
    if M == 0 or N == 0:
        return y
    return _load_sm121_mma_ext().fp8_linear_mma_rows(
        x, w_u8, scale_w, y, bool(f32), float(softcap)
    )


def bf16_linear_splitk_multi_cuda(
    x0: torch.Tensor, w0: torch.Tensor,
    x1: torch.Tensor, w1: torch.Tensor,
    x2: torch.Tensor | None = None, w2: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-wave batched B=2 or B=3 split-K BF16 Tensor Core linear (`M <= 64, N <= 64, K % 64 == 0`)."""
    return _load_sm121_mma_ext().bf16_linear_splitk_multi(
        x0, w0, x1, w1, x2, w2, _get_bf16_sk_ws(x0.device)
    )


def fused_lat_msg_mix_rms_rows_cuda(
    h: torch.Tensor, msg: torch.Tensor, lh: torch.Tensor, lm: torch.Tensor,
    inv_h: torch.Tensor, inv_m: torch.Tensor, fg_w: torch.Tensor,
    norm_w: torch.Tensor | None = None, eps: float = 1e-6, out_bf16: bool = True,
) -> torch.Tensor:
    """Decode/verify (`M <= 64`) fused `lat=lh*ih+lm*im`, `lat@fg_w^T`, tanh mix + deterministic RMSNorm."""
    return _load_sm121_mma_ext().fused_lat_msg_mix_rms_rows(
        h, msg, None, None, lh, lm, inv_h, inv_m, None, None,
        fg_w, None, None, norm_w, None, None, _get_msg_psq_ws(h.device), float(eps), bool(out_bf16)
    )[0]


def fused_lat_msg_mix_rms_rows_qkv_cuda(
    h: torch.Tensor, q_msg: torch.Tensor, k_msg: torch.Tensor, v_msg: torch.Tensor,
    lh_qkv: torch.Tensor, lm_qkv: torch.Tensor,
    inv_h: torch.Tensor, iq: torch.Tensor, ik: torch.Tensor, iv: torch.Tensor,
    fg0: torch.Tensor, fg1: torch.Tensor, fg2: torch.Tensor,
    norm_w: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
    eps: float = 1e-6, out_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode/verify (`M <= 64`) packed 3-gate QKV fused `lat@fg_w^T` + tanh mix + deterministic RMSNorm."""
    res = _load_sm121_mma_ext().fused_lat_msg_mix_rms_rows(
        h, q_msg, k_msg, v_msg, lh_qkv, lm_qkv, inv_h, iq, ik, iv,
        fg0, fg1, fg2, norm_w[0], norm_w[1], norm_w[2], _get_msg_psq_ws(h.device), float(eps), bool(out_bf16)
    )
    return res[0], res[1], res[2]


def qk_clip_log_pair_cuda(
    q_in: torch.Tensor, q_scale: torch.Tensor,
    r_in: torch.Tensor, r_scale: torch.Tensor,
    pos: torch.Tensor | None,
    q_thr: float, r_thr: float, log_alpha: float = 0.0, log_n_floor: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch fused Q (`D=128`) + Rel (`d_rel=16`) scale + L2Clip + optional global log_scale."""
    return _load_sm121_mma_ext().qk_clip_log_pair(
        q_in, q_scale, r_in, r_scale, pos, float(q_thr), float(r_thr), float(log_alpha), int(log_n_floor)
    )


def commit_sconv1_cuda(sec: torch.Tensor, sc: torch.Tensor, cols: torch.Tensor) -> None:
    """Zero-malloc fused short-conv state commit (`sec <- cat([sec, sc])[cols]`)."""
    _load_sm121_mma_ext().commit_sconv1(sec, sc, cols)


def commit_attn_visit_cuda(
    ks: torch.Tensor, ksc: torch.Tensor,
    vs: torch.Tensor, vsc: torch.Tensor,
    as_: torch.Tensor, asc: torch.Tensor,
    cols: torch.Tensor,
    k_ring: torch.Tensor | None = None, bk: torch.Tensor | None = None,
    v_ring: torch.Tensor | None = None, bv: torch.Tensor | None = None,
    idx: torch.Tensor | None = None, dst: torch.Tensor | None = None,
) -> None:
    """Zero-malloc fused attention-visit commit (3 short-conv states + optional SWA K/V ring copy)."""
    _load_sm121_mma_ext().commit_attn_visit(
        ks, ksc, vs, vsc, as_, asc, cols, k_ring, bk, v_ring, bv, idx, dst
    )


def inv_rms_rows_cuda(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fast vectorized `[M, H] -> [M, 1]` bf16 `rsqrt(mean(x^2) + eps)`."""
    return _load_sm121_mma_ext().inv_rms_rows(x, float(eps))


def inv_rms_pair_cuda(h: torch.Tensor, msg: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused vectorized `[M, H], [M, H] -> ([M, 1], [M, 1])` bf16 `inv_rms` pair."""
    return _load_sm121_mma_ext().inv_rms_pair(h, msg, float(eps))


def inv_rms_quad_cuda(
    h: torch.Tensor, qm: torch.Tensor, km: torch.Tensor, vm: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-pass `inv_rms` for `(h, q_msg, k_msg, v_msg)` (reads `h` ONCE instead of 3x)."""
    return _load_sm121_mma_ext().inv_rms_quad(h, qm, km, vm, float(eps))


def fused_lat_msg_mix_rms_cuda(
    h: torch.Tensor, msg: torch.Tensor, lat: torch.Tensor, fg_w: torch.Tensor,
    norm_w: torch.Tensor | None = None, eps: float = 1e-6, out_bf16: bool = True,
) -> torch.Tensor:
    """Fused BF16 Tensor-Core `lat @ fg_w^T + (1-tanh(f))*h + tanh(g)*msg` + optional RMSNorm (ZERO `fg` DRAM)."""
    return _load_sm121_mma_ext().fused_lat_msg_mix_rms_mma(h, msg, lat, fg_w, norm_w, float(eps), bool(out_bf16))


def msg_mix_rms_fast_cuda(
    h: torch.Tensor, msg: torch.Tensor, fg: torch.Tensor,
    norm_w: torch.Tensor | None = None, eps: float = 1e-6, out_bf16: bool = True,
) -> torch.Tensor:
    """Vectorized 8-element zero-copy `(1 - tanh(f)) * h + tanh(g) * msg` + optional RMSNorm."""
    return _load_sm121_mma_ext().msg_mix_rms_vec8(h, msg, fg, norm_w, float(eps), bool(out_bf16))


def rel_sink_attn_chunk_sm121_cuda(
    qh: torch.Tensor, k_vis: torch.Tensor, v_vis: torch.Tensor,
    rel_h: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor,
    q_pos: torch.Tensor, kv_start: int = 0, window: int = 0, rel_extent: int = 1024,
    o_pre: torch.Tensor | None = None, lse_pre: torch.Tensor | None = None,
    gate: torch.Tensor | None = None, amax_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM121a fused on-the-fly RelPosBias + Dynamic Sink FlashAttention2 (ldmatrix, optional prefix merge, gate_mul & amax)."""
    scale_l2 = (128.0 ** -0.5) * 1.4426950408889634
    return _load_sm121_mma_ext().rel_sink_attn_chunk_sm121(
        qh, k_vis, v_vis, rel_h, rel_proj, sinks, q_pos,
        int(kv_start), int(window), int(rel_extent), float(scale_l2),
        o_pre, lse_pre, gate, amax_out,
    )


def sconv_static_kv_norm_chunk_cuda(
    xk: torch.Tensor, xv: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    ks_sec: torch.Tensor, vs_sec: torch.Tensor,
    k_ring: torch.Tensor, v_ring: torch.Tensor,
    L: int, W: int, inv_scale: float, qk_clip: float, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused strided SWA K+V sconv_static + L2-clip(K) + RMSNorm(V) + k_vis/v_vis build + ring & state update."""
    return _load_sm121_mma_ext().sconv_static_kv_norm_chunk(
        xk, xv, wk, wv, ks_sec, vs_sec, k_ring, v_ring,
        int(L), int(W), float(inv_scale), float(qk_clip), float(eps),
    )


def sconv_dynamic_kv_norm_chunk_cuda(
    xk: torch.Tensor, dk: torch.Tensor, xv: torch.Tensor, dv: torch.Tensor,
    sk: torch.Tensor, sv: torch.Tensor,
    ks_sec: torch.Tensor, vs_sec: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    L: int, inv_scale: float, qk_clip: float, eps: float,
) -> None:
    """Fused strided Global K+V sconv_dynamic + L2-clip(K) + RMSNorm(V) + direct KV cache write & state update."""
    _load_sm121_mma_ext().sconv_dynamic_kv_norm_chunk(
        xk, dk, xv, dv, sk, sv, ks_sec, vs_sec, k_cache, v_cache,
        int(L), float(inv_scale), float(qk_clip), float(eps),
    )


def sconv_static_chunk_vec8_cuda(
    x: torch.Tensor, state: torch.Tensor, w: torch.Tensor, inv_scale: float,
) -> torch.Tensor:
    """Fast vectorized uint4 4-tap static sconv for chunk prefill (8 rows/CTA register lag reuse + state update)."""
    return _load_sm121_mma_ext().sconv_static_chunk_vec8(x, state, w, float(inv_scale))


def sconv_static_chunk_vec8_add_cuda(
    x: torch.Tensor, state: torch.Tensor, w: torch.Tensor, inv_scale: float,
    carry: torch.Tensor | None = None, out_bf16: bool = True,
) -> torch.Tensor:
    """Fused 4-tap static sconv + residual add (eliminates separate residual_add_cuda pass on chunk prefill)."""
    return _load_sm121_mma_ext().sconv_static_chunk_vec8_add(x, state, w, float(inv_scale), carry, bool(out_bf16))


def pass_reset_messages_chunk_cuda(
    prev_vals: torch.Tensor, weights: torch.Tensor, L_loop: int,
) -> torch.Tensor:
    """Fused pass_reset projection directly into slot-major `[L_loop, 4, M, H]` BF16 (0 FP32 intermediate)."""
    return _load_sm121_mma_ext().pass_reset_messages_chunk(prev_vals, weights, int(L_loop))


_NVFP4_SCALE_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def nvfp4_amax_buf_cuda(dev: torch.device) -> torch.Tensor:
    """Return reusable 1-element float32 amax buffer for fused epilogue max-abs accumulation."""
    ws = _NVFP4_SCALE_WS.get(dev)
    if ws is None:
        ws = _NVFP4_SCALE_WS[dev] = (
            torch.empty((1,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.float32, device=dev),
        )
    return ws[0]


def nvfp4_scales_from_amax_buf_cuda(amax_buf: torch.Tensor, inv_gs_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert precomputed GPU `amax_buf[0]` -> `(gs_a [1], alpha [1])` with ZERO tensor scan!"""
    dev = amax_buf.device
    ws = _NVFP4_SCALE_WS.get(dev)
    if ws is None:
        ws = _NVFP4_SCALE_WS[dev] = (
            torch.empty((1,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.float32, device=dev),
        )
    _, gs_a, alpha = ws
    _load_sm121_mma_ext().nvfp4_scales_from_amax_buf(amax_buf, inv_gs_b, gs_a, alpha)
    return gs_a, alpha


def nvfp4_scales_from_bf16_cuda(x: torch.Tensor, inv_gs_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-alloc GPU max-abs -> `(gs_a [1], alpha [1])` for `flashinfer.mm_fp4` (eliminates PyTorch .abs().amax())."""
    dev = x.device
    ws = _NVFP4_SCALE_WS.get(dev)
    if ws is None:
        ws = _NVFP4_SCALE_WS[dev] = (
            torch.empty((1,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.float32, device=dev),
            torch.empty((1,), dtype=torch.float32, device=dev),
        )
    amax_buf, gs_a, alpha = ws
    _load_sm121_mma_ext().nvfp4_scales_from_bf16(x, inv_gs_b, amax_buf, gs_a, alpha)
    return gs_a, alpha


def quant_fp8_rows_cuda(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch fused per-row FP8 E4M3 quantization returning `(x_fp8 [M, K], sx [M, 1])`."""
    return _load_sm121_mma_ext().quant_fp8_rows(x)


def quant_nvfp4_rows_cuda(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch fused per-row NVFP4 quantization returning `(q [M, K/2], sf [M, K/16], rs [M])`."""
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    q = torch.empty((M, K // 2), dtype=torch.uint8, device=xc.device)
    sf = torch.empty((M, K // 16), dtype=torch.uint8, device=xc.device)
    rs = torch.empty((M,), dtype=torch.float32, device=xc.device)
    if M > 0:
        _load_sm121_mma_ext().quant_nvfp4_rows(xc, q, sf, rs)
    return q, sf, rs


def fp8_mma_linear_rows_cuda(
    x: torch.Tensor, w_u8: torch.Tensor, scale_w: torch.Tensor,
    out: torch.Tensor | None = None, f32: bool = False, softcap: float = 0.0,
) -> torch.Tensor:
    """Native SM121a FP8xFP8 MMA row-invariant linear (`M <= 64`, `K % 64 == 0`, 0 weight dequant)."""
    M, N = int(x.shape[0]), int(w_u8.shape[0])
    dt = torch.float32 if f32 else torch.bfloat16
    y = torch.empty((M, N), dtype=dt, device=x.device) if out is None else out
    if M == 0 or N == 0:
        return y
    return _load_sm121_mma_ext().fp8_mma_linear_rows(x, w_u8, scale_w, y, bool(f32), float(softcap))


def nvfp4_linear_mma_rows_cuda(
    x: torch.Tensor, w_q: torch.Tensor, w_sf: torch.Tensor, w_rs: torch.Tensor,
    out: torch.Tensor | None = None, f32: bool = False, softcap: float = 0.0,
) -> torch.Tensor:
    """Native SM121a NVFP4xNVFP4 MMA row-invariant linear (`M <= 64`, `K % 128 == 0`, per-channel scale)."""
    M, N = int(x.shape[0]), int(w_q.shape[0])
    dt = torch.float32 if f32 else torch.bfloat16
    y = torch.empty((M, N), dtype=dt, device=x.device) if out is None else out
    if M == 0 or N == 0:
        return y
    return _load_sm121_mma_ext().nvfp4_linear_mma_rows(x, w_q, w_sf, w_rs, y, bool(f32), float(softcap))


def inkling2_route_post_topk8_cuda(
    logits: torch.Tensor, bias: torch.Tensor, routed_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch fused sigmoid + bias + topk(8) + gather + renorm for E=128 MoE router."""
    res = _load_sm121_mma_ext().inkling2_route_post_topk8(logits, bias, float(routed_scale))
    return res[0], res[1]


def dflash2_walk_sampled_cuda(
    ids: torch.Tensor, sc: torch.Tensor, u: torch.Tensor,
    out4: torch.Tensor, q_probs: torch.Tensor, inv_t: float,
) -> None:
    """1-launch warp-level DFlash2 selector walk (`inv_t > 0`: sampled q-aware; `<= 0`: greedy)."""
    _load_sm121_mma_ext().dflash2_walk_sampled(ids, sc, u, out4, q_probs, float(inv_t))


def dflash2_tree_walk_cuda(
    ids: torch.Tensor, sc: torch.Tensor, u: torch.Tensor,
    edge_par: torch.Tensor, edge_slot: torch.Tensor,
    out_tok: torch.Tensor, out_q: torch.Tensor, out_valid_q: torch.Tensor, inv_t: float,
    noise_keys: torch.Tensor | None = None, S_policy: int = 0,
) -> None:
    """1-launch warp-level DFlash2 tree walker (`E <= 16`): greedy, unseeded q-aware, or seeded coupled Philox."""
    _load_sm121_mma_ext().dflash2_tree_walk(
        ids, sc, u, edge_par, edge_slot, noise_keys, out_tok, out_q, out_valid_q, float(inv_t), int(S_policy)
    )


def rel_logits_rows_tc_cuda(rh: torch.Tensor, rp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Tensor-Core row-invariant `[M, Hq, 16] @ [Hq, 16, E] -> [M, Hq, E]` bf16 (`M <= 64`)."""
    M, Hq, _ = rh.shape
    E = int(rp.shape[-1])
    y = torch.empty((M, Hq, E), dtype=torch.bfloat16, device=rh.device) if out is None else out
    if M == 0:
        return y
    return _load_sm121_mma_ext().rel_logits_rows_tc(rh, rp, y)


def sconv_static_multi_cuda(
    x: torch.Tensor, w: torch.Tensor,
    sec_ptrs: torch.Tensor, sc_ptrs: torch.Tensor, csrc_ptrs: torch.Tensor,
    lane_of_row: torch.Tensor, local_row: torch.Tensor, row_base: torch.Tensor, lane_m: torch.Tensor,
    inv_scale: float, write_flag: bool = False,
) -> torch.Tensor:
    """1-launch multi-lane static short conv (taps=4, S=3)."""
    return _load_sm121_mma_ext().sconv_static_multi(
        x, w, sec_ptrs, sc_ptrs, csrc_ptrs, lane_of_row, local_row, row_base, lane_m,
        float(inv_scale), bool(write_flag),
    )


def sconv_static_multi_kv_norm_cuda(
    xk: torch.Tensor, xv: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    ks_sec_ptrs: torch.Tensor, ks_sc_ptrs: torch.Tensor,
    vs_sec_ptrs: torch.Tensor, vs_sc_ptrs: torch.Tensor,
    kr_ptrs: torch.Tensor, vr_ptrs: torch.Tensor,
    bk_ptrs: torch.Tensor, bv_ptrs: torch.Tensor,
    csrc_ptrs: torch.Tensor, slot_ptrs: torch.Tensor,
    lane_of_row: torch.Tensor, local_row: torch.Tensor, row_base: torch.Tensor, lane_m: torch.Tensor,
    Hk: int, W: int, bk_rows: int, inv_scale: float, qk_clip: float, eps: float, write_flag: bool = False,
) -> None:
    """1-launch fused multi-lane SWA K+V sconv_static + L2-clip/RMSNorm + write bk/bv (and shift/ring on write)."""
    _load_sm121_mma_ext().sconv_static_multi_kv_norm(
        xk, xv, wk, wv,
        ks_sec_ptrs, ks_sc_ptrs, vs_sec_ptrs, vs_sc_ptrs,
        kr_ptrs, vr_ptrs, bk_ptrs, bv_ptrs, csrc_ptrs, slot_ptrs,
        lane_of_row, local_row, row_base, lane_m,
        int(Hk), int(W), int(bk_rows), float(inv_scale), float(qk_clip), float(eps), bool(write_flag),
    )


def sconv_dynamic_multi_kv_norm_cuda(
    xk: torch.Tensor, dk: torch.Tensor, xv: torch.Tensor, dv: torch.Tensor,
    sk: torch.Tensor, sv: torch.Tensor,
    ks_sec_ptrs: torch.Tensor, ks_sc_ptrs: torch.Tensor,
    vs_sec_ptrs: torch.Tensor, vs_sc_ptrs: torch.Tensor,
    kc_ptrs: torch.Tensor, vc_ptrs: torch.Tensor,
    csrc_ptrs: torch.Tensor, slot_ptrs: torch.Tensor,
    lane_of_row: torch.Tensor, local_row: torch.Tensor, row_base: torch.Tensor, lane_m: torch.Tensor,
    Hk: int, k_stride_h: int, inv_scale: float, qk_clip: float, eps: float, write_flag: bool = False,
    k_stride_h_ptrs: torch.Tensor | None = None,
) -> None:
    """1-launch fused multi-lane Global K+V sconv_dynamic + L2-clip/RMSNorm + scatter into KV cache."""
    _load_sm121_mma_ext().sconv_dynamic_multi_kv_norm(
        xk, dk, xv, dv, sk, sv,
        ks_sec_ptrs, ks_sc_ptrs, vs_sec_ptrs, vs_sc_ptrs,
        kc_ptrs, vc_ptrs, csrc_ptrs, slot_ptrs,
        lane_of_row, local_row, row_base, lane_m,
        int(Hk), int(k_stride_h), k_stride_h_ptrs, float(inv_scale), float(qk_clip), float(eps), bool(write_flag),
    )


def rel_sink_attn_rows_multi_sm121_cuda(
    qh: torch.Tensor,
    kc_ptrs: torch.Tensor, vc_ptrs: torch.Tensor,
    kb_ptrs: torch.Tensor, vb_ptrs: torch.Tensor,
    rel_lg: torch.Tensor, sinks: torch.Tensor,
    pos_ptrs: torch.Tensor, ctl_ptrs: torch.Tensor, anc_ptrs: torch.Tensor,
    m_offs: torch.Tensor,
    pm: torch.Tensor, pl: torch.Tensor, pacc: torch.Tensor, out: torch.Tensor,
    B: int, max_m_lane: int, Hk: int,
    s_kch: int, s_kcr: int, s_vch: int, s_vcr: int,
    s_kbh: int, s_kbr: int, s_vbh: int, s_vbr: int,
    s_ctl: int, s_anc: int, na: int,
    window: int, has_blk: bool, rel_extent: int,
    split_kv: int, ns: int, scale_l2: float,
    s_kch_ptrs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-spill native SM121a CUDA multi-lane GQA decode/verify attention (D=128, REP=3/16, M=1==M=K)."""
    return _load_sm121_mma_ext().rel_sink_attn_rows_multi_sm121(
        qh, kc_ptrs, vc_ptrs, kb_ptrs, vb_ptrs, rel_lg, sinks,
        pos_ptrs, ctl_ptrs, anc_ptrs, m_offs, pm, pl, pacc, out,
        int(B), int(max_m_lane), int(Hk),
        int(s_kch), int(s_kcr), int(s_vch), int(s_vcr),
        int(s_kbh), int(s_kbr), int(s_vbh), int(s_vbr),
        int(s_ctl), int(s_anc), int(na),
        int(window), bool(has_blk), int(rel_extent),
        int(split_kv), int(ns), float(scale_l2), s_kch_ptrs,
    )


def commit_inkling2_all_cuda(
    ks_ptrs: torch.Tensor, ksc_ptrs: torch.Tensor,
    vs_ptrs: torch.Tensor, vsc_ptrs: torch.Tensor,
    as_ptrs: torch.Tensor, asc_ptrs: torch.Tensor,
    ms_ptrs: torch.Tensor, msc_ptrs: torch.Tensor,
    kr_ptrs: torch.Tensor, bk_ptrs: torch.Tensor,
    vr_ptrs: torch.Tensor, bv_ptrs: torch.Tensor,
    gk_ptrs: torch.Tensor, gv_ptrs: torch.Tensor, g_strides_h: torch.Tensor,
    cols: torch.Tensor, idx: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
    S: int, Ck: int, H: int, Hk: int, W: int, bk_rows: int, D: int,
    n_keep: int, moved: bool,
) -> None:
    """1-launch fused commit of ALL 48 Inkling-2 visits (sconv states + 40 SWA rings + optional 8 global KV moves)."""
    _load_sm121_mma_ext().commit_inkling2_all(
        ks_ptrs, ksc_ptrs, vs_ptrs, vsc_ptrs, as_ptrs, asc_ptrs, ms_ptrs, msc_ptrs,
        kr_ptrs, bk_ptrs, vr_ptrs, bv_ptrs, gk_ptrs, gv_ptrs, g_strides_h,
        cols, idx, src, dst,
        int(S), int(Ck), int(H), int(Hk), int(W), int(bk_rows), int(D),
        int(n_keep), bool(moved),
    )


__all__ = [
    "bf16_linear_mma_rows_cuda",
    "bf16_linear_splitk_multi_cuda",
    "commit_attn_visit_cuda",
    "commit_inkling2_all_cuda",
    "commit_sconv1_cuda",
    "dflash2_tree_walk_cuda",
    "dflash2_walk_sampled_cuda",
    "fp8_linear_mma_rows_cuda",
    "fp8_mma_linear_rows_cuda",
    "fused_lat_msg_mix_rms_cuda",
    "fused_lat_msg_mix_rms_rows_cuda",
    "fused_lat_msg_mix_rms_rows_qkv_cuda",
    "inkling2_route_post_topk8_cuda",
    "inv_rms_pair_cuda",
    "inv_rms_quad_cuda",
    "inv_rms_rows_cuda",
    "is_sm12x_cuda",
    "msg_mix_rms_fast_cuda",
    "mxfp8_moe_sm121_decode",
    "mxfp8_moe_sm121_prefill",
    "nvfp4_amax_buf_cuda",
    "nvfp4_linear_mma_rows_cuda",
    "nvfp4_moe_sm121_decode",
    "nvfp4_moe_sm121_prefill",
    "nvfp4_scales_from_amax_buf_cuda",
    "nvfp4_scales_from_bf16_cuda",
    "pass_reset_messages_chunk_cuda",
    "qk_clip_log_pair_cuda",
    "quant_fp8_rows_cuda",
    "quant_nvfp4_rows_cuda",
    "rel_logits_rows_tc_cuda",
    "rel_sink_attn_chunk_sm121_cuda",
    "rel_sink_attn_rows_multi_sm121_cuda",
    "sconv_dynamic_kv_norm_chunk_cuda",
    "sconv_dynamic_multi_kv_norm_cuda",
    "sconv_static_chunk_vec8_add_cuda",
    "sconv_static_chunk_vec8_cuda",
    "sconv_static_kv_norm_chunk_cuda",
    "sconv_static_multi_cuda",
    "sconv_static_multi_kv_norm_cuda",
]
