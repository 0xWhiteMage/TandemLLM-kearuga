"""SM121a CUDA kernel bindings and workspace management for `minicpm5_moe`."""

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
def _load_ext():
    from engine import native_build as nb
    from tools import gpu as _gpu

    for _d in (
        os.path.dirname(os.path.realpath(sys.executable)),
        os.path.dirname(sys.executable),
        "/usr/local/cuda/bin",
    ):
        if _d and _d not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(_d):
            os.environ["PATH"] = f"{_d}{os.pathsep}{os.environ.get('PATH', '')}"
    src = nb.source(__file__, "minicpm5_sm121.cu")
    return nb.load(
        name=f"tandem_minicpm5_sm121_{nb.tag(src)}",
        cpp_sources="",
        cuda_sources=src,
        extra_cuda_cflags=["-O3", "--use_fast_math", *_gpu.arch_flags("nvfp4_skinny")],
        verbose=False,
    )


# ------------------------------------------------------------------ Reusable static workspaces (zero alloc in graphs!)
_FP8_QUANT_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_NV4_QUANT_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROUTE_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_MOE_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_DSPARK_CS_WS: dict[torch.device, dict[str, torch.Tensor]] = {}
_DSPARK_CS_BATCH_WS: dict[tuple[torch.device, int], dict[str, torch.Tensor]] = {}
_DSPARK_ATTN_WS: dict[tuple, dict[str, torch.Tensor]] = {}
_FP8_PF_ATTN_WS: dict[torch.device, dict[str, torch.Tensor]] = {}
_M_OFFS_1: dict[tuple[torch.device, int], torch.Tensor] = {}
# Last `add_rms_cuda` output & its fused pre-quantized FP8/NVFP4 views per device (zero-launch reuse).
_LAST_NORM: dict[torch.device, tuple[torch.Tensor, int, int, int, tuple | None, tuple | None]] = {}


def _norm_dev(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def get_m_offs_1(dev: torch.device, M: int) -> torch.Tensor:
    dev = _norm_dev(dev)
    key = (dev, int(M))
    t = _M_OFFS_1.get(key)
    if t is None:
        t = _M_OFFS_1[key] = torch.tensor([int(M)], dtype=torch.int32, device=dev)
    return t


def prewarm_workspaces(dev: torch.device, E: int = 161, K_top: int = 17, H: int = 2048, I: int = 512) -> None:
    """Pre-allocate all static SM121a workspaces so CUDA graph captures perform zero allocations."""
    dev = _norm_dev(dev)
    _load_ext()
    get_fp8_ws(dev, 64, H, slot=0)
    get_fp8_ws(dev, 64, I, slot=1)
    get_fp8_ws(dev, 64, 4096, slot=1)
    get_fp8_ws(dev, 64, 8192, slot=1)
    get_nv4_ws(dev, 64, H)
    get_nv4_ws(dev, 64, 4096)
    get_nv4_ws(dev, 64, 6144)
    get_route_ws(dev, 64, 160, K_top)
    get_moe_dec_ws(dev, 64, K_top, E, H, I)
    for m in range(1, 65):
        get_m_offs_1(dev, m)


def set_last_norm(n_out: torch.Tensor, fp8: tuple | None, nv4: tuple | None) -> None:
    _LAST_NORM[n_out.device] = (n_out, int(n_out.data_ptr()), int(n_out.shape[0]), int(n_out.shape[-1]), fp8, nv4)


def get_cached_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    entry = _LAST_NORM.get(x.device)
    if (
        entry is not None
        and entry[4] is not None
        and x.is_contiguous()
        and int(x.data_ptr()) == entry[1]
        and int(x.shape[0]) == entry[2]
        and int(x.shape[-1]) == entry[3]
    ):
        return entry[4]
    return None


def get_cached_nv4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    entry = _LAST_NORM.get(x.device)
    if (
        entry is not None
        and entry[5] is not None
        and x.is_contiguous()
        and int(x.data_ptr()) == entry[1]
        and int(x.shape[0]) == entry[2]
        and int(x.shape[-1]) == entry[3]
    ):
        return entry[5]
    return None


def get_fp8_ws(dev: torch.device, M: int, K: int, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    dev = _norm_dev(dev)
    cap_m = max(64, M)
    key = (dev, K, slot)
    ws = _FP8_QUANT_WS.get(key)
    if ws is None or ws[0].shape[0] < cap_m:
        ws = _FP8_QUANT_WS[key] = (
            torch.empty((cap_m, K), dtype=torch.uint8, device=dev),
            torch.empty((cap_m,), dtype=torch.float32, device=dev),
        )
    return ws[0][:M], ws[1][:M]


def get_nv4_ws(dev: torch.device, M: int, K: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = _norm_dev(dev)
    cap_m = max(64, M)
    key = (dev, K)
    ws = _NV4_QUANT_WS.get(key)
    if ws is None or ws[0].shape[0] < cap_m:
        ws = _NV4_QUANT_WS[key] = (
            torch.empty((cap_m, K // 2), dtype=torch.uint8, device=dev),
            torch.empty((cap_m, K // 16), dtype=torch.uint8, device=dev),
            torch.empty((cap_m,), dtype=torch.float32, device=dev),
        )
    return ws[0][:M], ws[1][:M], ws[2][:M]


def get_route_ws(dev: torch.device, M: int, E: int = 160, K_top: int = 16):
    dev = _norm_dev(dev)
    cap_m = max(64, M)
    key = (dev, E, K_top)
    ws = _ROUTE_WS.get(key)
    if ws is None or ws[0].shape[0] < cap_m:
        ws = _ROUTE_WS[key] = (
            torch.empty((cap_m, E), dtype=torch.float32, device=dev),
            torch.empty((cap_m, K_top), dtype=torch.int32, device=dev),
            torch.empty((cap_m, K_top), dtype=torch.float32, device=dev),
        )
    return ws[0][:M], ws[1][:M], ws[2][:M]


ANC = 65

#: Wave-aligned progressive fixed split-count classes (global fixed boundaries `gqa_split_offset(s)` so
#: crossing any class boundary NEVER moves a row's bits, with zero tail-wave stragglers from 2k to 262k!).
_PROGRESSIVE_CLASSES = (24, 48, 72, 96, 128, 176, 248)


def gqa_split_offset(s: int) -> int:
    if s <= 24:
        return s * 128
    if s <= 48:
        return 3072 + (s - 24) * 256
    if s <= 96:
        return 9216 + (s - 48) * 512
    if s <= 144:
        return 33792 + (s - 96) * 1024
    if s <= 192:
        return 82944 + (s - 144) * 1536
    return 156672 + (s - 192) * 2048


def classes(max_len: int) -> list[int]:
    """Attention split classes covering `max_len` with progressive global fixed boundaries."""
    out: list[int] = []
    for n in _PROGRESSIVE_CLASSES:
        out.append(n)
        if gqa_split_offset(n) >= max_len:
            return out
    n = _PROGRESSIVE_CLASSES[-1]
    while gqa_split_offset(n) < max_len:
        n += 64
        out.append(n)
    return out


def class_of(rows: int, max_len: int) -> int:
    """Smallest split class whose global fixed splits cover `rows` visible keys."""
    for n in classes(max(int(max_len), int(rows))):
        if gqa_split_offset(n) >= rows:
            return n
    raise ValueError(f"{rows} keys exceed window {max_len}")


def get_moe_dec_ws(dev: torch.device, M: int, K_top: int, E: int, H: int, I: int):
    dev = _norm_dev(dev)
    cap_m = max(64, M)
    cap_p = max(64 * K_top, M * K_top)
    cap_ex = max(64, cap_m)
    key = (dev, E, H, I)
    ws = _MOE_WS.get(key)
    if ws is None or ws[1].shape[1] < cap_ex or ws[5].shape[0] < cap_p:
        ws = _MOE_WS[key] = (
            torch.empty((E,), dtype=torch.int32, device=dev),               # 0: ex_cnt
            torch.empty((E, cap_ex), dtype=torch.int32, device=dev),         # 1: ex_tok
            torch.empty((E, cap_ex), dtype=torch.int32, device=dev),         # 2: ex_ms
            torch.empty((E,), dtype=torch.int32, device=dev),                # 3: active_ex
            torch.empty((1,), dtype=torch.int32, device=dev),                # 4: active_n
            torch.empty((cap_p, I), dtype=torch.bfloat16, device=dev),       # 5: act_bf16
            torch.empty((cap_p, I // 2), dtype=torch.uint8, device=dev),     # 6: act_q
            torch.empty((cap_p, I // 16), dtype=torch.uint8, device=dev),    # 7: act_sf
            torch.empty((cap_p,), dtype=torch.float32, device=dev),          # 8: act_rs
            torch.empty((cap_p, H), dtype=torch.bfloat16, device=dev),       # 9: down_bf16
            torch.empty((cap_m, I), dtype=torch.bfloat16, device=dev),       # 10: shared_act
            torch.empty((cap_m, H), dtype=torch.bfloat16, device=dev),       # 11: shared_out
        )
    n_p = M * K_top
    return (
        ws[0], ws[1], ws[2], ws[3], ws[4],
        ws[5][:n_p], ws[6][:n_p], ws[7][:n_p], ws[8][:n_p], ws[9][:n_p],
        ws[10][:M], ws[11][:M],
    )


def get_dspark_cs_ws(dev: torch.device) -> dict[str, torch.Tensor]:
    dev = _norm_dev(dev)
    ws = _DSPARK_CS_WS.get(dev)
    if ws is None:
        ws = _DSPARK_CS_WS[dev] = {
            "u_norm": torch.empty((1,), dtype=torch.float32, device=dev),
            "blk_seed_val": torch.empty((64,), dtype=torch.float32, device=dev),
            "blk_seed_id": torch.empty((64,), dtype=torch.int64, device=dev),
            "blk_max_s0": torch.empty((64,), dtype=torch.float32, device=dev),
            "seed_val": torch.empty((1,), dtype=torch.float32, device=dev),
            "seed_id": torch.empty((1,), dtype=torch.int64, device=dev),
            "max_s0": torch.empty((1,), dtype=torch.float32, device=dev),
            "blk_val": torch.empty((192,), dtype=torch.float32, device=dev),
            "blk_id": torch.empty((192,), dtype=torch.int64, device=dev),
            "blk_sumexp": torch.empty((192,), dtype=torch.float32, device=dev),
        }
    return ws


def get_dspark_cs_batch_ws(dev: torch.device, B: int) -> dict[str, torch.Tensor]:
    dev = _norm_dev(dev)
    key = (dev, int(B))
    ws = _DSPARK_CS_BATCH_WS.get(key)
    if ws is None:
        ws = _DSPARK_CS_BATCH_WS[key] = {
            "u_norm": torch.empty((B,), dtype=torch.float32, device=dev),
            "blk_seed_val": torch.empty((B, 64), dtype=torch.float32, device=dev),
            "blk_seed_id": torch.empty((B, 64), dtype=torch.int64, device=dev),
            "blk_max_s0": torch.empty((B, 64), dtype=torch.float32, device=dev),
            "seed_val": torch.empty((B,), dtype=torch.float32, device=dev),
            "seed_id": torch.empty((B,), dtype=torch.int64, device=dev),
            "max_s0": torch.empty((B,), dtype=torch.float32, device=dev),
            "blk_val": torch.empty((B, 192), dtype=torch.float32, device=dev),
            "blk_id": torch.empty((B, 192), dtype=torch.int64, device=dev),
            "blk_sumexp": torch.empty((B, 192), dtype=torch.float32, device=dev),
        }
    return ws


def get_dspark_attn_ws(dev: torch.device, B: int, ns: int = 32) -> dict[str, torch.Tensor]:
    dev = _norm_dev(dev)
    key = (dev, B, ns)
    ws = _DSPARK_ATTN_WS.get(key)
    if ws is None:
        m = B * 7
        n = m * 32 * ns
        ws = _DSPARK_ATTN_WS[key] = {
            "q": torch.empty((m, 32, 128), dtype=torch.bfloat16, device=dev),
            "pm": torch.empty((n,), dtype=torch.float32, device=dev),
            "pl": torch.empty((n,), dtype=torch.float32, device=dev),
            "pacc": torch.empty((n, 128), dtype=torch.float32, device=dev),
            "out": torch.empty((m, 4096), dtype=torch.bfloat16, device=dev),
            "out_fp8": torch.empty((m, 4096), dtype=torch.uint8, device=dev),
            "out_s": torch.empty((m,), dtype=torch.float32, device=dev),
            "out_nv4_q": torch.empty((m, 2048), dtype=torch.uint8, device=dev),
            "out_nv4_sf": torch.empty((m, 256), dtype=torch.uint8, device=dev),
            "out_nv4_rs": torch.empty((m,), dtype=torch.float32, device=dev),
        }
    return ws


# ------------------------------------------------------------------ Python wrappers
def add_rms_cuda(
    h: torch.Tensor,
    d: torch.Tensor | None,
    w: torch.Tensor,
    eps: float,
    h_out: torch.Tensor | None = None,
    n_out: torch.Tensor | None = None,
    out_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_nv4: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    hn = h if d is None else (torch.empty_like(h) if h_out is None else h_out)
    nn = torch.empty_like(h) if n_out is None else n_out
    _load_ext().add_rms_cuda(
        h, d, w, hn, nn,
        None if out_fp8 is None else out_fp8[0],
        None if out_fp8 is None else out_fp8[1],
        None if out_nv4 is None else out_nv4[0],
        None if out_nv4 is None else out_nv4[1],
        None if out_nv4 is None else out_nv4[2],
        float(eps),
    )
    return hn, nn


def sigmoid_mul_quant_fp8(o: torch.Tensor, g: torch.Tensor, y_fp8: torch.Tensor | None = None, s_y: torch.Tensor | None = None):
    M, N = int(o.shape[0]), int(o.shape[1])
    if y_fp8 is None or s_y is None:
        if M <= 64:
            y_fp8, s_y = get_fp8_ws(o.device, M, N, slot=1)
        else:
            y_fp8 = torch.empty((M, N), dtype=torch.uint8, device=o.device)
            s_y = torch.empty((M,), dtype=torch.float32, device=o.device)
    _load_ext().sigmoid_mul_quant_fp8_cuda(o.contiguous(), g, y_fp8, s_y)
    return y_fp8, s_y


def silu_mul_quant_fp8(gu: torch.Tensor, interleaved: bool = False):
    M, I = int(gu.shape[0]), int(gu.shape[1]) // 2
    y_fp8 = torch.empty((M, I), dtype=torch.uint8, device=gu.device)
    s_y = torch.empty((M,), dtype=torch.float32, device=gu.device)
    _load_ext().silu_mul_quant_fp8_cuda(gu.contiguous(), y_fp8, s_y, bool(interleaved))
    return y_fp8, s_y


def fp8_scaled_mm(
    x_u8: torch.Tensor, s_x: torch.Tensor, w_fp8_t: torch.Tensor, scale_t: torch.Tensor,
    f32: bool = False,
) -> torch.Tensor:
    y = torch._scaled_mm(
        x_u8.view(torch.float8_e4m3fn), w_fp8_t,
        scale_a=s_x.view(-1, 1), scale_b=scale_t, out_dtype=torch.bfloat16,
    )
    return y.float() if f32 else y


def quant_fp8_fast(x: torch.Tensor, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    if M <= 64:
        xq, sx = get_fp8_ws(xc.device, M, K, slot=slot)
    else:
        xq = torch.empty((M, K), dtype=torch.uint8, device=xc.device)
        sx = torch.empty((M,), dtype=torch.float32, device=xc.device)
    _load_ext().quant_fp8_rows_fast_cuda(xc, xq, sx)
    return xq, sx


def fp8_mma_prequant(
    x_q: torch.Tensor, s_x: torch.Tensor, w_u8: torch.Tensor, scale_w: torch.Tensor,
    out: torch.Tensor | None = None, add_in: torch.Tensor | None = None,
    f32: bool = False, silu_inter: bool = False,
) -> torch.Tensor:
    M = int(x_q.shape[0])
    N = int(w_u8.shape[0])
    out_n = (N // 2) if silu_inter else N
    dt = torch.float32 if f32 else torch.bfloat16
    y = torch.empty((M, out_n), dtype=dt, device=x_q.device) if out is None else out
    if M == 0 or N == 0:
        return y
    _load_ext().fp8_mma_prequant_cuda(x_q, s_x, w_u8, scale_w, y, add_in, bool(f32), bool(silu_inter))
    return y


def fp8_mma_linear_fast(
    x: torch.Tensor, w_u8: torch.Tensor, scale_w: torch.Tensor,
    out: torch.Tensor | None = None, add_in: torch.Tensor | None = None,
    f32: bool = False, silu_inter: bool = False, slot: int = 0,
) -> torch.Tensor:
    xq, sx = quant_fp8_fast(x, slot=slot)
    return fp8_mma_prequant(xq, sx, w_u8, scale_w, out=out, add_in=add_in, f32=f32, silu_inter=silu_inter)


def quant_nvfp4_rows_fast(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    if M <= 64:
        xq, xsf, xrs = get_nv4_ws(xc.device, M, K)
    else:
        xq = torch.empty((M, K // 2), dtype=torch.uint8, device=xc.device)
        xsf = torch.empty((M, K // 16), dtype=torch.uint8, device=xc.device)
        xrs = torch.empty((M,), dtype=torch.float32, device=xc.device)
    _load_ext().quant_nvfp4_rows_fast_cuda(xc, xq, xsf, xrs)
    return xq, xsf, xrs


def nvfp4_mma_prequant(
    x_q: torch.Tensor, x_sf: torch.Tensor, x_rs: torch.Tensor,
    w_q: torch.Tensor, w_sf: torch.Tensor, w_rs: torch.Tensor,
    out: torch.Tensor | None = None, f32: bool = False, silu_inter: bool = False,
) -> torch.Tensor:
    M = int(x_q.shape[0])
    N = int(w_q.shape[0])
    out_n = (N // 2) if silu_inter else N
    dt = torch.float32 if f32 else torch.bfloat16
    y = torch.empty((M, out_n), dtype=dt, device=x_q.device) if out is None else out
    if M == 0 or N == 0:
        return y
    _load_ext().nvfp4_mma_prequant_cuda(x_q, x_sf, x_rs, w_q, w_sf, w_rs, y, bool(f32), bool(silu_inter))
    return y


def nvfp4_mma_linear_fast(
    x: torch.Tensor, w_q: torch.Tensor, w_sf: torch.Tensor, w_rs: torch.Tensor,
    out: torch.Tensor | None = None, f32: bool = False, silu_inter: bool = False,
) -> torch.Tensor:
    cached = get_cached_nv4(x)
    xq, xsf, xrs = cached if cached is not None else quant_nvfp4_rows_fast(x)
    return nvfp4_mma_prequant(xq, xsf, xrs, w_q, w_sf, w_rs, out=out, f32=f32, silu_inter=silu_inter)


def route_fp32_topk16(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, scale: float,
    eps: float = 1e-20, append_shared_id: int = -1,
):
    xc = x.contiguous()
    M, E = int(xc.shape[0]), int(w.shape[0])
    k_out = 17 if append_shared_id >= 0 else 16
    if M <= 64:
        lg, ids, wts = get_route_ws(xc.device, M, E, k_out)
        _load_ext().route_fp32_topk16_cuda(xc, w, bias, lg, ids, wts, float(scale), float(eps), int(append_shared_id))
        return ids, wts
    lg = torch.nn.functional.linear(xc.float(), w)
    ids = torch.empty((M, k_out), dtype=torch.int32, device=xc.device)
    wts = torch.empty((M, k_out), dtype=torch.float32, device=xc.device)
    _load_ext().route_sigmoid_topk16_only_cuda(lg, bias, ids, wts, float(scale), float(eps), int(append_shared_id))
    return ids, wts


def nvfp4_moe_prefill_fused(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM121a NVFP4 MoE prefill supporting `K_top <= 32` with `tile_k=256` on FC2 and optional fused `+ shared_out`."""
    import flashinfer
    from tools.k_sm121_mma import _ensure_fi_swizzled_bank_scales, _get_fi_nvfp4_pf_ws, _load_sm121_mma_ext

    E = bank.E
    M, H = int(x.shape[0]), int(x.shape[1])
    K_top = int(top_k_index.shape[1])
    I = int(bank.w13.shape[1]) // 2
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

    gs_act = (448.0 * 6.0) / 100.0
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
        E, gs_act, 0.0, 0.0, bool(getattr(bank, "interleaved", False)),
    )

    tk2 = 256 if (M >= 4096 and (I % 256) == 0) else 128
    flashinfer.gemm.group_gemm_nvfp4_nt_groupwise(
        act_fp4, bank.w2, act_sf_swiz, w2_sw, m_indptr,
        alpha=alpha2, tile_m=128, tile_n=tn, tile_k=tk2, swap_ab=False, out=down, out_dtype=torch.bfloat16,
    )

    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    sh_c = None if shared_out is None else shared_out.contiguous()
    _load_ext().fi_gather_reduce_bf16_k32_cuda(down, pair_to_dst, tw32.reshape(-1), sh_c, out, M, K_top)
    return out


def minicpm5_nvfp4_moe_decode(
    x_q: torch.Tensor, x_sf: torch.Tensor, x_rs: torch.Tensor,
    ids: torch.Tensor, wts: torch.Tensor, bank,
    shared_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    M = int(x_q.shape[0])
    H = int(bank.w2.shape[1])
    I = int(bank.w13.shape[1]) // 2
    K_top = int(ids.shape[1])
    (ex_cnt, ex_tok, ex_ms, active_ex, active_n, act_bf16, act_q, act_sf, act_rs, down_bf16, _, _) = get_moe_dec_ws(
        x_q.device, M, K_top, bank.E, H, I
    )
    y = torch.empty((M, H), dtype=torch.bfloat16, device=x_q.device) if out is None else out
    idx32 = ids if ids.dtype == torch.int32 else ids.to(torch.int32)
    tw32 = wts if wts.dtype == torch.float32 else wts.to(torch.float32)
    _load_ext().minicpm5_nvfp4_moe_decode_cuda(
        x_q, x_sf, x_rs, idx32.contiguous(), tw32.contiguous(),
        bank.w13, bank.w13_scale, bank.w13_scale_2,
        bank.w2, bank.w2_scale, bank.w2_scale_2,
        ex_cnt, ex_tok, ex_ms, active_ex, active_n,
        act_bf16, act_q, act_sf, act_rs, down_bf16,
        shared_out, y,
    )
    return y


def qk_rope_prep_single(
    qkv: torch.Tensor, pos: torch.Tensor, slot: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    hq: int = 32, hk: int = 2, q_out: torch.Tensor | None = None,
) -> torch.Tensor:
    R = int(qkv.shape[0])
    if q_out is None:
        q_out = torch.empty((R, hq, 128), dtype=qkv.dtype, device=qkv.device)
    _load_ext().qk_rope_prep_single_cuda(qkv, pos, slot, cos, sin, q_out, kc, vc, hq, hk)
    return q_out


def qk_rope_prep_multi(
    qkv: torch.Tensor,
    kc_ptrs: torch.Tensor, vc_ptrs: torch.Tensor,
    pos_ptrs: torch.Tensor, slot_ptrs: torch.Tensor, s_kch_ptrs: torch.Tensor,
    lane_of_row: torch.Tensor, local_row: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    hq: int = 32, hk: int = 2, pos_i64: bool = False,
    q_out: torch.Tensor | None = None,
) -> torch.Tensor:
    R = int(qkv.shape[0])
    if q_out is None:
        q_out = torch.empty((R, hq, 128), dtype=qkv.dtype, device=qkv.device)
    _load_ext().qk_rope_prep_multi_cuda(
        qkv, kc_ptrs, vc_ptrs, pos_ptrs, slot_ptrs, s_kch_ptrs,
        lane_of_row, local_row, cos, sin, q_out, hq, hk, bool(pos_i64),
    )
    return q_out


def gqa_attn_rows_sm121(
    q: torch.Tensor, ns: int, bufs: dict,
    *,
    kc0: torch.Tensor | None = None, vc0: torch.Tensor | None = None,
    ctl0: torch.Tensor | None = None, anc0: torch.Tensor | None = None,
    kc_ptrs: torch.Tensor | None = None, vc_ptrs: torch.Tensor | None = None,
    ctl_ptrs: torch.Tensor | None = None, anc_ptrs: torch.Tensor | None = None,
    s_kch_ptrs: torch.Tensor | None = None, m_offs: torch.Tensor | None = None,
    B: int = 1, max_m_lane: int | None = None,
    gate: torch.Tensor | None = None,
    out_bf16: torch.Tensor | None = None,
    out_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    split_kv: int = 0,
    s_ctl: int | None = None,
    s_anc: int | None = None,
    na: int | None = None,
):
    M_tot = int(q.shape[0])
    if max_m_lane is None:
        max_m_lane = M_tot
    if m_offs is None:
        m_offs = get_m_offs_1(q.device, M_tot)
    b = bufs.setdefault(("sm121_attn", ns, M_tot), {})
    if not b:
        n = M_tot * 32 * ns
        b["pm"] = torch.empty((n,), dtype=torch.float32, device=q.device)
        b["pl"] = torch.empty((n,), dtype=torch.float32, device=q.device)
        b["pacc"] = torch.empty((n, 128), dtype=torch.float32, device=q.device)
        b["out"] = torch.empty((M_tot, 4096), dtype=torch.bfloat16, device=q.device)
    if out_bf16 is None:
        out_bf16 = b["out"]
    s_ctl_i = int(ctl0.stride(0)) if (s_ctl is None and ctl0 is not None) else int(s_ctl or 2)
    s_anc_i = int(anc0.stride(0)) if (s_anc is None and anc0 is not None) else int(s_anc or ANC)
    na_i = int(anc0.shape[1]) if (na is None and anc0 is not None) else int(na or ANC)
    scale_l2 = (128.0 ** -0.5) * 1.4426950408889634
    _load_ext().gqa_attn_rows_sm121_cuda(
        q, kc_ptrs, vc_ptrs, ctl_ptrs, anc_ptrs, s_kch_ptrs, m_offs,
        kc0, vc0, ctl0, anc0,
        b["pm"], b["pl"], b["pacc"],
        gate, out_bf16,
        None if out_fp8 is None else out_fp8[0],
        None if out_fp8 is None else out_fp8[1],
        int(B), int(max_m_lane), s_ctl_i, s_anc_i, na_i, int(split_kv), int(ns), scale_l2,
    )
    return out_fp8 if out_fp8 is not None else out_bf16


def flashinfer_prefill_hnd(q_nhd: torch.Tensor, k_hnd: torch.Tensor, v_hnd: torch.Tensor) -> torch.Tensor:
    """Zero-copy FlashInfer HND FA2 causal prefill (`q [T, Hq, D]`, `k/v [Hk, KV, D]` strided OK -> `[T, Hq, D]`)."""
    import flashinfer
    return flashinfer.single_prefill_with_kv_cache(
        q_nhd, k_hnd, v_hnd, kv_layout="HND", causal=True, backend="fa2"
    )


def fp8_prefill_gqa_sm121(
    q_nhd: torch.Tensor, kc_hnd: torch.Tensor, vc_hnd: torch.Tensor, L: int, nw: int = 4,
) -> torch.Tensor:
    """Native SM121a FP8 causal 16:1 GQA FlashAttention prefill (24KB SMEM, K-mean smoothing)."""
    T = int(q_nhd.shape[0])
    dev = _norm_dev(q_nhd.device)
    if T == 0:
        return torch.empty((0, 32, 128), dtype=torch.bfloat16, device=dev)
    KV = int(L) + T
    n_tiles = (KV + 63) // 64
    n_blk = min(64, max(1, (KV + 255) // 256))

    ws = _FP8_PF_ATTN_WS.get(dev)
    if ws is None:
        ws = _FP8_PF_ATTN_WS[dev] = {
            "part_ks": torch.empty((2, 64, 128), dtype=torch.float32, device=dev),
            "part_vm": torch.empty((2, 64, 128), dtype=torch.float32, device=dev),
            "k_mean": torch.empty((2, 128), dtype=torch.float32, device=dev),
            "s_v": torch.empty((2, 128), dtype=torch.float32, device=dev),
            "cap_t": 0,
            "cap_tiles": 0,
        }
    if ws["cap_t"] < T:
        cap_t = max(4096, T)
        ws["q_fp8"] = torch.empty((cap_t, 32, 128), dtype=torch.uint8, device=dev)
        ws["s_q"] = torch.empty((cap_t, 32), dtype=torch.float32, device=dev)
        ws["cap_t"] = cap_t
    if ws["cap_tiles"] < n_tiles:
        cap_tiles = max(512, 1 << (n_tiles - 1).bit_length())
        ws["k_fp8"] = torch.empty((2 * cap_tiles * 64 * 128,), dtype=torch.uint8, device=dev)
        ws["s_k"] = torch.empty((2 * cap_tiles,), dtype=torch.float32, device=dev)
        ws["v_fp8_t"] = torch.empty((2 * cap_tiles * 128 * 64,), dtype=torch.uint8, device=dev)
        ws["cap_tiles"] = cap_tiles

    q_fp8 = ws["q_fp8"][:T]
    s_q = ws["s_q"][:T]
    k_fp8 = ws["k_fp8"][:2 * n_tiles * 64 * 128].view(2, n_tiles, 64, 128)
    s_k = ws["s_k"][:2 * n_tiles].view(2, n_tiles)
    v_fp8_t = ws["v_fp8_t"][:2 * n_tiles * 128 * 64].view(2, n_tiles, 128, 64)
    part_ks = ws["part_ks"][:, :n_blk, :]
    part_vm = ws["part_vm"][:, :n_blk, :]
    out = torch.empty((T, 32, 128), dtype=torch.bfloat16, device=dev)

    _load_ext().fp8_prefill_gqa_sm121_cuda(
        q_nhd.contiguous(), kc_hnd, vc_hnd,
        q_fp8, s_q, k_fp8, s_k, v_fp8_t,
        part_ks, part_vm, ws["k_mean"], ws["s_v"],
        out, int(L), int(n_blk), int(nw),
    )
    return out


def dspark_markov_cs_bf16_step(
    s0: torch.Tensor, w1: torch.Tensor, w2_bf16: torch.Tensor, row_norm: torch.Tensor,
    prev_id: torch.Tensor, u_out: torch.Tensor, out_tok: torch.Tensor, out_prob: torch.Tensor,
) -> None:
    ws = get_dspark_cs_ws(s0.device)
    _load_ext().dspark_markov_cs_bf16_step_cuda(
        s0, w1, w2_bf16, row_norm, prev_id, u_out, ws["u_norm"],
        ws["blk_seed_val"], ws["blk_seed_id"], ws["blk_max_s0"],
        ws["seed_val"], ws["seed_id"], ws["max_s0"],
        ws["blk_val"], ws["blk_id"], ws["blk_sumexp"],
        out_tok, out_prob,
    )


def dspark_markov_cs_fp8_batch_step(
    s0_all: torch.Tensor, w1: torch.Tensor,
    w2_u8: torch.Tensor, w2_sc: torch.Tensor, row_norm: torch.Tensor,
    prev_ids: torch.Tensor, u_all: torch.Tensor,
    out_toks: torch.Tensor, out_probs: torch.Tensor,
    B: int, depth: int, step_j: int, prev_stride: int,
) -> None:
    ws = get_dspark_cs_batch_ws(s0_all.device, B)
    _load_ext().dspark_markov_cs_fp8_batch_step_cuda(
        s0_all, w1, w2_u8, w2_sc, row_norm, prev_ids, u_all, ws["u_norm"],
        ws["blk_seed_val"], ws["blk_seed_id"], ws["blk_max_s0"],
        ws["seed_val"], ws["seed_id"], ws["max_s0"],
        ws["blk_val"], ws["blk_id"], ws["blk_sumexp"],
        out_toks, out_probs,
        int(B), int(depth), int(step_j), int(prev_stride),
    )


def dspark_qk_norm_rope_scatter(
    qkv: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor, inv_freq: torch.Tensor,
    pos0_ptr: torch.Tensor, ctx_ptr: torch.Tensor,
    q_out: torch.Tensor, B: int = 1, blk: int = 7, eps: float = 1e-6,
    *,
    kb0: torch.Tensor | None = None, vb0: torch.Tensor | None = None,
    kb_ptrs: torch.Tensor | None = None, vb_ptrs: torch.Tensor | None = None, s_kh_ptrs: torch.Tensor | None = None,
) -> None:
    _load_ext().dspark_qk_norm_rope_scatter_cuda(
        qkv, q_norm, k_norm, inv_freq, pos0_ptr, ctx_ptr,
        kb_ptrs, vb_ptrs, s_kh_ptrs, kb0, vb0, q_out, int(B), int(blk), float(eps),
    )


def dspark_gqa_attn_sm121(
    q: torch.Tensor, ctx_ptr: torch.Tensor, ws: dict[str, torch.Tensor],
    B: int = 1, ns: int = 24, out_fp8: bool = False, out_nv4: bool = False,
    *,
    kb0: torch.Tensor | None = None, vb0: torch.Tensor | None = None,
    kb_ptrs: torch.Tensor | None = None, vb_ptrs: torch.Tensor | None = None, s_kh_ptrs: torch.Tensor | None = None,
):
    scale_l2 = (128.0 ** -0.5) * 1.4426950408889634
    _load_ext().dspark_gqa_attn_sm121_cuda(
        q, kb_ptrs, vb_ptrs, s_kh_ptrs, ctx_ptr, kb0, vb0,
        ws["pm"], ws["pl"], ws["pacc"], ws["out"],
        ws["out_fp8"] if out_fp8 else None,
        ws["out_s"] if out_fp8 else None,
        ws["out_nv4_q"] if out_nv4 else None,
        ws["out_nv4_sf"] if out_nv4 else None,
        ws["out_nv4_rs"] if out_nv4 else None,
        int(B), int(ns), scale_l2,
    )
    if out_nv4:
        return ws["out_nv4_q"], ws["out_nv4_sf"], ws["out_nv4_rs"]
    return (ws["out_fp8"], ws["out_s"]) if out_fp8 else ws["out"]
