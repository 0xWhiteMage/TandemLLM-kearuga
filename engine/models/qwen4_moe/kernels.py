"""SM121a CUDA & Triton kernel bindings and static workspace management for `qwen4_moe`."""

from __future__ import annotations

import functools
import os
import sys

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False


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
    src = nb.source(__file__, "qwen4_sm121.cu")
    return nb.load(
        name=f"tandem_qwen4_sm121_{nb.tag(src)}",
        cpp_sources="",
        cuda_sources=src,
        extra_cuda_cflags=["-O3", "--use_fast_math", *_gpu.arch_flags("nvfp4_skinny")],
        verbose=False,
    )


# ------------------------------------------------------------------ Reusable static workspaces (zero alloc in graphs!)
_FP8_QUANT_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_NV4_QUANT_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_HC_DOWN_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_HC_UP_WS: dict[tuple, torch.Tensor] = {}
_ROUTE_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_MOE_WS: dict[tuple, tuple[torch.Tensor, ...]] = {}
_QSA_PF_WS: dict[torch.device, dict[str, torch.Tensor]] = {}
_GDN_WY_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_DF2_WS: dict[tuple, dict[str, torch.Tensor]] = {}
# Last `hc_up` output & its fused pre-quantized FP8 / NVFP4 views per device (zero-launch reuse).
_LAST_X: dict[torch.device, tuple[torch.Tensor, int, int, int, tuple | None, tuple | None]] = {}


def _norm_dev(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def prewarm_workspaces(dev: torch.device, E: int = 256, K_top: int = 8, H: int = 2048, I: int = 512) -> None:
    """Pre-allocate all static SM121a workspaces and JIT-warm QSA Triton prefill kernels."""
    dev = _norm_dev(dev)
    _load_ext()
    get_fp8_ws(dev, 64, H, slot=0)
    get_fp8_ws(dev, 64, I, slot=1)
    get_fp8_ws(dev, 64, 4096, slot=1)
    get_fp8_ws(dev, 64, 8192, slot=1)
    get_nv4_ws(dev, 64, H)
    get_hc_down_ws(dev, 64, 260, 256)
    get_hc_down_ws(dev, 64, 256, 256)
    get_hc_up_ws(dev, 64, H)
    get_route_ws(dev, 64, E)
    get_moe_dec_ws(dev, 64, K_top, E, H, I)
    if _HAVE_TRITON:
        try:
            q_d = torch.zeros((4, 16, 256), dtype=torch.bfloat16, device=dev)
            kv_d = torch.zeros((2, 2056, 256), dtype=torch.bfloat16, device=dev)
            sel_d = torch.arange(512, device=dev, dtype=torch.int32).unsqueeze(0).expand(4, 512).contiguous()
            qv_d = torch.full((4,), 2050, device=dev, dtype=torch.int32)
            cb_d = torch.full((4,), 512, device=dev, dtype=torch.int32)
            out_d = torch.empty_like(q_d)
            dum_f = torch.empty((1,), dtype=torch.float32, device=dev)
            dum_b = torch.empty((1,), dtype=torch.bfloat16, device=dev)
            scale_log2 = (256.0 ** -0.5) * 1.4426950408889634
            _qsa_pf_blk4_split_kernel[(4, 2, 1)](
                q_d, kv_d, kv_d, sel_d, qv_d, cb_d, dum_f, dum_f, dum_b, out_d,
                kv_d.stride(0), kv_d.stride(1), kv_d.stride(0), kv_d.stride(1),
                SCALE_LOG2=scale_log2, D=256, HQ=16, HK=2, NB_BLK=512, BN_BLK=8, NS=1, CHUNK_BLK=512,
                DIRECT_OUT=True, num_warps=4, num_stages=3,
            )
            for ns in (2, 4, 8, 16):
                pm = torch.empty((4 * 2 * ns * 8,), dtype=torch.float32, device=dev)
                pl = torch.empty_like(pm)
                pacc = torch.empty((pm.shape[0], 256), dtype=torch.bfloat16, device=dev)
                _qsa_pf_blk4_split_kernel[(4, 2, ns)](
                    q_d, kv_d, kv_d, sel_d, qv_d, cb_d, pm, pl, pacc, out_d,
                    kv_d.stride(0), kv_d.stride(1), kv_d.stride(0), kv_d.stride(1),
                    SCALE_LOG2=scale_log2, D=256, HQ=16, HK=2, NB_BLK=512, BN_BLK=8, NS=ns, CHUNK_BLK=512 // ns,
                    DIRECT_OUT=False, num_warps=4, num_stages=3,
                )
                _qsa_pf_blk4_combine_kernel[(4, 16)](
                    pm, pl, pacc, out_d, D=256, HQ=16, HK=2, NS=ns, num_warps=4,
                )
            torch.cuda.synchronize(dev)
        except Exception:  # noqa: BLE001
            pass


def set_last_x(x_out: torch.Tensor, fp8: tuple | None, nv4: tuple | None) -> None:
    _LAST_X[_norm_dev(x_out.device)] = (
        x_out, int(x_out.data_ptr()), int(x_out.shape[0]), int(x_out.shape[-1]), fp8, nv4
    )


def clear_last_x(dev: torch.device | None = None) -> None:
    if dev is None:
        _LAST_X.clear()
    else:
        _LAST_X.pop(_norm_dev(dev), None)


def get_cached_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    entry = _LAST_X.get(_norm_dev(x.device))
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
    entry = _LAST_X.get(_norm_dev(x.device))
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


#: the rows a global workspace holds (every decode, verify and joint pass: at most 64 rows). A call past it (a prompt
#: chunk) gets tensors of its own, never a regrown global: a captured graph baked the global's pointers in, and a
#: regrown one would leave it replaying into freed memory
WS_ROWS = 64


def _ws_new(table: dict, key) -> None:
    """A global workspace is about to be made: never inside a capture (it would live in that graph's pool, and the
    next capture into the pool may reuse it)."""
    try:
        capturing = bool(torch.cuda.is_current_stream_capturing())
    except Exception:                                              # noqa: BLE001
        capturing = False
    assert not capturing, f"a global workspace {key} made inside a CUDA graph capture (prewarm_workspaces first)"


def _ws(table: dict, key, M: int, make):
    """The workspace of an M-row call: the global one (`make(WS_ROWS)`, made once) for M <= WS_ROWS, else `make(M)`
    of its own."""
    if M > WS_ROWS:
        return make(M)
    ws = table.get(key)
    if ws is None:
        _ws_new(table, key)
        ws = table[key] = make(WS_ROWS)
    return ws


def get_fp8_ws(dev: torch.device, M: int, K: int, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    dev = _norm_dev(dev)
    ws = _ws(_FP8_QUANT_WS, (dev, K, slot), M, lambda c: (
        torch.empty((c, K), dtype=torch.uint8, device=dev),
        torch.empty((c,), dtype=torch.float32, device=dev),
    ))
    return ws[0][:M], ws[1][:M]


def get_nv4_ws(dev: torch.device, M: int, K: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = _norm_dev(dev)
    ws = _ws(_NV4_QUANT_WS, (dev, K), M, lambda c: (
        torch.empty((c, K // 2), dtype=torch.uint8, device=dev),
        torch.empty((c, K // 16), dtype=torch.uint8, device=dev),
        torch.empty((c,), dtype=torch.float32, device=dev),
    ))
    return ws[0][:M], ws[1][:M], ws[2][:M]


def get_hc_down_ws(dev: torch.device, M: int, N: int, R: int):
    dev = _norm_dev(dev)
    ws = _ws(_HC_DOWN_WS, (dev, N, R), M, lambda c: (
        torch.empty((16 * c * N,), dtype=torch.float32, device=dev),
        torch.zeros((max(64, (N + 7) // 8),), dtype=torch.int32, device=dev),
        torch.empty((c, N), dtype=torch.float32, device=dev),
        torch.empty((c, R), dtype=torch.bfloat16, device=dev),
    ))
    return ws[0][:16 * M * N], ws[1], ws[2][:M], ws[3][:M]


def get_hc_up_ws(dev: torch.device, M: int, H: int) -> torch.Tensor:
    dev = _norm_dev(dev)
    t = _ws(_HC_UP_WS, (dev, H), M, lambda c: torch.empty((c, H), dtype=torch.bfloat16, device=dev))
    return t[:M]


def get_route_ws(dev: torch.device, M: int, E: int = 256):
    dev = _norm_dev(dev)
    ws = _ws(_ROUTE_WS, (dev, E), M, lambda c: (
        torch.empty((c, E + 1), dtype=torch.float32, device=dev),
        torch.empty((c, 8), dtype=torch.int32, device=dev),
        torch.empty((c, 8), dtype=torch.float32, device=dev),
        torch.empty((c,), dtype=torch.float32, device=dev),
    ))
    return ws[0][:M], ws[1][:M], ws[2][:M], ws[3][:M]


def get_moe_dec_ws(dev: torch.device, M: int, K_top: int, E: int, H: int, I: int):
    dev = _norm_dev(dev)

    def make(c):
        cap_p = c * K_top
        return (
            torch.empty((E,), dtype=torch.int32, device=dev),          # 0: ex_cnt
            torch.empty((E, c), dtype=torch.int32, device=dev),        # 1: ex_tok
            torch.empty((E, c), dtype=torch.int32, device=dev),        # 2: ex_ms
            torch.empty((E,), dtype=torch.int32, device=dev),           # 3: active_ex
            torch.empty((1,), dtype=torch.int32, device=dev),           # 4: active_n
            torch.empty((cap_p, I), dtype=torch.bfloat16, device=dev),  # 5: act_bf16
            torch.empty((cap_p, I // 2), dtype=torch.uint8, device=dev),   # 6: act_q
            torch.empty((cap_p, I // 16), dtype=torch.uint8, device=dev),  # 7: act_sf
            torch.empty((cap_p,), dtype=torch.float32, device=dev),     # 8: act_rs
            torch.empty((cap_p, H), dtype=torch.bfloat16, device=dev),  # 9: down_bf16
            torch.empty((c, I), dtype=torch.bfloat16, device=dev),      # 10: shared_act
            torch.empty((c, H), dtype=torch.bfloat16, device=dev),      # 11: shared_out
        )
    ws = _ws(_MOE_WS, (dev, E, H, I, K_top), M, make)
    n_p = M * K_top
    return (
        ws[0], ws[1], ws[2], ws[3], ws[4],
        ws[5][:n_p], ws[6][:n_p], ws[7][:n_p], ws[8][:n_p], ws[9][:n_p],
        ws[10][:M], ws[11][:M],
    )


def get_qsa_pf_ws(dev: torch.device, tile: int, b_new: int):
    dev = _norm_dev(dev)
    ws = _QSA_PF_WS.get(dev)
    if ws is None:
        ws = _QSA_PF_WS[dev] = {}
    if "sc" not in ws or ws["sc"].numel() < tile * b_new:
        cap_b = max(4096, ((b_new + 4095) // 4096) * 4096)
        ws["sc"] = torch.empty((max(128, tile), cap_b), dtype=torch.float32, device=dev)
    sc = ws["sc"].view(-1)[:tile * b_new].view(tile, b_new)
    return sc


def get_df2_ws(dev: torch.device, B: int, blk: int = 8, V: int = 248320):
    dev = _norm_dev(dev)
    key = (dev, int(B), int(blk), int(V))
    ws = _DF2_WS.get(key)
    if ws is None:
        T = B * blk
        S = blk - 1
        M_sel = B * S
        n_chunks = (V + 4095) // 4096
        ws = _DF2_WS[key] = {
            "x_norm": torch.empty((T, 2048), dtype=torch.bfloat16, device=dev),
            "h_tmp": torch.empty((T, 2048), dtype=torch.bfloat16, device=dev),
            "y_fp8": torch.empty((T, 2048), dtype=torch.uint8, device=dev),
            "s_fp8": torch.empty((T,), dtype=torch.float32, device=dev),
            "q": torch.empty((B, 16, blk, 128), dtype=torch.bfloat16, device=dev),
            "bk": torch.empty((B, 2, blk, 128), dtype=torch.bfloat16, device=dev),
            "bv": torch.empty((B, 2, blk, 128), dtype=torch.bfloat16, device=dev),
            "logits": torch.empty((M_sel, V), dtype=torch.bfloat16, device=dev),
            "part_v": torch.empty((M_sel, n_chunks, 16), dtype=torch.float32, device=dev),
            "part_i": torch.empty((M_sel, n_chunks, 16), dtype=torch.int32, device=dev),
            "vals_k": torch.empty((B, S, 16), dtype=torch.float32, device=dev),
            "cand_ids": torch.empty((B, S, 16), dtype=torch.int32, device=dev),
            "sel_out": torch.empty((B, S, 4), dtype=torch.float32, device=dev),
        }
    return ws


# ------------------------------------------------------------------ Python CUDA wrappers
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


def quant_2048_fp8_nv4(x: torch.Tensor, want_fp8: bool = True, want_nv4: bool = False):
    xc = x.contiguous()
    M = int(xc.shape[0])
    fp8 = get_fp8_ws(xc.device, M, 2048, slot=0) if want_fp8 else None
    nv4 = get_nv4_ws(xc.device, M, 2048) if want_nv4 else None
    _load_ext().quant_2048_fp8_nv4_cuda(
        xc,
        None if fp8 is None else fp8[0],
        None if fp8 is None else fp8[1],
        None if nv4 is None else nv4[0],
        None if nv4 is None else nv4[1],
        None if nv4 is None else nv4[2],
    )
    return fp8, nv4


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
    cached = get_cached_fp8(x) if slot == 0 else None
    xq, sx = cached if cached is not None else quant_fp8_fast(x, slot=slot)
    return fp8_mma_prequant(xq, sx, w_u8, scale_w, out=out, add_in=add_in, f32=f32, silu_inter=silu_inter)


def fp8_scaled_mm(
    x_u8: torch.Tensor, s_x: torch.Tensor, w_fp8_t: torch.Tensor, scale_t: torch.Tensor, f32: bool = False,
) -> torch.Tensor:
    y = torch._scaled_mm(
        x_u8.view(torch.float8_e4m3fn), w_fp8_t,
        scale_a=s_x.view(-1, 1), scale_b=scale_t, out_dtype=torch.bfloat16,
    )
    return y.float() if f32 else y


def silu_mul_quant_fp8(gu: torch.Tensor, interleaved: bool = False):
    M, I = int(gu.shape[0]), int(gu.shape[1]) // 2
    if M <= 64:
        y_fp8, s_y = get_fp8_ws(gu.device, M, I, slot=1)
    else:
        y_fp8 = torch.empty((M, I), dtype=torch.uint8, device=gu.device)
        s_y = torch.empty((M,), dtype=torch.float32, device=gu.device)
    _load_ext().silu_mul_quant_fp8_cuda(gu.contiguous(), y_fp8, s_y, bool(interleaved))
    return y_fp8, s_y


def qsa_gate_mul_quant_fp8(o: torch.Tensor, qkv: torch.Tensor, hq: int = 16, d: int = 256):
    M = int(qkv.shape[0])
    N = hq * d
    if M <= 64:
        y_fp8, s_y = get_fp8_ws(o.device, M, N, slot=1)
    else:
        y_fp8 = torch.empty((M, N), dtype=torch.uint8, device=o.device)
        s_y = torch.empty((M,), dtype=torch.float32, device=o.device)
    _load_ext().qsa_gate_mul_quant_fp8_cuda(o.contiguous(), qkv, y_fp8, s_y, int(hq), int(d))
    return y_fp8, s_y


def gdn_gated_norm_quant_fp8(
    o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, sigmoid: bool, z_off: int = 0, H: int = 32
):
    M = int(z.shape[0])
    N = H * 128
    if M <= 64:
        y_fp8, s_y = get_fp8_ws(o.device, M, N, slot=1)
    else:
        y_fp8 = torch.empty((M, N), dtype=torch.uint8, device=o.device)
        s_y = torch.empty((M,), dtype=torch.float32, device=o.device)
    _load_ext().gdn_gated_norm_quant_fp8_cuda(o.contiguous(), z, w, y_fp8, s_y, int(z_off), int(H), float(eps), bool(sigmoid))
    return y_fp8, s_y


# ------------------------------------------------------------------ HC wrappers
def hc_norm(x: torch.Tensor, w: torch.Tensor, group: int, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    y = torch.empty_like(x) if out is None else out
    _load_ext().qwen4_hc_norm_cuda(x, w, y, int(group), float(eps))
    return y


_HC_SLAB_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def inject_norm(
    h0: torch.Tensor, out: torch.Tensor, d: torch.Tensor, R: int,
    w_next: torch.Tensor | None, hc: int, eps: float, inplace: bool = False,
):
    hn = h0 if inplace else torch.empty_like(h0)
    nn = torch.empty_like(h0) if w_next is not None else None
    _load_ext().qwen4_inject_norm_cuda(h0, out, d, int(R), w_next, hn, nn, int(hc), float(eps))
    return hn, nn


def hc_open_mma(
    n: torch.Tensor, down_w: torch.Tensor, up_w: torch.Tensor, hc: int,
    prequant_fp8: bool = False, prequant_nv4: bool = False,
):
    M = int(n.shape[0])
    N_out = int(down_w.shape[0])
    R = int(up_w.shape[1])
    H = int(up_w.shape[0]) // hc
    nc = n.contiguous()
    p_ws, cnt_ws, d_out, a_out = get_hc_down_ws(nc.device, M, N_out, R)
    x_out = get_hc_up_ws(nc.device, M, H)
    ext = _load_ext()
    ext.qwen4_hc_down_mma_cuda(nc, down_w, p_ws, cnt_ws, d_out, a_out, int(hc))
    ext.qwen4_hc_up_mma_cuda(a_out, nc, up_w, x_out, int(hc))
    if (prequant_fp8 or prequant_nv4) and H == 2048:
        fp8, nv4 = quant_2048_fp8_nv4(x_out, want_fp8=prequant_fp8, want_nv4=prequant_nv4)
        set_last_x(x_out, fp8, nv4)
    return x_out, d_out


def hc_silu_bf16(d: torch.Tensor, R: int, hc: int, out: torch.Tensor | None = None) -> torch.Tensor:
    a = torch.empty((d.shape[0], R), dtype=torch.bfloat16, device=d.device) if out is None else out
    _load_ext().qwen4_hc_silu_bf16_cuda(d.contiguous(), a, int(hc))
    return a


if _HAVE_TRITON:

    @triton.jit
    def _qwen4_hc_mix_up_bf16_kernel(
        A, N_ptr, W, OUT,
        M, H, R,
        s_am, s_nm, s_wn, s_om,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        mm = rm < M
        mn = rn < H
        acc_x = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(4):
            row_w = s * H + rn
            u = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, R, BK):
                rk = k0 + tl.arange(0, BK)
                a_blk = tl.load(A + rm[:, None] * s_am + rk[None, :], mask=mm[:, None], other=0.0)
                w_blk = tl.load(W + row_w[:, None] * s_wn + rk[None, :], mask=mn[:, None], other=0.0)
                u = tl.dot(a_blk, tl.trans(w_blk), u)
            sig_u = tl.sigmoid(u.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            n_blk = tl.load(N_ptr + rm[:, None] * s_nm + (s * H + rn)[None, :], mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
            acc_x += sig_u * n_blk
        tl.store(OUT + rm[:, None] * s_om + rn[None, :], (acc_x * 0.25).to(tl.bfloat16), mask=mm[:, None] & mn[None, :])


def hc_mix_up_chunk_bf16(
    a: torch.Tensor, n: torch.Tensor, wu: torch.Tensor, hc: int = 4, out: torch.Tensor | None = None
) -> torch.Tensor:
    M = int(a.shape[0])
    H = int(n.shape[1]) // hc
    R = int(a.shape[1])
    if _HAVE_TRITON and a.is_cuda and wu.dtype == torch.bfloat16 and hc == 4 and (R % 64) == 0:
        ac = a.contiguous()
        nc = n.contiguous()
        wc = wu.contiguous()
        y = torch.empty((M, H), dtype=torch.bfloat16, device=a.device) if out is None else out
        BM, BN, BK = 64, 128, 64
        grid = ((M + BM - 1) // BM, (H + BN - 1) // BN)
        _qwen4_hc_mix_up_bf16_kernel[grid](
            ac, nc, wc, y, M, H, R,
            ac.stride(0), nc.stride(0), wc.stride(0), y.stride(0),
            BM=BM, BN=BN, BK=BK, num_warps=8, num_stages=3,
        )
        return y
    u = torch.nn.functional.linear(a, wu.to(a.dtype))
    y = (torch.sigmoid(u.float()) * n.float()).view(M, hc, H).mean(1).to(a.dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y


def hc_open_chunk_from_n(
    n: torch.Tensor, down_w: torch.Tensor, up_w: torch.Tensor, hc: int, slab: int = 512,
):
    """L2-resident slabbed chunk HC open from pre-normed `n`: keeps n_slab (8.4MB) + down_w + up_w = 16.9MB < 24MB GB10 L2!"""
    M, C = int(n.shape[0]), int(n.shape[1])
    H = C // hc
    N_out = int(down_w.shape[0])
    R = int(up_w.shape[1])
    dev = _norm_dev(n.device)
    clear_last_x(dev)
    key = (dev, C, R, slab)
    sws = _HC_SLAB_WS.get(key)
    if sws is None:
        sws = _HC_SLAB_WS[key] = (
            torch.empty((slab, C), dtype=torch.bfloat16, device=dev),
            torch.empty((slab, R), dtype=torch.bfloat16, device=dev),
        )
    _, a_slab = sws
    x_out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    d_out = torch.empty((M, N_out), dtype=torch.bfloat16, device=dev)
    dw_t = down_w.t()
    ext = _load_ext()
    for s0 in range(0, M, slab):
        s1 = min(s0 + slab, M)
        nt = s1 - s0
        ns = n[s0:s1]
        as_ = a_slab[:nt]
        ds = d_out[s0:s1]
        torch.mm(ns, dw_t, out=ds)
        ext.qwen4_hc_silu_bf16_cuda(ds, as_, int(hc))
        hc_mix_up_chunk_bf16(as_, ns, up_w, hc, out=x_out[s0:s1])
    return x_out, d_out


def hc_open_chunk_from_h(
    h: torch.Tensor, norm_w: torch.Tensor, down_w: torch.Tensor, up_w: torch.Tensor,
    hc: int, eps: float, slab: int = 512,
):
    """L2-resident slabbed chunk HC open: keeps n_slab (8.4MB) + down_w + up_w = 16.9MB < 24MB GB10 L2!"""
    M, C = int(h.shape[0]), int(h.shape[1])
    H = C // hc
    N_out = int(down_w.shape[0])
    R = int(up_w.shape[1])
    dev = _norm_dev(h.device)
    clear_last_x(dev)
    key = (dev, C, R, slab)
    sws = _HC_SLAB_WS.get(key)
    if sws is None:
        sws = _HC_SLAB_WS[key] = (
            torch.empty((slab, C), dtype=torch.bfloat16, device=dev),
            torch.empty((slab, R), dtype=torch.bfloat16, device=dev),
        )
    n_slab, a_slab = sws
    x_out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    d_out = torch.empty((M, N_out), dtype=torch.bfloat16, device=dev)
    dw_t = down_w.t()
    ext = _load_ext()
    for s0 in range(0, M, slab):
        s1 = min(s0 + slab, M)
        nt = s1 - s0
        ns = n_slab[:nt]
        as_ = a_slab[:nt]
        ds = d_out[s0:s1]
        ext.qwen4_hc_norm_cuda(h[s0:s1], norm_w, ns, int(H), float(eps))
        torch.mm(ns, dw_t, out=ds)
        ext.qwen4_hc_silu_bf16_cuda(ds, as_, int(hc))
        hc_mix_up_chunk_bf16(as_, ns, up_w, hc, out=x_out[s0:s1])
    return x_out, d_out


# ------------------------------------------------------------------ Router & MoE wrappers
def bf16_gemv_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    xc = x.contiguous()
    dt = torch.float32 if f32 else torch.bfloat16
    y = torch.empty((xc.shape[0], w.shape[0]), dtype=dt, device=xc.device) if out is None else out
    _load_ext().qwen4_bf16_gemv_rows_cuda(xc, w, y, bool(f32))
    return y


def route_softmax_topk8_shgate(x: torch.Tensor, w_cat: torch.Tensor, E: int = 256, norm_topk: bool = True):
    """Fused router + shared_gate (`w_cat [E+1, H] bf16`) -> `(ids [M, 8], wts [M, 8], shg [M])`."""
    xc = x.contiguous()
    M = int(xc.shape[0])
    ext = _load_ext()
    if M <= 64:
        lg, ids, wts, shg = get_route_ws(xc.device, M, E)
        ext.qwen4_bf16_gemv_rows_cuda(xc, w_cat, lg, True)
        ext.qwen4_softmax_topk8_shgate_cuda(lg, ids, wts, shg, int(E), bool(norm_topk))
        return ids, wts, shg
    lg = torch.nn.functional.linear(xc, w_cat)
    ids = torch.empty((M, 8), dtype=torch.int32, device=xc.device)
    wts = torch.empty((M, 8), dtype=torch.float32, device=xc.device)
    shg = torch.empty((M,), dtype=torch.float32, device=xc.device)
    ext.qwen4_softmax_topk8_shgate_cuda(lg, ids, wts, shg, int(E), bool(norm_topk))
    return ids, wts, shg


def qwen4_nvfp4_moe_decode(
    x_q: torch.Tensor, x_sf: torch.Tensor, x_rs: torch.Tensor,
    ids: torch.Tensor, wts: torch.Tensor, bank,
    shared_out: torch.Tensor | None = None,
    shg: torch.Tensor | None = None,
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
    _load_ext().qwen4_nvfp4_moe_decode_cuda(
        x_q, x_sf, x_rs, idx32.contiguous(), tw32.contiguous(),
        bank.w13, bank.w13_scale, bank.w13_scale_2,
        bank.w2, bank.w2_scale, bank.w2_scale_2,
        ex_cnt, ex_tok, ex_ms, active_ex, active_n,
        act_bf16, act_q, act_sf, act_rs, down_bf16,
        shared_out, shg, y,
    )
    return y


def qwen4_nvfp4_moe_prefill_fused(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
    shared_out: torch.Tensor, shg: torch.Tensor,
) -> torch.Tensor:
    """SM121a NVFP4 MoE prefill with fused gated shared_out gather-reduce."""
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

    tn = 128 if M > 2048 else 64
    tk2 = 256 if M <= 2048 else 128
    flashinfer.gemm.group_gemm_nvfp4_nt_groupwise(
        a_fp4, bank.w13, a_sf_swiz, w13_sw, m_indptr,
        alpha=alpha13, tile_m=128, tile_n=tn, tile_k=256, swap_ab=False, out=gu, out_dtype=torch.bfloat16,
    )

    mma.fi_swiglu_quant_nvfp4(
        gu, m_indptr, sf_m_offset, dst_ex_pos, act_fp4, act_sf_swiz,
        E, gs_act, 0.0, 0.0, bool(getattr(bank, "interleaved", False)),
    )

    flashinfer.gemm.group_gemm_nvfp4_nt_groupwise(
        act_fp4, bank.w2, act_sf_swiz, w2_sw, m_indptr,
        alpha=alpha2, tile_m=128, tile_n=tn, tile_k=tk2, swap_ab=False, out=down, out_dtype=torch.bfloat16,
    )

    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    _load_ext().qwen4_fi_gather_reduce_gated_shared_cuda(
        down, pair_to_dst, tw32.reshape(-1), shared_out.contiguous(), shg.contiguous(), out, int(K_top)
    )
    return out


# ------------------------------------------------------------------ GDN wrappers & fast blocked-16 WY prefill
def gdn_pre_multi(entries: torch.Tensor, conv_w: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, rows_max: int) -> None:
    _load_ext().qwen4_gdn_pre_multi_cuda(entries, conv_w, a_log, dt_bias, int(rows_max))


def gdn_pre_chunk(x, cs, w, ab, alog, dtb, l2_limit: int = 0):
    M, C = int(x.shape[0]), int(w.shape[0])
    H = int(alog.numel())
    y = torch.empty((M, C), dtype=torch.bfloat16, device=x.device)
    g = torch.empty((M, H), dtype=torch.float32, device=x.device)
    beta = torch.empty((M, H), dtype=torch.float32, device=x.device)
    _load_ext().qwen4_gdn_pre_chunk_cuda(x, cs, w, y, ab, alog, dtb, g, beta, int(l2_limit))
    return y, g, beta


if _HAVE_TRITON:

    @triton.jit
    def _mm_bf16x3(a, b):
        """Chained in-place accumulator bf16x3 TC matmul (~16 mantissa bits, 1/3 accumulator regs!)."""
        ah = a.to(tl.bfloat16)
        al = (a - ah.to(tl.float32)).to(tl.bfloat16)
        bh = b.to(tl.bfloat16)
        bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(ah, bh)
        acc = tl.dot(ah, bl, acc)
        return tl.dot(al, bh, acc)

    @triton.jit
    def _mm_bf16x3_acc(a, b, acc):
        """In-place accumulating bf16x3 TC matmul directly into existing FP32 accumulator `acc`."""
        ah = a.to(tl.bfloat16)
        al = (a - ah.to(tl.float32)).to(tl.bfloat16)
        bh = b.to(tl.bfloat16)
        bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(ah, bh, acc)
        acc = tl.dot(ah, bl, acc)
        return tl.dot(al, bh, acc)

    @triton.jit
    def _qwen4_gdn_intra_blocked16_kernel(
        K, V, G, BETA, UB, KCD,
        T, T_PAD, s_kt, s_kh, s_vt, s_vh, s_gt, s_gh,
        DK: tl.constexpr, DV: tl.constexpr, REP: tl.constexpr,
    ):
        """Exact blocked-16x16 triangular inversion + UT transform for C=64 GDN chunks."""
        h = tl.program_id(0)
        c = tl.program_id(1)
        hk = h // REP
        i64 = tl.arange(0, 64)
        rows = c * 64 + i64
        m = rows < T
        ok = tl.arange(0, DK)
        ov = tl.arange(0, DV)

        k = tl.load(K + rows[:, None] * s_kt + hk * s_kh + ok[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + rows[:, None] * s_vt + h * s_vh + ov[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        g = tl.load(G + rows * s_gt + h * s_gh, mask=m, other=0.0).to(tl.float32)
        beta = tl.load(BETA + rows * s_gt + h * s_gh, mask=m, other=0.0).to(tl.float32)

        gc = tl.cumsum(g, axis=0)
        kb = k * beta[:, None]
        vb = v * beta[:, None]

        lower = i64[:, None] >= i64[None, :]
        decay = tl.where(lower, tl.exp(tl.where(lower, gc[:, None] - gc[None, :], 0.0)), 0.0)
        A = -tl.dot(kb, tl.trans(k), input_precision="tf32") * decay
        A = tl.where(i64[:, None] > i64[None, :], A, 0.0)

        # Exact 16x16 block triangular inversion of L = I - A (4 diagonal blocks inverted in parallel in 15 steps!)
        blk_r = i64 // 16
        in_diag16 = blk_r[:, None] == blk_r[None, :]
        loc_r = i64 % 16
        D16 = tl.where(in_diag16, A, 0.0)
        for r in tl.static_range(1, 16):
            here = loc_r == r
            row_r = tl.where(here[:, None], D16, 0.0)
            vec = tl.sum(row_r, axis=0)
            upd = vec + tl.sum(vec[:, None] * D16, axis=0)
            D16 = tl.where(here[:, None] & in_diag16, upd[None, :], D16)
        inv16 = D16 + tl.where(i64[:, None] == i64[None, :], 1.0, 0.0)

        off32 = ((blk_r[:, None] == 1) & (blk_r[None, :] == 0)) | ((blk_r[:, None] == 3) & (blk_r[None, :] == 2))
        A_off32 = tl.where(off32, A, 0.0)
        T32 = tl.dot(inv16, tl.dot(A_off32, inv16, input_precision="tf32"), input_precision="tf32")
        inv32 = inv16 + tl.where(off32, T32, 0.0)

        off64 = (blk_r[:, None] >= 2) & (blk_r[None, :] < 2)
        A_off64 = tl.where(off64, A, 0.0)
        T64 = tl.dot(inv32, tl.dot(A_off64, inv32, input_precision="tf32"), input_precision="tf32")
        inv = inv32 + tl.where(off64, T64, 0.0)

        ub = tl.dot(inv, vb, input_precision="tf32")
        kcd = tl.dot(inv, kb * tl.exp(gc)[:, None], input_precision="tf32")
        tl.store(UB + h * T_PAD * DV + rows[:, None] * DV + ov[None, :], ub, mask=m[:, None])
        tl.store(KCD + h * T_PAD * DK + rows[:, None] * DK + ok[None, :], kcd, mask=m[:, None])

    @triton.jit
    def _qwen4_gdn_scan_kernel(
        Q, K, G, UB, KCD, OUT, S,
        T, T_PAD, NC, s_qt, s_qh, s_kt, s_kh, s_gt, s_gh, s_ot, s_oh,
        DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
        SCALE: tl.constexpr, REP: tl.constexpr,
    ):
        """High-accuracy bf16x3-state / tf32-output GDN recurrent chunk scan with in-place state update."""
        h = tl.program_id(0)
        hq = h // REP
        vbk = tl.program_id(1)
        i = tl.arange(0, 64)
        ok = tl.arange(0, DK)
        ov = vbk * BV + tl.arange(0, BV)
        sp = S + h * DK * DV + ok[:, None] * DV + ov[None, :]
        s = tl.load(sp)

        for c in range(NC):
            rows = c * 64 + i
            m = rows < T
            q = tl.load(Q + rows[:, None] * s_qt + hq * s_qh + ok[None, :], mask=m[:, None], other=0.0).to(tl.float32) * SCALE
            k = tl.load(K + rows[:, None] * s_kt + hq * s_kh + ok[None, :], mask=m[:, None], other=0.0).to(tl.float32)

            g = tl.load(G + rows * s_gt + h * s_gh, mask=m, other=0.0).to(tl.float32)
            gc = tl.cumsum(g, axis=0)
            u = tl.load(UB + h * T_PAD * DV + rows[:, None] * DV + ov[None, :], mask=m[:, None], other=0.0)
            kcd = tl.load(KCD + h * T_PAD * DK + rows[:, None] * DK + ok[None, :], mask=m[:, None], other=0.0)

            lower = i[:, None] >= i[None, :]
            decay = tl.where(lower, tl.exp(tl.where(lower, gc[:, None] - gc[None, :], 0.0)), 0.0)
            a = tl.dot(q, tl.trans(k), input_precision="tf32") * decay
            v_prime = _mm_bf16x3(kcd, s)
            v_new = u - v_prime
            inter = tl.dot(q * tl.exp(gc)[:, None], s, input_precision="tf32")
            o = tl.dot(a, v_new, inter, input_precision="tf32")
            tl.store(OUT + rows[:, None] * s_ot + h * s_oh + ov[None, :], o.to(tl.bfloat16), mask=m[:, None])

            g_last = tl.sum(tl.where(i == 63, gc, 0.0))
            s = _mm_bf16x3_acc(tl.trans(k * tl.exp(g_last - gc)[:, None]), v_new, s * tl.exp(g_last))
        tl.store(sp, s)


def gdn_wy_prefill_fast(
    y_qkv: torch.Tensor, key_dim: int, g: torch.Tensor, beta: torch.Tensor, S: torch.Tensor, rep: int,
    bv: int = 32, pre_l2: bool = False,
) -> torch.Tensor:
    """Fast blocked-16x16 bf16x3 GDN WY chunk prefill (static workspace, in-place S)."""
    M = int(y_qkv.shape[0])
    H, Dk, Dv = int(S.shape[-3]), int(S.shape[-2]), int(S.shape[-1])
    Hk = H // rep
    dev = _norm_dev(y_qkv.device)
    nc = (M + 63) // 64
    t_pad = nc * 64
    key = (dev, H, Dk, Dv)
    ws = _GDN_WY_WS.get(key)
    if ws is None or ws[0].shape[1] < t_pad:
        cap_t = max(4096, t_pad)
        ws = _GDN_WY_WS[key] = (
            torch.empty((H, cap_t, Dv), dtype=torch.float32, device=dev),
            torch.empty((H, cap_t, Dk), dtype=torch.float32, device=dev),
        )
    ub = ws[0].view(-1)[:H * t_pad * Dv].view(H, t_pad, Dv)
    kcd = ws[1].view(-1)[:H * t_pad * Dk].view(H, t_pad, Dk)
    out = torch.empty((M, H, Dv), dtype=torch.bfloat16, device=dev)

    if not pre_l2:
        qk = y_qkv[:, :2 * key_dim].view(M, 2 * Hk, Dk)
        qk_f = qk.float()
        qk.copy_((qk_f * torch.rsqrt((qk_f * qk_f).sum(dim=-1, keepdim=True) + 1e-6)).to(qk.dtype))
    q = y_qkv[:, :key_dim].view(M, Hk, Dk)
    k = y_qkv[:, key_dim:2 * key_dim].view(M, Hk, Dk)
    v = y_qkv[:, 2 * key_dim:2 * key_dim + H * Dv].view(M, H, Dv)
    gg = g.view(M, H).contiguous()
    bb = beta.view(M, H).contiguous()
    eff_bv = 64 if Dv >= 64 else min(32, bv)
    _qwen4_gdn_intra_blocked16_kernel[(H, nc)](
        k, v, gg, bb, ub, kcd,
        M, t_pad, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        gg.stride(0), gg.stride(1),
        DK=Dk, DV=Dv, REP=rep, num_warps=8,
    )
    _qwen4_gdn_scan_kernel[(H, Dv // eff_bv)](
        q, k, gg, ub, kcd, out, S,
        M, t_pad, nc, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        gg.stride(0), gg.stride(1), out.stride(0), out.stride(1),
        DK=Dk, DV=Dv, BV=eff_bv, SCALE=Dk ** -0.5, REP=rep,
        num_warps=4, num_stages=1,
    )
    return out


# ------------------------------------------------------------------ QSA wrappers
def qsa_prep_chunk(
    qkv: torch.Tensor, iqk: torch.Tensor,
    qw: torch.Tensor, kw: torch.Tensor, qln: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    kc: torch.Tensor, vc: torch.Tensor, ikc: torch.Tensor,
    L: int, delta: int, ioff: int, hq: int, hk: int, nhi: int, dense_end: int, eps: float, mrope: bool,
):
    M = int(qkv.shape[0])
    q_out = torch.empty((M, hq, 256), dtype=torch.bfloat16, device=qkv.device)
    iq_out = torch.empty((M - dense_end, nhi, 128), dtype=torch.bfloat16, device=qkv.device) if dense_end < M else None
    _load_ext().qwen4_qsa_prep_chunk_cuda(
        qkv, iqk, qw, kw, qln, cos, sin, q_out, kc, vc, ikc, iq_out,
        int(L), int(delta), int(ioff), int(hq), int(hk), int(nhi), int(dense_end), float(eps), bool(mrope)
    )
    return q_out, iq_out


if _HAVE_TRITON:

    @triton.jit
    def _qsa_pf_blk4_split_kernel(
        Q, K, V, SEL_BLK, Q_VIS, CB, PM, PL, PACC, OUT,
        s_kh, s_kn, s_vh, s_vn,
        SCALE_LOG2: tl.constexpr, D: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
        NB_BLK: tl.constexpr, BN_BLK: tl.constexpr, NS: tl.constexpr, CHUNK_BLK: tl.constexpr,
        DIRECT_OUT: tl.constexpr,
    ):
        """Block-4 L2-split sparse QSA prefill attention (DIRECT_OUT when NS=1 -> zero PACC/combine!)."""
        t = tl.program_id(0)
        kvh = tl.program_id(1)
        sp = tl.program_id(2)
        rows = tl.arange(0, 16)
        rmask = rows < 8
        qh = kvh * 8 + rows
        od = tl.arange(0, D)
        q = tl.load(Q + (t * HQ + qh[:, None]) * D + od[None, :], mask=rmask[:, None], other=0.0)

        m_i = tl.full([16], -1e38, dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
        acc = tl.zeros([16, D], dtype=tl.float32)

        u4 = tl.arange(0, 4)
        ob = tl.arange(0, BN_BLK)
        b_start = sp * CHUNK_BLK
        b_end = tl.minimum(b_start + CHUNK_BLK, NB_BLK)
        for b0 in range(b_start, b_end, BN_BLK):
            blks = tl.load(SEL_BLK + t * NB_BLK + b0 + ob)
            toks = (blks[:, None] * 4 + u4[None, :]).reshape(BN_BLK * 4)
            k = tl.load(K + kvh * s_kh + toks[:, None] * s_kn + od[None, :])
            s = tl.dot(q, tl.trans(k)) * SCALE_LOG2
            s = tl.where(rmask[:, None], s, -1e38)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + kvh * s_vh + toks[:, None] * s_vn + od[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        if sp == NS - 1:
            vis = tl.load(Q_VIS + t)
            cb = tl.load(CB + t)
            t0 = cb * 4
            n_tail = vis - t0
            if n_tail > 0:
                ot = tl.arange(0, 16)
                cm = ot < n_tail
                toks = tl.where(cm, t0 + ot, 0)
                k = tl.load(K + kvh * s_kh + toks[:, None] * s_kn + od[None, :], mask=cm[:, None], other=0.0)
                s = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                s = tl.where(rmask[:, None] & cm[None, :], s, -1e38)
                m_new = tl.maximum(m_i, tl.max(s, 1))
                p = tl.where(rmask[:, None] & cm[None, :], tl.exp2(s - m_new[:, None]), 0.0)
                alpha = tl.exp2(m_i - m_new)
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(V + kvh * s_vh + toks[:, None] * s_vn + od[None, :], mask=cm[:, None], other=0.0)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
                m_i = m_new

        if DIRECT_OUT:
            den = tl.where(l_i == 0.0, 1.0, l_i)
            o = (acc / den[:, None]).to(tl.bfloat16)
            tl.store(OUT + (t * HQ + qh[:, None]) * D + od[None, :], o, mask=rmask[:, None])
        else:
            r8 = tl.arange(0, 16)
            base = ((t * HK + kvh) * NS + sp) * 8 + r8
            tl.store(PM + base, m_i, mask=rmask, eviction_policy="evict_first")
            tl.store(PL + base, l_i, mask=rmask, eviction_policy="evict_first")
            tl.store(
                PACC + base.to(tl.int64)[:, None] * D + od[None, :],
                acc.to(tl.bfloat16),
                mask=rmask[:, None],
                eviction_policy="evict_first",
            )

    @triton.jit
    def _qsa_pf_blk4_combine_kernel(
        PM, PL, PACC, OUT,
        D: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, NS: tl.constexpr,
    ):
        t = tl.program_id(0)
        qh = tl.program_id(1)
        kvh = qh // 8
        r = qh % 8
        od = tl.arange(0, D)
        b0 = (t * HK + kvh) * NS * 8 + r
        mx = tl.load(PM + b0)
        for s in tl.static_range(1, NS):
            mx = tl.maximum(mx, tl.load(PM + b0 + s * 8))
        num = tl.zeros([D], dtype=tl.float32)
        den = 0.0
        for s in tl.static_range(0, NS):
            w = tl.exp2(tl.load(PM + b0 + s * 8) - mx)
            num = num + tl.load(PACC + (b0 + s * 8).to(tl.int64) * D + od).to(tl.float32) * w
            den = den + tl.load(PL + b0 + s * 8) * w
        o = num / tl.where(den == 0.0, 1.0, den)
        tl.store(OUT + (t * HQ + qh) * D + od, o.to(tl.bfloat16))


def qsa_sparse_prefill(
    q_sp: torch.Tensor, iq_sp: torch.Tensor,
    pool: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
    L: int, dense_end: int, b_new: int, ratio: int = 4, tile: int = 0,
) -> torch.Tensor:
    """Fast L2-resident sparse QSA prefill: fused SM121a score + 2-pass radix top-512 + adaptive L2-split Triton FA."""
    n_sp = int(q_sp.shape[0])
    dev = q_sp.device
    if tile <= 0:
        max_tile = max(64, min(512, (16 * 1024 * 1024) // max(1, b_new * 4)))
        tile = max(64, (max_tile // 64) * 64)
    q_vis_all = torch.arange(L + dense_end + 1, L + dense_end + n_sp + 1, device=dev, dtype=torch.int32)
    comp_blk_all = torch.div(q_vis_all, ratio, rounding_mode="floor")
    sel_all = torch.empty((n_sp, 512), dtype=torch.int32, device=dev)
    ext = _load_ext()
    iq_c = iq_sp.contiguous()
    for s0 in range(0, n_sp, tile):
        s1 = min(s0 + tile, n_sp)
        nt = s1 - s0
        sc = get_qsa_pf_ws(dev, nt, b_new)
        cb_t = comp_blk_all[s0:s1]
        ext.qwen4_qsa_score_prefill_cuda(iq_c[s0:s1], pool, cb_t, sc)
        ext.qwen4_qsa_topk_blocks_cuda(sc, cb_t, sel_all[s0:s1])

    out = torch.empty_like(q_sp)
    qc = q_sp.contiguous()
    # Keep each split's active KV slice <= 16 MiB (fits inside GB10's 24 MiB L2 cache!)
    if b_new <= 4096:
        ns = 1
    elif b_new <= 8192:
        ns = 2
    elif b_new <= 16384:
        ns = 4
    elif b_new <= 32768:
        ns = 8
    else:
        ns = 16
    cblk = 512 // ns
    scale_log2 = (256.0 ** -0.5) * 1.4426950408889634
    if ns == 1:
        dummy_f = torch.empty((1,), dtype=torch.float32, device=dev)
        dummy_b = torch.empty((1,), dtype=torch.bfloat16, device=dev)
        _qsa_pf_blk4_split_kernel[(n_sp, 2, 1)](
            qc, kc, vc, sel_all, q_vis_all, comp_blk_all, dummy_f, dummy_f, dummy_b, out,
            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
            SCALE_LOG2=scale_log2, D=256, HQ=16, HK=2, NB_BLK=512, BN_BLK=8, NS=1, CHUNK_BLK=512,
            DIRECT_OUT=True, num_warps=4, num_stages=3,
        )
        return out
    pm = torch.empty((n_sp * 2 * ns * 8,), dtype=torch.float32, device=dev)
    pl = torch.empty_like(pm)
    pacc = torch.empty((pm.shape[0], 256), dtype=torch.bfloat16, device=dev)
    _qsa_pf_blk4_split_kernel[(n_sp, 2, ns)](
        qc, kc, vc, sel_all, q_vis_all, comp_blk_all, pm, pl, pacc, out,
        kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        SCALE_LOG2=scale_log2, D=256, HQ=16, HK=2, NB_BLK=512, BN_BLK=8, NS=ns, CHUNK_BLK=cblk,
        DIRECT_OUT=False, num_warps=4, num_stages=3,
    )
    _qsa_pf_blk4_combine_kernel[(n_sp, 16)](
        pm, pl, pacc, out, D=256, HQ=16, HK=2, NS=ns, num_warps=4,
    )
    return out


def qsa_scores_decode(iq: torch.Tensor, pool: torch.Tensor, own: torch.Tensor, qctl: torch.Tensor, NB: int, out=None):
    M = int(iq.shape[0])
    sc = torch.empty((M, NB), dtype=torch.float32, device=iq.device) if out is None else out
    _load_ext().qwen4_qsa_scores_decode_cuda(iq, pool, own, qctl, sc)
    return sc


# ------------------------------------------------------------------ DFlash2 wrappers
def nvfp4_linear_ldg(
    x: torch.Tensor, w_q: torch.Tensor, w_sf: torch.Tensor, w_rs: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    xc = x.contiguous()
    M, K = int(xc.shape[0]), int(xc.shape[1])
    N = int(w_q.shape[0])
    y = torch.empty((M, N), dtype=torch.bfloat16, device=xc.device) if out is None else out
    if M == 0:
        return y
    if K == 2048 and M <= 64:
        _, nv4 = quant_2048_fp8_nv4(xc, want_fp8=False, want_nv4=True)
        xq, xsf, xrs = nv4
    else:
        from tools.k_sm121_mma import quant_nvfp4_rows_cuda
        xq, xsf, xrs = quant_nvfp4_rows_cuda(xc)
    _load_ext().qwen4_nvfp4_linear_ldg_cuda(xq, xsf, xrs, w_q, w_sf, w_rs, y)
    return y


def dflash2_conv_prep_fp8(x: torch.Tensor, coef: torch.Tensor, base: torch.Tensor, y_fp8: torch.Tensor, s_fp8: torch.Tensor, blk: int) -> None:
    _load_ext().dflash2_conv_prep_fp8_cuda(x, coef, base, y_fp8, s_fp8, int(blk))


def dflash2_conv_finish_add_rms(
    x: torch.Tensor, coef: torch.Tensor, base: torch.Tensor, h_res: torch.Tensor,
    w_norm: torch.Tensor | None, h_out: torch.Tensor, y_norm: torch.Tensor | None, blk: int, eps: float
) -> None:
    _load_ext().dflash2_conv_finish_add_rms_cuda(x, coef, base, h_res, w_norm, h_out, y_norm, int(blk), float(eps))


def dflash2_rms_2048(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, eps: float) -> None:
    _load_ext().dflash2_rms_2048_cuda(x, w, y, float(eps))


def dflash2_qk_norm_rope(
    qkv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    q_out: torch.Tensor, bk_out: torch.Tensor, bv_out: torch.Tensor, B: int, blk: int, Hq: int, Hk: int, eps: float
) -> None:
    _load_ext().dflash2_qk_norm_rope_cuda(qkv, qw, kw, cos, sin, q_out, bk_out, bv_out, int(B), int(blk), int(Hq), int(Hk), float(eps))


def dflash2_topk16_select_greedy(
    logits: torch.Tensor, anchors: torch.Tensor, h_proj: torch.Tensor,
    pred_cb: torch.Tensor, succ_cb: torch.Tensor, ws: dict[str, torch.Tensor],
    B: int, S: int, out_mult: float, softcap: float
) -> torch.Tensor:
    _load_ext().dflash2_topk16_select_greedy_cuda(
        logits, anchors, h_proj, pred_cb, succ_cb,
        ws["part_v"], ws["part_i"], ws["vals_k"], ws["cand_ids"], ws["sel_out"],
        int(B), int(S), float(out_mult), float(softcap)
    )
    return ws["sel_out"]


if _HAVE_TRITON:

    @triton.jit
    def _qwen4_hc_mix_up_kernel(
        A, N_ptr, W, OUT,
        M, H, R,
        s_am, s_nm, s_wn, s_om,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        """Fused chunk HC up-projection + sigmoid*n + 4-stream mean (zero `[M, 4H]` intermediate)."""
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        mm = rm < M
        mn = rn < H
        acc_x = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(4):
            row_w = s * H + rn
            u = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, R, BK):
                rk = k0 + tl.arange(0, BK)
                mk = rk < R
                a_blk = tl.load(A + rm[:, None] * s_am + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0).to(tl.bfloat16)
                w_blk = tl.load(W + row_w[:, None] * s_wn + rk[None, :], mask=mn[:, None] & mk[None, :], other=0.0).to(tl.bfloat16)
                u = tl.dot(a_blk, tl.trans(w_blk), u)
            sig_u = tl.sigmoid(u.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            n_blk = tl.load(N_ptr + rm[:, None] * s_nm + (s * H + rn)[None, :], mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float32)
            acc_x += sig_u * n_blk
        out_blk = (acc_x * 0.25).to(tl.bfloat16)
        tl.store(OUT + rm[:, None] * s_om + rn[None, :], out_blk, mask=mm[:, None] & mn[None, :])


def hc_mix_up_chunk(a: torch.Tensor, n: torch.Tensor, wu: torch.Tensor, hc: int) -> torch.Tensor:
    """Fast chunk HC up-mix: Triton fused TC kernel on CUDA bf16 (`hc == 4`), else torch."""
    M = int(a.shape[0])
    H = int(n.shape[1]) // hc
    R = int(a.shape[1])
    if _HAVE_TRITON and a.is_cuda and a.dtype == torch.bfloat16 and n.dtype == torch.bfloat16 and hc == 4 and R >= 16:
        ac = a.contiguous()
        nc = n.contiguous()
        wc = wu.contiguous()
        out = torch.empty((M, H), dtype=torch.bfloat16, device=a.device)
        BM, BN, BK = 64, 64, 64
        grid = ((M + BM - 1) // BM, (H + BN - 1) // BN)
        _qwen4_hc_mix_up_kernel[grid](
            ac, nc, wc, out, M, H, R,
            ac.stride(0), nc.stride(0), wc.stride(0), out.stride(0),
            BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=2,
        )
        return out
    u = torch.nn.functional.linear(a, wu.to(a.dtype))
    return (torch.sigmoid(u.float()) * n.float()).view(M, hc, H).mean(1).to(a.dtype)
