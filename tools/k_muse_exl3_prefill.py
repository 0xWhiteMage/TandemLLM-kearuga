"""SM121a Muse-owned FP8 E4M3 prefill kernels for EXL3 (`mul1 -> E4M3`) and NVFP4 attention.

EXL3 `mul1` exact fixed-scale property:
  Across all 65,536 16-bit trellis windows, `Wi in [-3.453125, +3.34765625]`, so
  `Wi * 128.0 in [-442.0, +428.5] <= 448.0` (exact E4M3 finite range, exact inverse `1/128.0`,
  zero weight-side amax reduction, halves slab memory `50.33 -> 25.16 GB`).

NVFP4 attention prefill:
  Pre-converts `qkv_gate` & `o_proj` (`4.43 GB` total across 52 layers) once to row-wise scaled
  E4M3 (`[N, K]`, `w_scale [1, N]`) and runs `torch._scaled_mm` (~170-190 TFLOPS vs ~83 TFLOPS BF16).
"""

from __future__ import annotations

import functools
import os
import sys

import torch

from tools import exl3_linear as X
from tools import gpu as _gpu

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

RSQRT128_F = 0.08838834764831845
INV128_F = 1.0 / 128.0
SLAB_N_FP8 = 19968  # Exact single-slab fit for Muse MLP `gate`/`up` (`19968`) and `qkv_gate`/`o_proj`!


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
    _ensure_toolchain_on_path()
    from engine import native_build as nb
    cu = nb.source(__file__, "prefill_fp8.cu")
    cpp = nb.source(__file__, "prefill_fp8.cpp")
    tag = nb.tag(cpp, cu)
    return nb.load(
        f"muse_exl3_prefill_fp8_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[cu],
        functions=[
            "muse_exl3_recon_fp8",
            "muse_exl3_rot_in_fp8",
            "muse_exl3_swiglu_rot_in_fp8",
            "muse_exl3_rot_out_bf16",
            "muse_exl3_mlp_bridge_fp8",
        ],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("exl3_linear")],
        verbose=False,
    )


if HAVE_TRITON:
    RSQRT128 = tl.constexpr(RSQRT128_F)
    RSQRT128_DIV128 = tl.constexpr(RSQRT128_F * INV128_F)

    @triton.jit
    def _wht_stage(x, R: tl.constexpr, H: tl.constexpr):
        x = tl.reshape(x, (R, 2, H))
        x = tl.permute(x, (0, 2, 1))
        a, b = tl.split(x)
        x = tl.join(a + b, a - b)
        return tl.permute(x, (0, 2, 1))

    @triton.jit
    def _wht128_rows(x, BM: tl.constexpr, BN: tl.constexpr):
        R: tl.constexpr = BM * (BN // 128)
        x = tl.reshape(x, (R * 64, 2))
        a, b = tl.split(x)
        x = tl.join(a + b, a - b)
        x = _wht_stage(x, R * 32, 2)
        x = _wht_stage(x, R * 16, 4)
        x = _wht_stage(x, R * 8, 8)
        x = _wht_stage(x, R * 4, 16)
        x = _wht_stage(x, R * 2, 32)
        x = _wht_stage(x, R, 64)
        return tl.reshape(x, (BM, BN))

    @triton.jit
    def _slab_rot_fp8_kernel(
        A, B_COL, ROW_SCALE, SV, C,
        M, N, K, s_am, s_bn, s_cm,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
        OUT_F32: tl.constexpr,
    ):
        """Fused FP8 E4M3 GEMM (`A [M, K] @ B_COL [N, K]^T`) + WHT128 + `row_scale/128` + `svh`."""
        pid = tl.program_id(0)
        npm = tl.cdiv(M, BM)
        npn = tl.cdiv(N, BN)
        gid = pid // (GROUP * npn)
        fm = gid * GROUP
        gs = min(npm - fm, GROUP)
        pm = fm + (pid % gs)
        pn = (pid % (GROUP * npn)) // gs
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mm = rm[:, None] < M
        a_ptrs = A + rm[:, None] * s_am + rk[None, :]
        b_ptrs = B_COL + rn[:, None] * s_bn + rk[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(0, K, BK):
            x = tl.load(a_ptrs, mask=mm, other=0.0)
            y = tl.load(b_ptrs)
            acc = tl.dot(x, tl.trans(y), acc)
            a_ptrs += BK
            b_ptrs += BK
        v = _wht128_rows(acc, BM, BN)
        rs = tl.load(ROW_SCALE + rm, mask=rm < M, other=0.0)
        sv = tl.load(SV + rn).to(tl.float32)
        r = v * (rs[:, None] * RSQRT128_DIV128) * sv[None, :]
        if OUT_F32:
            tl.store(C + rm[:, None] * s_cm + rn[None, :], r, mask=mm)
        else:
            tl.store(C + rm[:, None] * s_cm + rn[None, :], r.to(tl.bfloat16), mask=mm)

    @triton.jit
    def _quant_fp8_rowwise_kernel(
        X, X8, SCALE,
        s_xm, s_x8m,
        K: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """1-launch per-row BF16 -> FP8 E4M3 quantization (`scale[m] = amax / 448.0`)."""
        m = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K).to(tl.int64)
        mask = offs < K
        xf = tl.load(X + m * s_xm + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(xf), axis=0)
        sc = tl.maximum(amax, 1e-6) / 448.0
        q = tl.clamp(xf / sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(X8 + m * s_x8m + offs, q, mask=mask)
        tl.store(SCALE + m, sc)


# ------------------------------------------------------------------ EXL3 FP8 Prefill API
def recon_fp8_slab(w, n0: int, n1: int) -> torch.Tensor:
    """Reconstruct EXL3 trellis columns `[n0, n1)` directly into `[n1-n0, K]` `float8_e4m3fn` (scale=128)."""
    wi8 = torch.empty((n1 - n0, w.K), dtype=torch.float8_e4m3fn, device=w.device)
    _cuda_ext().muse_exl3_recon_fp8(w.t, wi8, int(w.kb), int(n0))
    return wi8


def rot_in_fp8(x: torch.Tensor, w) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused WHT128 input rotation + per-row FP8 E4M3 quantization -> `(xh8 [G, M, K], row_scale [G, M])`."""
    M = int(x.shape[0])
    G = int(w.suh.shape[0])
    if x.stride(1) != 1 or x.stride(0) % 4 or x.data_ptr() % 8:
        x = x.contiguous()
        if x.data_ptr() % 8:
            x = x.clone()
    xh8 = torch.empty((G, M, w.K), dtype=torch.float8_e4m3fn, device=x.device)
    rsc = torch.empty((G, M), dtype=torch.float32, device=x.device)
    _cuda_ext().muse_exl3_rot_in_fp8(x, w.suh, xh8, rsc)
    return xh8, rsc


def swiglu_rot_in_fp8(gu: torch.Tensor, w_down) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch exact Muse SwiGLU + WHT128 + per-row FP8 E4M3 -> `(xh8 [1, M, I], row_scale [1, M])`."""
    M = int(gu.shape[0])
    if gu.stride(1) != 1 or gu.stride(0) % 4 or gu.data_ptr() % 8:
        gu = gu.contiguous()
        if gu.data_ptr() % 8:
            gu = gu.clone()
    xh8 = torch.empty((1, M, w_down.K), dtype=torch.float8_e4m3fn, device=gu.device)
    rsc = torch.empty((1, M), dtype=torch.float32, device=gu.device)
    _cuda_ext().muse_exl3_swiglu_rot_in_fp8(gu, w_down.suh, xh8, rsc)
    return xh8, rsc


def slab_rot_fp8(
    a_fp8: torch.Tensor,
    b_col_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    *,
    bm: int = 128,
    bn: int = 128,
    bk: int = 64,
    num_warps: int = 8,
    num_stages: int = 3,
) -> torch.Tensor:
    """Fused Triton FP8 E4M3 slab GEMM + WHT128 + `row_scale/128` + `svh` -> `out`."""
    M, K = a_fp8.shape
    N = b_col_fp8.shape[0]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _slab_rot_fp8_kernel[grid](
        a_fp8, b_col_fp8, row_scale, svh, out,
        M, N, K, a_fp8.stride(0), b_col_fp8.stride(0), out.stride(0),
        BM=bm, BN=bn, BK=bk, GROUP=8, OUT_F32=(out.dtype == torch.float32),
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


_SCALAR_CACHE: dict[tuple[str, float], torch.Tensor] = {}


def _scalar_f32(device: torch.device, val: float) -> torch.Tensor:
    key = (str(device), float(val))
    t = _SCALAR_CACHE.get(key)
    if t is None:
        t = torch.tensor([float(val)], dtype=torch.float32, device=device)
        _SCALAR_CACHE[key] = t
    return t


def scaled_mm_rot_fp8(
    a_fp8: torch.Tensor,
    b_col_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    *,
    strip_m: int = 4096,
) -> torch.Tensor:
    """196-200 TFLOPS tensor-wise `torch._scaled_mm` + exact per-row `row_scale` inside `rot_out_bf16`."""
    M = int(a_fp8.shape[0])
    dev = a_fp8.device
    s_one = _scalar_f32(dev, 1.0)
    s_inv = _scalar_f32(dev, INV128_F)
    b_t = b_col_fp8.T
    if M <= strip_m:
        yp = torch._scaled_mm(a_fp8, b_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        _cuda_ext().muse_exl3_rot_out_bf16(yp, row_scale, svh, out)
        return out
    for m0 in range(0, M, strip_m):
        m1 = min(M, m0 + strip_m)
        yp = torch._scaled_mm(a_fp8[m0:m1], b_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        _cuda_ext().muse_exl3_rot_out_bf16(yp, row_scale[m0:m1].contiguous(), svh, out[m0:m1])
    return out


def exl3_prefill_fp8(
    x: torch.Tensor | None,
    w,
    *,
    xh8: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    backend: str = "cublas",
    slab_n: int = SLAB_N_FP8,
) -> torch.Tensor:
    """End-to-end direct `mul1 -> FP8 E4M3` EXL3 prefill (`196-200 TFLOPS` tensor-wise GEMM + per-row scale)."""
    if xh8 is None:
        assert x is not None
        M = int(x.shape[0])
        xh8, row_scale = rot_in_fp8(x, w)
    else:
        assert row_scale is not None
        M = int(xh8.shape[1])
    odt = torch.float32 if w.out_fp32 else torch.bfloat16
    if out is None:
        out = torch.empty((M, w.N), dtype=odt, device=xh8.device)
    segs = list(X.segments(w, slab_n))
    for g, n0, n1 in segs:
        wi8 = recon_fp8_slab(w, n0, n1)
        if backend == "triton" or odt == torch.float32:
            slab_rot_fp8(xh8[g], wi8, row_scale[g], w.svh[n0:n1], out[:, n0:n1])
        else:
            scaled_mm_rot_fp8(xh8[g], wi8, row_scale[g], w.svh[n0:n1], out[:, n0:n1])
    return out


def exl3_mlp_fused_prefill_fp8(
    x: torch.Tensor,
    w_gu,
    w_down,
    *,
    strip_m: int = 4096,
) -> torch.Tensor:
    """Zero-`gu` fused EXL3 FP8 MLP prefill across `M` (`4096`..`16384`): reconstructs `gate/up/down` FP8 slabs ONCE."""
    M = int(x.shape[0])
    I = int(w_down.K)
    dev = x.device
    out = torch.empty((M, w_down.N), dtype=torch.bfloat16, device=dev)
    wi8_g = recon_fp8_slab(w_gu, 0, I)
    wi8_u = recon_fp8_slab(w_gu, I, 2 * I)
    wi8_d = recon_fp8_slab(w_down, 0, w_down.N)
    s_one = _scalar_f32(dev, 1.0)
    s_inv = _scalar_f32(dev, INV128_F)
    svg = w_gu.svh[:I].contiguous()
    svu = w_gu.svh[I:2 * I].contiguous()
    suh_d = w_down.suh[0].contiguous()
    svh_d = w_down.svh
    ext = _cuda_ext()
    for m0 in range(0, M, strip_m):
        m1 = min(M, m0 + strip_m)
        ms = m1 - m0
        xh8_gu, rsc_gu = rot_in_fp8(x[m0:m1], w_gu)
        yp_g = torch._scaled_mm(xh8_gu[0], wi8_g.T, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        yp_u = torch._scaled_mm(xh8_gu[1], wi8_u.T, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        xh8_d = torch.empty((ms, I), dtype=torch.float8_e4m3fn, device=dev)
        rsc_d = torch.empty((ms,), dtype=torch.float32, device=dev)
        ext.muse_exl3_mlp_bridge_fp8(yp_g, yp_u, rsc_gu[0].contiguous(), rsc_gu[1].contiguous(), svg, svu, suh_d, xh8_d, rsc_d)
        yp_d = torch._scaled_mm(xh8_d, wi8_d.T, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        ext.muse_exl3_rot_out_bf16(yp_d, rsc_d, svh_d, out[m0:m1])
    return out


def exl3_swiglu_down_prefill_fp8(
    gu: torch.Tensor,
    w_down,
    *,
    strip_m: int = 4096,
) -> torch.Tensor:
    """Reconstruct `w_down` FP8 slab ONCE across `M` (up to `16384` in `prefill_window=4`) and fuse SwiGLU+rot_in."""
    M = int(gu.shape[0])
    out = torch.empty((M, w_down.N), dtype=torch.bfloat16, device=gu.device)
    wi8 = recon_fp8_slab(w_down, 0, w_down.N)
    for m0 in range(0, M, strip_m):
        m1 = min(M, m0 + strip_m)
        xh8, rsc = swiglu_rot_in_fp8(gu[m0:m1], w_down)
        scaled_mm_rot_fp8(xh8[0], wi8, rsc[0], w_down.svh, out[m0:m1])
    return out


# ------------------------------------------------------------------ NVFP4 Row-Wise FP8 Attention Prefill API
def quantize_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch Triton per-row BF16 -> FP8 E4M3 quantization -> `(x_fp8 [M, K], x_scale [M, 1])`."""
    M, K = x.shape
    xc = x if (x.stride(1) == 1 and x.dtype == torch.bfloat16) else x.to(torch.bfloat16).contiguous()
    x8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=xc.device)
    sc = torch.empty((M, 1), dtype=torch.float32, device=xc.device)
    if M == 0:
        return x8, sc
    _quant_fp8_rowwise_kernel[(M,)](
        xc, x8, sc, xc.stride(0), x8.stride(0),
        K=K, BLOCK_K=triton.next_power_of_2(K), num_warps=8,
    )
    return x8, sc


def prepare_nvfp4_fp8_cache(w) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-convert a `MuseNVFP4Weight` once to row-wise scaled FP8 E4M3 (`w_fp8_T [K, N]`, `w_scale_T [1, N]`)."""
    cached = getattr(w, "_fp8_prefill_cache", None)
    if cached is not None:
        return cached
    wf = w.dequant(torch.float32)  # [N, K]
    w_sc = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0  # [N, 1]
    w_fp8 = (wf / w_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()  # [N, K]
    cached = (w_fp8.T, w_sc.T.contiguous(), w_fp8)
    w._fp8_prefill_cache = cached
    return cached


def nvfp4_attn_prefill_fp8(x: torch.Tensor, w, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Cached row-wise FP8 E4M3 prefill GEMM (`174-187 TFLOPS` via M=1024 stripping on K>4096)."""
    M = int(x.shape[0])
    x8, x_sc = quantize_fp8_rowwise(x)
    w_fp8_t, w_sc_t, _ = prepare_nvfp4_fp8_cache(w)
    # SM121a cuBLASLt row-wise FP8 drops from 187 -> 87 TF at M=4096 when K > 4096, and past M=4096 on K=4096.
    strip_m = 1024 if w.K > 4096 else 4096
    if M > strip_m:
        res = torch.empty((M, w.N), dtype=torch.bfloat16, device=x.device) if out is None else out
        for m0 in range(0, M, strip_m):
            m1 = min(M, m0 + strip_m)
            torch._scaled_mm(
                x8[m0:m1], w_fp8_t, scale_a=x_sc[m0:m1], scale_b=w_sc_t,
                out_dtype=torch.bfloat16, out=res[m0:m1],
            )
        return res
    y = torch._scaled_mm(x8, w_fp8_t, scale_a=x_sc, scale_b=w_sc_t, out_dtype=torch.bfloat16)
    return y if out is None else out.copy_(y)
