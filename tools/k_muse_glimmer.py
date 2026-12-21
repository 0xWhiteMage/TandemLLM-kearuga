"""SM121a (Blackwell GB10) CUDA & Triton kernels for Muse Glimmer 1.5 (`muse_glimmer`).

Self-contained compilation unit (`tools/k_muse_glimmer.py` + `tools/csrc/k_muse_glimmer/`) with zero
modifications to existing family kernels (all 16 existing `GOLDEN_FP4` hashes remain frozen):

  - ModelOpt NVFP4 `static_w4a4` MLP: FlashInfer CUTLASS SM120/SM121 `mm_fp4` (`fp4_quantize` +
    fused `silu_and_mul_nvfp4_quantize`) with `M_strip=512` chunking for `down_proj` prefill (`M > 1024`)
    eliminating the `M=4096` L2/tactic cliff (`225 TFLOPS` vs `122 TFLOPS`).
  - ModelOpt NVFP4 strict `W4A16`:
      * `M <= 32`: dedicated SM121a CUDA register-direct `muse_lm_head.cu` (`cvt.rn.f16x2.e2m1x2` +
        `mma.m16n8k16`, constant `WK=16` summation order -> bitwise `M=1 == M=K` row invariance,
        `210-234 GB/s`, true FP32 + fused `output_multiplier`/`softcap` epilogue for `lm_head`).
      * `32 < M <= 1024`: hardware-decoded Triton v2 W4A16 (`OUT_F32` or `BF16`, `~145-190 GB/s`).
      * `M > 1024` (BF16 prefill): fast Triton NVFP4 unpack + cuBLAS BF16 GEMM (`81-85 TFLOPS`).
  - Fused Muse norms/residuals/SwiGLU/embed-norm (`pow` weightless, centered `rsqrt` `1e-5`/`1e-8`,
    uncentered `pow` final norm) — 1-launch Triton, bitwise row-invariant, CUDA-graph safe.
  - Fused 16:1 GQA attention (`32Q/2KV D=128`):
      * `attn_prep_cuda`: 1-launch QK-norm (`* 3.87`) + NeoX RoPE + KV scatter (zero host syncs).
      * `attn_rows_cuda`: multi-row (`G=4`, `BM_Q=64`) Tensor-Core split-K attention for both
        SWA-2048 ring+scratch and Global NoPE, bitwise row-invariant, fused `sigmoid(gate)` combine.
      * `attn_swa_chunk_cuda`: O(T * 2048) FlashAttention-2 style Triton SWA-2048 prefill (constant
        latency even at `L=256k`), fused `sigmoid(gate)`.
      * `attn_global_chunk_cuda`: PyTorch FlashAttention `enable_gqa=True` (`87-90 TFLOPS` up to `256k`).
  - Fast DFlash-2 assistant kernels: Qwen3 RMSNorm, block-local 2-tap grouped causal conv, QK-RoPE,
    and 1-launch packed multi-lane bidirectional+SWA-2048 Triton attention (100% CUDA-graph safe).
"""

from __future__ import annotations

import functools
import math
import os
import sys

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

from tools import gpu as _gpu

#: Fixed split-K chunk size (keys per split) for Global NoPE decode/verify attention up to 262k.
SPLIT_KV = 512
#: Cap split-K partitions at 512 so 512k/1M contexts widen `SPLIT` (1024/2048) instead of bloating `pacc` & combine.
MAX_GLOBAL_NS = 512
#: Fixed split count for SWA-2048 decode/verify (`6 * 512 = 3072 >= 2048 + 511 + 32`).
SWA_NS = 6
#: Max ancestor slots in `stage.STANDARD["anc"]` (width 33 for BLOCK_ROWS = 32).
ANC_MAX = 33
#: Strip size along M for `down_proj` prefill (`K > N`) to prevent the M=4096 CUTLASS cliff.
DOWN_PREFILL_STRIP = 512

_LOG2E = 1.4426950408889634


def _ensure_toolchain_on_path() -> None:
    """Ensure venv `ninja` and CUDA `nvcc` are on PATH before FlashInfer or torch JIT builds."""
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
def _have_flashinfer_fp4() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = _gpu.capability(torch.device("cuda"))
    if cap is None or cap[0] < 12:
        return False
    try:
        import flashinfer
        return (
            hasattr(flashinfer, "fp4_quantize")
            and hasattr(flashinfer, "mm_fp4")
            and hasattr(flashinfer, "nvfp4_block_scale_interleave")
        )
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _have_flashinfer_silu_fp4() -> bool:
    if not _have_flashinfer_fp4():
        return False
    try:
        import flashinfer
        return hasattr(flashinfer, "silu_and_mul_nvfp4_quantize")
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _have_sm121_e2m1() -> bool:
    if not torch.cuda.is_available():
        return False
    return bool(_gpu.profile(torch.device("cuda")).e2m1())


@functools.lru_cache(maxsize=1)
def _cuda_ext():
    """Compile and cache `tools/csrc/k_muse_glimmer/muse_lm_head.{cu,cpp}` for sm_121a."""
    _ensure_toolchain_on_path()
    from engine import native_build as nb
    cu = nb.source(__file__, "muse_lm_head.cu")
    cpp = nb.source(__file__, "muse_lm_head.cpp")
    tag = nb.tag(cpp, cu)
    return nb.load(
        f"muse_glimmer_w4a16_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[cu],
        functions=["w4a16_bf16", "w4a16_f32", "commit_muse_all"],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("nvfp4_skinny")],
        verbose=False,
    )


def commit_muse_all_cuda(
    kr_ptrs: torch.Tensor, vr_ptrs: torch.Tensor,
    bk_ptrs: torch.Tensor, bv_ptrs: torch.Tensor,
    wpos_ptrs: torch.Tensor,
    gk_ptrs: torch.Tensor, gv_ptrs: torch.Tensor, gsh: torch.Tensor,
    tap_ring_ptr: int, tap_scratch_ptr: int, tap_pos_ptr: int,
    idx_arr: torch.Tensor, src_arr: torch.Tensor, dst_arr: torch.Tensor,
    hk: int, W: int, bk_rows: int, D: int,
    n_taps: int, tap_cap: int, tap_H: int, moved: bool,
) -> None:
    """1-launch CUDA commit across all 39 SWA-2048 layers + moved Global layers + 5-tap TapSink."""
    _cuda_ext().commit_muse_all(
        kr_ptrs, vr_ptrs, bk_ptrs, bv_ptrs, wpos_ptrs,
        gk_ptrs, gv_ptrs, gsh,
        int(tap_ring_ptr), int(tap_scratch_ptr), int(tap_pos_ptr),
        idx_arr, src_arr, dst_arr,
        int(hk), int(W), int(bk_rows), int(D),
        int(n_taps), int(tap_cap), int(tap_H), 1 if moved else 0,
    )


def class_of(rows: int, cap: int, split_kv: int = SPLIT_KV) -> int:
    """Smallest power-of-2 split count `ns >= 1` covering `rows` (up to `cap`)."""
    need = max(1, (int(rows) + split_kv - 1) // split_kv)
    max_ns = max(1, (int(cap) + split_kv - 1) // split_kv)
    ns = 1
    while ns < need and ns < max_ns:
        ns *= 2
    return min(ns, max_ns)


# ------------------------------------------------------------------ FlashInfer Weight Prep & Static W4A4
def _prepare_fi_static(w) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lazily cache 128x4 swizzled weight scales and scalar alpha/inv_input_scale on `MuseNVFP4Weight`."""
    cached = getattr(w, "_fi_cache", None)
    if cached is not None:
        return cached
    _ensure_toolchain_on_path()
    import flashinfer
    assert w.input_scale is not None and w.w_s2.numel() == 1
    dev = w.w_q.device
    w_sf_swiz = flashinfer.nvfp4_block_scale_interleave(w.w_sf.view(torch.uint8)).contiguous()
    gs_inv = (1.0 / w.input_scale.to(device=dev, dtype=torch.float32)).reshape(1).contiguous()
    alpha = (w.input_scale.to(device=dev, dtype=torch.float32) * w.w_s2.to(device=dev, dtype=torch.float32)).reshape(1).contiguous()
    wq_t = w.w_q.T
    wsf_t = w_sf_swiz.T if w_sf_swiz.ndim == 2 else w_sf_swiz
    cached = (wq_t, wsf_t, gs_inv, alpha, w_sf_swiz)
    w._fi_cache = cached
    return cached


def _prepare_fi_dynamic(w):
    """Pre-swizzle weight NVFP4 scales once at load time for dynamic W4A4 (`M > 24` assistant)."""
    cached = getattr(w, "_fi_dyn_cache", None)
    if cached is not None:
        return cached
    _ensure_toolchain_on_path()
    import flashinfer
    dev = w.w_q.device
    w_sf_swiz = flashinfer.nvfp4_block_scale_interleave(w.w_sf.contiguous())
    s2_over_2688 = (w.w_s2.to(device=dev, dtype=torch.float32).reshape(()) / 2688.0).contiguous()
    wq_t = w.w_q.T
    wsf_t = w_sf_swiz.T if w_sf_swiz.ndim == 2 else w_sf_swiz
    cached = (wq_t, wsf_t, s2_over_2688, w_sf_swiz)
    w._fi_dyn_cache = cached
    return cached


def warmup_nvfp4_dynamic(w) -> None:
    """Pre-prepare FlashInfer swizzled scale tables for dynamic W4A4 (outside CUDA graph capture)."""
    if not (w.w_q.is_cuda and _have_flashinfer_fp4()):
        return
    if w.w_s2.numel() == 1 and w.N % 128 == 0 and w.K % 128 == 0:
        _prepare_fi_dynamic(w)


def quantize_nvfp4_dynamic(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Graph-safe dynamic per-tensor FP4 activation quantization -> `(aq, asf, amax_f32)`."""
    _ensure_toolchain_on_path()
    import flashinfer
    xc = x if (x.is_contiguous() and x.dtype == torch.bfloat16) else x.to(torch.bfloat16).contiguous()
    am = xc.abs().amax().to(torch.float32).clamp_min(1e-6)
    gs_inv = (2688.0 / am).reshape(1)
    aq, asf = flashinfer.fp4_quantize(xc, gs_inv, sf_vec_size=16, is_sf_swizzled_layout=True)
    return aq, asf, am


def nvfp4_dynamic_mm_prequant(
    aq: torch.Tensor,
    asf: torch.Tensor,
    am: torch.Tensor,
    w,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Graph-safe SM121a CUTLASS `mm_fp4` using pre-quantized `(aq, asf, am)`."""
    _ensure_toolchain_on_path()
    import flashinfer
    wq_t, wsf_t, s2_over_2688, _ = _prepare_fi_dynamic(w)
    alpha = (am * s2_over_2688).reshape(1)
    return flashinfer.mm_fp4(
        aq, wq_t, asf, wsf_t, alpha,
        out_dtype=torch.bfloat16, out=out, backend="cutlass", use_nvfp4=True,
    )


def nvfp4_dynamic_w4a4(x: torch.Tensor, w, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Graph-safe dynamic W4A4 NVFP4 matmul (`2.8-3.0x` faster than W4A16 on assistant `M=64..128`)."""
    assert x.is_cuda and x.dim() == 2
    if int(x.shape[0]) == 0:
        res = torch.empty((0, w.N), dtype=torch.bfloat16, device=x.device)
        return res if out is None else out
    if not (_have_flashinfer_fp4() and w.w_s2.numel() == 1 and w.N % 128 == 0 and w.K % 128 == 0):
        return nvfp4_w4a16(x, w, out=out, f32=False)
    aq, asf, am = quantize_nvfp4_dynamic(x)
    return nvfp4_dynamic_mm_prequant(aq, asf, am, w, out=out)


def warmup_nvfp4_weight(w) -> None:
    """Pre-prepare FlashInfer swizzled scale tables at model load (outside CUDA graph capture)."""
    if not (w.w_q.is_cuda and _have_flashinfer_fp4()):
        return
    if w.product == "static_w4a4" and w.input_scale is not None and w.w_s2.numel() == 1 and w.N % 128 == 0:
        _prepare_fi_static(w)


def nvfp4_static_w4a4(x: torch.Tensor, w, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Exact ModelOpt `static_w4a4` NVFP4 x NVFP4 GEMM on SM121a via FlashInfer CUTLASS."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2
    M = int(x.shape[0])
    if M == 0:
        res = torch.empty((0, w.N), dtype=torch.bfloat16, device=x.device)
        return res if out is None else out
    if not (_have_flashinfer_fp4() and w.input_scale is not None and w.w_s2.numel() == 1 and w.N % 128 == 0):
        y = w.matmul_ref(x, mode="static_w4a4", f32=False)
        return y if out is None else out.copy_(y)

    _ensure_toolchain_on_path()
    import flashinfer
    wq_t, wsf_t, gs_inv, alpha, _ = _prepare_fi_static(w)
    xc = x.contiguous()

    # Strip tall-K prefill (`down_proj`: K=19968 > N=6656) at M=512 to hold ~225 TFLOPS instead of 122 TFLOPS.
    if M > 1024 and w.K > w.N:
        res = torch.empty((M, w.N), dtype=torch.bfloat16, device=x.device) if out is None else out
        for m0 in range(0, M, DOWN_PREFILL_STRIP):
            m1 = min(M, m0 + DOWN_PREFILL_STRIP)
            aq, asf = flashinfer.fp4_quantize(xc[m0:m1], gs_inv, sf_vec_size=16, is_sf_swizzled_layout=True)
            flashinfer.mm_fp4(
                aq, wq_t, asf, wsf_t, alpha,
                out_dtype=torch.bfloat16, out=res[m0:m1], backend="cutlass", use_nvfp4=True,
            )
        return res

    aq, asf = flashinfer.fp4_quantize(xc, gs_inv, sf_vec_size=16, is_sf_swizzled_layout=True)
    return flashinfer.mm_fp4(
        aq, wq_t, asf, wsf_t, alpha,
        out_dtype=torch.bfloat16, out=out, backend="cutlass", use_nvfp4=True,
    )


def nvfp4_swiglu_down(gu: torch.Tensor, w_down, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Fused `silu(gu[:, :I]) * gu[:, I:] -> NVFP4 quant -> down_proj` in 2 SM121a launches."""
    assert gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 2
    M = int(gu.shape[0])
    if M == 0:
        res = torch.empty((0, w_down.N), dtype=torch.bfloat16, device=gu.device)
        return res if out is None else out
    if not (_have_flashinfer_silu_fp4() and w_down.product == "static_w4a4"
            and w_down.input_scale is not None and w_down.w_s2.numel() == 1 and w_down.N % 128 == 0):
        act = swiglu_bf16(gu)
        if w_down.product == "static_w4a4":
            return nvfp4_static_w4a4(act, w_down, out=out)
        return nvfp4_w4a16(act, w_down, out=out)

    _ensure_toolchain_on_path()
    import flashinfer
    wq_t, wsf_t, gs_inv, alpha, _ = _prepare_fi_static(w_down)
    guc = gu.contiguous()

    if M > 1024 and w_down.K > w_down.N:
        res = torch.empty((M, w_down.N), dtype=torch.bfloat16, device=gu.device) if out is None else out
        for m0 in range(0, M, DOWN_PREFILL_STRIP):
            m1 = min(M, m0 + DOWN_PREFILL_STRIP)
            aq, asf = flashinfer.silu_and_mul_nvfp4_quantize(
                guc[m0:m1], gs_inv, sf_vec_size=16, is_sf_swizzled_layout=True
            )
            flashinfer.mm_fp4(
                aq, wq_t, asf, wsf_t, alpha,
                out_dtype=torch.bfloat16, out=res[m0:m1], backend="cutlass", use_nvfp4=True,
            )
        return res

    aq, asf = flashinfer.silu_and_mul_nvfp4_quantize(
        guc, gs_inv, sf_vec_size=16, is_sf_swizzled_layout=True
    )
    return flashinfer.mm_fp4(
        aq, wq_t, asf, wsf_t, alpha,
        out_dtype=torch.bfloat16, out=out, backend="cutlass", use_nvfp4=True,
    )


# ------------------------------------------------------------------ Triton Kernels
if HAVE_TRITON:

    _FP4_DECODE_ASM = tl.constexpr("""
{
.reg .b8 b0, b1, b2, b3;
.reg .b32 t0, t1, t2, t3;
mov.b32 {b0, b1, b2, b3}, $4;
cvt.rn.f16x2.e2m1x2 t0, b0;
cvt.rn.f16x2.e2m1x2 t1, b1;
cvt.rn.f16x2.e2m1x2 t2, b2;
cvt.rn.f16x2.e2m1x2 t3, b3;
prmt.b32 $0, t0, t1, 0x5410;
prmt.b32 $1, t2, t3, 0x5410;
prmt.b32 $2, t0, t1, 0x7632;
prmt.b32 $3, t2, t3, 0x7632;
}
""")

    @triton.jit
    def _triton_fp4_decode(packed, HW: tl.constexpr):
        if HW:
            return tl.inline_asm_elementwise(
                _FP4_DECODE_ASM, "=r,=r,=r,=r,r", [packed], dtype=(tl.float16, tl.float16),
                is_pure=True, pack=4,
            )
        p = packed.to(tl.int32)
        il = p & 7
        ml = tl.where(il < 2, il * 0x3800, ((il >> 1) + 14) << 10 | (il & 1) << 9)
        we = (ml | ((p & 8) << 12)).to(tl.uint16).to(tl.float16, bitcast=True)
        ih = (p >> 4) & 7
        mh = tl.where(ih < 2, ih * 0x3800, ((ih >> 1) + 14) << 10 | (ih & 1) << 9)
        wo = (mh | ((p & 0x80) << 8)).to(tl.uint16).to(tl.float16, bitcast=True)
        return we, wo

    @triton.jit
    def _muse_w4a16_v2_kernel(
        X, W, S, Y, M, N, KQ, s2, mult, softcap,
        stride_xm, stride_wn, stride_sn, stride_ym,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        OUT_F32: tl.constexpr, USE_SOFTCAP: tl.constexpr, HW_E2M1: tl.constexpr,
    ):
        """Hardware-decoded W4A16 GEMM for M > 32 (BF16 mid-M or true FP32 lm_head with fused softcap)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        rn_ = tl.where(n_mask, rn, 0)
        m_mask = (rm < M)[:, None]
        rm_ = tl.where(rm < M, rm, 0)
        xk = tl.arange(0, 128)[None, :]
        x_base = X + rm_[:, None] * stride_xm
        w_tile = W + rn_[:, None] * stride_wn + tl.arange(0, 64)[None, :]
        s_tile = S + rn_[:, None] * stride_sn + tl.arange(0, 8)[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for q in range(0, KQ):
            packed = tl.load(w_tile + q * 64)
            we, wo = _triton_fp4_decode(packed, HW_E2M1)
            s8 = tl.load(s_tile + q * 8).to(tl.float16)
            sc = tl.reshape(tl.broadcast_to(tl.expand_dims(s8, 2), [BLOCK_N, 8, 8]), [BLOCK_N, 64])
            we = we * sc
            wo = wo * sc
            xt = tl.load(x_base + q * 128 + xk, mask=m_mask, other=0.0).to(tl.float16)
            xe, xo = tl.split(tl.reshape(xt, [BLOCK_M, 64, 2]))
            acc = tl.dot(xe, tl.trans(we), acc=acc)
            acc = tl.dot(xo, tl.trans(wo), acc=acc)
        v = acc * s2
        if OUT_F32:
            v = v * mult
            if USE_SOFTCAP:
                t = v / softcap
                # Exact tanh(t) = (e^(2t) - 1) / (e^(2t) + 1), clamped to avoid exp overflow
                tc = tl.minimum(tl.maximum(t, -20.0), 20.0)
                e2 = tl.exp(2.0 * tc)
                v = softcap * ((e2 - 1.0) / (e2 + 1.0))
            tl.store(Y + rm[:, None] * stride_ym + rn[None, :], v, mask=m_mask & n_mask[None, :])
        else:
            tl.store(Y + rm[:, None] * stride_ym + rn[None, :], v.to(tl.bfloat16), mask=m_mask & n_mask[None, :])

    @triton.jit
    def _muse_nvfp4_dequant_kernel(
        W, S, Y, N, K, s2, stride_wn, stride_sn, stride_yn,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        nm = rn < N
        km = rk < K
        byte = tl.load(W + rn[:, None] * stride_wn + (rk[None, :] // 2),
                       mask=nm[:, None] & km[None, :], other=0)
        nib = tl.where(rk[None, :] % 2 == 0, byte & 0x0F, byte >> 4)
        idx = (nib & 7).to(tl.int32)
        hi = tl.where(idx == 4, 2.0, tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0)))
        val = tl.where(idx < 4, idx.to(tl.float32) * 0.5, hi)
        val = tl.where(nib >= 8, -val, val)
        sc = tl.load(S + rn[:, None] * stride_sn + (rk[None, :] // 16),
                     mask=nm[:, None] & km[None, :], other=0.0).to(tl.float32)
        tl.store(Y + rn[:, None] * stride_yn + rk[None, :], (val * sc * s2).to(tl.bfloat16),
                 mask=nm[:, None] & km[None, :])

    @triton.jit
    def _muse_embed_nvfp4_kernel(
        IDS, W, S, OUT, s2, eps,
        stride_wn, stride_sn, stride_om,
        K: tl.constexpr, BLOCK_K: tl.constexpr, APPLY_NORM: tl.constexpr,
    ):
        m = tl.program_id(0)
        tok = tl.load(IDS + m).to(tl.int64)
        rk = tl.arange(0, BLOCK_K)
        km = rk < K
        byte = tl.load(W + tok * stride_wn + (rk // 2), mask=km, other=0)
        nib = tl.where((rk & 1) == 0, byte & 0x0F, byte >> 4)
        idx = (nib & 7).to(tl.int32)
        hi = tl.where(idx == 4, 2.0, tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0)))
        val = tl.where(idx < 4, idx.to(tl.float32) * 0.5, hi)
        val = tl.where(nib >= 8, -val, val)
        sc = tl.load(S + tok * stride_sn + (rk // 16), mask=km, other=0.0).to(tl.float32)
        xf = tl.where(km, val * sc * s2, 0.0)
        if APPLY_NORM:
            # Match BF16 embed lookup followed by FP32 pow(mean_sq + eps, -0.5)
            xf = xf.to(tl.bfloat16).to(tl.float32)
            var = tl.sum(xf * xf, axis=0) / K
            inv = 1.0 / tl.sqrt(var + eps)
            xf = xf * inv
        tl.store(OUT + m * stride_om + rk, xf.to(tl.bfloat16), mask=km)

    @triton.jit
    def _rms_pow_weightless_kernel(X, OUT, s_x, s_o, eps, K: tl.constexpr, BLOCK_K: tl.constexpr):
        r = tl.program_id(0)
        o = tl.arange(0, BLOCK_K)
        m = o < K
        xf = tl.load(X + r * s_x + o, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / K
        inv = 1.0 / tl.sqrt(var + eps)
        tl.store(OUT + r * s_o + o, (xf * inv).to(tl.bfloat16), mask=m)

    @triton.jit
    def _rms_weighted_kernel(
        X, W, OUT, s_x, s_o, eps,
        K: tl.constexpr, BLOCK_K: tl.constexpr, USE_RSQRT: tl.constexpr,
    ):
        r = tl.program_id(0)
        o = tl.arange(0, BLOCK_K)
        m = o < K
        xf = tl.load(X + r * s_x + o, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + o, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / K
        inv = tl.rsqrt(var + eps) if USE_RSQRT else (1.0 / tl.sqrt(var + eps))
        tl.store(OUT + r * s_o + o, (xf * inv * w).to(tl.bfloat16), mask=m)

    @triton.jit
    def _postnorm_res_add_kernel(
        H, Y, W, OUT, s_h, s_y, s_o, eps,
        K: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        r = tl.program_id(0)
        o = tl.arange(0, BLOCK_K)
        m = o < K
        h = tl.load(H + r * s_h + o, mask=m, other=0.0).to(tl.float32)
        yf = tl.load(Y + r * s_y + o, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + o, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(yf * yf, axis=0) / K
        post = (yf * tl.rsqrt(var + eps) * w).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + r * s_o + o, (h + post).to(tl.bfloat16), mask=m)

    @triton.jit
    def _swiglu_kernel(GU, OUT, s_gu, s_o, I: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < I
        g = tl.load(GU + r * s_gu + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU + r * s_gu + I + c, mask=m, other=0.0).to(tl.float32)
        sg = g * tl.sigmoid(g)
        tl.store(OUT + r * s_o + c, (sg * u).to(tl.bfloat16), mask=m)

    @triton.jit
    def _sigmoid_mul_kernel(O, G, OUT, s_o, s_g, s_y, N: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < N
        ov = tl.load(O + r * s_o + c, mask=m, other=0.0).to(tl.float32)
        gv = tl.load(G + r * s_g + c, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + r * s_y + c, (ov * tl.sigmoid(gv)).to(tl.bfloat16), mask=m)

    @triton.jit
    def _muse_attn_prep_kernel(
        QKVG, POS, SLOT, COS, SIN, Q_OUT, K_DST, V_DST,
        s_qkv, s_qo_m, s_qo_h, s_kd_h, s_kd_r, s_vd_h, s_vd_r, s_cs,
        qk_eps, qk_scale,
        HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
        HAS_ROPE: tl.constexpr, USE_SLOT: tl.constexpr,
    ):
        """Fused weightless QK-norm (`q *= 3.87`) + NeoX RoPE + KV scatter (1 launch, graph-safe)."""
        m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        lo = tl.arange(0, HALF_D).to(tl.int64)
        hi = lo + HALF_D
        row_ptr = QKVG + m * s_qkv

        if HAS_ROPE:
            p = tl.load(POS + m).to(tl.int64)
            c_v = tl.load(COS + p * s_cs + lo)
            s_v = tl.load(SIN + p * s_cs + lo)

        if h < HQ:
            base = h * D
            x1 = tl.load(row_ptr + base + lo).to(tl.float32)
            x2 = tl.load(row_ptr + base + hi).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = 1.0 / tl.sqrt(var + qk_eps)
            # Exact Muse contract: qk_norm -> bf16 -> * qk_scale -> bf16 -> optional RoPE -> bf16
            x1 = ((x1 * inv).to(tl.bfloat16).to(tl.float32) * qk_scale).to(tl.bfloat16).to(tl.float32)
            x2 = ((x2 * inv).to(tl.bfloat16).to(tl.float32) * qk_scale).to(tl.bfloat16).to(tl.float32)
            if HAS_ROPE:
                y1 = x1 * c_v - x2 * s_v
                y2 = x2 * c_v + x1 * s_v
                x1, x2 = y1, y2
            q_ptr = Q_OUT + m * s_qo_m + h * s_qo_h
            tl.store(q_ptr + lo, x1.to(tl.bfloat16))
            tl.store(q_ptr + hi, x2.to(tl.bfloat16))
        else:
            kh = h - HQ
            dst_r = tl.load(SLOT + m).to(tl.int64) if USE_SLOT else m
            k_base = (HQ + kh) * D
            x1 = tl.load(row_ptr + k_base + lo).to(tl.float32)
            x2 = tl.load(row_ptr + k_base + hi).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = 1.0 / tl.sqrt(var + qk_eps)
            x1 = (x1 * inv).to(tl.bfloat16).to(tl.float32)
            x2 = (x2 * inv).to(tl.bfloat16).to(tl.float32)
            if HAS_ROPE:
                y1 = x1 * c_v - x2 * s_v
                y2 = x2 * c_v + x1 * s_v
                x1, x2 = y1, y2
            k_ptr = K_DST + kh * s_kd_h + dst_r * s_kd_r
            tl.store(k_ptr + lo, x1.to(tl.bfloat16))
            tl.store(k_ptr + hi, x2.to(tl.bfloat16))

            v_base = (HQ + HK + kh) * D
            v1 = tl.load(row_ptr + v_base + lo)
            v2 = tl.load(row_ptr + v_base + hi)
            v_ptr = V_DST + kh * s_vd_h + dst_r * s_vd_r
            tl.store(v_ptr + lo, v1)
            tl.store(v_ptr + hi, v2)

    @triton.jit
    def _muse_attn_rows_split_tc(
        Q, KC, VC, KB, VB, CTL, ANC, PM, PL, PACC,
        s_qm, s_qh,
        s_kch, s_kcr, s_vch, s_vcr,
        s_kbh, s_kbr, s_vbh, s_vbr,
        s_ctl, s_anc,
        M, SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        WINDOW: tl.constexpr, HAS_BLK: tl.constexpr,
        NA: tl.constexpr, SPLIT: tl.constexpr, NS: tl.constexpr,
        BM_Q: tl.constexpr, G: tl.constexpr, BN: tl.constexpr,
    ):
        """Multi-row (G=4 x 16=64) Tensor-Core split-K GQA attention for SWA-2048 & Global NoPE.

        Reads each KV tile once across G query rows x 16 query heads (fixing the M=16/32 KV cliff),
        supports arbitrary speculative trees via ANC divergence fallback, and preserves bitwise
        row invariance (`M=1 == M=K`).
        """
        rg = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        s = tl.program_id(2).to(tl.int64)

        r0 = rg * G
        q_slots = tl.arange(0, BM_Q).to(tl.int64)
        q_g = q_slots // REP
        q_rep = q_slots % REP
        q_valid = (q_slots < G * REP) & ((r0 + q_g) < M)
        r_idx = tl.minimum(r0 + q_g, M - 1)
        h_idx = hk * REP + q_rep
        d_offs = tl.arange(0, D).to(tl.int64)

        total_kv = tl.load(CTL + r_idx * s_ctl, mask=q_valid, other=0).to(tl.int64)
        L = tl.load(CTL + r0 * s_ctl + 1).to(tl.int64)

        if WINDOW > 0:
            kv_lo = tl.maximum(tl.zeros([BM_Q], dtype=tl.int64), total_kv - WINDOW)
            min_kv_lo = tl.min(tl.where(q_valid, kv_lo, 1 << 60), axis=0)
            base = (min_kv_lo // SPLIT) * SPLIT
            s_start = base + s * SPLIT
            row_lo = tl.maximum(kv_lo, s_start)
            row_hi = tl.minimum(total_kv, s_start + SPLIT)
        else:
            s_start = s * SPLIT
            row_lo = tl.full([BM_Q], s_start, dtype=tl.int64)
            row_hi = tl.minimum(total_kv, s_start + SPLIT)

        max_hi = tl.max(tl.where(q_valid, row_hi, 0), axis=0)
        slot = (r_idx * HQ + h_idx) * NS + s

        if s_start >= max_hi:
            tl.store(PL + slot, 0.0, mask=q_valid)
            return

        q_mat = tl.load(
            Q + r_idx[:, None] * s_qm + h_idx[:, None] * s_qh + d_offs[None, :],
            mask=q_valid[:, None],
            other=0.0,
        )

        m_i = tl.full([BM_Q], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM_Q], dtype=tl.float32)
        acc = tl.zeros([BM_Q, D], dtype=tl.float32)
        offs_n0 = tl.arange(0, BN).to(tl.int64)

        for n0 in range(s_start, max_hi, BN):
            offs_n = n0 + offs_n0
            in_range_n = offs_n < max_hi
            valid_tile = q_valid[:, None] & (offs_n[None, :] >= row_lo[:, None]) & (offs_n[None, :] < row_hi[:, None])
            is_blk_n = offs_n >= L

            n_diff = 0
            if n0 + BN > L:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                anc_slot = tl.load(
                    ANC + r_idx[:, None] * s_anc + tl.minimum(d_idx_n[None, :], NA - 1),
                    mask=valid_tile & is_blk_n[None, :],
                    other=offs_n[None, :],
                ).to(tl.int64)
                n_diff = tl.sum((valid_tile & is_blk_n[None, :] & (anc_slot != offs_n[None, :])).to(tl.int32))

            if n_diff == 0:
                if n0 + BN <= L:
                    slot_c = (offs_n % WINDOW) if HAS_BLK else offs_n
                    k_t = tl.load(
                        KC + hk * s_kch + slot_c[None, :] * s_kcr + d_offs[:, None],
                        mask=in_range_n[None, :], other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + slot_c[:, None] * s_vcr + d_offs[None, :],
                        mask=in_range_n[:, None], other=0.0,
                    )
                elif HAS_BLK:
                    ring_c = offs_n % WINDOW
                    blk_c = tl.maximum(offs_n - L, 0)
                    k_c = tl.load(
                        KC + hk * s_kch + ring_c[None, :] * s_kcr + d_offs[:, None],
                        mask=(in_range_n & (~is_blk_n))[None, :], other=0.0,
                    )
                    k_b = tl.load(
                        KB + hk * s_kbh + blk_c[None, :] * s_kbr + d_offs[:, None],
                        mask=(in_range_n & is_blk_n)[None, :], other=0.0,
                    )
                    k_t = tl.where(is_blk_n[None, :], k_b, k_c)
                    v_c = tl.load(
                        VC + hk * s_vch + ring_c[:, None] * s_vcr + d_offs[None, :],
                        mask=(in_range_n & (~is_blk_n))[:, None], other=0.0,
                    )
                    v_b = tl.load(
                        VB + hk * s_vbh + blk_c[:, None] * s_vbr + d_offs[None, :],
                        mask=(in_range_n & is_blk_n)[:, None], other=0.0,
                    )
                    v_tile = tl.where(is_blk_n[:, None], v_b, v_c)
                else:
                    k_t = tl.load(
                        KC + hk * s_kch + offs_n[None, :] * s_kcr + d_offs[:, None],
                        mask=in_range_n[None, :], other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + offs_n[:, None] * s_vcr + d_offs[None, :],
                        mask=in_range_n[:, None], other=0.0,
                    )

                scores = tl.dot(q_mat, k_t).to(tl.float32) * SCALE_L2
                scores = tl.where(valid_tile, scores, float("-inf"))
                m_tile = tl.max(scores, axis=1)
                row_has = m_tile > -1e30
                m_new = tl.where(row_has, tl.maximum(m_i, m_tile), m_i)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(row_has & (m_i > -1e30), tl.exp2(m_i - safe_m), tl.where(row_has, 0.0, 1.0))
                p = tl.where(valid_tile, tl.exp2(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
                m_i = m_new
            else:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                for gi in range(G):
                    rr = r0 + gi
                    if rr < M:
                        slot_mask = q_valid & (q_g == gi)
                        rr_hi = tl.minimum(tl.load(CTL + rr * s_ctl).to(tl.int64), s_start + SPLIT)
                        in_rr = offs_n < rr_hi
                        anc_g = tl.load(
                            ANC + rr * s_anc + tl.minimum(d_idx_n, NA - 1),
                            mask=in_rr & is_blk_n, other=0,
                        ).to(tl.int64)
                        if HAS_BLK:
                            ring_g = offs_n % WINDOW
                            blk_g = tl.maximum(anc_g - L, 0)
                            k_c = tl.load(
                                KC + hk * s_kch + ring_g[None, :] * s_kcr + d_offs[:, None],
                                mask=(in_rr & (~is_blk_n))[None, :], other=0.0,
                            )
                            k_b = tl.load(
                                KB + hk * s_kbh + blk_g[None, :] * s_kbr + d_offs[:, None],
                                mask=(in_rr & is_blk_n)[None, :], other=0.0,
                            )
                            k_tg = tl.where(is_blk_n[None, :], k_b, k_c)
                            v_c = tl.load(
                                VC + hk * s_vch + ring_g[:, None] * s_vcr + d_offs[None, :],
                                mask=(in_rr & (~is_blk_n))[:, None], other=0.0,
                            )
                            v_b = tl.load(
                                VB + hk * s_vbh + blk_g[:, None] * s_vbr + d_offs[None, :],
                                mask=(in_rr & is_blk_n)[:, None], other=0.0,
                            )
                            v_tg = tl.where(is_blk_n[:, None], v_b, v_c)
                        else:
                            slot_g = tl.where(is_blk_n, anc_g, offs_n)
                            k_tg = tl.load(
                                KC + hk * s_kch + slot_g[None, :] * s_kcr + d_offs[:, None],
                                mask=in_rr[None, :], other=0.0,
                            )
                            v_tg = tl.load(
                                VC + hk * s_vch + slot_g[:, None] * s_vcr + d_offs[None, :],
                                mask=in_rr[:, None], other=0.0,
                            )

                        scores_g = tl.dot(q_mat, k_tg).to(tl.float32) * SCALE_L2
                        valid_g = valid_tile & slot_mask[:, None]
                        scores_g = tl.where(valid_g, scores_g, float("-inf"))
                        m_tile_g = tl.max(scores_g, axis=1)
                        row_has_g = m_tile_g > -1e30
                        m_new_g = tl.where(row_has_g, tl.maximum(m_i, m_tile_g), m_i)
                        safe_m_g = tl.where(m_new_g > -1e30, m_new_g, 0.0)
                        alpha_g = tl.where(row_has_g & (m_i > -1e30), tl.exp2(m_i - safe_m_g), tl.where(row_has_g, 0.0, 1.0))
                        p_g = tl.where(valid_g, tl.exp2(scores_g - safe_m_g[:, None]), 0.0)
                        l_new_g = l_i * alpha_g + tl.sum(p_g, axis=1)
                        acc_new_g = acc * alpha_g[:, None] + tl.dot(p_g.to(v_tg.dtype), v_tg).to(tl.float32)

                        m_i = tl.where(slot_mask, m_new_g, m_i)
                        l_i = tl.where(slot_mask, l_new_g, l_i)
                        acc = tl.where(slot_mask[:, None], acc_new_g, acc)

        tl.store(PM + slot, m_i, mask=q_valid)
        tl.store(PL + slot, l_i, mask=q_valid)
        tl.store(PACC + slot[:, None] * D + d_offs[None, :], acc, mask=q_valid[:, None])

    @triton.jit
    def _muse_attn_rows_combine_gate(
        PM, PL, PACC, GATE, OUT,
        s_g, s_o,
        HQ: tl.constexpr, D: tl.constexpr, NS: tl.constexpr,
    ):
        """Combine split-K partials in exact split order and fuse `* sigmoid(gate)` in one launch."""
        r = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        base = (r * HQ + h) * NS

        m_tot = -1e38
        l_tot = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        have = 0

        for s in range(NS):
            l_s = tl.load(PL + base + s)
            if l_s > 0.0:
                m_s = tl.load(PM + base + s)
                o_s = tl.load(PACC + (base + s) * D + d_offs)
                if have == 0:
                    m_tot = m_s
                    l_tot = l_s
                    acc = o_s
                    have = 1
                else:
                    m_new = tl.maximum(m_tot, m_s)
                    a1 = tl.exp2(m_tot - m_new)
                    a2 = tl.exp2(m_s - m_new)
                    m_tot = m_new
                    l_tot = l_tot * a1 + l_s * a2
                    acc = acc * a1 + o_s * a2

        o_bf = (acc / tl.where(l_tot > 0.0, l_tot, 1.0)).to(tl.bfloat16).to(tl.float32)
        gv = tl.load(GATE + r * s_g + h * D + d_offs).to(tl.float32)
        tl.store(OUT + r * s_o + h * D + d_offs, (o_bf * tl.sigmoid(gv)).to(tl.bfloat16))

    @triton.jit
    def _muse_swa_chunk_kernel(
        Q, GATE, KR, VR, KN, VN, OUT,
        s_qm, s_qh, s_gm,
        s_krh, s_krr, s_vrh, s_vrr,
        s_knh, s_knr, s_vnh, s_vnr,
        s_om,
        L, T, SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        WINDOW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    ):
        """O(T * WINDOW) FlashAttention-2 style SWA-2048 chunk prefill with fused sigmoid(gate)."""
        qb = tl.program_id(0).to(tl.int64)
        hq = tl.program_id(1).to(tl.int64)
        hk = hq // REP

        q_local = qb * BM + tl.arange(0, BM).to(tl.int64)
        q_mask = q_local < T
        q_abs = L + q_local
        d_offs = tl.arange(0, D).to(tl.int64)

        q_mat = tl.load(
            Q + q_local[:, None] * s_qm + hq * s_qh + d_offs[None, :],
            mask=q_mask[:, None], other=0.0,
        )

        q_min_abs = L + qb * BM
        q_max_abs = L + tl.minimum((qb + 1) * BM - 1, T - 1)
        kv_lo = tl.maximum(0, q_min_abs - WINDOW + 1)
        kv_hi = q_max_abs + 1
        n_start = (kv_lo // BN) * BN

        m_i = tl.full([BM], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        offs_n0 = tl.arange(0, BN).to(tl.int64)

        for n0 in range(n_start, kv_hi, BN):
            offs_n = n0 + offs_n0
            in_kv = (offs_n >= kv_lo) & (offs_n < kv_hi)
            if n0 + BN <= L:
                rc = offs_n % WINDOW
                k_t = tl.load(KR + hk * s_krh + rc[None, :] * s_krr + d_offs[:, None],
                              mask=in_kv[None, :], other=0.0)
                v_t = tl.load(VR + hk * s_vrh + rc[:, None] * s_vrr + d_offs[None, :],
                              mask=in_kv[:, None], other=0.0)
            elif n0 >= L:
                nc = offs_n - L
                k_t = tl.load(KN + hk * s_knh + nc[None, :] * s_knr + d_offs[:, None],
                              mask=in_kv[None, :], other=0.0)
                v_t = tl.load(VN + hk * s_vnh + nc[:, None] * s_vnr + d_offs[None, :],
                              mask=in_kv[:, None], other=0.0)
            else:
                is_new = offs_n >= L
                rc = offs_n % WINDOW
                nc = tl.maximum(offs_n - L, 0)
                k_r = tl.load(KR + hk * s_krh + rc[None, :] * s_krr + d_offs[:, None],
                              mask=(in_kv & (~is_new))[None, :], other=0.0)
                k_n = tl.load(KN + hk * s_knh + nc[None, :] * s_knr + d_offs[:, None],
                              mask=(in_kv & is_new)[None, :], other=0.0)
                k_t = tl.where(is_new[None, :], k_n, k_r)
                v_r = tl.load(VR + hk * s_vrh + rc[:, None] * s_vrr + d_offs[None, :],
                              mask=(in_kv & (~is_new))[:, None], other=0.0)
                v_n = tl.load(VN + hk * s_vnh + nc[:, None] * s_vnr + d_offs[None, :],
                              mask=(in_kv & is_new)[:, None], other=0.0)
                v_t = tl.where(is_new[:, None], v_n, v_r)

            scores = tl.dot(q_mat, k_t).to(tl.float32) * SCALE_L2
            # Exact causal + sliding-window mask
            dist = q_abs[:, None] - offs_n[None, :]
            vis = q_mask[:, None] & in_kv[None, :] & (dist >= 0) & (dist < WINDOW)
            scores = tl.where(vis, scores, float("-inf"))

            m_tile = tl.max(scores, axis=1)
            row_has = m_tile > -1e30
            m_new = tl.where(row_has, tl.maximum(m_i, m_tile), m_i)
            safe_m = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(row_has & (m_i > -1e30), tl.exp2(m_i - safe_m), tl.where(row_has, 0.0, 1.0))
            p = tl.where(vis, tl.exp2(scores - safe_m[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_t.dtype), v_t).to(tl.float32)
            m_i = m_new

        o_bf = (acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]).to(tl.bfloat16).to(tl.float32)
        gv = tl.load(GATE + q_local[:, None] * s_gm + hq * D + d_offs[None, :],
                     mask=q_mask[:, None], other=0.0).to(tl.float32)
        tl.store(OUT + q_local[:, None] * s_om + hq * D + d_offs[None, :],
                 (o_bf * tl.sigmoid(gv)).to(tl.bfloat16), mask=q_mask[:, None])

    # -------------------------------------------------------------- DFlash-2 Assistant Kernels
    @triton.jit
    def _dflash_rms_qwen3_kernel(X, W, OUT, s_x, s_o, eps, K: tl.constexpr, BLOCK_K: tl.constexpr):
        r = tl.program_id(0)
        o = tl.arange(0, BLOCK_K)
        m = o < K
        xf = tl.load(X + r * s_x + o, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / K
        nrm = (xf * tl.rsqrt(var + eps)).to(tl.bfloat16)
        w = tl.load(W + o, mask=m, other=0.0).to(tl.bfloat16)
        tl.store(OUT + r * s_o + o, (nrm.to(tl.float32) * w.to(tl.float32)).to(tl.bfloat16), mask=m)

    @triton.jit
    def _dflash_grouped_conv2_kernel(
        X, DELTA, BASE, OUT,
        s_x, s_dm, s_dt, s_b, s_o,
        H: tl.constexpr, BLK: tl.constexpr, GSIZE: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        """1-launch block-local 2-tap grouped causal depthwise convolution (zero cross-lane bleed)."""
        m = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        c = hb * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        cm = c < H
        grp = c // GSIZE
        pos_in_blk = m % BLK

        cur = tl.load(X + m * s_x + c, mask=cm, other=0.0).to(tl.float32)
        b0 = tl.load(BASE + c, mask=cm, other=0.0).to(tl.float32)
        d0 = tl.load(DELTA + m * s_dm + grp, mask=cm, other=0.0).to(tl.float32)
        acc = (b0 + d0) * cur

        if pos_in_blk > 0:
            prev = tl.load(X + (m - 1) * s_x + c, mask=cm, other=0.0).to(tl.float32)
            b1 = tl.load(BASE + s_b + c, mask=cm, other=0.0).to(tl.float32)
            d1 = tl.load(DELTA + m * s_dm + s_dt + grp, mask=cm, other=0.0).to(tl.float32)
            acc = acc + (b1 + d1) * prev

        tl.store(OUT + m * s_o + c, acc.to(tl.bfloat16), mask=cm)

    @triton.jit
    def _dflash_qk_rope_kernel(
        Q, K, QW, KW, POS, COS, SIN, Q_OUT, K_OUT,
        s_qm, s_qh, s_km, s_kh, s_cs,
        eps,
        HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
        DO_Q: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        lo = tl.arange(0, HALF_D).to(tl.int64)
        hi = lo + HALF_D
        p = tl.load(POS + m).to(tl.int64)
        c_v = tl.load(COS + p * s_cs + lo)
        s_v = tl.load(SIN + p * s_cs + lo)

        if DO_Q and h < HQ:
            base = Q + m * s_qm + h * s_qh
            x1 = tl.load(base + lo).to(tl.float32)
            x2 = tl.load(base + hi).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = tl.rsqrt(var + eps)
            w1 = tl.load(QW + lo).to(tl.bfloat16).to(tl.float32)
            w2 = tl.load(QW + hi).to(tl.bfloat16).to(tl.float32)
            x1 = ((x1 * inv).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
            x2 = ((x2 * inv).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
            y1 = x1 * c_v - x2 * s_v
            y2 = x2 * c_v + x1 * s_v
            out_p = Q_OUT + m * s_qm + h * s_qh
            tl.store(out_p + lo, y1.to(tl.bfloat16))
            tl.store(out_p + hi, y2.to(tl.bfloat16))
        else:
            kh = (h - HQ) if DO_Q else h
            base = K + m * s_km + kh * s_kh
            x1 = tl.load(base + lo).to(tl.float32)
            x2 = tl.load(base + hi).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = tl.rsqrt(var + eps)
            w1 = tl.load(KW + lo).to(tl.bfloat16).to(tl.float32)
            w2 = tl.load(KW + hi).to(tl.bfloat16).to(tl.float32)
            x1 = ((x1 * inv).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
            x2 = ((x2 * inv).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
            y1 = x1 * c_v - x2 * s_v
            y2 = x2 * c_v + x1 * s_v
            out_p = K_OUT + m * s_km + kh * s_kh
            tl.store(out_p + lo, y1.to(tl.bfloat16))
            tl.store(out_p + hi, y2.to(tl.bfloat16))

    @triton.jit
    def _dflash_attn_packed_kernel(
        Q, KB, VB, KR, VR, LANE_IDS, P_STARTS, CTX_FLOORS, OUT,
        s_qm, s_qh, s_kbm, s_kbh, s_vbm, s_vbh,
        s_krb, s_krh, s_krr, s_vrb, s_vrh, s_vrr,
        s_om,
        SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        BLK: tl.constexpr, WINDOW: tl.constexpr, BM_Q: tl.constexpr, BN: tl.constexpr,
    ):
        """1-launch packed multi-lane DFlash-2 bidirectional-16 + SWA-2048 context attention.

        Grid: `(B, Hk)`. Packs all `BLK=16` block rows x `REP=4` query heads = `BM_Q=64` Tensor Core rows.
        Zero Python loop over lanes, zero host syncs -> 100% CUDA-graph capturable.
        """
        b = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        slot_b = tl.load(LANE_IDS + b).to(tl.int64)

        q_slots = tl.arange(0, BM_Q).to(tl.int64)
        q_r = q_slots // REP           # 0..15 within lane block
        q_rep = q_slots % REP          # 0..3 query head within KV group
        m_idx = b * BLK + q_r
        h_idx = hk * REP + q_rep
        d_offs = tl.arange(0, D).to(tl.int64)

        p_start = tl.load(P_STARTS + b).to(tl.int64)
        ctx_floor = tl.load(CTX_FLOORS + b).to(tl.int64)
        q_abs = p_start + q_r

        q_mat = tl.load(Q + m_idx[:, None] * s_qm + h_idx[:, None] * s_qh + d_offs[None, :])

        m_i = tl.full([BM_Q], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM_Q], dtype=tl.float32)
        acc = tl.zeros([BM_Q, D], dtype=tl.float32)

        # 1. Context SWA-2048 ring `[max(ctx_floor, p_start - WINDOW + 1), p_start)`
        ctx_lo = tl.maximum(ctx_floor, tl.maximum(0, p_start - WINDOW + 1))
        offs_n0 = tl.arange(0, BN).to(tl.int64)
        for n0 in range(ctx_lo, p_start, BN):
            offs_n = n0 + offs_n0
            in_ctx = offs_n < p_start
            rc = offs_n % WINDOW
            k_t = tl.load(KR + slot_b * s_krb + hk * s_krh + rc[None, :] * s_krr + d_offs[:, None],
                          mask=in_ctx[None, :], other=0.0)
            v_t = tl.load(VR + slot_b * s_vrb + hk * s_vrh + rc[:, None] * s_vrr + d_offs[None, :],
                          mask=in_ctx[:, None], other=0.0)
            scores = tl.dot(q_mat, k_t).to(tl.float32) * SCALE_L2
            vis = in_ctx[None, :] & ((q_abs[:, None] - offs_n[None, :]) < WINDOW)
            scores = tl.where(vis, scores, float("-inf"))
            m_tile = tl.max(scores, axis=1)
            row_has = m_tile > -1e30
            m_new = tl.where(row_has, tl.maximum(m_i, m_tile), m_i)
            safe_m = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(row_has & (m_i > -1e30), tl.exp2(m_i - safe_m), tl.where(row_has, 0.0, 1.0))
            p = tl.where(vis, tl.exp2(scores - safe_m[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_t.dtype), v_t).to(tl.float32)
            m_i = m_new

        # 2. Bidirectional block `[0..BLK-1]` (all 16 block tokens see all 16 block tokens)
        blk_n = tl.arange(0, BLK).to(tl.int64)
        bm_idx = b * BLK + blk_n
        kb_t = tl.load(KB + bm_idx[None, :] * s_kbm + hk * s_kbh + d_offs[:, None])
        vb_t = tl.load(VB + bm_idx[:, None] * s_vbm + hk * s_vbh + d_offs[None, :])
        scores_b = tl.dot(q_mat, kb_t).to(tl.float32) * SCALE_L2
        m_tile_b = tl.max(scores_b, axis=1)
        m_new_b = tl.maximum(m_i, m_tile_b)
        alpha_b = tl.where(m_i > -1e30, tl.exp2(m_i - m_new_b), 0.0)
        p_b = tl.exp2(scores_b - m_new_b[:, None])
        l_i = l_i * alpha_b + tl.sum(p_b, axis=1)
        acc = acc * alpha_b[:, None] + tl.dot(p_b.to(vb_t.dtype), vb_t).to(tl.float32)

        out_mat = (acc / l_i[:, None]).to(tl.bfloat16)
        tl.store(OUT + m_idx[:, None] * s_om + h_idx[:, None] * D + d_offs[None, :], out_mat)

    @triton.jit
    def _dflash_kv_scatter_pool_kernel(
        K_IN, V_IN, K_POOL, V_POOL, LANE_IDS, SLOTS, N_VALID,
        s_km, s_kh, s_vm, s_vh,
        s_kpb, s_kph, s_kpr, s_vpb, s_vph, s_vpr,
        HK: tl.constexpr, D: tl.constexpr,
    ):
        """1-launch graph-safe scatter of `[N, HK, D]` KV rows into `[MAX_LANES, HK, W, D]` pool."""
        m = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        nv = tl.load(N_VALID).to(tl.int64)
        if m >= nv:
            return
        lid = tl.load(LANE_IDS + m).to(tl.int64)
        sl = tl.load(SLOTS + m).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        kv = tl.load(K_IN + m * s_km + hk * s_kh + d_offs)
        vv = tl.load(V_IN + m * s_vm + hk * s_vh + d_offs)
        tl.store(K_POOL + lid * s_kpb + hk * s_kph + sl * s_kpr + d_offs, kv)
        tl.store(V_POOL + lid * s_vpb + hk * s_vph + sl * s_vpr + d_offs, vv)

    @triton.jit
    def _muse_attn_prep_multi_kernel(
        QKVG, ROW_LANE, ROW_LOCAL, DESC, COS, SIN, Q_OUT,
        s_qkv, s_qo_m, s_qo_h, s_cs,
        qk_eps, qk_scale,
        HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
        HAS_ROPE: tl.constexpr, USE_SLOT: tl.constexpr,
    ):
        """Packed multi-lane QK-norm (`* qk_scale`) + NeoX RoPE + KV scatter (1 launch across B lanes)."""
        m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = tl.load(ROW_LANE + m).to(tl.int64)
        rl = tl.load(ROW_LOCAL + m).to(tl.int64)
        db = DESC + b * 18
        lo = tl.arange(0, HALF_D).to(tl.int64)
        hi = lo + HALF_D
        row_ptr = QKVG + m * s_qkv

        if HAS_ROPE:
            pos_ptr = tl.load(db + 2).to(tl.pointer_type(tl.int64))
            p = tl.load(pos_ptr + rl).to(tl.int64)
            c_v = tl.load(COS + p * s_cs + lo)
            s_v = tl.load(SIN + p * s_cs + lo)

        if h < HQ:
            base = h * D
            x1 = tl.load(row_ptr + base + lo).to(tl.float32)
            x2 = tl.load(row_ptr + base + hi).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = 1.0 / tl.sqrt(var + qk_eps)
            x1 = ((x1 * inv).to(tl.bfloat16).to(tl.float32) * qk_scale).to(tl.bfloat16).to(tl.float32)
            x2 = ((x2 * inv).to(tl.bfloat16).to(tl.float32) * qk_scale).to(tl.bfloat16).to(tl.float32)
            if HAS_ROPE:
                y1 = x1 * c_v - x2 * s_v
                y2 = x2 * c_v + x1 * s_v
                x1, x2 = y1, y2
            q_ptr = Q_OUT + m * s_qo_m + h * s_qo_h
            tl.store(q_ptr + lo, x1.to(tl.bfloat16))
            tl.store(q_ptr + hi, x2.to(tl.bfloat16))
        else:
            kh = h - HQ
            if USE_SLOT:
                slot_ptr = tl.load(db + 3).to(tl.pointer_type(tl.int64))
                dst_r = tl.load(slot_ptr + rl).to(tl.int64)
                s_kd_h = tl.load(db + 10)
                s_vd_h = tl.load(db + 11)
            else:
                dst_r = rl
                s_kd_h = tl.load(db + 12)
                s_vd_h = tl.load(db + 13)
            k_dst = tl.load(db + 16).to(tl.pointer_type(tl.bfloat16))
            v_dst = tl.load(db + 17).to(tl.pointer_type(tl.bfloat16))
            k_base = (HQ + kh) * D
            x1 = tl.load(row_ptr + k_base + lo).to(tl.float32)
            x2 = tl.load(row_ptr + k_base + hi).to(tl.float32)
            var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv = 1.0 / tl.sqrt(var + qk_eps)
            x1 = (x1 * inv).to(tl.bfloat16).to(tl.float32)
            x2 = (x2 * inv).to(tl.bfloat16).to(tl.float32)
            if HAS_ROPE:
                y1 = x1 * c_v - x2 * s_v
                y2 = x2 * c_v + x1 * s_v
                x1, x2 = y1, y2
            k_ptr = k_dst + kh * s_kd_h + dst_r * D
            tl.store(k_ptr + lo, x1.to(tl.bfloat16))
            tl.store(k_ptr + hi, x2.to(tl.bfloat16))

            v_base = (HQ + HK + kh) * D
            v1 = tl.load(row_ptr + v_base + lo)
            v2 = tl.load(row_ptr + v_base + hi)
            v_ptr = v_dst + kh * s_vd_h + dst_r * D
            tl.store(v_ptr + lo, v1)
            tl.store(v_ptr + hi, v2)

    @triton.jit
    def _muse_attn_rows_split_tc_multi(
        Q, RG_LANE, RG_R0, DESC, PM, PL, PACC,
        s_qm, s_qh,
        SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        WINDOW: tl.constexpr, HAS_BLK: tl.constexpr,
        NA: tl.constexpr, SPLIT: tl.constexpr, NS: tl.constexpr,
        BM_Q: tl.constexpr, G: tl.constexpr, BN: tl.constexpr,
    ):
        """Packed multi-lane Tensor-Core split-K GQA attention (bit-identical to single-lane)."""
        rg = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        s = tl.program_id(2).to(tl.int64)

        b = tl.load(RG_LANE + rg).to(tl.int64)
        r0 = tl.load(RG_R0 + rg).to(tl.int64)
        db = DESC + b * 18
        row0 = tl.load(db + 0)
        M = tl.load(db + 1)
        KC = tl.load(db + 4).to(tl.pointer_type(tl.bfloat16))
        VC = tl.load(db + 5).to(tl.pointer_type(tl.bfloat16))
        KB = tl.load(db + 6).to(tl.pointer_type(tl.bfloat16))
        VB = tl.load(db + 7).to(tl.pointer_type(tl.bfloat16))
        CTL = tl.load(db + 8).to(tl.pointer_type(tl.int32))
        ANC = tl.load(db + 9).to(tl.pointer_type(tl.int32))
        s_kch = tl.load(db + 10)
        s_vch = tl.load(db + 11)
        s_kbh = tl.load(db + 12)
        s_vbh = tl.load(db + 13)
        s_ctl = tl.load(db + 14)
        s_anc = tl.load(db + 15)

        q_slots = tl.arange(0, BM_Q).to(tl.int64)
        q_g = q_slots // REP
        q_rep = q_slots % REP
        q_valid = (q_slots < G * REP) & ((r0 + q_g) < M)
        r_idx = tl.minimum(r0 + q_g, M - 1)
        r_glob = row0 + r_idx
        h_idx = hk * REP + q_rep
        d_offs = tl.arange(0, D).to(tl.int64)

        total_kv = tl.load(CTL + r_idx * s_ctl, mask=q_valid, other=0).to(tl.int64)
        L = tl.load(CTL + r0 * s_ctl + 1).to(tl.int64)

        if WINDOW > 0:
            kv_lo = tl.maximum(tl.zeros([BM_Q], dtype=tl.int64), total_kv - WINDOW)
            min_kv_lo = tl.min(tl.where(q_valid, kv_lo, 1 << 60), axis=0)
            base = (min_kv_lo // SPLIT) * SPLIT
            s_start = base + s * SPLIT
            row_lo = tl.maximum(kv_lo, s_start)
            row_hi = tl.minimum(total_kv, s_start + SPLIT)
        else:
            s_start = s * SPLIT
            row_lo = tl.full([BM_Q], s_start, dtype=tl.int64)
            row_hi = tl.minimum(total_kv, s_start + SPLIT)

        max_hi = tl.max(tl.where(q_valid, row_hi, 0), axis=0)
        slot = (r_glob * HQ + h_idx) * NS + s

        if s_start >= max_hi:
            tl.store(PL + slot, 0.0, mask=q_valid)
            return

        q_mat = tl.load(
            Q + r_glob[:, None] * s_qm + h_idx[:, None] * s_qh + d_offs[None, :],
            mask=q_valid[:, None],
            other=0.0,
        )

        m_i = tl.full([BM_Q], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM_Q], dtype=tl.float32)
        acc = tl.zeros([BM_Q, D], dtype=tl.float32)
        offs_n0 = tl.arange(0, BN).to(tl.int64)

        for n0 in range(s_start, max_hi, BN):
            offs_n = n0 + offs_n0
            in_range_n = offs_n < max_hi
            valid_tile = q_valid[:, None] & (offs_n[None, :] >= row_lo[:, None]) & (offs_n[None, :] < row_hi[:, None])
            is_blk_n = offs_n >= L

            n_diff = 0
            if n0 + BN > L:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                anc_slot = tl.load(
                    ANC + r_idx[:, None] * s_anc + tl.minimum(d_idx_n[None, :], NA - 1),
                    mask=valid_tile & is_blk_n[None, :],
                    other=offs_n[None, :],
                ).to(tl.int64)
                n_diff = tl.sum((valid_tile & is_blk_n[None, :] & (anc_slot != offs_n[None, :])).to(tl.int32))

            if n_diff == 0:
                if n0 + BN <= L:
                    slot_c = (offs_n % WINDOW) if HAS_BLK else offs_n
                    k_t = tl.load(
                        KC + hk * s_kch + slot_c[None, :] * D + d_offs[:, None],
                        mask=in_range_n[None, :], other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + slot_c[:, None] * D + d_offs[None, :],
                        mask=in_range_n[:, None], other=0.0,
                    )
                elif HAS_BLK:
                    ring_c = offs_n % WINDOW
                    blk_c = tl.maximum(offs_n - L, 0)
                    k_c = tl.load(
                        KC + hk * s_kch + ring_c[None, :] * D + d_offs[:, None],
                        mask=(in_range_n & (~is_blk_n))[None, :], other=0.0,
                    )
                    k_b = tl.load(
                        KB + hk * s_kbh + blk_c[None, :] * D + d_offs[:, None],
                        mask=(in_range_n & is_blk_n)[None, :], other=0.0,
                    )
                    k_t = tl.where(is_blk_n[None, :], k_b, k_c)
                    v_c = tl.load(
                        VC + hk * s_vch + ring_c[:, None] * D + d_offs[None, :],
                        mask=(in_range_n & (~is_blk_n))[:, None], other=0.0,
                    )
                    v_b = tl.load(
                        VB + hk * s_vbh + blk_c[:, None] * D + d_offs[None, :],
                        mask=(in_range_n & is_blk_n)[:, None], other=0.0,
                    )
                    v_tile = tl.where(is_blk_n[:, None], v_b, v_c)
                else:
                    k_t = tl.load(
                        KC + hk * s_kch + offs_n[None, :] * D + d_offs[:, None],
                        mask=in_range_n[None, :], other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + offs_n[:, None] * D + d_offs[None, :],
                        mask=in_range_n[:, None], other=0.0,
                    )

                scores = tl.dot(q_mat, k_t).to(tl.float32) * SCALE_L2
                scores = tl.where(valid_tile, scores, float("-inf"))
                m_tile = tl.max(scores, axis=1)
                row_has = m_tile > -1e30
                m_new = tl.where(row_has, tl.maximum(m_i, m_tile), m_i)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(row_has & (m_i > -1e30), tl.exp2(m_i - safe_m), tl.where(row_has, 0.0, 1.0))
                p = tl.where(valid_tile, tl.exp2(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
                m_i = m_new
            else:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                for gi in range(G):
                    rr = r0 + gi
                    if rr < M:
                        slot_mask = q_valid & (q_g == gi)
                        rr_hi = tl.minimum(tl.load(CTL + rr * s_ctl).to(tl.int64), s_start + SPLIT)
                        in_rr = offs_n < rr_hi
                        anc_g = tl.load(
                            ANC + rr * s_anc + tl.minimum(d_idx_n, NA - 1),
                            mask=in_rr & is_blk_n, other=0,
                        ).to(tl.int64)
                        if HAS_BLK:
                            ring_g = offs_n % WINDOW
                            blk_g = tl.maximum(anc_g - L, 0)
                            k_c = tl.load(
                                KC + hk * s_kch + ring_g[None, :] * D + d_offs[:, None],
                                mask=(in_rr & (~is_blk_n))[None, :], other=0.0,
                            )
                            k_b = tl.load(
                                KB + hk * s_kbh + blk_g[None, :] * D + d_offs[:, None],
                                mask=(in_rr & is_blk_n)[None, :], other=0.0,
                            )
                            k_tg = tl.where(is_blk_n[None, :], k_b, k_c)
                            v_c = tl.load(
                                VC + hk * s_vch + ring_g[:, None] * D + d_offs[None, :],
                                mask=(in_rr & (~is_blk_n))[:, None], other=0.0,
                            )
                            v_b = tl.load(
                                VB + hk * s_vbh + blk_g[:, None] * D + d_offs[None, :],
                                mask=(in_rr & is_blk_n)[:, None], other=0.0,
                            )
                            v_tg = tl.where(is_blk_n[:, None], v_b, v_c)
                        else:
                            slot_g = tl.where(is_blk_n, anc_g, offs_n)
                            k_tg = tl.load(
                                KC + hk * s_kch + slot_g[None, :] * D + d_offs[:, None],
                                mask=in_rr[None, :], other=0.0,
                            )
                            v_tg = tl.load(
                                VC + hk * s_vch + slot_g[:, None] * D + d_offs[None, :],
                                mask=in_rr[:, None], other=0.0,
                            )

                        scores_g = tl.dot(q_mat, k_tg).to(tl.float32) * SCALE_L2
                        valid_g = valid_tile & slot_mask[:, None]
                        scores_g = tl.where(valid_g, scores_g, float("-inf"))
                        m_tile_g = tl.max(scores_g, axis=1)
                        row_has_g = m_tile_g > -1e30
                        m_new_g = tl.where(row_has_g, tl.maximum(m_i, m_tile_g), m_i)
                        safe_m_g = tl.where(m_new_g > -1e30, m_new_g, 0.0)
                        alpha_g = tl.where(row_has_g & (m_i > -1e30), tl.exp2(m_i - safe_m_g), tl.where(row_has_g, 0.0, 1.0))
                        p_g = tl.where(valid_g, tl.exp2(scores_g - safe_m_g[:, None]), 0.0)
                        l_new_g = l_i * alpha_g + tl.sum(p_g, axis=1)
                        acc_new_g = acc * alpha_g[:, None] + tl.dot(p_g.to(v_tg.dtype), v_tg).to(tl.float32)

                        m_i = tl.where(slot_mask, m_new_g, m_i)
                        l_i = tl.where(slot_mask, l_new_g, l_i)
                        acc = tl.where(slot_mask[:, None], acc_new_g, acc)

        tl.store(PM + slot, m_i, mask=q_valid)
        tl.store(PL + slot, l_i, mask=q_valid)
        tl.store(PACC + slot[:, None] * D + d_offs[None, :], acc, mask=q_valid[:, None])


# ------------------------------------------------------------------ Public Python Entry Points
def nvfp4_w4a16(
    x: torch.Tensor,
    w,
    *,
    out: torch.Tensor | None = None,
    f32: bool = False,
    mult: float = 1.0,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Strict W4A16 ModelOpt NVFP4 matmul (`M=1..4096`), with true FP32 + fused softcap support."""
    assert x.dim() == 2 and x.shape[1] == w.K
    M = int(x.shape[0])
    out_dt = torch.float32 if f32 else torch.bfloat16
    if M == 0:
        res = torch.empty((0, w.N), dtype=out_dt, device=x.device)
        return res if out is None else out
    if not (x.is_cuda and HAVE_TRITON and w.w_s2.numel() == 1 and w.K % 128 == 0):
        y = w.matmul_ref(x, mode="w4a16", f32=f32)
        if f32:
            if mult != 1.0:
                y = y * float(mult)
            if softcap > 0.0:
                y = float(softcap) * torch.tanh(y / float(softcap))
        return y if out is None else out.copy_(y)

    xc = x.to(torch.bfloat16).contiguous()
    if xc.data_ptr() % 16:
        xc = xc.clone()
    s2 = float(w.s2_float)

    # 1. Fast SM121a CUDA register-direct kernel (M <= 128 for both bf16 & true-f32 lm_head):
    #    constant WK=16 contiguous K-split guarantees bitwise M=1 == M=K across M=1..128, and
    #    L2-swizzled grid(M_tiles, N_tiles) keeps W hot in L2 across sibling M-tiles at C4/C8.
    if M <= 128 and _have_sm121_e2m1():
        res = torch.empty((M, w.N), dtype=out_dt, device=x.device) if out is None else out
        ext = _cuda_ext()
        if f32:
            ext.w4a16_f32(xc, w.w_q, w.w_sf, s2, res, float(mult), float(softcap))
        else:
            ext.w4a16_bf16(xc, w.w_q, w.w_sf, s2, res)
        return res

    # 2. Large prefill BF16 (`M > 1024`, not `f32`): fast Triton unpack + cuBLAS BF16 GEMM (`81-85 TFLOPS`)
    if not f32 and M > 1024:
        w_bf = torch.empty((w.N, w.K), dtype=torch.bfloat16, device=x.device)
        ws_f8 = w.w_sf.view(torch.float8_e4m3fn)
        _muse_nvfp4_dequant_kernel[(triton.cdiv(w.N, 64), triton.cdiv(w.K, 256))](
            w.w_q, ws_f8, w_bf, w.N, w.K, s2,
            w.w_q.stride(0), ws_f8.stride(0), w_bf.stride(0),
            BLOCK_N=64, BLOCK_K=256, num_warps=4, num_stages=2,
        )
        y = F.linear(xc, w_bf)
        return y if out is None else out.copy_(y)

    # 3. Mid-M BF16 (`32 < M <= 1024`) and large-M FP32 (`lm_head` `M > 32`): Triton v2 hardware-decoded W4A16
    res = torch.empty((M, w.N), dtype=out_dt, device=x.device) if out is None else out
    ws_f8 = w.w_sf.view(torch.float8_e4m3fn)
    bm = 64 if M <= 64 else 128
    bn = 128
    _muse_w4a16_v2_kernel[(triton.cdiv(w.N, bn), triton.cdiv(M, bm))](
        xc, w.w_q, ws_f8, res, M, w.N, w.K // 128, s2, float(mult), float(softcap),
        xc.stride(0), w.w_q.stride(0), ws_f8.stride(0), res.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, OUT_F32=bool(f32), USE_SOFTCAP=bool(softcap > 0.0),
        HW_E2M1=_have_sm121_e2m1(), num_warps=8, num_stages=2,
    )
    return res


def nvfp4_embed_lookup(w, ids: torch.Tensor, *, eps: float | None = None,
                       out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """1-launch Triton NVFP4 embedding row lookup with optional weightless FP32 `pow` RMSNorm."""
    orig_shape = ids.shape
    flat = ids.reshape(-1).long()
    M = int(flat.numel())
    if M == 0:
        return torch.empty((*orig_shape, w.K), dtype=out_dtype, device=ids.device)
    if not (ids.is_cuda and HAVE_TRITON and out_dtype == torch.bfloat16 and w.w_s2.numel() == 1):
        raw = w.lookup_rows(ids, out_dtype=out_dtype)
        return raw if eps is None else rms_pow_weightless(raw, eps)
    out = torch.empty((M, w.K), dtype=torch.bfloat16, device=ids.device)
    ws_f8 = w.w_sf.view(torch.float8_e4m3fn)
    bk = triton.next_power_of_2(w.K)
    _muse_embed_nvfp4_kernel[(M,)](
        flat, w.w_q, ws_f8, out, float(w.s2_float), float(eps or 0.0),
        w.w_q.stride(0), ws_f8.stride(0), out.stride(0),
        K=w.K, BLOCK_K=bk, APPLY_NORM=(eps is not None), num_warps=8,
    )
    return out.view(*orig_shape, w.K)


def rms_pow_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    if not (x.is_cuda and HAVE_TRITON and x.dtype == torch.bfloat16 and x.dim() == 2):
        xf = x.to(torch.float32)
        return (xf * torch.pow(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps), -0.5)).to(x.dtype)
    M, K = x.shape
    if M == 0:
        return x.clone()
    xc = x.contiguous()
    out = torch.empty_like(xc)
    _rms_pow_weightless_kernel[(M,)](
        xc, out, xc.stride(0), out.stride(0), float(eps),
        K=K, BLOCK_K=triton.next_power_of_2(K), num_warps=8,
    )
    return out


def rms_centered_rsqrt(x: torch.Tensor, w_plus1_f32: torch.Tensor, eps: float) -> torch.Tensor:
    if not (x.is_cuda and HAVE_TRITON and x.dtype == torch.bfloat16 and x.dim() == 2):
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * w_plus1_f32).to(x.dtype)
    M, K = x.shape
    if M == 0:
        return x.clone()
    xc = x.contiguous()
    out = torch.empty_like(xc)
    _rms_weighted_kernel[(M,)](
        xc, w_plus1_f32, out, xc.stride(0), out.stride(0), float(eps),
        K=K, BLOCK_K=triton.next_power_of_2(K), USE_RSQRT=True, num_warps=8,
    )
    return out


def postnorm_res_add(h: torch.Tensor, y: torch.Tensor, w_plus1_f32: torch.Tensor, post_eps: float) -> torch.Tensor:
    if not (h.is_cuda and HAVE_TRITON and h.dtype == torch.bfloat16 and h.dim() == 2):
        yf = y.to(torch.float32)
        post = (yf * torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + float(post_eps)) * w_plus1_f32).to(h.dtype)
        return (h + post).to(h.dtype)
    M, K = h.shape
    if M == 0:
        return h.clone()
    hc, yc = h.contiguous(), y.contiguous()
    out = torch.empty_like(hc)
    _postnorm_res_add_kernel[(M,)](
        hc, yc, w_plus1_f32, out, hc.stride(0), yc.stride(0), out.stride(0), float(post_eps),
        K=K, BLOCK_K=triton.next_power_of_2(K), num_warps=8,
    )
    return out


def rms_uncentered_pow(x: torch.Tensor, w_f32: torch.Tensor, eps: float) -> torch.Tensor:
    if not (x.is_cuda and HAVE_TRITON and x.dtype == torch.bfloat16 and x.dim() == 2):
        xf = x.to(torch.float32)
        return (xf * torch.pow(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps), -0.5) * w_f32).to(x.dtype)
    M, K = x.shape
    if M == 0:
        return x.clone()
    xc = x.contiguous()
    out = torch.empty_like(xc)
    _rms_weighted_kernel[(M,)](
        xc, w_f32, out, xc.stride(0), out.stride(0), float(eps),
        K=K, BLOCK_K=triton.next_power_of_2(K), USE_RSQRT=False, num_warps=8,
    )
    return out


def swiglu_bf16(gu: torch.Tensor) -> torch.Tensor:
    if not (gu.is_cuda and HAVE_TRITON and gu.dtype == torch.bfloat16 and gu.dim() == 2):
        g, u = gu.chunk(2, dim=-1)
        return (F.silu(g.to(torch.float32)) * u.to(torch.float32)).to(gu.dtype)
    M, two_i = gu.shape
    I = two_i // 2
    guc = gu.contiguous()
    out = torch.empty((M, I), dtype=torch.bfloat16, device=gu.device)
    if M == 0:
        return out
    _swiglu_kernel[(M, triton.cdiv(I, 512))](guc, out, guc.stride(0), out.stride(0), I=I, BLOCK=512, num_warps=4)
    return out


def sigmoid_mul_bf16(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not (o.is_cuda and HAVE_TRITON and o.dtype == torch.bfloat16 and o.dim() == 2):
        return (o.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))).to(o.dtype)
    M, N = o.shape
    oc = o if o.stride(1) == 1 else o.contiguous()
    gc = gate if gate.stride(1) == 1 else gate.contiguous()
    out = torch.empty((M, N), dtype=oc.dtype, device=oc.device)
    if M == 0:
        return out
    _sigmoid_mul_kernel[(M, triton.cdiv(N, 512))](oc, gc, out, oc.stride(0), gc.stride(0), out.stride(0),
                                                  N=N, BLOCK=512, num_warps=4)
    return out


# ------------------------------------------------------------------ RoPE Tables & Attention Entry Points
_ROPE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
# Retained CUDA RoPE tables superseded by a larger allocation so previously captured CUDA graphs
# baking in raw device pointers never read freed/reused VRAM (Issue #192).
_ROPE_RETIRED: list[tuple[torch.Tensor, torch.Tensor]] = []


def _canon_device(device: torch.device | str) -> torch.device:
    """Resolve unindexed `torch.device('cuda')` to concrete `cuda:<index>` for stable cache/device checks."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


def rope_tables_f32(max_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached FP32 NeoX `(cos, sin)` tables `[cap, head_dim // 2]` matching `apply_neox_rope`."""
    dev = _canon_device(device)
    key = (str(dev), int(head_dim), float(theta))
    cur = _ROPE_CACHE.get(key)
    need = max(4096, int(max_len))
    if cur is None or cur[0].shape[0] < need:
        if cur is not None and cur[0].device.type == "cuda":
            _ROPE_RETIRED.append(cur)
        cap = max(need, cur[0].shape[0] * 2 if cur is not None else need)
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
        pos = torch.arange(cap, device=dev, dtype=torch.float32)
        angles = pos[:, None] * inv_freq[None, :]
        cur = _ROPE_CACHE[key] = (angles.cos().contiguous(), angles.sin().contiguous())
    return cur


def attn_prep_cuda(
    qkvg: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    *,
    hq: int,
    hk: int,
    d: int,
    qk_eps: float,
    qk_scale: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    use_slot: bool,
) -> torch.Tensor:
    """1-launch fused QK-norm (`* qk_scale`) + optional NeoX RoPE + KV scatter -> `q [M, hq, d]`."""
    M = int(qkvg.shape[0])
    q_out = torch.empty((M, hq, d), dtype=torch.bfloat16, device=qkvg.device)
    if M == 0:
        return q_out
    qkvgc = qkvg.contiguous()
    has_rope = cos is not None and sin is not None
    cs_dummy = cos if has_rope else q_out
    sn_dummy = sin if has_rope else q_out
    _muse_attn_prep_kernel[(M, hq + hk)](
        qkvgc, pos, slot, cs_dummy, sn_dummy, q_out, k_dst, v_dst,
        qkvgc.stride(0), q_out.stride(0), q_out.stride(1),
        k_dst.stride(0), k_dst.stride(1), v_dst.stride(0), v_dst.stride(1),
        cos.stride(0) if has_rope else 0,
        float(qk_eps), float(qk_scale),
        HQ=hq, HK=hk, D=d, HALF_D=d // 2,
        HAS_ROPE=has_rope, USE_SLOT=use_slot,
        num_warps=2,
    )
    return q_out


def _global_split_plan(ns: int, split_kv: int = SPLIT_KV) -> tuple[int, int]:
    """Return `(eff_ns, eff_split)` covering `ns * split_kv` keys while capping `eff_ns <= MAX_GLOBAL_NS`.

    For all `ns <= 512` (contexts up to 262,144), returns `(ns, 512)` unchanged.
    For `ns = 1024` (512k) returns `(512, 1024)`; for `ns = 2048` (1M) returns `(512, 2048)`,
    keeping `pacc` scratch <= 536 MB at M=64 and combine 4x faster with bitwise `M=1 == M=K` parity.
    """
    ns_i = max(1, int(ns))
    if ns_i <= MAX_GLOBAL_NS:
        return ns_i, int(split_kv)
    mult = (ns_i + MAX_GLOBAL_NS - 1) // MAX_GLOBAL_NS
    p = 1
    while p < mult:
        p *= 2
    return MAX_GLOBAL_NS, int(split_kv) * p


def attn_rows_cuda(
    q: torch.Tensor,
    gate: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    bk: torch.Tensor | None,
    bv: torch.Tensor | None,
    ctl: torch.Tensor,
    anc: torch.Tensor,
    ns: int,
    *,
    window: int | None,
    bufs: dict,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast multi-row (`G=4`) Tensor-Core split-K GQA attention + fused `sigmoid(gate)` (graph-safe)."""
    M, HQ, D = q.shape
    HK = kc.shape[0]
    REP = HQ // HK
    has_blk = window is not None
    win = int(window) if has_blk else 0
    if has_blk:
        eff_ns, eff_split = SWA_NS, SPLIT_KV
    else:
        eff_ns, eff_split = _global_split_plan(ns)
    na = int(anc.shape[1])

    b = bufs.setdefault(("muse_attn", eff_ns, M, win), {})
    if not b:
        n_part = M * HQ * eff_ns
        b["pm"] = torch.empty((n_part,), dtype=torch.float32, device=q.device)
        b["pl"] = torch.empty((n_part,), dtype=torch.float32, device=q.device)
        b["pacc"] = torch.empty((n_part, D), dtype=torch.float32, device=q.device)
    if out is None:
        out = torch.empty((M, HQ * D), dtype=torch.bfloat16, device=q.device)

    # Keep `(G, BM_Q, num_warps)` constant across ALL `M = 1..32` so `tl.dot` emits the exact same
    # MMA tile & K-reduction schedule at `M=1` and `M=K` -> 0.00000 bitwise `M=1 == M=K` row invariance
    # across all 52 layers while keeping only 2 CTAs at M=16 / 4 at M=32 (`~1.7x` higher KV BW at 128k).
    G = 8 if REP >= 8 else 4
    bm_q = max(16, G * REP)
    kb_ptr = bk if has_blk else kc
    vb_ptr = bv if has_blk else vc
    scale_l2 = (D ** -0.5) * _LOG2E
    nwarps = 8 if bm_q >= 128 else 4

    _muse_attn_rows_split_tc[(triton.cdiv(M, G), HK, eff_ns)](
        q, kc, vc, kb_ptr, vb_ptr, ctl, anc, b["pm"], b["pl"], b["pacc"],
        q.stride(0), q.stride(1),
        kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        kb_ptr.stride(0), kb_ptr.stride(1), vb_ptr.stride(0), vb_ptr.stride(1),
        ctl.stride(0), anc.stride(0),
        M, scale_l2,
        HQ=HQ, REP=REP, D=D, WINDOW=win, HAS_BLK=has_blk,
        NA=na, SPLIT=eff_split, NS=eff_ns, BM_Q=bm_q, G=G, BN=64,
        num_warps=nwarps, num_stages=2,
    )
    gc = gate if (gate.dim() == 2 and gate.stride(1) == 1) else gate.contiguous()
    _muse_attn_rows_combine_gate[(M, HQ)](
        b["pm"], b["pl"], b["pacc"], gc, out,
        gc.stride(0), out.stride(0),
        HQ=HQ, D=D, NS=eff_ns, num_warps=2,
    )
    return out


def attn_multi_rows_cuda(
    qkvg: torch.Tensor,
    row_lane: torch.Tensor,
    row_local: torch.Tensor,
    rg_lane: torch.Tensor,
    rg_r0: torch.Tensor,
    desc: torch.Tensor,
    *,
    hq: int,
    hk: int,
    d: int,
    qk_eps: float,
    qk_scale: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    window: int | None,
    ns: int,
    na: int,
    bufs: dict,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed 3-launch multi-lane target attention (`prep` + `split_tc` + `combine_gate`)."""
    M_tot = int(qkvg.shape[0])
    RG_tot = int(rg_lane.shape[0])
    REP = hq // hk
    has_blk = window is not None
    win = int(window) if has_blk else 0
    if has_blk:
        eff_ns, eff_split = SWA_NS, SPLIT_KV
    else:
        eff_ns, eff_split = _global_split_plan(ns)
    G = 8 if REP >= 8 else 4
    bm_q = max(16, G * REP)
    nwarps = 8 if bm_q >= 128 else 4
    use_slot = not has_blk

    qkvgc = qkvg if (qkvg.stride(1) == 1) else qkvg.contiguous()
    q_out = torch.empty((M_tot, hq, d), dtype=torch.bfloat16, device=qkvg.device)
    has_rope = cos is not None and sin is not None
    cs_dummy = cos if has_rope else q_out
    sn_dummy = sin if has_rope else q_out

    _muse_attn_prep_multi_kernel[(M_tot, hq + hk)](
        qkvgc, row_lane, row_local, desc, cs_dummy, sn_dummy, q_out,
        qkvgc.stride(0), q_out.stride(0), q_out.stride(1),
        cos.stride(0) if has_rope else 0,
        float(qk_eps), float(qk_scale),
        HQ=hq, HK=hk, D=d, HALF_D=d // 2,
        HAS_ROPE=has_rope, USE_SLOT=use_slot,
        num_warps=2,
    )

    b = bufs.setdefault(("muse_attn_multi", eff_ns, M_tot, win), {})
    if not b:
        n_part = M_tot * hq * eff_ns
        b["pm"] = torch.empty((n_part,), dtype=torch.float32, device=qkvg.device)
        b["pl"] = torch.empty((n_part,), dtype=torch.float32, device=qkvg.device)
        b["pacc"] = torch.empty((n_part, d), dtype=torch.float32, device=qkvg.device)
    if out is None:
        out = torch.empty((M_tot, hq * d), dtype=torch.bfloat16, device=qkvg.device)

    scale_l2 = (d ** -0.5) * _LOG2E
    _muse_attn_rows_split_tc_multi[(RG_tot, hk, eff_ns)](
        q_out, rg_lane, rg_r0, desc, b["pm"], b["pl"], b["pacc"],
        q_out.stride(0), q_out.stride(1),
        scale_l2,
        HQ=hq, REP=REP, D=d, WINDOW=win, HAS_BLK=has_blk,
        NA=int(na), SPLIT=eff_split, NS=eff_ns, BM_Q=bm_q, G=G, BN=64,
        num_warps=nwarps, num_stages=2,
    )
    gate = qkvgc[:, -(hq * d):]
    _muse_attn_rows_combine_gate[(M_tot, hq)](
        b["pm"], b["pl"], b["pacc"], gate, out,
        gate.stride(0), out.stride(0),
        HQ=hq, D=d, NS=eff_ns, num_warps=2,
    )
    return out


def attn_swa_chunk_cuda(
    q: torch.Tensor,
    gate: torch.Tensor,
    kr: torch.Tensor,
    vr: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    L: int,
    *,
    window: int,
) -> torch.Tensor:
    """O(T * window) FlashAttention-2 style SWA-2048 chunk prefill with fused `sigmoid(gate)`."""
    T, HQ, D = q.shape
    HK = kr.shape[0]
    REP = HQ // HK
    out = torch.empty((T, HQ * D), dtype=torch.bfloat16, device=q.device)
    if T == 0:
        return out
    gc = gate if (gate.dim() == 2 and gate.stride(1) == 1) else gate.contiguous()
    scale_l2 = (D ** -0.5) * _LOG2E
    bm = 64
    _muse_swa_chunk_kernel[(triton.cdiv(T, bm), HQ)](
        q, gc, kr, vr, k_new, v_new, out,
        q.stride(0), q.stride(1), gc.stride(0),
        kr.stride(0), kr.stride(1), vr.stride(0), vr.stride(1),
        k_new.stride(0), k_new.stride(1), v_new.stride(0), v_new.stride(1),
        out.stride(0),
        int(L), int(T), scale_l2,
        HQ=HQ, REP=REP, D=D, WINDOW=int(window), BM=bm, BN=64,
        num_warps=4, num_stages=2,
    )
    return out


def attn_global_chunk_cuda(
    q: torch.Tensor,
    gate: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    L: int,
    T: int,
) -> torch.Tensor:
    """Native PyTorch FlashAttention `enable_gqa=True` (`87-90 TFLOPS` up to 256k) + fused `sigmoid(gate)`."""
    from torch.nn.attention.bias import causal_lower_right
    qh = q.transpose(0, 1).unsqueeze(0)          # [1, HQ, T, D]
    kh = kc[:, :L + T, :].unsqueeze(0)           # [1, HK, L+T, D]
    vh = vc[:, :L + T, :].unsqueeze(0)           # [1, HK, L+T, D]
    o = F.scaled_dot_product_attention(
        qh, kh, vh, attn_mask=causal_lower_right(T, L + T), enable_gqa=True
    )
    o_flat = o.squeeze(0).transpose(0, 1).contiguous().view(T, -1)
    return sigmoid_mul_bf16(o_flat, gate)


# ------------------------------------------------------------------ DFlash-2 Assistant Entry Points
def dflash_rms_qwen3(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if not (x.is_cuda and HAVE_TRITON and x.dtype == torch.bfloat16 and x.dim() == 2):
        dt = x.dtype
        xf = x.to(torch.float32)
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        return (xf * inv).to(dt) * (w if w.dtype == dt else w.to(dt))
    M, K = x.shape
    if M == 0:
        return x.clone()
    xc = x.contiguous()
    out = torch.empty_like(xc)
    _dflash_rms_qwen3_kernel[(M,)](
        xc, w, out, xc.stride(0), out.stride(0), float(eps),
        K=K, BLOCK_K=triton.next_power_of_2(K), num_warps=8,
    )
    return out


def dflash_grouped_conv2(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    *,
    block_size: int = 16,
    group_size: int = 16,
) -> torch.Tensor:
    """1-launch Triton 2-tap block-local grouped causal convolution for DFlash-2."""
    M, H = x.shape
    if M == 0:
        return x.clone()
    xc, dc, bc = x.contiguous(), delta.contiguous(), base.contiguous()
    out = torch.empty_like(xc)
    _dflash_grouped_conv2_kernel[(M, triton.cdiv(H, 256))](
        xc, dc, bc, out,
        xc.stride(0), dc.stride(0), dc.stride(1), bc.stride(0), out.stride(0),
        H=H, BLK=int(block_size), GSIZE=int(group_size), BLOCK_H=256,
        num_warps=4,
    )
    return out


def dflash_qk_norm_rope(
    q: torch.Tensor | None,
    k: torch.Tensor,
    q_norm: torch.Tensor | None,
    k_norm: torch.Tensor,
    pos: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """1-launch QK Qwen3-RMSNorm + NeoX RoPE for DFlash-2 assistant."""
    M, HK, D = k.shape
    k_out = torch.empty_like(k)
    if q is not None:
        HQ = int(q.shape[1])
        q_out = torch.empty_like(q)
        _dflash_qk_rope_kernel[(M, HQ + HK)](
            q, k, q_norm, k_norm, pos, cos, sin, q_out, k_out,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), cos.stride(0),
            float(eps), HQ=HQ, HK=HK, D=D, HALF_D=D // 2, DO_Q=True, num_warps=2,
        )
        return q_out, k_out
    _dflash_qk_rope_kernel[(M, HK)](
        k, k, k_norm, k_norm, pos, cos, sin, k_out, k_out,
        k.stride(0), k.stride(1), k.stride(0), k.stride(1), cos.stride(0),
        float(eps), HQ=0, HK=HK, D=D, HALF_D=D // 2, DO_Q=False, num_warps=2,
    )
    return None, k_out


def dflash_attn_packed(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    k_rings: torch.Tensor,
    v_rings: torch.Tensor,
    p_starts: torch.Tensor,
    *,
    ctx_floors: torch.Tensor | None = None,
    lane_ids: torch.Tensor | None = None,
    block_size: int = 16,
    window: int = 2048,
) -> torch.Tensor:
    """1-launch packed multi-lane DFlash-2 attention (`[B*16, Hq*D]`)."""
    M, HQ, D = q.shape
    B = int(p_starts.shape[0])
    HK = int(k_rings.shape[1])
    REP = HQ // HK
    out = torch.empty((M, HQ * D), dtype=torch.bfloat16, device=q.device)
    if B == 0:
        return out
    lids = lane_ids if lane_ids is not None else torch.arange(B, dtype=torch.int32, device=q.device)
    cfloors = ctx_floors if ctx_floors is not None else torch.zeros((B,), dtype=torch.long, device=q.device)
    scale_l2 = (D ** -0.5) * _LOG2E
    _dflash_attn_packed_kernel[(B, HK)](
        q, k_blk, v_blk, k_rings, v_rings, lids, p_starts, cfloors, out,
        q.stride(0), q.stride(1),
        k_blk.stride(0), k_blk.stride(1), v_blk.stride(0), v_blk.stride(1),
        k_rings.stride(0), k_rings.stride(1), k_rings.stride(2),
        v_rings.stride(0), v_rings.stride(1), v_rings.stride(2),
        out.stride(0),
        scale_l2,
        HQ=HQ, REP=REP, D=D, BLK=int(block_size), WINDOW=int(window),
        BM_Q=int(block_size) * REP, BN=64,
        num_warps=4, num_stages=2,
    )
    return out


def dflash_kv_scatter_pool(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool_l: torch.Tensor,
    v_pool_l: torch.Tensor,
    lane_ids: torch.Tensor,
    slots: torch.Tensor,
    n_valid: torch.Tensor,
) -> None:
    """1-launch graph-safe scatter of `[M, HK, D]` KV rows into `[MAX_LANES, HK, W, D]` pool."""
    M, HK, D = k.shape
    if M == 0:
        return
    kc = k if k.stride(2) == 1 else k.contiguous()
    vc = v if v.stride(2) == 1 else v.contiguous()
    _dflash_kv_scatter_pool_kernel[(M, HK)](
        kc, vc, k_pool_l, v_pool_l, lane_ids, slots, n_valid,
        kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        k_pool_l.stride(0), k_pool_l.stride(1), k_pool_l.stride(2),
        v_pool_l.stride(0), v_pool_l.stride(1), v_pool_l.stride(2),
        HK=HK, D=D, num_warps=2,
    )


__all__ = [
    "ANC_MAX",
    "DOWN_PREFILL_STRIP",
    "HAVE_TRITON",
    "SPLIT_KV",
    "SWA_NS",
    "attn_global_chunk_cuda",
    "attn_multi_rows_cuda",
    "attn_prep_cuda",
    "attn_rows_cuda",
    "attn_swa_chunk_cuda",
    "class_of",
    "dflash_attn_packed",
    "dflash_grouped_conv2",
    "dflash_kv_scatter_pool",
    "dflash_qk_norm_rope",
    "dflash_rms_qwen3",
    "nvfp4_dynamic_mm_prequant",
    "nvfp4_dynamic_w4a4",
    "nvfp4_embed_lookup",
    "nvfp4_static_w4a4",
    "nvfp4_swiglu_down",
    "nvfp4_w4a16",
    "postnorm_res_add",
    "quantize_nvfp4_dynamic",
    "rms_centered_rsqrt",
    "rms_pow_weightless",
    "rms_uncentered_pow",
    "rope_tables_f32",
    "sigmoid_mul_bf16",
    "swiglu_bf16",
    "warmup_nvfp4_dynamic",
    "warmup_nvfp4_weight",
]
