"""Qwen4-MoE (`qwen4_moe`) declarative model description on TandemEngine ops/passes/serving.

Pure declarative model description (`engine/methods/serving/serving:JointServing`):
  - `embed_tokens` -> optional `Qwen4ImageRows` (multimodal ViT + 3D M-RoPE)
  - 4-stream Hyper-Connections (`Qwen4MixerHC`: `hc_count=4`, `hc_lowrank=256`, grouped `(1+w)` RMSNorm)
  - Layer 1 pre-site PLE (`Qwen4PLEOp`: 16-head n-gram hash -> `row_dim=128` embedding table ->
    key/value/query norm + signed-sqrt sigmoid gate + dilated `K=4, dil=3` causal depthwise conv)
  - 40 hybrid layers (`10 x [3 GDN + 1 QSA]`):
      * 30 GDN layers (`MixGDN`, `sigmoid_gate=True`, `commit="parked"`, `capture_commit=True`)
      * 10 QSA layers (`Qwen4QSAAttnOp`, 16Q/2KV `D=256`, interleaved sigmoid gate, QK-norm `(1+w)`,
        partial RoPE 64-dim / 3D M-RoPE, block-4 QSA indexer with `budget=2048` + tail)
      * 40 Sparse MoE + gated shared expert layers (`Qwen4MoEOp`: 256 routed experts top-8 `I=512`
        in NVFP4/MXFP8/BF16 + sigmoid-gated shared SwiGLU expert `I=512`)
  - Optional graph-safe ring `Qwen4Tap` at DFlash2 `target_layer_ids` (`[19, 23, 27, 31, 35]`)
    contracting the 4-stream HC output via `hc_contract(h, 4) = h.unflatten(-1, (4, H)).mean(-2)`
  - Final `hyper_connection_mixer` -> `lm_head` -> `Pick`
"""

from __future__ import annotations

import json
import math
import os
import types
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.formats.bf16 import Plain
from engine.methods.formats.mxfp8 import MXFP8MoEBank, MXFP8Weight, dequant_mxfp8_block32
from engine.methods.formats.nvfp4 import NVFP4MoEBank, dequant_nvfp4_block16
from engine.methods.manifest import Manifest
from engine.methods.ops.base import ROWS, Op, Props, Residual, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_gdn import MixGDN
from engine.methods.ops.pick import Pick
from engine.methods.ops.tap import sink_of
from engine.methods.passes import stage as ST
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.qwen4_moe import knobs as _knobs  # noqa: F401
from engine.models.qwen4_moe import names as N
from engine.models.qwen4_moe.config import Qwen4MoeConfig
from engine.settings import SETTINGS as _S

BLOCK_ROWS = 32
CHUNK_ROWS = 4096

_R = Props(True, "R", True)
_G = Props(False, "G", False)


# ------------------------------------------------------------------ Row-invariant dense linear helpers & formats
def host_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-wise linear projection on CPU so `M=1` and `M=2..32` are bitwise identical."""
    dt = torch.float32 if f32 else x.dtype
    if x.shape[0] == 0:
        y = torch.empty((0, w.shape[0]), dtype=dt, device=x.device)
    elif x.shape[0] == 1:
        y = F.linear(x.float(), w.float()) if f32 else F.linear(x, w if w.dtype == x.dtype else w.to(x.dtype))
    else:
        if f32:
            wf = w.float()
            y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(x.shape[0])], dim=0)
        else:
            wc = w if w.dtype == x.dtype else w.to(x.dtype)
            y = torch.cat([F.linear(x[i:i + 1], wc) for i in range(x.shape[0])], dim=0)
    if f32 and y.dtype != torch.float32:
        y = y.float()
    return y if out is None else out.copy_(y)


def dev_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-invariant CUDA linear for `M <= BLOCK_ROWS` so `M=1 == M=2..32` bitwise."""
    xc = x.contiguous()
    if xc.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and (xc.shape[1] & 7) == 0:
        from tools.k_nvfp4_moe import bf16_linear_rows_cuda
        return bf16_linear_rows_cuda(xc, w, out=out, f32=f32)
    if xc.shape[0] <= 1:
        y = F.linear(xc.float(), w.float()) if f32 else F.linear(xc, w if w.dtype == xc.dtype else w.to(xc.dtype))
    else:
        if f32:
            wf = w.float()
            y = torch.cat([F.linear(xc[i:i + 1].float(), wf) for i in range(xc.shape[0])], dim=0)
        else:
            wc = w if w.dtype == xc.dtype else w.to(xc.dtype)
            y = torch.cat([F.linear(xc[i:i + 1], wc) for i in range(xc.shape[0])], dim=0)
    return y if out is None else out.copy_(y)


class _FP8PCWeight:
    """Per-output-channel static FP8 E4M3 weight for SM121a MMA decode + `_scaled_mm` prefill."""

    __slots__ = ("N", "K", "w_u8", "w_fp8_t", "scale", "scale_t", "dtype", "device")

    def __init__(self, w_fp8: torch.Tensor, scale: torch.Tensor):
        self.N = int(w_fp8.shape[0])
        self.K = int(w_fp8.shape[1])
        self.w_u8 = w_fp8.view(torch.uint8)
        self.w_fp8_t = w_fp8.t()
        self.scale = scale.view(-1).contiguous()
        self.scale_t = scale.view(1, -1).contiguous()
        self.dtype = torch.float8_e4m3fn
        self.device = w_fp8.device

    @classmethod
    def from_bf16(cls, w: torch.Tensor) -> "_FP8PCWeight":
        wf = w.float()
        sc = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
        q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return cls(q, sc)

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (self.w_u8.view(torch.float8_e4m3fn).float() * self.scale[:, None]).to(dtype)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.N, self.K)

    def numel(self) -> int:
        return int(self.w_u8.numel())

    def element_size(self) -> int:
        return 1


class FP8PCFormat(Format):
    name = "fp8_pc"

    def handles(self, w) -> bool:
        return isinstance(w, _FP8PCWeight)

    def bind(self, w: _FP8PCWeight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")
        dev_t = torch.device(device) if device is not None else None
        sm12x = False
        if dev_t is not None and dev_t.type == "cuda":
            from engine.models.qwen4_moe import kernels as KQ
            sm12x = KQ.is_sm12x_cuda(dev_t)

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, w.N), dtype=dt, device=x.device) if out is None else out
            if x.is_cuda and (not chunk or M <= BLOCK_ROWS):
                if sm12x and x.dtype == torch.bfloat16 and M <= 64 and (w.K % 64) == 0:
                    from engine.models.qwen4_moe import kernels as KQ
                    return KQ.fp8_mma_linear_fast(x, w.w_u8, w.scale, out=out, f32=f32)
                from tools.k_sm121_mma import fp8_mma_linear_rows_cuda
                return fp8_mma_linear_rows_cuda(x.contiguous(), w.w_u8, w.scale, out=out, f32=f32)
            if x.is_cuda and x.dtype == torch.bfloat16 and (w.K & 7) == 0 and (w.N & 7) == 0:
                if sm12x:
                    from engine.models.qwen4_moe import kernels as KQ
                    cached = KQ.get_cached_fp8(x)
                    xq, sx = cached if cached is not None else KQ.quant_fp8_fast(x)
                    y = KQ.fp8_scaled_mm(xq, sx, w.w_fp8_t, w.scale_t, f32=f32)
                else:
                    from tools.k_sm121_mma import quant_fp8_rows_cuda
                    x_fp8, sx = quant_fp8_rows_cuda(x.contiguous())
                    y = torch._scaled_mm(x_fp8, w.w_fp8_t, scale_a=sx, scale_b=w.scale_t, out_dtype=torch.bfloat16)
                    if f32:
                        y = y.float()
                return y if out is None else out.copy_(y)
            wb = w.dequant(dtype=x.dtype)
            y = F.linear(x, wb) if x.is_cuda else host_rows(x, wb, f32=f32)
            if f32 and y.dtype != torch.float32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else _G,
            launches=("linear",) if chunk else ("fp8_mma_linear_rows",),
            scalars={"format": self.name, "N": w.N, "K": w.K},
        )


class NVFP4LinearFormat(Format):
    name = "nvfp4_lin"

    def handles(self, w) -> bool:
        return isinstance(w, N.NVFP4LinearWeight)

    def bind(self, w: N.NVFP4LinearWeight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, w.N), dtype=dt, device=x.device) if out is None else out
            if not x.is_cuda:
                wd = w.dequant(dtype=torch.float32 if f32 else x.dtype)
                return host_rows(x, wd, out=out, f32=f32)
            if not chunk or M <= BLOCK_ROWS:
                from engine.models.qwen4_moe import kernels as KQ
                if KQ.is_sm12x_cuda(x.device) and (w.K % 128) == 0:
                    if not f32 and M <= 64 and x.dtype == torch.bfloat16:
                        return KQ.nvfp4_linear_ldg(x, w.w_q, w.w_sf, w.w_rs, out=out)
                    from tools.k_sm121_mma import nvfp4_linear_mma_rows_cuda
                    return nvfp4_linear_mma_rows_cuda(x.contiguous(), w.w_q, w.w_sf, w.w_rs, out=out, f32=f32)
            wd = w.dequant(dtype=x.dtype)
            y = F.linear(x, wd)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else _G,
            launches=("nvfp4_chunk",) if chunk else ("nvfp4_linear_mma_rows",),
            scalars={"format": self.name, "N": w.N, "K": w.K},
        )


class MXFP8LinearFormat(Format):
    name = "mxfp8_lin"

    def handles(self, w) -> bool:
        return isinstance(w, MXFP8Weight)

    def bind(self, w: MXFP8Weight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")
        N_out, K_in = int(w.weight.shape[0]), int(w.weight.shape[1])

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, N_out), dtype=dt, device=x.device) if out is None else out
            if x.is_cuda and (not chunk or M <= BLOCK_ROWS):
                return w.matmul(x.contiguous(), out=out, f32=f32)
            wd = dequant_mxfp8_block32(w.weight, w.scale_inv, out_dtype=torch.float32 if f32 else x.dtype)
            if not x.is_cuda:
                return host_rows(x, wd, out=out, f32=f32)
            y = F.linear(x, wd)
            if f32 and y.dtype != torch.float32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else _G,
            launches=("mxfp8_chunk",) if chunk else ("mxfp8_linear_rows",),
            scalars={"format": self.name, "N": N_out, "K": K_in},
        )


def _maybe_quant_dense(w, dense_fmt: str, cuda: bool):
    if not cuda or not torch.is_tensor(w) or w.dtype != torch.bfloat16:
        return w
    if dense_fmt == "fp8" and (w.shape[1] % 64) == 0 and (w.shape[0] % 8) == 0:
        return _FP8PCWeight.from_bf16(w)
    return w


# ------------------------------------------------------------------ Exact norms & RoPE helpers
def _rms_plus_one(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    """`Qwen4MoeTextRMSNorm`: `(x_f32 * rsqrt(mean(x_f32^2) + eps) * (1.0 + w_f32)).to(x.dtype)`."""
    orig_shape = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig_shape[:-1], -1, group_size)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        y = y.reshape(orig_shape)
    return (y * (1.0 + w.float())).to(x.dtype)


def _rms_plus_one_rows(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    if x.shape[0] <= 1:
        return _rms_plus_one(x, w, eps, group_size)
    return torch.cat([_rms_plus_one(x[i:i + 1], w, eps, group_size) for i in range(x.shape[0])], dim=0)


def _fp32_gated_norm(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, sigmoid: bool) -> torch.Tensor:
    """Exact fp32 `Qwen4MoeTextRMSNormGated` (used when `dtype == torch.float32` on CPU)."""
    dt = o.dtype
    of = o.float()
    normed = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(dt)
    y = w.to(dt) * normed
    gate = torch.sigmoid(z.float()) if sigmoid else F.silu(z.float())
    return (y.float() * gate).to(dt)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`x [..., D]`, `cos/sin [..., rd]` (broadcastable) -> partial NeoX RoPE on `[:rd]`."""
    rd = cos.shape[-1]
    xr, xn = x[..., :rd], x[..., rd:]
    x_rot = (xr * cos) + (_rotate_half(xr) * sin)
    return torch.cat((x_rot, xn), dim=-1)


def _build_rope_tables(max_len: int, rotary_dim: int, theta: float, device, dtype: torch.dtype):
    """Precompute `[max_len, rotary_dim]` cos/sin tables matching `Qwen4MoeTextRotaryEmbedding`."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(device=device, dtype=dtype).contiguous()
    sin = emb.sin().to(device=device, dtype=dtype).contiguous()
    return cos, sin, inv_freq.to(device=device)


# ------------------------------------------------------------------ 4-stream Hyper-Connections Residual
try:
    import triton as _triton
    import triton.language as _tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False

if _HAVE_TRITON:

    @_triton.jit
    def _qwen4_hc_mix_up_kernel(
        A, N_ptr, W, OUT,
        M, H, R,
        s_am, s_nm, s_wn, s_om,
        BM: _tl.constexpr, BN: _tl.constexpr, BK: _tl.constexpr,
    ):
        """Fused chunk HC up-projection + sigmoid*n + 4-stream mean (zero `[M, 4H]` intermediate)."""
        pm = _tl.program_id(0)
        pn = _tl.program_id(1)
        rm = pm * BM + _tl.arange(0, BM)
        rn = pn * BN + _tl.arange(0, BN)
        mm = rm < M
        mn = rn < H
        acc_x = _tl.zeros((BM, BN), dtype=_tl.float32)
        for s in _tl.static_range(4):
            row_w = s * H + rn
            u = _tl.zeros((BM, BN), dtype=_tl.float32)
            for k0 in range(0, R, BK):
                rk = k0 + _tl.arange(0, BK)
                mk = rk < R
                a_blk = _tl.load(A + rm[:, None] * s_am + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0).to(_tl.bfloat16)
                w_blk = _tl.load(W + row_w[:, None] * s_wn + rk[None, :], mask=mn[:, None] & mk[None, :], other=0.0).to(_tl.bfloat16)
                u = _tl.dot(a_blk, _tl.trans(w_blk), u)
            sig_u = _tl.sigmoid(u.to(_tl.bfloat16).to(_tl.float32)).to(_tl.bfloat16).to(_tl.float32)
            n_blk = _tl.load(N_ptr + rm[:, None] * s_nm + (s * H + rn)[None, :], mask=mm[:, None] & mn[None, :], other=0.0).to(_tl.float32)
            acc_x += sig_u * n_blk
        out_blk = (acc_x * 0.25).to(_tl.bfloat16)
        _tl.store(OUT + rm[:, None] * s_om + rn[None, :], out_blk, mask=mm[:, None] & mn[None, :])


def _hc_mix_up_chunk(a: torch.Tensor, n: torch.Tensor, wu: torch.Tensor, hc: int) -> torch.Tensor:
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
    u = F.linear(a, wu.to(a.dtype))
    return (torch.sigmoid(u.float()) * n.float()).view(M, hc, H).mean(1).to(a.dtype)


def _hc_w_f32(w) -> torch.Tensor:
    return w.dequant(torch.float32) if hasattr(w, "dequant") else w.float()


class Qwen4MixerHC(Residual):
    """4-stream Hyper-Connections residual (`hc_count=4`, `hc_lowrank=256`).

    - On CUDA (`bfloat16`): uses `tools/fn_kernels.{hc_norm, gemv, gemv_mix, mix_up, mix_up_a, inject_norm}`.
    - On CPU (`float32` or `bfloat16`): exact row-by-row torch arithmetic in `dtype` (zero premature bf16 cast in fp32).
    - `pre_step`: preserves precomputed `n` when an observer-like pre-op (e.g. `Qwen4Tap`) returns `h` unchanged.
    - `end_step`: optionally records pre-mixer 4-stream `h` (`[M, hc*H]`) into `part.state.hc_sink` for MTP drafting.
    """

    name = "qwen4.mixer_hc"

    def __init__(self, hidden: int, streams: int, eps: float, dtype: torch.dtype = torch.bfloat16, fused_mix: bool = False):
        self.H = int(hidden)
        self.hc = int(streams)
        self.eps = float(eps)
        self.dtype = dtype
        self.fused_mix = bool(fused_mix)

    @staticmethod
    def _host(device) -> bool:
        return device is None or torch.device(device).type != "cuda"

    def _sc(self, **kw) -> dict:
        return {"hidden": self.H, "streams": self.hc, "eps": self.eps, "fused_mix": self.fused_mix, **kw}

    def start(self, regime: str, device=None, norm=None) -> Step:
        check_regime(regime)
        H, eps = self.H, self.eps
        if self._host(device) or self.dtype == torch.float32:
            def run(ctx, h):
                return _rms_plus_one_rows(h, norm, eps, group_size=H)
        else:
            from engine.models.qwen4_moe import kernels as KQ
            if KQ.is_sm12x_cuda(device) and self.dtype == torch.bfloat16:
                def run(ctx, h):
                    return KQ.hc_norm(h, norm, H, eps)
            else:
                from tools import fn_kernels as K

                def run(ctx, h):
                    return K.hc_norm(h, norm, H, eps)
        return Step(self.name, f"{self.name}.start/{regime}", run, _R, launches=("hc_norm",), scalars=self._sc())

    def _mix(self, device, down, up, prequant_fp8: bool = False, prequant_nv4: bool = False):
        hc, dt = self.hc, self.dtype
        if self._host(device) or dt == torch.float32:
            wd = _hc_w_f32(down)
            wu = _hc_w_f32(up)
            R = int(wu.shape[1])

            def mix(n: torch.Tensor):
                outs_x, outs_di = [], []
                for i in range(n.shape[0]):
                    nr = n[i:i + 1]
                    if dt == torch.float32:
                        di_r = F.linear(nr.float(), wd)
                        a = F.silu(di_r[:, :R] / hc)
                        u = F.linear(a, wu)
                        xr = (torch.sigmoid(u) * nr.float()).view(1, hc, -1).mean(1)
                    else:
                        di_r = F.linear(nr.float(), wd)
                        a = F.silu(di_r[:, :R].to(dt).float() / hc).to(dt)
                        u = F.linear(a.float(), wu)
                        xr = (torch.sigmoid(u) * nr.float()).view(1, hc, -1).mean(1).to(dt)
                    outs_x.append(xr)
                    outs_di.append(di_r)
                return torch.cat(outs_x, dim=0), torch.cat(outs_di, dim=0)

            return mix, ("gemv", "mix_up")

        from engine.models.qwen4_moe import kernels as KQ
        int8 = hasattr(down, "q") and hasattr(up, "q") and down.q.dtype == torch.int8 and up.q.dtype == torch.int8
        R = int(up.q.shape[1]) if hasattr(up, "q") else int(up.shape[1])

        # SM121a native BF16 fast path: Tensor-Core hc_open_mma (M <= 64, bit-exact + fused FP8/NVFP4 pre-quant)
        # and native-BF16 zero-cast chunk prefill (F.linear -> hc_silu_bf16 -> hc_mix_up_chunk_bf16).
        if (
            not int8
            and dt == torch.bfloat16
            and torch.is_tensor(down)
            and torch.is_tensor(up)
            and down.dtype == torch.bfloat16
            and up.dtype == torch.bfloat16
            and KQ.is_sm12x_cuda(device)
        ):
            def mix_sm121(n: torch.Tensor):
                if n.shape[0] >= 1024:
                    return KQ.hc_open_chunk_from_n(n, down, up, hc, slab=1024)
                if n.shape[0] > 64:
                    KQ.clear_last_x(n.device)
                    di = F.linear(n, down)
                    a = KQ.hc_silu_bf16(di, R, hc)
                    return KQ.hc_mix_up_chunk_bf16(a, n, up, hc), di
                return KQ.hc_open_mma(n, down, up, hc, prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4)

            return mix_sm121, ("hc_open_mma",)

        from tools import fn_kernels as K

        def _chunk_mix(n: torch.Tensor):
            wd = down.dequant(n.dtype) if hasattr(down, "dequant") else down.to(n.dtype)
            di = F.linear(n, wd).float()
            a = F.silu(di[:, :R].to(n.dtype).float() / hc).to(n.dtype)
            wu = up.dequant(n.dtype) if hasattr(up, "dequant") else up
            return _hc_mix_up_chunk(a, n, wu, hc), di

        if self.fused_mix and int8:
            def mix(n):
                if n.shape[0] > BLOCK_ROWS:
                    return _chunk_mix(n)
                di, a = K.gemv_mix(n, down, R, hc)
                return K.mix_up_a(a, n, up, hc), di
            return mix, ("gemv_mix", "mix_up_a")

        def mix(n):
            if n.shape[0] > BLOCK_ROWS:
                return _chunk_mix(n)
            di = K.gemv(n, down)
            return K.mix_up(di, n, up, hc), di
        return mix, ("gemv", "mix_up")

    def open(self, regime: str, device=None, down=None, up=None, prequant_fp8: bool = False, prequant_nv4: bool = False) -> Step:
        check_regime(regime)
        mix, launches = self._mix(device, down, up, prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4)
        return Step(self.name, f"{self.name}.open/{regime}", lambda ctx, n: mix(n), _R, launches=launches, scalars=self._sc())

    def final(self, regime: str, device=None, down=None, up=None, prequant_fp8: bool = False, prequant_nv4: bool = False) -> Step:
        check_regime(regime)
        mix, launches = self._mix(device, down, up, prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4)
        return Step(self.name, f"{self.name}.final/{regime}", lambda ctx, n: mix(n)[0], _R, launches=launches, scalars=self._sc())

    def close(self, regime: str, device=None, rank: int = 0, next_norm=None) -> Step:
        check_regime(regime)
        hc, eps, R, dt, H = self.hc, self.eps, int(rank), self.dtype, self.H
        if self._host(device) or dt == torch.float32:
            def run(ctx, h0, out, di):
                rows = []
                for i in range(h0.shape[0]):
                    hr, outr, dr = h0[i:i + 1], out[i:i + 1], di[i:i + 1]
                    if dt == torch.float32:
                        inj = 2.0 * torch.sigmoid(dr[:, R:R + hc] / hc)
                        prod = (outr.float()[:, None, :] * inj[:, :, None]).reshape(hr.shape)
                        rows.append(hr.float() + prod)
                    else:
                        inj = 2.0 * torch.sigmoid(dr[:, R:R + hc].to(dt).float() / hc)
                        prod = (outr.float()[:, None, :] * inj[:, :, None]).to(dt)
                        rows.append((hr.float() + prod.float().reshape(hr.shape)).to(dt))
                h = torch.cat(rows, dim=0)
                n = _rms_plus_one_rows(h, next_norm, eps, group_size=H) if next_norm is not None else None
                return h, n
        else:
            from engine.models.qwen4_moe import kernels as KQ
            if KQ.is_sm12x_cuda(device) and dt == torch.bfloat16:
                if regime == "chunk" and not self.fused_mix:
                    def run(ctx, h0, out, di):
                        return KQ.inject_norm(h0, out, di, R, next_norm, hc, eps, inplace=(h0.shape[0] >= 512))
                else:
                    def run(ctx, h0, out, di):
                        return KQ.inject_norm(h0, out, di, R, next_norm, hc, eps)
            else:
                from tools import fn_kernels as K

                def run(ctx, h0, out, di):
                    return K.inject_norm(h0, out, di, R, next_norm, hc, eps)
        return Step(self.name, f"{self.name}.close/{regime}", run, _R, launches=("inject_norm",), scalars=self._sc(rank=R))

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("residual binds open/close per site")

    def begin_step(self, regime: str, device=None) -> Step:
        check_regime(regime)
        hc = self.hc
        return Step(self.name, f"{self.name}.begin/{regime}", lambda ctx, e: (e.repeat(1, hc), None), _R,
                    launches=("repeat",), scalars=self._sc())

    def open_step(self, regime: str, device=None, norm=None, down=None, up=None, prequant_fp8: bool = False, prequant_nv4: bool = False) -> Step:
        start, mix = self.start(regime, device, norm), self.open(regime, device, down, up, prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4)
        slab_ok = (
            regime == "chunk"
            and not self._host(device)
            and not self.fused_mix
            and self.dtype == torch.bfloat16
            and torch.is_tensor(down) and down.dtype == torch.bfloat16
            and torch.is_tensor(up) and up.dtype == torch.bfloat16
        )
        if slab_ok:
            from engine.models.qwen4_moe import kernels as KQ
            slab_ok = KQ.is_sm12x_cuda(device)
        hc, eps = self.hc, self.eps

        def run(ctx, s):
            h, n = s
            if slab_ok and n is None and h.shape[0] >= 512:
                from engine.models.qwen4_moe import kernels as KQ
                x, di = KQ.hc_open_chunk_from_h(h, norm, down, up, hc, eps, slab=512)
                return x, di, (h, None)
            if n is None:
                n = start(ctx, h)
            x, di = mix(ctx, n)
            return x, di, (h, n)

        return Step(self.name, f"{self.name}.site/{regime}", run, _R, subs=(start, mix),
                    launches=start.launches + mix.launches, scalars=self._sc())

    def close_step(self, regime: str, device=None, rank: int = 0, next_norm=None) -> Step:
        c = self.close(regime, device, rank=rank, next_norm=next_norm)
        return Step(self.name, c.name, lambda ctx, s, y, di: c(ctx, s[0], y, di), c.props, launches=c.launches,
                    scalars=c.scalars, subs=(c,))

    def pre_step(self, regime: str, device=None, step=None) -> Step:
        check_regime(regime)

        def run(ctx, s):
            h2 = step(ctx, s[0])
            # Preserve precomputed `n` when a tap/no-op returns the identical stream tensor.
            return (h2, s[1]) if (h2 is s[0]) else (h2, None)

        return Step(self.name, f"{self.name}.pre/{regime}", run, step.props, launches=step.launches, subs=(step,))

    def end_step(self, regime: str, device=None, norm=None, down=None, up=None, prequant_fp8: bool = False, prequant_nv4: bool = False) -> Step:
        start, fin = self.start(regime, device, norm), self.final(regime, device, down, up, prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4)
        slab_ok = (
            regime == "chunk"
            and not self._host(device)
            and not self.fused_mix
            and self.dtype == torch.bfloat16
            and torch.is_tensor(down) and down.dtype == torch.bfloat16
            and torch.is_tensor(up) and up.dtype == torch.bfloat16
        )
        if slab_ok:
            from engine.models.qwen4_moe import kernels as KQ
            slab_ok = KQ.is_sm12x_cuda(device)
        hc, eps = self.hc, self.eps

        def run(ctx, s):
            h, n = s
            for p in ctx.parts:
                hc_sink = getattr(p.state, "hc_sink", None)
                if hc_sink is not None:
                    rows_h = h[p.sl] if len(ctx.parts) > 1 else h[:int(p.M)]
                    hc_sink.record(p, rows_h, chunk=(regime == "chunk"))
            if slab_ok and n is None and h.shape[0] >= 512:
                from engine.models.qwen4_moe import kernels as KQ
                return KQ.hc_open_chunk_from_h(h, norm, down, up, hc, eps, slab=512)[0]
            return fin(ctx, start(ctx, h) if n is None else n)

        return Step(self.name, f"{self.name}.end/{regime}", run, _R, subs=(start, fin),
                    launches=start.launches + fin.launches, scalars=self._sc())


# ------------------------------------------------------------------ Multimodal ImageRows for 4-stream HC
class Qwen4ImageRows(ImageRows):
    """Inject vision embeddings repeated across `hc_count` streams + stage 3D M-RoPE on chunk prefill."""

    name = "qwen4.image_rows"

    def __init__(self, hc_count: int, rope_cos: torch.Tensor, rope_sin: torch.Tensor, inv_freq: torch.Tensor):
        super().__init__(rope=None)
        self.hc = int(hc_count)
        self.cos = rope_cos
        self.sin = rope_sin
        self.inv = inv_freq

    def _chunk(self, p, h: torch.Tensor, a: int, own: bool = False):
        mm = getattr(p.state, "mm", None)
        if mm is None:
            return h, False
        s0, M = int(p.start), int(p.M)
        e0 = s0 + M
        if e0 > mm.n:
            raise ValueError(f"prompt chunk past prompt ({e0} > {mm.n}) with images attached")
        hit = [s for s in mm.spans if s.start < e0 and s.start + s.n > s0]
        if hit:
            h = h if own else h.clone()
            for s in hit:
                x = mm.embeds(s.image)
                lo, hi = max(s.start, s0), min(s.start + s.n, e0)
                h[a + lo - s0:a + hi - s0] = x[lo - s.start:hi - s.start].to(device=h.device, dtype=h.dtype).repeat(1, self.hc)
        # Stage 3D M-RoPE cos/sin whenever coordinates differ from 1D staged `pos`.
        pos3 = mm.pos3[:, s0:e0]
        staged = torch.arange(s0, e0, dtype=pos3.dtype) + int(getattr(p.state, "delta", 0))
        other = (pos3[1] != pos3[0]) | (pos3[2] != pos3[0])
        if bool(other.any()) or not torch.equal(pos3[0], staged):
            dev = self.cos.device
            at = pos3[0].to(dev)
            cos = self.cos[at].clone()
            sin = self.sin[at].clone()
            if bool(other.any()):
                from engine.vision import mrope_cos_sin
                rows = other.nonzero().view(-1)
                axes = torch.as_tensor(list(mm.axes), dtype=torch.long)
                c, s = mrope_cos_sin(pos3[:, rows], self.inv.to("cpu"), axes, dtype=self.cos.dtype)
                r = rows.to(dev)
                cos[r], sin[r] = c.to(dev), s.to(dev)
            p.d["rope_cos"], p.d["rope_sin"] = cos.contiguous(), sin.contiguous()
        return h, bool(hit)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        if regime != "chunk":
            return [Step(self.name, f"{self.name}/{regime}", lambda ctx, h: h, _R, scalars={"hc": self.hc})]

        def run(ctx, h):
            if len(ctx.parts) == 1:
                return self._chunk(ctx.parts[0], h, 0)[0]
            out, changed = h, False
            for p in ctx.parts:
                out, hit = self._chunk(p, out, p.sl.start, own=changed)
                changed = changed or hit
            return out

        return [Step(self.name, f"{self.name}/{regime}", run, _R, launches=("copy",), scalars={"hc": self.hc})]


# ------------------------------------------------------------------ Graph-safe DFlash2 HC Tap
class Qwen4Tap(Op):
    """Graph-safe ring tap contracting 4-stream HC output `[M, hc*H]` -> `[M, H]` into `TapSink`."""

    name = "qwen4.tap"

    def __init__(self, key: int, hc_count: int, hidden_size: int, mode: str = "hc_mean"):
        self.key = int(key)
        self.hc = int(hc_count)
        self.H = int(hidden_size)
        self.mode = mode

    def _contract(self, rows_h: torch.Tensor) -> torch.Tensor:
        if self.mode == "stream0":
            return rows_h[:, :self.H].contiguous()
        if self.mode == "stream_sum":
            return rows_h.view(-1, self.hc, self.H).sum(dim=1)
        # Default `hc_mean` matches SGLang `hc_contract(h, hc_count) = h.unflatten(-1, (hc, H)).mean(-2)`.
        return rows_h.view(-1, self.hc, self.H).mean(dim=1)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        key = self.key
        chunk = (regime == "chunk")

        def run(ctx, h):
            cap = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            for p in ctx.parts:
                sink = sink_of(p)
                if sink is not None and key in sink.rows:
                    rows_h = h[p.sl] if len(ctx.parts) > 1 else h[:int(p.M)]
                    c = self._contract(rows_h)
                    slot_col = p.d.get("slot")
                    if not chunk and slot_col is not None and slot_col.numel() >= c.shape[0]:
                        idx = slot_col[:c.shape[0]].long()
                        if sink.ring:
                            idx = idx % sink.cap
                        sink.rows[key].index_copy_(0, idx, c)
                        if not cap:
                            sink.hi[key] = int(p.start) + int(c.shape[0])
                    else:
                        sink.write_range(key, int(p.start), c)
            return h

        return [Step(self.name, f"{self.name}/{regime}", run, _R,
                     scalars={"key": key, "hc": self.hc, "mode": self.mode})]

    def commit_step(self) -> Step:
        key = self.key

        def run(cctx):
            if not cctx.moved:
                return
            sink = getattr(cctx.state, "taps", None)
            if sink is None or key not in sink.rows:
                return
            buf = sink.rows[key]
            src = (cctx.d["src"] % sink.cap) if sink.ring else cctx.d["src"]
            dst = (cctx.d["dst"] % sink.cap) if sink.ring else cctx.d["dst"]
            buf.index_copy_(0, dst, buf.index_select(0, src))

        return Step(self.name, f"{self.name}.commit", run, _R, stateful=True, lanes="each",
                    launches=("index_copy",), scalars={"key": key})


# ------------------------------------------------------------------ Graph-safe Multi-Lane Entry Table Pool
#: every multi-lane table pool, so the joint graph cache's drop resets their capture slots (`reset_multi_pools`)
_MULTI_POOLS: "weakref.WeakSet" = weakref.WeakSet()


def reset_multi_pools() -> None:
    """The joint graphs were dropped: no live graph replays a capture slot any more, so every pool starts over."""
    for pool in list(_MULTI_POOLS):
        pool.reset()


class _MultiEntPool:
    """Pre-allocated pinned-host + device table pool for multi-lane CUDA kernels (100% capture-safe, zero allocs).

    A capture takes a slot of its own (its graph replays that slot's H2D copy), one per distinct lane layout, slots
    1 .. slots - 1. The joint graph cache holds at most 64 graphs (`GraphCache.max_graphs`) and resets every pool
    when it drops them (`reset_multi_pools`, its `on_drop`), so the 128 capture slots never wrap onto a live graph's."""

    def __init__(self, device: torch.device, max_lanes: int = 16, width: int = 16, slots: int = 129, dtype=torch.int64):
        self.max_lanes = int(max_lanes)
        self.width = int(width)
        self.slots = int(slots)
        self.dtype = dtype
        shape = (self.slots, self.max_lanes, self.width) if self.width > 1 else (self.slots, self.max_lanes)
        self.h = torch.zeros(shape, dtype=dtype, pin_memory=True)
        self.d = torch.zeros(shape, dtype=dtype, device=device)
        self.ev = torch.cuda.Event()
        self.ev.record()
        self._cap_map: dict = {}
        self._next_cap = 1
        _MULTI_POOLS.add(self)

    def reset(self) -> None:
        """Forget every capture's slot (the graphs that replayed them are gone)."""
        self._cap_map.clear()
        self._next_cap = 1

    def write(self, key, arr: np.ndarray) -> torch.Tensor:
        n = int(arr.shape[0])
        cap = bool(torch.cuda.is_current_stream_capturing())
        if cap:
            s = self._cap_map.get(key)
            if s is None:
                s = self._next_cap
                self._next_cap = 1 + (self._next_cap % (self.slots - 1))
                self._cap_map[key] = s
        else:
            self.ev.synchronize()
            s = 0
        self.h.numpy()[s, :n] = arr
        dst = self.d[s, :n]
        dst.copy_(self.h[s, :n], non_blocking=True)
        if not cap:
            self.ev.record()
        return dst


# ------------------------------------------------------------------ PLE Pre-Site Op
class _PleWindowCol:
    def __init__(self, dists: tuple[int, ...], slen: int, tag: str):
        self.dists = tuple(int(d) for d in dists)
        self.slen = int(slen)
        self.__qualname__ = f"qwen4_ple_src.{tag}.{slen}"

    def __call__(self, w: ST.Walk) -> np.ndarray:
        if w.chain:
            i = np.arange(w.M)[:, None]
            d = np.asarray(self.dists, dtype=np.int32)[None, :]
            return np.where(i - d >= 0, i - d, -1 - (self.slen - (d - i))).astype(np.int32)
        from tools import fn_seq_kernels as SK
        return np.asarray(SK.window_src(w.parents, self.dists, self.slen), dtype=np.int32)


def _gpu_ngram_ids_from_windows(windows: torch.Tensor, ng_hash, dev_bufs: dict) -> torch.Tensor:
    """Vectorized pure-tensor n-gram hash on any device (zero host sync, CUDA-graph-capturable).

    `windows`: `[M, ngram_size]` int64 (`[t_{-(N-1)}, ..., t_{-1}, t_0]`), returns `[M, n_heads]` int64.
    """
    dev = windows.device
    k = str(dev)
    bufs = dev_bufs.get(k)
    if bufs is None:
        bufs = dev_bufs[k] = (
            ng_hash.mult.to(dev),
            ng_hash.sizes.to(dev),
            ng_hash.offsets.to(dev),
        )
    mult, sizes, offs = bufs
    eos = ng_hash.eos
    N_ng = ng_hash.ngram_size
    hpn = ng_hash.heads_per_ngram

    # Backward EOS scan within each row's N-token window:
    # shifted[0] = w[:, N-1]; shifted[s] = eos if any of w[:, N-s .. N-2] == eos else w[:, N-1-s].
    shifted = [windows[:, N_ng - 1]]
    eos_seen = torch.zeros(windows.shape[0], dtype=torch.bool, device=dev)
    for s in range(1, N_ng):
        tok_s = windows[:, N_ng - 1 - s]
        shifted.append(torch.where(eos_seen, eos, tok_s))
        eos_seen = eos_seen | (tok_s == eos)

    blocks = []
    for n in range(2, N_ng + 1):
        a = (n - 2) * hpn
        b = a + hpn
        mixed = shifted[0] * mult[0]
        for p in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[p] * mult[p])
        rids = torch.remainder(mixed.unsqueeze(-1), sizes[a:b].view(1, -1))
        blocks.append(rids + offs[a:b].view(1, -1))
    return torch.cat(blocks, dim=-1)


class Qwen4PLEOp(Op):
    """Per-Layer N-Gram Embedding pre-site op (`ple_layer_ids = [2]` -> 0-based `layer_idx = 1`).

    State:
      - Section `ple.conv.{li}`: `[1, hc*H, (K-1)*dil]` (`[1, 8192, 9]`) conv history, oldest first.
      - Section `ple.ctx.{li}`: `[1, ngram_size-1]` (`[1, 2]`) int64 stored as `(token_id - eos)` so
        zero-initialized state automatically decodes as `[eos, eos]` with zero special reset hooks.
      - Scratch `ple.gvn.{li}`: `[ROWS, hc*H]` normed gated values kept across verify -> commit.
    """

    name = "qwen4.ple"
    stateful = True
    commit_graph = True

    def __init__(
        self,
        layer: int,
        cfg: Qwen4MoeConfig,
        ng_hash,
        table,
        key_proj: Linear,
        value_proj: Linear,
        norm_key: torch.Tensor,
        norm_query: torch.Tensor,
        norm_conv: torch.Tensor,
        conv_w: torch.Tensor,
        dtype: torch.dtype,
        kv_proj: Linear | None = None,
    ):
        self.layer = int(layer)
        self.H = cfg.hidden_size
        self.hc = cfg.hc_count
        self.C = cfg.hc_hidden_size
        self.eps = cfg.rms_norm_eps
        self.ng_hash = ng_hash
        self.table = table
        self.key_proj = key_proj
        self.value_proj = value_proj
        self.kv_proj = kv_proj
        self.norm_key = norm_key
        self.norm_query = norm_query
        self.norm_conv = norm_conv
        self.wc = conv_w.reshape(self.C, -1).to(dtype).contiguous()
        self.K = int(self.wc.shape[1])
        self.dil = int(cfg.ngram_size)
        self.slen = (self.K - 1) * self.dil
        self.clen = int(ng_hash.context_len)
        self.eos = int(ng_hash.eos)
        self.dtype = dtype
        self._conv_dists = tuple(self.dil * (self.K - 1 - j) for j in range(self.K - 1))  # (9, 6, 3)
        self._ctx_dists = tuple(range(self.clen, 0, -1))  # (2, 1)
        self._conv_key = f"ple.conv.{self.layer}"
        self._ctx_key = f"ple.ctx.{self.layer}"
        self._gvn_key = f"ple.gvn.{self.layer}"
        self._dev_hash_bufs: dict = {}

    def weights(self) -> dict:
        out = {
            "norm_key": self.norm_key,
            "norm_query": self.norm_query,
            "norm_conv": self.norm_conv,
            "conv": self.wc,
        }
        if getattr(self.table, "device_resident", False) and hasattr(self.table, "weight"):
            out["ngram_table"] = self.table.weight
        if self.kv_proj is not None:
            out.update({f"kv_proj.{k}": v for k, v in self.kv_proj.weights().items()})
        else:
            for tag, op in (("key_proj", self.key_proj), ("value_proj", self.value_proj)):
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        return StateDecl(
            sections=(
                Section(self._conv_key, (1, self.C, self.slen), self.dtype),
                Section(self._ctx_key, (1, self.clen), torch.int64),
            ),
            scratch=((self._gvn_key, (ROWS, self.C), self.dtype),),
        )

    def columns(self) -> tuple:
        return ("tok", "ple_csrc", "ple_tsrc")

    def column(self, name: str):
        if name == "ple_csrc":
            return ST.Column("ple_csrc", ST.INT32, len(self._conv_dists),
                             _PleWindowCol(self._conv_dists, self.slen, "conv"))
        if name == "ple_tsrc":
            return ST.Column("ple_tsrc", ST.INT32, len(self._ctx_dists),
                             _PleWindowCol(self._ctx_dists, self.clen, "ctx"))
        return None

    def _lookup_part(self, p, device) -> torch.Tensor:
        tok = p.d["tok"][:int(p.M)].long()
        tsrc = p.d["ple_tsrc"][:int(p.M)].long()  # [M, clen]: row >= 0 or -1 - col
        prev = p.state[self._ctx_key][0] + self.eos  # [clen]
        # Gather predecessor tokens per row using pure tensor indexing (graph-safe).
        pos_idx = tsrc.clamp_min(0)
        st_idx = (-1 - tsrc).clamp(0, self.clen - 1)
        preds = torch.where(tsrc >= 0, tok[pos_idx], prev[st_idx])  # [M, clen]
        windows = torch.cat((preds, tok.unsqueeze(-1)), dim=-1)  # [M, ngram_size]
        rids = _gpu_ngram_ids_from_windows(windows, self.ng_hash, self._dev_hash_bufs)  # [M, n_heads]
        if getattr(self.table, "device_resident", False):
            return self.table.fetch_device(rids, self.dtype)
        return self.table.fetch(rids, device, self.dtype)

    def _conv_host(self, gvn: torch.Tensor, gv: torch.Tensor, ps: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        M, C = gvn.shape
        gvn_f = gvn.float()
        gv_f = gv.float()
        ps_f = ps[0].float()
        wf = self.wc.float()
        out = torch.empty((M, C), dtype=self.dtype, device=gvn.device)
        for m in range(M):
            acc = torch.zeros(C, dtype=torch.float32, device=gvn.device)
            for j, s in enumerate(src[m].tolist()):
                v = gvn_f[s] if s >= 0 else ps_f[:, -1 - s]
                acc = acc + wf[:, j] * v
            acc = acc + wf[:, self.K - 1] * gvn_f[m]
            if self.dtype == torch.float32:
                out[m] = gv_f[m] + F.silu(acc)
            else:
                a = acc.to(self.dtype).float()
                sl = F.silu(a).to(self.dtype).float()
                out[m] = (gv_f[m] + sl).to(self.dtype)
        return out

    def _gate_host(self, key_n: torch.Tensor, qry_n: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        M, H, hc, dt = val.shape[0], self.H, self.hc, self.dtype
        inv_sqrt = 1.0 / math.sqrt(H)
        outs = []
        for m in range(M):
            kn = key_n[m:m + 1].view(1, hc, H)
            qn = qry_n[m:m + 1].view(1, hc, H)
            v = val[m:m + 1].view(1, 1, H)
            if dt == torch.float32:
                g = (kn * qn).sum(dim=-1, keepdim=True) * inv_sqrt
                g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
                gv = (torch.sigmoid(g) * v).reshape(1, self.C)
            else:
                g = ((kn * qn).sum(dim=-1, keepdim=True).to(dt).float() * inv_sqrt).to(dt).float()
                r = g.abs().clamp_min(1e-6).sqrt().to(dt).float() * g.sign()
                sg = torch.sigmoid(r).to(dt).float()
                gv = (sg * v.float()).to(dt).reshape(1, self.C)
            outs.append(gv)
        return torch.cat(outs, dim=0)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        kv_s = self.kv_proj.bind(regime, device, rows)[0] if self.kv_proj is not None else None
        kp_s = None if kv_s is not None else self.key_proj.bind(regime, device, rows)[0]
        vp_s = None if kv_s is not None else self.value_proj.bind(regime, device, rows)[0]
        dev_t = torch.device(device) if device is not None else None
        cuda_bf16 = (dev_t is not None and dev_t.type == "cuda" and self.dtype == torch.bfloat16)
        sm12x = False
        if cuda_bf16:
            from engine.models.qwen4_moe import kernels as KQ
            sm12x = KQ.is_sm12x_cuda(dev_t)
        chunk = (regime == "chunk")
        H, hc, C, eps, slen, clen, eos = self.H, self.hc, self.C, self.eps, self.slen, self.clen, self.eos
        ple_ent = _MultiEntPool(dev_t, max_lanes=16, width=16) if (cuda_bf16 and not chunk) else None

        def run(ctx, h: torch.Tensor) -> torch.Tensor:
            if len(ctx.parts) == 1:
                emb = self._lookup_part(ctx.parts[0], h.device)
            else:
                emb = torch.cat([self._lookup_part(p, h.device) for p in ctx.parts], dim=0)
            if kv_s is not None:
                kv_all = kv_s(ctx, emb)
                k_raw = kv_all[:, :C].contiguous()
                val = kv_all[:, C:].contiguous()
            else:
                k_raw = kp_s(ctx, emb)
                val = vp_s(ctx, emb)
            if cuda_bf16:
                from tools import fn_seq_kernels as SK
                if sm12x:
                    from engine.models.qwen4_moe import kernels as KQ
                    kn = KQ.hc_norm(k_raw, self.norm_key, H, eps)
                    qn = KQ.hc_norm(h, self.norm_query, H, eps)
                    gv = SK.ple_gate(kn, qn, val, hc)
                    gvn = KQ.hc_norm(gv, self.norm_conv, H, eps)
                else:
                    from tools import fn_kernels as FK
                    kn = FK.hc_norm(k_raw, self.norm_key, H, eps)
                    qn = FK.hc_norm(h, self.norm_query, H, eps)
                    gv = SK.ple_gate(kn, qn, val, hc)
                    gvn = FK.hc_norm(gv, self.norm_conv, H, eps)
            else:
                kn = _rms_plus_one_rows(k_raw, self.norm_key, eps, group_size=H)
                qn = _rms_plus_one_rows(h, self.norm_query, eps, group_size=H)
                gv = self._gate_host(kn, qn, val)
                gvn = _rms_plus_one_rows(gv, self.norm_conv, eps, group_size=H)

            if cuda_bf16 and not chunk and len(ctx.parts) > 1 and ple_ent is not None and len(ctx.parts) <= ple_ent.max_lanes:
                from tools import fn_seq_kernels as SK
                y_all = torch.empty_like(gv)
                ents = []
                rmax = 0
                for p in ctx.parts:
                    M_p = int(p.M)
                    rmax = max(rmax, M_p)
                    gvn_p = gvn[p.sl]
                    gv_p = gv[p.sl]
                    y_p = y_all[p.sl]
                    ps = p.state[self._conv_key]
                    csrc = p.d["ple_csrc"][:M_p]
                    ents.append(SK.ple_conv_entry(gvn_p, gv_p, ps, self.wc, csrc, y_p))
                    if ctx.write:
                        ps.copy_(torch.cat((ps, gvn_p.T.unsqueeze(0)), dim=-1)[..., -slen:])
                        tok_delta = (p.d["tok"][:M_p].long() - eos).unsqueeze(0)
                        ctx_st = p.state[self._ctx_key]
                        ctx_st.copy_(torch.cat((ctx_st, tok_delta), dim=-1)[..., -clen:])
                    else:
                        p.rb["scratch"][self._gvn_key][:M_p].copy_(gvn_p)
                gkey = (tuple((id(p.state), int(p.M), int(p.rb["slots"])) for p in ctx.parts), bool(ctx.write))
                ent_d = ple_ent.write(gkey, np.asarray(ents, dtype=np.int64))
                SK.ple_conv_multi(ent_d, C, rmax)
                return (h + y_all).contiguous()

            outs = []
            for p in ctx.parts:
                sl = p.sl
                gvn_p = gvn if len(ctx.parts) == 1 else gvn[sl].contiguous()
                gv_p = gv if len(ctx.parts) == 1 else gv[sl].contiguous()
                st = p.state
                ps = st[self._conv_key]
                csrc = p.d["ple_csrc"][:int(p.M)]
                if cuda_bf16:
                    from tools import fn_seq_kernels as SK
                    if chunk and int(p.M) > BLOCK_ROWS:
                        # Fast torch dilated causal conv1d for long prompt chunks on GPU.
                        joined = torch.cat((ps, gvn_p.T.unsqueeze(0)), dim=-1)
                        conv_out = F.conv1d(joined, self.wc.unsqueeze(1), None, padding=0, dilation=self.dil, groups=C)
                        y_p = gv_p + F.silu(conv_out[0].T)
                    else:
                        y_p = SK.ple_conv(gvn_p, gv_p, ps, self.wc, csrc)
                else:
                    y_p = self._conv_host(gvn_p, gv_p, ps, csrc)
                outs.append(y_p)

                if ctx.write or chunk:
                    ps.copy_(torch.cat((ps, gvn_p.T.unsqueeze(0)), dim=-1)[..., -slen:])
                    tok_delta = (p.d["tok"][:int(p.M)].long() - eos).unsqueeze(0)
                    ctx_st = st[self._ctx_key]
                    ctx_st.copy_(torch.cat((ctx_st, tok_delta), dim=-1)[..., -clen:])
                else:
                    p.rb["scratch"][self._gvn_key][:int(p.M)].copy_(gvn_p)
            y_all = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
            return (h + y_all).contiguous()

        subs = (kv_s,) if kv_s is not None else (kp_s, vp_s)
        return [composite(
            self.name, f"{self.name}/{regime}", run, subs,
            props=_R if not chunk else Props(True, "R", False),
            stateful=True, lanes="each",
            scalars={"layer": self.layer, "hc": hc, "slen": slen, "dil": self.dil},
        )]

    def commit_step(self) -> Step:
        slen, clen, eos = self.slen, self.clen, self.eos
        conv_k, ctx_k, gvn_k = self._conv_key, self._ctx_key, self._gvn_key

        def run(cctx):
            idx, st = cctx.d["idx"], cctx.state
            gvn = cctx.rb["scratch"][gvn_k].index_select(0, idx)
            ps = st[conv_k]
            ps.copy_(torch.cat((ps, gvn.T.unsqueeze(0)), dim=-1)[..., -slen:])
            tok_delta = (cctx.rb["d"]["tok"].index_select(0, idx).long() - eos).unsqueeze(0)
            ctx_st = st[ctx_k]
            ctx_st.copy_(torch.cat((ctx_st, tok_delta), dim=-1)[..., -clen:])

        return Step(self.name, f"{self.name}.commit", run, _R, stateful=True, lanes="each",
                    launches=("index_select", "cat"), scalars={"layer": self.layer})


# ------------------------------------------------------------------ GDN CUDA Kernel Bridge (parked commits + WY prefill)
class _Qwen4GDNKernels:
    """Adapter handing `tools/fn_seq_kernels.{gdn_pre, gdn_rows}` (with parked commits + WY chunk prefill) to `MixGDN`."""

    __name__ = "qwen4_gdn"

    @staticmethod
    def gdn_pre(x, state, wc, src, ab, a_log, dt_bias, shift: bool = False, **_kw):
        from tools import fn_seq_kernels as SK
        return SK.gdn_pre(x, state, wc, src, ab, a_log, dt_bias, shift=shift)

    @staticmethod
    def gdn_rows(y, key_dim: int, g, beta, S, tiles, ctl, rep: int, write: bool, pre=None, **_kw):
        from tools import fn_seq_kernels as SK
        M = int(y.shape[0])
        if M > BLOCK_ROWS and write:
            # Prompt chunk: fold any parked rows first, then run fused Triton WY prefill (2 kernels vs ~2k PyTorch).
            if pre is not None:
                _Qwen4GDNKernels.flush(S, pre, key_dim, rep)
            H, Dk, Dv = S.shape[-3:]
            q = y[:, :key_dim].view(1, M, -1, Dk)
            k = y[:, key_dim:2 * key_dim].view(1, M, -1, Dk)
            v = y[:, 2 * key_dim:2 * key_dim + H * Dv].view(1, M, H, Dv)
            from tools.gdn_prefill_kernels import CHUNK as GDN_CHUNK, fused_chunk_prefill, fused_prefill_refusal
            if M > GDN_CHUNK and not fused_prefill_refusal(GDN_CHUNK):
                out, s_new = fused_chunk_prefill(
                    q, k, v, g.unsqueeze(0), beta.unsqueeze(0),
                    state=S, chunk_size=GDN_CHUNK, bv=16, view=True,
                )
            else:
                from engine import gdn as GDN
                if rep > 1:
                    q = q.repeat_interleave(rep, dim=2)
                    k = k.repeat_interleave(rep, dim=2)
                out, s_new = GDN.chunk_gated_delta_rule(
                    q, k, v, g.unsqueeze(0), beta.unsqueeze(0),
                    state=S, output_final_state=True,
                )
            S.copy_(s_new)
            return out.squeeze(0).to(y.dtype).contiguous()
        out = SK.gdn_rows(y, key_dim, g, beta, S, tiles, ctl, rep, write, pre=pre)
        if pre is not None:
            pre[3].zero_()
        return out

    @staticmethod
    def flush(S, pre, key_dim: int, rep: int) -> None:
        from tools import fn_seq_kernels as SK
        py, pg, pb, pn = pre
        H = S.shape[-3]
        empty_y = py[:0]
        empty_g = pg[:0]
        empty_b = pb[:0]
        empty_ctl = torch.empty((0, 2), dtype=torch.int32, device=S.device)
        empty_tiles = torch.empty((0, H, 128, 128), dtype=torch.float32, device=S.device)
        SK.gdn_rows(empty_y, key_dim, empty_g, empty_b, S, empty_tiles, empty_ctl, rep, False, pre=pre)
        pn.zero_()


class Qwen4GDNOp(MixGDN):
    """SM121a-accelerated Qwen4 GDN op (inherits exact `MixGDN` state/commit/park/flush contracts).

    Adds:
      - Blocked-16x16 TF32 WY chunk prefill (`bv=64`, 2x faster) + fused sliding-window `gdn_pre_chunk`
      - Multi-lane batched `gdn_pre_multi` + `gdn_rows_multi` (1 launch per layer across all active lanes!)
      - Fused `gdn_gated_norm_quant_fp8` -> `fp8_mma_prequant` / `_scaled_mm` (eliminates bf16 materialize + quant!)
      - Row-invariant `bf16_gemv_rows` for `ab` projection on decode/verify
    """

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        dev_t = torch.device(device) if device is not None else None
        if dev_t is None or dev_t.type != "cuda" or self.dtype != torch.bfloat16 or self.kernels is None:
            return super().bind(regime, device, rows)
        from engine.models.qwen4_moe import kernels as KQ
        if not KQ.is_sm12x_cuda(dev_t):
            return super().bind(regime, device, rows)

        check_regime(regime)
        chunk = (regime == "chunk")
        qkvz_s = self.qkvz.bind(regime, device, rows)[0]
        ab_s = self.ab.bind(regime, device, rows)[0]
        out_s = self.outp.bind(regime, device, rows)[0]
        norm_s = self.norm.bind(regime, device, rows)[0]

        ab_w = self.ab.w if (torch.is_tensor(self.ab.w) and self.ab.w.dtype == torch.bfloat16) else None
        out_fp8 = self.outp.w if isinstance(self.outp.w, _FP8PCWeight) else None
        C, Hv, Dv, key_dim, rep = self.C, self.Hv, self.Dv, self.key_dim, self.Hv // self.Hk
        eps, sigm = self.eps, self.norm.sigmoid
        norm_w = self.norm.weight
        wc, a_log, dt_bias = self.wc, self.a_log, self.dt_bias
        S_k, conv_k, tiles_k = self.S, self.conv, self.tiles
        park_ks = self.park
        rec_ks = self.rec
        li = self.layer

        pre_pool = _MultiEntPool(dev_t, max_lanes=16, width=16) if not chunk else None
        rows_pool = _MultiEntPool(dev_t, max_lanes=16, width=16) if not chunk else None

        def _out_norm_proj(ctx, o_all: torch.Tensor, qkvz_all: torch.Tensor) -> torch.Tensor:
            if out_fp8 is not None:
                hq, hs = KQ.gdn_gated_norm_quant_fp8(o_all, qkvz_all, norm_w, eps, sigm, z_off=C, H=Hv)
                if not chunk or int(qkvz_all.shape[0]) <= BLOCK_ROWS:
                    return KQ.fp8_mma_prequant(hq, hs, out_fp8.w_u8, out_fp8.scale)
                return KQ.fp8_scaled_mm(hq, hs, out_fp8.w_fp8_t, out_fp8.scale_t)
            hh = norm_s(ctx, o_all.reshape(-1, Dv), qkvz_all[:, C:].reshape(-1, Dv)).view(o_all.shape[0], -1)
            return out_s(ctx, hh)

        def run(ctx, x: torch.Tensor) -> torch.Tensor:
            from tools import fn_seq_kernels as SK
            M_all = int(x.shape[0])
            qkvz = qkvz_s(ctx, x)
            if ab_w is not None and (not chunk or M_all <= BLOCK_ROWS) and M_all <= 64:
                ab = KQ.bf16_gemv_rows(x, ab_w, f32=False)
            else:
                ab = ab_s(ctx, x)

            if len(ctx.parts) == 1:
                p = ctx.parts[0]
                st, d = p.state, p.d
                pre = tuple(st[k] for k in park_ks) if self.parks else None
                conv = st[conv_k]
                if chunk:
                    if M_all > BLOCK_ROWS:
                        if pre is not None:
                            _Qwen4GDNKernels.flush(st[S_k], pre, key_dim, rep)
                        y, g, beta = KQ.gdn_pre_chunk(qkvz, conv, wc, ab, a_log, dt_bias, l2_limit=2 * key_dim)
                        o = KQ.gdn_wy_prefill_fast(y, key_dim, g, beta, st[S_k], rep, bv=32, pre_l2=True)
                    else:
                        y, g, beta = SK.gdn_pre(qkvz, conv, wc, d["csrc"], ab, a_log, dt_bias, shift=False)
                        conv.copy_(torch.cat([conv, qkvz[:, :C].T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
                        o = SK.gdn_rows(
                            y, key_dim, g, beta, st[S_k],
                            torch.empty(0, dtype=torch.float32, device=qkvz.device), d["gctl"], rep, True, pre=pre,
                        )
                        if pre is not None:
                            pre[3].zero_()
                else:
                    # a block's records always into the row buffers' scratch (fixed tensors): the commit never reads
                    # a tensor the pass made (a graph's own scratch, reused by the slot's next capture in its pool)
                    rec_y = p.rb["scratch"][rec_ks["y"]] if not ctx.write else None
                    y, g, beta = SK.gdn_pre(qkvz, conv, wc, d["csrc"], ab, a_log, dt_bias, shift=ctx.write, out=rec_y)
                    o = SK.gdn_rows(
                        y, key_dim, g, beta, st[S_k], p.rb["scratch"][tiles_k], d["gctl"], rep, ctx.write, pre=pre,
                    )
                    if pre is not None:
                        pre[3].zero_()
                    if not ctx.write:
                        sc = p.rb["scratch"]
                        sc[rec_ks["g"]].copy_(g)
                        sc[rec_ks["beta"]].copy_(beta)
                        sc[rec_ks["x"]].copy_(qkvz[:, :C])
                        p.rb.setdefault(("gdn", li), {}).update(
                            y=sc[rec_ks["y"]], g=sc[rec_ks["g"]], beta=sc[rec_ks["beta"]], x=sc[rec_ks["x"]]
                        )
                return _out_norm_proj(ctx, o, qkvz)

            # Multi-lane batched path!
            if chunk:
                o_parts = []
                for p in ctx.parts:
                    st, d = p.state, p.d
                    qp = qkvz[p.sl]
                    abp = ab[p.sl]
                    pre = tuple(st[k] for k in park_ks) if self.parks else None
                    conv = st[conv_k]
                    if int(p.M) > BLOCK_ROWS:
                        if pre is not None:
                            _Qwen4GDNKernels.flush(st[S_k], pre, key_dim, rep)
                        y, g, beta = KQ.gdn_pre_chunk(qp, conv, wc, abp, a_log, dt_bias)
                        o_parts.append(KQ.gdn_wy_prefill_fast(y, key_dim, g, beta, st[S_k], rep, bv=64))
                    else:
                        y, g, beta = SK.gdn_pre(qp, conv, wc, d["csrc"], abp, a_log, dt_bias, shift=False)
                        conv.copy_(torch.cat([conv, qp[:, :C].T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
                        op_o = SK.gdn_rows(
                            y, key_dim, g, beta, st[S_k],
                            torch.empty(0, dtype=torch.float32, device=qkvz.device), d["gctl"], rep, True, pre=pre,
                        )
                        if pre is not None:
                            pre[3].zero_()
                        o_parts.append(op_o)
                return _out_norm_proj(ctx, torch.cat(o_parts, dim=0), qkvz)

            # Multi-lane decode / verify: 1 gdn_pre_multi + 1 gdn_rows_multi across ALL lanes!
            o_all = torch.empty((M_all, Hv, Dv), dtype=torch.bfloat16, device=qkvz.device)
            pre_ents = []
            row_ents = []
            rmax = 0
            write_flag = bool(ctx.write)
            for p in ctx.parts:
                M_p = int(p.M)
                rmax = max(rmax, M_p)
                st, d = p.state, p.d
                qp = qkvz[p.sl]
                abp = ab[p.sl]
                pre = tuple(st[k] for k in park_ks) if self.parks else None
                if not write_flag:
                    sc = p.rb["scratch"]
                    yp = sc[rec_ks["y"]][:M_p]
                    gp = sc[rec_ks["g"]][:M_p]
                    bp = sc[rec_ks["beta"]][:M_p]
                    sc[rec_ks["x"]][:M_p].copy_(qp[:, :C])
                    p.rb.setdefault(("gdn", li), {}).update(y=yp, g=gp, beta=bp, x=sc[rec_ks["x"]][:M_p])
                else:
                    yp = torch.empty((M_p, C), dtype=torch.bfloat16, device=qkvz.device)
                    gp = torch.empty((M_p, Hv), dtype=torch.float32, device=qkvz.device)
                    bp = torch.empty((M_p, Hv), dtype=torch.float32, device=qkvz.device)
                if write_flag:
                    pre_ents.append([
                        qp.data_ptr(), qp.stride(0), st[conv_k].data_ptr(), d["csrc"].data_ptr(),
                        yp.data_ptr(), yp.stride(0), abp.data_ptr(), abp.stride(0),
                        gp.data_ptr(), bp.data_ptr(), M_p, 1, 0, 0, 0, 0,
                    ])
                else:
                    pre_ents.append(SK.gdn_pre_entry(qp, st[conv_k], d["csrc"], yp, abp, gp, bp))
                row_ents.append(
                    SK.gdn_rows_entry(yp, gp, bp, st[S_k], p.rb["scratch"][tiles_k], d["gctl"], o_all[p.sl], write_flag, pre=pre)
                )
            gkey = (tuple((id(p.state), int(p.M), int(p.rb["slots"])) for p in ctx.parts), write_flag)
            pre_d = pre_pool.write(gkey, np.asarray(pre_ents, dtype=np.int64))
            row_d = rows_pool.write(gkey, np.asarray(row_ents, dtype=np.int64))
            if write_flag:
                KQ.gdn_pre_multi(pre_d, wc, a_log, dt_bias, rmax)
            else:
                SK.gdn_pre_multi(pre_d, wc, a_log, dt_bias, rmax)
            SK.gdn_rows_multi(row_d, key_dim, Hv, rep)
            if self.parks:
                for p in ctx.parts:
                    p.state[park_ks[3]].zero_()
            return _out_norm_proj(ctx, o_all, qkvz)

        props = Props(True, "R", True)
        return [composite(
            self.name, f"{self.name}/{regime}", run, (qkvz_s, ab_s, norm_s, out_s),
            props=props, stateful=True, lanes="each",
            scalars={"layer": self.layer, "key_heads": self.Hk, "value_heads": self.Hv,
                     "key_dim": self.Dk, "value_dim": self.Dv, "taps": self.taps, "eps": self.eps,
                     **self._options(), "kernels": "qwen4_sm121"},
        )]


# ------------------------------------------------------------------ QSA Full Attention + Block-4 Indexer Op
def _qsa_ctl_col(ratio: int, budget: int):
    top_blocks = budget // ratio

    def fill(w: ST.Walk) -> np.ndarray:
        vis = w.length + w.depth + 1  # [M]
        nblk = vis // ratio
        dense = (nblk <= top_blocks).astype(np.int32)
        # When sparse: visible count = budget + (vis % ratio); when dense: vis.
        n_eff = np.where(dense != 0, vis, budget + (vis - nblk * ratio)).astype(np.int32)
        out = np.zeros((w.M, 4), dtype=np.int32)
        out[:, 0] = n_eff
        out[:, 1] = int(w.length)
        out[:, 2] = dense
        return out

    fill.__qualname__ = f"qwen4_qsa_actl.{ratio}.{budget}"
    return ST.Column("qsa_actl", ST.INT32, 4, fill)


def _qsa_own_cols(ratio: int):
    """Per-row QSA indexer staging columns for CUDA `qsa_pool` / `qsa_scores` / `qsa_select` (graph-safe)."""
    from tools import fn_seq_kernels as SK
    OWN = SK.OWN  # 9

    def fill_oslot(w: ST.Walk) -> np.ndarray:
        L = int(w.length)
        b0 = L // ratio
        out = np.zeros((w.M, OWN * ratio), dtype=np.int32)
        paths = w.paths if w.paths is not None else [list(range(i + 1)) for i in range(w.M)]
        for i, pa in enumerate(paths):
            vis = L + len(pa)
            nblk = vis // ratio
            for j in range(min(OWN, max(0, nblk - b0))):
                blk = b0 + j
                for u in range(ratio):
                    pos = blk * ratio + u
                    slot = (L + pa[pos - L]) if pos >= L else pos
                    out[i, j * ratio + u] = slot
        return out

    def fill_opos(w: ST.Walk) -> np.ndarray:
        L = int(w.length)
        b0 = L // ratio
        out = np.zeros((w.M, OWN), dtype=np.int32)
        vis = L + w.depth + 1
        nblk = vis // ratio
        for i in range(w.M):
            nb_i = min(OWN, max(0, int(nblk[i]) - b0))
            for j in range(nb_i):
                out[i, j] = max(0, (b0 + j) * ratio + int(w.delta))
        return out

    def fill_qctl(w: ST.Walk) -> np.ndarray:
        L = int(w.length)
        b0 = L // ratio
        vis = L + w.depth + 1
        out = np.zeros((w.M, 4), dtype=np.int32)
        out[:, 0] = (vis // ratio).astype(np.int32)
        out[:, 1] = b0
        return out

    def fill_tail(w: ST.Walk) -> np.ndarray:
        L = int(w.length)
        vis = L + w.depth + 1
        nblk = vis // ratio
        out = np.zeros((w.M, ratio - 1), dtype=np.int32)
        for u in range(ratio - 1):
            out[:, u] = (nblk * ratio + u).astype(np.int32)
        return out

    def fill_pidx(w: ST.Walk) -> np.ndarray:
        # Graph-safe target row in `pool.{li}` (a `View` of length `cap`): real block `L // ratio` on a
        # 4-token boundary, else current token slot `L` (always `< cap`, strictly `> L // ratio` for `L >= 1`,
        # never read until `4 * L + 3` overwrites it with real block `L`).
        L = int(w.length)
        pidx = (L // ratio) if ((L + 1) % ratio == 0) else L
        return np.full(w.M, pidx, dtype=np.int64)

    fill_oslot.__qualname__ = f"qwen4_qsa_oslot.{ratio}"
    fill_opos.__qualname__ = f"qwen4_qsa_opos.{ratio}"
    fill_qctl.__qualname__ = f"qwen4_qsa_qctl.{ratio}"
    fill_tail.__qualname__ = f"qwen4_qsa_tail.{ratio}"
    fill_pidx.__qualname__ = f"qwen4_qsa_pidx.{ratio}"
    return {
        "qsa_oslot": ST.Column("qsa_oslot", ST.INT32, OWN * ratio, fill_oslot, rows_only=True),
        "qsa_opos": ST.Column("qsa_opos", ST.INT32, OWN, fill_opos, rows_only=True),
        "qsa_qctl": ST.Column("qsa_qctl", ST.INT32, 4, fill_qctl, rows_only=True),
        "qsa_tail": ST.Column("qsa_tail", ST.INT32, ratio - 1, fill_tail, rows_only=True),
        "qsa_pidx": ST.Column("qsa_pidx", ST.INT64, 1, fill_pidx, rows_only=True),
    }


def _pool_blocks_torch(
    ik_raw: torch.Tensor,
    kln: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ratio: int,
    eps: float,
    start_pos: torch.Tensor,
) -> torch.Tensor:
    """Pool `[NB, ratio, ihd]` raw indexer keys -> mean -> RMSNorm(1+w) -> partial RoPE at `start_pos`."""
    dt = ik_raw.dtype
    mean_k = ik_raw.float().mean(dim=-2).to(dt)
    normed = _rms_plus_one(mean_k, kln, eps)
    c = cos[start_pos]
    s = sin[start_pos]
    return _apply_partial_rope(normed, c, s)


class Qwen4QSAAttnOp(Op):
    """Qwen4 QSA Full-Attention op: interleaved gated Q, QK-norm (1+w), partial/M-RoPE, block-4 QSA indexer."""

    name = "qwen4.attn_qsa"
    stateful = True
    cls_key = "qsa"
    # Graph-safe commit: computes fixed `ceil(n / ratio)` pool slots purely on GPU tensors with zero host reads.
    commit_graph = True

    def __init__(
        self,
        layer: int,
        cfg: Qwen4MoeConfig,
        qkv: Linear,
        o_proj: Linear,
        index_qk: Linear,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        iq_norm: torch.Tensor,
        ik_norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        dtype: torch.dtype,
        kv_fp8: bool = False,
        max_len: int = 32768,
        qkv_iqk: Linear | None = None,
    ):
        self.layer = int(layer)
        self.Hq = cfg.num_attention_heads
        self.Hk = cfg.num_key_value_heads
        self.D = cfg.head_dim
        self.rep = self.Hq // self.Hk
        self.nhi = cfg.indexer_n_heads
        self.ihd = cfg.indexer_head_dim
        self.ratio = cfg.indexer_compress_ratio
        self.budget = cfg.indexer_budget
        self.top_blocks = self.budget // self.ratio
        self.eps = cfg.rms_norm_eps
        self.qkv = qkv
        self.o_proj = o_proj
        self.index_qk = index_qk
        self.qkv_iqk = qkv_iqk
        self.qw = q_norm
        self.kw = k_norm
        self.qln = iq_norm
        self.kln = ik_norm
        self.cos = cos
        self.sin = sin
        self.dtype = dtype
        self.kv_fp8 = bool(kv_fp8) and (dtype == torch.bfloat16)

        li = self.layer
        self.k_key = f"k.{li}"
        self.v_key = f"v.{li}"
        self.ks_key = f"ks.{li}"
        self.vs_key = f"vs.{li}"
        self.ik_key = f"ik.{li}"
        self.pool_key = f"pool.{li}"
        self.iq_sc = f"qsa.iq.{li}"
        self.sel_sc = f"qsa.sel.{li}"
        self._own_cols = _qsa_own_cols(self.ratio)
        max_nb = (BLOCK_ROWS + self.ratio - 1) // self.ratio + 1
        self._commit_j = torch.arange(max_nb, device=self.cos.device, dtype=torch.int64)
        self._commit_u = torch.arange(self.ratio, device=self.cos.device, dtype=torch.int64)

    def weights(self) -> dict:
        out = {"qw": self.qw, "kw": self.kw, "qln": self.qln, "kln": self.kln}
        if self.qkv_iqk is not None:
            for tag, op in (("qkv_iqk", self.qkv_iqk), ("o", self.o_proj)):
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        else:
            for tag, op in (("qkv", self.qkv), ("o", self.o_proj), ("iqk", self.index_qk)):
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def ctx_class(self, n: int, cap: int) -> int:
        """0 while dense (`n // ratio <= top_blocks`), else power-of-2 bucket <= 8192 (fast bitonic) or 4096-step."""
        nblk = int(n) // self.ratio
        if nblk <= self.top_blocks:
            return 0
        if nblk <= 8192:
            p2 = 1024
            while p2 < nblk:
                p2 <<= 1
            return p2
        step = 4096
        max_blk = max(step, (int(cap) + self.ratio - 1) // self.ratio)
        return min(max_blk, ((nblk + step - 1) // step) * step)

    def state(self, cap: int) -> StateDecl:
        kv_dt = torch.uint8 if self.kv_fp8 else self.dtype
        views = [
            View(self.k_key, (self.Hk, ROWS, self.D), kv_dt),
            View(self.v_key, (self.Hk, ROWS, self.D), kv_dt),
            View(self.ik_key, (ROWS, self.ihd), self.dtype),
            # Pooled block keys as a `View` (axis 0 = ROWS): paged automatically with `kvpool`,
            # copied verbatim by disk/resident/spill caches and `selfcheck` image restore (`[:L]` covers `[:L//4]`).
            View(self.pool_key, (ROWS, self.ihd), self.dtype),
        ]
        if self.kv_fp8:
            views.append(View(self.ks_key, (self.Hk, ROWS), torch.float32))
            views.append(View(self.vs_key, (self.Hk, ROWS), torch.float32))
        nsel = max(self.budget + self.ratio + 12, 2064)
        scratch = (
            (self.iq_sc, (ROWS, self.nhi, self.ihd), self.dtype),
            (self.sel_sc, (ROWS, nsel), torch.int32),
        )
        return StateDecl(views=tuple(views), scratch=scratch)

    def columns(self) -> tuple:
        return ("pos", "slot", "anc", "qsa_actl", "qsa_oslot", "qsa_opos", "qsa_qctl", "qsa_tail", "qsa_pidx")

    def column(self, name: str):
        if name == "qsa_actl":
            return _qsa_ctl_col(self.ratio, self.budget)
        return self._own_cols.get(name)

    def _select_cpu_row(self, iq_row: torch.Tensor, st, L: int, vis: int, anc_row: torch.Tensor, delta: int) -> torch.Tensor:
        """Exact `Qwen4MoeTextQSAIndexer` selection for one row at visible count `vis`."""
        ratio, top_b = self.ratio, self.top_blocks
        nblk = vis // ratio
        if nblk <= top_b:
            return torch.arange(vis, device=iq_row.device, dtype=torch.long)
        ik = st[self.ik_key]
        # Gather raw indexer keys along this row's path [0..nblk*ratio-1]
        pos = torch.arange(nblk * ratio, device=ik.device, dtype=torch.long)
        slots = torch.where(pos >= L, anc_row[(pos - L).clamp(0, anc_row.shape[0] - 1)].long(), pos)
        raw = ik.index_select(0, slots).view(nblk, ratio, self.ihd)
        starts = torch.arange(nblk, device=ik.device, dtype=torch.long) * ratio + delta
        pooled = _pool_blocks_torch(raw, self.kln, self.cos, self.sin, ratio, self.eps, starts)
        # Score: sum_h relu(q_h . k_pool) / sqrt(ihd)
        sc = torch.relu(iq_row.float() @ pooled.float().T).sum(dim=0) / math.sqrt(self.ihd)
        # Stable top-k blocks, expanded in ascending order + unfinished tail.
        top = torch.sort(sc, descending=True, stable=True).indices[:top_b]
        blk = torch.sort(top).values
        tok = (blk.unsqueeze(-1) * ratio + torch.arange(ratio, device=ik.device, dtype=torch.long)).flatten()
        tail = torch.arange(nblk * ratio, vis, device=ik.device, dtype=torch.long)
        return torch.cat((tok, tail), dim=0)

    def _run_cpu_lane(self, ctx, p, qkv_p: torch.Tensor, iqk_p: torch.Tensor, chunk: bool) -> torch.Tensor:
        M = int(p.M)
        st = p.state
        L = int(p.start)
        delta = int(getattr(st, "delta", 0))
        Hq, Hk, D, rep, eps = self.Hq, self.Hk, self.D, self.rep, self.eps
        nhi, ihd = self.nhi, self.ihd
        kc, vc, ikc = st[self.k_key], st[self.v_key], st[self.ik_key]

        pos = p.d["pos"][:M].long()
        slot = p.d["slot"][:M].long()
        rc = p.d.get("rope_cos")
        rs = p.d.get("rope_sin")
        cos_r = rc if rc is not None else self.cos[pos]
        sin_r = rs if rs is not None else self.sin[pos]

        # Split interleaved q_proj [Hq, 2*D], k_proj [Hk, D], v_proj [Hk, D]
        qg = qkv_p[:, :Hq * 2 * D].view(M, Hq, 2, D)
        q_raw = qg[:, :, 0, :]
        gate = qg[:, :, 1, :].reshape(M, Hq * D)
        k_raw = qkv_p[:, Hq * 2 * D:Hq * 2 * D + Hk * D].view(M, Hk, D)
        v_raw = qkv_p[:, Hq * 2 * D + Hk * D:].view(M, Hk, D)

        q = _apply_partial_rope(_rms_plus_one(q_raw, self.qw, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
        k = _apply_partial_rope(_rms_plus_one(k_raw, self.kw, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
        v = v_raw

        iq_raw = iqk_p[:, :nhi * ihd].view(M, nhi, ihd)
        ik_raw = iqk_p[:, nhi * ihd:nhi * ihd + ihd]
        iq = _apply_partial_rope(_rms_plus_one(iq_raw, self.qln, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))

        # Write K, V, IK at slot positions
        for m in range(M):
            sl_m = int(slot[m])
            kc[:, sl_m, :] = k[m]
            vc[:, sl_m, :] = v[m]
            ikc[sl_m, :] = ik_raw[m]

        scale = D ** -0.5
        anc = None if chunk else p.d["anc"][:M]
        actl = p.d["qsa_actl"][:M]
        outs = []
        for m in range(M):
            vis = (L + m + 1) if chunk else (int(pos[m]) - delta + 1)
            if chunk:
                anc_m = torch.arange(L, L + M, device=q.device, dtype=torch.int32)
            else:
                anc_m = anc[m]
            sel_pos = self._select_cpu_row(iq[m], st, L, vis, anc_m, delta)
            if chunk:
                k_slots = sel_pos
            else:
                k_slots = torch.where(sel_pos >= L, anc_m[(sel_pos - L).clamp(0, anc_m.shape[0] - 1)].long(), sel_pos)
            km = kc.index_select(1, k_slots).float().repeat_interleave(rep, dim=0)  # [Hq, N, D]
            vm = vc.index_select(1, k_slots).float().repeat_interleave(rep, dim=0)  # [Hq, N, D]
            qm = q[m].float()  # [Hq, D]
            scores = torch.einsum("hd,hnd->hn", qm, km) * scale
            probs = torch.softmax(scores, dim=-1)
            if self.dtype != torch.float32:
                probs = probs.to(self.dtype).float()
            om = torch.einsum("hn,hnd->hd", probs, vm).to(self.dtype)
            outs.append(om)
        o_cat = torch.stack(outs, dim=0).reshape(M, Hq * D)
        return (o_cat * torch.sigmoid(gate)).to(self.dtype)

    def _run_cuda_lane(self, ctx, p, qkv_p: torch.Tensor, iqk_p: torch.Tensor, chunk: bool, sm12x: bool = False, raw_o: bool = False) -> torch.Tensor:
        from tools import fn_kernels as FK
        from tools import fn_seq_kernels as SK
        M = int(p.M)
        st = p.state
        L = int(p.start)
        Hq, Hk, D, eps, ratio, top_b = self.Hq, self.Hk, self.D, self.eps, self.ratio, self.top_blocks
        nhi, ihd = self.nhi, self.ihd
        kc, vc, ikc = st[self.k_key], st[self.v_key], st[self.ik_key]
        ks = st[self.ks_key] if self.kv_fp8 else None
        vs = st[self.vs_key] if self.kv_fp8 else None
        pos = p.d["pos"][:M]
        slot = p.d["slot"][:M]

        # Chunk prefill fast path (supports both text and 3D M-RoPE images, dense FA2 + L2-split sparse QSA).
        if chunk:
            rc = p.d.get("rope_cos")
            rs = p.d.get("rope_sin")
            delta = int(getattr(st, "delta", 0))
            dense_end = min(M, max(0, (self.budget + ratio - 1) - L))
            use_sm121_pf = (
                sm12x and (not self.kv_fp8) and D == 256 and Hq == 16 and Hk == 2 and ratio == 4 and ihd == 128
            )
            if use_sm121_pf:
                from engine.models.qwen4_moe import kernels as KQ
                cos_t = rc if rc is not None else self.cos
                sin_t = rs if rs is not None else self.sin
                q, iq_sp = KQ.qsa_prep_chunk(
                    qkv_p, iqk_p, self.qw, self.kw, self.qln, cos_t, sin_t,
                    kc, vc, ikc, L, delta, nhi * ihd, Hq, Hk, nhi, dense_end, eps, mrope=(rc is not None),
                )
            else:
                cos_r = rc if rc is not None else self.cos[pos]
                sin_r = rs if rs is not None else self.sin[pos]
                qg = qkv_p[:, :Hq * 2 * D].reshape(M, Hq, 2, D)
                q_raw = qg[:, :, 0, :]
                k_raw = qkv_p[:, Hq * 2 * D:Hq * 2 * D + Hk * D].reshape(M, Hk, D)
                v_raw = qkv_p[:, Hq * 2 * D + Hk * D:].reshape(M, Hk, D)
                q = _apply_partial_rope(_rms_plus_one(q_raw, self.qw, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
                k = _apply_partial_rope(_rms_plus_one(k_raw, self.kw, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
                ik_raw = iqk_p[:, nhi * ihd:nhi * ihd + ihd]
                if self.kv_fp8:
                    from tools.kv_fp8 import kv_quant
                    kq, ksc = kv_quant(k.transpose(0, 1))
                    vq, vsc = kv_quant(v_raw.transpose(0, 1))
                    kc[:, L:L + M, :].copy_(kq)
                    vc[:, L:L + M, :].copy_(vq)
                    ks[:, L:L + M].copy_(ksc)
                    vs[:, L:L + M].copy_(vsc)
                else:
                    kc[:, L:L + M, :].copy_(k.transpose(0, 1))
                    vc[:, L:L + M, :].copy_(v_raw.transpose(0, 1))
                ikc[L:L + M, :].copy_(ik_raw)
                iq_sp = None

            # Pool newly completed blocks into `pool.{li}` (a `View` of length `cap`)
            b_old = L // ratio
            b_new = (L + M) // ratio
            if b_new > b_old:
                nb = b_new - b_old
                if rc is not None:
                    cos_r = rc
                    sin_r = rs
                    raw_b = ikc[b_old * ratio:b_new * ratio].view(nb, ratio, ihd)
                    normed = _rms_plus_one(raw_b.float().mean(dim=-2).to(self.dtype), self.kln, eps)
                    c_g = []
                    s_g = []
                    for bi in range(b_old, b_new):
                        gp = bi * ratio
                        if gp >= L:
                            c_g.append(cos_r[gp - L])
                            s_g.append(sin_r[gp - L])
                        else:
                            c_g.append(self.cos[gp + delta])
                            s_g.append(self.sin[gp + delta])
                    st[self.pool_key][b_old:b_new].copy_(_apply_partial_rope(normed, torch.stack(c_g), torch.stack(s_g)))
                elif ratio == 4 and ihd == 128:
                    slots_b = torch.arange(b_old * 4, b_new * 4, device=ikc.device, dtype=torch.int32).view(nb, 4)
                    pos_b = (torch.arange(b_old, b_new, device=ikc.device, dtype=torch.int32) * 4 + delta)
                    SK.qsa_pool(ikc, slots_b, pos_b, self.kln, self.cos, self.sin, eps, out=st[self.pool_key][b_old:b_new])
                else:
                    raw_b = ikc[b_old * ratio:b_new * ratio].view(nb, ratio, ihd)
                    starts_b = torch.arange(b_old, b_new, device=ikc.device, dtype=torch.long) * ratio + delta
                    st[self.pool_key][b_old:b_new].copy_(_pool_blocks_torch(raw_b, self.kln, self.cos, self.sin, ratio, eps, starts_b))

            # Dense FA2 / SDPA prefix + sparse QSA suffix
            o_parts = []
            if dense_end > 0:
                if self.kv_fp8:
                    from tools.kv_fp8 import kv_dequant
                    kd = kv_dequant(kc[:, :L + dense_end], ks[:, :L + dense_end])
                    vd = kv_dequant(vc[:, :L + dense_end], vs[:, :L + dense_end])
                else:
                    kd = kc[:, :L + dense_end]
                    vd = vc[:, :L + dense_end]
                used_fi = False
                if sm12x and (not self.kv_fp8) and D == 256:
                    try:
                        import flashinfer
                        od = flashinfer.single_prefill_with_kv_cache(
                            q[:dense_end], kd, vd, kv_layout="HND", causal=True, backend="fa2",
                        )
                        o_parts.append(od)
                        used_fi = True
                    except Exception:  # noqa: BLE001
                        used_fi = False
                if not used_fi:
                    q_d = q[:dense_end].transpose(0, 1).unsqueeze(0)  # [1, Hq, dense_end, D]
                    k_d = kd.repeat_interleave(self.rep, dim=0).unsqueeze(0)
                    v_d = vd.repeat_interleave(self.rep, dim=0).unsqueeze(0)
                    if L == 0:
                        od = F.scaled_dot_product_attention(q_d, k_d, v_d, is_causal=True)
                    else:
                        q_pos = torch.arange(L, L + dense_end, device=q.device)[:, None]
                        k_pos = torch.arange(0, L + dense_end, device=q.device)[None, :]
                        od = F.scaled_dot_product_attention(q_d, k_d, v_d, attn_mask=(k_pos <= q_pos))
                    o_parts.append(od.squeeze(0).transpose(0, 1).contiguous())
            if dense_end < M:
                n_sp = M - dense_end
                if use_sm121_pf and nhi == 4 and top_b == 512:
                    from engine.models.qwen4_moe import kernels as KQ
                    o_parts.append(
                        KQ.qsa_sparse_prefill(
                            q[dense_end:], iq_sp, st[self.pool_key][:b_new], kc, vc, L, dense_end, b_new, ratio=ratio,
                        )
                    )
                else:
                    if iq_sp is None:
                        cos_r = rc if rc is not None else self.cos[pos]
                        sin_r = rs if rs is not None else self.sin[pos]
                        iq_raw = iqk_p[dense_end:, :nhi * ihd].reshape(n_sp, nhi, ihd)
                        iq_sp = _apply_partial_rope(
                            _rms_plus_one(iq_raw, self.qln, eps),
                            cos_r[dense_end:].unsqueeze(1),
                            sin_r[dense_end:].unsqueeze(1),
                        )
                    pool_t = st[self.pool_key][:b_new].T.contiguous()  # [ihd, b_new]
                    q_vis = torch.arange(L + dense_end + 1, L + M + 1, device=q.device, dtype=torch.int32)
                    comp_blk = q_vis // ratio
                    b_idx = torch.arange(b_new, device=q.device, dtype=torch.int32)[None, :]
                    tail_u = torch.arange(ratio - 1, device=q.device, dtype=torch.int32)[None, :]
                    nsel = max(self.budget + ratio + 12, 2064)
                    tile = 512
                    sel_tile = torch.zeros((min(n_sp, tile), nsel), dtype=torch.int32, device=q.device)
                    ctl_tile = torch.zeros((min(n_sp, tile), 4), dtype=torch.int32, device=q.device)
                    anc_tile = torch.zeros((min(n_sp, tile), SK.ANC), dtype=torch.int32, device=q.device)
                    q_sp = q[dense_end:]
                    scale_i = ihd ** -0.5
                    for s0 in range(0, n_sp, tile):
                        s1 = min(s0 + tile, n_sp)
                        nt = s1 - s0
                        sc_t = torch.matmul(iq_sp[s0:s1], pool_t).float().relu_().sum(dim=1).mul_(scale_i)
                        cb_t = comp_blk[s0:s1]
                        sc_t.masked_fill_(b_idx >= cb_t[:, None], float("-inf"))
                        tail_t = (cb_t[:, None] * ratio + tail_u).contiguous()
                        sel_cur = sel_tile[:nt]
                        SK.qsa_select(sc_t.contiguous(), tail_t, sel_cur)
                        ctl_cur = ctl_tile[:nt]
                        ctl_cur[:, 0] = self.budget + (q_vis[s0:s1] - cb_t * ratio)
                        ctl_cur[:, 1] = L + M
                        ctl_cur[:, 2] = 0
                        o_parts.append(
                            SK.attn_rows(q_sp[s0:s1], kc, vc, ctl_cur, anc_tile[:nt], sel_cur, ks=ks, vs=vs)
                        )
            o_full = o_parts[0] if len(o_parts) == 1 else torch.cat(o_parts, dim=0)
            if raw_o:
                return o_full
            return FK.gate_mul(o_full, qkv_p, D)

        # Decode / Verify row pass (100% CUDA-graph-capturable!)
        cls = int((getattr(p, "cls", None) or {}).get(self.cls_key, 0))
        iq_buf = p.rb["scratch"][self.iq_sc][:M] if cls > 0 else None
        if self.kv_fp8:
            from tools.kv_fp8 import kv_quant
            qg = qkv_p[:, :Hq * 2 * D].reshape(M, Hq, 2, D)
            q_raw = qg[:, :, 0, :]
            k_raw = qkv_p[:, Hq * 2 * D:Hq * 2 * D + Hk * D].reshape(M, Hk, D)
            v_raw = qkv_p[:, Hq * 2 * D + Hk * D:].reshape(M, Hk, D)
            cos_r, sin_r = self.cos[pos], self.sin[pos]
            q = _apply_partial_rope(_rms_plus_one(q_raw, self.qw, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
            k = _apply_partial_rope(_rms_plus_one(k_raw, self.kw, eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
            kq, ksc = kv_quant(k.transpose(0, 1))
            vq, vsc = kv_quant(v_raw.transpose(0, 1))
            kc.index_copy_(1, slot, kq)
            vc.index_copy_(1, slot, vq)
            ks.index_copy_(1, slot, ksc)
            vs.index_copy_(1, slot, vsc)
            ikc.index_copy_(0, slot, iqk_p[:, nhi * ihd:nhi * ihd + ihd])
            if iq_buf is not None:
                iq_r = _rms_plus_one(iqk_p[:, :nhi * ihd].reshape(M, nhi, ihd), self.qln, eps)
                iq_buf.copy_(_apply_partial_rope(iq_r, cos_r.unsqueeze(1), sin_r.unsqueeze(1)))
        else:
            q = FK.attn_prep(
                qkv_p, iqk_p, pos, self.qw, self.kw, self.cos, self.sin,
                kc, vc, ikc, Hq, Hk, nhi * ihd, eps, slot=slot,
                qln=self.qln if iq_buf is not None else None, iq=iq_buf,
            )

        sel = p.rb["scratch"][self.sel_sc][:M]
        if cls > 0:
            own = SK.qsa_pool(
                ikc, p.d["qsa_oslot"][:M].view(-1, 4), p.d["qsa_opos"][:M].view(-1),
                self.kln, self.cos, self.sin, eps,
            )
            if ctx.write:
                st[self.pool_key].index_copy_(0, p.d["qsa_pidx"][:1], own[:1])
            if sm12x and nhi == 4 and ihd == 128 and M <= 32:
                from engine.models.qwen4_moe import kernels as KQ
                sc = KQ.qsa_scores_decode(iq_buf, st[self.pool_key], own.view(M, SK.OWN, -1), p.d["qsa_qctl"][:M], cls)
            else:
                sc = SK.qsa_scores(iq_buf, st[self.pool_key], own.view(M, SK.OWN, -1), p.d["qsa_qctl"][:M], cls)
            SK.qsa_select(sc, p.d["qsa_tail"][:M], sel)
        elif ctx.write:
            own0 = SK.qsa_pool(
                ikc, p.d["qsa_oslot"][:1, :4].contiguous(), p.d["qsa_opos"][:1, :1].reshape(-1).contiguous(),
                self.kln, self.cos, self.sin, eps,
            )
            st[self.pool_key].index_copy_(0, p.d["qsa_pidx"][:1], own0)

        o = SK.attn_rows(q, kc, vc, p.d["qsa_actl"][:M], p.d["anc"][:M], sel, bufs=None, ks=ks, vs=vs)
        if raw_o:
            return o
        return FK.gate_mul(o, qkv_p, D)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        qkv_iqk_s = self.qkv_iqk.bind(regime, device, rows)[0] if self.qkv_iqk is not None else None
        qkv_s = None if qkv_iqk_s is not None else self.qkv.bind(regime, device, rows)[0]
        iqk_s = None if qkv_iqk_s is not None else self.index_qk.bind(regime, device, rows)[0]
        o_s = self.o_proj.bind(regime, device, rows)[0]
        dev_t = torch.device(device) if device is not None else None
        cuda_bf16 = (dev_t is not None and dev_t.type == "cuda" and self.dtype == torch.bfloat16)
        sm12x = False
        if cuda_bf16:
            from engine.models.qwen4_moe import kernels as KQ
            sm12x = KQ.is_sm12x_cuda(dev_t)
        chunk = (regime == "chunk")
        o_fp8 = self.o_proj.w if (sm12x and isinstance(self.o_proj.w, _FP8PCWeight)) else None
        qkv_dim = self.Hq * 2 * self.D + 2 * self.Hk * self.D
        Hq, Hk, D, nhi, ihd, eps = self.Hq, self.Hk, self.D, self.nhi, self.ihd, self.eps
        ap_pool = _MultiEntPool(dev_t, max_lanes=16, width=16) if (cuda_bf16 and not chunk and not self.kv_fp8) else None
        ar_pool = _MultiEntPool(dev_t, max_lanes=16, width=8) if (cuda_bf16 and not chunk and not self.kv_fp8) else None
        ln_pool = _MultiEntPool(dev_t, max_lanes=64, width=1, dtype=torch.int32) if (cuda_bf16 and not chunk and not self.kv_fp8) else None

        def _gate_and_oproj(ctx, o_all: torch.Tensor, qkv_all: torch.Tensor) -> torch.Tensor:
            if o_fp8 is not None and D == 256:
                from engine.models.qwen4_moe import kernels as KQ
                oq, os_ = KQ.qsa_gate_mul_quant_fp8(o_all, qkv_all, Hq, D)
                if not chunk or int(qkv_all.shape[0]) <= BLOCK_ROWS:
                    return KQ.fp8_mma_prequant(oq, os_, o_fp8.w_u8, o_fp8.scale)
                return KQ.fp8_scaled_mm(oq, os_, o_fp8.w_fp8_t, o_fp8.scale_t)
            from tools import fn_kernels as FK
            return o_s(ctx, FK.gate_mul(o_all, qkv_all, D))

        def core_fn(ctx, qkv_all, iqk_all):
            if not cuda_bf16:
                if len(ctx.parts) == 1:
                    return self._run_cpu_lane(ctx, ctx.parts[0], qkv_all, iqk_all, chunk)
                outs = [self._run_cpu_lane(ctx, p, qkv_all[p.sl].contiguous(), iqk_all[p.sl].contiguous(), chunk) for p in ctx.parts]
                return torch.cat(outs, dim=0)

            if len(ctx.parts) == 1:
                return self._run_cuda_lane(ctx, ctx.parts[0], qkv_all, iqk_all, chunk, sm12x=sm12x, raw_o=(o_fp8 is not None))

            # Multi-lane batched CUDA QSA decode/verify (1 attn_prep_multi + 1 attn_rows_multi!)
            if (not chunk) and (not self.kv_fp8) and ap_pool is not None and len(ctx.parts) <= ap_pool.max_lanes and int(qkv_all.shape[0]) <= ln_pool.max_lanes:
                k0 = ctx.parts[0].state[self.k_key]
                v0 = ctx.parts[0].state[self.v_key]
                strides = (k0.stride(0), k0.stride(1), v0.stride(0), v0.stride(1))
                same_layout = all(
                    (p.state[self.k_key].stride(0), p.state[self.k_key].stride(1),
                     p.state[self.v_key].stride(0), p.state[self.v_key].stride(1)) == strides
                    and p.state[self.k_key].is_contiguous() and p.state[self.v_key].is_contiguous()
                    for p in ctx.parts
                )
                if same_layout:
                    from tools import fn_kernels as FK
                    from tools import fn_seq_kernels as SK
                    ap_ents = []
                    ar_ents = []
                    lanes_arr = []
                    sparse_lanes = []
                    nhi_max = 0
                    for j, p in enumerate(ctx.parts):
                        M_p = int(p.M)
                        st = p.state
                        cls = int((getattr(p, "cls", None) or {}).get(self.cls_key, 0))
                        iq_buf = p.rb["scratch"][self.iq_sc][:M_p] if cls > 0 else None
                        if cls > 0:
                            nhi_max = max(nhi_max, nhi)
                            sparse_lanes.append((p, cls, iq_buf))
                        ap_ents.append(FK.attn_prep_entry(
                            p.sl.start, M_p, st[self.k_key], st[self.v_key], st[self.ik_key],
                            p.d["pos"][:M_p], p.d["slot"][:M_p], iq=iq_buf,
                        ))
                        ar_ents.append(SK.attn_rows_entry(
                            p.sl.start, st[self.k_key], st[self.v_key],
                            p.d["qsa_actl"][:M_p], p.d["anc"][:M_p], p.rb["scratch"][self.sel_sc][:M_p],
                        ))
                        lanes_arr.extend([j] * M_p)
                    gkey = (
                        tuple((id(p.state), int(p.M), int(p.rb["slots"]), int((getattr(p, "cls", None) or {}).get(self.cls_key, 0))) for p in ctx.parts),
                        bool(ctx.write),
                    )
                    ap_d = ap_pool.write(gkey, np.asarray(ap_ents, dtype=np.int64))
                    ar_d = ar_pool.write(gkey, np.asarray(ar_ents, dtype=np.int64))
                    ln_d = ln_pool.write(gkey, np.asarray(lanes_arr, dtype=np.int32))
                    q_all = FK.attn_prep_multi(
                        qkv_all, iqk_all, ap_d, self.qw, self.kw, self.cos, self.sin,
                        Hq, Hk, nhi * ihd, ihd, nhi_max, eps, qln=self.qln if nhi_max else None,
                    )
                    for p, cls, iq_buf in sparse_lanes:
                        M_p = int(p.M)
                        st = p.state
                        own = SK.qsa_pool(
                            st[self.ik_key], p.d["qsa_oslot"][:M_p].view(-1, 4), p.d["qsa_opos"][:M_p].view(-1),
                            self.kln, self.cos, self.sin, eps,
                        )
                        if ctx.write:
                            st[self.pool_key].index_copy_(0, p.d["qsa_pidx"][:1], own[:1])
                        if sm12x and nhi == 4 and ihd == 128 and M_p <= 32:
                            from engine.models.qwen4_moe import kernels as KQ
                            sc = KQ.qsa_scores_decode(iq_buf, st[self.pool_key], own.view(M_p, SK.OWN, -1), p.d["qsa_qctl"][:M_p], cls)
                        else:
                            sc = SK.qsa_scores(iq_buf, st[self.pool_key], own.view(M_p, SK.OWN, -1), p.d["qsa_qctl"][:M_p], cls)
                        SK.qsa_select(sc, p.d["qsa_tail"][:M_p], p.rb["scratch"][self.sel_sc][:M_p])
                    if ctx.write:
                        for p in ctx.parts:
                            cls = int((getattr(p, "cls", None) or {}).get(self.cls_key, 0))
                            if cls == 0:
                                st = p.state
                                own0 = SK.qsa_pool(
                                    st[self.ik_key], p.d["qsa_oslot"][:1, :4].contiguous(),
                                    p.d["qsa_opos"][:1, :1].reshape(-1).contiguous(), self.kln, self.cos, self.sin, eps,
                                )
                                st[self.pool_key].index_copy_(0, p.d["qsa_pidx"][:1], own0)
                    o_all = SK.attn_rows_multi(q_all, ar_d, ln_d, strides, Hk, bufs=None)
                    return o_all if (o_fp8 is not None) else FK.gate_mul(o_all, qkv_all, D)

            outs = []
            for p in ctx.parts:
                qp = qkv_all[p.sl]
                ip = iqk_all[p.sl]
                outs.append(self._run_cuda_lane(ctx, p, qp, ip, chunk, sm12x=sm12x, raw_o=(o_fp8 is not None)))
            return torch.cat(outs, dim=0)

        core = Step(
            self.name, f"{self.name}.core/{regime}", core_fn,
            _R if not chunk else Props(True, "R", False),
            stateful=True, lanes="each",
            launches=("attn_prep", "qsa_select", "attn_rows", "gate_mul"),
            scalars={"layer": self.layer, "Hq": self.Hq, "Hk": self.Hk, "D": self.D,
                     "budget": self.budget, "ratio": self.ratio, "kv_fp8": self.kv_fp8},
        )

        def run(ctx, x):
            if qkv_iqk_s is not None:
                qi = qkv_iqk_s(ctx, x)
                qkv_all = qi[:, :qkv_dim]
                iqk_all = qi[:, qkv_dim:]
            else:
                qkv_all = qkv_s(ctx, x)
                iqk_all = iqk_s(ctx, x)
            c_out = core(ctx, qkv_all, iqk_all)
            if cuda_bf16 and o_fp8 is not None:
                return _gate_and_oproj(ctx, c_out, qkv_all)
            return o_s(ctx, c_out)

        subs = (qkv_iqk_s, core, o_s) if qkv_iqk_s is not None else (qkv_s, iqk_s, core, o_s)
        return [composite(self.name, f"{self.name}/{regime}", run, subs,
                          stateful=True, scalars={"layer": self.layer})]

    def commit_step(self) -> Step:
        k_k, v_k, ks_k, vs_k, ik_k, pool_k = (
            self.k_key, self.v_key, self.ks_key, self.vs_key, self.ik_key, self.pool_key
        )
        kv_fp8, ratio, ihd, eps = self.kv_fp8, self.ratio, self.ihd, self.eps

        def run(cctx):
            st, src, dst = cctx.state, cctx.d["src"], cctx.d["dst"]
            if cctx.moved:
                st[k_k].index_copy_(1, dst, st[k_k].index_select(1, src))
                st[v_k].index_copy_(1, dst, st[v_k].index_select(1, src))
                if kv_fp8:
                    st[ks_k].index_copy_(1, dst, st[ks_k].index_select(1, src))
                    st[vs_k].index_copy_(1, dst, st[vs_k].index_select(1, src))
                st[ik_k].index_copy_(0, dst, st[ik_k].index_select(0, src))
            # Pool any newly completed 4-token blocks in [L, L + n)
            ik = st[ik_k]
            n_tok = int(cctx.n)
            if ik.is_cuda and ik.dtype == torch.bfloat16 and ratio == 4 and ihd == 128 and n_tok <= BLOCK_ROWS:
                # 100% CUDA-graph-capturable: fixed `nb_max = ceil(n/4)`, zero host reads, invalid rows write to
                # `b1 + j` (strictly distinct, strictly `< cap`, never touching completed blocks `[0, b1 - 1]`).
                from tools import fn_seq_kernels as SK
                nb_max = (n_tok + ratio - 1) // ratio
                L_t = dst[0]
                delta_t = cctx.rb["d"]["pos"][0] - L_t
                b0 = torch.div(L_t, ratio, rounding_mode="floor")
                b1 = torch.div(L_t + n_tok, ratio, rounding_mode="floor")
                j = self._commit_j[:nb_max]
                valid = j < (b1 - b0)
                blk = b0 + j
                slots = torch.where(valid[:, None], blk[:, None] * ratio + self._commit_u[None, :], 0).to(torch.int32)
                posb = torch.where(valid, (blk * ratio + delta_t).clamp_min(0), 0).to(torch.int32)
                dst_row = torch.where(valid, blk, b1 + j)
                own = SK.qsa_pool(ik, slots, posb, self.kln, self.cos, self.sin, eps)
                st[pool_k].index_copy_(0, dst_row, own)
            else:
                L = int(st.length)
                b0 = L // ratio
                b1 = (L + n_tok) // ratio
                if b1 > b0:
                    delta = int(getattr(st, "delta", 0))
                    nb = b1 - b0
                    if ik.is_cuda and ik.dtype == torch.bfloat16 and ratio == 4 and ihd == 128:
                        from tools import fn_seq_kernels as SK
                        slots = torch.arange(b0 * 4, b1 * 4, device=ik.device, dtype=torch.int32).view(nb, 4)
                        posb = (torch.arange(b0, b1, device=ik.device, dtype=torch.int32) * 4 + delta).clamp_min(0)
                        SK.qsa_pool(ik, slots, posb, self.kln, self.cos, self.sin, eps, out=st[pool_k][b0:b1])
                    else:
                        raw = ik[b0 * ratio:b1 * ratio].view(nb, ratio, ihd)
                        starts = (torch.arange(b0, b1, device=ik.device, dtype=torch.long) * ratio + delta).clamp_min(0)
                        st[pool_k][b0:b1].copy_(_pool_blocks_torch(raw, self.kln, self.cos, self.sin, ratio, eps, starts))

        return Step(self.name, f"{self.name}.commit", run, _R, stateful=True, lanes="each",
                    launches=("index_copy", "qsa_pool"), scalars={"layer": self.layer})


# ------------------------------------------------------------------ Sparse MoE + Gated Shared Expert Op
class Qwen4MoEOp(Op):
    """Qwen4 MoE: fp32 softmax top-k router (`norm_topk_prob=True`) + routed bank + sigmoid-gated shared expert."""

    name = "qwen4.moe"

    def __init__(
        self,
        layer: int,
        cfg: Qwen4MoeConfig,
        router_lin: Linear,
        bank,
        shared_gate_up: Linear,
        shared_down: Linear,
        shared_gate: Linear,
        dtype: torch.dtype,
        router_shg_w: torch.Tensor | None = None,
        shared_gu_interleaved: bool = False,
    ):
        self.layer = int(layer)
        self.E = cfg.num_experts
        self.k = cfg.num_experts_per_tok
        self.norm_topk = cfg.norm_topk_prob
        self.router = router_lin
        self.bank = bank
        self.shared_gu = shared_gate_up
        self.shared_down = shared_down
        self.shared_gate = shared_gate
        self.dtype = dtype
        self.router_shg_w = router_shg_w
        self.shared_gu_interleaved = bool(shared_gu_interleaved)

    def weights(self) -> dict:
        out: dict = {}
        for tag, op in (("router", self.router), ("shared_gu", self.shared_gu),
                        ("shared_down", self.shared_down), ("shared_gate", self.shared_gate)):
            out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        b = self.bank
        if isinstance(b, NVFP4MoEBank):
            out.update(w13=b.w13, w13_scale=b.w13_scale, w13_scale_2=b.w13_scale_2,
                       w2=b.w2, w2_scale=b.w2_scale, w2_scale_2=b.w2_scale_2)
        elif isinstance(b, MXFP8MoEBank):
            out.update(w13=b.w13, w13_scale=b.w13_scale, w2=b.w2, w2_scale=b.w2_scale)
        else:
            out.update(w13=b.w13, w2=b.w2)
        return out

    def _route(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = F.softmax(logits.float(), dim=-1)
        if logits.is_cuda:
            wts, ids = torch.topk(probs, self.k, dim=-1)
        else:
            # Keep the CPU router's tie break identical to the cascade fallback and Triton.
            wts, ids = torch.sort(probs, dim=-1, descending=True, stable=True)
            wts, ids = wts[..., :self.k], ids[..., :self.k]
        if self.norm_topk:
            wts = wts / wts.sum(dim=-1, keepdim=True)
        return ids.to(torch.int32), wts.to(logits.dtype).float()

    def _run_routed_cpu(self, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        M, H = x.shape
        dt = x.dtype
        out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
        bank = self.bank
        ids_l = ids.tolist()
        wts_l = wts.tolist()
        for m in range(M):
            xm = x[m:m + 1]
            acc = torch.zeros((1, H), dtype=torch.float32, device=x.device)
            for j in range(self.k):
                e = int(ids_l[m][j])
                w_sc = float(wts_l[m][j])
                if isinstance(bank, NVFP4MoEBank):
                    w13 = dequant_nvfp4_block16(
                        bank.w13[e], bank.w13_scale[e], bank.w13_scale_2[e], out_dtype=dt
                    )
                    w2 = dequant_nvfp4_block16(
                        bank.w2[e], bank.w2_scale[e], bank.w2_scale_2[e], out_dtype=dt
                    )
                    if bank.interleaved:
                        gu = F.linear(xm, w13)
                        g, u = gu[:, 0::2], gu[:, 1::2]
                    else:
                        g, u = F.linear(xm, w13).chunk(2, dim=-1)
                elif isinstance(bank, MXFP8MoEBank):
                    w13 = dequant_mxfp8_block32(bank.w13[e], bank.w13_scale[e], out_dtype=dt)
                    w2 = dequant_mxfp8_block32(bank.w2[e], bank.w2_scale[e], out_dtype=dt)
                    g, u = F.linear(xm, w13).chunk(2, dim=-1)
                else:
                    w13 = bank.w13[e].to(dt)
                    w2 = bank.w2[e].to(dt)
                    g, u = F.linear(xm, w13).chunk(2, dim=-1)
                act = F.silu(g) * u
                ye = F.linear(act, w2)
                acc = acc + (ye.to(dt) * w_sc).float() if dt != torch.float32 else (acc + ye * w_sc)
            out[m:m + 1] = acc
        return out.to(dt)

    def _run_plain_chunk(self, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        M, H = x.shape
        S = ids.shape[1]
        bank = self.bank
        I_ex = bank.w13.shape[1] // 2
        dt = x.dtype
        flat = ids.reshape(-1).long()
        yd = torch.empty((M * S, H), dtype=torch.float32, device=x.device)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=bank.E).tolist()
        o = 0
        for ex, cnt in enumerate(counts):
            if not cnt:
                continue
            pairs = order[o:o + cnt]
            o += cnt
            xm = x.index_select(0, pairs // S)
            gu = F.linear(xm, bank.w13[ex].to(dt))
            yd[pairs] = F.linear(F.silu(gu[:, :I_ex]) * gu[:, I_ex:], bank.w2[ex].to(dt)).float()
        if x.is_cuda and dt == torch.bfloat16:
            from tools import fn_kernels as FK
            return FK.moe_combine(yd, ids.to(torch.int32).contiguous(), wts.contiguous())
        return (yd.view(M, S, H) * wts.unsqueeze(-1)).sum(dim=1).to(dt)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        rt_s = self.router.bind(regime, device, rows)[0]
        sgu_s = self.shared_gu.bind(regime, device, rows)[0]
        sd_s = self.shared_down.bind(regime, device, rows)[0]
        sg_s = self.shared_gate.bind(regime, device, rows)[0]
        bank = self.bank
        chunk = (regime == "chunk")
        dev_t = torch.device(device) if device is not None else None
        cuda = (dev_t is not None and dev_t.type == "cuda")
        is_nv4 = isinstance(bank, NVFP4MoEBank)
        is_mx8 = isinstance(bank, MXFP8MoEBank)
        sm12x = False
        if cuda:
            from engine.models.qwen4_moe import kernels as KQ
            sm12x = KQ.is_sm12x_cuda(dev_t)
        sgu_fp8 = self.shared_gu.w if (sm12x and isinstance(self.shared_gu.w, _FP8PCWeight)) else None
        sd_fp8 = self.shared_down.w if (sm12x and isinstance(self.shared_down.w, _FP8PCWeight)) else None
        router_shg_w = self.router_shg_w if sm12x else None
        sgu_inter = self.shared_gu_interleaved

        # Pre-allocate SM121a MoE decode workspaces outside CUDA graph capture so zero allocs happen during capture.
        if cuda and (is_nv4 or is_mx8) and sm12x:
            from engine.models.qwen4_moe import kernels as KQ
            from tools.k_nvfp4_moe import _decode_ws
            from tools.k_sm121_mma import _get_mxfp8_dec_ws, _get_nvfp4_dec_ws
            I_ex = int(bank.w13.shape[1]) // 2
            H_ex = int(bank.w2.shape[1])
            max_pairs = max(64, BLOCK_ROWS) * int(self.k)
            _decode_ws(dev_t, bank.E, max_pairs, I_ex, H_ex)
            if is_nv4:
                KQ.get_moe_dec_ws(dev_t, max(64, BLOCK_ROWS), int(self.k), bank.E, H_ex, I_ex)
                KQ.get_route_ws(dev_t, max(64, BLOCK_ROWS), bank.E)
                _get_nvfp4_dec_ws(dev_t, BLOCK_ROWS, BLOCK_ROWS * int(self.k), bank.E, H_ex, I_ex)
            else:
                _get_mxfp8_dec_ws(dev_t, BLOCK_ROWS, BLOCK_ROWS * int(self.k), bank.E, H_ex, I_ex)

        use_fast_nv4 = (
            sm12x and is_nv4 and router_shg_w is not None and sgu_fp8 is not None and sd_fp8 is not None
            and self.k == 8 and getattr(bank, "interleaved", False)
        )

        def run(ctx, x: torch.Tensor) -> torch.Tensor:
            M, H = int(x.shape[0]), int(x.shape[1])
            if use_fast_nv4 and x.dtype == torch.bfloat16:
                from engine.models.qwen4_moe import kernels as KQ
                ids, wts, shg = KQ.route_softmax_topk8_shgate(x, router_shg_w, E=self.E, norm_topk=self.norm_topk)
                if chunk and M > BLOCK_ROWS:
                    gu_s = sgu_s(ctx, x)
                    sact_q, sact_s = KQ.silu_mul_quant_fp8(gu_s, interleaved=sgu_inter)
                    se_out = KQ.fp8_scaled_mm(sact_q, sact_s, sd_fp8.w_fp8_t, sd_fp8.scale_t)
                    return KQ.qwen4_nvfp4_moe_prefill_fused(x, ids, wts, bank, se_out, shg)
                I_ex = int(bank.w13.shape[1]) // 2
                ws_sact, ws_sout = KQ.get_moe_dec_ws(x.device, M, self.k, bank.E, H, I_ex)[-2:]
                if sgu_inter:
                    sact = KQ.fp8_mma_linear_fast(x, sgu_fp8.w_u8, sgu_fp8.scale, out=ws_sact, silu_inter=True)
                else:
                    gu_s = KQ.fp8_mma_linear_fast(x, sgu_fp8.w_u8, sgu_fp8.scale)
                    gs, us = gu_s.chunk(2, dim=-1)
                    sact = F.silu(gs) * us
                se_out = KQ.fp8_mma_linear_fast(sact, sd_fp8.w_u8, sd_fp8.scale, out=ws_sout, slot=1)
                nv4 = KQ.get_cached_nv4(x)
                if nv4 is None:
                    if H == 2048 and M <= 64:
                        _, nv4 = KQ.quant_2048_fp8_nv4(x, want_fp8=False, want_nv4=True)
                    else:
                        from tools.k_sm121_mma import quant_nvfp4_rows_cuda
                        nv4 = quant_nvfp4_rows_cuda(x.contiguous())
                return KQ.qwen4_nvfp4_moe_decode(
                    nv4[0], nv4[1], nv4[2], ids, wts, bank, shared_out=se_out, shg=shg,
                )

            logits = rt_s(ctx, x)
            ids, wts = self._route(logits)
            if cuda and is_nv4 and x.dtype == torch.bfloat16:
                from tools.k_nvfp4_moe import _decode_ws
                from tools.k_sm121_mma import is_sm12x_cuda, nvfp4_moe_sm121_decode, nvfp4_moe_sm121_prefill
                if is_sm12x_cuda(x.device):
                    if chunk and M > BLOCK_ROWS:
                        routed = nvfp4_moe_sm121_prefill(x.contiguous(), ids, wts, bank, gate_cap=0.0, up_cap=0.0)
                    else:
                        I_ex = int(bank.w13.shape[1]) // 2
                        ws = _decode_ws(x.device, bank.E, M * int(ids.shape[1]), I_ex, H)
                        routed = nvfp4_moe_sm121_decode(
                            x.contiguous(), ids, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                            gate_cap=0.0, up_cap=0.0,
                        )
                else:
                    routed = self._run_routed_cpu(x, ids, wts)
            elif cuda and is_mx8 and x.dtype == torch.bfloat16:
                from tools.k_nvfp4_moe import _decode_ws
                from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_decode, mxfp8_moe_sm121_prefill
                if is_sm12x_cuda(x.device):
                    if chunk and M > BLOCK_ROWS:
                        routed = mxfp8_moe_sm121_prefill(x.contiguous(), ids, wts, bank, gate_cap=0.0, up_cap=0.0)
                    else:
                        I_ex = int(bank.w13.shape[1]) // 2
                        ws = _decode_ws(x.device, bank.E, M * int(ids.shape[1]), I_ex, H)
                        routed = mxfp8_moe_sm121_decode(
                            x.contiguous(), ids, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                            gate_cap=0.0, up_cap=0.0,
                        )
                else:
                    routed = self._run_routed_cpu(x, ids, wts)
            elif cuda and chunk and M > BLOCK_ROWS and not is_nv4 and not is_mx8:
                routed = self._run_plain_chunk(x, ids, wts)
            else:
                routed = self._run_routed_cpu(x, ids, wts)

            gu_s = sgu_s(ctx, x)
            gs, us = (gu_s[:, 0::2], gu_s[:, 1::2]) if sgu_inter else gu_s.chunk(2, dim=-1)
            se_out = sd_s(ctx, F.silu(gs) * us)
            se_gate = torch.sigmoid(sg_s(ctx, x))
            return (routed + se_gate * se_out).to(x.dtype)

        return [composite(
            self.name, f"{self.name}/{regime}", run, (rt_s, sgu_s, sd_s, sg_s),
            props=_R if not chunk else _G,
            scalars={"layer": self.layer, "E": self.E, "k": self.k, "bank": type(bank).__name__},
        )]


# ------------------------------------------------------------------ Model Builder
def _tap_layers_for_dflash2() -> tuple[int, ...]:
    ckpt = (_S.get("QWEN4_DFLASH2_CKPT") or "").strip()
    if not ckpt or not os.path.isdir(ckpt):
        return ()
    cp = os.path.join(ckpt, "config.json")
    if not os.path.isfile(cp):
        return ()
    with open(cp, encoding="utf-8") as f:
        raw = json.load(f)
    dc = raw.get("dflash_config") or {}
    tids = dc.get("target_layer_ids") or raw.get("target_layer_ids") or ()
    return tuple(int(x) for x in tids)


class Parts:
    def __init__(
        self,
        cfg: Qwen4MoeConfig,
        loaded: N.LoadedQwen4Moe,
        device="cpu",
        max_len: int = 32768,
        dtype: torch.dtype = torch.bfloat16,
        kv_fp8: bool | None = None,
        dense_fmt: str | None = None,
    ):
        self.cfg = cfg
        self.loaded = loaded
        self.W = loaded.W
        self.experts = loaded.experts
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.sm12x = False
        if self.cuda:
            from engine.models.qwen4_moe import kernels as KQ
            self.sm12x = KQ.is_sm12x_cuda(self.device)
        self.dtype = dtype
        self.max_len = int(max_len)
        self.kv_fp8 = ((_S.get("QWEN4_KV_FP8", "0") == "1") if kv_fp8 is None else bool(kv_fp8)) and self.cuda
        self.dense_fmt = (_S.get("QWEN4_DENSE_FMT", "bf16") if dense_fmt is None else dense_fmt).strip().lower()
        self.formats = (
            NVFP4LinearFormat(),
            MXFP8LinearFormat(),
            FP8PCFormat(),
            Plain(rows=dev_rows if self.cuda else host_rows, rows_max=BLOCK_ROWS, cast=True, chunk="linear" if self.cuda else "rows"),
        )
        self.cos, self.sin, self.inv_freq = _build_rope_tables(
            max(self.max_len + 128, 4096), cfg.rotary_dim, cfg.rope_theta, self.device, self.dtype
        )

    def _lin(self, key: str, quant_ok: bool = True, f32: bool = False) -> Linear:
        w = self.W[key]
        if quant_ok:
            w = _maybe_quant_dense(w, self.dense_fmt, self.cuda)
        return Linear(w, self.formats, f32=f32, label=key)

    def embed(self) -> Embed:
        return Embed(self.W["embed_tokens.weight"])

    def residual(self) -> Qwen4MixerHC:
        c = self.cfg
        hc_int8 = (_S.get("QWEN4_HC_INT8", "0") == "1")
        return Qwen4MixerHC(c.hidden_size, c.hc_count, c.rms_norm_eps, dtype=self.dtype, fused_mix=(self.cuda and hc_int8))

    def image_rows(self) -> Qwen4ImageRows:
        return Qwen4ImageRows(self.cfg.hc_count, self.cos, self.sin, self.inv_freq)

    def ple(self, li: int) -> Qwen4PLEOp:
        p = f"layers.{li}.ple."
        kw = self.W[p + "key_proj.weight"]
        vw = self.W[p + "value_proj.weight"]
        kv_proj = None
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(kw) and torch.is_tensor(vw)
            and kw.dtype == torch.bfloat16 and vw.dtype == torch.bfloat16
            and (kw.shape[1] % 64) == 0 and ((kw.shape[0] + vw.shape[0]) % 8) == 0
        ):
            kv_w = _FP8PCWeight.from_bf16(torch.cat((kw, vw), dim=0).contiguous())
            kv_proj = Linear(kv_w, self.formats, label=p + "kv_proj.weight")
        return Qwen4PLEOp(
            layer=li,
            cfg=self.cfg,
            ng_hash=self.loaded.ple_hashes[li],
            table=self.loaded.ple_tables[li],
            key_proj=Linear(kw, self.formats, label=p + "key_proj.weight") if kv_proj is not None else self._lin(p + "key_proj.weight", quant_ok=True),
            value_proj=Linear(vw, self.formats, label=p + "value_proj.weight") if kv_proj is not None else self._lin(p + "value_proj.weight", quant_ok=True),
            norm_key=self.W[p + "norm_key.weight"],
            norm_query=self.W[p + "norm_query.weight"],
            norm_conv=self.W[p + "norm_conv.weight"],
            conv_w=self.W[p + "conv1d.weight"],
            dtype=self.dtype,
            kv_proj=kv_proj,
        )

    def gdn(self, li: int) -> MixGDN:
        c = self.cfg
        la = f"layers.{li}.linear_attn."
        cls = Qwen4GDNOp if (self.sm12x and self.dtype == torch.bfloat16) else MixGDN
        return cls(
            layer=li,
            qkvz=self._lin(la + "qkvz.weight", quant_ok=True),
            ab=self._lin(la + "ab.weight", quant_ok=False),
            out=self._lin(la + "out_proj.weight", quant_ok=True),
            conv_weight=self.W[la + "conv1d.weight"],
            a_log=self.W[la + "A_log"],
            dt_bias=self.W[la + "dt_bias"],
            norm=self.W[la + "norm.weight"],
            key_heads=c.linear_num_key_heads,
            value_heads=c.linear_num_value_heads,
            key_dim=c.linear_key_head_dim,
            value_dim=c.linear_value_head_dim,
            eps=c.rms_norm_eps,
            sigmoid_gate=(c.output_gate_type == "sigmoid"),
            dtype=self.dtype,
            commit="parked",
            capture_commit=True,
            norm_rows=_fp32_gated_norm if self.dtype == torch.float32 else None,
            kernels=_Qwen4GDNKernels if (self.cuda and self.dtype == torch.bfloat16) else None,
        )

    def qsa(self, li: int) -> Qwen4QSAAttnOp:
        sa = f"layers.{li}.self_attn."
        qkv_w = self.W[sa + "qkv.weight"]
        iqk_w = self.W[sa + "indexer.index_qk_proj.weight"]
        qkv_iqk = None
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(qkv_w) and torch.is_tensor(iqk_w)
            and qkv_w.dtype == torch.bfloat16 and iqk_w.dtype == torch.bfloat16
            and (qkv_w.shape[1] % 64) == 0 and ((qkv_w.shape[0] + iqk_w.shape[0]) % 8) == 0
        ):
            fused = _FP8PCWeight.from_bf16(torch.cat((qkv_w, iqk_w), dim=0).contiguous())
            qkv_iqk = Linear(fused, self.formats, label=sa + "qkv_iqk.weight")
        return Qwen4QSAAttnOp(
            layer=li,
            cfg=self.cfg,
            qkv=Linear(qkv_w, self.formats, label=sa + "qkv.weight") if qkv_iqk is not None else self._lin(sa + "qkv.weight", quant_ok=True),
            o_proj=self._lin(sa + "o_proj.weight", quant_ok=True),
            index_qk=Linear(iqk_w, self.formats, label=sa + "indexer.index_qk_proj.weight") if qkv_iqk is not None else self._lin(sa + "indexer.index_qk_proj.weight", quant_ok=True),
            q_norm=self.W[sa + "q_norm.weight"],
            k_norm=self.W[sa + "k_norm.weight"],
            iq_norm=self.W[sa + "indexer.q_layernorm.weight"],
            ik_norm=self.W[sa + "indexer.k_layernorm.weight"],
            cos=self.cos,
            sin=self.sin,
            dtype=self.dtype,
            kv_fp8=self.kv_fp8,
            max_len=self.max_len,
            qkv_iqk=qkv_iqk,
        )

    def moe(self, li: int) -> Qwen4MoEOp:
        m = f"layers.{li}.mlp."
        rt_w = self.W[m + "gate.weight"]
        sg_w = self.W[m + "shared_expert_gate.weight"]
        sgu_raw = self.W[m + "shared_expert.gate_up.weight"]
        router_shg_w = None
        sgu_inter = False
        if (
            self.sm12x and self.dtype == torch.bfloat16
            and torch.is_tensor(rt_w) and torch.is_tensor(sg_w)
            and rt_w.dtype == torch.bfloat16 and sg_w.dtype == torch.bfloat16
        ):
            router_shg_w = torch.cat((rt_w, sg_w), dim=0).contiguous()
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(sgu_raw) and sgu_raw.dtype == torch.bfloat16
            and (sgu_raw.shape[1] % 64) == 0 and (sgu_raw.shape[0] % 16) == 0
        ):
            I_sh = int(sgu_raw.shape[0]) // 2
            w_inter = torch.stack((sgu_raw[:I_sh], sgu_raw[I_sh:]), dim=1).reshape(2 * I_sh, sgu_raw.shape[1]).contiguous()
            sgu_lin = Linear(_FP8PCWeight.from_bf16(w_inter), self.formats, label=m + "shared_expert.gate_up.weight")
            sgu_inter = True
        else:
            sgu_lin = self._lin(m + "shared_expert.gate_up.weight", quant_ok=True)
        return Qwen4MoEOp(
            layer=li,
            cfg=self.cfg,
            router_lin=self._lin(m + "gate.weight", quant_ok=False),
            bank=self.experts[li],
            shared_gate_up=sgu_lin,
            shared_down=self._lin(m + "shared_expert.down_proj.weight", quant_ok=True),
            shared_gate=self._lin(m + "shared_expert_gate.weight", quant_ok=False),
            dtype=self.dtype,
            router_shg_w=router_shg_w,
            shared_gu_interleaved=sgu_inter,
        )

    def hc_open(self, prefix: str, *, prequant_fp8: bool = False, prequant_nv4: bool = False) -> dict:
        out = {
            "norm": self.W[prefix + "hc_norm.weight"],
            "down": self.W[prefix + "down_inject.weight"],
            "up": self.W[prefix + "input_mix_weight_up.weight"],
        }
        if self.sm12x:
            if prequant_fp8:
                out["prequant_fp8"] = True
            if prequant_nv4:
                out["prequant_nv4"] = True
        return out

    def head(self) -> Head:
        w = _maybe_quant_dense(self.W["lm_head.weight"], self.dense_fmt, self.cuda)
        return Head(w, self.formats)


def describe(
    cfg: Qwen4MoeConfig,
    loaded: N.LoadedQwen4Moe,
    device="cpu",
    max_len: int = 32768,
    dtype: torch.dtype | None = None,
    tap_layers: tuple[int, ...] | None = None,
    tap_mode: str | None = None,
    kv_fp8: bool | None = None,
    dense_fmt: str | None = None,
) -> Model:
    """Build the full `Model` description (host CPU run = exact torch reference)."""
    if dtype is None:
        ew = loaded.W.get("embed_tokens.weight")
        dtype = ew.dtype if (torch.is_tensor(ew) and ew.dtype in (torch.bfloat16, torch.float32)) else torch.bfloat16
    P = Parts(cfg, loaded, device=device, max_len=max_len, dtype=dtype, kv_fp8=kv_fp8, dense_fmt=dense_fmt)
    taps = _tap_layers_for_dflash2() if tap_layers is None else tuple(int(x) for x in tap_layers)
    mode = (_S.get("QWEN4_DFLASH2_TAP", "hc_mean") if tap_mode is None else tap_mode).strip().lower()

    # Completed output of target layer k = residual entering layer k+1 (site 2*(k+1)), matching SGLang PR #45142.
    tap_at: dict[int, list[int]] = {}
    for k in taps:
        site_idx = 2 * (k + 1)
        if 0 <= site_idx < 2 * cfg.num_hidden_layers:
            tap_at.setdefault(site_idx, []).append(k)

    R_hc = cfg.hc_lowrank
    sites: list[Site] = []
    for li in range(cfg.num_hidden_layers):
        attn_idx = 2 * li
        pre_ops: list[Op] = []
        if li == 0:
            pre_ops.append(P.image_rows())
        for k in tap_at.get(attn_idx, ()):
            pre_ops.append(Qwen4Tap(k, cfg.hc_count, cfg.hidden_size, mode=mode))
        if cfg.has_ple(li):
            pre_ops.append(P.ple(li))

        attn_hc = f"layers.{li}.attn_hyper_connection."
        mlp_hc = f"layers.{li}.mlp_hyper_connection."
        # Next site's hc_norm (None if next layer has PLE which modifies `h` before its attn_hc!)
        if li + 1 < cfg.num_hidden_layers:
            next_layer_norm = None if cfg.has_ple(li + 1) else P.W[f"layers.{li + 1}.attn_hyper_connection.hc_norm.weight"]
        else:
            next_layer_norm = P.W["hyper_connection_mixer.hc_norm.weight"]

        attn_op = P.qsa(li) if cfg.is_full(li) else P.gdn(li)
        want_fp8_attn = (P.dense_fmt == "fp8")
        want_nv4_moe = isinstance(P.experts[li], NVFP4MoEBank)
        sites.append(Site(
            attn_op,
            pre=tuple(pre_ops),
            open=P.hc_open(attn_hc, prequant_fp8=want_fp8_attn),
            close={"rank": R_hc, "next_norm": P.W[mlp_hc + "hc_norm.weight"]},
        ))
        sites.append(Site(
            P.moe(li),
            open=P.hc_open(mlp_hc, prequant_fp8=want_fp8_attn, prequant_nv4=want_nv4_moe),
            close={"rank": R_hc, "next_norm": next_layer_norm},
        ))

    head_op = P.head()
    end_fp8 = isinstance(head_op.w, _FP8PCWeight)
    end_nv4 = isinstance(head_op.w, N.NVFP4LinearWeight)
    return Model(
        embed=P.embed(),
        residual=P.residual(),
        sites=sites,
        end=P.hc_open("hyper_connection_mixer.", prequant_fp8=end_fp8, prequant_nv4=end_nv4),
        head=head_op,
        pick=Pick(),
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dtype,
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
    )


# ------------------------------------------------------------------ Serving, Vision & Manifest
CAPS = Capabilities(
    caches=True,
    side_slots=True,
    anchor_grid=CHUNK_ROWS,
    shadow=False,
    joint_verify=True,
    joint_plain=True,
    side_lane=False,
    conductor={"notes": False},
)

MODULES = (
    "engine/models/qwen4_moe/arch.py",
    "engine/models/qwen4_moe/config.py",
    "engine/models/qwen4_moe/describe.py",
    "engine/models/qwen4_moe/dflash2_head.py",
    "engine/models/qwen4_moe/kernels.py",
    "engine/models/qwen4_moe/knobs.py",
    "engine/models/qwen4_moe/mtp_head.py",
    "engine/models/qwen4_moe/names.py",
    "engine/models/qwen4_moe/ple.py",
    "engine/models/qwen4_moe/spec.py",
    "engine/models/qwen4_moe/tokenizer.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/mxfp8.py",
    "engine/methods/formats/nvfp4.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/head.py",
    "engine/methods/ops/image_rows.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/mix_gdn.py",
    "engine/methods/ops/norm_gated.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/tap.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/methods/serving/build.py",
    "engine/methods/serving/serving.py",
    "engine/gdn.py",
    "engine/vision.py",
    "tools/fn_kernels.py",
    "tools/fn_seq_kernels.py",
    "tools/gdn_prefill_kernels.py",
    "tools/k_mxfp8_moe.py",
    "tools/k_nvfp4_moe.py",
    "tools/k_sm121_mma.py",
    "tools/kv_fp8.py",
)


def manifest() -> Manifest:
    return Manifest(arch="qwen4_moe", modules=MODULES)


def _head_hook(srv):
    loaded = getattr(srv, "loaded", None)
    cfg = getattr(srv, "cfg", None)
    if loaded is None or cfg is None:
        from engine.methods.mtp_drafter import NoHead
        return None, NoHead()
    ckpt = (_S.get("QWEN4_DFLASH2_CKPT") or "").strip()
    if ckpt and os.path.isdir(ckpt):
        from engine.models.qwen4_moe.dflash2_head import build_dflash2_head
        return build_dflash2_head(srv, cfg, loaded, ckpt)
    mtp_depth = int(_S.get("QWEN4_MTP_DEPTH", "0") or "0")
    if mtp_depth > 0 and loaded.mtp:
        from engine.models.qwen4_moe.mtp_head import build_mtp_head
        return build_mtp_head(srv, cfg, loaded, depth=mtp_depth)
    from engine.methods.mtp_drafter import NoHead
    return None, NoHead()


def _vision_hook(path: str, cfg: Qwen4MoeConfig, device):
    from engine.vision import VisionTower, load_vision_config

    def _tower_of(vcfg):
        if vcfg is None:
            return None
        dev = torch.device(device)
        # Keep vision tower in FP32 with TF32 disabled on CUDA to avoid SM121a BF16 Conv3d/GELU NaN drift.
        dt = torch.float32 if dev.type == "cuda" else torch.bfloat16
        tower = VisionTower.from_checkpoint(path, vcfg, device=device, dtype=dt)
        if dev.type == "cuda":
            orig_enc = tower.encode

            def _fp32_encode(pv, grid):
                prev_mm = torch.backends.cuda.matmul.allow_tf32
                prev_dn = torch.backends.cudnn.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                try:
                    return orig_enc(pv.float(), grid)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_mm
                    torch.backends.cudnn.allow_tf32 = prev_dn

            tower.encode = _fp32_encode
        return tower

    return _tower_of, load_vision_config


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
    if "nvfp4" in low:
        return "qwen4-35b-a3b-nvfp4"
    if "fp8" in low:
        return "qwen4-35b-a3b-fp8"
    if "exl3" in low:
        return "qwen4-35b-a3b-exl3"
    return f"qwen4-35b-a3b-{low}"


def _load_tokenizer(path: str):
    from engine.models.qwen4_moe.tokenizer import load_tokenizer
    return load_tokenizer(path)


FAMILY = build.Family(
    label="Qwen4-35B-A3B",
    model_id="qwen4-35b-a3b",
    caps=CAPS,
    manifest=manifest,
    load=N.load,
    describe=describe,
    profile_of=_profile_of,
    prefill_tok_s=5200.0,
    graphs=lambda: _S.get("QWEN4_GRAPHS", "1") == "1",
    head=_head_hook,
    vision=_vision_hook,
    tokenizer=_load_tokenizer,
    weights_info={
        "format": "nvfp4+fp8-ple+fp8-dense",
        "kv_cache": "bf16 (10 QSA 16Q/2KV D=256 layers, 25 KiB/tok + 30 GDN states 60 MiB)",
    },
)


def _make_qwen4_fast_commit(rt):
    """Build a 1-to-2 launch CUDA commit function replacing 520 eager per-step launches on side lanes!

    Uses `SK.commit_multi` (1 launch for all 30 GDN parked rows + pn fill + conv shifts + PLE conv shift
    + moved QSA KV/IK copies) and conditional `SK.qsa_pool_multi` (1 launch only on 4-token block boundaries).
    """
    gdn_ops = [s.op for s in rt.model.sites if isinstance(s.op, MixGDN)]
    qsa_ops = [s.op for s in rt.model.sites if isinstance(s.op, Qwen4QSAAttnOp)]
    ple_ops = [p for s in rt.model.sites for p in s.pre if isinstance(p, Qwen4PLEOp)]
    tap_ops = [p for s in rt.model.sites for p in s.pre if isinstance(p, Qwen4Tap)]
    if not gdn_ops or any((not op.parks) or (not op.commit_graph) for op in gdn_ops):
        return None
    if any(op.kv_fp8 or op.ratio != 4 or op.ihd != 128 for op in qsa_ops):
        return None

    dev = rt.device
    max_n = BLOCK_ROWS
    max_ent = len(gdn_ops) * 5 + len(ple_ops) + len(qsa_ops) * 5 + 16
    stage_cache: dict = {}

    def _get_stage(sid: int):
        sb = stage_cache.get(sid)
        if sb is None:
            # Pack idx/src/dst (3*max_n int64) + zero (1 int64) in one buffer, n_i32 (1 int32),
            # plus QSA pool staging (max_nb*4 slots + max_nb posb int32, max_nb rows int64).
            max_nb = (max_n + 3) // 4 + 1
            h64 = torch.zeros(3 * max_n + 1 + max_nb, dtype=torch.int64, pin_memory=True)
            d64 = torch.zeros(3 * max_n + 1 + max_nb, dtype=torch.int64, device=dev)
            h32 = torch.zeros(1 + max_nb * 5, dtype=torch.int32, pin_memory=True)
            d32 = torch.zeros(1 + max_nb * 5, dtype=torch.int32, device=dev)
            ent_h = torch.zeros((max_ent, 16), dtype=torch.int64, pin_memory=True)
            ent_d = torch.zeros((max_ent, 16), dtype=torch.int64, device=dev)
            pent_h = torch.zeros((max(1, len(qsa_ops)), 16), dtype=torch.int64, pin_memory=True)
            pent_d = torch.zeros((max(1, len(qsa_ops)), 16), dtype=torch.int64, device=dev)
            ev = torch.cuda.Event()
            ev.record()
            if len(stage_cache) >= 64:
                stage_cache.pop(next(iter(stage_cache)))
            sb = stage_cache[sid] = {
                "h64": h64, "d64": d64, "h32": h32, "d32": d32,
                "ent_h": ent_h, "ent_d": ent_d, "pent_h": pent_h, "pent_d": pent_d,
                "ev": ev, "max_nb": max_nb,
            }
        return sb

    def fast_commit(st, path: list) -> bool:
        if st.block is None or dev.type != "cuda":
            return False
        tokens, parents, _paths, rbkey = st.block
        p_list = [int(r) for r in path]
        if p_list and (p_list[0] != 0 or any(parents[b] != a for a, b in zip(p_list, p_list[1:]))):
            raise ValueError(f"{p_list} is not a root path of the last block")
        n = len(p_list)
        if n == 0:
            return True
        if n > max_n:
            return False
        rb = rt._rb.get(rbkey)
        if rb is None or "scratch" not in rb:
            return False
        if rt.parked(st):
            rt.flush(st)

        from tools import fn_seq_kernels as SK
        L = int(st.length)
        moved = any(p_list[j] != j for j in range(n))
        sb = _get_stage(id(st))
        sb["ev"].synchronize()

        h64_np = sb["h64"].numpy()
        h64_np[:n] = p_list
        h64_np[max_n:max_n + n] = [L + r for r in p_list]
        h64_np[2 * max_n:2 * max_n + n] = L + np.arange(n, dtype=np.int64)
        h64_np[3 * max_n] = 0

        b0 = L // 4
        b1 = (L + n) // 4
        nb = b1 - b0
        h32_np = sb["h32"].numpy()
        h32_np[0] = n
        if nb > 0 and qsa_ops:
            delta = int(getattr(st, "delta", 0))
            blks = np.arange(b0, b1, dtype=np.int32)
            h32_np[1:1 + nb * 4] = (blks[:, None] * 4 + np.arange(4, dtype=np.int32)[None, :]).reshape(-1)
            h32_np[1 + sb["max_nb"] * 4:1 + sb["max_nb"] * 4 + nb] = np.maximum(0, blks * 4 + delta)
            h64_np[3 * max_n + 1:3 * max_n + 1 + nb] = blks.astype(np.int64)

        sb["d64"].copy_(sb["h64"], non_blocking=True)
        sb["d32"].copy_(sb["h32"], non_blocking=True)

        idx_d = sb["d64"][:n]
        src_d = sb["d64"][max_n:max_n + n]
        dst_d = sb["d64"][2 * max_n:2 * max_n + n]
        zero_d = sb["d64"][3 * max_n:3 * max_n + 1]
        n_i32_d = sb["d32"][:1].view(1, 1)

        sc = rb["scratch"]
        rows = []
        c3 = ([0, 1, 2] + [3 + r for r in p_list])[-3:]
        for op in gdn_ops:
            rows.append(SK.rows_entry(sc[op.rec["y"]], st[op.park[0]], idx_d, n))
            rows.append(SK.rows_entry(sc[op.rec["g"]], st[op.park[1]], idx_d, n))
            rows.append(SK.rows_entry(sc[op.rec["beta"]], st[op.park[2]], idx_d, n))
            rows.append(SK.rows_entry(n_i32_d, st[op.park[3]].view(1, 1), zero_d, 1))
            rows.append(SK.window_entry(st[op.conv], sc[op.rec["x"]], c3))
        for op in ple_ops:
            w_p = op.slen
            c_ple = (list(range(w_p)) + [w_p + r for r in p_list])[-w_p:]
            rows.append(SK.window_entry(st[op._conv_key], sc[op._gvn_key], c_ple))
        if moved:
            for op in qsa_ops:
                kc, vc, ikc = st[op.k_key], st[op.v_key], st[op.ik_key]
                for h_i in range(op.Hk):
                    rows.append(SK.rows_entry(kc[h_i], kc[h_i][L:], src_d, n))
                    rows.append(SK.rows_entry(vc[h_i], vc[h_i][L:], src_d, n))
                rows.append(SK.rows_entry(ikc, ikc[L:], src_d, n))

        nr = len(rows)
        sb["ent_h"].numpy()[:nr] = np.asarray(rows, dtype=np.int64)
        sb["ent_d"][:nr].copy_(sb["ent_h"][:nr], non_blocking=True)
        SK.commit_multi(sb["ent_d"][:nr])

        if moved and tap_ops:
            sink = getattr(st, "taps", None)
            if sink is not None:
                for op in tap_ops:
                    if op.key in sink.rows:
                        buf = sink.rows[op.key]
                        s_t = (src_d % sink.cap) if sink.ring else src_d
                        d_t = (dst_d % sink.cap) if sink.ring else dst_d
                        buf.index_copy_(0, d_t, buf.index_select(0, s_t))

        for op in ple_ops:
            tok_delta = (rb["d"]["tok"].index_select(0, idx_d).long() - op.eos).unsqueeze(0)
            ctx_st = st[op._ctx_key]
            ctx_st.copy_(torch.cat((ctx_st, tok_delta), dim=-1)[..., -op.clen:])

        if nb > 0 and qsa_ops:
            slots_d = sb["d32"][1:1 + nb * 4].view(nb, 4)
            posb_d = sb["d32"][1 + sb["max_nb"] * 4:1 + sb["max_nb"] * 4 + nb]
            prows_d = sb["d64"][3 * max_n + 1:3 * max_n + 1 + nb]
            pools = [
                SK.qsa_pool_entry(st[op.ik_key], slots_d, posb_d, op.kln, st[op.pool_key], prows_d)
                for op in qsa_ops
            ]
            np_ = len(pools)
            sb["pent_h"].numpy()[:np_] = np.asarray(pools, dtype=np.int64)
            sb["pent_d"][:np_].copy_(sb["pent_h"][:np_], non_blocking=True)
            SK.qsa_pool_multi(sb["pent_d"][:np_], nb, qsa_ops[0].cos, qsa_ops[0].sin, qsa_ops[0].eps)

        sb["ev"].record()
        st.parked = n
        st.length = L + n
        return True

    return fast_commit


def _qwen4_precapture(srv, drafter) -> None:
    """Pre-interleave NVFP4 FlashInfer scales, prewarm SM121a workspaces, and pre-capture class-0 graphs."""
    rt = srv.fn
    if rt.device.type != "cuda" or srv.gc is None:
        return
    try:
        from engine.models.qwen4_moe import kernels as KQ
        from tools.k_sm121_mma import _ensure_fi_swizzled_bank_scales
        if KQ.is_sm12x_cuda(rt.device):
            KQ.prewarm_workspaces(rt.device)
            seen: set[int] = set()
            for site in rt.model.sites:
                bank = getattr(site.op, "bank", None)
                if bank is not None and hasattr(bank, "w13_scale_2") and id(bank) not in seen:
                    seen.add(id(bank))
                    _ensure_fi_swizzled_bank_scales(bank)
    except Exception:  # noqa: BLE001
        pass
    srv.restart()
    srv._ensure(1024)
    rt.prompt(srv.st, [100 + (i % 997) for i in range(1024)], head="last")
    srv.restart()
    srv._ensure(BLOCK_ROWS + 8)
    rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
    for b in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32):
        if b <= BLOCK_ROWS:
            rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
    srv.restart()


def serve(a, ctx):
    out = build.serve(a, ctx, FAMILY)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None)
    loaded = getattr(eng, "loaded", None)
    dr = out.get("drafter")
    if dr is not None and getattr(dr, "head", None) is not None and getattr(dr, "cut", None) is not None:
        dr.head._cut_ref = dr.cut
    if eng is not None and hasattr(eng, "side_slot"):
        orig_side_slot = eng.side_slot

        def _side_slot_with_cut(max_len: int, drafter0=None):
            e2, d2 = orig_side_slot(max_len, drafter0)
            if d2 is not None and getattr(d2, "head", None) is not None and getattr(d2, "cut", None) is not None:
                d2.head._cut_ref = d2.cut
            return e2, d2

        eng.side_slot = _side_slot_with_cut
    if eng is not None and loaded is not None:
        eng.resident_files = loaded.resident_files
    if rt is not None and rt.device.type == "cuda":
        fc = _make_qwen4_fast_commit(rt)
        if fc is not None:
            rt._fast_commit_fn = fc
    if rt is not None and rt.device.type == "cuda" and FAMILY.graphs():
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet
        rt._joint_graphs = True
        rt._joint_gc = rt.joint_graphs = GraphCache(GraphSet(), warmups=0, max_graphs=64)
        rt._joint_gc.add_on_drop(reset_multi_pools)
        rt._joint_prefill = True
        rt._short_prompt_graphs = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "shares": {2: 8, 3: 8, 4: 8, 5: 6, 6: 5, 7: 4, 8: 4},
        }
        rt._precapture_fn = _qwen4_precapture
    return out
