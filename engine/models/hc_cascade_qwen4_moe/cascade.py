"""CUDA-Graph-safe, bitwise row-invariant HC-Cascade v4.0 modules and ops for `hc_cascade_qwen4_moe`.

Implements exact mathematical parity with HC-Cascade v4.0:
  1. `HCCascadeRouterRefiner` (`L12..39`): reads the 4-stream `mlp_hyper_connection.hc_norm(h)` state
     `[M, 8192]` captured right before Qwen4 collapses to `2048`, computes bounded FP32 residual
     router logits `max_delta * tanh(up(silu(down(hc_state.float()))) / max_delta)`, combines with
     frozen `mlp.gate` logits using exact BF16-round parity on active rows (`phase_mask > 0`) and
     bitwise preservation via `torch.where` on inactive rows (`phase_mask == 0`).
  2. `HCCascadeHop2` (`L12..27`): runs immediately after Hop-1 MoE HC injection (`h_post1`),
     computes per-stream unweighted FP32 RMSNorm (`eps=1e-6`), uncertainty gate `u_t`, Hop-2 query
     `q_hop2`, pure-FP32 Hop-2 routing (no BF16 round before softmax) reusing frozen `mlp.gate.weight`,
     routed-only second top-k expert pass (no shared expert, zero extra MoE workspace VRAM), and
     orthogonal lane injection strictly into `target_lanes = (2, 3)` with bitwise preservation on
     inactive rows (`phase_mask == 0`).
  3. `HCCascadeMoEOp(Qwen4MoEOp)` and `HCCascadeMixerHC(Qwen4MixerHC)`: declarative op and residual
     seam integrating phase-mask staging, `hc_norm` handoff, and Hop-2 execution cleanly inside bound
     `Step`s (zero ops outside bound steps, zero `.item()` calls inside CUDA graphs).
"""

from __future__ import annotations

import math
import threading
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from engine.methods.formats.mxfp8 import MXFP8MoEBank
from engine.methods.formats.nvfp4 import NVFP4MoEBank
from engine.methods.ops.base import Props, Step, check_regime, composite
from engine.methods.passes import stage as ST
from engine.models.qwen4_moe import describe as Q4D
from engine.models.qwen4_moe.describe import BLOCK_ROWS, Qwen4MixerHC, Qwen4MoEOp, _FP8PCWeight

_R = Props(True, "R", True)
_G = Props(False, "G", False)

ROW_INVARIANT_MAX_M = BLOCK_ROWS
_CHUNK_SLAB = 512

try:
    import triton as _triton
    import triton.language as _tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False


# ------------------------------------------------------------------ Ref-counted FP32 no-TF32 guard (chunk prefill)
class _Fp32NoTF32:
    """Thread-safe ref-counted guard disabling TF32 for FP32 cuBLAS matmuls on CUDA."""

    _lk = threading.Lock()
    _inside = 0
    _saved_prec: str | None = None

    def __enter__(self):
        cls = type(self)
        with cls._lk:
            if cls._inside == 0:
                prec = torch.get_float32_matmul_precision()
                if prec != "highest":
                    torch.set_float32_matmul_precision("highest")
                cls._saved_prec = prec
            cls._inside += 1
        return self

    def __exit__(self, *exc):
        cls = type(self)
        with cls._lk:
            cls._inside -= 1
            if cls._inside == 0:
                prec = cls._saved_prec
                cls._saved_prec = None
                if prec is not None and prec != "highest":
                    torch.set_float32_matmul_precision(prec)
        return False


# ------------------------------------------------------------------ Pure-FP32 Row-Invariant Triton Kernels
if _HAVE_TRITON:

    @_triton.jit
    def _row_invariant_fp32_mm_kernel(
        X, W_T, Y,
        M, K, N,
        s_xm, s_xk, s_wk, s_wn, s_ym, s_yn,
        BLOCK_N: _tl.constexpr, BLOCK_K: _tl.constexpr,
    ):
        """Pure-FP32 per-row matmul `Y[m, n] = sum_k X[m, k] * W_T[k, n]` with fixed K-reduction order."""
        pid_m = _tl.program_id(0)
        pid_n = _tl.program_id(1)
        rn = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
        mn = rn < N
        acc = _tl.zeros((BLOCK_N,), dtype=_tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + _tl.arange(0, BLOCK_K)
            mk = rk < K
            x_vec = _tl.load(X + pid_m * s_xm + rk * s_xk, mask=mk, other=0.0).to(_tl.float32)
            w_blk = _tl.load(
                W_T + rk[:, None] * s_wk + rn[None, :] * s_wn,
                mask=mk[:, None] & mn[None, :],
                other=0.0,
            ).to(_tl.float32)
            acc += _tl.sum(x_vec[:, None] * w_blk, axis=0)
        _tl.store(Y + pid_m * s_ym + rn * s_yn, acc, mask=mn)

    @_triton.jit
    def _row_invariant_unweighted_rmsnorm_fp32_kernel(
        X, Y,
        D, s_xr, s_yr, eps,
        BLOCK_D: _tl.constexpr,
    ):
        """1-program-per-row FP32 unweighted RMSNorm `x * rsqrt(mean(x^2) + eps)` -> FP32."""
        pid_r = _tl.program_id(0)
        sq_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < D
            xv = _tl.load(X + pid_r * s_xr + offs, mask=mask, other=0.0).to(_tl.float32)
            sq_vec += xv * xv
        inv_rms = _tl.rsqrt(_tl.sum(sq_vec, axis=0) / D + eps)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < D
            xv = _tl.load(X + pid_r * s_xr + offs, mask=mask, other=0.0).to(_tl.float32)
            _tl.store(Y + pid_r * s_yr + offs, xv * inv_rms, mask=mask)

    @_triton.jit
    def _row_invariant_softmax_topk_fp32_kernel(
        LG, IDS, WTS,
        E, s_lm, s_im, s_wm,
        K_TOP: _tl.constexpr,
        NORM_TOPK: _tl.constexpr,
        ROUND_W_BF16: _tl.constexpr,
        BLOCK_E: _tl.constexpr,
    ):
        """1-program-per-row pure-FP32 softmax + top-k with deterministic smallest-index tie-breaking."""
        m = _tl.program_id(0)
        oe = _tl.arange(0, BLOCK_E)
        me = oe < E
        x = _tl.load(LG + m * s_lm + oe, mask=me, other=-float("inf")).to(_tl.float32)
        mx = _tl.max(x, axis=0)
        ex = _tl.where(me, _tl.exp(x - mx), 0.0)
        probs = ex / _tl.sum(ex, axis=0)
        work = _tl.where(me, probs, -1.0)
        tot = 0.0
        for s in _tl.static_range(K_TOP):
            bv = _tl.max(work, axis=0)
            bi = _tl.min(_tl.where(work == bv, oe, BLOCK_E), axis=0)
            _tl.store(IDS + m * s_im + s, bi.to(_tl.int32))
            _tl.store(WTS + m * s_wm + s, bv)
            tot += bv
            work = _tl.where(oe == bi, -1.0, work)
        inv_tot = 1.0 / tot if NORM_TOPK else 1.0
        for s in _tl.static_range(K_TOP):
            w = _tl.load(WTS + m * s_wm + s)
            if NORM_TOPK:
                w = w * inv_tot
            if ROUND_W_BF16:
                w = w.to(_tl.bfloat16).to(_tl.float32)
            _tl.store(WTS + m * s_wm + s, w)


def _row_invariant_elem(fn, x: torch.Tensor, *, chunk: bool = False) -> torch.Tensor:
    """Elementwise op immune to CPU SIMD cross-row alignment drift on unaligned widths (passthrough on CUDA)."""
    if x.is_cuda or x.ndim < 2 or x.shape[0] <= 1 or (chunk and x.shape[0] > ROW_INVARIANT_MAX_M):
        return fn(x)
    return torch.cat([fn(x[i:i + 1]) for i in range(int(x.shape[0]))], dim=0)


def _row_invariant_fp32_mm(x_2d: torch.Tensor, w_t: torch.Tensor, *, chunk: bool = False) -> torch.Tensor:
    """Strictly row-invariant pure-FP32 matmul `x_2d [M, K] @ w_t [K, N]`."""
    M, K = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(w_t.shape[1])
    if M == 0:
        return torch.empty((0, N), dtype=torch.float32, device=x_2d.device)
    if x_2d.is_cuda:
        if _HAVE_TRITON and (not chunk or M <= ROW_INVARIANT_MAX_M):
            xc = x_2d.contiguous()
            wc = w_t.contiguous()
            y = torch.empty((M, N), dtype=torch.float32, device=xc.device)
            bn = 16 if N <= 256 else 64
            bk = 64 if N <= 256 else 32
            grid = (M, (N + bn - 1) // bn)
            _row_invariant_fp32_mm_kernel[grid](
                xc, wc, y, M, K, N,
                xc.stride(0), xc.stride(1), wc.stride(0), wc.stride(1), y.stride(0), y.stride(1),
                BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
            )
            return y
        xf = x_2d.float()
        wf = w_t.float()
        with _Fp32NoTF32():
            if not chunk and M <= ROW_INVARIANT_MAX_M and M > 1:
                return torch.cat([torch.mm(xf[i:i + 1], wf) for i in range(M)], dim=0)
            return torch.mm(xf, wf)
    xf = x_2d.float()
    wf = w_t.float()
    if M == 1 or (chunk and M > ROW_INVARIANT_MAX_M):
        return torch.mm(xf, wf)
    return torch.cat([torch.mm(xf[i:i + 1], wf) for i in range(M)], dim=0)


def _row_invariant_unweighted_rmsnorm_fp32(
    x: torch.Tensor, eps: float = 1e-6, *, chunk: bool = False
) -> torch.Tensor:
    """Row-invariant unweighted FP32 RMSNorm `x * rsqrt(mean(x^2) + eps)` along the last axis."""
    orig_shape = x.shape
    D = int(orig_shape[-1])
    n_rows = int(x.numel()) // D if D > 0 else 0
    if n_rows == 0:
        return torch.empty(orig_shape, dtype=torch.float32, device=x.device)
    if x.is_cuda and _HAVE_TRITON:
        x2 = x.contiguous().view(n_rows, D)
        y2 = torch.empty((n_rows, D), dtype=torch.float32, device=x.device)
        _row_invariant_unweighted_rmsnorm_fp32_kernel[(n_rows,)](
            x2, y2, D, x2.stride(0), y2.stride(0), float(eps),
            BLOCK_D=1024, num_warps=4,
        )
        return y2.view(orig_shape)
    x2 = x.reshape(n_rows, D)
    if n_rows == 1 or (chunk and n_rows > ROW_INVARIANT_MAX_M * 4):
        xf = x2.float()
        y2 = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        return y2.view(orig_shape)
    rows = []
    for i in range(n_rows):
        xf = x2[i:i + 1].float()
        rows.append(xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps))
    return torch.cat(rows, dim=0).view(orig_shape)


def _row_invariant_softmax_topk_fp32(
    logits_f32: torch.Tensor,
    k: int,
    *,
    norm_topk: bool = True,
    round_w_dtype: torch.dtype | None = None,
    chunk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-invariant pure-FP32 softmax + top-k + optional renormalize + optional weight rounding."""
    M, E = int(logits_f32.shape[0]), int(logits_f32.shape[1])
    eff_k = min(int(k), E)
    if M == 0:
        return (
            torch.empty((0, eff_k), dtype=torch.int32, device=logits_f32.device),
            torch.empty((0, eff_k), dtype=torch.float32, device=logits_f32.device),
        )
    if (
        logits_f32.is_cuda
        and _HAVE_TRITON
        and (not chunk or M <= ROW_INVARIANT_MAX_M)
        and E <= 512
        and eff_k <= 16
        and round_w_dtype in (None, torch.float32, torch.bfloat16)
    ):
        lc = logits_f32.float().contiguous()
        ids = torch.empty((M, eff_k), dtype=torch.int32, device=lc.device)
        wts = torch.empty((M, eff_k), dtype=torch.float32, device=lc.device)
        blk_e = max(16, 1 << (E - 1).bit_length())
        _row_invariant_softmax_topk_fp32_kernel[(M,)](
            lc, ids, wts, E, lc.stride(0), ids.stride(0), wts.stride(0),
            K_TOP=eff_k,
            NORM_TOPK=bool(norm_topk),
            ROUND_W_BF16=(round_w_dtype == torch.bfloat16),
            BLOCK_E=blk_e,
            num_warps=4,
        )
        return ids, wts

    def _one(lg_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = F.softmax(lg_in.float(), dim=-1)
        # Match the Triton kernel's smallest-index tie break; torch.topk does not guarantee it on CPU.
        wv, iv = torch.sort(probs, dim=-1, descending=True, stable=True)
        wv, iv = wv[..., :eff_k], iv[..., :eff_k]
        if norm_topk:
            wv = wv / wv.sum(dim=-1, keepdim=True)
        if round_w_dtype is not None and round_w_dtype != torch.float32:
            wv = wv.to(round_w_dtype).float()
        return iv.to(torch.int32), wv.float()

    if M == 1 or (chunk and M > ROW_INVARIANT_MAX_M):
        return _one(logits_f32)
    ids_list, wts_list = [], []
    for i in range(M):
        iv, wv = _one(logits_f32[i:i + 1])
        ids_list.append(iv)
        wts_list.append(wv)
    return torch.cat(ids_list, dim=0), torch.cat(wts_list, dim=0)


# ------------------------------------------------------------------ Phase Mask Staging & Gather
def compute_phase_mask_np(
    tokens: Sequence[int],
    parents: Sequence[int],
    *,
    in_think: bool,
    end_id: int | None = None,
    end_text: Sequence[int] = (),
    phase_gated: bool = True,
) -> np.ndarray:
    """Compute per-row `int32` phase mask (`1` = active cascade, `0` = stock) in DFS pre-order.

    Matches `cascade_v4.py` generation phase rules bit-for-bit across `</think>` transitions:
      - When `not phase_gated`: all rows are `1` (`uniform_cascade`).
      - When `not in_think`: all rows are `0` (prompt, answer phase, non-thinking).
      - When `in_think`: row `0` is `0` if it is a close token else `1`; child row `r` (parent `p`)
        is `0` if `mask[p] == 0` or row `r` closes thinking (`token == end_id` or path suffix
        matches `end_text`), else `1`.
    """
    M = len(tokens)
    if M == 0:
        return np.zeros((0,), dtype=np.int32)
    if not phase_gated:
        return np.ones((M,), dtype=np.int32)
    if not in_think:
        return np.zeros((M,), dtype=np.int32)

    end_seq = tuple(int(x) for x in (end_text or ()))
    end_len = len(end_seq)
    eid = None if end_id is None else int(end_id)

    def _closes_at(r: int) -> bool:
        t = int(tokens[r])
        if eid is not None and t == eid:
            return True
        if end_len > 0 and t == end_seq[-1]:
            cur = r
            for j in range(end_len - 1, -1, -1):
                if cur < 0 or int(tokens[cur]) != end_seq[j]:
                    return False
                cur = int(parents[cur])
            return True
        return False

    mask = np.zeros((M,), dtype=np.int32)
    for r in range(M):
        p = int(parents[r])
        if p < 0:
            mask[r] = 0 if _closes_at(r) else 1
        elif mask[p] == 0 or _closes_at(r):
            mask[r] = 0
        else:
            mask[r] = 1
    return mask


class PhaseStageContext:
    """Shared staging context connecting `Runtime.stage` (state metadata) with `Column('phase_mask')`."""

    __slots__ = ("phase_gated", "staging_state", "last_any_active")

    def __init__(self, phase_gated: bool = True):
        self.phase_gated = bool(phase_gated)
        self.staging_state = None
        self.last_any_active: bool = True

    def fill_phase_mask(self, w: ST.Walk) -> np.ndarray:
        st = self.staging_state
        if st is None:
            # Standalone `Runtime` / `self_check` without explicit `set_reasoning_phase`:
            # default to active cascade so `self_check` validates full cascade row-invariance.
            in_think = True
            end_id = None
            end_text: tuple[int, ...] = ()
        else:
            in_think = bool(getattr(st, "_hc_phase_in_think", True))
            end_id = getattr(st, "_hc_think_end_id", None)
            end_text = getattr(st, "_hc_think_end_text", ()) or ()
        mask = compute_phase_mask_np(
            w.tokens,
            w.parents,
            in_think=in_think,
            end_id=end_id,
            end_text=end_text,
            phase_gated=self.phase_gated,
        )
        self.last_any_active = bool(mask.any())
        return mask


def _gather_phase_mask(ctx, M: int) -> torch.Tensor | None:
    """Return `[M]` int32 phase mask tensor for `row`/`block` calls, or `None` when not staged."""
    if ctx.regime == "chunk":
        return None
    parts = ctx.parts
    if len(parts) == 1:
        pm = parts[0].d.get("phase_mask")
        return pm[:M] if pm is not None else None
    pms = [p.d.get("phase_mask") for p in parts]
    if any(x is None for x in pms):
        return None
    return torch.cat([x[:p.M] for x, p in zip(pms, parts)], dim=0)


# ------------------------------------------------------------------ Module 1: 4-Stream HC Router Refiner
class HCCascadeRouterRefiner(nn.Module):
    """FP32 low-rank 4-stream HC router refiner (`8192 -> 16 -> 256`) matching `FourStreamHCRouterRefine`."""

    def __init__(
        self,
        stream_dim: int,
        num_experts: int,
        rank: int = 16,
        max_logit_delta: float = 2.0,
    ) -> None:
        super().__init__()
        self.stream_dim = int(stream_dim)
        self.num_experts = int(num_experts)
        self.rank = min(int(rank), self.stream_dim)
        self.max_logit_delta = float(max_logit_delta)

        self.register_buffer("down_t", torch.zeros(self.stream_dim, self.rank, dtype=torch.float32))
        self.register_buffer("up_t", torch.zeros(self.rank, self.num_experts, dtype=torch.float32))

    def zero_identity_(self) -> None:
        self.down_t.zero_()
        self.up_t.zero_()

    def load_from_tensors(self, tensors: Dict[str, torch.Tensor], layer_id: int, dev: torch.device) -> None:
        pfx = f"router_refiners.{int(layer_id)}."
        dw = tensors[pfx + "down_proj.weight"].float()
        uw = tensors[pfx + "up_proj.weight"].float()
        if tuple(dw.shape) != (self.rank, self.stream_dim):
            raise ValueError(f"{pfx}down_proj.weight shape {tuple(dw.shape)} != {(self.rank, self.stream_dim)}")
        if tuple(uw.shape) != (self.num_experts, self.rank):
            raise ValueError(f"{pfx}up_proj.weight shape {tuple(uw.shape)} != {(self.num_experts, self.rank)}")
        self.down_t = dw.t().contiguous().to(device=dev, dtype=torch.float32)
        self.up_t = uw.t().contiguous().to(device=dev, dtype=torch.float32)

    def forward(self, hc_state: torch.Tensor, *, chunk: bool = False) -> torch.Tensor:
        x2 = hc_state.reshape(-1, self.stream_dim)
        M = int(x2.shape[0])
        if M == 0:
            return torch.empty((0, self.num_experts), dtype=torch.float32, device=x2.device)
        if chunk and M > _CHUNK_SLAB:
            outs = []
            for s0 in range(0, M, _CHUNK_SLAB):
                xs = x2[s0:min(s0 + _CHUNK_SLAB, M)]
                mid = F.silu(_row_invariant_fp32_mm(xs, self.down_t, chunk=True))
                d = _row_invariant_fp32_mm(mid, self.up_t, chunk=True)
                if self.max_logit_delta > 0.0:
                    d = self.max_logit_delta * torch.tanh(d / self.max_logit_delta)
                outs.append(d)
            return torch.cat(outs, dim=0)
        mid = _row_invariant_elem(F.silu, _row_invariant_fp32_mm(x2, self.down_t, chunk=chunk), chunk=chunk)
        delta = _row_invariant_fp32_mm(mid, self.up_t, chunk=chunk)
        if self.max_logit_delta > 0.0:
            delta = self.max_logit_delta * _row_invariant_elem(torch.tanh, delta / self.max_logit_delta, chunk=chunk)
        return delta


# ------------------------------------------------------------------ Module 2: Stateless Two-Hop MoE Cascade
class HCCascadeHop2(nn.Module):
    """FP32 stateless Hop-2 MoE cascade matching `StatelessTwoHopMoECascade` (`L12..27`)."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        *,
        norm_topk_prob: bool = True,
        query_rank: int = 64,
        router_rank: int = 16,
        out_rank: int = 32,
        u_gate_bias: float = -2.5,
        gate_init: float = 0.55,
        max_logit_delta: float = 2.0,
        target_lanes: tuple[int, ...] = (2, 3),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.query_rank = min(int(query_rank), self.stream_dim)
        self.router_rank = min(int(router_rank), self.hidden_size)
        self.out_rank = min(int(out_rank), self.hidden_size)
        self.u_gate_bias = float(u_gate_bias)
        self.gate_init = float(gate_init)
        self.max_logit_delta = float(max_logit_delta)
        self.target_lanes = tuple(int(l) for l in target_lanes)
        if not self.target_lanes or any(l < 0 or l >= self.hc_count for l in self.target_lanes):
            raise ValueError(f"invalid target_lanes={self.target_lanes} for hc_count={self.hc_count}")
        self.num_target_lanes = len(self.target_lanes)
        self.eps = float(eps)

        self.register_buffer("u_gate_w_col", torch.zeros(self.stream_dim, 1, dtype=torch.float32))
        self.register_buffer("u_gate_b", torch.full((1,), self.u_gate_bias, dtype=torch.float32))
        self.register_buffer("query_down_t", torch.zeros(self.stream_dim, self.query_rank, dtype=torch.float32))
        self.register_buffer("query_up_t", torch.zeros(self.query_rank, self.hidden_size, dtype=torch.float32))
        self.register_buffer("router_delta_down_t", torch.zeros(self.hidden_size, self.router_rank, dtype=torch.float32))
        self.register_buffer("router_delta_up_t", torch.zeros(self.router_rank, self.num_experts, dtype=torch.float32))
        self.register_buffer(
            "g_hop2_tanh",
            torch.full((self.num_target_lanes, self.hidden_size), math.tanh(self.gate_init), dtype=torch.float32),
        )
        self.register_buffer("out_down_t", torch.zeros(self.hidden_size, self.out_rank, dtype=torch.float32))
        self.register_buffer(
            "out_up_t",
            torch.zeros(self.out_rank, self.num_target_lanes * self.hidden_size, dtype=torch.float32),
        )

    def zero_identity_(self) -> None:
        self.u_gate_w_col.zero_()
        self.u_gate_b.fill_(self.u_gate_bias)
        self.query_down_t.zero_()
        self.query_up_t.zero_()
        self.router_delta_down_t.zero_()
        self.router_delta_up_t.zero_()
        self.g_hop2_tanh.fill_(math.tanh(self.gate_init))
        self.out_down_t.zero_()
        self.out_up_t.zero_()

    def load_from_tensors(self, tensors: Dict[str, torch.Tensor], layer_id: int, dev: torch.device) -> None:
        pfx = f"hop2_cascades.{int(layer_id)}."
        ugw = tensors[pfx + "u_gate_w"].float().reshape(-1)
        ugb = tensors[pfx + "u_gate_b"].float().reshape(-1)
        qd = tensors[pfx + "query_down"].float()
        qu = tensors[pfx + "query_up"].float()
        rd = tensors[pfx + "router_delta_down"].float()
        ru = tensors[pfx + "router_delta_up"].float()
        gh = tensors[pfx + "g_hop2"].float()
        od = tensors[pfx + "out_down"].float()
        ou = tensors[pfx + "out_up"].float()

        checks = (
            ("u_gate_w", tuple(ugw.shape), (self.stream_dim,)),
            ("u_gate_b", tuple(ugb.shape), (1,)),
            ("query_down", tuple(qd.shape), (self.query_rank, self.stream_dim)),
            ("query_up", tuple(qu.shape), (self.hidden_size, self.query_rank)),
            ("router_delta_down", tuple(rd.shape), (self.router_rank, self.hidden_size)),
            ("router_delta_up", tuple(ru.shape), (self.num_experts, self.router_rank)),
            ("g_hop2", tuple(gh.shape), (self.num_target_lanes, self.hidden_size)),
            ("out_down", tuple(od.shape), (self.out_rank, self.hidden_size)),
            ("out_up", tuple(ou.shape), (self.num_target_lanes * self.hidden_size, self.out_rank)),
        )
        for name, got, want in checks:
            if got != want:
                raise ValueError(f"{pfx}{name} shape {got} != {want}")

        self.u_gate_w_col = ugw.reshape(self.stream_dim, 1).contiguous().to(device=dev, dtype=torch.float32)
        self.u_gate_b = ugb.contiguous().to(device=dev, dtype=torch.float32)
        self.query_down_t = qd.t().contiguous().to(device=dev, dtype=torch.float32)
        self.query_up_t = qu.t().contiguous().to(device=dev, dtype=torch.float32)
        self.router_delta_down_t = rd.t().contiguous().to(device=dev, dtype=torch.float32)
        self.router_delta_up_t = ru.t().contiguous().to(device=dev, dtype=torch.float32)
        self.g_hop2_tanh = torch.tanh(gh).contiguous().to(device=dev, dtype=torch.float32)
        self.out_down_t = od.t().contiguous().to(device=dev, dtype=torch.float32)
        self.out_up_t = ou.t().contiguous().to(device=dev, dtype=torch.float32)

    def _run_routed_only(
        self,
        q_hop2: torch.Tensor,
        ids: torch.Tensor,
        wts: torch.Tensor,
        bank,
        moe_op: Qwen4MoEOp,
        *,
        chunk: bool,
        sm12x: bool,
    ) -> torch.Tensor:
        M, H = int(q_hop2.shape[0]), int(q_hop2.shape[1])
        cuda = q_hop2.is_cuda
        is_nv4 = isinstance(bank, NVFP4MoEBank)
        is_mx8 = isinstance(bank, MXFP8MoEBank)
        if cuda and is_nv4 and q_hop2.dtype == torch.bfloat16 and sm12x:
            if chunk and M > BLOCK_ROWS:
                from tools.k_sm121_mma import nvfp4_moe_sm121_prefill
                return nvfp4_moe_sm121_prefill(q_hop2.contiguous(), ids, wts, bank, gate_cap=0.0, up_cap=0.0)
            I_ex = int(bank.w13.shape[1]) // 2
            if getattr(bank, "interleaved", False) and I_ex == 512 and int(ids.shape[1]) == 8:
                from engine.models.qwen4_moe import kernels as KQ
                KQ.clear_last_x(q_hop2.device)
                if H == 2048 and M <= 64:
                    _, nv4 = KQ.quant_2048_fp8_nv4(q_hop2, want_fp8=False, want_nv4=True)
                else:
                    from tools.k_sm121_mma import quant_nvfp4_rows_cuda
                    nv4 = quant_nvfp4_rows_cuda(q_hop2.contiguous())
                return KQ.qwen4_nvfp4_moe_decode(
                    nv4[0], nv4[1], nv4[2], ids, wts, bank, shared_out=None, shg=None
                )
            from tools.k_nvfp4_moe import _decode_ws
            from tools.k_sm121_mma import nvfp4_moe_sm121_decode
            ws = _decode_ws(q_hop2.device, bank.E, M * int(ids.shape[1]), I_ex, H)
            return nvfp4_moe_sm121_decode(
                q_hop2.contiguous(), ids, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                gate_cap=0.0, up_cap=0.0,
            )
        if cuda and is_mx8 and q_hop2.dtype == torch.bfloat16 and sm12x:
            if chunk and M > BLOCK_ROWS:
                from tools.k_sm121_mma import mxfp8_moe_sm121_prefill
                return mxfp8_moe_sm121_prefill(q_hop2.contiguous(), ids, wts, bank, gate_cap=0.0, up_cap=0.0)
            from tools.k_nvfp4_moe import _decode_ws
            from tools.k_sm121_mma import mxfp8_moe_sm121_decode
            I_ex = int(bank.w13.shape[1]) // 2
            ws = _decode_ws(q_hop2.device, bank.E, M * int(ids.shape[1]), I_ex, H)
            return mxfp8_moe_sm121_decode(
                q_hop2.contiguous(), ids, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                gate_cap=0.0, up_cap=0.0,
            )
        if cuda and chunk and M > BLOCK_ROWS and not is_nv4 and not is_mx8:
            return moe_op._run_plain_chunk(q_hop2, ids, wts)
        return moe_op._run_routed_cpu(q_hop2, ids, wts)

    def _forward_slice(
        self,
        h_post1: torch.Tensor,
        base_gate_w: torch.Tensor,
        bank,
        moe_op: Qwen4MoEOp,
        *,
        phase_mask: torch.Tensor | None,
        chunk: bool,
        sm12x: bool,
    ) -> torch.Tensor:
        orig_dtype = h_post1.dtype
        M = int(h_post1.shape[0])
        if M == 0:
            return h_post1
        h4 = h_post1.reshape(M, self.hc_count, self.hidden_size)
        h_unit4 = _row_invariant_unweighted_rmsnorm_fp32(h4, eps=self.eps, chunk=chunk)
        h_unit_flat = h_unit4.reshape(M, self.stream_dim)

        # 1. Per-token uncertainty gate u_t
        u_logit = _row_invariant_fp32_mm(h_unit_flat, self.u_gate_w_col, chunk=chunk) + self.u_gate_b
        u_raw = _row_invariant_elem(torch.sigmoid, u_logit, chunk=chunk)  # [M, 1] fp32
        if phase_mask is not None:
            pm_f = phase_mask.to(device=u_raw.device, dtype=torch.float32).unsqueeze(-1)
            u_t = u_raw * pm_f
        else:
            u_t = u_raw

        # 2. Hop-2 query: mean normalized stream + 8192 -> 64 -> 2048 adapter
        if self.hc_count == 4:
            q_base = (h_unit4[:, 0] + h_unit4[:, 1] + h_unit4[:, 2] + h_unit4[:, 3]) * 0.25
        else:
            q_base = h_unit4.mean(dim=-2)
        q_mid = _row_invariant_elem(F.silu, _row_invariant_fp32_mm(h_unit_flat, self.query_down_t, chunk=chunk), chunk=chunk)
        q_delta = _row_invariant_fp32_mm(q_mid, self.query_up_t, chunk=chunk)
        q_hop2 = (q_base + q_delta).to(orig_dtype)

        # 3. Hop-2 routing (pure FP32 softmax, NO BF16 round before softmax!)
        gw = base_gate_w if torch.is_tensor(base_gate_w) else base_gate_w.dequant(orig_dtype)
        q_in = q_hop2 if q_hop2.dtype == gw.dtype else q_hop2.to(gw.dtype)
        if q_in.is_cuda:
            if not chunk or M <= 64:
                if sm12x and q_in.dtype == torch.bfloat16 and gw.dtype == torch.bfloat16:
                    from engine.models.qwen4_moe import kernels as KQ
                    base_logits = KQ.bf16_gemv_rows(q_in, gw, f32=False).float()
                else:
                    base_logits = Q4D.dev_rows(q_in, gw, f32=False).float()
            else:
                base_logits = F.linear(q_in, gw).float()
        else:
            base_logits = Q4D.host_rows(q_in, gw, f32=False).float()

        r_mid = _row_invariant_elem(F.silu, _row_invariant_fp32_mm(q_hop2, self.router_delta_down_t, chunk=chunk), chunk=chunk)
        r_delta = _row_invariant_fp32_mm(r_mid, self.router_delta_up_t, chunk=chunk)
        if self.max_logit_delta > 0.0:
            r_delta = self.max_logit_delta * _row_invariant_elem(torch.tanh, r_delta / self.max_logit_delta, chunk=chunk)

        ids, wts = _row_invariant_softmax_topk_fp32(
            base_logits + r_delta,
            self.top_k,
            norm_topk=self.norm_topk_prob,
            round_w_dtype=orig_dtype,
            chunk=chunk,
        )

        # 4. Hop-2 routed experts ONLY (no shared expert)
        exp_out = self._run_routed_only(q_hop2, ids, wts, bank, moe_op, chunk=chunk, sm12x=sm12x)

        # 5. Orthogonal injection strictly into target_lanes (lanes 2, 3), bitwise-preserving inactive rows
        exp_unit = _row_invariant_unweighted_rmsnorm_fp32(exp_out, eps=self.eps, chunk=chunk)
        proj = _row_invariant_elem(F.silu, _row_invariant_fp32_mm(exp_unit, self.out_down_t, chunk=chunk), chunk=chunk)
        lane_delta = _row_invariant_fp32_mm(proj, self.out_up_t, chunk=chunk).reshape(
            M, self.num_target_lanes, self.hidden_size
        )
        scaled = (u_t.unsqueeze(-1) * self.g_hop2_tanh.unsqueeze(0) * lane_delta).to(orig_dtype)

        active_2d = (phase_mask.to(device=h4.device) > 0).unsqueeze(-1) if phase_mask is not None else None
        out_h4 = h4.clone()
        for i, lane_idx in enumerate(self.target_lanes):
            orig_lane = out_h4[:, lane_idx, :]
            upd_lane = orig_lane + scaled[:, i, :]
            if active_2d is not None:
                out_h4[:, lane_idx, :] = torch.where(active_2d, upd_lane, orig_lane)
            else:
                out_h4[:, lane_idx, :] = upd_lane
        return out_h4.reshape(M, self.stream_dim)

    def forward(
        self,
        h_post1: torch.Tensor,
        base_gate_w: torch.Tensor,
        bank,
        moe_op: Qwen4MoEOp,
        *,
        phase_mask: torch.Tensor | None = None,
        chunk: bool = False,
        sm12x: bool = False,
    ) -> torch.Tensor:
        M = int(h_post1.shape[0])
        if M == 0:
            return h_post1
        if chunk and M > _CHUNK_SLAB:
            outs = []
            for s0 in range(0, M, _CHUNK_SLAB):
                s1 = min(s0 + _CHUNK_SLAB, M)
                pm_s = phase_mask[s0:s1] if phase_mask is not None else None
                outs.append(
                    self._forward_slice(
                        h_post1[s0:s1], base_gate_w, bank, moe_op,
                        phase_mask=pm_s, chunk=True, sm12x=sm12x,
                    )
                )
            return torch.cat(outs, dim=0)
        return self._forward_slice(
            h_post1, base_gate_w, bank, moe_op,
            phase_mask=phase_mask, chunk=chunk, sm12x=sm12x,
        )


# ------------------------------------------------------------------ HC-Cascade MoE Op (L12..39)
class HCCascadeMoEOp(Qwen4MoEOp):
    """Qwen4 MoE extended with 4-stream HC router logit refinement (`FourStreamHCRouterRefine`)."""

    name = "hc_cascade.moe"

    def __init__(
        self,
        *args,
        refiner: HCCascadeRouterRefiner | None,
        phase_ctx: PhaseStageContext,
        phase_gated: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.refiner = refiner
        self.phase_ctx = phase_ctx
        self.phase_gated = bool(phase_gated)

    def columns(self) -> tuple[str, ...]:
        return ("phase_mask",)

    def column(self, name: str):
        if name == "phase_mask":
            return ST.Column("phase_mask", ST.INT32, 1, self.phase_ctx.fill_phase_mask, rows_only=True)
        return None

    def weights(self) -> dict:
        out = super().weights()
        if self.refiner is not None:
            out["hc_router.down_t"] = self.refiner.down_t
            out["hc_router.up_t"] = self.refiner.up_t
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        chunk = (regime == "chunk")
        if self.refiner is None or (chunk and self.phase_gated):
            # In phase-gated mode (or when no router refiner is attached), run unmodified stock MoE.
            return super().bind(regime, device, rows)

        rt_s = self.router.bind(regime, device, rows)[0]
        sgu_s = self.shared_gu.bind(regime, device, rows)[0]
        sd_s = self.shared_down.bind(regime, device, rows)[0]
        sg_s = self.shared_gate.bind(regime, device, rows)[0]
        bank = self.bank
        refiner = self.refiner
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
                KQ.get_nv4_ws(dev_t, max(64, BLOCK_ROWS), H_ex)
                KQ.get_fp8_ws(dev_t, max(64, BLOCK_ROWS), H_ex, slot=0)
                _get_nvfp4_dec_ws(dev_t, BLOCK_ROWS, BLOCK_ROWS * int(self.k), bank.E, H_ex, I_ex)
            else:
                _get_mxfp8_dec_ws(dev_t, BLOCK_ROWS, BLOCK_ROWS * int(self.k), bank.E, H_ex, I_ex)

        use_fast_nv4 = (
            sm12x and is_nv4 and router_shg_w is not None and sgu_fp8 is not None and sd_fp8 is not None
            and self.k == 8 and getattr(bank, "interleaved", False)
        )

        def run(ctx, x: torch.Tensor) -> torch.Tensor:
            M, H = int(x.shape[0]), int(x.shape[1])
            hc_state = getattr(ctx, "_hc_norm_state", None)
            ctx._hc_norm_state = None
            pm = _gather_phase_mask(ctx, M)

            if use_fast_nv4 and x.dtype == torch.bfloat16:
                from engine.models.qwen4_moe import kernels as KQ
                xc = x.contiguous()
                ext = KQ._load_ext()
                if M <= 64:
                    lg, ids, wts, shg = KQ.get_route_ws(xc.device, M, self.E)
                    ext.qwen4_bf16_gemv_rows_cuda(xc, router_shg_w, lg, True)
                    if hc_state is not None:
                        delta = refiner(hc_state, chunk=False)
                        base_e = lg[:, :self.E].to(torch.bfloat16).float()
                        refined_e = (base_e + delta).to(torch.bfloat16).float()
                        if pm is not None:
                            active = (pm.to(device=lg.device) > 0).unsqueeze(-1)
                            lg_e = torch.where(active, refined_e, lg[:, :self.E])
                        else:
                            lg_e = refined_e
                        lg[:, :self.E].copy_(lg_e)
                    ext.qwen4_softmax_topk8_shgate_cuda(lg, ids, wts, shg, int(self.E), bool(self.norm_topk))
                else:
                    lg = F.linear(xc, router_shg_w)
                    if hc_state is not None:
                        delta = refiner(hc_state, chunk=True)
                        refined_e = (lg[:, :self.E].float() + delta).to(xc.dtype)
                        if pm is not None:
                            active = (pm.to(device=lg.device) > 0).unsqueeze(-1)
                            lg_e = torch.where(active, refined_e, lg[:, :self.E])
                        else:
                            lg_e = refined_e
                        lg = torch.cat((lg_e, lg[:, self.E:]), dim=-1).contiguous()
                    ids = torch.empty((M, 8), dtype=torch.int32, device=xc.device)
                    wts = torch.empty((M, 8), dtype=torch.float32, device=xc.device)
                    shg = torch.empty((M,), dtype=torch.float32, device=xc.device)
                    ext.qwen4_softmax_topk8_shgate_cuda(lg, ids, wts, shg, int(self.E), bool(self.norm_topk))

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
            if hc_state is not None:
                delta = refiner(hc_state, chunk=(chunk and M > BLOCK_ROWS))
                refined = (logits.float() + delta).to(logits.dtype)
                if pm is not None:
                    active = (pm.to(device=logits.device) > 0).unsqueeze(-1)
                    logits = torch.where(active, refined, logits)
                else:
                    logits = refined
            ids, wts = _row_invariant_softmax_topk_fp32(
                logits.float(),
                self.k,
                norm_topk=self.norm_topk,
                round_w_dtype=logits.dtype,
                chunk=(chunk and M > BLOCK_ROWS),
            )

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
            scalars={
                "layer": self.layer,
                "E": self.E,
                "k": self.k,
                "bank": type(bank).__name__,
                "hc_cascade_router": True,
                "router_rank": refiner.rank,
                "max_delta": refiner.max_logit_delta,
                "phase_gated": self.phase_gated,
            },
        )]


# ------------------------------------------------------------------ HC-Cascade 4-Stream Residual Seam
class HCCascadeMixerHC(Qwen4MixerHC):
    """4-stream HC residual seam capturing `hc_norm` for router refinement and running Hop-2 after MLP close."""

    name = "hc_cascade.mixer_hc"

    def __init__(
        self,
        hidden: int,
        streams: int,
        eps: float,
        dtype: torch.dtype = torch.bfloat16,
        fused_mix: bool = False,
        phase_gated: bool = True,
    ):
        super().__init__(hidden, streams, eps, dtype=dtype, fused_mix=fused_mix)
        self.phase_gated = bool(phase_gated)

    def open_step(
        self,
        regime: str,
        device=None,
        norm=None,
        down=None,
        up=None,
        prequant_fp8: bool = False,
        prequant_nv4: bool = False,
        capture_hc_norm: bool = False,
    ) -> Step:
        if not capture_hc_norm or (regime == "chunk" and self.phase_gated):
            return super().open_step(
                regime, device, norm=norm, down=down, up=up,
                prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4,
            )
        start = self.start(regime, device, norm)
        mix = self.open(
            regime, device, down, up,
            prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4,
        )

        def run(ctx, s):
            h, n = s
            if n is None:
                n = start(ctx, h)
            ctx._hc_norm_state = n
            x, di = mix(ctx, n)
            return x, di, (h, n)

        return Step(
            self.name,
            f"{self.name}.site_cap/{regime}",
            run,
            _R,
            subs=(start, mix),
            launches=start.launches + mix.launches,
            scalars=self._sc(capture_hc_norm=True),
        )

    def close_step(
        self,
        regime: str,
        device=None,
        rank: int = 0,
        next_norm=None,
        hop2: HCCascadeHop2 | None = None,
        hop2_gate_w=None,
        hop2_bank=None,
        hop2_moe_op: Qwen4MoEOp | None = None,
        hop2_layer: int = -1,
    ) -> Step:
        chunk = (regime == "chunk")
        if hop2 is None or (chunk and self.phase_gated):
            return super().close_step(regime, device, rank=rank, next_norm=next_norm)

        # Hop-2 mutates lanes (2, 3) of `h_post1`, so `next_norm` is deferred to the next site's `open_step`.
        c = self.close(regime, device, rank=rank, next_norm=None)
        dev_t = torch.device(device) if device is not None else None
        sm12x = False
        if dev_t is not None and dev_t.type == "cuda":
            from engine.models.qwen4_moe import kernels as KQ
            sm12x = KQ.is_sm12x_cuda(dev_t)
            if isinstance(hop2_bank, NVFP4MoEBank) and sm12x:
                I_ex = int(hop2_bank.w13.shape[1]) // 2
                H_ex = int(hop2_bank.w2.shape[1])
                KQ.get_nv4_ws(dev_t, max(64, BLOCK_ROWS), H_ex)
                KQ.get_moe_dec_ws(dev_t, max(64, BLOCK_ROWS), int(hop2.top_k), hop2_bank.E, H_ex, I_ex)

        def run(ctx, s, y, di):
            h_post1, _ = c(ctx, s[0], y, di)
            pm = _gather_phase_mask(ctx, int(h_post1.shape[0]))
            h_out = hop2(
                h_post1,
                hop2_gate_w,
                hop2_bank,
                hop2_moe_op,
                phase_mask=pm,
                chunk=chunk,
                sm12x=sm12x,
            )
            return h_out, None

        return Step(
            self.name,
            f"{self.name}.close_hop2/{regime}",
            run,
            _R if not chunk else _G,
            launches=c.launches + ("hc_cascade_hop2",),
            scalars=self._sc(
                rank=int(rank),
                hop2_layer=int(hop2_layer),
                target_lanes=hop2.target_lanes,
                phase_gated=self.phase_gated,
            ),
            subs=(c,),
        )
