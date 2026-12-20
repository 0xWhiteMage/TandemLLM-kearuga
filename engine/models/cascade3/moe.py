"""Cascade-3 MoE routing, padded-tail-safe ReLU^2 expert banks, and 2-rounding residual seam.

Exact numerical contracts:
  - FP32 router selection: `scores = sigmoid(logits_fp32)`, `sel = scores + e_score_correction_bias_fp32`,
    deterministic `topk(k)` with lower-index tie-break, `weights = (scores.gather / (sum + 1e-20)) * 2.5`.
  - Routed experts (BF16 & EXL3-SC): `BF16(ReLU^2(BF16(x @ up.T)))` -> explicit logical tail zeroing
    `a[:, logical_intermediate:] = 0` AFTER `up` inverse WHT128 + `svh` + BF16 + `ReLU^2` and BEFORE
    `down.suh` + WHT128 -> `BF16(a @ dn.T)` -> FP32 combine.
  - EXL3-SC `Relu2Bank.from_slabs` ALWAYS sets `activation="relu2", clamp_scale=None, out_f32=False`
    (never the `from_slabs` defaults `clamped_relu2`/`clamp_scale=16.0`/`out_f32=True`), zeroes
    `dn_suh[:, logical_intermediate:]` at load time as defense in depth, and audits `up_svh` tail.
  - Exact 2-rounding MoE residual seam (`add2`):
    `moe_sum = BF16(BF16(d_routed) + BF16(d_shared))`, `h_next = BF16(BF16(h) + moe_sum)`,
    then `rmsnorm(h_next, next_norm, eps)`.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register

_LOG = logging.getLogger(__name__)


# ------------------------------------------------------------------ Exact Residual Seam (2-rounding MoE)
def rmsnorm_cascade3(h: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Plain uncentered FP32 RMSNorm (`w * h * rsqrt(mean(h^2) + eps)`), bitwise row-invariant on CPU and CUDA."""
    if h.is_cuda and h.dtype == torch.bfloat16:
        from engine.models.cascade3.kernels import rmsnorm_cuda

        return rmsnorm_cuda(h, w, eps)
    dt = h.dtype
    wf = w.float()
    if not h.is_cuda and h.shape[0] <= 64 and h.shape[0] > 1:
        rows = []
        for i in range(h.shape[0]):
            hf = h[i : i + 1].float()
            rows.append((wf * (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps))).to(dt))
        return torch.cat(rows, dim=0)
    hf = h.float()
    return (wf * (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps))).to(dt)


def add_rms(h: torch.Tensor, d: torch.Tensor | None, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-addend residual seam: `(BF16(h + d), rmsnorm(h_next, w, eps))`."""
    if h.is_cuda and h.dtype == torch.bfloat16 and (d is None or d.dtype == torch.bfloat16):
        from engine.models.cascade3.kernels import add_rms_cuda

        return add_rms_cuda(h, d, w, eps)
    if d is not None:
        h = (h.to(torch.bfloat16).float() + d.to(torch.bfloat16).float()).to(torch.bfloat16)
    return h, rmsnorm_cascade3(h, w, eps)


add_rms.__qualname__ = "cascade3.add_rms"


def add2(
    h: torch.Tensor,
    d_routed: torch.Tensor,
    d_shared: torch.Tensor,
    next_norm: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2-rounding MoE residual seam: `moe_sum = BF16(d_routed + d_shared)`, `h_next = BF16(h + moe_sum)`."""
    if (
        h.is_cuda
        and h.dtype == torch.bfloat16
        and d_routed.dtype == torch.bfloat16
        and d_shared.dtype == torch.bfloat16
    ):
        from engine.models.cascade3.kernels import add2_rms_cuda

        return add2_rms_cuda(h, d_routed, d_shared, next_norm, eps)
    moe_sum = (d_routed.to(torch.bfloat16).float() + d_shared.to(torch.bfloat16).float()).to(torch.bfloat16)
    h_next = (h.to(torch.bfloat16).float() + moe_sum.float()).to(torch.bfloat16)
    return h_next, rmsnorm_cascade3(h_next, next_norm, eps)


add2.__qualname__ = "cascade3.add2"


# ------------------------------------------------------------------ Exact FP32 Router Selection
def route_select_cascade3(
    logits: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    *,
    scale: float = 2.5,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sigmoid + bias-only selection + deterministic lower-index tie-break + renorm * scale."""
    M = int(logits.shape[0])
    if M == 0:
        return (
            logits.new_empty((0, k), dtype=torch.int32),
            logits.new_empty((0, k), dtype=torch.float32),
        )
    if logits.is_cuda and 1 <= int(k) <= 32:
        from engine.models.cascade3.kernels import router_topk_renorm_cuda

        return router_topk_renorm_cuda(logits, bias, k, scale=scale, eps=eps, apply_sigmoid=True)
    bf = bias.float()
    if not logits.is_cuda and M > 1 and M <= 64:
        # Per-row on CPU guarantees exact bitwise row-invariance across M=1..64.
        id_rows, wt_rows = [], []
        for i in range(M):
            scores = torch.sigmoid(logits[i : i + 1].float())
            sel = scores + bf
            ids_i = torch.sort(sel, dim=-1, descending=True, stable=True).indices[:, :k]
            w_i = torch.gather(scores, 1, ids_i)
            w_i = (w_i / (w_i.sum(dim=-1, keepdim=True) + eps)) * scale
            id_rows.append(ids_i.to(torch.int32))
            wt_rows.append(w_i.to(torch.float32))
        return torch.cat(id_rows, dim=0).contiguous(), torch.cat(wt_rows, dim=0).contiguous()

    scores = torch.sigmoid(logits.float())
    sel = scores + bf
    ids = torch.sort(sel, dim=-1, descending=True, stable=True).indices[:, :k].contiguous()
    w = torch.gather(scores, 1, ids)
    w = (w / (w.sum(dim=-1, keepdim=True) + eps)) * scale
    return ids.to(torch.int32), w.to(torch.float32)


def make_router_select(bias: torch.Tensor, k: int, scale: float = 2.5, eps: float = 1e-20):
    bf = bias.float().contiguous()

    def select(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return route_select_cascade3(logits, bf, k, scale=scale, eps=eps)

    select.__qualname__ = f"cascade3.route_select.{k}"
    return select


# ------------------------------------------------------------------ Padded-Tail-Safe Expert Banks
class Cascade3PlainRelu2Bank:
    """Plain BF16 routed ReLU^2 expert bank with exact logical-tail zeroing `[logical_intermediate:]`."""

    def __init__(self, up_w: torch.Tensor, dn_w: torch.Tensor, *, logical_intermediate: int | None = None):
        if up_w.ndim != 3 or dn_w.ndim != 3:
            raise ValueError(f"Expected 3D expert weights, got up={tuple(up_w.shape)}, dn={tuple(dn_w.shape)}")
        E, I_pad, H = up_w.shape
        E2, H2, I_pad2 = dn_w.shape
        if (E, I_pad, H) != (E2, I_pad2, H2):
            raise ValueError(f"Mismatched expert shapes up={tuple(up_w.shape)} vs dn={tuple(dn_w.shape)}")
        self.up_w = up_w.contiguous()
        self.dn_w = dn_w.contiguous()
        self.E = int(E)
        self.I = int(I_pad)
        self.H = int(H)
        self.logical_intermediate = int(I_pad if logical_intermediate is None else logical_intermediate)
        if not (0 < self.logical_intermediate <= self.I):
            raise ValueError(f"logical_intermediate {self.logical_intermediate} out of range for I={self.I}")

    @property
    def nbytes(self) -> int:
        return int(self.up_w.numel() * self.up_w.element_size() + self.dn_w.numel() * self.dn_w.element_size())

    def moe_relu2(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Strictly row-invariant `(M, S) -> [M*S, H] fp32` matching `BF16(ReLU^2(BF16(x @ up.T))) @ dn.T`."""
        M, S = ids.shape
        P = M * S
        if P == 0:
            return x.new_empty((0, self.H), dtype=torch.float32)
        dt = x.dtype
        yd = torch.zeros((P, self.H), dtype=torch.float32, device=x.device)
        flat = ids.reshape(-1).detach().cpu().tolist()
        has_pad = self.logical_intermediate < self.I
        for p, e in enumerate(flat):
            if e < 0 or e >= self.E:
                continue
            xm = x[p // S : p // S + 1].float()
            u = F.linear(xm, self.up_w[e].float()).to(dt)
            a = F.relu(u.float()).square().to(dt)
            if has_pad:
                a[:, self.logical_intermediate :].zero_()
                yd[p] = F.linear(a[:, : self.logical_intermediate].float(), self.dn_w[e, :, : self.logical_intermediate].float()).to(dt).float().squeeze(0)
            else:
                yd[p] = F.linear(a.float(), self.dn_w[e].float()).to(dt).float().squeeze(0)
        return yd

    def moe_relu2_chunk(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Grouped chunk execution with identical logical-tail zeroing before `down`."""
        T, S = ids.shape
        P = T * S
        if P == 0:
            return x.new_empty((0, self.H), dtype=torch.float32)
        dt = x.dtype
        yd = torch.zeros((P, self.H), dtype=torch.float32, device=x.device)
        flat = ids.reshape(-1).long()
        safe = torch.where((flat >= 0) & (flat < self.E), flat, torch.full_like(flat, self.E))
        order = torch.argsort(safe, stable=True)
        counts = torch.bincount(safe, minlength=self.E + 1).tolist()
        has_pad = self.logical_intermediate < self.I
        o = 0
        for ex in range(self.E):
            cnt = counts[ex]
            if not cnt:
                continue
            pairs = order[o : o + cnt]
            o += cnt
            xe = x.index_select(0, pairs // S)
            u = F.linear(xe, self.up_w[ex].to(dt))
            a = F.relu(u.float()).square().to(dt)
            if has_pad:
                a[:, self.logical_intermediate :].zero_()
                yd[pairs] = F.linear(a[:, : self.logical_intermediate], self.dn_w[ex, :, : self.logical_intermediate].to(dt)).float()
            else:
                yd[pairs] = F.linear(a, self.dn_w[ex].to(dt)).float()
        return yd


class Cascade3Exl3Relu2Bank:
    """EXL3-SC routed ReLU^2 expert bank wrapping `Relu2Bank` with mandatory padded-tail zeroing.

    Always instantiates `Relu2Bank.from_slabs(..., activation="relu2", clamp_scale=None, out_f32=False, gr=gr)`
    and guarantees zero bleed from padded channels `[logical_intermediate : I_padded)` across the
    128-point Hadamard boundary into `down_proj` on both CPU and CUDA.
    """

    def __init__(self, bank, *, logical_intermediate: int):
        self.bank = bank
        self.E = int(bank.E)
        self.I = int(bank.I)
        self.X = int(bank.X)
        self.logical_intermediate = int(logical_intermediate)
        if not (0 < self.logical_intermediate <= self.I):
            raise ValueError(f"logical_intermediate {self.logical_intermediate} out of range for padded I={self.I}")
        if bank.activation != "relu2" or bank.clamp_scale is not None or bank.out_f32 is not False:
            raise ValueError(
                f"Cascade3Exl3Relu2Bank requires activation='relu2', clamp_scale=None, out_f32=False; "
                f"got ({bank.activation!r}, {bank.clamp_scale!r}, {bank.out_f32!r})"
            )

    @classmethod
    def from_slabs(
        cls,
        up_tr: torch.Tensor,
        up_suh: torch.Tensor,
        up_svh: torch.Tensor,
        dn_tr: torch.Tensor,
        dn_suh: torch.Tensor,
        dn_svh: torch.Tensor,
        *,
        logical_intermediate: int,
        gr: int = 4,
        layer: int | None = None,
    ) -> "Cascade3Exl3Relu2Bank":
        from tools.exl3_relu2 import Relu2Bank

        I_pad = int(up_tr.shape[2]) * 16
        if logical_intermediate < I_pad:
            # Audit up_svh padded tail and warn if non-zero / non-finite.
            tail_svh = up_svh[:, logical_intermediate:]
            if bool((tail_svh != 0).any().item()) or bool((~torch.isfinite(tail_svh)).any().item()):
                _LOG.warning(
                    "[cascade3] layer %s EXL3 up_svh[:, %d:%d] has non-zero/non-finite padded tail; "
                    "runtime tail zeroing + dn_suh zeroing active",
                    layer, logical_intermediate, I_pad,
                )
            # Defense in depth: zero dn_suh padded tail on a clean copy/buffer before handing to Relu2Bank.
            dn_suh = dn_suh.clone()
            dn_suh[:, logical_intermediate:].zero_()

        bank = Relu2Bank.from_slabs(
            up_tr,
            up_suh,
            up_svh,
            dn_tr,
            dn_suh,
            dn_svh,
            activation="relu2",
            clamp_scale=None,
            out_f32=False,
            gr=int(gr),
        )
        return cls(bank, logical_intermediate=logical_intermediate)

    @property
    def nbytes(self) -> int:
        return int(self.bank.nbytes)

    def _has_pad(self) -> bool:
        return self.logical_intermediate < self.I

    def moe_relu2(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Row-invariant EXL3 ReLU^2 routed experts with explicit tail zeroing AFTER ReLU^2 and BEFORE down."""
        M, S = ids.shape
        P = M * S
        if P == 0:
            return x.new_empty((0, self.X), dtype=torch.float32)

        if not self._has_pad():
            return self.bank.moe_relu2(x, ids)

        if not x.is_cuda:
            from tools import exl3_linear as X

            flat = ids.reshape(-1).to(torch.int32).tolist()
            yd = torch.zeros((P, self.X), dtype=torch.float32, device=x.device)
            for p, e in enumerate(flat):
                if e < 0 or e >= self.E:
                    continue
                up, down = self.bank.expert(e)
                u = X.reference_matmul(x[p // S : p // S + 1], up)
                a = F.relu(u.float()).square().to(torch.bfloat16)
                # Explicit logical tail zeroing AFTER up inverse WHT128 + svh + BF16 + ReLU^2 and BEFORE down.suh + WHT128.
                a[:, self.logical_intermediate :].zero_()
                yd[p] = X.reference_matmul(a, down)[0].float()
            return yd

        # CUDA row-invariant path: split up -> zero padded tail [logical:I] -> down.
        from tools import exl3_relu2 as ER
        from tools import fn_kernels as FK

        flat = ids.reshape(-1).to(torch.int32).contiguous()
        tr, kb, su, sv, kbmax = self.bank._pointers()
        if x.stride(1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        a = torch.empty((P, self.I), dtype=torch.bfloat16, device=x.device)
        yd = torch.empty((P, self.X), dtype=torch.float32, device=x.device)
        mod = ER._module()
        active_gr = int(self.bank.gr)
        if M > 1 and ER.GROUP:
            g = torch.empty((P, 2 + FK.MOE_GR), dtype=torch.int32, device=x.device)
            ng = torch.empty((1,), dtype=torch.int32, device=x.device)
            if self.E <= 2048:
                mod.nh_relu2_groups_fast(flat, g, ng, self.E, active_gr, yd)
            else:
                mod.nh_relu2_groups(flat, FK.expert_order(flat), g, ng, self.E, active_gr, yd)
            mod.nh_relu2_up_group(x, g, ng, S, tr, kb, su, sv, a, kbmax, 0.0, active_gr)
            a[:, self.logical_intermediate :].zero_()
            mod.nh_relu2_down_group(a, g, ng, tr, kb, su, sv, yd, kbmax, False, active_gr)
            return yd
        mod.nh_relu2_up(x, flat, tr, kb, su, sv, a, kbmax, 0.0)
        a[:, self.logical_intermediate :].zero_()
        mod.nh_relu2_down(a, flat, tr, kb, su, sv, yd, kbmax, False)
        return yd

    def moe_relu2_chunk(self, x: torch.Tensor, ids: torch.Tensor, *, rows: int = 64) -> torch.Tensor:
        """Grouped Tensor-Core EXL3 chunk prefill with explicit logical tail zeroing before `down`."""
        T, S = ids.shape
        P = T * S
        if P == 0:
            return x.new_empty((0, self.X), dtype=torch.float32)
        if not self._has_pad():
            return self.bank.moe_relu2_chunk(x, ids, rows=rows)
        from tools import exl3_relu2 as ER
        from tools import gpu as _gpu

        if not x.is_cuda or (ER.CHUNK_CUT > 0 and T <= ER.CHUNK_CUT) or not _gpu.profile(x.device).inline("fn_prefill_kernels"):
            return self.moe_relu2(x, ids)

        from tools import fn_prefill_kernels as PK

        if x.stride(1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        flat = ids.reshape(-1).to(torch.int32).contiguous()
        valid_mask = (flat >= 0) & (flat < self.E)
        valid_pairs = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
        n_valid = int(valid_pairs.numel())
        if n_valid == 0:
            return torch.zeros((P, self.X), dtype=torch.float32, device=x.device)
        all_valid = n_valid == P
        valid_ids = flat if all_valid else flat.index_select(0, valid_pairs)

        pk_mod = PK._module()
        r2_mod = ER._module()
        tr2, kb2, su2, sv2, _ = self.bank._pointers()
        tr3, kb3, su3, sv3, kbmax = self.bank._prefill_pointers()
        g = PK.group_plan(valid_ids, self.E, int(rows))
        R, prow = g["R"], g["prow"]
        orig_pairs = g["order"] if all_valid else valid_pairs.index_select(0, g["order"])
        row = torch.div(orig_pairs, S, rounding_mode="floor").to(torch.int32)

        xh = torch.empty((1, R, self.X), dtype=torch.float16, device=x.device)
        pk_mod.pre_pair_rot(x, row, g["eid"], prow, tr3, kb3, su3, sv3, 0, xh)

        y_up = torch.empty((R, self.I), dtype=torch.bfloat16, device=x.device)
        pk_mod.pre_group_gemm(
            xh, g["cnt"], g["pstart"], g["iend"], tr3, kb3, su3, sv3, 0, self.I, y_up, None,
            g["items"], int(rows) // 16, kbmax,
        )
        del xh

        # Zero padded tail [logical_intermediate : I] before ReLU^2 + down.suh + WHT128 (clears NaN/inf too).
        y_up[:, self.logical_intermediate :].zero_()

        xd = torch.empty((1, R, self.I), dtype=torch.float16, device=x.device)
        r2_mod.nh_pair_act_rot(y_up, g["eid"], prow, tr2, kb2, su2, sv2, xd, 1, 0.0)
        del y_up

        dst = torch.empty((R,), dtype=torch.int32, device=x.device)
        dst.index_copy_(0, prow.long(), orig_pairs.to(torch.int32))
        yd = (
            torch.empty((P, self.X), dtype=torch.float32, device=x.device)
            if all_valid
            else torch.zeros((P, self.X), dtype=torch.float32, device=x.device)
        )
        pk_mod.pre_group_gemm(
            xd, g["cnt"], g["pstart"], g["iend"], tr3, kb3, su3, sv3, 2, self.X, yd, dst,
            g["items"], int(rows) // 16, kbmax,
        )
        return yd.to(torch.bfloat16).float()


def _combine_bf16_cpu(
    yd: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    dtype: torch.dtype,
    E: int = 0,
    sorted_of_pair: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic ascending-expert-ID FP32 combine supporting pair-ordered or sorted_of_pair buffers."""
    T, S = int(ids.shape[0]), int(ids.shape[1])
    X_dim = int(yd.shape[-1])
    if T == 0:
        return yd.new_empty((0, X_dim), dtype=dtype)
    if S == 0:
        return torch.zeros((T, X_dim), dtype=dtype, device=yd.device)
    order = torch.argsort(ids.to(torch.int64), dim=1, stable=True)  # [T, S] ascending expert ID
    acc = torch.zeros((T, X_dim), dtype=torch.float32, device=yd.device)
    yd_f = yd.float()
    wts_f = wts.float()
    t_idx = torch.arange(T, device=yd.device)
    sop = sorted_of_pair.view(T, S) if sorted_of_pair is not None else None
    for rk in range(S):
        s = order[:, rk]
        if sop is not None:
            r = sop[t_idx, s]
            valid = r >= 0
            safe_r = torch.where(valid, r, torch.zeros_like(r)).long()
            row_y = yd_f.index_select(0, safe_r)
        else:
            pair_idx = t_idx * S + s
            e_sel = ids[t_idx, s]
            valid = ((e_sel >= 0) & (e_sel < E)) if E > 0 else torch.ones(T, dtype=torch.bool, device=yd.device)
            row_y = yd_f.index_select(0, pair_idx)
        w_sel = torch.where(
            valid, wts_f[t_idx, s], torch.zeros(T, dtype=torch.float32, device=yd.device)
        ).unsqueeze(-1)
        acc = torch.addcmul(acc, row_y, w_sel)
    return acc.to(dtype)


@register
class Cascade3Experts(Op):
    """Declarative MoE expert-bank op preserving exact padded-tail safety and cut-invariant chunk props."""

    name = "cascade3.experts"

    def __init__(self, bank, *, bf16_pair: bool = False):
        self.bank = bank
        self.bf16_pair = bool(bf16_pair)

    def weights(self) -> dict:
        return {"bank": self.bank}

    def graph_safe(self, device) -> bool:
        """True when row/block expert dispatch on `device` is free of host synchronization."""
        if torch.device(device).type != "cuda":
            return True
        return isinstance(self.bank, Cascade3Exl3Relu2Bank)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        bank = self.bank
        is_cuda = device is not None and torch.device(device).type == "cuda"
        is_exl3 = isinstance(bank, Cascade3Exl3Relu2Bank)
        has_sorted_pair = hasattr(bank, "moe_relu2_chunk_sorted_bf16")
        is_fp8_bank = hasattr(bank, "chunk_props") and (has_sorted_pair or hasattr(bank, "moe_relu2_chunk_bf16"))

        if regime == "chunk":
            if is_exl3 or is_fp8_bank:
                if is_fp8_bank:
                    use_sorted = self.bf16_pair and has_sorted_pair
                    use_bf16_pair = self.bf16_pair and not use_sorted and hasattr(bank, "moe_relu2_chunk_bf16")
                    if use_sorted:
                        def run_chunk(ctx, n, ids):
                            return bank.moe_relu2_chunk_sorted_bf16(n, ids)
                    elif use_bf16_pair:
                        def run_chunk(ctx, n, ids):
                            return bank.moe_relu2_chunk_bf16(n, ids)
                    else:
                        def run_chunk(ctx, n, ids):
                            return bank.moe_relu2_chunk(n, ids)
                    props, lanes = bank.chunk_props(), "once"
                else:
                    from tools import exl3_relu2 as ER

                    cut_inv = (not is_cuda) or (ER.CHUNK_CUT <= 0)
                    if cut_inv:
                        def run_chunk(ctx, n, ids):
                            return bank.moe_relu2_chunk(n, ids)
                        props, lanes = Props(True, "R", False), "once"
                    else:
                        def run_chunk(ctx, n, ids):
                            if len(ctx.parts) == 1:
                                return bank.moe_relu2_chunk(n, ids)
                            return torch.cat([bank.moe_relu2_chunk(n[p.sl], ids[p.sl]) for p in ctx.parts], dim=0)
                        props, lanes = Props(True, "R", False), "each"
            else:
                # Plain BF16 bank executes per-part in multi-chunk passes so each chunk keeps exact
                # single-chunk bits while MoE(join="pair") remains lane-compatible without tuple fan-out.
                def run_chunk(ctx, n, ids):
                    if len(ctx.parts) == 1:
                        return bank.moe_relu2_chunk(n, ids)
                    return torch.cat([bank.moe_relu2_chunk(n[p.sl], ids[p.sl]) for p in ctx.parts], dim=0)
                props, lanes = Props(True, "R", False), "each"
            return [
                Step(
                    self.name,
                    f"{self.name}/chunk",
                    run_chunk,
                    props,
                    lanes=lanes,
                    launches=(f"{type(bank).__name__}.chunk",),
                    scalars={
                        "bank": type(bank).__name__,
                        "E": bank.E,
                        "I": bank.I,
                        "logical_intermediate": bank.logical_intermediate,
                        "bf16_pair": bool(self.bf16_pair and is_fp8_bank),
                        "sorted_pair": bool(self.bf16_pair and is_fp8_bank and has_sorted_pair),
                    },
                )
            ]

        return [
            Step(
                self.name,
                f"{self.name}/{regime}",
                lambda ctx, n, ids: bank.moe_relu2(n, ids),
                Props(True, "R", False),
                launches=(f"{type(bank).__name__}.rows",),
                scalars={
                    "bank": type(bank).__name__,
                    "E": bank.E,
                    "I": bank.I,
                    "logical_intermediate": bank.logical_intermediate,
                },
            )
        ]


@register
class Cascade3Combine(Op):
    """Weighted MoE combine supporting FP32 pair buffers, BF16 pair buffers, and sequential `(yd_sorted, sorted_of_pair)` tuples."""

    name = "cascade3.combine"

    def __init__(self, dtype: torch.dtype = torch.bfloat16, E: int = 0):
        self.dtype = dtype
        self.E = int(E)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        dtype = self.dtype
        E = self.E
        is_chunk = regime == "chunk"

        def run(ctx, yd, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
            sorted_of_pair = None
            if isinstance(yd, tuple):
                yd, sorted_of_pair = yd
            if yd.dtype == torch.bfloat16:
                if yd.is_cuda and dtype == torch.bfloat16:
                    from tools.k_exl3_relu2_fp8 import moe_combine_bf16_to_bf16

                    return moe_combine_bf16_to_bf16(yd, ids, wts, E=E, sorted_of_pair=sorted_of_pair)
                return _combine_bf16_cpu(yd, ids, wts, dtype=dtype, E=E, sorted_of_pair=sorted_of_pair)
            if yd.is_cuda and dtype == torch.bfloat16:
                from tools import fn_kernels as FK

                return FK.moe_combine(yd, ids.to(torch.int32).contiguous(), wts.contiguous())
            from engine.methods.ops.mlp_combine import combine_reference

            return combine_reference(yd, ids, wts, dtype)

        props = Props(True, "R", False) if is_chunk else Props(True, "R", True)
        return [
            Step(
                self.name,
                f"{self.name}/{regime}",
                run,
                props,
                launches=("cascade3.combine",),
                scalars={"dtype": str(dtype), "E": E},
            )
        ]


__all__ = [
    "Cascade3Combine",
    "Cascade3Exl3Relu2Bank",
    "Cascade3Experts",
    "Cascade3PlainRelu2Bank",
    "add2",
    "add_rms",
    "make_router_select",
    "rmsnorm_cascade3",
    "route_select_cascade3",
]
