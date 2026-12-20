"""`mix.mamba2`: generic Mamba-2 selective state-space mixer op.

Pipeline (exact order):
  1. `in_proj`: linear `[M, hidden] -> [M, >= in_proj_dim]` (once across all lanes).
     Slices strictly by explicit logical offsets (never negative indexing, safe under padded EXL3 widths):
       - `z      = proj[:, :I]`
       - `xbc    = proj[:, I : I + conv_dim]`
       - `dt_raw = proj[:, I + conv_dim : I + conv_dim + H]`
  2. Per lane:
     - Causal depthwise conv1d (`conv_kernel` taps) + bias in FP32 -> SiLU -> cast to `dtype` (BF16).
     - Split `xbc_act` into `x [M, H, D]`, `B [M, G, N]`, `C [M, G, N]`.
     - `dt = softplus(dt_raw.float() + dt_bias.float())`, clamped only when `dt_limit` is finite/positive.
     - `A = -exp(a_log.float())` (`[H]`).
     - Row/block regime: exact FP32 selective recurrence walked along tree DFS control `m2_ctl (load, save)`
       sharing layer-agnostic scratch `m2.tiles.{H}.{D}.{N}` (`[SLOTS, H, D, N] fp32`), saving commit records
       `m2.rec.{xbc, y, dt}.{layer}` when `write=False` or advancing state in place when `write=True`.
     - Chunk regime: FP32 chunked SSD (or exact sequential when `exact_chunk=True`) with FP32 boundary states,
       zero `repeat_interleave` materialization, explicit `dt = 0.0` masking after softplus on partial tails,
       and `ctx.snap(part, (S_name, conv_name), st)` notification for windowed prefill.
     - `y = (y_ssm + d_skip * x).to(dtype)` (rounded to `dtype` before gated norm).
  3. `NormGated(norm_weight, eps, sigmoid=False, norm_before_gate=False, group_size=I // G)` (once across lanes).
  4. `out_proj`: linear `[M, I] -> [M, hidden]` (once across all lanes).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from engine.methods.ops.base import ROWS, SLOTS, Op, Props, Section, StateDecl, Step, check_regime, composite
from engine.methods.ops.norm_gated import NormGated
from engine.methods.ops.registry import register


class _M2Src:
    """Window source column for Mamba-2 causal depthwise conv1d over a block walk."""

    def __init__(self, S: int):
        self.S = int(S)
        self.__qualname__ = f"m2_window_src.{S}"

    def __call__(self, w) -> np.ndarray:
        from engine.methods.passes import stage

        if w.chain:
            return stage.chain_window(w.M, self.S)
        out = np.empty((w.M, self.S), dtype=np.int32)
        for m, pa in enumerate(w.paths):
            for j, d in enumerate(range(self.S, 0, -1)):
                out[m, j] = pa[-1 - d] if d < len(pa) else -1 - (self.S - (d - (len(pa) - 1)))
        return out


def _m2_ctl(w) -> np.ndarray:
    """Tree DFS `(load, save)` state-tile schedule: -2=entry S, -1=previous row, >=0=saved scratch slot."""
    M = w.M
    out = np.empty((M, 2), dtype=np.int32)
    if w.chain:
        out[:, 0] = -1
        if M > 0:
            out[0, 0] = -2
        out[:, 1] = -1
        return out
    need = [False] * M
    for i in range(1, M):
        p = w.parents[i]
        if p >= 0 and p != i - 1:
            need[p] = True
    slot_of: dict[int, int] = {}
    nxt = 0
    for i in range(M):
        if need[i]:
            slot_of[i] = nxt
            nxt += 1
    for i, p in enumerate(w.parents):
        if i == 0 or p < 0:
            out[i, 0] = -2
        elif p == i - 1:
            out[i, 0] = -1
        else:
            out[i, 0] = slot_of[p]
        out[i, 1] = slot_of.get(i, -1)
    return out


_m2_ctl.__qualname__ = "m2_tree_ctl"


def _compute_dt(dt_raw: torch.Tensor, dt_bias: torch.Tensor, dt_min: float, dt_max: float) -> torch.Tensor:
    """FP32 softplus(dt_raw + dt_bias), clamped strictly to `(dt_min, dt_max)` only when bounded."""
    dt = F.softplus(dt_raw.float() + dt_bias)
    has_lo = dt_min > 0.0
    has_hi = not math.isinf(dt_max)
    if has_lo and has_hi:
        return dt.clamp(min=dt_min, max=dt_max)
    if has_lo:
        return dt.clamp(min=dt_min)
    if has_hi:
        return dt.clamp(max=dt_max)
    return dt


def ssd_chunked(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    S0: torch.Tensor,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable FP32 chunked SSD recurrence without `repeat_interleave` materialization.

    Args:
        x: `[T, H, D]` FP32 post-conv input.
        dt: `[T, H]` FP32 post-softplus step sizes.
        A: `[H]` FP32 negative decay rates (`-exp(a_log)`).
        B: `[T, G, N]` FP32 input projections.
        C: `[T, G, N]` FP32 output projections.
        S0: `[H, D, N]` FP32 initial state.
        chunk_size: chunk length `Q` (default 128).

    Returns:
        `(y [T, H, D] fp32 without D-skip, S_final [H, D, N] fp32)`.
        Partial tail positions past `T` are padded with explicit `dt = 0.0` (after softplus),
        yielding exact zero decay (`exp(0) = 1`) and zero input (`0 * x = 0`).
    """
    T, H, D = x.shape
    G, N = B.shape[1], B.shape[2]
    rep = H // G
    if T == 0:
        return x.new_empty((0, H, D)), S0.clone()

    Q = int(chunk_size)
    pad = (-T) % Q
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        # Explicit dt = 0.0 masking AFTER softplus so padded slots do zero decay and zero write.
        dt = F.pad(dt, (0, 0, 0, pad), value=0.0)
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))

    nc = (T + pad) // Q
    xg = x.view(nc, Q, G, rep, D)
    dtg = dt.view(nc, Q, G, rep)
    Ag = A.view(1, 1, G, rep)
    Bg = B.view(nc, Q, G, N)
    Cg = C.view(nc, Q, G, N)

    a = dtg * Ag                                             # [nc, Q, G, rep] (<= 0)
    acum = torch.cumsum(a, dim=1)                            # [nc, Q, G, rep]

    # Intra-chunk: mask upper triangle to -inf BEFORE exp so exp never produces +inf.
    tri = torch.tril(torch.ones((Q, Q), dtype=torch.bool, device=x.device))
    seg = acum[:, :, None, :, :] - acum[:, None, :, :, :]    # [nc, i, j, G, rep]
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=x.device)
    Lm = torch.exp(torch.where(tri[None, :, :, None, None], seg, neg_inf))  # [nc, i, j, G, rep]

    cb = torch.einsum("cign,cjgn->cgij", Cg, Bg)             # [nc, G, i, j]
    Mx = cb.unsqueeze(2) * Lm.permute(0, 3, 4, 1, 2)         # [nc, G, rep, i, j]
    xdt = xg * dtg.unsqueeze(-1)                             # [nc, Q, G, rep, D]
    y_intra = torch.einsum("cgrij,cjgrd->cigrd", Mx, xdt)    # [nc, Q, G, rep, D]

    # Per-chunk state contribution without repeat_interleave on B.
    decay = torch.exp(acum[:, -1:, :, :] - acum)             # [nc, Q, G, rep]
    xdt_dec = xdt * decay.unsqueeze(-1)                      # [nc, Q, G, rep, D]
    chunk_states = torch.einsum("cjgrd,cjgn->cgrdn", xdt_dec, Bg)  # [nc, G, rep, D, N]

    # Inter-chunk boundary state scan in FP32.
    tot = torch.exp(acum[:, -1, :, :])                       # [nc, G, rep]
    S = S0.view(G, rep, D, N).clone()
    ins = []
    for k in range(nc):
        ins.append(S)
        S = S * tot[k, :, :, None, None] + chunk_states[k]
    Sin = torch.stack(ins, dim=0)                            # [nc, G, rep, D, N]

    # Inter-chunk output without repeat_interleave on C.
    y_inter = torch.einsum("cign,cgrdn->cigrd", Cg, Sin) * torch.exp(acum).unsqueeze(-1)
    y = (y_intra + y_inter).reshape(nc * Q, H, D)[:T]
    return y, S.reshape(H, D, N)


def _ssm_step_single(
    S: torch.Tensor,
    x_r: torch.Tensor,
    B_r: torch.Tensor,
    C_r: torch.Tensor,
    dt_r: torch.Tensor,
    A: torch.Tensor,
    d_skip: torch.Tensor,
    G: int,
    rep: int,
    D: int,
    N: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single FP32 selective SSM step -> `(S_new [H, D, N] fp32, y_r [H*D] out_dtype)`."""
    H = G * rep
    S_g = S.view(G, rep, D, N)
    dA = torch.exp(dt_r * A).view(G, rep, 1, 1)
    dx = (dt_r[:, None] * x_r).view(G, rep, D, 1)
    B_g = B_r.view(G, 1, 1, N)
    S_new_g = S_g * dA + dx * B_g
    C_g = C_r.view(G, 1, 1, N)
    y_ssm = (S_new_g * C_g).sum(dim=-1).view(H, D)
    y_r = (y_ssm + d_skip[:, None] * x_r).to(out_dtype).reshape(H * D)
    return S_new_g.view(H, D, N), y_r


def _conv_rows_ref(
    xbc_raw: torch.Tensor,
    conv_st: torch.Tensor,
    wc: torch.Tensor,
    cb: torch.Tensor,
    csrc: torch.Tensor,
    S_taps: int,
    out_dtype: torch.dtype,
    write: bool,
) -> torch.Tensor:
    """Exact row-invariant causal depthwise conv1d + bias + SiLU -> `out_dtype`."""
    M, conv_dim = xbc_raw.shape
    wcf = wc.float()
    cbf = cb.float()
    csrc_list = csrc.detach().cpu().tolist()
    outs = []
    for r in range(M):
        acc = cbf.clone()
        row_src = csrc_list[r]
        for j in range(S_taps):
            s = int(row_src[j])
            v = xbc_raw[s] if s >= 0 else conv_st[:, -1 - s]
            acc = acc + v.float() * wcf[:, j]
        acc = acc + xbc_raw[r].float() * wcf[:, S_taps]
        outs.append(F.silu(acc).to(out_dtype))
    if write and M > 0:
        if M == 1:
            if S_taps > 1:
                conv_st[:, :-1].copy_(conv_st[:, 1:].clone())
            conv_st[:, -1].copy_(xbc_raw[0])
        else:
            win = torch.cat([conv_st, xbc_raw.transpose(0, 1)], dim=1)
            conv_st.copy_(win[:, -S_taps:])
    return torch.stack(outs, dim=0) if outs else xbc_raw.new_empty((0, conv_dim), dtype=out_dtype)


def _ssm_rows_ref(
    xbc_act: torch.Tensor,
    dt: torch.Tensor,
    S_entry: torch.Tensor,
    tiles: torch.Tensor,
    ctl: torch.Tensor,
    A: torch.Tensor,
    d_skip: torch.Tensor,
    H: int,
    D: int,
    N: int,
    G: int,
    out_dtype: torch.dtype,
    write: bool,
) -> torch.Tensor:
    """Exact row-invariant tree-DFS selective SSM walk over `[M, conv_dim]` -> `[M, H*D]`."""
    M = xbc_act.shape[0]
    I = H * D
    GN = G * N
    rep = H // G
    if M == 0:
        return xbc_act.new_empty((0, I), dtype=out_dtype)
    ctl_list = ctl.detach().cpu().tolist()
    S = S_entry.clone()
    ys = []
    for r in range(M):
        ld, sv = int(ctl_list[r][0]), int(ctl_list[r][1])
        if ld == -2:
            S = S_entry.clone()
        elif ld >= 0:
            S = tiles[ld].clone()
        x_r = xbc_act[r, :I].float().view(H, D)
        B_r = xbc_act[r, I : I + GN].float().view(G, N)
        C_r = xbc_act[r, I + GN : I + 2 * GN].float().view(G, N)
        S, y_r = _ssm_step_single(S, x_r, B_r, C_r, dt[r], A, d_skip, G, rep, D, N, out_dtype)
        if sv >= 0:
            tiles[sv].copy_(S)
        ys.append(y_r)
    if write:
        S_entry.copy_(S)
    return torch.stack(ys, dim=0)


@register
class MixMamba2(Op):
    name = "mix.mamba2"
    stateful = True
    commit_graph = True
    commit_multi_order_independent = True

    def __init__(
        self,
        layer: int,
        in_proj,
        out_proj,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor,
        a_log: torch.Tensor,
        d_skip: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        num_heads: int = 64,
        head_dim: int = 64,
        state_size: int = 128,
        n_groups: int = 8,
        conv_kernel: int = 4,
        dt_limit: tuple[float, float] = (0.0, float("inf")),
        eps: float = 1e-5,
        chunk_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        exact_chunk: bool = False,
        kernels=None,
    ):
        self.layer = int(layer)
        self.in_proj = in_proj
        self.out_proj = out_proj
        self.H = int(num_heads)
        self.D = int(head_dim)
        self.N = int(state_size)
        self.G = int(n_groups)
        self.conv_kernel = int(conv_kernel)
        if self.H % self.G != 0:
            raise ValueError(f"num_heads {self.H} must be divisible by n_groups {self.G}")
        if self.conv_kernel < 2:
            raise ValueError(f"conv_kernel must be >= 2, got {self.conv_kernel}")

        self.I = self.H * self.D
        self.conv_dim = self.I + 2 * self.G * self.N
        self.in_proj_dim = self.I + self.conv_dim + self.H
        self.S_taps = self.conv_kernel - 1
        self.group_size = self.I // self.G
        self.rep = self.H // self.G

        wc = conv_weight.squeeze(1) if conv_weight.ndim == 3 and conv_weight.shape[1] == 1 else conv_weight
        if wc.ndim != 2 or tuple(wc.shape) != (self.conv_dim, self.conv_kernel):
            raise ValueError(f"conv_weight shape {tuple(conv_weight.shape)} does not match ({self.conv_dim}, {self.conv_kernel})")
        self.wc = wc.contiguous()
        self.cb = conv_bias.reshape(self.conv_dim).contiguous()
        self.a_log = a_log.reshape(self.H).contiguous()
        self.d_skip = d_skip.reshape(self.H).contiguous()
        self.dt_bias = dt_bias.reshape(self.H).contiguous()
        self.nw = norm_weight.reshape(self.I).contiguous()

        self.A = (-torch.exp(self.a_log.float())).contiguous()
        self.d_skip_f32 = self.d_skip.float().contiguous()
        self.dt_bias_f32 = self.dt_bias.float().contiguous()

        self.dt_limit = (float(dt_limit[0]), float(dt_limit[1]))
        self.eps = float(eps)
        self.chunk_size = int(chunk_size)
        self.dtype = dtype
        self.exact_chunk = bool(exact_chunk)
        self.kernels = kernels

        gn_rows = getattr(kernels, "gated_norm", None) if kernels is not None else None
        gn_chunk = getattr(kernels, "gated_norm_chunk", gn_rows) if kernels is not None else None
        self.norm = NormGated(
            self.nw,
            self.eps,
            sigmoid=False,
            norm_before_gate=False,
            group_size=self.group_size,
            rows=gn_rows,
            chunk=gn_chunk,
            label=f"m2.{self.layer}",
        )

        li = self.layer
        self.S_name = f"m2.S.{li}"
        self.conv_name = f"m2.conv.{li}"
        self.tiles_name = f"m2.tiles.{self.H}.{self.D}.{self.N}"
        self.rec_x = f"m2.rec.xbc.{li}"
        self.rec_y = f"m2.rec.y.{li}"
        self.rec_dt = f"m2.rec.dt.{li}"
        self.src_col = f"m2_csrc_{self.S_taps}"
        self.ctl_col = "m2_ctl"

    def weights(self) -> dict:
        out = {
            "conv_weight": self.wc,
            "conv_bias": self.cb,
            "a_log": self.a_log,
            "d_skip": self.d_skip,
            "dt_bias": self.dt_bias,
            "norm_weight": self.nw,
        }
        out.update({f"in_proj.{k}": v for k, v in self.in_proj.weights().items()})
        out.update({f"out_proj.{k}": v for k, v in self.out_proj.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        secs = (
            Section(self.S_name, (1, self.H, self.D, self.N), torch.float32),
            Section(self.conv_name, (1, self.conv_dim, self.S_taps), self.dtype),
        )
        scratch = (
            (self.tiles_name, (SLOTS, self.H, self.D, self.N), torch.float32),
            (self.rec_x, (ROWS, self.conv_dim), self.dtype),
            (self.rec_y, (ROWS, self.conv_dim), self.dtype),
            (self.rec_dt, (ROWS, self.H), torch.float32),
        )
        return StateDecl(sections=secs, scratch=scratch)

    def columns(self) -> tuple:
        return (self.src_col, self.ctl_col)

    def column(self, name: str):
        from engine.methods.passes import stage

        if name == self.src_col:
            return stage.Column(name, stage.INT32, self.S_taps, _M2Src(self.S_taps))
        if name == self.ctl_col:
            return stage.Column(name, stage.INT32, 2, _m2_ctl, rows_only=True)
        return None

    def commit_step(self) -> Step:
        """Advance persistent `m2.conv.{li}` and `m2.S.{li}` along `cctx.d['idx'][:cctx.n]` (CUDA-graph safe)."""
        S_name, conv_name = self.S_name, self.conv_name
        rx, ry, rdt = self.rec_x, self.rec_y, self.rec_dt
        H, D, N, G, rep = self.H, self.D, self.N, self.G, self.rep
        I, GN, S_taps = self.I, self.G * self.N, self.S_taps
        A = self.A
        kern = self.kernels
        kern_commit = getattr(kern, "commit_step", None) if kern is not None else None

        def run(cctx):
            n = int(cctx.n)
            if n <= 0:
                return
            st = cctx.state
            sc = cctx.rb["scratch"]
            idx = cctx.d["idx"][:n]
            if kern_commit is not None and st[S_name].is_cuda:
                kern_commit(sc[rx], sc[ry], sc[rdt], idx, st[S_name], st[conv_name], A, n, H, D, N, G, S_taps)
                return

            # Advance causal conv1d ring without host sync.
            conv_st = st[conv_name][0]                               # [conv_dim, S_taps]
            picked_xbc = sc[rx].index_select(0, idx).transpose(0, 1) # [conv_dim, n]
            cat_conv = torch.cat([conv_st, picked_xbc], dim=1)[:, -S_taps:]
            conv_st.copy_(cat_conv)

            # Walk selective SSM state along the accepted path using static loop length `n` (zero host sync).
            S = st[S_name][0]                                        # [H, D, N] fp32
            rec_y = sc[ry]
            rec_dt = sc[rdt]
            for j in range(n):
                ij = idx[j : j + 1]
                xbc_j = rec_y.index_select(0, ij)[0]
                dt_j = rec_dt.index_select(0, ij)[0]
                S_g = S.view(G, rep, D, N)
                dA = torch.exp(dt_j * A).view(G, rep, 1, 1)
                x_j = xbc_j[:I].float().view(H, D)
                dx = (dt_j[:, None] * x_j).view(G, rep, D, 1)
                B_g = xbc_j[I : I + GN].float().view(G, 1, 1, N)
                S = (S_g * dA + dx * B_g).view(H, D, N)
            st[S_name][0].copy_(S)

        return Step(
            self.name,
            f"{self.name}.commit",
            run,
            Props(True, "R", True),
            launches=("m2.commit",),
            stateful=True,
            lanes="each",
            scalars={"layer": self.layer},
        )

    def graph_safe(self, device) -> bool:
        """True when row/block execution on `device` is free of host synchronization."""
        if torch.device(device).type != "cuda":
            return True
        if self.kernels is None:
            return False
        has_row_kern = hasattr(self.kernels, "verify_multi") or hasattr(self.kernels, "rows_step")
        return (
            has_row_kern
            and self.dtype == torch.bfloat16
            and self.N == 128
            and (self.D % 8) == 0
            and 1 <= self.S_taps <= 4
        )

    @classmethod
    def can_commit_layers_multi(cls, ops: list["MixMamba2"], entries: list[tuple]) -> bool:
        """Preflight eligibility check for `commit_layers_multi` without mutating state."""
        if not ops or not entries or len(entries) > 8:
            return False
        kern = ops[0].kernels
        fn = getattr(kern, "commit_layers_multi", None) if kern is not None else None
        if fn is None:
            return False
        if any(op.kernels is not kern for op in ops):
            return False
        can_fn = getattr(kern, "can_commit_layers_multi", None)
        if can_fn is not None:
            return bool(can_fn(ops, entries))
        st0 = entries[0][0]
        if not st0[ops[0].S_name].is_cuda:
            return False
        for _, _, path in entries:
            if len(path) > 32 or any(int(r) < 0 or int(r) >= 256 for r in path):
                return False
        return True

    @classmethod
    def _commit_layers_multi_unchecked(cls, ops: list["MixMamba2"], entries: list[tuple]) -> bool:
        kern = ops[0].kernels
        fn = getattr(kern, "commit_layers_multi_unchecked", None)
        if fn is not None:
            return bool(fn(ops, entries))
        return bool(kern.commit_layers_multi(ops, entries))

    @classmethod
    def commit_layers_multi(cls, ops: list["MixMamba2"], entries: list[tuple]) -> bool:
        """Delegate batched multi-layer multi-lane commit to CUDA kernels if provided, else return False."""
        if not cls.can_commit_layers_multi(ops, entries):
            return False
        return cls._commit_layers_multi_unchecked(ops, entries)

    _commit_layers_multi_default = commit_layers_multi.__func__

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        in_s = self.in_proj.bind(regime, device, rows)[0]
        norm_s = self.norm.bind(regime, device, rows)[0]
        out_s = self.out_proj.bind(regime, device, rows)[0]

        I, CD, H, D, N, G = self.I, self.conv_dim, self.H, self.D, self.N, self.G
        GN, S_taps, Q = G * N, self.S_taps, self.chunk_size
        wc, cb = self.wc, self.cb
        A, d_skip_f32, dt_bias_f32 = self.A, self.d_skip_f32, self.dt_bias_f32
        dt_min, dt_max = self.dt_limit
        dt_type = self.dtype
        S_name, conv_name, tiles_name = self.S_name, self.conv_name, self.tiles_name
        rx, ry, rdt = self.rec_x, self.rec_y, self.rec_dt
        src_col, ctl_col = self.src_col, self.ctl_col
        is_chunk = regime == "chunk"
        exact_chunk = self.exact_chunk
        kern = self.kernels
        kern_verify_multi = getattr(kern, "verify_multi", None) if kern is not None else None
        kern_rows = getattr(kern, "rows_step", None) if kern is not None else None
        kern_prefill_fused = getattr(kern, "prefill_fused", None) if kern is not None else None
        kern_chunk_ssd = getattr(kern, "chunk_ssd", None) if kern is not None else None
        cpu_prefill_fused = bool(getattr(kern, "supports_cpu_prefill_fused", False)) if kern is not None else False

        def core_fn(ctx, proj):
            M_tot = int(proj.shape[0])
            # CRITICAL: explicit logical offsets only (safe even if in_proj has padded columns).
            z_all = proj[:, :I]
            y_all = torch.empty((M_tot, I), dtype=dt_type, device=proj.device)
            parts = ctx.parts

            if (
                not is_chunk
                and kern_verify_multi is not None
                and proj.is_cuda
                and proj.dtype == dt_type
                and len(parts) >= 1
            ):
                ok = kern_verify_multi(
                    proj, y_all, parts,
                    wc=wc, cb=cb, A=A, d_skip=d_skip_f32, dt_bias=dt_bias_f32,
                    dt_limit=(dt_min, dt_max),
                    H=H, D=D, N=N, G=G, S_taps=S_taps,
                    S_name=S_name, conv_name=conv_name, tiles_name=tiles_name,
                    rx=rx, ry=ry, rdt=rdt, src_col=src_col, ctl_col=ctl_col,
                    write=bool(ctx.write),
                )
                if ok:
                    return norm_s(ctx, y_all, z_all)

            for part in parts:
                sl = part.sl
                xp = proj[sl]
                xbc_raw = xp[:, I : I + CD]
                dt_raw = xp[:, I + CD : I + CD + H]
                st = part.state
                m = int(part.M)

                if is_chunk:
                    if (
                        not exact_chunk
                        and kern_prefill_fused is not None
                        and xp.dtype == dt_type
                        and (xp.is_cuda or cpu_prefill_fused)
                    ):
                        y_p = kern_prefill_fused(
                            xp,
                            st[conv_name],
                            st[S_name],
                            wc,
                            cb,
                            A,
                            d_skip_f32,
                            dt_bias_f32,
                            H=H,
                            D=D,
                            N=N,
                            G=G,
                            dt_limit=(dt_min, dt_max),
                            chunk_size=Q,
                        )
                        y_all[sl].copy_(y_p)
                        snap = getattr(ctx, "snap", None)
                        if snap is not None:
                            snap(part, (S_name, conv_name), st)
                        continue

                    conv_st = st[conv_name][0]                                       # [CD, S_taps]
                    win = torch.cat([conv_st, xbc_raw.transpose(0, 1)], dim=1)       # [CD, S_taps + T]
                    conv_out = F.conv1d(
                        win.float().unsqueeze(0),
                        wc.float().unsqueeze(1),
                        cb.float(),
                        groups=CD,
                    )[0].transpose(0, 1)                                             # [T, CD]
                    xbc_act = F.silu(conv_out).to(dt_type)
                    conv_st.copy_(win[:, -S_taps:])

                    dt = _compute_dt(dt_raw, dt_bias_f32, dt_min, dt_max)            # [T, H] fp32
                    x_f32 = xbc_act[:, :I].float().view(m, H, D)
                    B_f32 = xbc_act[:, I : I + GN].float().view(m, G, N)
                    C_f32 = xbc_act[:, I + GN : I + 2 * GN].float().view(m, G, N)

                    if exact_chunk:
                        ctl_chain = torch.empty((m, 2), dtype=torch.int32, device=xbc_act.device)
                        ctl_chain[:, 0] = -1
                        if m > 0:
                            ctl_chain[0, 0] = -2
                        ctl_chain[:, 1] = -1
                        dummy_tile = torch.empty((1, H, D, N), dtype=torch.float32, device=xbc_act.device)
                        y_p = _ssm_rows_ref(
                            xbc_act, dt, st[S_name][0], dummy_tile, ctl_chain,
                            A, d_skip_f32, H, D, N, G, dt_type, write=True,
                        )
                        y_all[sl].copy_(y_p)
                    elif kern_chunk_ssd is not None and xbc_act.is_cuda:
                        y_ssm, S_final = kern_chunk_ssd(
                            x_f32, dt, A, B_f32, C_f32, st[S_name][0], chunk_size=Q
                        )
                        st[S_name][0].copy_(S_final)
                        y_p = (y_ssm + d_skip_f32[None, :, None] * x_f32).reshape(m, I).to(dt_type)
                        y_all[sl].copy_(y_p)
                    else:
                        y_ssm, S_final = ssd_chunked(x_f32, dt, A, B_f32, C_f32, st[S_name][0], chunk_size=Q)
                        st[S_name][0].copy_(S_final)
                        y_p = (y_ssm + d_skip_f32[None, :, None] * x_f32).reshape(m, I).to(dt_type)
                        y_all[sl].copy_(y_p)

                    snap = getattr(ctx, "snap", None)
                    if snap is not None:
                        snap(part, (S_name, conv_name), st)
                else:
                    write = bool(ctx.write)
                    sc = part.rb["scratch"]
                    if kern_rows is not None and xp.is_cuda and xp.dtype == dt_type:
                        y_p = kern_rows(
                            xbc_raw, dt_raw, st[conv_name], st[S_name], sc[tiles_name],
                            part.d[src_col], part.d[ctl_col],
                            wc, cb, A, d_skip_f32, dt_bias_f32, (dt_min, dt_max),
                            H, D, N, G, S_taps,
                            rec_x=None if write else sc[rx][:m],
                            rec_y=None if write else sc[ry][:m],
                            rec_dt=None if write else sc[rdt][:m],
                            write=write,
                        )
                        y_all[sl].copy_(y_p)
                        continue

                    # Exact row-invariant conv1d + dt + tree-DFS SSM recurrence.
                    xbc_act = _conv_rows_ref(xbc_raw, st[conv_name][0], wc, cb, part.d[src_col], S_taps, dt_type, write)
                    if dt_raw.is_cuda:
                        dt = _compute_dt(dt_raw, dt_bias_f32, dt_min, dt_max)
                    else:
                        # Per-row on CPU so vector alignment never alters bits between M=1 and M=K.
                        dt = (
                            torch.cat([_compute_dt(dt_raw[r : r + 1], dt_bias_f32, dt_min, dt_max) for r in range(m)], dim=0)
                            if m > 0
                            else dt_raw.new_empty((0, H), dtype=torch.float32)
                        )
                    if not write:
                        sc[rx][:m].copy_(xbc_raw)
                        sc[ry][:m].copy_(xbc_act)
                        sc[rdt][:m].copy_(dt)
                    y_p = _ssm_rows_ref(
                        xbc_act, dt, st[S_name][0], sc[tiles_name], part.d[ctl_col],
                        A, d_skip_f32, H, D, N, G, dt_type, write=write,
                    )
                    y_all[sl].copy_(y_p)

            return norm_s(ctx, y_all, z_all)

        use_ssd = is_chunk and (not exact_chunk)
        core_props = Props(False, "G", False) if use_ssd else Props(True, "R", True)
        core_launch = ("m2.conv_chunk", "m2.ssd_chunked") if use_ssd else ("m2.conv_rows", "m2.ssm_rows")
        core_s = Step(
            self.name,
            f"{self.name}.core/{regime}",
            core_fn,
            core_props,
            launches=core_launch,
            stateful=True,
            lanes="each",
            subs=(norm_s,),
        )

        def run(ctx, x):
            proj = in_s(ctx, x)
            g = core_s(ctx, proj)
            return out_s(ctx, g)

        return [
            composite(
                self.name,
                f"{self.name}/{regime}",
                run,
                (in_s, core_s, out_s),
                scalars={
                    "layer": self.layer,
                    "num_heads": self.H,
                    "head_dim": self.D,
                    "state_size": self.N,
                    "n_groups": self.G,
                    "conv_kernel": self.conv_kernel,
                    "dt_limit": list(self.dt_limit),
                    "eps": self.eps,
                    "chunk_size": self.chunk_size,
                    "exact_chunk": self.exact_chunk,
                },
                stateful=True,
            )
        ]


__all__ = ["MixMamba2", "ssd_chunked"]
