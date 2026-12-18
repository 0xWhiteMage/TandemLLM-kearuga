"""`mix.gdp`: generalized Gated DeltaProduct linear-attention mixer (K >= 1 Householder updates/token).

Pipeline (exact order matching reference multi-Householder delta rule):
  1. `qkv_gate`: fused linear `[M, q_dim + k_dim + v_dim + output_dim]` (once across all lanes).
  2. `decay_beta`: linear `[M, H + H * K_h]` in FP32/BF16 (once across all lanes).
  3. Per lane:
     - Causal conv1d (kernel `conv_k`) + SiLU over `mixed_qkv` (`C = q_dim + k_dim + v_dim`), plus
       FP32 softplus log-decay `g [M, H]` and FP32 sigmoid `beta [M, H, K_h]`.
     - `K_h` sequential Householder delta updates per token over persistent FP32 state `gdp.S.<layer>`
       (`[1, H, Dv, Dk]`) with layer-shared tree scratch `gdp.tiles.<H>.<Dv>.<Dk>` (`[SLOTS, H, Dv, Dk]`)
       and per-block commit records `gdp.rec.{y, g, beta, x}.<layer>` (`[ROWS, ...]`).
     - Chunks use blocked WY prefill (`tools/k_gdp.gdp_chunk_wy`, `Props(False, "G", False)`) on CUDA
       or exact sequential reference when `exact_chunk=True`.
  4. `NormGated(o_norm, eps, norm_before_gate=False, group_size=Dv)` (SiLU gate BEFORE grouped RMSNorm).
  5. `out`: output projection `[M, output_dim] -> [M, hidden]` (once across all lanes).
"""

from __future__ import annotations

import numpy as np
import torch

from engine.methods.ops.base import ROWS, SLOTS, Op, Props, Section, StateDecl, Step, check_regime, composite
from engine.methods.ops.norm_gated import NormGated
from engine.methods.ops.registry import register


class _GdpSrc:
    def __init__(self, S: int):
        self.S = int(S)
        self.__qualname__ = f"gdp_window_src.{S}"

    def __call__(self, w):
        from engine.methods.passes import stage

        if w.chain:
            return stage.chain_window(w.M, self.S)
        out = np.empty((w.M, self.S), dtype=np.int32)
        for m, pa in enumerate(w.paths):
            for j, d in enumerate(range(self.S, 0, -1)):
                out[m, j] = pa[-1 - d] if d < len(pa) else -1 - (self.S - (d - (len(pa) - 1)))
        return out


def _gdp_ctl(w) -> np.ndarray:
    """Tree DFS `(load, save)` state-tile schedule: -2=entry S, -1=previous row, >=0=saved scratch slot."""
    M = w.M
    out = np.empty((M, 2), dtype=np.int32)
    if w.chain:
        out[:, 0] = -1
        out[0, 0] = -2
        out[:, 1] = -1
        return out
    children = [[] for _ in range(M)]
    for i, p in enumerate(w.parents):
        if p >= 0:
            children[p].append(i)
    slot_of = {}
    nxt = 0
    for i in range(M):
        p = w.parents[i]
        if p < 0:
            out[i, 0] = -2
        elif p == i - 1:
            out[i, 0] = -1
        else:
            out[i, 0] = slot_of[p]
        # Save state tile if this row has a child that is NOT immediately i + 1
        needs_save = any(c != i + 1 for c in children[i])
        if needs_save:
            out[i, 1] = nxt
            slot_of[i] = nxt
            nxt += 1
        else:
            out[i, 1] = -1
    return out


_gdp_ctl.__qualname__ = "gdp_tree_ctl"


@register
class MixGDP(Op):
    name = "mix.gdp"
    stateful = True
    commit_graph = True

    def __init__(
        self,
        layer: int,
        qkv_gate,
        decay_beta,
        out,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        heads: int,
        key_dim: int,
        value_dim: int,
        num_householder: int,
        eps: float = 1e-5,
        lower_bound: float | None = None,
        dtype=torch.bfloat16,
        exact_chunk: bool = False,
    ):
        self.layer = int(layer)
        self.qkv_gate = qkv_gate
        self.decay_beta = decay_beta
        self.out = out
        self.wc = conv_weight  # [C, conv_k]
        self.a_log = a_log     # [H]
        self.dt_bias = dt_bias # [H]
        self.nw = norm_weight  # [H * Dv]
        self.H = int(heads)
        self.Dk = int(key_dim)
        self.Dv = int(value_dim)
        self.K_h = int(num_householder)
        self.eps = float(eps)
        self.lower_bound = None if lower_bound is None else float(lower_bound)
        self.dtype = dtype
        self.exact_chunk = bool(exact_chunk)

        self.q_dim = self.H * self.Dk
        self.k_dim = self.H * self.K_h * self.Dk
        self.v_dim = self.H * self.K_h * self.Dv
        self.C = self.q_dim + self.k_dim + self.v_dim
        self.out_dim = self.H * self.Dv
        self.S_taps = int(conv_weight.shape[1]) - 1
        self.norm = NormGated(
            self.nw,
            self.eps,
            sigmoid=False,
            norm_before_gate=False,
            group_size=self.Dv,
            label=f"gdp.{self.layer}",
        )

        li = self.layer
        self.S_name = f"gdp.S.{li}"
        self.conv_name = f"gdp.conv.{li}"
        self.tiles_name = f"gdp.tiles.{self.H}.{self.Dv}.{self.Dk}"
        self.rec_y = f"gdp.rec.y.{li}"
        self.rec_g = f"gdp.rec.g.{li}"
        self.rec_b = f"gdp.rec.b.{li}"
        self.rec_x = f"gdp.rec.x.{li}"
        self.src_col = f"gdp_csrc_{self.S_taps}"
        self.ctl_col = "gdp_ctl"

    def weights(self) -> dict:
        out = {
            "conv_weight": self.wc,
            "a_log": self.a_log,
            "dt_bias": self.dt_bias,
            "norm_weight": self.nw,
        }
        out.update({f"qkv_gate.{k}": v for k, v in self.qkv_gate.weights().items()})
        out.update({f"decay_beta.{k}": v for k, v in self.decay_beta.weights().items()})
        out.update({f"out.{k}": v for k, v in self.out.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        secs = (
            Section(self.S_name, (1, self.H, self.Dv, self.Dk), torch.float32),
            Section(self.conv_name, (1, self.C, self.S_taps), self.dtype),
        )
        scratch = (
            (self.tiles_name, (SLOTS, self.H, self.Dv, self.Dk), torch.float32),
            (self.rec_y, (ROWS, self.C), self.dtype),
            (self.rec_g, (ROWS, self.H), torch.float32),
            (self.rec_b, (ROWS, self.H, self.K_h), torch.float32),
            (self.rec_x, (ROWS, self.C), self.dtype),
        )
        return StateDecl(sections=secs, scratch=scratch)

    def columns(self) -> tuple:
        return (self.src_col, self.ctl_col)

    def column(self, name: str):
        from engine.methods.passes import stage

        if name == self.src_col:
            return stage.Column(name, stage.INT32, self.S_taps, _GdpSrc(self.S_taps))
        if name == self.ctl_col:
            return stage.Column(name, stage.INT32, 2, _gdp_ctl, rows_only=True)
        return None

    def commit_step(self) -> Step:
        """Advance persistent `gdp.S` and `gdp.conv` along the accepted tree `path` (CUDA-Graph safe)."""
        from tools.k_gdp import gdp_commit_indexed

        S_name, conv_name = self.S_name, self.conv_name
        ry, rg, rb_n, rx = self.rec_y, self.rec_g, self.rec_b, self.rec_x
        K_h = self.K_h

        def run(cctx):
            n = int(cctx.n)
            if n <= 0:
                return
            state = cctx.state
            sc = cctx.rb["scratch"]
            gdp_commit_indexed(
                sc[ry],
                sc[rg],
                sc[rb_n],
                sc[rx],
                cctx.d["idx"],
                state[S_name],
                state[conv_name],
                K_h,
                n,
            )

        return Step(
            self.name,
            f"{self.name}.commit",
            run,
            Props(True, "R", True),
            launches=("k_gdp.commit",),
            stateful=True,
            lanes="each",
            scalars={"layer": self.layer},
        )

    @classmethod
    def commit_layers_multi(cls, ops: list["MixGDP"], entries: list[tuple]) -> bool:
        """Batch commit across `L` MixGDP layers and `E=1..8` lanes in ONE C++ call (returns False to fall back)."""
        if not ops or not entries or len(entries) > 8:
            return False
        st0, rb0, _ = entries[0]
        S0 = st0[ops[0].S_name]
        if not (S0.is_cuda and ops[0].dtype == torch.bfloat16):
            return False
        for op in ops:
            if not (op.Dk == 128 and 1 <= op.K_h <= 4 and (op.Dv % 8) == 0 and 1 <= op.S_taps <= 4 and (op.C % 4) == 0):
                return False
        from tools.k_gdp import gdp_commit_layers_multi

        E = len(entries)
        paths = [path for _, _, path in entries]
        # Group by (H, Dv, Dk, K_h, C, S_taps) — homogeneous models form a single group!
        groups: dict[tuple, list[MixGDP]] = {}
        for op in ops:
            groups.setdefault((op.H, op.Dv, op.Dk, op.K_h, op.C, op.S_taps), []).append(op)
        for (_, _, _, K_h, _, _), gops in groups.items():
            rec_ys, rec_gs, rec_bs, rec_xs, Ss, convs = [], [], [], [], [], []
            for op in gops:
                ry, rg, rb_n, rx, sn, cn = op.rec_y, op.rec_g, op.rec_b, op.rec_x, op.S_name, op.conv_name
                for st, rb, _ in entries:
                    sc = rb["scratch"]
                    rec_ys.append(sc[ry])
                    rec_gs.append(sc[rg])
                    rec_bs.append(sc[rb_n])
                    rec_xs.append(sc[rx])
                    Ss.append(st[sn])
                    convs.append(st[cn])
            gdp_commit_layers_multi(rec_ys, rec_gs, rec_bs, rec_xs, Ss, convs, paths, len(gops), E, K_h)
        return True

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        from tools.k_gdp import gdp_chunk_wy, gdp_conv_silu, gdp_decay_beta, gdp_rows, gdp_verify_multi

        qkvg_s = self.qkv_gate.bind(regime, device, rows)[0]
        db_s = self.decay_beta.bind(regime, device, rows)[0]
        norm_s = self.norm.bind(regime, device, rows)[0]
        out_s = self.out.bind(regime, device, rows)[0]

        C, out_dim, H, K_h = self.C, self.out_dim, self.H, self.K_h
        wc, a_log, dt_bias, lb = self.wc, self.a_log, self.dt_bias, self.lower_bound
        S_name, conv_name, tiles_name = self.S_name, self.conv_name, self.tiles_name
        ry, rg, rb_n, rx = self.rec_y, self.rec_g, self.rec_b, self.rec_x
        src_col, ctl_col = self.src_col, self.ctl_col
        is_chunk = regime == "chunk"
        use_wy = is_chunk and (not self.exact_chunk)
        native_multi_ok = (
            self.Dk == 128
            and 1 <= K_h <= 4
            and (self.Dv % 8) == 0
            and 1 <= self.S_taps <= 4
            and (C % 4) == 0
        )

        def core_fn(ctx, qkvg, db):
            M_tot = qkvg.shape[0]
            # Hoist stateless decay/beta across all lanes in ONE fused Triton launch!
            g_all, b_all = gdp_decay_beta(db, a_log, dt_bias, K_h, lower_bound=lb)
            o_all = torch.empty((M_tot, out_dim), dtype=qkvg.dtype, device=qkvg.device)
            parts = ctx.parts
            if (
                not is_chunk
                and native_multi_ok
                and qkvg.is_cuda
                and qkvg.dtype == torch.bfloat16
                and 1 <= len(parts) <= 8
                and parts[0].M > 0
                and all(p.M == parts[0].M for p in parts)
            ):
                write = bool(ctx.write)
                m = parts[0].M
                if not write:
                    gdp_verify_multi(
                        qkvg, g_all, b_all, wc, o_all,
                        [p.state[conv_name] for p in parts],
                        [p.d[src_col] for p in parts],
                        [p.rb["scratch"][ry] for p in parts],
                        [p.rb["scratch"][rx] for p in parts],
                        [p.state[S_name] for p in parts],
                        [p.rb["scratch"][tiles_name] for p in parts],
                        [p.d[ctl_col] for p in parts],
                        [p.rb["scratch"][rg] for p in parts],
                        [p.rb["scratch"][rb_n] for p in parts],
                        m, K_h,
                        write=False,
                    )
                else:
                    gdp_verify_multi(
                        qkvg, g_all, b_all, wc, o_all,
                        [p.state[conv_name] for p in parts],
                        [p.d[src_col] for p in parts],
                        [p.rb["scratch"][ry] for p in parts],
                        None,
                        [p.state[S_name] for p in parts],
                        [p.rb["scratch"][tiles_name] for p in parts],
                        [p.d[ctl_col] for p in parts],
                        None,
                        None,
                        m, K_h,
                        write=True,
                    )
                return norm_s(ctx, o_all, qkvg[:, C : C + out_dim])
            for part in parts:
                sl = part.sl
                xp = qkvg[sl]
                x_qkv = xp[:, :C]
                g = g_all[sl]
                beta = b_all[sl]
                st = part.state
                if is_chunk:
                    y = gdp_conv_silu(x_qkv, st[conv_name], wc, part.d[src_col], shift=True, is_chain=True)
                    if use_wy:
                        o = gdp_chunk_wy(y, g, beta, st[S_name], K_h)
                        o_all[sl] = o.reshape(part.M, out_dim)
                    else:
                        n = y.shape[0]
                        ctl = torch.empty((n, 2), dtype=torch.int32, device=y.device)
                        ctl[:, 0] = -1
                        if n > 0:
                            ctl[0, 0] = -2
                        ctl[:, 1] = -1
                        sc_tiles = part.rb["scratch"][tiles_name] if (part.rb and "scratch" in part.rb) else torch.empty((1, H, self.Dv, self.Dk), dtype=torch.float32, device=y.device)
                        gdp_rows(y, g, beta, st[S_name], sc_tiles, ctl, K_h, write=True, out=o_all[sl])
                    snap = getattr(ctx, "snap", None)
                    if snap is not None:
                        snap(part, (S_name, conv_name), st)
                else:
                    write = bool(ctx.write)
                    sc = part.rb["scratch"]
                    if not write:
                        m = part.M
                        # Write conv+SiLU + raw x_qkv directly into persistent verify record (zero copy!)
                        y = gdp_conv_silu(
                            x_qkv, st[conv_name], wc, part.d[src_col], shift=False, out_y=sc[ry][:m], out_x=sc[rx][:m]
                        )
                        sc[rg][:m].copy_(g)
                        sc[rb_n][:m].copy_(beta)
                    else:
                        y = gdp_conv_silu(x_qkv, st[conv_name], wc, part.d[src_col], shift=True)
                    gdp_rows(y, g, beta, st[S_name], sc[tiles_name], part.d[ctl_col], K_h, write=write, out=o_all[sl])
            # Hoist stateless gate + grouped RMSNorm across all lanes in ONE fused launch!
            return norm_s(ctx, o_all, qkvg[:, C : C + out_dim])

        core_props = Props(False, "G", False) if use_wy else Props(True, "R", True)
        core_launch = ("k_gdp.gdp_pre", "k_gdp.gdp_chunk_wy") if use_wy else ("k_gdp.gdp_pre", "k_gdp.gdp_rows")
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
            qkvg = qkvg_s(ctx, x)
            db = db_s(ctx, x)
            o = core_s(ctx, qkvg, db)
            return out_s(ctx, o)

        return [
            composite(
                self.name,
                f"{self.name}/{regime}",
                run,
                (qkvg_s, db_s, core_s, out_s),
                scalars={
                    "layer": self.layer,
                    "heads": self.H,
                    "key_dim": self.Dk,
                    "value_dim": self.Dv,
                    "num_householder": self.K_h,
                    "conv_taps": self.S_taps + 1,
                    "eps": self.eps,
                    "lower_bound": self.lower_bound,
                    "exact_chunk": self.exact_chunk,
                },
                stateful=True,
            )
        ]


__all__ = ["MixGDP"]
