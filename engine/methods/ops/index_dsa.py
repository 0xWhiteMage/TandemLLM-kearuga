"""`index.dsa`: token-level FP8 DSA lightning indexer op (NoPE, causal + tree-ancestry top-k).

Declares per-layer position-indexed views:
  - `dsa.k.<layer>`:  `[ROWS, head_dim]` `uint8` (FP8 E4M3 codes)
  - `dsa.ks.<layer>`: `[ROWS]` `float32` (upward power-of-two UE8M0 scale per token)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import ROWS, Op, Props, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register


@register
class IndexDSA(Op):
    name = "index.dsa"
    stateful = True
    commit_on_moved_only = True

    def __init__(
        self,
        layer: int,
        q_input_norm_w: torch.Tensor,
        q_input_norm_b: torch.Tensor,
        wq_b,
        wk,
        weights_proj,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        n_heads: int = 4,
        head_dim: int = 128,
        topk: int = 2048,
        eps: float = 1e-6,
        slot_col: str = "slot",
    ):
        self.layer = int(layer)
        self.q_in_w, self.q_in_b = q_input_norm_w, q_input_norm_b
        self.wq_b, self.wk, self.weights_proj = wq_b, wk, weights_proj
        self.k_w, self.k_b = k_norm_w, k_norm_b
        self.H = int(n_heads)
        self.D = int(head_dim)
        self.topk = int(topk)
        self.eps = float(eps)
        self.slot_col = slot_col
        self.k_name = f"dsa.k.{self.layer}"
        self.ks_name = f"dsa.ks.{self.layer}"
        self.cls_key = "dsa"

    def ctx_class(self, rows: int, cap: int) -> int:
        """Bucket key count for CUDA-graph-capturable row selection (0 = bypass when rows <= topk)."""
        rows = int(rows)
        if rows <= self.topk:
            return 0
        if rows <= 32768:
            b = ((rows + 4095) // 4096) * 4096
        else:
            from tools.k_dsa import long_key_bucket
            b = long_key_bucket(rows)
        return min(int(cap), b) if cap > 0 else b

    def weights(self) -> dict:
        out = {
            "q_input_norm.weight": self.q_in_w,
            "q_input_norm.bias": self.q_in_b,
            "k_norm.weight": self.k_w,
            "k_norm.bias": self.k_b,
        }
        out.update({f"wq_b.{k}": v for k, v in self.wq_b.weights().items()})
        out.update({f"wk.{k}": v for k, v in self.wk.weights().items()})
        out.update({f"weights_proj.{k}": v for k, v in self.weights_proj.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        return StateDecl(
            views=(
                View(self.k_name, (ROWS, self.D), torch.uint8),
                View(self.ks_name, (ROWS,), torch.float32),
            )
        )

    def columns(self) -> tuple:
        return (self.slot_col, "ctl", "anc")

    def commit_step(self) -> Step:
        k_name, ks_name = self.k_name, self.ks_name

        def run(cctx):
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            src, dst = d["src"], d["dst"]
            st[k_name].index_copy_(0, dst, st[k_name].index_select(0, src))
            st[ks_name].index_copy_(0, dst, st[ks_name].index_select(0, src))

        return Step(
            self.name,
            f"{self.name}.commit",
            run,
            Props(True, "R", True),
            launches=("dsa.commit",),
            stateful=True,
            lanes="each",
            scalars={"layer": self.layer},
        )

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        from tools.k_dsa import (
            dsa_bypass_rows_multi,
            dsa_prep_q,
            dsa_select_chunk,
            dsa_select_rows,
            dsa_write_k_cache,
            dsa_write_k_cache_multi,
            layernorm_rows,
        )

        wq_s = self.wq_b.bind(regime, device, rows)[0]
        wk_s = self.wk.bind(regime, device, rows)[0]
        wp_s = self.weights_proj.bind(regime, device, rows)[0]

        q_in_w, q_in_b = self.q_in_w, self.q_in_b
        k_w, k_b = self.k_w, self.k_b
        H, D, topk, eps = self.H, self.D, self.topk, self.eps
        k_name, ks_name, slot_col = self.k_name, self.ks_name, self.slot_col
        is_chunk = regime == "chunk"

        cls_key = self.cls_key
        ctx_class = self.ctx_class

        def _part_bucket(part) -> int:
            kb = part.cls.get(cls_key) if getattr(part, "cls", None) else None
            if kb is None:
                kb = ctx_class(part.state.length + part.M, part.state.cap)
            return int(kb)

        def proj_fn(ctx, x):
            k_raw = wk_s(ctx, x)
            # Short-context bypass (`k_bucket == 0` for every active lane): keep writing indexer K cache
            # so context crossing `topk` later stays bit-exact, while skipping unused Q/weights projections!
            if not is_chunk and all(_part_bucket(p) == 0 for p in ctx.parts):
                return None, None, k_raw
            q_in = layernorm_rows(x, q_in_w, q_in_b, eps)
            q_raw = wq_s(ctx, q_in)
            w_raw = wp_s(ctx, x)
            q_u8, w_eff = dsa_prep_q(q_raw, w_raw, H, D)
            return q_u8, w_eff, k_raw

        proj_s = composite(
            self.name,
            f"{self.name}.proj/{regime}",
            proj_fn,
            (wq_s, wk_s, wp_s),
            scalars={"heads": H, "head_dim": D, "eps": eps},
        )

        def select_fn(ctx, q_u8, w_eff, k_raw):
            M_tot = k_raw.shape[0]
            parts = ctx.parts
            if not is_chunk and 1 < len(parts) <= 8:
                m0 = parts[0].M
                if all(p.M == m0 for p in parts):
                    kcs = [p.state[k_name] for p in parts]
                    kscs = [p.state[ks_name] for p in parts]
                    sls = [p.d[slot_col] for p in parts]
                    wrote = dsa_write_k_cache_multi(k_raw, k_w, k_b, eps, kcs, kscs, sls)
                    if wrote and all(_part_bucket(p) == 0 for p in parts):
                        out_m = dsa_bypass_rows_multi(
                            [p.d["ctl"] for p in parts],
                            [p.d.get("anc") for p in parts],
                            topk,
                        )
                        if out_m is not None:
                            return out_m
                    if wrote:
                        out = torch.full((M_tot, topk), -1, dtype=torch.int32, device=k_raw.device)
                        for part in parts:
                            sl = part.sl
                            st = part.state
                            out[sl] = dsa_select_rows(
                                None if q_u8 is None else q_u8[sl],
                                None if w_eff is None else w_eff[sl],
                                st[k_name], st[ks_name], part.d["ctl"], part.d.get("anc"), topk,
                                k_bucket=_part_bucket(part),
                            )
                        return out
            out = torch.full((M_tot, topk), -1, dtype=torch.int32, device=k_raw.device)
            for part in parts:
                sl = part.sl
                st = part.state
                kc, ksc = st[k_name], st[ks_name]
                slots = (
                    torch.arange(part.start, part.start + part.M, dtype=torch.long, device=k_raw.device)
                    if is_chunk
                    else part.d[slot_col]
                )
                dsa_write_k_cache(k_raw[sl], k_w, k_b, eps, kc, ksc, slots)
                if is_chunk:
                    out[sl] = dsa_select_chunk(q_u8[sl], w_eff[sl], kc, ksc, int(part.start), topk)
                else:
                    k_bucket = _part_bucket(part)
                    out[sl] = dsa_select_rows(
                        None if q_u8 is None else q_u8[sl],
                        None if w_eff is None else w_eff[sl],
                        kc, ksc, part.d["ctl"], part.d.get("anc"), topk,
                        k_bucket=k_bucket,
                    )
            return out

        sel_s = Step(
            self.name,
            f"{self.name}.select/{regime}",
            select_fn,
            Props(True, "R", True),
            launches=("k_dsa.select_chunk" if is_chunk else "k_dsa.select_rows",),
            stateful=True,
            lanes="each",
        )

        def run(ctx, x):
            q_u8, w_eff, k_raw = proj_s(ctx, x)
            return sel_s(ctx, q_u8, w_eff, k_raw)

        return [
            composite(
                self.name,
                f"{self.name}/{regime}",
                run,
                (proj_s, sel_s),
                scalars={"layer": self.layer, "heads": H, "head_dim": D, "topk": topk, "eps": eps},
                stateful=True,
            )
        ]


__all__ = ["IndexDSA"]
