"""`attn.sparse_mqa`: NoPE Sparse Multi-Query Attention (`n_kv_heads=1`) with token-level `index.dsa`.

Supports both FP8 per-128-group KV (`528 B/tok` for `head_dim=256`, matching target checkpoints) and BF16 KV
(`fp8_kv_cache=False`, matching sequential MTP draft heads).

Declares per-layer position-indexed views:
  - `smqa.k.<layer>`, `smqa.v.<layer>`: `[ROWS, head_dim]` (`uint8` if `fp8_kv_cache` else `dtype`)
  - `smqa.ks.<layer>`, `smqa.vs.<layer>`: `[ROWS, head_dim // 128]` `float32` (when `fp8_kv_cache=True`)
  - Plus the views declared by its owned `indexer` (`IndexDSA`).
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import ROWS, Op, Props, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register
from tools.k_sparse_mqa import (
    KV_GROUP,
    sparse_mqa_fwd,
    sparse_mqa_fwd_multi,
    write_kv_bf16_multi,
    write_kv_fp8_group128,
    write_kv_fp8_group128_multi,
)


@register
class AttnSparseMQA(Op):
    name = "attn.sparse_mqa"
    stateful = True
    commit_on_moved_only = True

    def __init__(
        self,
        layer: int,
        qkv,
        out,
        indexer,
        heads: int = 16,
        head_dim: int = 256,
        fp8_kv_cache: bool = True,
        dtype=torch.bfloat16,
        slot_col: str = "slot",
    ):
        self.layer = int(layer)
        self.qkv = qkv
        self.out = out
        self.indexer = indexer
        self.H = int(heads)
        self.D = int(head_dim)
        self.scaling = self.D**-0.5
        self.fp8 = bool(fp8_kv_cache)
        self.dtype = dtype
        self.slot_col = slot_col
        self.q_size = self.H * self.D
        self.k_name = f"smqa.k.{self.layer}"
        self.v_name = f"smqa.v.{self.layer}"
        self.ks_name = f"smqa.ks.{self.layer}"
        self.vs_name = f"smqa.vs.{self.layer}"
        if self.indexer is not None and hasattr(self.indexer, "cls_key"):
            self.cls_key = self.indexer.cls_key

    def ctx_class(self, rows: int, cap: int) -> int:
        if self.indexer is not None and hasattr(self.indexer, "ctx_class"):
            return self.indexer.ctx_class(rows, cap)
        return 0

    def weights(self) -> dict:
        out = {}
        out.update({f"qkv.{k}": v for k, v in self.qkv.weights().items()})
        out.update({f"out.{k}": v for k, v in self.out.weights().items()})
        if self.indexer is not None:
            out.update({f"indexer.{k}": v for k, v in self.indexer.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        dt = torch.uint8 if self.fp8 else self.dtype
        views = [
            View(self.k_name, (ROWS, self.D), dt),
            View(self.v_name, (ROWS, self.D), dt),
        ]
        if self.fp8:
            g = self.D // KV_GROUP
            views.append(View(self.ks_name, (ROWS, g), torch.float32))
            views.append(View(self.vs_name, (ROWS, g), torch.float32))
        if self.indexer is not None:
            idx_decl = self.indexer.state(cap)
            views.extend(idx_decl.views)
        return StateDecl(views=tuple(views))

    def columns(self) -> tuple:
        cols = [self.slot_col, "ctl", "anc"]
        if self.indexer is not None:
            for c in self.indexer.columns():
                if c not in cols:
                    cols.append(c)
        return tuple(cols)

    def commit_step(self) -> Step:
        k_name, v_name = self.k_name, self.v_name
        ks_name, vs_name = self.ks_name, self.vs_name
        fp8 = self.fp8
        idx_commit = self.indexer.commit_step() if self.indexer is not None else None

        def run(cctx):
            if idx_commit is not None:
                idx_commit(cctx)
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            src, dst = d["src"], d["dst"]
            st[k_name].index_copy_(0, dst, st[k_name].index_select(0, src))
            st[v_name].index_copy_(0, dst, st[v_name].index_select(0, src))
            if fp8:
                st[ks_name].index_copy_(0, dst, st[ks_name].index_select(0, src))
                st[vs_name].index_copy_(0, dst, st[vs_name].index_select(0, src))

        return Step(
            self.name,
            f"{self.name}.commit",
            run,
            Props(True, "R", True),
            launches=("smqa.commit",),
            stateful=True,
            lanes="each",
            scalars={"layer": self.layer, "fp8_kv_cache": fp8},
        )

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        qkv_s = self.qkv.bind(regime, device, rows)[0]
        idx_s = self.indexer.bind(regime, device, rows)[0] if self.indexer is not None else None
        out_s = self.out.bind(regime, device, rows)[0]

        H, D, q_size = self.H, self.D, self.q_size
        scaling, fp8 = self.scaling, self.fp8
        k_name, v_name, ks_name, vs_name = self.k_name, self.v_name, self.ks_name, self.vs_name
        slot_col = self.slot_col
        is_chunk = regime == "chunk"

        def core_fn(ctx, qkv, topk_idx):
            M_tot = qkv.shape[0]
            parts = ctx.parts
            if not is_chunk and 1 < len(parts) <= 8:
                m0 = parts[0].M
                if all(p.M == m0 for p in parts):
                    q_all = qkv[:, :q_size].view(M_tot, H, D)
                    k_all = qkv[:, q_size : q_size + D]
                    v_all = qkv[:, q_size + D : q_size + 2 * D]
                    kcs = [p.state[k_name] for p in parts]
                    vcs = [p.state[v_name] for p in parts]
                    sls = [p.d[slot_col] for p in parts]
                    if fp8:
                        kscs = [p.state[ks_name] for p in parts]
                        vscs = [p.state[vs_name] for p in parts]
                        wrote = write_kv_fp8_group128_multi(k_all, v_all, kcs, vcs, kscs, vscs, sls)
                        if wrote:
                            o_all = sparse_mqa_fwd_multi(
                                q_all, kcs, vcs, topk_idx,
                                scaling=scaling, fp8=True, ks_caches=kscs, vs_caches=vscs,
                            )
                            if o_all is not None:
                                return o_all.reshape(M_tot, q_size)
                    else:
                        wrote = write_kv_bf16_multi(k_all, v_all, kcs, vcs, sls)
                        if wrote:
                            o_all = sparse_mqa_fwd_multi(
                                q_all, kcs, vcs, topk_idx, scaling=scaling, fp8=False,
                            )
                            if o_all is not None:
                                return o_all.reshape(M_tot, q_size)
            outs = torch.empty((M_tot, q_size), dtype=qkv.dtype, device=qkv.device)
            for part in parts:
                sl = part.sl
                qkv_p = qkv[sl]
                q = qkv_p[:, :q_size].view(part.M, H, D)
                k = qkv_p[:, q_size : q_size + D]
                v = qkv_p[:, q_size + D : q_size + 2 * D]
                st = part.state
                slots = (
                    torch.arange(part.start, part.start + part.M, dtype=torch.long, device=qkv.device)
                    if is_chunk
                    else part.d[slot_col]
                )
                if fp8:
                    write_kv_fp8_group128(k, v, st[k_name], st[v_name], st[ks_name], st[vs_name], slots)
                    o = sparse_mqa_fwd(
                        q,
                        st[k_name],
                        st[v_name],
                        topk_idx[sl],
                        scaling=scaling,
                        fp8=True,
                        ks_cache=st[ks_name],
                        vs_cache=st[vs_name],
                    )
                else:
                    idx_l = slots.to(torch.long)
                    st[k_name].index_copy_(0, idx_l, k.to(st[k_name].dtype))
                    st[v_name].index_copy_(0, idx_l, v.to(st[v_name].dtype))
                    o = sparse_mqa_fwd(
                        q,
                        st[k_name],
                        st[v_name],
                        topk_idx[sl],
                        scaling=scaling,
                        fp8=False,
                    )
                outs[sl] = o.reshape(part.M, q_size)
            return outs

        core_s = Step(
            self.name,
            f"{self.name}.core/{regime}",
            core_fn,
            Props(True, "R", True),
            launches=("k_sparse_mqa.sparse_mqa_fwd",),
            stateful=True,
            lanes="each",
        )

        def run(ctx, x):
            qkv = qkv_s(ctx, x)
            topk_idx = idx_s(ctx, x)
            o = core_s(ctx, qkv, topk_idx)
            return out_s(ctx, o)

        return [
            composite(
                self.name,
                f"{self.name}/{regime}",
                run,
                (qkv_s, idx_s, core_s, out_s),
                scalars={"layer": self.layer, "heads": H, "head_dim": D, "fp8_kv_cache": fp8},
                stateful=True,
            )
        ]


__all__ = ["AttnSparseMQA"]
