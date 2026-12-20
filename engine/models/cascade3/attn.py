"""`cascade3.nope_attn`: NoPE Grouped-Query Attention (`32Q / 2KV`, `D=128`, scale `1/sqrt(D)`).

Zero RoPE, zero QK norm, zero output gate. Declares BF16 KV cache `View`s (`k.<li`, `v.<li`),
overrides staging column `anc` width to `block_rows + 1` (`65` for `BLOCK_ROWS = 64`), marks
`commit_on_moved_only = True` so unmoved chains allow `Runtime.commit_multi` to fire, and exposes
clean optional hooks for Phase 5/6 SM121a attention kernels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import ROWS, Op, Props, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register


def _sdpa_causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, prefix_len: int, scale: float) -> torch.Tensor:
    """Native causal GQA SDPA (`[1, Hq, T, D]`, `[1, Hk, L+T, D]`) supporting non-zero prefix `L`."""
    T = int(q.shape[2])
    L = int(prefix_len)
    if L == 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
    from torch.nn.attention.bias import causal_lower_right

    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=causal_lower_right(T, L + T), scale=scale, enable_gqa=True
    )


# Reusable pinned/device staging buffers for moved KV multi-lane commit (per device, zero per-call alloc).
_KV_COMMIT_STAGE: dict[torch.device, dict] = {}
# Fallback single bounded split-K workspace per device when custom kernels do not expose `get_workspace`.
_FALLBACK_SPLITK_WS: dict[torch.device, tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _canon_dev(dev: str | torch.device) -> torch.device:
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return d


def _get_kv_commit_stage(dev: torch.device, min_len: int) -> dict:
    cdev = _canon_dev(dev)
    st = _KV_COMMIT_STAGE.get(cdev)
    cap = max(64, int(min_len))
    if st is not None and st["cap"] >= cap:
        return st
    is_cuda = cdev.type == "cuda"
    hbuf = torch.empty((2, 8, cap), dtype=torch.int64, pin_memory=is_cuda)
    dbuf = torch.empty((2, 8, cap), dtype=torch.int64, device=cdev)
    empty_i64 = torch.empty(0, dtype=torch.int64, device=cdev)
    ev = torch.cuda.Event() if is_cuda else None
    if ev is not None:
        ev.record()
    st = {"cap": cap, "hbuf": hbuf, "dbuf": dbuf, "empty": empty_i64, "copied": ev}
    _KV_COMMIT_STAGE[cdev] = st
    return st


def _get_fallback_splitk_workspace(
    dev: torch.device, M_tot: int, hq: int, ns: int, d: int
) -> dict[str, torch.Tensor]:
    if ns <= 1 or M_tot <= 0:
        return {}
    cdev = _canon_dev(dev)
    need = int(M_tot) * int(hq) * int(ns)
    rec = _FALLBACK_SPLITK_WS.get(cdev)
    if rec is not None:
        if rec[0] >= need and rec[1] == d:
            _, _, pm, pl, pacc = rec
            return {"pm": pm[:need], "pl": pl[:need], "pacc": pacc[: need * d]}
        raise RuntimeError(
            f"NoPE GQA fallback workspace ({rec[0]} elems, d={rec[1]} on {cdev}) exceeded by "
            f"(need={need}, d={d}); refusing to reallocate graph-referenced storage"
        )
    if cdev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("NoPE GQA fallback workspace allocation attempted during CUDA graph capture")
    alloc = max(need, 64 * int(hq) * max(2, int(ns)))
    ws = torch.empty(alloc * (d + 2), dtype=torch.float32, device=cdev)
    pm = ws[:alloc]
    pl = ws[alloc : 2 * alloc]
    pacc = ws[2 * alloc :]
    rec = (alloc, d, pm, pl, pacc)
    _FALLBACK_SPLITK_WS[cdev] = rec
    return {"pm": pm[:need], "pl": pl[:need], "pacc": pacc[: need * d]}


@register
class Cascade3NoPEAttn(Op):
    name = "cascade3.nope_attn"
    stateful = True
    commit_on_moved_only = True
    commit_multi_order_independent = True

    def __init__(
        self,
        layer: int,
        qkv,
        out,
        *,
        heads: int = 32,
        kv_heads: int = 2,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        block_rows: int = 64,
        kernels=None,
    ):
        if heads % kv_heads != 0:
            raise ValueError(f"heads {heads} must be divisible by kv_heads {kv_heads}")
        self.layer = int(layer)
        self.qkv = qkv
        self.out = out
        self.hq = int(heads)
        self.hk = int(kv_heads)
        self.D = int(head_dim)
        self.rep = self.hq // self.hk
        self.scale = self.D ** -0.5
        self.dtype = dtype
        self.block_rows = int(block_rows)
        self.kernels = kernels

        li = self.layer
        self.k = f"k.{li}"
        self.v = f"v.{li}"
        self.cls_key = "attn"

    def weights(self) -> dict:
        out = {f"qkv.{k}": v for k, v in self.qkv.weights().items()}
        out.update({f"out.{k}": v for k, v in self.out.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        return StateDecl(views=(
            View(self.k, (self.hk, ROWS, self.D), self.dtype),
            View(self.v, (self.hk, ROWS, self.D), self.dtype),
        ))

    def columns(self) -> tuple:
        return ("slot", "ctl", "anc")

    def column(self, name: str):
        if name == "anc":
            from engine.methods.passes import stage

            return stage.Column("anc", stage.INT32, self.block_rows + 1, stage.anc_fill, partial=True, rows_only=True)
        return None

    def ctx_class(self, rows: int, cap: int) -> int:
        fn = getattr(self.kernels, "class_of", None) if self.kernels is not None else None
        if fn is not None:
            return int(fn(rows, cap))
        blocks = max(1, (max(1, int(rows)) + 2047) // 2048)
        return 1 << (blocks - 1).bit_length()

    def commit_step(self) -> Step:
        """Copy moved KV slots down to contiguous positions; no-op when `not cctx.moved`."""
        k_name, v_name = self.k, self.v
        kern = self.kernels
        kern_kv_commit = getattr(kern, "kv_commit_layers_multi", None) if kern is not None else None
        d_ok = (self.D % 8) == 0

        def run(cctx):
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            kc, vc = st[k_name], st[v_name]
            if (
                kern_kv_commit is not None
                and d_ok
                and kc.is_cuda
                and kc.dtype == torch.bfloat16
                and vc.dtype == torch.bfloat16
            ):
                kern_kv_commit([kc], [vc], [d["src"]], [d["dst"]], 1, 1)
                return
            for nm in (k_name, v_name):
                t = st[nm]
                t.index_copy_(1, d["dst"], t.index_select(1, d["src"]))

        return Step(
            self.name,
            f"{self.name}.commit",
            run,
            Props(True, "R", True),
            stateful=True,
            lanes="each",
            launches=("nope_gqa.kv_commit" if kern_kv_commit is not None else "index_copy",),
            scalars={"layer": self.layer},
        )

    def graph_safe(self, device) -> bool:
        """True when row/block attention on `device` is free of host synchronization."""
        if torch.device(device).type != "cuda":
            return True
        if self.kernels is None or self.dtype != torch.bfloat16:
            return False
        has_multi = (
            hasattr(self.kernels, "prep_multi")
            and hasattr(self.kernels, "attn_rows_multi")
            and self.D == 128
            and self.rep == 16
        )
        return has_multi or hasattr(self.kernels, "attn_rows")

    @classmethod
    def can_commit_layers_multi(cls, ops: list["Cascade3NoPEAttn"], entries: list[tuple]) -> bool:
        """Preflight eligibility check mirroring ALL `nope_gqa_kv_commit_layers_multi` checks without mutating state."""
        if not ops or not entries or len(entries) > 8:
            return False
        kern = ops[0].kernels
        fn = getattr(kern, "kv_commit_layers_multi", None) if kern is not None else None
        if fn is None:
            return False
        hk0, d0 = ops[0].hk, ops[0].D
        if (d0 % 8) != 0 or any(
            op.kernels is not kern or op.hk != hk0 or op.D != d0 or op.dtype != torch.bfloat16
            for op in ops
        ):
            return False
        dev0 = None
        for i0 in range(0, len(ops), 8):
            chunk_ops = ops[i0 : i0 + 8]
            for st, _, path in entries:
                L0_raw = getattr(st, "length", None)
                if L0_raw is None:
                    return False
                L0 = int(L0_raw)
                if L0 < 0:
                    return False
                max_r = -1
                if path:
                    p_ints = [int(r) for r in path]
                    if any(r < 0 for r in p_ints):
                        return False
                    max_r = max(p_ints)
                kc0 = st[chunk_ops[0].k]
                vc0 = st[chunk_ops[0].v]
                if dev0 is None:
                    dev0 = kc0.device
                k_s0, k_s1 = kc0.stride(0), kc0.stride(1)
                v_s0, v_s1 = vc0.stride(0), vc0.stride(1)
                for op in chunk_ops:
                    kc, vc = st[op.k], st[op.v]
                    if not (
                        kc.is_cuda and vc.is_cuda
                        and kc.device == dev0 and vc.device == dev0
                        and kc.dtype == torch.bfloat16 and vc.dtype == torch.bfloat16
                        and kc.dim() == 3 and vc.dim() == 3
                        and kc.shape[0] == hk0 and vc.shape[0] == hk0
                        and kc.shape[2] == d0 and vc.shape[2] == d0
                        and kc.stride(2) == 1 and vc.stride(2) == 1
                        and (kc.stride(0) % 8) == 0 and (kc.stride(1) % 8) == 0
                        and (vc.stride(0) % 8) == 0 and (vc.stride(1) % 8) == 0
                        and kc.stride(0) == k_s0 and kc.stride(1) == k_s1
                        and vc.stride(0) == v_s0 and vc.stride(1) == v_s1
                    ):
                        return False
                    if path:
                        cap = min(int(kc.shape[1]), int(vc.shape[1]))
                        if L0 + max_r >= cap or L0 + len(path) > cap:
                            return False
        return True

    @classmethod
    def _commit_layers_multi_unchecked(cls, ops: list["Cascade3NoPEAttn"], entries: list[tuple]) -> bool:
        kern = ops[0].kernels
        fn = kern.kv_commit_layers_multi

        p_lists = [[int(r) for r in path] for _, _, path in entries]
        moved_flags = [bool(n > 0 and any(p[j] != j for j in range(n))) for p in p_lists for n in (len(p),)]
        if not any(moved_flags):
            return True

        dev = entries[0][0][ops[0].k].device
        max_n = max((len(p) for p, mv in zip(p_lists, moved_flags) if mv), default=0)
        stage = _get_kv_commit_stage(dev, max_n)
        if stage["copied"] is not None:
            stage["copied"].synchronize()

        hbuf, dbuf, empty_i64 = stage["hbuf"], stage["dbuf"], stage["empty"]
        h_src_np = hbuf[0].numpy()
        h_dst_np = hbuf[1].numpy()
        E = len(entries)
        for e, ((st, _, _), p_list, mv) in enumerate(zip(entries, p_lists, moved_flags)):
            if mv:
                L0 = int(st.length)
                n = len(p_list)
                for j, r in enumerate(p_list):
                    h_src_np[e, j] = L0 + r
                    h_dst_np[e, j] = L0 + j
        dbuf[:, :E, :max_n].copy_(hbuf[:, :E, :max_n], non_blocking=True)
        if stage["copied"] is not None:
            stage["copied"].record()

        srcs: list[torch.Tensor] = []
        dsts: list[torch.Tensor] = []
        for e, (p_list, mv) in enumerate(zip(p_lists, moved_flags)):
            if mv:
                n = len(p_list)
                srcs.append(dbuf[0, e, :n])
                dsts.append(dbuf[1, e, :n])
            else:
                srcs.append(empty_i64)
                dsts.append(empty_i64)

        for i0 in range(0, len(ops), 8):
            chunk_ops = ops[i0 : i0 + 8]
            kcs: list[torch.Tensor] = []
            vcs: list[torch.Tensor] = []
            for op in chunk_ops:
                for st, _, _ in entries:
                    kcs.append(st[op.k])
                    vcs.append(st[op.v])
            fn(kcs, vcs, srcs, dsts, len(chunk_ops), E)
        return True

    @classmethod
    def commit_layers_multi(cls, ops: list["Cascade3NoPEAttn"], entries: list[tuple]) -> bool:
        """Batch-commit moved KV slots across attention layers x lanes via `nope_gqa_kv_commit_layers_multi`."""
        if not cls.can_commit_layers_multi(ops, entries):
            return False
        return cls._commit_layers_multi_unchecked(ops, entries)

    _commit_layers_multi_default = commit_layers_multi.__func__

    def _attend_rows_multi(self, parts, qkv: torch.Tensor) -> torch.Tensor | None:
        """Packed `Ptr8` multi-lane (E=1..8) SM121a NoPE GQA scatter + canonical split-K path."""
        kern = self.kernels
        if kern is None or not qkv.is_cuda or qkv.dtype != torch.bfloat16:
            return None
        prep_fn = getattr(kern, "prep_multi", None)
        rows_fn = getattr(kern, "attn_rows_multi", None)
        if prep_fn is None or rows_fn is None:
            return None
        E = len(parts)
        if not (1 <= E <= 8) or self.D != 128 or self.rep != 16:
            return None

        off = 0
        m_lens: list[int] = []
        for p in parts:
            m = int(p.M)
            if p.sl.start != off or p.sl.stop != off + m or p.sl.step not in (None, 1):
                return None
            m_lens.append(m)
            off += m
        M_tot = int(qkv.shape[0])
        if off != M_tot:
            return None
        qd = self.hq * self.D
        if M_tot == 0:
            return qkv.new_empty((0, qd))

        if qkv.stride(1) != 1 or (qkv.stride(0) % 8) != 0 or (qkv.data_ptr() % 16) != 0:
            qkv = qkv.contiguous()

        kcs = [p.state[self.k] for p in parts]
        vcs = [p.state[self.v] for p in parts]
        slots = [p.d["slot"] for p in parts]
        ctls = [p.d["ctl"] for p in parts]
        ancs = [p.d["anc"] for p in parts]

        prep_fn(qkv, kcs, vcs, slots, m_lens)

        q = qkv[:, :qd].view(M_tot, self.hq, self.D)
        max_cap = max(int(kc.shape[1]) for kc in kcs)
        spc_fn = getattr(kern, "subsegs_per_cta", None)
        spc = int(spc_fn(max_cap)) if spc_fn is not None else None

        ns = 1
        for p in parts:
            p_ns = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
            if p_ns is None:
                p_ns = self.ctx_class(p.state.length + int(p.M), max_cap)
            if int(p_ns) > ns:
                ns = int(p_ns)
        need_ns = self.ctx_class(max(int(p.state.length) + int(p.M) for p in parts), max_cap)
        if need_ns > ns:
            ns = need_ns

        # Single bounded preallocated split-K workspace shared across all 6 attention layers (CUDA-graph safe).
        ws_fn = getattr(kern, "get_workspace", None)
        bufs = (
            ws_fn(M_tot, ns, q.device)
            if ws_fn is not None
            else _get_fallback_splitk_workspace(q.device, M_tot, self.hq, ns, self.D)
        )
        out = torch.empty((M_tot, self.hq, self.D), dtype=q.dtype, device=q.device)
        rows_fn(q, kcs, vcs, ctls, ancs, m_lens, ns, bufs=bufs, out=out, subsegs_per_cta=spc)
        return out.reshape(M_tot, qd)

    def _attend_rows_lane(self, p, qkv_lane: torch.Tensor) -> torch.Tensor:
        d, st = p.d, p.state
        M = int(qkv_lane.shape[0])
        qd = self.hq * self.D
        kvd = self.hk * self.D
        q = qkv_lane[:, :qd].reshape(M, self.hq, self.D)
        k = qkv_lane[:, qd : qd + kvd].reshape(M, self.hk, self.D)
        v = qkv_lane[:, qd + kvd : qd + 2 * kvd].reshape(M, self.hk, self.D)

        slot = d["slot"].to(torch.long)
        kc, vc = st[self.k], st[self.v]
        kc.index_copy_(1, slot, k.transpose(0, 1))
        vc.index_copy_(1, slot, v.transpose(0, 1))

        kern_rows = getattr(self.kernels, "attn_rows", None) if self.kernels is not None else None
        if kern_rows is not None and q.is_cuda:
            ns = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
            if ns is None:
                ns = self.ctx_class(st.length + M, st.cap)
            ws_fn = getattr(self.kernels, "get_workspace", None)
            bufs = (
                ws_fn(M, int(ns), q.device)
                if ws_fn is not None
                else _get_fallback_splitk_workspace(q.device, M, self.hq, int(ns), self.D)
            )
            out = torch.empty((M, self.hq, self.D), dtype=q.dtype, device=q.device)
            kern_rows(q.contiguous(), kc, vc, d["ctl"], d["anc"], int(ns), bufs=bufs, out=out)
            return out.reshape(M, qd)

        ctl = d["ctl"]
        anc = d["anc"]
        out = torch.empty((M, self.hq, self.D), dtype=q.dtype, device=q.device)
        for m in range(M):
            vis_len = int(ctl[m, 0].item())
            block_start = int(ctl[m, 1].item())
            n_anc = max(1, vis_len - block_start)
            anc_slots = anc[m, :n_anc].to(torch.long)
            if block_start > 0:
                kall = torch.cat((kc[:, :block_start, :], kc.index_select(1, anc_slots)), dim=1)
                vall = torch.cat((vc[:, :block_start, :], vc.index_select(1, anc_slots)), dim=1)
            else:
                kall = kc.index_select(1, anc_slots)
                vall = vc.index_select(1, anc_slots)
            # Zero repeat_interleave: reshape query heads as [Hk, rep, 1, D] over [Hk, 1, Nk, D].
            qm = q[m].float().view(self.hk, self.rep, 1, self.D)
            km = kall.float().unsqueeze(1)
            vm = vall.float().unsqueeze(1)
            scores = torch.matmul(qm, km.transpose(-1, -2)) * self.scale
            probs = torch.softmax(scores, dim=-1)
            out[m] = torch.matmul(probs, vm).squeeze(2).view(self.hq, self.D).to(q.dtype)
        return out.reshape(M, qd)

    def _attend_chunk_lane(self, p, qkv_lane: torch.Tensor) -> torch.Tensor:
        st = p.state
        T = int(qkv_lane.shape[0])
        start = getattr(p, "start", None)
        L = int(st.length if start is None else start)
        qd = self.hq * self.D
        kvd = self.hk * self.D

        q = qkv_lane[:, :qd].reshape(T, self.hq, self.D)
        k = qkv_lane[:, qd : qd + kvd].reshape(T, self.hk, self.D)
        v = qkv_lane[:, qd + kvd : qd + 2 * kvd].reshape(T, self.hk, self.D)

        kc, vc = st[self.k], st[self.v]
        kc[:, L : L + T].copy_(k.transpose(0, 1))
        vc[:, L : L + T].copy_(v.transpose(0, 1))

        qh = q.transpose(0, 1).unsqueeze(0)          # [1, Hq, T, D]
        kh = kc[:, : L + T].unsqueeze(0)             # [1, Hk, L+T, D]
        vh = vc[:, : L + T].unsqueeze(0)             # [1, Hk, L+T, D]

        kern_chunk = getattr(self.kernels, "attn_chunk", None) if self.kernels is not None else None
        if kern_chunk is not None and q.is_cuda:
            o = kern_chunk(qh, kh, vh, prefix_len=L, scale=self.scale)
            if o is not None:
                return o[0].transpose(0, 1).reshape(T, qd)

        o = _sdpa_causal_gqa(qh, kh, vh, prefix_len=L, scale=self.scale)
        return o[0].transpose(0, 1).reshape(T, qd)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        qkv_s = self.qkv.bind(regime, device, rows)[0]
        out_s = self.out.bind(regime, device, rows)[0]
        is_chunk = regime == "chunk"
        has_kern_rows = self.kernels is not None and hasattr(self.kernels, "attn_rows")

        def core_rows(ctx, qkv):
            fast = self._attend_rows_multi(ctx.parts, qkv)
            if fast is not None:
                return fast
            if len(ctx.parts) == 1:
                return self._attend_rows_lane(ctx.parts[0], qkv)
            return torch.cat([self._attend_rows_lane(p, qkv[p.sl]) for p in ctx.parts], dim=0)

        def core_chunk(ctx, qkv):
            if len(ctx.parts) == 1:
                return self._attend_chunk_lane(ctx.parts[0], qkv)
            return torch.cat([self._attend_chunk_lane(p, qkv[p.sl]) for p in ctx.parts], dim=0)

        core_props = Props(False, "G", False) if is_chunk else Props(True, "R", not has_kern_rows)
        core = Step(
            self.name,
            f"{self.name}.core/{regime}",
            core_chunk if is_chunk else core_rows,
            core_props,
            stateful=True,
            lanes="each",
            launches=("cascade3.nope_attn.chunk" if is_chunk else "cascade3.nope_attn.rows",),
            scalars={"layer": self.layer, "heads": self.hq, "kv_heads": self.hk, "head_dim": self.D,
                     "block_rows": self.block_rows},
        )

        def run(ctx, n):
            return out_s(ctx, core(ctx, qkv_s(ctx, n)))

        return [
            composite(
                self.name,
                f"{self.name}/{regime}",
                run,
                (qkv_s, core, out_s),
                stateful=True,
                scalars={"layer": self.layer},
            )
        ]


__all__ = ["Cascade3NoPEAttn"]
