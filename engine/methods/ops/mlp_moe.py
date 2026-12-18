"""`mlp.moe`: a mixture-of-experts layer (ENG-498, R23; design 3.3, D52).

    MoE(route, experts, combine, shared=None, latent=None, join="add", post=None)

The steps, in the order every family runs them: the router (`route.topk`); the latent down projection where the
experts work on a latent (`latent=(down, up)`, two `linear`s); every (row, slot) pair through its expert
(`Experts`); the combine (`mlp.combine`); the latent up projection; the shared expert (an `mlp.dense`). The routed and
the shared outputs then join as the family joins them: "add" (their bf16 sum), "pair" (both handed to the residual's
close, which adds them in its launch), or the routed alone when there is no shared expert. `post`: a step on the
joined output (a norm). `combine=None`: the pairs' outputs, ids and weights are handed on unweighted, to a residual
whose close takes the combine into its launch (D7's absorb); a shared expert then rides in the bank as one more
expert, and there is no latent, shared op or post step.

`Experts(bank, rows=None, chunk=None, group_rows=64, clamp=None)`: the pairs' outputs yd [M S, H] fp32, unweighted, in
the pairs' order. An EXL3 bank (tools/fn_kernels `MoEBank`) takes the shared kernels, unchanged: rows on
`fn_kernels.moe_experts` (one row with the empty order: no sort), a chunk on `fn_prefill_kernels.moe_grouped` (its rows
a group, its clamp). Experts of another form take the family's kernels, handed in: `rows(n, ids, bank)` and
`chunk(n, ids, bank)`; a chunk of plain experts (`w13` [E, 2I, H], `w2` [E, H, I]) without one takes each expert once
over its rows on the library GEMM, the loop LFM2.5 and Flint run on a host.

`clamp`: one SwiGLU limit, the shared grouped kernel's (a bank's chunk: the gate to at most it, the up within it), or
the clamp pair (gate_max, up_lim): the gate|up products clamped between the two launches, the gate to at most
gate_max, the up to [-up_lim, up_lim]. A gate limit whose rounded SiLU is the up limit makes the pair the clamp after
the activation, min(silu(gate), up_lim) (tools/clamp_threshold.py finds it). The pair is handed to the family's pair
group as its last two arguments, `rows(n, ids, bank, gate_max, up_lim)` (and `chunk`); the shared kernels take no
pair, so without the group it is refused. A bank's chunk takes the `rows` group, unless a `chunk` of its own is
handed (one that is not `rows`: tools/k_moe_clamp.chunk, the pair on the shared prefill module's launches).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import Op, Props, Step, check_regime, composite
from engine.methods.ops.registry import register

JOINS = ("add", "pair")


def grouped_torch(n: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, E: int) -> torch.Tensor:
    """Plain experts of a chunk: each expert once over its rows (the library GEMM) -> yd [T S, H] fp32."""
    T, S = ids.shape
    I = w13.shape[1] // 2
    flat = ids.reshape(-1).long()
    yd = torch.empty(T * S, n.shape[1], dtype=torch.float32, device=n.device)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E).tolist()
    o = 0
    for ex, cnt in enumerate(counts):
        if not cnt:
            continue
        pairs = order[o:o + cnt]
        o += cnt
        x = n.index_select(0, pairs // S)
        gu = F.linear(x, w13[ex])
        yd[pairs] = F.linear(F.silu(gu[:, :I]) * gu[:, I:], w2[ex]).float()
    return yd


def _is_bank(bank) -> bool:
    from tools import fn_kernels as FK
    return isinstance(bank, FK.MoEBank)


@register
class Experts(Op):
    name = "mlp.experts"

    def __init__(self, bank, rows=None, chunk=None, group_rows: int = 64, clamp: float | tuple | None = None):
        if isinstance(clamp, (tuple, list)):
            clamp = tuple(float(x) for x in clamp)
            if len(clamp) != 2 or not clamp[1] > 0:
                raise ValueError(f"a clamp pair is (gate_max, up_lim), up_lim > 0: {clamp}")
        self.bank, self.rows, self.chunk, self.group_rows, self.clamp = bank, rows, chunk, int(group_rows), clamp

    def weights(self) -> dict:
        return {"bank": self.bank}

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        bank = self.bank
        pair = self.clamp if isinstance(self.clamp, tuple) else None
        if pair is not None:
            # the pair group in the place the family's kernels take today; a shared kernel's place refuses it
            plain_chunk = regime == "chunk" and not _is_bank(bank)
            # a bank's chunk takes a handed chunk= of its own (the pair on the shared prefill module's launches); a
            # chunk= that is the row group, or none, keeps the place it had
            bank_chunk = (regime == "chunk" and _is_bank(bank) and self.chunk is not None
                          and self.chunk is not self.rows)
            grp = (self.chunk if plain_chunk or bank_chunk else
                   None if _is_bank(bank) and regime == "chunk" and self.chunk is None else self.rows)
            if grp is None:
                raise ValueError(f"a clamp pair {pair} takes the family's pair group, handed in (rows=, and chunk= "
                                 "for a chunk): the shared kernels clamp gate and up by one limit or not at all")
            kind, props = (("chunk", Props(False, "G", False)) if plain_chunk else
                           ("chunk", Props(True, "R", False)) if bank_chunk else ("rows", Props(True, "R", False)))
            return [Step(self.name, f"{self.name}/{regime}", lambda ctx, n, ids: grp(n, ids, bank, *pair), props,
                         launches=(kind,),
                         scalars={"bank": type(bank).__name__, "group_rows": self.group_rows, "clamp": self.clamp})]
        if _is_bank(bank):
            if regime == "chunk" and self.chunk is None:
                from tools import fn_prefill_kernels as PK
                kw = {} if self.clamp is None else {"clamp": self.clamp}
                fn, kind, props = (lambda n, ids: PK.moe_grouped(n, ids, bank, rows=self.group_rows, **kw),
                                   "fn_prefill_kernels.moe_grouped", Props(True, "R", False))
            elif self.rows is None:
                from tools import fn_kernels as FK
                one = torch.empty(0, dtype=torch.int32, device=device) if device is not None else None

                def fn(n, ids, _one=[one]):
                    if n.shape[0] == 1 and _one[0] is None:
                        _one[0] = torch.empty(0, dtype=torch.int32, device=n.device)
                    return FK.moe_experts(n, ids, bank, order=_one[0] if n.shape[0] == 1 else None)
                kind, props = "fn_kernels.moe_experts", Props(True, "R", False)
            else:
                fn, kind, props = (lambda n, ids: self.rows(n, ids, bank)), "rows", Props(True, "R", False)
        elif self.rows is None and self.chunk is None:
            from engine.methods.formats.expert_bank import PlainMoEBank, bind_expert_bank
            from engine.methods.formats.mxfp4 import MXFP4MoEBank
            from tools.exl3_relu2 import Relu2Bank

            if isinstance(bank, (MXFP4MoEBank, PlainMoEBank, Relu2Bank)):
                ep = bind_expert_bank(bank, regime, device, rows)
                return [Step(self.name, f"{self.name}/{regime}", lambda ctx, n, ids: ep(n, ids), ep.props,
                             launches=ep.launches, scalars=ep.scalars)]
            if regime == "chunk":
                fn, kind = (lambda n, ids: grouped_torch(n, ids, bank.w13, bank.w2, bank.E)), "grouped_torch"
                props = Props(False, "G", False)
            else:
                raise ValueError(f"experts of a {type(bank).__name__}: the family's row kernel is handed in")
        elif regime == "chunk":
            if self.chunk is not None:
                fn, kind = (lambda n, ids: self.chunk(n, ids, bank)), "chunk"
            else:
                fn, kind = (lambda n, ids: grouped_torch(n, ids, bank.w13, bank.w2, bank.E)), "grouped_torch"
            props = Props(False, "G", False)
        else:
            if self.rows is None:
                raise ValueError(f"experts of a {type(bank).__name__}: the family's row kernel is handed in")
            fn, kind, props = (lambda n, ids: self.rows(n, ids, bank)), "rows", Props(True, "R", False)
        return [Step(self.name, f"{self.name}/{regime}", lambda ctx, n, ids: fn(n, ids), props, launches=(kind,),
                     scalars={"bank": type(bank).__name__, "group_rows": self.group_rows, "clamp": self.clamp})]


@register
class MoE(Op):
    name = "mlp.moe"

    def __init__(self, route, experts: Experts, combine, shared=None, latent: tuple | None = None, join: str = "add",
                 post=None, label: str = "", dual_input: bool = False, latent_norm=None):
        if join not in JOINS:
            raise ValueError(f"join {join!r}: one of {JOINS}")
        if combine is None and (shared is not None or latent is not None or post is not None or latent_norm is not None):
            raise ValueError("without a combine the pairs go to the residual's close: no latent, shared op or post")
        self.route, self.experts, self.combine, self.shared = route, experts, combine, shared
        self.latent, self.join, self.post, self.label = latent, join, post, label
        self.dual_input, self.latent_norm = bool(dual_input), latent_norm

    def weights(self) -> dict:
        out = {}
        for tag, op in (("route", self.route), ("experts", self.experts), ("shared", self.shared),
                        ("latent_norm", self.latent_norm), ("post", self.post)):
            if op is not None:
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        if self.latent is not None:
            for tag, op in zip(("down", "up"), self.latent):
                out.update({f"latent.{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def one(op):
            return op.bind(regime, device, rows)[0] if op is not None else None
        route, ex, comb = one(self.route), one(self.experts), one(self.combine) if self.combine is not None else None
        down, up = (one(self.latent[0]), one(self.latent[1])) if self.latent is not None else (None, None)
        lnorm = one(self.latent_norm)
        shared, post = one(self.shared), one(self.post)
        pair = self.join == "pair" and shared is not None
        dual = self.dual_input

        # When experts are block-invariant and row-cut in chunk regime (e.g. EXL3 / SM121a MXFP4 grouped),
        # keep any non-invariant auxiliary projections (BF16 F.linear route/latent/shared) partitioned per chunk
        # so the planner can still run the large expert bank ONCE across all chunks in a windowed pass!
        part_wrapped = False
        if regime == "chunk" and ex.props.block_invariant and ex.props.cut == "R":
            from engine.methods.passes.plan import _one, lane_mode

            def _part_if_needed(st):
                nonlocal part_wrapped
                if st is None or lane_mode(st) == "once":
                    return st
                part_wrapped = True

                def run_each(ctx, x, _st=st):
                    parts = ctx.parts
                    if len(parts) == 1:
                        return _st(ctx, x)
                    outs = [_st(_one(ctx, p), x[p.sl]) for p in parts]
                    if isinstance(outs[0], tuple):
                        return tuple(torch.cat([o[i] for o in outs]) for i in range(len(outs[0])))
                    return torch.cat(outs)

                return Step(
                    "lanes",
                    f"lanes/{st.name}",
                    run_each,
                    Props(True, "R", False),
                    launches=st.launches,
                    stateful=st.stateful,
                    lanes="each",
                    scalars=st.scalars,
                )

            route = _part_if_needed(route)
            down = _part_if_needed(down)
            up = _part_if_needed(up)
            shared = _part_if_needed(shared)
            post = _part_if_needed(post)

        def run(ctx, n):
            if dual:
                n_routed, n_shared = n if isinstance(n, tuple) else (n[:, 0], n[:, 1])
            else:
                n_routed = n_shared = n
            ids, wts = route(ctx, n_routed)
            z = down(ctx, n_routed) if down is not None else n_routed
            if comb is None:
                return ex(ctx, z, ids), ids, wts
            m = comb(ctx, ex(ctx, z, ids), ids, wts)
            if lnorm is not None:
                m = lnorm(ctx, m)
            if up is not None:
                m = up(ctx, m)
            if shared is None:
                y = m
            elif pair:
                return m, shared(ctx, n_shared)
            else:
                y = m + shared(ctx, n_shared)
            return post(ctx, y) if post is not None else y

        sc = {"label": self.label, "join": self.join, "latent": self.latent is not None}
        if dual:
            sc["dual_input"] = True
        if lnorm is not None:
            sc["latent_norm"] = True
        if part_wrapped:
            sc["partitioned_aux"] = True
        return [composite(self.name, f"{self.name}/{regime}", run, (route, down, ex, comb, lnorm, up, shared, post),
                          scalars=sc, props=Props(True, "R", False) if part_wrapped else None)]
