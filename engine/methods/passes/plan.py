"""The plan (ENG-504, R28b; design D2, D7, D9, D49, section 3.4): a description is compiled for a regime into a plan of
bound steps, and its digest stands for the passes in a fingerprint.

A description is data (D2):

    Site(op, open={...}, close={...}, pre=(...), observers=(...), sub=None, pre_seam={...})
        one sublayer op and the seam that joins it to the stream: the residual's arguments at this site's open (its
        norm, its mixer) and close (the next site's norm, a rank, an `absorb`), the pre-site ops that change the
        stream before it (a table lookup, image rows) and the residual's arguments for their seam steps (`pre_seam`:
        the plain stream's norm that makes the site's input again), the observers that read its input and output and
        write nothing;
        `sub`: in a prompt chunk the op takes a part's rows `sub` at a time (a stateless op: a stateful op's
        sub-batches are chunks of its state, so it takes its own as a bound scalar)
    Model(embed, residual, begin={...}, sites=[...], end={...}, head, pick, vocab, hidden, dtype, block_rows=32,
          chunk_rows=4096, chunk_parts=8)
        the whole forward: the embedding, the residual op and its begin and end arguments, the flat list of sites, the
        head and the pick; `block_rows`: the most rows a block takes, alone or with other lanes' blocks in one pass.
        The block plan is compiled at that width and the runtime admits no wider block, so every property the plan
        claims holds at every width it runs (a family's drafter cuts at it: `max_rows`). `chunk_rows`: the rows of a
        prompt chunk (the anchor grid of a family whose prompt contract is G, D5); `chunk_parts`: the most chunks one
        prompt pass takes (a window, a burst's round). The chunk plan is compiled at their product, the widest call a
        step that runs once over every part may see

`compile(model, regime, device, rows)` binds every op for the regime (one step a part, in the forward's order) and
decides the lane mode (D9) of each op's step (the embedding, each site's op and observers, the head): "once" over
every lane's rows when its steps that run once are block-invariant and R (their kernels give a row the bits of its
lone call), else "each", the whole step a lane at a time inside the same pass. A stateful op's core runs a lane at a
time inside its step either way. The residual's seam steps carry the stream between sites, so they cannot be cut a
lane at a time on their own: when one of them is not block-invariant and R in a regime (a torch hyper-connection on a
prompt chunk), the plan runs the whole forward a lane at a time instead (`seam` "each"). `joint` (the `joint_verify`
and `prefill_joint_ok` capabilities): the seam runs once and some op that reads weights (a site's op, the head) runs
once over every lane's rows, so a pass of several lanes saves reads. The plan runs (`run`) the forward's dataflow and
nothing else: every tensor operation is a step's (D49), and the fan-out of an "each" step is a step of its own
("lanes/<name>"), as is a site's sub-batching ("sub<N>/<name>").

The chunk regime: the head's step is its chunk outputs (each part's final rows, and its logits by its head mode) and
there is no pick. A call may hand `ctx.yield_`: it is called with the site's index after each site's close, where
the turn may go to another lane (D62: the pass keeps no value of a sequence outside its state and its own locals).

The digest (D49): the regime, the rows, and each step in order with its op, name, launches, bound scalars, properties,
lane mode and sub-steps. A pass edit then moves a family's fingerprint only when that family's plan changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import torch

from engine.methods.ops.base import Props, Step, check_regime


@dataclass
class Site:
    op: object
    open: dict = field(default_factory=dict)
    close: dict = field(default_factory=dict)
    pre: tuple = ()
    observers: tuple = ()
    sub: int | None = None
    pre_seam: dict = field(default_factory=dict)


@dataclass
class Model:
    embed: object
    residual: object
    sites: list
    head: object
    pick: object
    vocab: int
    hidden: int
    dtype: object = torch.bfloat16
    begin: dict = field(default_factory=dict)
    end: dict = field(default_factory=dict)
    block_rows: int = 32
    chunk_rows: int = 4096
    chunk_parts: int = 8

    def ops(self) -> list:
        """Every op whose state and columns the passes build, in the forward's order."""
        out = [self.embed]
        for s in self.sites:
            out += list(s.pre) + [s.op]
        return out + [self.head]

    def state_decls(self, cap: int) -> list:
        return [op.state(cap) for op in self.ops()]

    def scratch(self, cap: int) -> list:
        """The ops' scratch (name, shape, dtype), each name once in the order first declared: ops that declare one
        name share that buffer (an intra-call scratch of one shape, a layer's after another's). One name declared
        with two shapes or dtypes is refused."""
        out: dict = {}
        for d in self.state_decls(cap):
            for name, shape, dt in d.scratch:
                have = out.get(name)
                if have is None:
                    out[name] = (name, tuple(shape), dt)
                elif have[1:] != (tuple(shape), dt):
                    raise ValueError(f"the scratch {name!r} is declared as {have[1:]} and as {(tuple(shape), dt)}")
        return list(out.values())

    def rows_for(self, regime: str) -> int:
        return {"row": 1, "block": self.block_rows,
                "chunk": self.chunk_rows * self.chunk_parts}[check_regime(regime)]


@dataclass
class Bound:
    pre: list
    open: Step
    op: Step
    close: Step
    observers: list


def _walk(step: Step):
    yield step
    for s in step.subs:
        yield from _walk(s)


def lane_mode(step: Step) -> str:
    """D9: "once" when every step under it that runs once over all lanes' rows is block-invariant and R."""
    for s in _walk(step):
        if s.lanes == "once" and not s.stateful and not (s.props.block_invariant and s.props.cut == "R"):
            return "each"
    return "once"


def _one(ctx, part, rows=None):
    """A call's context narrowed to one lane (its rows from 0); `rows` (a, b): to that lane's rows a .. b, its staged
    columns narrowed and its first row moved with them (a sub-batch)."""
    import copy
    q = copy.copy(part)
    if rows is not None:
        a, b = rows
        q.d = {k: v[a:b] for k, v in part.d.items()}
        q.M = b - a
        q.start = getattr(part, "start", 0) + a
    q.sl = slice(0, q.M)
    sub = copy.copy(ctx)
    sub.parts = [q]
    return sub


def _slice_row_arg(x, sl):
    if torch.is_tensor(x):
        return x[sl]
    if isinstance(x, tuple):
        return tuple(_slice_row_arg(t, sl) for t in x)
    return x


def _fan_out(step: Step, nin: int) -> Step:
    """`step` a lane at a time: each lane's rows of its `nin` row inputs, its output rows put back in lane order."""
    def run(ctx, *a):
        parts = ctx.parts
        if len(parts) == 1:
            return step(ctx, *a)
        outs = []
        for p in parts:
            outs.append(step(_one(ctx, p), *[_slice_row_arg(x, p.sl) if i < nin else x
                                               for i, x in enumerate(a)]))
        if all(o is None for o in outs):
            return None
        return torch.cat(outs)
    return Step("lanes", f"lanes/{step.name}", run, step.props, launches=step.launches, stateful=step.stateful,
                lanes="each", subs=(step,))


def _sub(step: Step, rows: int) -> Step:
    """A stateless op's chunk step over each part's rows `rows` at a time, the pieces put back in order."""
    if step.stateful:
        raise ValueError(f"{step.name}: a stateful op's sub-batches are chunks of its state; it takes its own")

    def run(ctx, x):
        outs = []
        for p in ctx.parts:
            xp = x if len(ctx.parts) == 1 else _slice_row_arg(x, p.sl)
            for a in range(0, p.M, rows):
                b = min(a + rows, p.M)
                outs.append(step(_one(ctx, p, (a, b)), _slice_row_arg(xp, slice(a, b))))
        return outs[0] if len(outs) == 1 else torch.cat(outs)
    return Step("sub", f"sub{rows}/{step.name}", run, step.props, launches=step.launches, scalars={"rows": rows},
                lanes=step.lanes, subs=(step,))


class Plan:
    def __init__(self, regime: str, rows: int, embed: Step, begin: Step, sites: list, end: Step, head: Step,
                 pick: Step | None):
        self.regime, self.rows = regime, rows
        seam = [begin, end] + [x for b in sites for x in list(b.pre) + [b.open, b.close]]
        #: "each": a seam step is not block-invariant and R here, so the whole forward runs a lane at a time
        self.seam = "once" if all(lane_mode(st) == "once" for st in seam) else "each"
        self.lanes: list = []

        def mode(step, nin):
            m = lane_mode(step) if self.seam == "once" else "each"
            self.lanes.append((step.name, m))
            # a whole forward a lane at a time sees one lane: no step of it fans out on its own
            return step if m == "once" or self.seam == "each" else _fan_out(step, nin)
        embed = mode(embed, 0)
        weighty = []
        for b in sites:
            b.op = mode(b.op, 1)
            weighty.append(self.lanes[-1][1])
            b.observers = [mode(o, 2) for o in b.observers]
        head = mode(head, 1)
        weighty.append(self.lanes[-1][1])
        self.joint = self.seam == "once" and "once" in weighty
        self.embed, self.begin, self.sites, self.end, self.head, self.pick = embed, begin, sites, end, head, pick

    def steps(self) -> list:
        out = [self.embed, self.begin]
        for b in self.sites:
            out += list(b.pre) + [b.open, b.op] + list(b.observers) + [b.close]
        return out + [self.end, self.head] + ([self.pick] if self.pick is not None else [])

    def describe(self) -> dict:
        return {"regime": self.regime, "rows": self.rows, "seam": self.seam,
                "steps": [s.describe() for s in self.steps()]}

    def digest(self) -> str:
        got = getattr(self, "_digest", None)
        if got is None:
            got = self._digest = hashlib.sha256(json.dumps(self.describe(), sort_keys=True).encode()).hexdigest()
        return got

    def run(self, ctx) -> None:
        """The forward over the call's lanes: each lane's outputs in its buffers (rows: logits, greedy tokens, final
        rows; a chunk: its final rows and its head's logits). A seam that cannot run once: a lane at a time."""
        if self.seam == "each" and len(ctx.parts) > 1:
            for p in ctx.parts:
                self._run(_one(ctx, p))
            return
        self._run(ctx)

    def _run(self, ctx) -> None:
        yield_ = getattr(ctx, "yield_", None)
        cache_slabs = self.regime == "chunk" and len(ctx.parts) > 1
        exl3_mod = None
        if cache_slabs:
            from tools import exl3_linear as exl3_mod
        s = self.begin(ctx, self.embed(ctx))
        for k, b in enumerate(self.sites):
            for pre in b.pre:
                s = pre(ctx, s)
            x, carry, s = b.open(ctx, s)
            if exl3_mod is not None:
                exl3_mod.slab_cache_on()
                try:
                    y = b.op(ctx, x)
                finally:
                    exl3_mod.slab_cache_off()
            else:
                y = b.op(ctx, x)
            for ob in b.observers:
                ob(ctx, x, y)
            s = b.close(ctx, s, y, carry)
            if yield_ is not None:
                yield_(k)
        self.head(ctx, self.end(ctx, s))
        if self.pick is not None:
            self.pick(ctx)


def compile(model: Model, regime: str, device=None, rows: int | None = None) -> Plan:
    check_regime(regime)
    R = rows if rows is not None else model.rows_for(regime)
    res = model.residual
    chunk = regime == "chunk"

    def one(op):
        return op.bind(regime, device, R)[0]
    sites = []
    for s in model.sites:
        op = one(s.op)
        if chunk and s.sub:
            op = _sub(op, int(s.sub))
        sites.append(Bound([res.pre_step(regime, device, one(p), **s.pre_seam) for p in s.pre],
                           res.open_step(regime, device, **s.open),
                           op, res.close_step(regime, device, **s.close), [one(o) for o in s.observers]))
    head = model.head.chunk_outputs(device, R) if chunk else model.head.outputs(regime, device, R)
    pick = None if chunk else model.pick.outputs(regime, device, R)
    return Plan(regime, R, one(model.embed), res.begin_step(regime, device, **model.begin), sites,
                res.end_step(regime, device, **model.end), head, pick)


__all__ = ["Bound", "Model", "Plan", "Props", "Site", "compile", "lane_mode"]
