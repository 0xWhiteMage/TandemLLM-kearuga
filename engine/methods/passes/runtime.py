"""The runtime (ENG-504, R28c, R29a, R29b; design 3.5, D9, D49): a description's plans run over its states.

    rt = Runtime(model, device, max_len)
    st = rt.new_state(cap)                    the generic state the ops declare (engine/methods/passes/state.py)
    part = rt.stage(st, tokens, parents, key) a block's host work: its control columns into its row buffers (`key`
                                              names the buffers: a width, a lane's (slot, width), a joint pass's;
                                              their scratch tiles grown to the walk's saved slots, stage.py)
    rt.row_buffers(M, key)                    an M-row call's buffers by key. A key of a lane (slot 0's widths, a side
                                              slot's (tag, width), a joint pass's ("joint", j, width)) is a view of
                                              that lane's one slab at the widest block (`block_rows`), its SLOTS tiles
                                              sized up front for every DFS tree that wide (`SLOTS0`): a lane runs one
                                              width at a time, so its widths share the slab's bytes and pointers
    rt.lane_bytes(), rt.row_buffer_bytes()    a lane's slab and views as estimated; the row buffers held now
    rt.release_lanes(kind)                    the row buffers of the lanes of one kind ("joint": a self-check's)
    rt.rows(parts, write=False)               the staged rows of one or more lanes through the row pass: the steps
                                              that run once over every lane's rows do (their weights read once), the
                                              stateful cores a lane at a time; each lane's logits, greedy tokens and
                                              final rows land in its row buffers. `write`: a decode step, whose
                                              stateful ops advance the state in place. The caller moves the length.
    rt.decode(token, st), rt.verify(tokens, parents, st), rt.verify_multi([(tokens, parents, st)], keys=None)
                                              `inputs` ({name: rows}, a lane's 4th item in verify_multi): rows the
                                              call hands its ops (a draft head's: the main model's final rows),
                                              read as `part.rb["inputs"]`; a pass with inputs is not captured;
                                              `keys`: each lane's row buffers by the key its lone call stages into
                                              (None: the pass's own, ("joint", j, rows))
    rt.commit(st, path)                       keep a root path of the lane's last block: each op's commit step in the
                                              plan's order (window rows taken from the block, cache rows moved down,
                                              a matrix state walked over the path), then the length moved; captured
                                              with `graphs` for a lone block when every op's commit step can be
    rt.parked(st), rt.flush(st), rt.drop_parked(st)
                                              an op whose commit parks a path's rows for the state's next call (it
                                              walks them in first, `parks`): whether `st` has rows parked; walk them
                                              into the state now (before anything else reads the state: a snapshot, a
                                              tier, an image); forget them (the state was replaced or reset). False
                                              and nothing done for a model with no such op. Every pass on a state
                                              takes its parked rows in, and a commit on a state with rows still parked
                                              walks them in first

The prompt pass (ENG-506, R30; design 3.5, D5, D9, D21, D62):

    rt.prompt(st, tokens, head="last", chunk=None, window=1, yield_=None)
                                              a prompt of any length on the state at its length, in chunks of
                                              `chunk` rows (the model's `chunk_rows`, cut from the call's first row
                                              as every family's prefill cuts), `window` consecutive chunks a pass
                                              (layer-major, at most `chunk_parts`) where the chunk plan is joint; the
                                              logits of its last
                                              row ("last"), of every row of its last chunk ("all") or None ("none");
                                              the final rows of every chunk on the state (`st.hidden`)
    rt.prompts([(st, tokens)], head="last", chunk=None, yield_=None)
                                              a burst: round r takes every prompt's r-th chunk, in one pass where the
                                              chunk plan is joint (the joint prefill), else a prompt at a time
    rt.chunks([(st, tokens, head)], yield_=None)
                                              one pass over chunks: prompts of a burst, or consecutive chunks of one
                                              prompt (the same state again: each chunk starts where the one before it
                                              ends); each part's {"logits", "hidden"}; the lengths moved
    rt.prefill_joint_ok                       the chunk plan runs some op that reads weights once over every part

`yield_(site)` is called after each site of every pass: the turn may go to another lane there (D62). A chunk's
control columns are staged on the host like a block's (a chain: its window sources in closed form, no ancestors) into
the call's own buffers and copied in one launch a part.

One part and one row is a decode step, one part and M rows a verify block, several parts the joint pass (D9). A
lane's rows get the bits of its lone call: the steps that run once are block-invariant and R, and the plan runs the
others a lane at a time in the same pass. The runtime holds no value of a sequence after a call returns; everything a sequence owns is on its
state, everything a call needs on its row buffers. It computes nothing itself: staging fills host buffers, the plan
runs steps, and the copies of the control buffers to the device are the recorder's staging copies (D49).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from engine.methods.ops.base import SLOTS, Step
from engine.methods.passes import plan as P
from engine.methods.passes import stage as S
from engine.methods.passes.state import GenericState


@dataclass
class Part:
    state: object
    d: dict
    rb: dict
    M: int
    sl: slice
    cls: dict = field(default_factory=dict)
    key: object = None
    #: the position of the part's first row (a chunk of a window: past the earlier chunks of the same state)
    start: int = 0


@dataclass
class Ctx:
    regime: str
    parts: list
    write: bool = False
    trace: object = None
    #: called with a site's index after its close (a prompt pass), or None
    yield_: object = None
    #: optional chunk-boundary recurrent-section snapshot callback `(part, section_names, state)`
    snap: object = None


@dataclass
class CommitCtx:
    """What an op's commit step reads: the lane's state, the block's row buffers, the commit's device columns
    ("idx" the path's rows, "src" their cache rows, "dst" where they go, an op's own), the path's length, whether any
    row of it moves."""
    state: object
    rb: dict
    d: dict
    n: int
    moved: bool
    trace: object = None


class Runtime:
    def __init__(self, model: P.Model, device="cuda", max_len: int = 32768):
        from engine.methods.execution import bind
        self.backend = bind(device)
        self.model, self.device, self.max_len = model, self.backend.device, int(max_len)
        self.plans = {r: P.compile(model, r, self.device) for r in ("row", "block")}
        self.cols = S.columns(model.ops())
        self.ccols = S.columns(model.ops(), chunk=True)
        self.classed = [op for op in model.ops() if hasattr(op, "ctx_class")]
        self.committers = [op for op in model.ops() if hasattr(op, "commit_step")]
        #: the ops whose commit parks a path's rows for the next call (`flush_step`, `drop_step`)
        self.parkers = [op for op in self.committers if getattr(op, "parks", False)]
        #: a commit is captured only when every op's commit step can be (`commit_graph`, default true)
        self.commit_graph = all(getattr(op, "commit_graph", True) for op in self.committers)
        self._ccols = _commit_columns(self.committers)
        #: the ops' scratch, and whether an entry has a slot axis (then a block's walk counts its saved slots)
        self._scratch = model.scratch(self.max_len)
        self.slotted = any(SLOTS in shape for _, shape, _ in self._scratch)
        self._rb: dict = {}
        #: each lane's slab (stage.lane_backing) and the keys whose buffers are views of it
        self._lanes: dict = {}
        self._lane_keys: dict = {}
        #: lanes whose slab's tiles grew (a walk past SLOTS0): the next captured pass on one drops its cache whole
        self._regrown: set = set()
        #: the tiles a lane's slab holds from the start: a DFS tree of R rows saves a tile at a row with two children
        #: or more, so at most (R - 1) // 2 (tools/fn_seq_kernels `tree_ctl`); none without a slot axis
        self.slots0 = max(16, (model.block_rows + 1) // 2) if self.slotted else 0
        self._cb: dict = {}
        self._join = Step("prompt", "prompt.hidden", lambda ctx, xs: torch.cat(xs), launches=("cat",))

    def plan(self, regime: str) -> P.Plan:
        """A regime's plan; the chunk plan is compiled at its first use (a device without a family's prompt kernels
        serves blocks all the same)."""
        got = self.plans.get(regime)
        if got is None:
            got = self.plans[regime] = P.compile(self.model, regime, self.device)
        return got

    # ------------------------------------------------------------------ state and buffers
    def new_state(self, cap: int | None = None, paged: bool = False, owner=None) -> GenericState:
        cap = cap or self.max_len
        return GenericState(self.model.state_decls(cap), cap, self.device, paged=paged, owner=owner)

    @staticmethod
    def lane_of(key, M: int):
        """The lane whose slab a row-buffer key's buffers view: slot 0's width (an int), a side slot's (tag, width),
        a joint pass's ("joint", j, width); None for any other key (buffers of its own)."""
        if isinstance(key, bool):
            return None
        if isinstance(key, int):
            return ("main",) if key == M else None
        if isinstance(key, tuple):
            if len(key) == 3 and key[0] == "joint" and key[2] == M:
                return ("joint", key[1])
            if len(key) == 2 and isinstance(key[1], int) and not isinstance(key[1], bool) and key[1] == M:
                return ("lane", key[0])
        return None

    def row_buffers(self, M: int, key=None, slots: int = 0) -> dict:
        """The buffers of an M-row call by `key`, made at its first use; `slots`: the tiles the call's walk saves (the
        scratch's SLOTS entries hold that many, grown when a later walk saves more, at least one). A lane's key
        views the lane's slab (`lane_of`), which holds `slots0` tiles from the start."""
        key = M if key is None else key
        rb = self._rb.get(key)
        lane = self.lane_of(key, M) if M <= self.model.block_rows else None
        if rb is None:
            m = self.model
            if lane is None:
                rb = self._rb[key] = S.row_buffers(self.cols, M, self.device, m.vocab, m.hidden, m.dtype,
                                                   self._scratch, slots)
                return rb
            back = self._lanes.get(lane)
            if back is None:
                back = self._lanes[lane] = S.lane_backing(m.block_rows, self.device, m.vocab, m.hidden, m.dtype,
                                                          self._scratch, max(self.slots0, slots))
                self._lane_keys[lane] = []
            elif slots > back["slots"]:
                self._grow(lane, slots)
            rb = self._rb[key] = S.lane_view(self.cols, M, self.device, back, self._scratch)
            self._lane_keys[lane].append(key)
        elif slots > rb["slots"]:
            if lane is not None and lane in self._lanes:
                self._grow(lane, slots)
            else:
                S.fit_slots(rb, self._scratch, slots)
        return rb

    def _grow(self, lane, slots: int) -> None:
        """A walk saves more tiles than the lane's slab holds (never a DFS tree within `slots0`): the slab grown, every
        view of the lane rebound, and the lane marked so its next captured pass drops the cache whole."""
        back = self._lanes[lane]
        if S.grow_backing(back, self._scratch, slots):
            for k in self._lane_keys[lane]:
                S.refit_view(self._rb[k], back, self._scratch)
            self._regrown.add(lane)

    def lane_bytes(self) -> int:
        """A lane's row buffers once it has run every width: its slab once, each width's control image."""
        m = self.model
        return S.lane_bytes(self.cols, m.block_rows, m.vocab, m.hidden, m.dtype, self._scratch, self.slots0)

    def row_buffer_bytes(self, device_type: str | None = None) -> int:
        """The bytes every row buffer holds now (slabs, views' own tensors, workspaces), each storage once;
        `device_type` ("cuda", "cpu"): only storages on that device."""
        seen, total, todo = set(), 0, list(self._rb.values()) + list(self._lanes.values())
        while todo:
            o = todo.pop()
            if torch.is_tensor(o):
                if device_type is not None and o.device.type != device_type:
                    continue
                st = o.untyped_storage()
                k = (st.data_ptr(), o.device.type) if st.data_ptr() else ("id", id(st))
                if k not in seen:
                    seen.add(k)
                    total += st.nbytes()
            elif isinstance(o, dict):
                todo += list(o.values())
            elif isinstance(o, (list, tuple)):
                todo += list(o)
        return total

    def release_lanes(self, kind: str) -> int:
        """Forget the row buffers of every lane of `kind` (a lane's first item: "joint" for a self-check's joint
        lanes) and the keys that viewed them. Returns the lanes released."""
        gone = [lane for lane in self._lanes if lane[0] == kind]
        for lane in gone:
            for k in self._lane_keys.pop(lane, ()):
                self._rb.pop(k, None)
            self._lanes.pop(lane, None)
            self._regrown.discard(lane)
        for k in [k for k in self._rb if isinstance(k, tuple) and k and k[0] == kind]:
            self._rb.pop(k, None)
        return len(gone)

    def plan_digest(self, regime: str) -> str:
        return self.plan(regime).digest()

    # ------------------------------------------------------------------ rows
    def stage(self, st, tokens, parents, key=None, trace=None, inputs=None) -> Part:
        M = len(tokens)
        if M > self.model.block_rows:
            raise ValueError(f"a block of {M} rows: the row pass takes {self.model.block_rows} at most (the width "
                             "its block plan is compiled for)")
        w = S.walk(tokens, parents, st.length, getattr(st, "delta", 0))
        rb = self.row_buffers(M, key, S.saved_slots(w) if self.slotted else 0)
        if trace is not None:
            trace.control(rb["hbuf"], rb["dbuf"])
        S.stage(rb, self.cols, w)
        rb["inputs"] = dict(inputs or {})
        st.block = (w.tokens, w.parents, w.paths, M if key is None else key)
        cls = {op.cls_key: op.ctx_class(st.length + M, st.cap) for op in self.classed}
        return Part(st, rb["d"], rb, M, slice(0, M), cls, M if key is None else key, st.length)

    def rows(self, parts: list, write: bool = False, trace=None, graphs=None) -> None:
        r0 = 0
        for p in parts:
            p.sl = slice(r0, r0 + p.M)
            r0 += p.M
        plan = self.plans["row" if r0 == 1 else "block"]
        if len(parts) > 1 and r0 > self.model.block_rows:
            raise ValueError(f"a joint pass of {r0} rows: at most {self.model.block_rows}")
        ctx = Ctx("row" if r0 == 1 else "block", parts, write, trace)
        if graphs is None or trace is not None or any(p.rb.get("inputs") for p in parts):
            plan.run(ctx)
        else:
            from engine.methods.passes import graphs as G
            if self._regrown:
                hit = {self.lane_of(p.key, p.M) for p in parts} & self._regrown
                if hit:
                    # the lane's tiles are new tensors: its graphs keyed by the old count are never replayed again,
                    # so the cache goes whole (never one graph of a set: SPD-223)
                    from engine import capture_lock
                    self._regrown -= hit
                    with capture_lock.GUARD:
                        graphs.drop()
                        self.backend.trim()
                        capture_lock.graphs_reset()
            graphs.run(G.key(plan, parts, write), lambda: plan.run(ctx), [p.state for p in parts])
        self._taken_in(parts)

    def _sync(self) -> None:
        self.backend.sync(stream=True)

    @torch.no_grad()
    def decode(self, token: int, st, key=None, trace=None, graphs=None, inputs=None) -> dict:
        """One decode token at the state's length: the stateful ops advance in place; the caller moves the length."""
        part = self.stage(st, [int(token)], [-1], key, trace, inputs)
        self.rows([part], write=True, trace=trace, graphs=graphs)
        self._sync()
        return part.rb

    @torch.no_grad()
    def verify(self, tokens, parents, st, key=None, trace=None, graphs=None, inputs=None) -> dict:
        """A block in DFS pre-order at the state's length: every row's logits; nothing kept until `commit`."""
        part = self.stage(st, tokens, parents, key, trace, inputs)
        self.rows([part], trace=trace, graphs=graphs)
        self._sync()
        return part.rb

    @torch.no_grad()
    def verify_multi(self, items: list, trace=None, keys=None) -> list:
        """The blocks of several lanes [(tokens, parents, state)] in one pass: each lane's rows its lone verify's.
        `keys`: a row-buffer key a lane (its lone call's, so what the pass leaves there lives until that lane's next
        call); None: the pass's own buffers, ("joint", j, rows)."""
        if keys is not None and len(keys) != len(items):
            raise ValueError(f"{len(keys)} row-buffer keys for {len(items)} lanes")
        parts = [self.stage(it[2], it[0], it[1], ("joint", j, len(it[0])) if keys is None else keys[j], trace,
                            it[3] if len(it) > 3 else None)
                 for j, it in enumerate(items)]
        self.rows(parts, trace=trace)
        self._sync()
        return [p.rb for p in parts]

    # ------------------------------------------------------------------ the prompt pass (R30)
    @property
    def prefill_joint_ok(self) -> bool:
        return self.plan("chunk").joint

    @torch.no_grad()
    def chunks(self, items: list, yield_=None, trace=None, snap=None) -> list:
        """One pass over chunks [(state, tokens, head)]: each part starts where its state's earlier part of the call
        ends. Returns each part's {"logits", "hidden"}; every state's length moves by its rows."""
        plan = self.plan("chunk")
        if len(items) > self.model.chunk_parts:
            raise ValueError(f"{len(items)} chunks in one pass: at most {self.model.chunk_parts} (the chunk plan's width)")
        if sum(len(t) for _, t, _ in items) > plan.rows:
            raise ValueError(f"a prompt pass of {sum(len(t) for _, t, _ in items)} rows: at most {plan.rows}")
        moved: dict = {}
        parts, r0 = [], 0
        for j, (st, toks, head) in enumerate(items):
            M = len(toks)
            if not M:
                raise ValueError("an empty chunk")
            start = st.length + moved.get(id(st), 0)
            if start + M > st.cap:
                raise ValueError(f"{start + M} rows exceed the state's capacity {st.cap}")
            moved[id(st)] = moved.get(id(st), 0) + M
            # the call's own control image (not the runtime's: a pass that yields may meet another lane's prompt)
            kb = S.chunk_buffers(self.ccols, M, self.device)
            if trace is not None:
                trace.control(kb["hbuf"], kb["dbuf"])
            S.stage(kb, self.ccols, S.chain(toks, start, getattr(st, "delta", 0)))
            rb = {"head": head, "hidden": None, "logits": None, "control": kb}
            parts.append(Part(st, kb["d"], rb, M, slice(r0, r0 + M), {}, ("chunk", j), start))
            r0 += M
        plan.run(Ctx("chunk", parts, True, trace, yield_, snap))
        self._taken_in(parts)
        lengths = {}
        for p in parts:
            lengths[id(p.state)] = (p.state, max(lengths.get(id(p.state), (None, 0))[1], p.start + p.M))
        for st, end in lengths.values():
            st.length = end
        self._sync()
        return [{"logits": p.rb["logits"], "hidden": p.rb["hidden"]} for p in parts]

    def _hidden(self, rows: list, trace=None):
        return rows[0] if len(rows) == 1 else self._join(Ctx("chunk", [], trace=trace), rows)

    def _cuts(self, n: int, chunk: int | None) -> list:
        c = int(chunk or self.model.chunk_rows)
        return [(a, min(a + c, n)) for a in range(0, n, c)]

    @torch.no_grad()
    def prompt(self, st, tokens, head: str = "last", chunk: int | None = None, window: int = 1, yield_=None,
               trace=None):
        """A prompt on the state: its last chunk's logits by `head`, every chunk's final rows on `st.hidden`."""
        toks = [int(t) for t in (tokens.view(-1).tolist() if torch.is_tensor(tokens) else tokens)]
        if not toks:
            raise ValueError("an empty prompt")
        cuts = self._cuts(len(toks), chunk)
        w = min(max(1, int(window)), self.model.chunk_parts) if self.prefill_joint_ok else 1
        rows, out = [], None
        for g in range(0, len(cuts), w):
            group = cuts[g:g + w]
            last = g + w >= len(cuts)
            res = self.chunks([(st, toks[a:b], head if last and k == len(group) - 1 else "none")
                               for k, (a, b) in enumerate(group)], yield_, trace)
            rows += [r["hidden"] for r in res]
            out = res[-1]["logits"]
        st.hidden = self._hidden(rows, trace)
        return out

    @torch.no_grad()
    def prompts(self, items: list, head: str = "last", chunk: int | None = None, yield_=None, trace=None) -> list:
        """A burst [(state, tokens)]: round r passes every prompt's r-th chunk together where the chunk plan is joint,
        else each prompt alone. Each prompt's last chunk's logits by `head`; its final rows on its state."""
        if not self.prefill_joint_ok or len(items) == 1:
            return [self.prompt(st, toks, head, chunk, 1, yield_, trace) for st, toks in items]
        seqs = [(st, [int(t) for t in (t_.view(-1).tolist() if torch.is_tensor(t_) else t_)]) for st, t_ in items]
        if len({id(st) for st, _ in seqs}) != len(seqs):
            raise ValueError("a burst's prompts are on states of their own")
        cuts = [self._cuts(len(t), chunk) for _, t in seqs]
        rows: list = [[] for _ in seqs]
        outs: list = [None] * len(seqs)
        P_ = self.model.chunk_parts
        for r in range(max(len(c) for c in cuts)):
            live = [i for i, c in enumerate(cuts) if r < len(c)]
            for g in range(0, len(live), P_):
                grp = live[g:g + P_]
                res = self.chunks([(seqs[i][0], seqs[i][1][cuts[i][r][0]:cuts[i][r][1]],
                                    head if r == len(cuts[i]) - 1 else "none") for i in grp], yield_, trace)
                for i, x in zip(grp, res):
                    rows[i].append(x["hidden"])
                    if r == len(cuts[i]) - 1:
                        outs[i] = x["logits"]
        for (st, _), rs in zip(seqs, rows):
            st.hidden = self._hidden(rs, trace)
        return outs

    # ------------------------------------------------------------------ commit (R29b)
    def _commit_buffers(self, key: tuple) -> dict:
        cb = self._cb.get(key)
        if cb is not None:
            return cb
        n = key[1]
        sizes = [("idx", n), ("src", n), ("dst", n)] + [(c[0], c[1]) for c in self._ccols]
        tot = sum(w for _, w in sizes)
        hbuf = torch.zeros(tot, dtype=torch.int64, pin_memory=self.backend.pinned)
        dbuf = torch.zeros(tot, dtype=torch.int64, device=self.device)

        def views(b):
            out, k = {}, 0
            for name, w in sizes:
                out[name] = b[k:k + w]
                k += w
            return out
        copied = S._event(self.device)
        copied.record()
        cb = self._cb[key] = {"hbuf": hbuf, "dbuf": dbuf, "h": views(hbuf), "d": views(dbuf), "copied": copied}
        return cb

    @torch.no_grad()
    def commit(self, st, path: list, trace=None, graphs=None) -> None:
        """Keep the rows `path` (row 0 first, each the next one's parent) of the lane's last block."""
        tokens, parents, paths, rbkey = st.block
        path = [int(r) for r in path]
        if path and (path[0] != 0 or any(parents[b] != a for a, b in zip(path, path[1:]))):
            raise ValueError(f"{path} is not a root path of the last block")
        n = len(path)
        if n and self.parked(st):
            self.flush(st, trace)
        if n:
            moved = any(path[j] != j for j in range(n))
            # Independent commit control buffers per fixed lane (`rbkey`) avoid cross-lane `copied.synchronize()` waits.
            lane = self.lane_of(rbkey, len(tokens))
            cap_ok = lane is not None and lane[0] == "main"
            cb = self._commit_buffers((rbkey if lane is not None and lane[0] in ("main", "lane") else len(tokens), n, moved))
            if trace is not None:
                trace.control(cb["hbuf"], cb["dbuf"])
            cb["copied"].synchronize()
            h, L = cb["h"], st.length
            h["idx"].numpy()[:] = path
            h["src"].numpy()[:] = [L + r for r in path]
            h["dst"].numpy()[:] = L + np.arange(n)
            for name, _, fill in self._ccols:
                h[name].numpy()[:] = fill(path)
            cb["dbuf"].copy_(cb["hbuf"], non_blocking=True)
            cb["copied"].record()
            cctx = CommitCtx(st, self._rb[rbkey], cb["d"], n, moved, trace)
            steps = self._commit_steps()

            def run():
                for step in steps:
                    step(cctx)
            if graphs is None or trace is not None or not self.commit_graph:
                run()
            else:
                if cap_ok:
                    graphs.run(("commit", rbkey, n, moved, id(st), cctx.rb["slots"]), run, [st])
                else:
                    run()
            if self.parkers:
                st.parked = n
        st.length += n

    @torch.no_grad()
    def commit_multi(self, items: list, trace=None, graphs=None) -> None:
        """Batch-commit multiple lanes `[(st, path)]` (or `[(st, path, lane_gc)]`), coalescing ops that
        implement `commit_layers_multi` when all other committers are no-ops for that lane's `moved` flag."""
        if not items:
            return
        norm_items = []
        for it in items:
            if len(it) == 3:
                st, path, gc = it
            else:
                st, path, gc = it[0], it[1], graphs
            norm_items.append((st, [int(r) for r in path], gc))

        # Fast-path eligibility: trace off, no parkers, and at least one committer supports `commit_layers_multi`.
        multi_ops = [op for op in self.committers if hasattr(type(op), "commit_layers_multi")]
        if trace is not None or self.parkers or not multi_ops or len(norm_items) < 2:
            for st, path, gc in norm_items:
                self.commit(st, path, trace=trace, graphs=gc)
            return

        # Pre-check which committers are no-ops when `not moved`.
        other_ops = [op for op in self.committers if not hasattr(type(op), "commit_layers_multi")]
        all_other_moved_only = all(getattr(op, "commit_on_moved_only", False) for op in other_ops)

        batchable = []
        fallback = []
        for st, path, gc in norm_items:
            tokens, parents, paths, rbkey = st.block
            if path and (path[0] != 0 or any(parents[b] != a for a, b in zip(path, path[1:]))):
                raise ValueError(f"{path} is not a root path of the last block")
            n = len(path)
            if n == 0:
                continue
            moved = any(path[j] != j for j in range(n))
            can_batch = (
                (not other_ops or (not moved and all_other_moved_only))
                and n <= 32
                and max(path) < 256
            )
            if can_batch:
                batchable.append((st, self._rb[rbkey], path, gc))
            else:
                fallback.append((st, path, gc))

        if len(batchable) >= 2:
            # Group consecutive multi-layer ops by class (preserving plan order).
            op_groups = []
            for op in multi_ops:
                if op_groups and op_groups[-1][0] is type(op):
                    op_groups[-1][1].append(op)
                else:
                    op_groups.append((type(op), [op]))
            for i0 in range(0, len(batchable), 8):
                chunk = batchable[i0 : i0 + 8]
                entries = [(st, rb, path) for st, rb, path, _ in chunk]
                ok = True
                for op_cls, ops_list in op_groups:
                    if not op_cls.commit_layers_multi(ops_list, entries):
                        ok = False
                        break
                if ok:
                    for st, _, path, _ in chunk:
                        st.length += len(path)
                else:
                    for st, _, path, gc in chunk:
                        self.commit(st, path, trace=trace, graphs=gc)
        else:
            for st, _, path, gc in batchable:
                fallback.append((st, path, gc))

        for st, path, gc in fallback:
            self.commit(st, path, trace=trace, graphs=gc)

    # ------------------------------------------------------------------ parked rows
    def parked(self, st) -> bool:
        """`st` has rows a commit parked for its next call (the state's own count, read on the host)."""
        return bool(self.parkers) and getattr(st, "parked", 0) > 0

    @torch.no_grad()
    def flush(self, st, trace=None) -> None:
        """Walk `st`'s parked rows into its state now: each parking op's flush step, in the plan's order."""
        if not self.parked(st):
            return
        cctx = CommitCtx(st, {}, {}, int(st.parked), False, trace)
        for step in self._park_steps()[0]:
            step(cctx)
        st.parked = 0
        self._sync()

    @torch.no_grad()
    def drop_parked(self, st, trace=None) -> None:
        """Forget `st`'s parked rows (its state was replaced or reset): each parking op's count zeroed."""
        if not self.parkers:
            return
        cctx = CommitCtx(st, {}, {}, 0, False, trace)
        for step in self._park_steps()[1]:
            step(cctx)
        st.parked = 0

    def _park_steps(self) -> tuple:
        got = getattr(self, "_psteps", None)
        if got is None:
            got = self._psteps = ([op.flush_step() for op in self.parkers], [op.drop_step() for op in self.parkers])
        return got

    def _taken_in(self, parts) -> None:
        """A pass took its states' parked rows in (each parking op walks them in at its lane's entry)."""
        if self.parkers:
            for p in parts:
                p.state.parked = 0

    def _commit_steps(self) -> list:
        got = getattr(self, "_csteps", None)
        if got is None:
            got = self._csteps = [op.commit_step() for op in self.committers]
        return got


def _commit_columns(ops) -> list:
    """The commit columns the ops define (`commit_columns()` -> [(name, width, fill(path))]), each once."""
    got: dict = {}
    for op in ops:
        for name, width, fill in (op.commit_columns() if hasattr(op, "commit_columns") else ()):
            k = (name, int(width), getattr(fill, "__qualname__", repr(fill)))
            have = got.get(name)
            if have is not None and have[0] != k:
                raise ValueError(f"the commit column {name!r} is defined twice, differently")
            got.setdefault(name, (k, (name, int(width), fill)))
    return [v[1] for v in got.values()]
