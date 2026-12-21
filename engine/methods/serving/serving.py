"""The generic serving object (D54, D55): one sequence slot over a description's `Runtime`, in the server's engine
interface. It names no family: what differs between models is the `Family` record a description hands in
(engine/methods/serving/build.py) and the plans the runtime runs.

    Serving(rt, max_len, family, cfg, lane=None)
    JointServing(...)       the same object with the joint pass (D4b): `forward_tree_multi`, `commit_tree_multi` and
                            `joint_policy`, for a family that declares `caps.joint_verify`
    serving_class(family)   the class a family's record builds (build.py, a side slot)

    fn          the shared `Runtime` (the slots of one model share it and its weights)
    st, state   the slot's `GenericState` (paged through the KV pool when the server opened one)
    kv          the length (a pending chain counted, nothing committed by a read), the window, the pages
    lane        None for slot 0, a side slot's tag: its row buffers are keyed (tag, rows), slot 0's by rows

A request's images (`mm`, set by the server: engine/vision.py `MMContext` or a tower's own context with its `n`,
`spans`, `embeds`, `pos3`, `axes`) go onto the state, where a description's image op reads them
(engine/methods/ops/image_rows.py, `part.state.mm`). A pass at or past the prompt's rows gets none (its rows are
text at index + `pos_delta`); a pass that starts inside the prompt and runs past it gets the context with those rows
added as text at index + `pos_delta` (`_Covered`), so every prompt chunk of the request, a hidden forward after it
and a later turn's rows included, lies inside the context it reads. A one-row pass inside the prompt is a prompt
chunk, never a decode step (decode rows are text). A description without an image op refuses a pass with images.

Pending work has two levels: a chain block whose commit waits (`forward_block`, landed by `rollback_to`,
`trim_pending`, `settle` or the next pass) and the rows a parking op's commit left for the state's next pass
(`Runtime.parked`; every pass takes them in). `settle()` lands both, so the sections a tier copies are the
sequence's whole; `discard_pending()` drops both. The hot verbs land the chain only and leave parked rows to
their pass. Every pass commits its pool pages first: its rows plus `CAPTURE_ROWS`, at least the ops' largest
read floor, capped at the window. Verbs the object does not offer are absent (engine/methods/serving/protocol.py).

Method code: it chooses how a slot is built, never how a row is computed, so it is in no manifest.
"""

from __future__ import annotations

import itertools
import time

import torch

from engine.methods.ops.image_rows import ImageRows
from engine.methods.passes.graphs import CAPTURE_ROWS, GraphCache
from engine.methods.passes.stage import scratch_bytes
from engine.methods.side_slot import ensure_rows, lane_drafter, side_slot_bytes
from engine.models.adapter import CostModel
from engine.models.graph_set import GraphSet

_LANES = itertools.count(1)

#: the prefill workspace's prices (`Serving._workspace_rows`), the shared engine's for every family that gives none
GIB = 1 << 30
WS_FLOOR_1 = int(0.75 * GIB)        # a resumed chunk or less, at least (SRV-773)
WS_LINE_FLOOR = int(2.25 * GIB)     # a cold prompt or a forward past one chunk, at least
WS_CHUNK_BASE = int(0.50 * GIB)     # a chunk's base
WS_CHUNK_ROW = 384 * 1024           # a chunk row's activations (0.5 + 1.5 GiB at 4,096 rows)
CTX_META_ROW = 2048                 # a context row's metadata (block-indexer scores, page tables): 0.5 GiB at 262k
WS_CAP_BASE = int(4.5 * GIB)        # the cap, before an e4m3 cache's widened context rows


class _KV:
    """The `kv` the server reads. Zero starts a new sequence in place; any other length keeps the views' rows by
    length (the sections are the caller's to write first) and drops a pending chain, not parked rows."""

    def __init__(self, serving: "Serving"):
        self._s = serving

    @property
    def pages(self):
        return self._s.st.pages

    def ensure(self, rows: int) -> None:
        """The pool's pages for rows [0, rows) and the margin a pass needs, before the caller's pass."""
        self._s._ensure(rows)

    @property
    def length(self) -> int:
        # read by other threads too (the health report, the slot placement): it never commits
        s = self._s
        return s.st.length + (s._chain or 0)

    @length.setter
    def length(self, v: int) -> None:
        v = int(v)
        if v == 0:
            self._s.restart()
            return
        if not 0 < v <= self.max_len:
            raise ValueError(f"the state cannot hold {v} rows (capacity {self.max_len})")
        self._s._chain = None
        self._s.st.length = v

    @property
    def max_len(self) -> int:
        return self._s.max_len


class _Covered:
    """A request's image context over rows [0, n), n past its prompt's `mm.n`: the prompt's rows as the context has
    them, every row after them text at index + `delta` (the rotary a row after the prompt takes). The interface the
    image op reads (`n`, `spans`, `embeds`, `pos3`, `axes`); the images are the context's own (encoded once)."""

    def __init__(self, mm, n: int, delta: int):
        self.base, self.n, self.spans, self.axes = mm, int(n), mm.spans, mm.axes
        tail = torch.arange(int(mm.n), self.n, dtype=mm.pos3.dtype) + int(delta)
        self.pos3 = torch.cat([mm.pos3, tail.view(1, -1).expand(3, -1)], dim=1)

    def embeds(self, j: int) -> torch.Tensor:
        return self.base.embeds(j)


def _prompt_hooks(rt) -> dict:
    # Only the server's prompt calls yield, never self checks or row graphs.
    callback = getattr(rt, "prefill_yield", None)
    return {"yield_": callback} if callback is not None else {}


class Serving:
    """A description's runtime with one state, in the server's engine interface."""

    def __init__(self, rt, max_len: int, family, cfg, lane=None):
        self.fn, self.cfg, self.max_len, self.family, self.lane = rt, cfg, int(max_len), family, lane
        self.caps = family.caps
        self.st = rt.new_state(self.max_len, paged=True)
        self.state = self.st
        self.kv = _KV(self)
        self.graph_set = GraphSet()
        on = rt.backend.can_capture and (family.graphs is None or bool(family.graphs()))
        self.gc = GraphCache(self.graph_set, backend=rt.backend) if on else None
        if rt.backend.streams and lane is None:
            rt.row_buffers(1, None)         # slot 0's slab now, at build (even when `build(..., check=False)`)
        self.loaded = None                  # what the family's loader returned (the memory split's weights)
        self.picks = None
        self.tap = None
        self._mm = None                     # the request's images (`mm`), onto the state a pass at a time
        self._images = any(isinstance(op, ImageRows) for op in rt.model.ops())   # the description reads them
        self.commit_ms = 0.0
        self.captured = False
        self.plain_captured = False
        self.heads: dict = {}
        self.stats = {"prefill_rows": 0, "decode_steps": 0, "verify_blocks": 0, "verify_rows": 0}
        self._hidden = None
        self._last = None
        self._chain = None
        self._weights = None
        self._floor = max([int(op.read_floor()) for op in rt.model.ops()] + [0])
        keys = {op.cls_key for op in rt.classed}
        if len(keys) > 1 and family.price_class is None:
            raise ValueError(f"{family.label}: {len(keys)} context class keys {sorted(keys)} and no price_class "
                             "in its Family record: the draft prices need one class a round")

    # ------------------------------------------------------------------ the loop's verbs
    @property
    def mm(self):
        """The request's images as the server set them (None: text)."""
        return self._mm

    @mm.setter
    def mm(self, mm) -> None:
        self._mm = mm
        self.st.mm = mm

    @property
    def pos_delta(self) -> int:
        return int(getattr(self.st, "delta", 0))

    @pos_delta.setter
    def pos_delta(self, v: int) -> None:
        self.st.delta = int(v)

    @property
    def hidden_post_norm(self) -> torch.Tensor:
        return self._hidden

    def last_streams(self) -> torch.Tensor:
        """The last committed row's final row [1, H] (kept with a draft head registered); zeros before any."""
        if self._last is not None:
            return self._last
        return torch.zeros(1, self.fn.model.hidden, dtype=self.fn.model.dtype, device=self.fn.device)

    @torch.no_grad()
    def forward(self, ids, start: int, last_only: bool = True, prompt: bool = False) -> torch.Tensor:
        """Rows `ids` at positions start..: one row past the start a decode step, anything else the prompt pass
        (in the model's chunks from the call's first row); `prompt`: the rows are a prompt's, so one row is a
        one-row chunk, as is one row inside a prompt with images. The last row's logits [1, 1, vocab] fp32."""
        if self._mm is not None and not self._images:
            raise ValueError(f"{self.family.label} is served text only: no image rows")
        self._settle_chain()
        ids = (ids if torch.is_tensor(ids) else torch.tensor(ids)).view(-1)
        self._at(start)
        T = ids.numel()
        self._ensure(start + T)
        self.graph_set.used()
        if self._cover(int(start), T) is not None:
            prompt = True
        if T == 1 and start > 0 and not prompt:
            n0 = self._captures()
            rb = self.fn.decode(int(ids[0]), self.st, key=self._key(1), graphs=self.gc)
            self.plain_captured = self._captures() != n0
            self.st.length += 1
            self.st.block = None
            self._hidden = rb["hidden"][:1].view(1, 1, -1)
            if self.heads:
                self._last = rb["hidden"][:1].clone()
            self.stats["decode_steps"] += 1
            return rb["logits"][:1].view(1, 1, -1)
        if (
            getattr(self.fn, "_short_prompt_graphs", False)
            and self.gc is not None
            and getattr(self.st, "mm", None) is None
            and 1 < T <= min(64, int(self.fn.model.block_rows))
        ):
            B = ((T + 3) // 4) * 4 if T <= 36 else ((T + 7) // 8) * 8
            if B <= int(self.fn.model.block_rows) and (
                start + B <= 512 or any(
                    k[1] == "block" and k[2] == B and k[6] == (id(self.st),) for k in self.gc.graphs
                )
            ):
                self._ensure(start + B)
                id_list = [int(t) for t in ids.tolist()]
                pad_tok = id_list[-1]
                toks = id_list + [pad_tok] * (B - T)
                parents = list(range(-1, B - 1))
                rb = self.fn.verify(toks, parents, self.st, key=self._key(B), graphs=self.gc)
                self._hidden = rb["hidden"][:T].unsqueeze(0)
                fc = getattr(self.fn, "_fast_commit_fn", None)
                if not (fc is not None and fc(self.st, list(range(T)))):
                    self.fn.commit(self.st, list(range(T)), graphs=None)
                sink = getattr(self.st, "taps", None)
                if sink is not None:
                    for tk in sink.hi:
                        sink.hi[tk] = int(self.st.length)
                self.st.block = None
                if self.heads:
                    self._last = self._hidden[0, T - 1:T].clone()
                self.stats["prefill_rows"] += T
                return rb["logits"][T - 1:T].view(1, 1, -1)
        lg = self.fn.prompt(self.st, [int(t) for t in ids.tolist()], head="last", window=self._prompt_window(T),
                            **_prompt_hooks(self.fn))
        self._take_hidden()
        self.stats["prefill_rows"] += T
        return lg.view(1, 1, -1)

    def _prompt_window(self, T: int) -> int:
        """Choose layer-major prompt chunk window (`1 .. family.prefill_window`) within runtime & memory limits."""
        cap = int(getattr(self.family, "prefill_window", 1) or 1)
        if cap <= 1 or self._mm is not None or getattr(self.st, "mm", None) is not None or not self.fn.prefill_joint_ok:
            return 1
        chunk_rows = int(self.fn.model.chunk_rows)
        if T <= chunk_rows:
            return 1
        chunks = (T + chunk_rows - 1) // chunk_rows
        return min(cap, chunks, int(self.fn.model.chunk_parts))

    def _take_hidden(self) -> None:
        """The prompt pass's final rows off the state onto the object (`hidden_post_norm`, what the drafter syncs
        from), and the last row copied when a draft head reads it: the state keeps no [T, H] after the pass, and
        the next pass's rows replace them here (no view of the whole prompt's rows outlives its sync)."""
        h, self.st.hidden = self.st.hidden, None
        self._hidden = h.unsqueeze(0)
        self._last = h[-1:].clone() if self.heads else None

    def _drop_hidden(self) -> None:
        self.st.hidden = None
        self._hidden = self._last = None

    @torch.no_grad()
    def forward_tree(self, block: torch.Tensor, parents: list, start: int) -> torch.Tensor:
        """A draft block in DFS pre-order (row 0 the anchor at `start`): every row's logits [M, vocab] fp32, the
        greedy picks in `picks`, the final rows in `hidden_post_norm`. Nothing is kept until `commit_tree`."""
        toks = self._block_at(block, start)
        M = len(toks)
        n0 = self._captures()
        rb = self.fn.verify(toks, [int(p) for p in parents], self.st, key=self._key(M), graphs=self.gc)
        self.captured = self._captures() != n0
        return self._verified(rb, M)

    def tree_batchable(self, parents) -> bool:
        return len(parents) <= self.fn.model.block_rows

    @torch.no_grad()
    def commit_tree(self, path: list) -> None:
        t0 = time.perf_counter()
        path = [int(p) for p in path]
        fc = getattr(self.fn, "_fast_commit_fn", None)
        if not (fc is not None and fc(self.st, path)):
            self.fn.commit(self.st, path, graphs=self.gc)
        if path and self.heads and self._hidden is not None and self._hidden.shape[1] > path[-1]:
            self._last = self._hidden[0, path[-1]:path[-1] + 1].clone()
        self.commit_ms = (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def forward_block(self, block: torch.Tensor, start: int) -> torch.Tensor:
        n = block.numel()
        lg = self.forward_tree(block, list(range(-1, n - 1)), start)
        self._chain = n
        return lg

    @torch.no_grad()
    def rollback_to(self, keep: int) -> None:
        self._chain = None
        self.commit_tree(list(range(int(keep))))

    # ------------------------------------------------------------------ pending work and positions
    def settle(self) -> None:
        """Land the pending chain and the parked rows: the sections are then a decode step's."""
        self._settle_chain()
        if self.fn.parked(self.st):
            self.fn.flush(self.st)

    def discard_pending(self) -> None:
        """Forget what is pending after the state was overwritten (a restore), the last pass's final rows with it."""
        self._chain = None
        self.picks = None
        self._drop_hidden()
        self.fn.drop_parked(self.st)

    def trim_pending(self, n: int) -> bool:
        """Back to length `n` inside work not committed yet (a chain block whose commit waits); False, nothing
        changed, when rows past `n` are in already."""
        n, L = int(n), self.st.length
        if self._chain is None:
            return n == L
        if not L <= n <= L + self._chain:
            return False
        self._chain = None
        if n > L:
            self.commit_tree(list(range(n - L)))
        return True

    def resume_at(self, n: int) -> None:
        """Continue at length `n` from the state the caller just wrote."""
        self.discard_pending()
        self.kv.length = n

    def reset(self) -> None:
        self.restart()

    def restart(self) -> None:
        """A new sequence in the same buffers: nothing pending, the sections zeroed, the length 0."""
        self.discard_pending()
        self.st.reset_inplace()

    def precapture(self, drafter) -> int | None:
        """After the server's warm-up, whose rows are nobody's; the graphs are captured at their first use."""
        pre_fn = getattr(self.fn, "_precapture_fn", None)
        if pre_fn is not None and self.lane is None and self.gc is not None:
            pre_fn(self, drafter)
        self.kv.length = 0
        return len(self.gc.graphs) if self.gc is not None else None

    def window_ok(self, i: int) -> bool:
        return False

    # ------------------------------------------------------------------ the caches' and the memory split's verbs
    def cache_state(self):
        return self.st

    def cost(self) -> CostModel:
        """The caches' and the memory policy's prices from the state's layout; the prefill's workspace from the
        model's geometry (`_workspace_rows`). A family's own `Family.cost(serving)` replaces it whole."""
        own = getattr(self.family, "cost", None)
        if own is not None:
            return own(self)
        sec = sum(t.numel() * t.element_size() for t in self.st.sections().values())
        row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in self.st.views())
        g = self._ws_geometry()
        return CostModel(section_bytes=sec, view_bytes_per_token=row, parts={"recurrent": sec, "conv": 0},
                         prefill_tok_s=self.family.prefill_tok_s, workspace_floor=WS_LINE_FLOOR,
                         workspace_per_token=g["line_row"], workspace_cap=g["cap"],
                         workspace_rows=self._workspace_rows)

    def _ws_geometry(self) -> dict:
        """What the workspace prices read off the model: its chunk's rows, a row's final stream (`hidden` in the
        model's dtype), the bytes a context row takes to read an e4m3 cache (each such attention op's keys and values
        widened to bf16: 2 x heads x dim x 2 a row), the line's slope a row and the cap."""
        got = getattr(self, "_ws_geo", None)
        if got is not None:
            return got
        m = self.fn.model
        elem = torch.empty(0, dtype=m.dtype).element_size()
        h_row = int(m.hidden) * elem
        fp8_ctx_row = 0
        for op in m.ops():
            fp8 = getattr(op, "kv_fp8", None)
            if fp8 is None:
                fp8 = getattr(op, "fp8", False)
            hk = getattr(op, "Hk", None) or getattr(op, "hk", None)
            d = getattr(op, "D", None)
            if fp8 is True and isinstance(hk, int) and isinstance(d, int) and op.state(self.max_len).views:
                fp8_ctx_row += 2 * hk * d * 2
        got = self._ws_geo = {"chunk_rows": int(m.chunk_rows), "h_row": h_row, "fp8_ctx_row": fp8_ctx_row,
                              "line_row": h_row + fp8_ctx_row + CTX_META_ROW,
                              "cap": WS_CAP_BASE + fp8_ctx_row * int(self.max_len)}
        return got

    def _workspace_rows(self, n_ctx: int, rows: int, line: bool = True) -> int:
        """SRV-773 (`CostModel.workspace_rows`): the workspace of forwarding `rows` rows onto `n_ctx` served rows. The
        prompt pass runs in chunks of `chunk_rows`, so what grows with the rows past one chunk is their final rows
        (`h_row` each) and what grows with the context is its metadata and an e4m3 cache's widened rows: a chunk's
        base, its rows' activations (`WS_CHUNK_ROW` each) at most a chunk of them, at least `WS_FLOOR_1`. A cold
        prompt, or a forward of more than a chunk, is never under the line (`WS_LINE_FLOOR` plus the line's slope a
        row of the context, or of its rows when resumed). All at most the cap.

        SRV-775: `line` False, the admission's count of a prefill in flight: by its rows alone, without the line."""
        g = self._ws_geometry()
        n = int(n_ctx)
        r = max(1, min(int(rows), n))
        t = min(r, g["chunk_rows"])
        cap = g["cap"]
        ws = max(WS_FLOOR_1, WS_CHUNK_BASE + WS_CHUNK_ROW * t + g["h_row"] * r + (g["fp8_ctx_row"] + CTX_META_ROW) * n)
        if line and (r > g["chunk_rows"] or r == n):
            ws = max(ws, min(WS_LINE_FLOOR + g["line_row"] * (n if r == n else r), cap))
        return min(ws, cap)

    def manifest(self):
        return self.family.manifest()

    def memory_parts(self) -> dict:
        """The dashboard's split (server/memsplit.py): the weights (each storage once), the views that are not paged
        (a paged tensor's size is its address range: its committed pages are the pool's figure), the sections."""
        from engine import kvpool as _kvp
        from engine.methods.serving.build import weights_bytes
        dev = self.fn.device.type
        own = [self.loaded] + [op.weights() for op in self.fn.model.ops()]
        if self._weights is None:
            self._weights = weights_bytes(own, device_type=dev)
        kv = sum(int(t.numel() * t.element_size()) for _, t, _ in self.st.views() if not _kvp.paged(t))
        out = {"weights": self._weights, "kv_pool": kv, "drafter_kv": 0,
               "gdn_state": sum(int(t.numel() * t.element_size()) for t in self.st.sections().values())}
        # what else the engine holds, so the split's `other` is the allocator's own: the runtime's row buffers (every
        # lane's slab: the runtime is the slots' one), the state's tap rows, the draft heads beyond the weights
        rbb = self.fn.row_buffer_bytes(device_type=dev) if hasattr(self.fn, "row_buffer_bytes") else 0
        if rbb:
            out["row_buffers"] = int(rbb)
        taps = getattr(self.st, "taps", None)
        if taps is not None:
            tb = weights_bytes([taps], skip=(self, self.st, self.fn), device_type=dev)
            if tb:
                out["taps"] = int(tb)
        if self.heads:
            heads = weights_bytes(own + [list(self.heads.values())], skip=(self, self.st, self.fn),
                                  device_type=dev) - self._weights
            if heads > 0:
                out["drafter_heads"] = int(heads)
        return out

    def resident_files(self) -> list:
        return []

    def draft_heads(self) -> dict:
        return self.heads

    def price_class(self, n: int) -> int:
        """The draft prices' context class of a round at context length `n`: the family's rule when it gives one,
        else the class its ops' context classes name (0 with none)."""
        if self.family.price_class is not None:
            return int(self.family.price_class(int(n), self.max_len))
        for op in self.fn.classed:
            return int(op.ctx_class(max(1, int(n)), self.max_len))
        return 0

    # ------------------------------------------------------------------ graphs
    def graph_count(self) -> int:
        """The graphs the slot keeps; no CUDA call."""
        return len(self.gc.graphs) if self.gc is not None else 0

    def graph_pools(self) -> set:
        out = set()
        for g in (self.gc.graphs.values() if self.gc is not None else ()):
            try:
                out.add(tuple(g.pool()))
            except (RuntimeError, AttributeError, TypeError):
                pass
        return out

    def drop_graphs(self) -> int:
        """Every graph of the slot reset at once; the passes capture them again at their next use. Returns the count.
        The runtime's joint graphs are not the slot's (every lane of a round replays them): their holder is the
        server's own (server/app.py `_graph_holders`, under the round's turn)."""
        self.settle()
        return self.gc.drop() if self.gc is not None else self.graph_set.drop([])

    # ------------------------------------------------------------------ lanes
    def side_slot(self, max_len: int, drafter0=None) -> tuple:
        """A side slot over the same runtime: its own state (paged under the owner the server names), graph set and
        row buffers; with slot 0's drafter, a drafter over slot 0's prices and corpus. Lanes take turns, or meet in
        one pass when the family declares it (`JointServing`)."""
        e2 = serving_class(self.family)(self.fn, max_len, self.family, self.cfg, lane=f"lane{next(_LANES)}")
        e2.loaded = self.loaded
        # the lane's slab now, at the slot's build (the load's figures count it; nothing grows with the traffic)
        self.fn.row_buffers(1, e2._key(1))
        d2 = None
        if drafter0 is not None and hasattr(drafter0, "cut"):
            from engine.methods.mtp_drafter import NoHead
            name, head = self.family.head(e2) if self.family.head is not None else (None, NoHead())
            if name is not None:
                e2.heads[name] = head
            d2 = lane_drafter(e2, head, drafter0)
        return e2, d2

    def side_slot_bytes(self, max_len: int, paged: bool) -> tuple:
        """(bytes a token, constant bytes) a side slot takes at its build: its views a token unless paged; its
        sections, its row buffers at every width and the family's graph estimate."""
        return side_slot_bytes(self.cost(), paged, self.lane_bytes() + int(self.family.lane_graph_bytes))

    def lane_bytes(self) -> int:
        """A lane's row buffers at every width from 1 to the widest block: one slab at the widest width (logits,
        picks, final rows, scratch, its tiles for every DFS tree that wide) that every width views, and each width's
        control image (passes/runtime.py `row_buffers`)."""
        if hasattr(self.fn, "lane_bytes"):
            return int(self.fn.lane_bytes())
        m = self.fn.model
        h, sc = torch.empty(0, dtype=m.dtype).element_size(), m.scratch(self.max_len)
        return sum(M * (m.vocab * 4 + 16 + m.hidden * h) + scratch_bytes(sc, M) for M in range(1, m.block_rows + 1))

    # ------------------------------------------------------------------ internals
    def _key(self, M: int):
        return None if self.lane is None else (self.lane, M)

    def _block_at(self, block, start: int) -> list:
        """A block's work before its pass: the pending chain landed, the start checked, the pages committed. Its
        tokens on the host."""
        self._settle_chain()
        self._at(start)
        toks = [int(t) for t in block.view(-1).tolist()]
        self._ensure(start + len(toks))
        self.graph_set.used()
        return toks

    def _verified(self, rb: dict, M: int) -> torch.Tensor:
        """A block's work after its pass: its picks and final rows from its row buffers. Its logits [M, vocab]."""
        self.picks = rb["next"][:M]
        self._hidden = rb["hidden"][:M].unsqueeze(0)
        self.stats["verify_blocks"] += 1
        self.stats["verify_rows"] += M
        return rb["logits"][:M]

    def _captures(self) -> int:
        return int(getattr(self.gc, "captures", 0)) if self.gc is not None else 0

    def _settle_chain(self) -> None:
        if self._chain is not None:
            n, self._chain = self._chain, None
            self.commit_tree(list(range(n)))

    def _ensure(self, rows: int) -> None:
        ensure_rows(self.st.pages, int(rows) + CAPTURE_ROWS, self.max_len, floor=self._floor)

    def _cover(self, start: int, T: int):
        """The image context of a pass over rows [start, start + T) onto the state: None at or past the prompt (text
        rows), the context itself inside it, `_Covered` when the pass runs past it. Returns what the state holds."""
        mm = self._mm
        if mm is None or start >= int(mm.n):
            self.st.mm = None
        elif start + T <= int(mm.n):
            self.st.mm = mm
        else:
            self.st.mm = _Covered(mm, start + T, self.pos_delta)
        return self.st.mm

    def _at(self, start: int) -> None:
        if int(start) != self.st.length:
            raise ValueError(f"{self.family.label} forward at {start}, the state holds {self.st.length} rows")


class JointServing(Serving):
    """The object of a family that declares the joint pass (`caps.joint_verify`, D4b): the decoding slots' blocks in
    one pass over the shared runtime (`Runtime.verify_multi`: the steps that run once read their weights once, each
    lane's stateful cores on its own state), each lane's rows its lone `forward_tree`'s. With `caps.joint_plain` the
    server joins a slot's plain step to the round as a one-row block (row 0 its last token), kept by its
    `commit_tree([0])` as any block. A lane stages into its own row buffers (its lone verify's), so its picks, final
    rows and the commit read only its block, whatever passes ran between. The joint pass is eager (no graph); one lane
    alone is its lone `forward_tree`, graphs and all."""

    @staticmethod
    @torch.no_grad()
    def forward_tree_multi(items: list) -> list:
        """[(serving, block, parents, start)] of lanes over one runtime: each lane's logits [M, vocab], picks and
        final rows as its `forward_tree` leaves them; nothing kept until each lane's `commit_tree`."""
        if len(items) == 1:
            s, block, parents, start = items[0]
            return [s.forward_tree(block, parents, start)]
        order = sorted(range(len(items)), key=lambda idx: id(items[idx][0].st))
        ordered = [items[idx] for idx in order]
        rt = ordered[0][0].fn
        if any(s.fn is not rt for s, _, _, _ in ordered) or len({id(s.st) for s, _, _, _ in ordered}) != len(ordered):
            raise ValueError("a joint pass takes lanes of one runtime, each on its own state")
        jobs, keys, orig_ms = [], [], []
        for s, block, parents, start in ordered:
            toks = s._block_at(block, start)
            jobs.append((toks, [int(p) for p in parents], s.st))
            keys.append(s._key(len(toks)) or len(toks))
            orig_ms.append(len(toks))
        if getattr(rt, "_joint_graphs", False) and all(s.gc is not None for s, _, _, _ in ordered):
            from engine.methods import busy as busy_mod
            from engine.methods.passes import graphs as G
            jgc = getattr(rt, "_joint_gc", None)
            if jgc is None:
                jgc = rt._joint_gc = GraphCache(GraphSet(), warmups=0)
            jseen = rt.__dict__.setdefault("_joint_seen", {})
            k_max = max(orig_ms)
            jpol = getattr(rt, "_joint_policy", None) or {}
            rows_at = jpol.get("rows_at") or {}
            pad_cap = min(int(rt.model.block_rows), int(rows_at.get(len(ordered), rt.model.block_rows)))
            # Pad short lanes to k_max preserving chain topology only when physical rows stay within policy budget
            if (
                any(m != k_max for m in orig_ms)
                and k_max * len(ordered) <= pad_cap
                and all(s.st.length + k_max <= s.max_len for s, _, _, _ in ordered)
            ):
                padded_jobs, padded_keys = [], []
                for (s, _, _, _), (toks, pars, st) in zip(ordered, jobs):
                    pad = k_max - len(toks)
                    if pad > 0:
                        if all(pars[i] == i - 1 for i in range(len(pars))):
                            base_len = len(toks)
                            toks = toks + [toks[-1]] * pad
                            pars = pars + list(range(base_len - 1, k_max - 1))
                        else:
                            toks = toks + [toks[0]] * pad
                            pars = pars + [0] * pad
                    padded_jobs.append((toks, pars, st))
                    padded_keys.append(s._key(k_max) or k_max)
                parts = [rt.stage(st, toks, parents, key) for (toks, parents, st), key in zip(padded_jobs, padded_keys)]
            else:
                parts = [rt.stage(st, toks, parents, key) for (toks, parents, st), key in zip(jobs, keys)]
            r0 = 0
            for p in parts:
                p.sl = slice(r0, r0 + p.M)
                r0 += p.M
            plan = rt.plans["row" if r0 == 1 else "block"]
            gk = G.key(plan, parts, False)
            uniform = all(p.M == parts[0].M for p in parts)
            n_lanes = len(parts)
            jseen[gk] = jseen.get(gk, 0) + 1
            # Run Round 1 eagerly (serves as warmup & keeps capture out of TTFT), capture on Round 2+ for uniform lanes.
            allow_cap = (gk in jgc.graphs) or (uniform and jseen[gk] >= 2)
            if allow_cap:
                if getattr(jgc, "graph_set", None) is not None:
                    jgc.graph_set.used()            # the server's holder of the joint graphs: their LRU stamp
                if gk in jgc.graphs:
                    jgc.graphs[gk] = jgc.graphs.pop(gk)
                # a new key past `jgc.max_graphs` drops the whole cache inside `GraphCache.run` (under GUARD,
                # with `empty_cache` before `graphs_reset` and `bound_drops += 1`)
                rt.rows(parts, graphs=jgc)
                busy_mod.busy()
                rt._sync()
            else:
                rt.rows(parts, graphs=None)
                busy_mod.busy()
                rt._sync()
            rbs = [p.rb for p in parts]
        else:
            rbs = rt.verify_multi(jobs, keys=keys)
        out = [None] * len(items)
        for orig_i, (s, _, _, _), orig_m, rb in zip(order, ordered, orig_ms, rbs):
            s.captured = False
            out[orig_i] = s._verified(rb, orig_m)
        return out

    @staticmethod
    @torch.no_grad()
    def commit_tree_multi(items: list) -> None:
        """[(serving, path)]: each lane's `commit_tree(path)`, batching multi-layer ops across lanes when possible."""
        if not items:
            return
        if len(items) == 1:
            items[0][0].commit_tree(items[0][1])
            return
        rt = items[0][0].fn
        if (
            hasattr(rt, "commit_multi")
            and getattr(rt, "_fast_commit_fn", None) is None
            and all(s.fn is rt for s, _ in items)
            and len({id(s.st) for s, _ in items}) == len(items)
        ):
            t0 = time.perf_counter()
            paths = [[int(p) for p in path] for _, path in items]
            rt.commit_multi([(s.st, p, s.gc) for (s, _), p in zip(items, paths)])
            dt_ms = (time.perf_counter() - t0) * 1e3 / len(items)
            for (s, _), path in zip(items, paths):
                if path and s.heads and s._hidden is not None and s._hidden.shape[1] > path[-1]:
                    s._last = s._hidden[0, path[-1]:path[-1] + 1].clone()
                s.commit_ms = dt_ms
            return
        for s, path in items:
            s.commit_tree(path)

    def _prefill_joint_ok(self, T: int, start: int) -> bool:
        """True when this slot can join a burst's joint prefill (`Runtime.prompts`)."""
        if not getattr(self.fn, "_joint_prefill", False):
            return False
        T, start = int(T), int(start)
        return (
            self._mm is None
            and 0 < T <= int(self.fn.model.chunk_rows)
            and start == self.kv.length
            and start + T <= self.max_len
        )

    @torch.no_grad()
    def _prefill_joint_prepare(self, T: int, start: int) -> None:
        """Per-slot setup before joining `_prefill_joint` (chain settled, position verified, KV pages committed)."""
        if hasattr(self, "_pre_committed"):
            self._pre_committed = None
        self._settle_chain()
        self._at(start)
        self._ensure(int(start) + int(T))
        self.graph_set.used()

    @staticmethod
    @torch.no_grad()
    def _prefill_joint(items: list) -> list:
        """[(serving, tokens, start)] of a prefill burst over one runtime (`Runtime.prompts`)."""
        if len(items) == 1:
            s, toks, start = items[0]
            return [s.forward(toks, start, last_only=True, prompt=True)]
        rt = items[0][0].fn
        if any(s.fn is not rt for s, _, _ in items) or len({id(s.st) for s, _, _ in items}) != len(items):
            raise ValueError("a joint prefill takes lanes of one runtime, each on its own state")
        jobs = []
        for s, toks, start in items:
            s._prefill_joint_prepare(int(toks.numel()), int(start))
            jobs.append((s.st, toks.view(-1)))
        outs = rt.prompts(jobs, head="last", **_prompt_hooks(rt))
        res = []
        for (s, toks, _), lg in zip(items, outs):
            s._take_hidden()
            s.stats["prefill_rows"] += int(toks.numel())
            res.append(lg.view(1, 1, -1))
        return res

    def joint_policy(self) -> dict:
        """The server's joint row cap: the runtime's widest block (a joint pass takes at most that many rows)."""
        pol = getattr(self.fn, "_joint_policy", None)
        if isinstance(pol, dict):
            return dict(pol)
        return {"max_rows": int(self.fn.model.block_rows)}


class _WindowMixin:
    """Shared layer-major multi-chunk prefill window for families with `Family.prefill_window > 1`."""

    #: Chunks at or below this row count stay single-chunk so decode-GEMV vs grouped-MMA boundaries stay bit-identical.
    _WINDOW_MIN_CHUNK = 65

    def window_ok(self, i: int) -> bool:
        cap = int(getattr(self.family, "prefill_window", 1) or 1)
        return (
            cap > 1
            and self._mm is None
            and getattr(self.st, "mm", None) is None
            and self.fn.prefill_joint_ok
        )

    def window_bytes(self, plan: list, lines: bool) -> int:
        if not plan:
            return 0
        m = self.fn.model
        cap = min(int(getattr(self.family, "prefill_window", 1) or 1), int(m.chunk_parts))
        max_rows = 0
        for g0 in range(0, len(plan), cap):
            max_rows = max(max_rows, sum(int(t) for _, t in plan[g0 : g0 + cap]))
        extra_rows = max(0, max_rows - int(m.chunk_rows))
        # Extra activation rows (~64 KB/row across wide-residual + intermediate buffers) + per-chunk section buffers
        act_b = extra_rows * max(int(m.hidden) * 20, 65536)
        sec_b = 0
        if lines:
            sec_one = sum(int(t.numel() * t.element_size()) for t in self.state.sections().values())
            sec_b = len(plan) * sec_one
        return int(act_b + sec_b)

    def replay_taps(self, tap) -> None:
        return None

    @torch.no_grad()
    def prefill_window(self, toks: list, starts: list, bufs: list | None = None) -> tuple:
        """Execute consecutive prompt chunks layer-major in windows of up to `family.prefill_window` chunks,
        preserving chunk-boundary recurrent section snapshots (`bufs`) and exact small-tail arithmetic."""
        from engine import cache as _cache

        self._settle_chain()
        C = len(toks)
        if C == 0:
            raise ValueError("empty prefill_window")
        self._at(int(starts[0]))
        end_pos = int(starts[-1]) + int(toks[-1].numel())
        self._ensure(end_pos)
        self.graph_set.used()

        cap = min(int(getattr(self.family, "prefill_window", 1) or 1), int(self.fn.model.chunk_parts))
        sec_names = list(self.state.sections().keys())
        sec_idx = {k: i for i, k in enumerate(sec_names)}
        hs: list = [None] * C
        lg = None

        # Group consecutive chunks (> _WINDOW_MIN_CHUNK - 1 rows) into windows of up to `cap`; small tails stay solo.
        groups: list[list[int]] = []
        cur: list[int] = []
        for c in range(C):
            t = int(toks[c].numel())
            if t < self._WINDOW_MIN_CHUNK:
                if cur:
                    groups.append(cur)
                    cur = []
                groups.append([c])
            else:
                cur.append(c)
                if len(cur) >= cap:
                    groups.append(cur)
                    cur = []
        if cur:
            groups.append(cur)

        for g in groups:
            is_last_group = g[-1] == C - 1
            if len(g) == 1:
                c = g[0]
                t_c = toks[c].view(-1)
                n_c = int(t_c.numel())
                if n_c == 1 and int(starts[c]) > 0 and not getattr(self.caps, "prompt_rows", False):
                    lg_c = self.forward(t_c, int(starts[c]), last_only=True, prompt=False)
                    hs[c] = self._hidden[0].clone()
                    if is_last_group:
                        lg = lg_c
                else:
                    res = self.fn.chunks(
                        [(self.st, [int(x) for x in t_c.tolist()], "last" if is_last_group else "none")],
                        **_prompt_hooks(self.fn)
                    )
                    hs[c] = res[0]["hidden"]
                    if is_last_group:
                        lg = res[0]["logits"].view(1, 1, -1)
                if bufs is not None and c < C - 1:
                    _cache.state_save(bufs[c], self)
            else:
                items = [
                    (
                        self.st,
                        [int(x) for x in toks[c].view(-1).tolist()],
                        "last" if (is_last_group and k == len(g) - 1) else "none",
                    )
                    for k, c in enumerate(g)
                ]
                snap_fn = None
                snapped: dict[int, set[str]] = {}
                if bufs is not None:
                    key_to_c = {("chunk", k): c for k, c in enumerate(g)}
                    last_c = g[-1]

                    def snap_fn(part, names, st, _k2c=key_to_c, _lc=last_c):
                        ci = _k2c.get(part.key)
                        if ci is None or ci == _lc:
                            return
                        seen = snapped.setdefault(ci, set())
                        for nm in names:
                            bufs[ci][sec_idx[nm]].copy_(st[nm], non_blocking=True)
                            seen.add(nm)

                res = self.fn.chunks(items, snap=snap_fn, **_prompt_hooks(self.fn))
                for c, r in zip(g, res):
                    hs[c] = r["hidden"]
                if is_last_group:
                    lg = res[-1]["logits"].view(1, 1, -1)
                if bufs is not None:
                    for ci in g[:-1]:
                        if sec_names and snapped.get(ci) != set(sec_names):
                            missing = sorted(set(sec_names) - snapped.get(ci, set()))
                            raise RuntimeError(f"prefill_window chunk {ci} missed recurrent sections: {missing}")
                    if g[-1] < C - 1:
                        _cache.state_save(bufs[g[-1]], self)

        T = sum(int(t.numel()) for t in toks)
        self._hidden = hs[-1].unsqueeze(0)
        self._last = hs[-1][-1:].clone() if self.heads else None
        self.stats["prefill_rows"] += T
        return lg.view(1, 1, -1), [h.unsqueeze(0) for h in hs], [None] * C


class WindowServing(_WindowMixin, Serving):
    pass


class WindowJointServing(_WindowMixin, JointServing):
    pass


def serving_class(family) -> type:
    """The serving object a family's record builds: opt-in `JointServing` and/or `_WindowMixin`."""
    win = int(getattr(family, "prefill_window", 1) or 1) > 1
    if family.caps.joint_verify:
        return WindowJointServing if win else JointServing
    return WindowServing if win else Serving
