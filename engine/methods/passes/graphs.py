"""Graph capture owned by the pass (ENG-504, R29c; design 3.5, D35): one cache for every captured pass, in place of
each family's decode, verify, joint and commit graph classes.

    gc = GraphCache(graph_set=None, warmups=2, max_graphs=64)
    gc.run(key, fn, states)      the pass `fn` (no arguments: it reads the staged buffers and the states, and writes
                                 the row buffers and the states, all fixed tensors) captured at its key's first run and
                                 replayed after; `states`: the states the warm-up runs may write. A new key past
                                 `max_graphs` held graphs drops the whole cache first (0: no bound)
    gc.drop()                    every graph reset at once (the set's capture stream is its own), then each callback
                                 `gc.add_on_drop(fn)` registered (what an owner keyed by the dropped graphs forgets)

    key(plan, parts, write)      (plan digest, regime, rows, each lane's context classes, the lane layout, write, the
                                 lanes' states, the tiles their row buffers hold: a graph holds the tensors it was
                                 captured with, and buffers grown for a walk that saves more tiles are new ones)

A capture runs the pass twice on a side stream first (the kernels' first calls, the constants), then captures it
under the capture lock on the set's stream (engine/models/graph_set.py, engine/capture_lock.py), as every family's
graph classes do. The warm-ups write what the pass writes, so what they may write is kept before and put back after:
each state's sections whole, its held buffers whole (a parked commit's rows and their count: a warm-up walks them in
and zeroes the count, the replay must find them again) and its views' rows from the length on (`CAPTURE_ROWS` of them,
the most a block or a capture writes past the length). A graph keeps the tensors it was captured with: the caller
stages into the same row buffers and the states keep their tensors (a restore copies in place).

With a graph set, every graph of the cache is captured into the set's one memory pool (`GraphSet.pool()`): the
cache's graphs never run at the same time, so the set holds its largest graph's scratch rather than every graph's.
That is safe because whatever a pass leaves for a later reader (the row buffers, the states, the scratch records a
commit reads) lives in tensors made before the capture; a tensor a pass makes inside a capture is the graph's own
scratch, which the next capture of the set may reuse. The cache is bounded: a pass whose key would make it hold more
than `max_graphs` graphs drops every graph first (one graph of a set is never reset alone: a reset drops torch's
cuBLAS workspace of the set's capture stream, which its other graphs baked in, engine/capture_lock.py SPD-223).
"""

from __future__ import annotations


#: rows a captured pass may write past a state's length (a block of at most 33 rows; a commit's moves)
CAPTURE_ROWS = 64


def saved(states, rows: int = CAPTURE_ROWS) -> list:
    """What a capture's warm-ups may write, cloned: each state's sections and held buffers whole, its views' rows from
    its length on."""
    out = []
    for st in states:
        held = st.held().values() if hasattr(st, "held") else ()
        for t in list(st.sections().values()) + list(held):
            out.append((t, 0, 0, t.shape[0] if t.dim() else 0))
        L = st.length
        for _, t, ax in st.views():
            out.append((t, ax, L, min(rows, t.shape[ax] - L)))
    return [(t, ax, lo, n, t.narrow(ax, lo, n).clone()) for t, ax, lo, n in out if n > 0]


def restore(kept: list) -> None:
    for t, ax, lo, n, x in kept:
        t.narrow(ax, lo, n).copy_(x)


def key(plan, parts, write: bool) -> tuple:
    return (plan.digest(), plan.regime, sum(p.M for p in parts),
            tuple(tuple(sorted(p.cls.items())) for p in parts), tuple(p.M for p in parts), bool(write),
            tuple(id(p.state) for p in parts), tuple(p.rb.get("slots", 1) for p in parts))


#: the graphs a cache holds before a new key drops them all (a slot's verify widths and context classes, its commits)
MAX_GRAPHS = 64


class GraphCache:
    def __init__(self, graph_set=None, warmups: int = 2, max_graphs: int = MAX_GRAPHS, *, backend=None):
        from engine.methods.execution import bind
        self.backend = bind("cuda" if backend is None else backend)
        self.graph_set, self.warmups, self.max_graphs = graph_set, int(warmups), int(max_graphs)
        self.graphs: dict = {}
        self.captures = 0
        #: whole-cache drops at the bound (the cap's count, for the tests and /health)
        self.bound_drops = 0
        self._on_drop: list = []

    def add_on_drop(self, fn) -> None:
        """`fn()` runs after every drop (an owner's tables keyed by the dropped graphs reset with them)."""
        self._on_drop.append(fn)

    def _capture(self, fn, states):
        kept = saved(states)
        try:
            g = self.backend.capture(fn, self.warmups, self.graph_set)
        finally:
            restore(kept)
        self.captures += 1
        if self.graph_set is not None:
            self.graph_set.holding = True
        return g

    def run(self, k, fn, states=()) -> None:
        if not self.backend.can_capture:
            fn()
            return
        g = self.graphs.get(k)
        if g is None:
            if self.max_graphs > 0 and len(self.graphs) >= self.max_graphs:
                from engine import capture_lock
                with capture_lock.GUARD:
                    self.drop()
                    self.backend.trim()
                    capture_lock.graphs_reset()
                self.bound_drops += 1
            g = self.graphs[k] = self._capture(fn, states)
        g.replay()

    def drop(self) -> int:
        n = len(self.graphs)
        if self.graph_set is not None:
            self.graph_set.drop(list(self.graphs.values()))
        else:
            for g in self.graphs.values():
                g.reset()
        self.graphs.clear()
        for fn in list(self._on_drop):
            fn()
        return n
