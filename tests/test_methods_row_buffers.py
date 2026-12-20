"""The runtime's row buffers are one slab a lane, the layers share their delta-rule tiles, the prompt's final rows
outlive no sync, and the prefill workspace is priced by the model's geometry (engine/methods/passes/runtime.py,
engine/methods/passes/stage.py, engine/methods/passes/plan.py, engine/methods/serving/serving.py,
engine/methods/serving/build.py), on the CPU.

  1  the delta-rule layers' tiles are one scratch entry of their shape (`Model.scratch` names it once; one name
     declared with two shapes is refused)
  2  slot 0 and a side slot (`side_slot`) run every width 1 .. 32 and trees that save 1 .. 6 and 15 tiles: each lane
     holds ONE slab (its widths' outputs and scratch are views of it, the decode step's one-row outputs its own), no
     tile is ever regrown, every width's rows equal a fresh runtime's lone pass, and the bytes held are the lanes'
     `lane_bytes` (`Serving.lane_bytes`, the side slot's build estimate) plus the attention workspaces; a side slot's
     slab is made at its build
  3  `st.hidden` leaves the state at the prompt's end (`hidden_post_norm` keeps it for the sync, the last row a
     copy when a draft head reads it); `restart` and `discard_pending` drop them
  4  `Serving.cost()` prices a resumed forward by its rows: 32 rows onto 131,808 served under 1 GiB; a cold prompt on
     the line, every charge under the cap; `Family.cost` replaces it whole
  5  the build's self-check leaves no joint lane's buffers behind; `drop_graphs` leaves the runtime's joint graphs to
     their holder (the server); `memory_parts` names the row buffers

Run: python tests/test_methods_row_buffers.py
"""

from __future__ import annotations

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes import stage as S  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import build as B  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from families import toy  # noqa: E402

GIB = 1 << 30
ML = 256
PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7, 53, 24, 30, 48, 60, 11, 2, 37, 50, 15]


def _family(**over):
    import test_serving_generic as TS
    return TS.family(describe=lambda W, max_len: toy.model(), **over)


def _srv(max_len: int = ML, **over) -> Serving:
    import test_serving_generic as TS
    return Serving(Runtime(toy.model(), "cpu", max_len), max_len, _family(**over), TS.CFG)


def _tree(k: int) -> list:
    """2k + 1 rows whose walk saves k tiles: row 2j has two children, the leaf 2j + 1 and the next spine row."""
    return [-1] + [i - 1 if i % 2 else i - 2 for i in range(1, 2 * k + 1)]


def _storage(t) -> int:
    return t.untyped_storage().data_ptr()


def _attn_bytes(rt) -> int:
    seen, n, todo = set(), 0, [rb.get("attn", {}) for rb in rt._rb.values()]
    while todo:
        o = todo.pop()
        if torch.is_tensor(o):
            if _storage(o) not in seen:
                seen.add(_storage(o))
                n += o.untyped_storage().nbytes()
        elif isinstance(o, dict):
            todo += list(o.values())
    return n


def test_the_layers_share_their_tiles():
    from engine.methods.ops.base import ROWS, StateDecl
    from engine.methods.ops.mix_gdn import MixGDN
    m = toy.model(layers=3)
    gdn = [op for op in m.ops() if isinstance(op, MixGDN)]
    tiles = [x for x in m.scratch(ML) if x[0].startswith("gdn.tiles.")]
    assert len(gdn) == 3 and len(tiles) == 1 and len({op.tiles for op in gdn}) == 1, tiles
    assert tiles[0][0] == f"gdn.tiles.{gdn[0].Hv}.{gdn[0].Dk}.{gdn[0].Dv}"
    recs = [x for x in m.scratch(ML) if x[0].startswith("gdn.rec.")]
    assert len(recs) == 4 * 3, "each layer's records its own (read by its commit)"
    bad = types.SimpleNamespace(state=lambda cap: StateDecl(scratch=((tiles[0][0], (ROWS, 3), torch.float32),)))
    m.sites[0].pre = (bad,)
    try:
        m.scratch(ML)
    except ValueError as e:
        assert tiles[0][0] in str(e)
    else:
        raise AssertionError("a scratch name declared with two shapes was accepted")
    return f"3 layers, 1 tile buffer {tiles[0][0]}; 12 record entries; a conflicting declaration refused"


def test_one_slab_a_lane_at_every_width():
    s0 = _srv()
    rt = s0.fn
    s1, _ = s0.side_slot(ML)
    R = rt.model.block_rows
    assert R == 32 and rt.slots0 == 16
    assert set(rt._lanes) == {("lane", s1.lane)}, "the side slot's slab is made at its build"
    lone = Runtime(toy.model(), "cpu", ML)
    snaps = {}
    for s in (s0, s1):
        s.forward(torch.tensor(PROMPT), 0)
        snaps[id(s)] = s.st.clone()
    st_l = lone.new_state(ML)
    lone.prompt(st_l, PROMPT)
    snap, L = st_l.clone(), st_l.length
    blocks = [(list(range(-1, M - 1)), M) for M in range(2, R + 1)] + [(_tree(k), 2 * k + 1) for k in range(1, 7)]
    blocks.append((_tree(15) + [30], 32))
    for parents, M in blocks:
        toks = [4 + (7 * i + M) % 56 for i in range(M)]
        assert len(parents) == M
        want = None
        for s in (s0, s1):
            pos = s.kv.length
            got = s.forward_tree(torch.tensor(toks), parents, pos).clone()
            if want is None:
                st_l.restore(snap)
                st_l.length = L
                want = lone.verify(toks, parents, st_l)["logits"][:M].clone()
            assert torch.equal(got, want), (M, parents)
            s.commit_tree([0, 1] if parents[1] == 0 else [0])
            s.st.restore(snaps[id(s)])               # back to the prompt's end
            s.kv.length = pos
        for s in (s0, s1):
            rb = rt._rb[s._key(M) or M]
            assert rb["slots"] == rt.slots0, (M, rb["slots"])
    assert not rt._regrown, "no DFS tree of 32 rows regrows a tile"
    # one decode step on each lane: its one-row outputs its own
    for s in (s0, s1):
        s.forward(torch.tensor([3]), s.kv.length)
    lanes = {("main",): s0, ("lane", s1.lane): s1}
    assert set(rt._lanes) == set(lanes), rt._lanes.keys()
    for lane, s in lanes.items():
        back = rt._lanes[lane]
        keys = [k for k in rt._rb if rt.lane_of(k, k if isinstance(k, int) else k[-1]) == lane]
        assert sorted(k if isinstance(k, int) else k[-1] for k in keys) == list(range(1, R + 1)), keys
        for k in keys:
            rb, M = rt._rb[k], (k if isinstance(k, int) else k[-1])
            for name in ("logits", "next", "hidden"):
                assert rb[name].shape[0] == M and (_storage(rb[name]) == _storage(back[name])) == (M > 1), (k, name)
            for name, t in rb["scratch"].items():
                assert _storage(t) == _storage(back["scratch"][name]), (k, name)
    held = rt.row_buffer_bytes() - _attn_bytes(rt)
    assert held == 2 * rt.lane_bytes() == 2 * s0.lane_bytes(), (held, rt.lane_bytes())
    old = sum(M * (rt.model.vocab * 4 + 16 + rt.model.hidden * 2) + S.scratch_bytes(rt._scratch, M, rt.slots0)
              for M in range(1, R + 1))
    assert rt.lane_bytes() * 8 < old, (rt.lane_bytes(), old)
    return (f"2 lanes x 32 widths and {len(blocks) - R + 1} trees on 2 slabs of {rt.lane_bytes():,} B "
            f"(a buffer a width: {old:,} B)")


def test_the_prompts_rows_leave_the_state():
    s = _srv()
    s.forward(torch.tensor(PROMPT), 0)
    assert s.st.hidden is None and s.hidden_post_norm.shape == (1, len(PROMPT), s.fn.model.hidden)
    assert s._last is None, "no draft head: no last row kept"
    s.restart()
    s.heads["head"] = object()
    s.forward(torch.tensor(PROMPT), 0)
    h = s.hidden_post_norm
    assert s.st.hidden is None and s._last.shape == (1, s.fn.model.hidden)
    assert _storage(s._last) != _storage(h) and torch.equal(s._last[0], h[0, -1]), "the last row a copy"
    s.discard_pending()
    assert s._hidden is None and s._last is None and s.st.hidden is None
    s.forward(torch.tensor(PROMPT), s.kv.length)
    s.kv.length = 0
    assert s._hidden is None and s._last is None and s.st.hidden is None
    return "the prompt's rows on the object until the next pass; gone at restart and discard"


def test_last_streams_matches_runtime_device_and_dtype_through_drafter_resume():
    """`Serving.last_streams()` returns zeros on `fn.device` with `fn.model.dtype` whenever `_last` is None
    (before any forward, after `discard_pending`, `resume_at`, or `restart`), so `MTPTreeDrafter`'s `state_resume`
    and `state_restore` never mix a CPU fp32 tensor with device hidden rows in `_flush` / `_feed`."""
    from engine.methods.mtp_drafter import MTPTreeDrafter
    from engine.methods.staircut import PriceModel, StairCut
    s = _srv()
    H, dt, dev = s.fn.model.hidden, s.fn.model.dtype, s.fn.device
    assert dt == torch.bfloat16, dt
    # Before any forward
    z = s.last_streams()
    assert z.shape == (1, H) and z.dtype == dt and z.device == dev, (z.shape, z.dtype, z.device)
    # Device forwarding on a non-CPU device ("meta" needs no CUDA hardware)
    meta_s = object.__new__(Serving)
    meta_s._last = None
    meta_s.fn = types.SimpleNamespace(device=torch.device("meta"),
                                      model=types.SimpleNamespace(hidden=H, dtype=torch.bfloat16))
    zm = meta_s.last_streams()
    assert zm.shape == (1, H) and zm.dtype == torch.bfloat16 and zm.device.type == "meta", (zm.dtype, zm.device)
    # After forward + discard_pending / resume_at / restart, and through MTPTreeDrafter resume/restore -> sync -> feed/flush
    primed: list = []

    class _Head:
        depth = 1
        ignores_streams = False

        def __init__(self):
            self.st = types.SimpleNamespace(length=0)

        def views(self):
            return []

        def resume(self, n):
            self.st.length = int(n)

        def prime(self, rows, nexts):
            primed.append((rows.shape, rows.dtype, rows.device, list(nexts)))
            self.st.length += len(nexts)

    head = _Head()
    s.heads["h"] = head
    d = MTPTreeDrafter(s, head, StairCut(PriceModel(), siblings=False), ngram=None)
    s.forward(torch.tensor(PROMPT), 0)
    s.discard_pending()
    z = s.last_streams()
    assert z.shape == (1, H) and z.dtype == dt and z.device == dev
    s.resume_at(len(PROMPT))
    z = s.last_streams()
    assert z.shape == (1, H) and z.dtype == dt and z.device == dev
    d.state_resume(len(PROMPT))
    assert d.held is not None and d.held[1].dtype == dt and d.held[1].device == dev
    s.forward(torch.tensor([3]), len(PROMPT))
    d.sync([3], s.hidden_post_norm[0], len(PROMPT))
    assert d._feed(4) is True
    assert d.pending is not None and d.pending[0].dtype == dt and d.pending[0].device == dev
    snap = d.state_snapshot()
    assert primed and all(p[1] == dt and p[2] == dev for p in primed), primed
    s.restart()
    z = s.last_streams()
    assert z.shape == (1, H) and z.dtype == dt and z.device == dev
    d.state_restore(snap)
    # The snapshot flushed every row and has no held entry: restore must not invent one.
    assert d.held is None
    s.forward(torch.tensor(PROMPT[:4]), 0)
    d.sync(PROMPT[:4], s.hidden_post_norm[0], 0)
    assert d._feed(4) is True
    d._flush()
    assert len(primed) >= 2 and all(p[1] == dt and p[2] == dev for p in primed), primed
    return f"last_streams matches ({dev}, {dt}) and meta; drafter resume/restore + sync + feed/flush clean"


def test_the_workspace_by_the_models_geometry():
    s = _srv(max_len=262144)
    c = s.cost()
    g = s._ws_geometry()
    assert c.workspace_rows is not None and c.workspace_cap == g["cap"] and c.workspace_floor == int(2.25 * GIB)
    resumed = c.workspace_rows(131808, 32)
    assert int(0.75 * GIB) <= resumed < 1.0 * GIB, resumed / GIB
    assert c.workspace_rows(131808, 32, line=False) == resumed
    cold = c.workspace_rows(131808, 131808)
    assert int(2.25 * GIB) <= cold <= c.workspace_cap, cold / GIB
    assert c.workspace_rows(131808, 131808, line=False) < cold, "the admission's count has no line"
    assert all(c.workspace_rows(n, r) <= c.workspace_cap for n in (1, 4096, 262144) for r in (1, 4096, 262144))
    assert g["fp8_ctx_row"] == 0 and c.workspace_cap == int(4.5 * GIB)
    import engine.models.adapter as A
    mine = A.CostModel(section_bytes=1, view_bytes_per_token=2)
    assert _srv(cost=lambda srv: mine).cost() is mine
    return f"32 rows onto 131,808: {resumed / GIB:.2f} GiB; cold: {cold / GIB:.2f} GiB; cap {c.workspace_cap / GIB} GiB"


def test_the_build_and_the_holders():
    import test_serving_generic as TS
    srv, info = B.build(TS.FAMILY, "/nonexistent", TS.ML, log=None)
    assert info["self_check"]["ok"]
    rt = srv.fn
    assert not any(isinstance(k, tuple) and k and k[0] == "joint" for k in rt._rb), [k for k in rt._rb]
    assert all(lane[0] != "joint" for lane in rt._lanes), list(rt._lanes)
    dropped = []
    rt._joint_gc = types.SimpleNamespace(drop=lambda: dropped.append(1) or 0, graphs={})
    try:
        srv.drop_graphs()
        assert dropped == [], "the joint graphs are their holder's to drop"
    finally:
        del rt._joint_gc
    srv.loaded = TS._W()
    mp = srv.memory_parts()
    assert mp["row_buffers"] == rt.row_buffer_bytes(device_type="cpu") > 0, mp
    assert rt.row_buffer_bytes(device_type="cuda") == 0, "device_type filter excludes host storages from CUDA count"
    assert B.weights_bytes([srv.loaded], device_type="cuda") == 0
    return f"no joint lane left after the self-check; row buffers {mp['row_buffers']:,} B named"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
