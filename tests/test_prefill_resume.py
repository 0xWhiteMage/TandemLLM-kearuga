"""A routing match is not a cache checkpoint. CPU regression through admission and cache.prefill."""

import contextlib
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from engine import cache, kvpool
from server import app, slots
from server.api import usage
from test_prefill_loop_memory import _FakeMem, _FakePages, _H

GiB = slots.GiB

# (slot, prompt, routing match, actual resume). All twelve failed first forwards from
# the same eight-slot NemoChonk run, including the 368,892-token main conversation.
CASES = (
    (2, 24104, 23137, 20480), (7, 256249, 251721, 249856), (5, 282665, 279974, 278528),
    (3, 198521, 193198, 192512), (7, 272003, 267686, 266240), (3, 204547, 198521, 196608),
    (1, 350923, 346282, 344064), (2, 291618, 291162, 290816), (2, 294848, 294394, 290816),
    (1, 368892, 362482, 360448), (4, 293494, 292835, 290816), (2, 295267, 294848, 290816),
)


@contextlib.contextmanager
def _slot(index, n, shared, anchors, chunk=4096, grid_only=True):
    # One integer stands in for recurrent state. The cache, slot binding, workspace
    # reservation, first-forward check and retry loop are production code.
    box = {"avail": 32 * GiB}
    adm = slots.Admission(10 * GiB, meminfo=lambda: {"MemAvailable": box["avail"]}, growth=lambda: 0)
    kp = slots.GuardedPool(hard_floor=10 * GiB, margin_rows=0, meminfo=lambda: box["avail"])
    adm.pool_floor = kp.floor_at
    pool = types.SimpleNamespace(admission=adm, turn=None, burst=None, running=lambda: 6, slots=[])
    pages = _FakePages(kp, box, owner=f"slot{index}")
    pages.rows = n + 65536
    mem = _FakeMem(peak=120 * GiB, ws_per_tok=128 * 1024)
    state = torch.tensor(shared)
    calls = []

    def forward(tokens, start, **kw):
        assert state.item() == start
        calls.append(start)
        state.add_(len(tokens))
        return state

    eng = types.SimpleNamespace(kv=types.SimpleNamespace(pages=pages, max_len=1048576, length=shared),
                                cache_state=lambda: types.SimpleNamespace(sections=lambda: {"pos": state}),
                                cost=lambda: types.SimpleNamespace(section_bytes=8),
                                resume_at=lambda pos: None, reset=lambda: state.zero_(), forward=forward)
    res = cache.ResidentPrefix(4096, chunk, grid_only=grid_only)
    res.valid, res.tokens = shared, [1] * shared
    res.anchors = {a: (torch.tensor(a),) for a in anchors}
    res.owner = "chat"
    old = dict(app.STATE), kvpool.POOL, slots.current(), cache.FIRST_FORWARD
    values = dict(engine=eng, resident=res)
    side = slots.Slot(index, 1048576, values=values) if index else None
    try:
        app.STATE.clear()
        app.STATE.update(pool=pool, mem=mem, mem_load={"allocated": 40 * GiB}, prefix_chunk=chunk,
                         queue_timeout=2, **(values if side is None else {}))
        slots.bind(side)
        kvpool.POOL = kp
        cache.FIRST_FORWARD = app._first_forward
        home = app._slot_share({"home": index, "home_share": shared}, side) if side else shared
        rec = usage.RequestRecord("chatcmpl-resume", "chat", True)
        prompt = torch.ones(n, dtype=torch.long)
        h = _H(app)

        def admit(**kw):
            return h._par_admit(pool, rec.request_id, prompt, home=home, rec=rec, limit_s=2, **kw)

        def prefill():
            with app._forward_ask(rec.request_id, n):
                return cache.prefill(eng, None, prompt.tolist(), "cpu", resident=res, chunk=chunk, conv_id="chat")

        yield types.SimpleNamespace(adm=adm, pool=pool, kp=kp, mem=mem, pages=pages, box=box,
                                    res=res, eng=eng, calls=calls, rec=rec, h=h, prompt=prompt,
                                    n=n, home=home, admit=admit, prefill=prefill)
    finally:
        st, kvpool.POOL, prev, cache.FIRST_FORWARD = old
        slots.bind(prev)
        app.STATE.clear()
        app.STATE.update(st)


def test_all_observed_side_turns_reserve_the_actual_forward():
    for index, n, shared, resume in CASES:
        with _slot(index, n, shared, [resume]) as s:
            assert s.admit(stream=True)
            _, reused, forwarded = s.prefill()
            assert (reused, forwarded) == (resume, n - resume)
            assert s.rec.ws_rows == forwarded, (index, n, s.rec.ws_rows, forwarded)
            assert s.calls[0] == resume and not s.adm.stats.get("raised")
            assert not s.adm.stats.get("raise_refused") and not s.pages.trims


def test_a_slot_never_invents_an_anchor_from_its_route():
    for index in range(8):
        for chunk in (512, 1024, 4096):
            # Sparse anchors, exact prompt resubmission (last token must run),
            # tainted rows and a slot that has lost every checkpoint.
            for shared, anchors, taint, expected in (
                (3 * chunk + 7, [chunk], None, chunk),
                (4 * chunk, [2 * chunk, 4 * chunk], None, 2 * chunk),
                (3 * chunk, [chunk, 3 * chunk], chunk + 1, chunk),
                (3 * chunk, [], None, 0),
                (3 * chunk, [3 * chunk], None, 3 * chunk),
            ):
                with _slot(index, 4 * chunk, shared, anchors, chunk) as s:
                    s.res.taint = taint
                    assert s.admit()
                    assert s.rec.ws_rows == s.n - expected, (index, chunk, shared, anchors, s.rec.ws_rows)


def test_pressure_is_handled_before_prefill_without_disk(monkeypatch):
    for stream in (False, True):
        with _slot(1, 368892, 362482, [360448]) as s:
            # 6,410 rows fit, 8,444 need more room. Wait with the anchor intact.
            s.box["avail"] = 10 * GiB + s.mem.workspace_rows(s.n, 7000)
            waits = []

            def tick(cid, seconds):
                waits.append(cid)
                assert not s.calls and not s.pages.trims and not s.adm.held
                s.box["avail"] += GiB
                return 0

            monkeypatch.setattr(s.adm, "wait_tick", tick)
            assert s.admit(stream=stream)
            assert waits == [s.rec.request_id] and s.rec.ws_rows == 8444
            assert s.prefill()[1:] == (360448, 8444)
            assert not s.adm.stats.get("raise_refused") and not s.pages.trims


def test_anchor_lost_after_admission_retries_from_surviving_state(monkeypatch):
    # An anchor may be shed after reservation. No spill tier exists. The first
    # forward must stop before allocation, then re-admit with the next real anchor.
    with _slot(1, 368892, 362482, [356352, 360448]) as s:
        assert s.admit(stream=True)
        del s.res.anchors[360448]
        s.box["avail"] = 10 * GiB + s.mem.workspace_rows(s.n, 9000)
        monkeypatch.setattr(app, "KV_GIVE_WAY_BACKOFF_S", (0.01, 0.02))
        monkeypatch.setattr(app, "MEM_WAIT_S", 3)
        starts = []

        def reclaim(want, owner):
            s.box["avail"] += GiB
            return GiB

        s.kp.add_reclaimer("idle_side", reclaim)

        def make(cur, left):
            starts.append(s.res.resume_estimate(cur.tolist(), len(cur))[0])
            s.prefill()
            yield from range(left)

        out = list(s.h._recomputing(s.pool, s.rec.request_id, s.rec, True, s.prompt, 3, None,
                                    make, admit={"home": s.home}))
        assert out == [0, 1, 2] and s.rec.gave_way == 1
        assert starts == [356352, 356352] and s.calls[0] == 356352, starts
        assert s.rec.ws_rows == 12540 and not s.pages.trims
        assert s.adm.stats["raise_refused"] == 1


def test_reclaim_rechecks_the_checkpoint_before_reserving():
    with _slot(4, 293494, 292835, [286720, 290816]) as s:
        s.box["avail"] = 10 * GiB

        def reclaim(want, owner):
            del s.res.anchors[290816]
            s.box["avail"] += GiB
            return GiB

        s.kp.add_reclaimer("caches", reclaim)
        assert s.admit()
        assert s.rec.ws_rows == 6774
        assert s.prefill()[1:] == (286720, 6774)
        assert not s.adm.stats.get("raised")


def test_unreadable_disk_entry_cannot_cost_the_resident_prefix(monkeypatch):
    # A disk entry can disappear between candidate() and maybe_restore(). On
    # this turn its optimistic 4,348 rows fit, but the resident 8,444 do not.
    with _slot(1, 368892, 362482, [360448]) as s:
        from unittest.mock import Mock
        disk = types.SimpleNamespace(min_tokens=16384, candidate=Mock(return_value=("disk", 364544)),
                                     maybe_restore=Mock(return_value=None), current=Mock(return_value=None),
                                     save_resident=Mock(return_value=None))
        s.res.spiller = disk
        assert s.admit(stream=True) and s.rec.ws_rows == 4348
        s.box["avail"] = 10 * GiB + s.mem.workspace_rows(s.n, 7000)
        monkeypatch.setattr(app, "KV_GIVE_WAY_BACKOFF_S", (0.01, 0.02))
        monkeypatch.setattr(app, "MEM_WAIT_S", 3)
        disk.candidate.reset_mock()

        def reclaim(want, owner):
            s.box["avail"] += GiB
            return GiB

        def make(cur, left):
            assert s.prefill()[1:] == (360448, 8444)
            yield from range(left)

        s.kp.add_reclaimer("idle_side", reclaim)
        out = list(s.h._recomputing(s.pool, s.rec.request_id, s.rec, True, s.prompt, 3, None,
                                    make, admit={"home": s.home}))
        assert out == [0, 1, 2] and s.rec.gave_way == 1
        assert disk.maybe_restore.called and not disk.candidate.called
        assert not disk.save_resident.called and not s.pages.trims
        assert s.calls[0] == 360448 and s.rec.ws_rows == 8444


def test_a_side_slot_can_replay_hidden_spans_but_cannot_trust_a_stale_route():
    with _slot(5, 12000, 11500, [8192], grid_only=False) as s:
        # The saved end includes 100 hidden tokens. The client's prompt omits them.
        s.res.tokens[100:200] = [3] * 100
        s.res.end = {"at": 11500, "hidden": [(100, [3] * 100)]}
        assert s.admit()
        assert s.res.stats["end_replayed"] == 0
        actual = app._end_replay(s.res, s.prompt.tolist())[0]
        assert len(actual) == 12100
        assert s.rec.ws_rows == len(actual) - s.res.resume_estimate(actual, len(actual))[0] == 600
    for cold in (False, True):
        with _slot(3, 12000, 11500, [4096, 8192]) as s:
            if not cold:
                s.prompt[73] = 9  # unrelated request on the same slot
            assert s.admit(cold=cold)
            assert s.rec.ws_rows == 12000 and s.rec.ws_kind is None


def test_window_grant_cannot_hide_a_lost_anchor_or_allocate_before_the_guard(monkeypatch):
    with _slot(7, 368892, 362482, [356352, 360448]) as s:
        assert s.admit()
        del s.res.anchors[360448]
        key = s.rec.request_id
        base = s.adm.held[key]
        s.box["avail"] = 11 * GiB + base
        monkeypatch.setattr(cache, "PREFILL_WINDOW", 16384)
        monkeypatch.setattr(cache, "WINDOW_GRANT", lambda size: s.adm.window(key, size)[0])
        s.eng.window_bytes = lambda plan, lines: GiB
        s.eng.window_ok = lambda start: True

        def forbidden(*args, **kw):
            raise AssertionError("allocated a window or ran a forward before the memory check")

        s.eng.prefill_window = forbidden
        monkeypatch.setattr(cache, "state_empty", forbidden)
        try:
            s.prefill()
        except app.ForwardShort as exc:
            assert exc.start == 356352 and exc.fwd == 12540
        else:
            raise AssertionError("the extra window reservation hid the missing 4096 rows")
        assert s.adm.win[key] == GiB and s.adm.held[key] == base + GiB
        assert not s.calls and not getattr(cache.LAYER, "mark", None)
        s.adm.release(key)
        assert key not in s.adm.win and key not in s.adm.held


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
