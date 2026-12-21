"""Regression tests for single-request prefill loops after low-memory events (CPU only).

Reproduces and guards against the post-burst sawtooth prefill loop where a lone request passes
admission, fails prefill via `ForwardShort` or a real `KVPool.gate` refusal, gives back its own
KV pages (bouncing `MemAvailable` back up), and previously re-entered prefill endlessly:

  1. A failed spill restore (`ForwardShort`) skips the broken spill candidate and carries `min_fwd`
     into `_par_admit` on retry, reclaiming idle memory instead of re-pricing at a small `fwd`.
  2. A zero-progress real `KVPool.gate` refusal ratchets `extra_need` on retry so `_par_admit`
     immediately runs the idle reclaim ladder and succeeds on try 2 instead of oscillating.
  3. When nothing idle can be reclaimed, the ratcheted retry waits in `_par_admit` (0 GPU retries)
     until `MemAvailable` rises, rather than looping in prefill.
  4. `_kv_give_back_own()` empties the CUDA caching allocator even when `shed_n == 0`.
  5. `_kv_reclaim_caches()` does not double-count `shed + empty` (and on CUDA counts only `empty`).
  6. `_pool_refusal_short()` extracts exact shortfall from `_kv_pool_event` and `PoolFull` text,
     and ignores synthetic `PoolFull` messages.

Run: python tests/test_prefill_loop_memory.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import torch  # noqa: E402
from engine import capture_lock, kvpool  # noqa: E402
from server import slots  # noqa: E402
from server.api import usage  # noqa: E402

GiB = slots.GiB
MiB = slots.MiB


def _app():
    from server import app
    return app


class _DummyWFile(io.BytesIO):
    def flush(self):
        pass


class _H:
    def __init__(self, app):
        self._app = app
        self.wfile = _DummyWFile()
        self.connection = None
        self._mem_wait = False
        self._mem_refusal = None
        self._mem_refused = None

    def _client_gone(self):
        return False

    def _busy(self, code, msg, retry=None):
        self._busy_sent = (code, msg, retry)

    def _send_bytes(self, code, body, ct="application/json", headers=None):
        self._sent = (code, body, ct, headers)

    def _par_admit(self, *a, **kw):
        return self._app.Handler._par_admit(self, *a, **kw)

    def _recomputing(self, *a, **kw):
        return self._app.Handler._recomputing(self, *a, **kw)


class _FakePages:
    def __init__(self, pool, box, row_bytes=4096, owner="slot0"):
        self.pool = pool
        self.box = box
        self.row_bytes = int(row_bytes)
        self.owner = owner
        self.rows = 0
        self.trims = 0
        self.bufs = [types.SimpleNamespace(outer=1, row_bytes=self.row_bytes, page=2 << 20)]

    def committed_bytes(self) -> int:
        return self.rows * self.row_bytes

    def need_bytes(self, rows: int) -> int:
        return max(0, int(rows) - self.rows) * self.row_bytes

    def ensure(self, rows: int) -> None:
        need = self.need_bytes(rows)
        if need > 0:
            self.pool.gate(self.owner, need)
            self.box["avail"] -= need
            self.rows = int(rows)

    def trim(self, rows: int = 0) -> int:
        self.trims += 1
        old = self.rows
        self.rows = min(self.rows, int(rows))
        freed = (old - self.rows) * self.row_bytes
        self.box["avail"] += freed
        return freed


class _FakeSpill:
    def __init__(self, resume_at: int):
        self.resume_at = int(resume_at)
        self.calls = 0

    def candidate(self, res, keys, n_minus_1, replay, mm_ok=False):
        self.calls += 1
        return (types.SimpleNamespace(eid="e1"), min(self.resume_at, int(n_minus_1)))

    def current(self, res):
        return None


class _FakeRes:
    def __init__(self, spiller=None):
        self.valid = 0
        self.owner = "conv-1"
        self.spiller = spiller
        self._stash = None
        self.end = None
        self.end_hold = False

    def resume_estimate(self, keys, n, mm_ok=False):
        return 0, None


class _FakeMem:
    LEVELS = ("l1", "l2")

    def __init__(self, peak=80 * GiB, ws_per_tok=64 * 1024, shed_bytes=GiB, empty_bytes=GiB):
        self.on = True
        self.peak = int(peak)
        self.ws_per_tok = int(ws_per_tok)
        self.shed_bytes = int(shed_bytes)
        self.empty_bytes = int(empty_bytes)
        self.ws_now = 0
        self.stats = {"empties": 0, "empty_ms": 0.0}
        self.empties = []
        self.dones = 0
        self.prefill_dones = 0

    def workspace_rows(self, n, fwd, line=True):
        return max(256 * MiB, int(fwd) * self.ws_per_tok)

    def memory(self):
        return 40 * GiB, 42 * GiB

    def gate(self, n, rows=None, others=0, count=True, ceiling=True):
        return None

    def admit_over_peak(self, *a, **kw):
        return None

    def shed(self, lv, why, safe=True):
        return self.shed_bytes

    def empty(self, why):
        self.empties.append(why)
        self.stats["empties"] += 1
        return self.empty_bytes

    def prefill_done(self):
        self.prefill_dones += 1

    def done(self):
        self.dones += 1
        return self.empty_bytes


def test_spill_candidate_forward_short_does_not_loop():
    """When spill restore fails and `_forward_backstop` raises `ForwardShort(fwd=N)`, `_recomputing`
    must pass `skip_spill=True` and `min_fwd=N` to `_par_admit` so retry prices full rows, runs
    idle reclaim, and does not bounce back into `ForwardShort`."""
    app = _app()
    n = 65_536
    box = {"avail": int(12.0 * GiB)}
    sp = _FakeSpill(resume_at=n - 64)
    res = _FakeRes(spiller=sp)
    mem = _FakeMem(peak=90 * GiB, ws_per_tok=64 * 1024)  # 65k rows -> 4.0 GiB ws; 64 rows -> 0.25 GiB ws
    adm = slots.Admission(10 * GiB, meminfo=lambda: {"MemAvailable": box["avail"]}, growth=lambda: 0)
    kp = slots.GuardedPool(hard_floor=10 * GiB, margin_rows=0, meminfo=lambda: box["avail"],
                           on_event=app._kv_pool_event)
    adm.pool_floor = kp.floor_at
    reclaimed = []

    def reclaim_idle_side(want, owner):
        reclaimed.append(want)
        box["avail"] += 6 * GiB
        return 6 * GiB

    kp.add_reclaimer("idle_side", reclaim_idle_side)
    pages = _FakePages(kp, box, row_bytes=4096)
    eng = types.SimpleNamespace(kv=types.SimpleNamespace(pages=pages, max_len=262_144, length=0))
    pool = types.SimpleNamespace(admission=adm, turn=None, burst=None, running=lambda: 1, slots=[])
    h = _H(app)
    rec = usage.RequestRecord("chatcmpl-spill", "chat", True)
    prompt = torch.zeros(n, dtype=torch.long)

    old_pool, old_bk, old_wait, old_state = (
        kvpool.POOL, app.KV_GIVE_WAY_BACKOFF_S, app.MEM_WAIT_S, dict(app.STATE)
    )
    kvpool.POOL = kp
    app.KV_GIVE_WAY_BACKOFF_S = (0.01, 0.02)
    app.MEM_WAIT_S = 5.0
    app.STATE.clear()
    app.STATE.update(mem=mem, mem_load={"allocated": 40 * GiB}, engine=eng, resident=res,
                     pool=pool, queue_timeout=5.0, prefix_chunk=4096)
    tries = []
    try:
        # Initial admission hits the spill candidate (fwd=64 -> ws=0.25 GiB) and passes at 12 GiB free
        assert h._par_admit(pool, "cid-spill", prompt, rec=rec, max_new=64, stream=True)
        assert rec.ws_kind == "spill" and rec.ws_rows == 64, vars(rec)
        sp_calls_after_first = sp.calls

        def make(cur, left):
            tries.append(int(cur.numel()))
            with app._forward_ask("cid-spill", int(cur.numel())):
                # Restore fails -> prefill starts at 0 (fwd = n)
                short = app._forward_backstop(0)
                if short is not None:
                    raise short
            yield from range(1, left + 1)

        out = list(h._recomputing(pool, "cid-spill", rec, True, prompt, 8, None, make))
    finally:
        slots.bind(None)
        kvpool.POOL = old_pool
        app.KV_GIVE_WAY_BACKOFF_S = old_bk
        app.MEM_WAIT_S = old_wait
        app.STATE.clear()
        app.STATE.update(old_state)

    assert out == list(range(1, 9)), out
    assert len(tries) == 2 and rec.gave_way == 1, (tries, rec.gave_way)
    assert sp.calls == sp_calls_after_first, "retry must skip the failed spill candidate"
    assert rec.ws_rows == n and reclaimed, (rec.ws_rows, reclaimed)
    return f"1 give-way, skipped broken spill, reclaimed {reclaimed[0] / GiB:.1f} GiB, finished in 2 tries"


def test_single_request_gate_refusal_ratchets_headroom_and_triggers_reclaim():
    """Exact sawtooth replay: lone request passes admission at 12.5 GiB, unpriced 2.5 GiB prefill
    workspace drops MemAvailable so `KVPool.gate` refuses at 9.5 < 10.0 GiB; give-back restores
    12.5 GiB. On retry, `extra_need` forces `_par_admit` to run idle reclaim (freeing 6 GiB) and
    the request succeeds on try 2 instead of looping forever."""
    app = _app()
    n = 4096
    box = {"avail": int(12.5 * GiB)}
    # Admission floor 8 GiB, KVPool hard_floor 10 GiB: initial check passes at 12.5 GiB
    # (12.5 - 2.7 = 9.8 >= 8.0 and after_p = 12.5 - 1.5 = 11.0 >= 10.0), while unpriced 2.6 GiB
    # prefill workspace drops MemAvailable to 9.9 -> KVPool.gate refuses at 9.4 < 10.0.
    adm = slots.Admission(8 * GiB, meminfo=lambda: {"MemAvailable": box["avail"]}, growth=lambda: 0)
    kp = slots.GuardedPool(hard_floor=10 * GiB, margin_rows=0, meminfo=lambda: box["avail"],
                           on_event=app._kv_pool_event)
    adm.pool_floor = kp.floor_at
    reclaimed = []

    def reclaim_idle(want, owner):
        # Simulate real admission-only reclaim (e.g., graphs under `_turn_mine` or waiting on
        # spill I/O under `_RECLAIM.wait`), which cannot run inside `KVPool.gate`.
        if not getattr(app._RECLAIM, "wait", False):
            return 0
        reclaimed.append(want)
        box["avail"] += 6 * GiB
        return 6 * GiB

    kp.add_reclaimer("idle_side", reclaim_idle)
    pages = _FakePages(kp, box, row_bytes=128 * 1024)  # 4096 rows = 0.5 GiB KV
    eng = types.SimpleNamespace(kv=types.SimpleNamespace(pages=pages, max_len=65_536, length=0))
    pool = types.SimpleNamespace(admission=adm, turn=None, burst=None, running=lambda: 1, slots=[])
    h = _H(app)
    rec = usage.RequestRecord("chatcmpl-saw", "chat", True)
    prompt = torch.zeros(n, dtype=torch.long)

    old_pool, old_bk, old_wait, old_state = (
        kvpool.POOL, app.KV_GIVE_WAY_BACKOFF_S, app.MEM_WAIT_S, dict(app.STATE)
    )
    kvpool.POOL = kp
    app.KV_GIVE_WAY_BACKOFF_S = (0.01, 0.02)
    app.MEM_WAIT_S = 5.0
    app.STATE.clear()
    app.STATE.update(engine=eng, resident=_FakeRes(), pool=pool, queue_timeout=5.0)
    tries = []
    try:
        assert h._par_admit(pool, "cid-saw", prompt, rec=rec, max_new=64, stream=True)

        def make(cur, left):
            tries.append(box["avail"])
            # Simulate 2.6 GiB unemptied prefill workspace lowering MemAvailable before KV commit
            box["avail"] -= int(2.6 * GiB)
            try:
                pages.ensure(int(cur.numel()))  # 0.5 GiB commit: at 12.5 -> 9.4 < 10.0 raises PoolFull!
            finally:
                box["avail"] += int(2.6 * GiB)  # freed when generator unwinds
            yield from range(1, left + 1)

        out = list(h._recomputing(pool, "cid-saw", rec, True, prompt, 6, None, make))
    finally:
        slots.bind(None)
        kvpool.POOL = old_pool
        app.KV_GIVE_WAY_BACKOFF_S = old_bk
        app.MEM_WAIT_S = old_wait
        app.STATE.clear()
        app.STATE.update(old_state)

    assert out == list(range(1, 7)), out
    assert len(tries) == 2 and getattr(rec, "gave_way", 0) == 1 and reclaimed, (tries, vars(rec), reclaimed)
    return f"try1={tries[0] / GiB:.1f} GiB -> reclaimed -> try2={tries[1] / GiB:.1f} GiB, 0 loop"


def test_single_request_gate_refusal_waits_without_prefill_loop_when_nothing_reclaims():
    """When nothing idle can be reclaimed at 12.5 GiB, a ratcheted retry waits inside `_par_admit`
    (streaming paused comments, 0 GPU re-prefills) until external memory frees, then finishes."""
    app = _app()
    n = 4096
    box = {"avail": int(12.5 * GiB)}
    adm = slots.Admission(8 * GiB, meminfo=lambda: {"MemAvailable": box["avail"]}, growth=lambda: 0)
    kp = slots.GuardedPool(hard_floor=10 * GiB, margin_rows=0, meminfo=lambda: box["avail"],
                           on_event=app._kv_pool_event)
    adm.pool_floor = kp.floor_at
    pages = _FakePages(kp, box, row_bytes=128 * 1024)
    eng = types.SimpleNamespace(kv=types.SimpleNamespace(pages=pages, max_len=65_536, length=0))
    pool = types.SimpleNamespace(admission=adm, turn=None, burst=None, running=lambda: 1, slots=[])
    h = _H(app)
    rec = usage.RequestRecord("chatcmpl-wait", "chat", True)
    prompt = torch.zeros(n, dtype=torch.long)

    old_pool, old_bk, old_every, old_wait, old_state = (
        kvpool.POOL, app.KV_GIVE_WAY_BACKOFF_S, app.MEM_LINE_EVERY_S, app.MEM_WAIT_S, dict(app.STATE)
    )
    kvpool.POOL = kp
    app.KV_GIVE_WAY_BACKOFF_S = (0.02, 0.04)
    app.MEM_LINE_EVERY_S = 0.05
    app.MEM_WAIT_S = 5.0
    app.STATE.clear()
    app.STATE.update(engine=eng, resident=_FakeRes(), pool=pool, queue_timeout=5.0)
    tries = []
    seen_before_free = []

    def free_later():
        time.sleep(0.35)
        seen_before_free.append(len(tries))
        box["avail"] = int(18.0 * GiB)

    th = threading.Thread(target=free_later, daemon=True)
    try:
        assert h._par_admit(pool, "cid-wait", prompt, rec=rec, max_new=64, stream=True)
        th.start()

        def make(cur, left):
            tries.append(box["avail"])
            box["avail"] -= int(2.6 * GiB)
            try:
                pages.ensure(int(cur.numel()))
            finally:
                box["avail"] += int(2.6 * GiB)
            yield from range(1, left + 1)

        out = list(h._recomputing(pool, "cid-wait", rec, True, prompt, 6, None, make))
        th.join(5)
    finally:
        slots.bind(None)
        kvpool.POOL = old_pool
        app.KV_GIVE_WAY_BACKOFF_S = old_bk
        app.MEM_LINE_EVERY_S = old_every
        app.MEM_WAIT_S = old_wait
        app.STATE.clear()
        app.STATE.update(old_state)

    assert seen_before_free == [1], f"prefill looped while memory stayed low: {seen_before_free}"
    assert out == list(range(1, 7)) and len(tries) == 2 and rec.gave_way == 1, (out, tries, rec.gave_way)
    raw = h.wfile.getvalue().decode("utf-8", errors="replace")
    assert ": paused: waiting for memory (" in raw, raw
    return f"stayed in admission wait (tries={len(tries)}), finished once memory freed"


def test_kv_give_back_own_empties_allocator_even_when_shed_is_zero():
    """`_kv_give_back_own` must call `_try_empty_allocator` even when resident had 0 buffers to shed."""
    app = _app()
    mem = _FakeMem(shed_bytes=0, empty_bytes=512 * MiB)
    box = {"avail": 10 * GiB}
    kp = slots.GuardedPool(hard_floor=8 * GiB, margin_rows=0, meminfo=lambda: box["avail"])
    pages = _FakePages(kp, box, row_bytes=4096)
    pages.rows = 1024  # 4 MiB KV
    eng = types.SimpleNamespace(kv=types.SimpleNamespace(pages=pages, max_len=4096, length=1024))
    old_state = dict(app.STATE)
    app.STATE.clear()
    app.STATE.update(engine=eng, resident=_FakeRes(), mem=mem, disk_cache=None)
    try:
        got = app._kv_give_back_own()
    finally:
        app.STATE.clear()
        app.STATE.update(old_state)
    assert mem.empties == ["kv_pool"], mem.empties
    assert got == 4 * MiB + 512 * MiB, got
    return f"emptied allocator with shed_n=0 ({got // MiB} MiB)"


def test_kv_reclaim_caches_does_not_double_count_shed_and_empty():
    """`_kv_reclaim_caches` must never sum `shed + empty` into 2x reported reclaim bytes."""
    app = _app()
    mem = _FakeMem(shed_bytes=2 * GiB, empty_bytes=2 * GiB)
    old_state = dict(app.STATE)
    app.STATE.clear()
    app.STATE.update(mem=mem)
    try:
        # want = 3 GiB: level 1 sheds 2 GiB + empties 2 GiB -> must count 2 GiB (NOT 4 GiB), so level 2 runs
        got = app._kv_reclaim_caches(3 * GiB, "slot0")
        assert got == 4 * GiB and len(mem.empties) == 2, (got, mem.empties)
        # Under simulated CUDA where empty returns 0 (fragmented segments), level 1 must NOT satisfy want
        mem2 = _FakeMem(shed_bytes=2 * GiB, empty_bytes=0)
        app.STATE["mem"] = mem2
        orig_cuda = app.torch.cuda.is_available
        app.torch.cuda.is_available = lambda: True
        try:
            got_cuda = app._kv_reclaim_caches(1 * GiB, "slot0")
        finally:
            app.torch.cuda.is_available = orig_cuda
        assert got_cuda == 0 and len(mem2.empties) == 2, (got_cuda, mem2.empties)
    finally:
        app.STATE.clear()
        app.STATE.update(old_state)
    return "no double-count on CPU; CUDA counts only emptied reserve bytes"


def test_pool_refusal_short_event_and_message_parsing():
    """`_pool_refusal_short` reads exact shortfall from `_kv_pool_event`, falls back to PoolFull
    message parsing, and returns 0 for synthetic test PoolFull exceptions."""
    app = _app()
    app._KV_LAST_REFUSAL.clear()
    app._kv_pool_event("refused", {"owner": "slot2", "need": 100 * MiB,
                                   "avail": int(9.5 * GiB), "floor": 10 * GiB})
    got = app._pool_refusal_short(kvpool.PoolFull("synthetic"), "slot2")
    assert abs(got - (512 * MiB + 100 * MiB)) <= 2 * MiB, got
    # Second read was popped; synthetic exception now returns 0
    assert app._pool_refusal_short(kvpool.PoolFull("synthetic"), "slot2") == 0
    # Fallback regex parses real KVPool.gate text when on_event was not wired
    msg = "KV pool: committing 64 MiB for slot1 would leave 8.9 GiB available, under the hard floor 10.0 GiB"
    got2 = app._pool_refusal_short(kvpool.PoolFull(msg), "slot1")
    assert abs(got2 - int(1.1 * GiB)) <= 4 * MiB, got2
    # Sub-51 MiB refusal rounded to 1 decimal place (`10.0 GiB ... 10.0 GiB`) still yields 256 MiB floor
    msg_small = "KV pool: committing 50 MiB for slot1 would leave 10.0 GiB available, under the hard floor 10.0 GiB"
    got3 = app._pool_refusal_short(kvpool.PoolFull(msg_small), "slot1")
    assert got3 == 256 * MiB, got3
    # Synthetic fake-engine PoolFull messages carry a trailing marker and must return 0
    msg_fake = "KV pool: committing 4 MiB for slot1 would leave 8.4 GiB available, under the hard floor 8.4 GiB (FAKE_PREFILL_POOL_FULL_ONCE)"
    assert app._pool_refusal_short(kvpool.PoolFull(msg_fake), "slot1") == 0
    return f"event={got // MiB} MiB, msg={got2 // MiB} MiB, rounded={got3 // MiB} MiB, synthetic=0"


def test_multi_lane_peer_drop_does_not_wedge_extra_prefill():
    """Blocker 2 guard: when a peer lane (`pool.running() > 1`) temporarily consumes 22 GiB and
    causes Lane 1 to hit `KVPool.gate`, Lane 1 must NOT latch peer memory into `extra_prefill`
    and wedge once the peer finishes and the box returns to 32 GiB idle."""
    app = _app()
    n = 4096
    box = {"avail": int(32.0 * GiB)}
    adm = slots.Admission(15 * GiB, meminfo=lambda: {"MemAvailable": box["avail"]}, growth=lambda: 0)
    kp = slots.GuardedPool(hard_floor=10 * GiB, margin_rows=0, meminfo=lambda: box["avail"],
                           on_event=app._kv_pool_event)
    adm.pool_floor = kp.floor_at
    pages = _FakePages(kp, box, row_bytes=128 * 1024)
    eng = types.SimpleNamespace(kv=types.SimpleNamespace(pages=pages, max_len=65_536, length=0))
    running_n = [2]
    pool = types.SimpleNamespace(admission=adm, turn=None, burst=None, running=lambda: running_n[0], slots=[])
    h = _H(app)
    rec = usage.RequestRecord("chatcmpl-multi", "chat", True)
    prompt = torch.zeros(n, dtype=torch.long)

    old_pool, old_bk, old_wait, old_state = (
        kvpool.POOL, app.KV_GIVE_WAY_BACKOFF_S, app.MEM_WAIT_S, dict(app.STATE)
    )
    kvpool.POOL = kp
    app.KV_GIVE_WAY_BACKOFF_S = (0.01, 0.02)
    app.MEM_WAIT_S = 3.0
    app.STATE.clear()
    app.STATE.update(engine=eng, resident=_FakeRes(), pool=pool, queue_timeout=3.0)
    tries = []
    try:
        assert h._par_admit(pool, "cid-multi", prompt, rec=rec, max_new=64, stream=True)

        def make(cur, left):
            tries.append(len(tries) + 1)
            if len(tries) == 1:
                box["avail"] -= int(21.9 * GiB)  # peer lane eats 21.9 GiB -> avail 10.1 GiB
                try:
                    pages.ensure(int(cur.numel()))  # 0.5 GiB commit -> 9.6 < 10.0 raises PoolFull
                finally:
                    box["avail"] += int(21.9 * GiB)  # peer finishes immediately -> 32.0 GiB idle
                    running_n[0] = 1
            else:
                pages.ensure(int(cur.numel()))
            yield from range(1, left + 1)

        out = list(h._recomputing(pool, "cid-multi", rec, True, prompt, 6, None, make))
    finally:
        slots.bind(None)
        kvpool.POOL = old_pool
        app.KV_GIVE_WAY_BACKOFF_S = old_bk
        app.MEM_WAIT_S = old_wait
        app.STATE.clear()
        app.STATE.update(old_state)

    assert out == list(range(1, 7)) and len(tries) == 2 and getattr(rec, "gave_way", 0) == 1, (out, tries, vars(rec))
    return "peer 21.9 GiB spike did not wedge Lane 1; resumed cleanly at 32 GiB"


def test_extra_prefill_does_not_leak_into_decode_held_kv():
    """Blocker 3 guard: `extra_prefill` bounds prefill admission only and must not leak into
    `Admission.kv` / `Admission.held` during decode once KV pages are committed."""
    app = _app()
    box = {"avail": int(21.5 * GiB)}
    committed = {"slot0": 0}
    adm = slots.Admission(15 * GiB, meminfo=lambda: {"MemAvailable": box["avail"]}, growth=lambda: 0,
                          committed=lambda owner: committed.get(owner, 0))
    kp = slots.GuardedPool(hard_floor=10 * GiB, margin_rows=0, meminfo=lambda: box["avail"])
    adm.pool_floor = kp.floor_at

    kv_c1 = int(1.5 * GiB)
    ws_c1 = int(1.0 * GiB)
    extra = int(3.5 * GiB)
    ok1, d1 = adm.reserve("c1", ws_c1 + kv_c1, kv=kv_c1, owner="slot0", rows=4096,
                          kv_prompt=kv_c1, extra_prefill=extra)
    assert ok1 and d1["prefill"]["kv"] == kv_c1 + extra, (ok1, d1)
    # Simulate c1 committing all 1.5 GiB of its KV pages and finishing prefill
    committed["slot0"] = kv_c1
    adm.prefilled("c1")
    held_ws, held_kv = adm._held()
    assert held_ws == 0 and held_kv == 0, (held_ws, held_kv)
    # Concurrent c2 needing 4.0 GiB passes cleanly at 21.5 - 4.0 = 17.5 >= 15.0
    ok2, d2 = adm.reserve("c2", int(4.0 * GiB), kv=int(1.0 * GiB), owner="slot1", rows=2048,
                          kv_prompt=int(1.0 * GiB))
    assert ok2 and d2["kv_reserved"] == 0, (ok2, d2)
    adm.release("c1")
    adm.release("c2")
    return "extra_prefill stripped after admission; held_kv=0 during decode"


def test_par_prefilled_tolerates_missing_or_raising_meminfo_under_cuda():
    """`_par_prefilled` must never raise when `adm` lacks `meminfo` or `meminfo()` raises under CUDA."""
    app = _app()
    mem = _FakeMem()
    old_state = dict(app.STATE)
    orig_cuda = app.torch.cuda.is_available
    app.torch.cuda.is_available = lambda: True
    try:
        for adm in (
            types.SimpleNamespace(prefilled=lambda cid: None),
            types.SimpleNamespace(prefilled=lambda cid: None, cap=15 * GiB,
                                  meminfo=lambda: (_ for _ in ()).throw(OSError("proc gone"))),
        ):
            app.STATE.clear()
            app.STATE.update(mem=mem, pool=types.SimpleNamespace(admission=adm))
            app._par_prefilled("cid-x")
    finally:
        app.torch.cuda.is_available = orig_cuda
        app.STATE.clear()
        app.STATE.update(old_state)
    assert mem.prefill_dones == 2, mem.prefill_dones
    return "missing/raising adm.meminfo handled cleanly under CUDA"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
