"""Regression tests for TandemEngine memory reclaim & retention fixes (Bugs 1-4 + Bonus A-E).

Covers:
  1. Bug 1 & Bonus A/B/C/E: idle/written/unwritten side reclaim, slot 0 reclaim, give-back-own,
     carry-from-side, warm-up clear, and `_memory_release` release `anchors_free`, `_stash_bufs`,
     and `_pend_bufs` (`prompt_end`) and invoke `mem.empty(...)` under `capture_lock.GUARD`.
  2. Bug 2 & Bonus D: `LockedEmbedCache` is registered under `Budget` `"stash_idle"`, safe under
     concurrent get/put/`MMContext.embeds`/shed/`memlimits.apply`, cleared by `/v1/cache/clear`
     and `setup_api.clear_live`, and accounted in `memsplit.split` and `_par_budgets_left`.
  3. Bug 3: side-slot stash budget scales from `--resident-stash-gb` / `--parallel` (unless
     explicitly overridden via `QWEN38_SIDE_STASH_GB`), and `_idle_memory_once` settles stale
     `stash_waiting` after `STASH_IDLE_S` without breaking immediate post-guest retention.
  4. Bug 4: post-turn `kv_trim_current` clamps `eng.kv.length` to live `res.valid`, fences
     `disk_cache` before `pages.trim` outside `capture_lock.GUARD` (SRV-885), and idle maintenance
     trims `_older_copy` / NVMe-current long-idle slots plus one-shot watermarked allocator reserve.

Run: python tests/test_memory_reclaim_bugs.py
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

for _k in ("NORM", "GDN", "HEAD", "ATTN", "GDNBLOCK", "GDNTREE", "GDNPRE"):
    os.environ.setdefault(f"QWEN38_FUSED_{_k}", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine import cache, capture_lock, disk_cache, kvpool, spill  # noqa: E402
from engine.cache import Budget, ResidentPrefix  # noqa: E402
from engine.vision import Image, MMContext, Span  # noqa: E402
from server import app, memlimits, memsplit, setup_api, slots as S  # noqa: E402
from test_cache import fresh, tokens  # noqa: E402

CH = 32
GIB = 1 << 30
MIB = 1 << 20
HUGE = 10 ** 15


def _fake_pages(committed: int = GIB, page_rows: int = 4096, on_trim=None):
    """Minimal PagedSet stand-in tracking trim calls and committed bytes."""
    state = {"committed": int(committed), "trims": [], "rows": committed}

    def trim(rows: int = 0) -> int:
        if on_trim is not None:
            on_trim(int(rows))
        state["trims"].append(int(rows))
        before = state["committed"]
        if rows <= 0:
            after = 0
        else:
            rounded = ((int(rows) + page_rows - 1) // page_rows) * page_rows
            after = min(before, rounded * 256)
        state["committed"] = after
        state["rows"] = 0 if rows <= 0 else ((int(rows) + page_rows - 1) // page_rows) * page_rows
        return max(0, before - after)

    return SimpleNamespace(
        committed_bytes=lambda: state["committed"],
        trim=trim,
        margin=lambda: 0,
        rows=HUGE,
        ensure=lambda n: None,
        trims=state["trims"],
        state=state,
    )


def _populate_resident(eng, mem=None, *, owner="chat-1", seed=11, with_stash=True,
                       with_pend=True, with_free=True, with_pin=False, with_park=False):
    """Build a real ResidentPrefix with live anchors, free anchor buffers, stash, and prompt_end."""
    res = ResidentPrefix(
        16 * MIB, CH, tail=2, stash_bytes=8 * MIB, guest_max=64, guest_frac=1.0,
        pin_bytes=(8 * MIB if with_pin else 0),
        park_bytes=(16 * MIB if with_park else 0),
        mem=mem, end=True,
    )
    ids = tokens(96, seed=seed)
    with torch.no_grad():
        cache.prefill(eng, None, ids, "cpu", store=None, resident=res, chunk=CH, conv_id=owner, mem=mem)
        res.keep_prompt_end(eng, None, ids, len(ids))
        if with_free:
            # Recycle one anchor buffer into _free (simulating a prior clear/eviction).
            buf = cache.state_clone(eng)
            res._free.append(buf)
            res._allocated += 1
        if with_stash:
            res._stash_bufs = [torch.zeros((16, 4), dtype=torch.float32)]
            res._stash_rows = 16
            res._stash = {"start": 0, "rows": 16, "views": []}
        if with_pin:
            res._pin_bufs = [torch.zeros((8, 4), dtype=torch.float32)]
            res.pin_rows = 8
        if with_park:
            res._park_bufs = [torch.zeros((16, 4), dtype=torch.float32)]
            res.park_rows = 16
            res.park_owner = "parked-chat"
        if not with_pend:
            res._pend_bufs = None
            res.pend = None
    return res, ids


def _guard_budget(alloc_box, *, empty_drop=128 * MIB):
    """Budget backed by mutable [alloc, reserved] box that records empty() calls and GUARD state."""
    empties = []

    def _empty():
        empties.append((capture_lock.held(), alloc_box[0], alloc_box[1]))
        alloc_box[1] = max(alloc_box[0], alloc_box[1] - empty_drop)

    mem = Budget(
        100 * GIB, 120 * GIB, 0,
        probe=lambda: (alloc_box[0], alloc_box[1]),
        empty=_empty,
    )
    mem._empties = empties
    return mem


def _assert_resident_drained(res, label: str):
    own = res.owners()
    assert own["anchors"] == 0, (label, own)
    assert own["anchors_free"] == 0, (label, own)
    assert own["stash"] == 0, (label, own)
    assert own["prompt_end"] == 0, (label, own)
    assert own["stash_waiting"] is False, (label, own)


# ------------------------------------------------------------------ Bug 1 + Bonus A/B/C/E

def test_bug1_reclaim_releases_anchors_free_stash_and_pend_and_empties_allocator():
    saved_keys = ("engine", "drafter", "resident", "mem", "pool", "spill", "disk_cache",
                  "state_store", "response_cache", "end_align", "max_len", "side_carried")
    saved = {k: dict.get(app.STATE, k) for k in saved_keys}
    old_pool = kvpool.POOL
    old_debug = capture_lock.DEBUG
    capture_lock.DEBUG = True
    try:
        # 1. _kv_reclaim_written, _kv_reclaim_side, _kv_reclaim_unwritten
        for mode in ("written", "side", "unwritten"):
            eng = fresh(seed=3)
            eng.kv.pages = _fake_pages(committed=GIB)
            box = [10 * GIB, 12 * GIB]
            mem = _guard_budget(box)
            res, _ = _populate_resident(eng, mem=mem, owner=f"chat-{mode}", seed=10)
            assert res.owners()["anchors"] > 0 and res.owners()["anchors_free"] > 0
            assert res.owners()["stash"] > 0 and res.owners()["prompt_end"] > 0

            slot = S.Slot(1, 512, values={"engine": eng, "resident": res, "drafter": None,
                                          "slot_view": {"k": 1}})
            dict.__setitem__(app.STATE, "mem", mem)
            dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512), slot]))
            dict.__setitem__(app.STATE, "resident", None)
            if mode == "written":
                dict.__setitem__(app.STATE, "spill", SimpleNamespace(
                    current=lambda r: SimpleNamespace(eid="e-written") if r is res else None))
                got = app._kv_reclaim_written(GIB, "slot0")
            elif mode == "side":
                dict.__setitem__(app.STATE, "spill", None)
                got = app._kv_reclaim_side(GIB, "slot0")
            else:
                dict.__setitem__(app.STATE, "spill", None)
                got = app._kv_reclaim_unwritten(GIB, "slot0")
            assert got > GIB, (mode, got)
            _assert_resident_drained(res, mode)
            assert eng.kv.length == 0 and eng.kv.pages.trims == [0], mode
            assert slot.values["slot_view"] is None and slot.carry is None
            assert mem._empties and all(held for held, _, _ in mem._empties), (mode, mem._empties)

        # 2. _kv_reclaim_slot0
        eng0 = fresh(seed=4)
        eng0.kv.pages = _fake_pages(committed=GIB)
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        res0, _ = _populate_resident(eng0, mem=mem, owner="chat-slot0", seed=12, with_stash=True)
        res0._stash = None  # idle stash buffer on slot0
        dict.__setitem__(app.STATE, "engine", eng0)
        dict.__setitem__(app.STATE, "drafter", None)
        dict.__setitem__(app.STATE, "resident", res0)
        dict.__setitem__(app.STATE, "mem", mem)
        dict.__setitem__(app.STATE, "pool", None)
        dict.__setitem__(app.STATE, "spill", None)
        dict.__setitem__(app.STATE, "disk_cache", None)
        got0 = app._kv_reclaim_slot0(GIB, "slot1")
        assert got0 > GIB, got0
        _assert_resident_drained(res0, "slot0")
        assert eng0.kv.length == 0 and eng0.kv.pages.trims == [0]
        assert mem._empties and all(held for held, _, _ in mem._empties)

        # 3. _kv_give_back_own (slot 0)
        eng_own = fresh(seed=5)
        eng_own.kv.pages = _fake_pages(committed=GIB)
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        res_own, _ = _populate_resident(eng_own, mem=mem, owner="chat-own", seed=13, with_stash=True)
        res_own._stash = None
        dict.__setitem__(app.STATE, "engine", eng_own)
        dict.__setitem__(app.STATE, "resident", res_own)
        dict.__setitem__(app.STATE, "mem", mem)
        S.bind(None)
        got_own = app._kv_give_back_own()
        assert got_own > GIB, got_own
        _assert_resident_drained(res_own, "give_back_own")
        assert eng_own.kv.length == 0 and eng_own.kv.pages.trims == [0]
        assert mem._empties and all(held for held, _, _ in mem._empties)

        # 4. _carry_from_side (Bonus A: frees side_res buffers + resets seng.kv.length & pages.trim(0),
        #    without calling mem.empty on the hot TTFT path)
        eng0 = fresh(seed=6)
        seng = fresh(seed=6)
        seng.kv.pages = _fake_pages(committed=GIB)
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        res0 = ResidentPrefix(16 * MIB, CH, tail=2, stash_bytes=4 * MIB, mem=mem, end=True)
        sres, sids = _populate_resident(seng, mem=mem, owner="chat-carry", seed=14, with_stash=True)
        sres._stash = None
        side_slot = S.Slot(1, 512, values={"engine": seng, "resident": sres, "drafter": None,
                                           "slot_view": {"k": 1}})
        side_slot.carry = {
            "gen": side_slot.gen, "t": time.monotonic(), "at": len(sids),
            "tokens": list(sids), "owner": "chat-carry", "n_prompt": len(sids),
            "hidden": [], "mark": None, "delta": 0, "mm": False,
        }
        dict.__setitem__(app.STATE, "engine", eng0)
        dict.__setitem__(app.STATE, "drafter", None)
        dict.__setitem__(app.STATE, "resident", res0)
        dict.__setitem__(app.STATE, "mem", mem)
        dict.__setitem__(app.STATE, "max_len", 512)
        dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512), side_slot]))
        dict.__setitem__(app.STATE, "disk_cache", None)
        dict.__setitem__(app.STATE, "end_align", None)
        info = app._carry_from_side(sids + tokens(8, seed=99), session="chat-carry")
        assert info is not None and info["slot"] == 1, info
        _assert_resident_drained(sres, "carry_from_side")
        assert seng.kv.length == 0 and seng.kv.pages.trims == [0]
        assert side_slot.carry is None and side_slot.values["slot_view"] is None
        assert not mem._empties, "carry must not run empty_cache on the hot TTFT path"

        # 4b. When capture_lock.GUARD is held by another thread, _kv_reclaim_side omits shed_total
        #     from returned bytes because non-blocking empty_cache could not run.
        eng_g = fresh(seed=6)
        eng_g.kv.pages = _fake_pages(committed=GIB)
        box_g = [10 * GIB, 12 * GIB]
        mem_g = _guard_budget(box_g)
        res_g, _ = _populate_resident(eng_g, mem=mem_g, owner="chat-guard", seed=19)
        slot_g = S.Slot(1, 512, values={"engine": eng_g, "resident": res_g, "drafter": None})
        dict.__setitem__(app.STATE, "mem", mem_g)
        dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512), slot_g]))
        dict.__setitem__(app.STATE, "spill", None)
        held_ev = threading.Event()
        rel_ev = threading.Event()

        def _hold_guard():
            with capture_lock.GUARD:
                held_ev.set()
                rel_ev.wait(5)

        th = threading.Thread(target=_hold_guard)
        th.start()
        held_ev.wait(5)
        try:
            got_g = app._kv_reclaim_side(GIB, "slot0")
        finally:
            rel_ev.set()
            th.join(5)
        assert got_g == GIB and not mem_g._empties, (got_g, mem_g._empties)
        _assert_resident_drained(res_g, "side_while_guard_held")

        # 5. _memory_release sheds park + side slots and calls post-reclaim mem.empty("release") under GUARD
        eng0 = fresh(seed=7)
        seng = fresh(seed=7)
        seng.kv.pages = _fake_pages(committed=GIB)
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        res0, _ = _populate_resident(eng0, mem=mem, owner="chat-r0", seed=15, with_park=True)
        res0._stash = None
        sres, _ = _populate_resident(seng, mem=mem, owner="chat-r1", seed=16)
        mem.register("park", lambda safe=False: app._shed_park(res0, safe))
        app._note_parent("parked-chat")
        side_slot = S.Slot(1, 512, values={"engine": seng, "resident": sres, "drafter": None})
        pool = kvpool.KVPool(hard_floor=0, meminfo=lambda: 100 * GIB)
        app._add_kv_reclaimers(pool)
        kvpool.POOL = pool
        dict.__setitem__(app.STATE, "engine", eng0)
        dict.__setitem__(app.STATE, "resident", res0)
        dict.__setitem__(app.STATE, "mem", mem)
        dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512), side_slot]))
        dict.__setitem__(app.STATE, "spill", None)
        try:
            out = app._memory_release(4 * GIB, "sandbox")
        finally:
            app.PARENTS.pop("parked-chat", None)
        assert out["released_bytes"] > 0 and "park" in out["levels"], out
        assert res0.park_rows == 0
        _assert_resident_drained(sres, "memory_release_side")
        assert res0.owners()["anchors_free"] == 0 and res0.owners()["stash"] == 0
        assert any(ev.get("why") == "release" for ev in mem.events if ev.get("kind") == "empty"), mem.events
        assert mem._empties and all(held for held, _, _ in mem._empties)
    finally:
        S.bind(None)
        kvpool.POOL = old_pool
        capture_lock.DEBUG = old_debug
        for k, v in saved.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                dict.__setitem__(app.STATE, k, v)


# ------------------------------------------------------------------ Bug 2 + Bonus D

def test_bug2_image_cache_registered_thread_safe_and_accounted():
    saved_keys = ("engine", "drafter", "resident", "mem", "pool", "image_cache",
                  "state_store", "response_cache", "vision", "end_align",
                  "session_cache", "prefix_cache", "prefix_chunk", "max_len",
                  "disk_cache", "spill", "limits_applied")
    saved = {k: dict.get(app.STATE, k) for k in saved_keys}
    old_debug = capture_lock.DEBUG
    capture_lock.DEBUG = True
    try:
        # 1. LockedEmbedCache registered on Budget "stash_idle" via _load_caches (with and without resident)
        ic = app.LockedEmbedCache(20 * MIB)
        for i in range(5):
            ic.put(f"img-{i}".encode(), torch.ones((512, 1024), dtype=torch.float32))  # 2 MiB each = 10 MiB
        assert ic.bytes == 10 * MIB and ic.report()["entries"] == 5

        eng = fresh(seed=8)
        dict.__setitem__(app.STATE, "engine", eng)
        dict.__setitem__(app.STATE, "drafter", None)
        dict.__setitem__(app.STATE, "image_cache", ic)
        dict.__setitem__(app.STATE, "pool", None)
        dict.__setitem__(app.STATE, "vision", None)
        dict.__setitem__(app.STATE, "disk_cache", None)
        dict.__setitem__(app.STATE, "spill", None)

        for resident_gb in ("0.1", "0"):
            ic.clear()
            for i in range(5):
                ic.put(f"img-{i}".encode(), torch.ones((512, 1024), dtype=torch.float32))
            assert ic.bytes == 10 * MIB
            args = app.parser().parse_args([
                "--resident-gb", resident_gb,
                "--end-anchor", "off",
                "--cache-budget-gb", "0",
                "--suffix-store", "",
            ])
            tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: [])
            app._load_caches(args, eng, None, tok, None)
            mem = dict.get(app.STATE, "mem")
            freed = mem.shed("stash_idle", "ceiling", safe=True)
            assert freed == 10 * MIB, (resident_gb, freed)
            assert ic.bytes == 0 and ic.report()["entries"] == 0

        # 2. Concurrent get/put/MMContext.embeds alongside mem.shed("stash_idle") and memlimits.apply
        ic = app.LockedEmbedCache(16 * MIB)
        dict.__setitem__(app.STATE, "image_cache", ic)
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        mem.register("stash_idle", lambda safe=False: ic.clear())
        dict.__setitem__(app.STATE, "mem", mem)

        class _Tower:
            cfg = SimpleNamespace(spatial_merge_size=2)

            def encode(self, px, grid):
                return torch.full((4, 16), float(px[0].item()), dtype=torch.float32)

        tower = _Tower()
        eng_cfg = SimpleNamespace(rotary_dim=8, mrope_section=[2, 1, 1])
        img0 = Image(pixel_values=torch.tensor([7.0]), grid=(1, 4, 4), digest=b"fixed-digest-0")
        mm = MMContext([1, 2, 3, 4, 5, 6], [Span(start=1, n=4, image=0)], [img0], tower, eng_cfg, cache=ic)
        first_emb = mm.embeds(0)
        assert torch.all(first_emb == 7.0)

        errors = []
        stop = threading.Event()

        def _worker(tid: int):
            try:
                for step in range(80):
                    d = f"t{tid}-k{step % 6}".encode()
                    if step % 3 == 0:
                        ic.put(d, torch.full((64, 64), float(tid), dtype=torch.float32))
                    elif step % 3 == 1:
                        ic.get(d)
                    else:
                        im = Image(pixel_values=torch.tensor([float(tid + 1)]), grid=(1, 4, 4),
                                   digest=d)
                        m = MMContext([1, 2, 3, 4, 5, 6], [Span(start=1, n=4, image=0)],
                                      [im], tower, eng_cfg, cache=ic)
                        out = m.embeds(0)
                        assert out.shape == (4, 16)
            except Exception as exc:                               # noqa: BLE001
                errors.append(exc)

        def _shedder():
            try:
                for i in range(40):
                    if i % 2 == 0:
                        mem.shed("stash_idle", "ceiling", safe=True)
                    else:
                        dict.__setitem__(app.STATE, "limits_applied", {})
                        memlimits.apply(app.STATE, {"VISION_EMBED_MB": 1 if (i % 4 == 1) else 8})
                    time.sleep(0.001)
            except Exception as exc:                               # noqa: BLE001
                errors.append(exc)
            finally:
                stop.set()

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        threads.append(threading.Thread(target=_shedder))
        for t in threads:
            t.start()
        for t in threads:
            t.join(15)
        assert not errors, errors
        with ic._mu:
            actual = sum(v.numel() * v.element_size() for v in ic._d.values())
            assert ic.bytes == actual, (ic.bytes, actual)
        # In-flight MMContext._emb tensor is untouched even after cache sheds/resizes
        assert torch.all(mm._emb[0] == 7.0) and torch.all(mm.embeds(0) == 7.0)

        # 3. memsplit.split accounts image_embeds and sums side slots' resident_prefix; _par_budgets_left too
        ic.set_limits(20 * MIB)
        ic.put(b"acct-1", torch.zeros((256, 1024), dtype=torch.float32))  # 1 MiB
        seng = fresh(seed=9)
        res0, _ = _populate_resident(eng, mem=mem, owner="c0", seed=20, with_pin=True, with_park=True)
        sres, _ = _populate_resident(seng, mem=mem, owner="c1", seed=21)
        side_slot = S.Slot(1, 512, values={"engine": seng, "resident": sres, "drafter": None,
                                           "slot_view": {"v": 1}})
        dict.__setitem__(app.STATE, "resident", res0)
        dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512), side_slot]))
        dict.__setitem__(app.STATE, "state_store", None)
        dict.__setitem__(app.STATE, "response_cache", None)
        sp = memsplit.split(app.STATE, probe=lambda: (40 * GIB, 42 * GIB), avail=lambda: 30 * GIB, pool=None)
        assert sp["parts"]["image_embeds"] == 1 * MIB, sp["parts"]
        assert sp["parts"]["resident_prefix"] == res0.report()["bytes"] + sres.report()["bytes"], sp["parts"]
        g_left, _ = app._par_budgets_left()
        assert g_left >= (ic.budget - ic.bytes) + max(0, sres.budget + sres.stash_budget - sres.bytes)

        # 4. setup_api.clear_live(app, "image_cache") works and returns freed bytes
        freed_live = setup_api.clear_live(app, "image_cache")
        assert freed_live == 1 * MIB and ic.bytes == 0 and ic.report()["entries"] == 0

        # 5. POST /v1/cache/clear clears image_cache, slot0 resident (incl. pin/park/free/stash/pend),
        #    idle side slot resident, and calls mem.empty("clear") under capture_lock.GUARD
        ic.put(b"acct-2", torch.zeros((256, 1024), dtype=torch.float32))
        assert ic.bytes == 1 * MIB
        mem._empties.clear()
        sent = {}

        class _FakeHandler(app.Handler):
            def __init__(self):
                self.path = "/v1/cache/clear?tier=ram"
                self.command = "POST"
                self.request_version = "HTTP/1.1"
                self.client_address = ("127.0.0.1", 0)
                self.headers = {"Content-Length": "2"}
                self.rfile = io.BytesIO(b"{}")

            def _allowed(self, route):
                return True

            def _json(self, code, obj, extra_headers=()):
                sent["code"] = code
                sent["obj"] = obj

        _FakeHandler().do_POST()
        assert sent["code"] == 200, sent
        assert ic.bytes == 0 and ic.report()["entries"] == 0
        _assert_resident_drained(res0, "clear_slot0")
        assert res0.pin_bytes == 0 and res0.park_bytes == 0
        _assert_resident_drained(sres, "clear_side")
        assert side_slot.values["slot_view"] is None
        assert any(ev.get("why") == "clear" for ev in mem.events if ev.get("kind") == "empty"), mem.events
        assert mem._empties and all(held for held, _, _ in mem._empties)
    finally:
        capture_lock.DEBUG = old_debug
        for k, v in saved.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                dict.__setitem__(app.STATE, k, v)


# ------------------------------------------------------------------ Bug 3

def test_bug3_side_stash_scales_with_resident_stash_gb_and_idle_settles_stuck_stash_waiting():
    saved_keys = ("engine", "drafter", "resident", "mem", "pool", "spill", "disk_cache",
                  "slot0_end_mono", "last_end_mono", "draining", "limits_applied",
                  "side_stash_cap", "side_stash_explicit")
    saved = {k: dict.get(app.STATE, k) for k in saved_keys}
    old_env = {k: os.environ.get(k) for k in ("QWEN38_SIDE_STASH_GB", "QSE_SIDE_STASH_GB")}
    old_side_stash = app.SIDE_STASH_GB
    old_side_res = app.SIDE_RESIDENT_GB
    old_debug = capture_lock.DEBUG
    capture_lock.DEBUG = True
    tmp = tempfile.mkdtemp(prefix="qse-bug3-")
    try:
        # Part 3(a): side stash budget scaling with 0.5 GiB floor (min(total, 0.5 GiB) at defaults)
        for k in old_env:
            os.environ.pop(k, None)
        app.SIDE_STASH_GB = 1.0
        app.SIDE_RESIDENT_GB = 0.5
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        res0 = ResidentPrefix(16 * MIB, CH, stash_bytes=GIB, end=True, mem=mem)
        dict.__setitem__(app.STATE, "resident", res0)
        dict.__setitem__(app.STATE, "mem", mem)

        a8 = SimpleNamespace(prefix_chunk=CH, resident_tail=4, resident_guest_max=200,
                             resident_stash_gb=1.0, parallel=8)
        s8 = app._side_resident(a8, object())
        assert s8 is not None and s8.stash_budget == 512 * MIB, s8.stash_budget

        a25 = SimpleNamespace(prefix_chunk=CH, resident_tail=4, resident_guest_max=200,
                              resident_stash_gb=0.25, parallel=8)
        s25 = app._side_resident(a25, object())
        assert s25 is not None and s25.stash_budget == int(0.25 * GIB), s25.stash_budget

        a0 = SimpleNamespace(prefix_chunk=CH, resident_tail=4, resident_guest_max=200,
                             resident_stash_gb=0.0, parallel=8)
        s0 = app._side_resident(a0, object())
        assert s0 is not None and s0.stash_budget == 0, s0.stash_budget

        os.environ["QWEN38_SIDE_STASH_GB"] = "0.75"
        s_env = app._side_resident(a8, object())
        assert s_env is not None and s_env.stash_budget == int(0.75 * GIB), s_env.stash_budget
        os.environ.pop("QWEN38_SIDE_STASH_GB", None)

        os.environ["QSE_SIDE_STASH_GB"] = "0.75"
        s_qse = app._side_resident(a8, object())
        assert s_qse is not None and s_qse.stash_budget == int(0.75 * GIB), s_qse.stash_budget
        os.environ.pop("QSE_SIDE_STASH_GB", None)

        # Fallback shape (test_end_anchor_memory.py:983: no resident_stash_gb or parallel)
        res_fb = ResidentPrefix(16 * MIB, CH, stash_bytes=16 * MIB, end=True, mem=mem)
        dict.__setitem__(app.STATE, "resident", res_fb)
        a_min = SimpleNamespace(prefix_chunk=CH, resident_tail=4, resident_guest_max=200)
        s_fb = app._side_resident(a_min, object())
        assert s_fb is not None and s_fb.stash_budget == 16 * MIB, s_fb.stash_budget

        # memlimits.apply("RESIDENT_STASH_GB") updates both slot 0 and side slots WITHOUT importing server.app
        side_slots = [S.Slot(i, 512, values={"resident": app._side_resident(a8, object())})
                      for i in range(1, 5)]
        dict.__setitem__(app.STATE, "resident", res0)
        dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512)] + side_slots))
        dict.__setitem__(app.STATE, "limits_applied", {})
        saved_app_mod = sys.modules.pop("server.app", None)
        try:
            memlimits.apply(app.STATE, {"RESIDENT_STASH_GB": 0.4})
            assert "server.app" not in sys.modules, "memlimits.apply must never import server.app"
            assert res0.stash_budget == int(0.4 * GIB)
            for s in side_slots:
                assert s.values["resident"].stash_budget == int(0.4 * GIB)
            memlimits.apply(app.STATE, {"RESIDENT_STASH_GB": 0.0})
            assert res0.stash_budget == 0
            for s in side_slots:
                assert s.values["resident"].stash_budget == 0
        finally:
            if saved_app_mod is not None:
                sys.modules["server.app"] = saved_app_mod

        # Part 3(b): stuck slot0 stash_waiting settled by _idle_memory_once -> unblocks spill.backfill
        #            AND SRV-885: disk.fence(0) runs strictly before settle_guest and outside GUARD
        eng0 = fresh(seed=17)
        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        res_long = ResidentPrefix(16 * MIB, CH, tail=2, stash_bytes=16 * MIB,
                                  guest_max=64, guest_frac=0.25, mem=mem, end=True)
        tier = disk_cache.DiskTier(os.path.join(tmp, "tier"), chunk=CH, fingerprint="tier",
                                   min_tokens=CH, free_bytes=lambda p: HUGE,
                                   settings={"mode": "off"}).open()
        sp = spill.SessionSpill(os.path.join(tmp, "tier", "sessions"), chunk=CH, fingerprint="fp",
                                tier=tier, settings={"budget_gb": 1.0, "min_tokens": CH,
                                                     "drain_min_tokens": CH, "idle": "on",
                                                     "idle_s": 10.0, "idle_every_s": 10.0},
                                free_bytes=lambda p: HUGE, floor_bytes=0).open()
        res_long.spiller = sp
        long_ids = tokens(160, seed=30)
        guest_ids = tokens(24, seed=91)
        with torch.no_grad():
            cache.prefill(eng0, None, long_ids, "cpu", store=None, resident=res_long, chunk=CH,
                          conv_id="long-chat", mem=mem)
            # Capture ground-truth resident KV rows before guest overwrites them
            k_orig = eng0.kv.k[:, :, :160, :].clone()
            v_orig = eng0.kv.v[:, :, :160, :].clone()
            cache.prefill(eng0, None, guest_ids, "cpu", store=None, resident=res_long, chunk=CH,
                          conv_id="guest-chat", mem=mem)

        assert res_long._stash is not None and res_long.owners()["stash_waiting"] is True
        assert res_long._stash_bufs is not None and res_long.stash_bytes > 0
        assert eng0.kv.length == len(guest_ids) < res_long.valid

        fence_order = []
        disk_mock = SimpleNamespace(
            fence=lambda k: fence_order.append(("fence", int(k), capture_lock.held())))
        orig_settle = res_long.settle_guest

        def _tracked_settle(eng):
            fence_order.append(("settle", capture_lock.held()))
            return orig_settle(eng)

        res_long.settle_guest = _tracked_settle

        t0 = time.monotonic()
        res_long.t_used = t0 - 100.0
        dict.__setitem__(app.STATE, "engine", eng0)
        dict.__setitem__(app.STATE, "drafter", None)
        dict.__setitem__(app.STATE, "resident", res_long)
        dict.__setitem__(app.STATE, "mem", mem)
        dict.__setitem__(app.STATE, "spill", sp)
        dict.__setitem__(app.STATE, "disk_cache", disk_mock)
        dict.__setitem__(app.STATE, "pool", None)
        dict.__setitem__(app.STATE, "slot0_end_mono", t0)
        dict.__setitem__(app.STATE, "last_end_mono", t0)
        dict.__setitem__(app.STATE, "draining", False)

        # Backfill cannot save slot0 while stash_waiting is True
        assert sp.backfill(app._spill_idle_slots(), now=t0 + 600.0) == []

        # Immediately after turn: stash_waiting stays intact (matches test_cache_prompt / test_end_anchor_memory)
        early = app._idle_memory_once(now=t0 + 1.0)
        assert early["settled"] == 0 and res_long._stash is not None and fence_order == []

        # After STASH_IDLE_S: disk.fence(0) runs BEFORE settle_guest (and outside GUARD), then rows restore
        done = app._idle_memory_once(now=t0 + app.STASH_IDLE_S + 1.0)
        assert done["settled"] == 1 and done["stash_freed"] > 0, done
        assert fence_order == [("fence", 0, False), ("settle", True)], fence_order
        assert res_long._stash is None and res_long.owners()["stash_waiting"] is False
        assert res_long.stats["stash_restored"] == 1
        assert res_long.valid == len(long_ids)
        assert res_long.stash_bytes == 0 and res_long._stash_bufs is None
        assert torch.equal(eng0.kv.k[:, :, :160, :], k_orig)
        assert torch.equal(eng0.kv.v[:, :, :160, :], v_orig)
        assert any(ev.get("why") == "idle_shed" for ev in mem.events if ev.get("kind") == "empty"), mem.events
        assert mem._empties and all(held for held, _, _ in mem._empties)

        # Now SessionSpill.backfill succeeds on slot0!
        saved_sp = sp.backfill(app._spill_idle_slots(), now=t0 + app.STASH_IDLE_S + 600.0)
        assert len(saved_sp) == 1 and sp.current(res_long) is not None, saved_sp

        # Part 3(c): SRV-885 disk.fence(0) strictly before settle_guest in _kv_reclaim_slot0 and _kv_give_back_own
        for site in ("kv_reclaim_slot0", "kv_give_back_own"):
            ev = []
            disk_s = SimpleNamespace(fence=lambda k, e=ev: e.append(("fence", int(k), capture_lock.held())))
            pages_s = _fake_pages(committed=GIB, on_trim=lambda k, e=ev: e.append(("trim", int(k))))
            eng_s = SimpleNamespace(kv=SimpleNamespace(length=512, pages=pages_s))
            res_s = SimpleNamespace(
                valid=1024, owner="chat-s", spiller=None, _stash={"start": 0, "rows": 16, "views": []},
                clear=lambda: None,
            )
            res_s.settle_guest = lambda _e, r=res_s, e=ev: (e.append(("settle", capture_lock.held())),
                                                            setattr(r, "_stash", None))
            dict.__setitem__(app.STATE, "engine", eng_s)
            dict.__setitem__(app.STATE, "resident", res_s)
            dict.__setitem__(app.STATE, "disk_cache", disk_s)
            dict.__setitem__(app.STATE, "spill", None)
            dict.__setitem__(app.STATE, "mem", None)
            S.bind(None)
            if site == "kv_reclaim_slot0":
                app._kv_reclaim_slot0(GIB, "slot1")
            else:
                app._kv_give_back_own()
            assert ev == [("fence", 0, False), ("settle", False), ("trim", 0)], (site, ev)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        capture_lock.DEBUG = old_debug
        app.SIDE_STASH_GB = old_side_stash
        app.SIDE_RESIDENT_GB = old_side_res
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in saved.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                dict.__setitem__(app.STATE, k, v)


# ------------------------------------------------------------------ Bug 4

def test_bug4_post_turn_kv_trim_fences_disk_clamps_length_and_idle_trims_spilled_and_reserve():
    saved_keys = ("engine", "drafter", "resident", "mem", "pool", "spill", "disk_cache",
                  "slot0_end_mono", "last_end_mono", "draining")
    saved = {k: dict.get(app.STATE, k) for k in saved_keys}
    old_pool = kvpool.POOL
    old_debug = capture_lock.DEBUG
    old_wm = app._IDLE_EMPTY_RESERVE[0]
    capture_lock.DEBUG = True
    try:
        kvpool.POOL = kvpool.KVPool(hard_floor=0, meminfo=lambda: 100 * GIB)

        # 1. Post-turn kv_trim_current clamps orphaned eng.kv.length (27,948) down to res.valid (5,948)
        pages6 = _fake_pages(committed=28_672 * 256, page_rows=4096)
        resumed = []
        kv6 = SimpleNamespace(length=27_948, pages=pages6)
        eng6 = SimpleNamespace(kv=kv6, resume_at=lambda n: (setattr(kv6, "length", n), resumed.append(("eng", n))))
        drafter6 = SimpleNamespace(state_resume=lambda n: resumed.append(("drafter", n)))
        res6 = SimpleNamespace(valid=5_948)
        slot6 = S.Slot(6, 65_536, values={"engine": eng6, "resident": res6, "drafter": drafter6})
        slot6.carry = None
        S.bind(slot6)
        try:
            app.kv_trim_current()
        finally:
            S.bind(None)
        assert eng6.kv.length == 5_948, eng6.kv.length
        assert pages6.trims == [5_948] and pages6.state["rows"] == 8_192, pages6.state
        assert ("eng", 5_948) in resumed and ("drafter", 5_948) in resumed, resumed

        # 2. SRV-885: disk.fence(keep) called BEFORE pages.trim(keep) and OUTSIDE capture_lock.GUARD
        for site in ("kv_trim_current", "kv_reclaim_slot0", "kv_give_back_own"):
            events = []
            disk = SimpleNamespace(fence=lambda k, ev=events: ev.append(("fence", int(k), capture_lock.held())))
            pages0 = _fake_pages(committed=GIB, on_trim=lambda k, ev=events: ev.append(("trim", int(k))))
            kv0 = SimpleNamespace(length=12_000, pages=pages0)
            eng0 = SimpleNamespace(kv=kv0, resume_at=lambda n: setattr(kv0, "length", n))
            res0 = SimpleNamespace(valid=4_096, owner="chat-0", spiller=None, _stash=None, clear=lambda: None)
            dict.__setitem__(app.STATE, "engine", eng0)
            dict.__setitem__(app.STATE, "drafter", None)
            dict.__setitem__(app.STATE, "resident", res0)
            dict.__setitem__(app.STATE, "disk_cache", disk)
            dict.__setitem__(app.STATE, "mem", None)
            dict.__setitem__(app.STATE, "pool", None)
            S.bind(None)
            if site == "kv_trim_current":
                app.kv_trim_current()
                assert events == [("fence", 4096, False), ("trim", 4096)], (site, events)
            elif site == "kv_reclaim_slot0":
                app._kv_reclaim_slot0(GIB, "slot2")
                assert events == [("fence", 0, False), ("trim", 0)], (site, events)
            else:
                app._kv_give_back_own()
                assert events == [("fence", 0, False), ("trim", 0)], (site, events)

        # 3. Idle trim: dead _older_copy + NVMe-current long-idle trimmed; active & _comes_back untouched
        t0 = time.monotonic()

        def _mk_slot(idx, owner, t_used, t_end, valid=8192):
            eng = fresh(seed=20 + idx)
            eng.kv.pages = _fake_pages(committed=GIB)
            res, _ = _populate_resident(eng, owner=owner, seed=30 + idx, with_stash=False)
            res.valid = valid
            res.t_used = t_used
            sl = S.Slot(idx, 512, values={"engine": eng, "resident": res, "drafter": None,
                                          "slot_view": {"owner": owner}})
            sl.t_end = t_end
            return sl, eng, res

        now = t0 + app.KV_IDLE_TRIM_S + 120.0
        s_old, e_old, r_old = _mk_slot(1, "chat-A", t_used=t0 - 500.0, t_end=t0 - 500.0)
        s_spilled, e_spilled, r_spilled = _mk_slot(2, "chat-A", t_used=t0, t_end=t0)
        s_active, e_active, r_active = _mk_slot(3, "chat-B", t_used=now - 10.0, t_end=now - 10.0)
        s_parent, e_parent, r_parent = _mk_slot(4, "chat-P", t_used=t0, t_end=t0)

        sp_map = {r_spilled: SimpleNamespace(eid="eid-A"),
                  r_active: SimpleNamespace(eid="eid-B"),
                  r_parent: SimpleNamespace(eid="eid-P")}
        sp = SimpleNamespace(current=lambda r: sp_map.get(r))

        box = [10 * GIB, 12 * GIB]
        mem = _guard_budget(box)
        dict.__setitem__(app.STATE, "engine", None)
        dict.__setitem__(app.STATE, "resident", None)
        dict.__setitem__(app.STATE, "spill", sp)
        dict.__setitem__(app.STATE, "disk_cache", None)
        dict.__setitem__(app.STATE, "mem", mem)
        dict.__setitem__(app.STATE, "pool", S.Pool([S.Slot(0, 512), s_old, s_spilled, s_active, s_parent]))
        dict.__setitem__(app.STATE, "draining", False)
        app.PARENTS["chat-P"] = now - 10.0
        try:
            idle_out = app._idle_memory_once(now=now)
        finally:
            app.PARENTS.pop("chat-P", None)

        assert idle_out["kv_freed"] >= 2 * GIB and idle_out["shed_freed"] > 0, idle_out
        # Slot 1 (_older_copy): trimmed, written cleared, buffers released
        assert e_old.kv.pages.trims == [0] and e_old.kv.length == 0 and s_old.written is None
        _assert_resident_drained(r_old, "idle_older_copy")
        # Slot 2 (NVMe-current long-idle): trimmed, written preserved for _spill_home, buffers released
        assert e_spilled.kv.pages.trims == [0] and e_spilled.kv.length == 0
        assert s_spilled.written == {"eid": "eid-A", "owner": "chat-A"}, s_spilled.written
        _assert_resident_drained(r_spilled, "idle_spilled")
        # Slot 3 (active < KV_IDLE_TRIM_S) & Slot 4 (_comes_back parent): NOT trimmed to 0
        assert 0 not in e_active.kv.pages.trims and r_active.valid == 8192
        assert 0 not in e_parent.kv.pages.trims and r_parent.valid == 8192

        # 4. Watermarked one-shot idle_trim: fires once when default_free > 64 MiB after IDLE_EMPTY_S,
        #    does NOT re-fire on next tick when residual fragmented reserve hasn't grown
        box = [10 * GIB, 12 * GIB]
        mem_wm = _guard_budget(box, empty_drop=2 * GIB - 100 * MIB)  # leaves 100 MiB (> 64 MiB) reserve
        dict.__setitem__(app.STATE, "engine", None)
        dict.__setitem__(app.STATE, "resident", None)
        dict.__setitem__(app.STATE, "pool", None)
        dict.__setitem__(app.STATE, "spill", None)
        dict.__setitem__(app.STATE, "mem", mem_wm)
        dict.__setitem__(app.STATE, "last_end_mono", t0)
        app._IDLE_EMPTY_RESERVE[0] = 0

        # Before IDLE_EMPTY_S: nothing
        o0 = app._idle_memory_once(now=t0 + 5.0)
        assert o0["emptied"] == 0 and len(mem_wm._empties) == 0

        # First idle tick past IDLE_EMPTY_S: runs once under GUARD and sets watermark to 100 MiB
        o1 = app._idle_memory_once(now=t0 + app.IDLE_EMPTY_S + 1.0)
        assert o1["emptied"] == (2 * GIB - 100 * MIB), o1
        assert len(mem_wm._empties) == 1 and mem_wm._empties[0][0] is True
        assert app._IDLE_EMPTY_RESERVE[0] == 100 * MIB

        # Second idle tick with unchanged 100 MiB reserve: must NOT re-call empty()
        o2 = app._idle_memory_once(now=t0 + app.IDLE_EMPTY_S + 30.0)
        assert o2["emptied"] == 0 and len(mem_wm._empties) == 1

        # Reserve grows by > 64 MiB (100 MiB -> 300 MiB): fires once again
        box[1] = 10 * GIB + 300 * MIB
        o3 = app._idle_memory_once(now=t0 + app.IDLE_EMPTY_S + 60.0)
        assert o3["emptied"] > 0 and len(mem_wm._empties) == 2 and mem_wm._empties[1][0] is True
    finally:
        S.bind(None)
        app._IDLE_EMPTY_RESERVE[0] = old_wm
        kvpool.POOL = old_pool
        capture_lock.DEBUG = old_debug
        for k, v in saved.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                dict.__setitem__(app.STATE, k, v)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
