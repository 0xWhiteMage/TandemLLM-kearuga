"""SPD-201, QSE_ROUND_RUNNER: the runner-owned round on the CPU, with the random 4-layer model.

Two and three requests decoding at once through the round runner (server/round_runner.py) write, each,
the tokens they write alone; the runner ran joint passes (the requests verified together); every slot
leaves with its phase cleared and the turn free. ENG-485: with no meeting (a family whose lanes take turns, or
--parallel-batch off) the runner verifies one lane a pass, never in another family's joint pass, never cut.

The end read again (`Capabilities.reread_end`): a lane's turn close reads its answer's rows on the prompt pass on its
own thread and GPU turn, offered between chunks as a prefill offers it, while another lane decodes through the
runner: both write their alone tokens, the runner ran rounds during the read, and the read lane's end is kept.

SRV-885 (the P6 3.08 illegal memory access, 2026-11-21): a client leaves while the runner waits for the turn behind
another lane's prefill chunk, its tasks picked, and the leaving lane's teardown gets the turn first:
  R2  no drafter or engine call on the lane after its teardown; its task ends "cancelled" (with and without the
      tails' queued drafts, QSE_RUNNER_PIPE)          test_a_lane_torn_down_while_the_runner_waits_gets_no_round
  R3  when the stream's close returns, the task is done and out of the runner
                                                      test_a_closed_streams_task_is_out_of_the_runner_when_the_close_returns
  R4  the slot given to a second request before the runner's turn: the new request's rows do not move
                                                      test_a_slot_given_to_the_next_request_keeps_its_rows
  E29 the same order through the handler on a real socket: the stream's write fails, the handler's teardown
      (`kv_trim_current`, `_par_end`) runs first, and no engine call reaches the lane after its trim
                                                      test_the_handlers_teardown_is_the_lanes_last_word

Run: python tests/test_round_runner.py
"""

from __future__ import annotations

import os
import sys

import pairapp  # noqa: E402,F401  (a pair test: TandemApp from TANDEMAPP_SRC, ENG-413 WP14)
os.environ["QSE_ROUND_RUNNER"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import test_parallel_verify as T  # noqa: E402
from server import round_runner as R  # noqa: E402


def _check(k):
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    n = 40
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(k)]
    refs = [T._greedy(cfg, w, p, n) for p in prompts]
    fulls = [p + r for p, r in zip(prompts, refs)]
    alone = [T._alone(cfg, w, p, f, n) for p, f in zip(prompts, fulls)]
    R.RUNNER = None                          # a runner of this test's pool
    together, stats, phases = T._together(cfg, w, prompts, fulls, n)
    j0 = 0
    for i in range(k):
        assert together[i] == alone[i], (i, alone[i], together[i])
    assert R.RUNNER is not None and R.RUNNER.stats["joint"] > j0, R.RUNNER.stats if R.RUNNER else None
    assert all(p == "" for p in phases), phases
    assert R.RUNNER.stats["errors"] == 0
    return f"{k} requests: each its alone text; {R.RUNNER.stats['joint'] - j0} joint passes by the runner"


def test_two_requests_through_the_runner_write_what_they_write_alone():
    return _check(2)


def test_three_requests_through_the_runner_write_what_they_write_alone():
    return _check(3)


def _lanes_with_prefixes(cfg, w, prompts, fulls, ns, close=None):
    """`prompts` decoded at once on slots 0.. (slot 0 under the engine lock, the others on their side slots), each slot
    with a resident prefix on the cache grid that reads its end again (`end_reread`), the engines' capabilities
    saying so (the random model stands in for the family: what is under test is where the read runs). `close(i)`:
    what slot i's thread does after its generation, holding its turn (the handler's turn close)."""
    import dataclasses
    import threading
    import torch
    from engine import cache
    from server import app, slots
    engines = [T._engine(cfg, w) for _ in prompts]
    for e in engines:
        e.caps = dataclasses.replace(type(e).caps, reread_end=True)
    res = [cache.ResidentPrefix(1 << 30, 4, end=True, stash_bytes=1 << 30, end_reread=True) for _ in prompts]
    pool = T._setup(engines, [T.OracleTree(f) for f in fulls]) if len(prompts) > 1 else None
    if pool is None:
        T._setup(engines, [T.OracleTree(f) for f in fulls])
        T._teardown()
    app.STATE.update(prefix_chunk=4, resident=res[0])
    for i in range(1, len(prompts)):
        pool.slots[i].values["resident"] = res[i]
    outs, errs, got = {}, [], {}
    go = threading.Barrier(len(prompts))

    def run(i):
        try:
            go.wait()
            if i == 0:
                with app.LOCK:
                    with torch.no_grad():
                        outs[i] = list(app.generate_stream(torch.tensor(prompts[i]), ns[i], set()))
                    if close is not None:
                        got[i] = close(i)
                return
            s = pool.slots[i]
            slots.bind(s)
            pool.turn.reset(i)
            pool.turn.acquire(i)
            try:
                with torch.no_grad():
                    outs[i] = list(app.generate_stream(torch.tensor(prompts[i]), ns[i], set()))
                if close is not None:
                    got[i] = close(i)
            finally:
                if pool.turn.held_by(i):
                    pool.turn.release(i)
                slots.bind(None)
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    ths = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
    for th in ths:
        th.start()
    for th in ths:
        th.join(180)
    phases = [s.phase for s in pool.slots] if pool is not None else []
    if pool is not None:
        T._teardown()
    if errs:
        raise errs[0]
    return [outs[i] for i in range(len(prompts))], got, res, phases


def _read_beside(reader: int) -> str:
    """Lane `reader` ends first and reads its answer again at its close (the handler's `_turn_close`) while the other
    lane still decodes through the runner. The read runs on the reader's thread holding its GPU turn (slot 0's through
    the engine lock, which takes the turn as slot 0) and offers it between its chunks (`Turn.pause`, as a prefill's
    chunk hook does; the fair turn hands it to a waiter behind it); both lanes write the tokens they write alone, and
    the reader's end is the read's, kept."""
    from server import app
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    other = 1 - reader
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(2)]
    ns = [12, 12]
    ns[other] = 80
    refs = [T._greedy(cfg, w, p, n) for p, n in zip(prompts, ns)]
    fulls = [p + r for p, r in zip(prompts, refs)]
    alone = [_lanes_with_prefixes(cfg, w, [p], [f], [n])[0][0] for p, f, n in zip(prompts, fulls, ns)]
    seen = {"pauses": 0}

    def close(i):
        if i != reader:
            return None
        res = app.STATE["resident"]
        pool = dict.get(app.STATE, "pool")
        real, real_pause = res.reread_end, pool.turn.pause

        def pause(who):
            if who == reader and "other" in seen and "how" not in seen:
                seen["pauses"] += 1
            return real_pause(who)

        def spy(*a, **kw):
            seen["other"] = pool.slots[other].phase
            seen["held"] = pool.turn.held_by(reader)
            got = real(*a, **kw)
            seen["how"] = got
            return got
        res.reread_end, pool.turn.pause = spy, pause
        try:
            ctx = list(app.STATE["last_ctx"])
            n_p = int(app.STATE["last_prompt_n"])
            app._remember_turn(ctx[:n_p], ctx[n_p:], "B", defer=True, cid=f"lane{reader}")
            return app._turn_close(f"lane{reader}")
        finally:
            pool.turn.pause = real_pause
    R.RUNNER = None
    together, got, res, phases = _lanes_with_prefixes(cfg, w, prompts, fulls, ns, close=close)
    assert together == alone, (alone, together)
    assert seen.get("other") == "runner", f"lane {other} was not decoding through the runner when the read began: {seen}"
    assert seen.get("held") is True and seen["pauses"] >= 1, seen
    assert seen.get("how") == "read" and got.get(reader) == "kept", (seen, got)
    assert res[reader].end is not None and res[reader].end.get("exact") is True, res[reader].end
    assert all(p == "" for p in phases), phases
    assert R.RUNNER.stats["errors"] == 0, R.RUNNER.stats
    return (f"lane {reader} read {res[reader].stats.get('end_reread_rows')} rows holding its turn ({seen['pauses']} "
            f"turn offers) while lane {other} decoded through the runner; both lanes their alone tokens")


def test_a_lanes_end_read_runs_beside_another_lanes_decode():
    """R1: a side lane's read (lane 1) beside slot 0's decode through the runner."""
    return _read_beside(1)


def test_slot_0s_end_read_runs_beside_a_side_lanes_decode():
    """R1 on slot 0, the slot every request of the hold takes: its read under the engine lock, which holds slot 0's
    turn, beside a side lane's decode through the runner."""
    return _read_beside(0)


class _Tok:
    """A tokenizer of two specials for `ThinkBudget`: `<think>` and `</think>` are the ids given."""

    def __init__(self, open_id, end_id):
        self.ids = {"<think>": open_id, "</think>": end_id}

    def convert_tokens_to_ids(self, text):
        return self.ids.get(text, -1)

    def __call__(self, text, add_special_tokens=False):
        class _E:
            pass
        e = _E()
        e.input_ids = [self.ids[text]] if text in self.ids else [1, 2, 3]
        return e


def test_a_passive_reasoning_block_goes_with_the_runner_and_follows_the_slot_loop():
    from engine.spec import ThinkBudget
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    n, k = 40, 2
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(k)]
    refs = [T._greedy(cfg, w, p, n) for p in prompts]
    fulls = [p + r for p, r in zip(prompts, refs)]
    # each request opens its block at its 4th token and closes it at its 20th (when those differ)
    toks = [_Tok(r[3], r[19] if r[19] != r[3] else -5) for r in refs]
    alone_t = [ThinkBudget(tk) for tk in toks]
    alone = [T._alone(cfg, w, p, f, n, think=th) for p, f, th in zip(prompts, fulls, alone_t)]
    R.RUNNER = None
    R.SKIPS.clear()
    tog_t = [ThinkBudget(tk) for tk in toks]
    together, _, phases = T._together(cfg, w, prompts, fulls, n, thinks=tog_t)
    for i in range(k):
        assert together[i] == alone[i], (i, alone[i], together[i])
        a, b = alone_t[i], tog_t[i]
        assert (a.inside, a.done, a.n, a._seen) == (b.inside, b.done, b.n, b._seen), (i, (a.inside, a.done, a.n, a._seen), (b.inside, b.done, b.n, b._seen))
    assert R.RUNNER is not None and R.RUNNER.stats["tasks"] >= k - 1, R.RUNNER.stats
    assert "think_budget" not in R.SKIPS, R.SKIPS
    assert all(p == "" for p in phases), phases
    seen = sum(int(t.done or t.inside) for t in tog_t)
    return f"{k} requests with a passive block: alone texts, block states equal ({seen} opened)"


def test_seeded_requests_through_the_runner_write_what_they_write_alone():
    """Seeded sampled requests (the det sampled tree, keyed draws) through the runner: each its alone text."""
    from engine.sample import Sampler
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    n, k = 40, 3
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(k)]
    refs = [T._greedy(cfg, w, p, n) for p in prompts]
    fulls = [p + r for p, r in zip(prompts, refs)]
    mk = lambda i: Sampler(temperature=1.0, top_p=0.95, top_k=20, seed=1000 + i)
    alone = [T._alone(cfg, w, p, f, n, sampler=mk(i), sampled_tree="det")
             for i, (p, f) in enumerate(zip(prompts, fulls))]
    R.RUNNER = None
    together, _, phases = T._together(cfg, w, prompts, fulls, n, samplers=[mk(i) for i in range(k)],
                                      sampled_tree="det")
    bad = [i for i in range(k) if together[i] != alone[i]]
    assert not bad, [(i, alone[i], together[i]) for i in bad]
    assert R.RUNNER is not None and R.RUNNER.stats["tasks"] >= k - 1, R.RUNNER.stats
    return f"{k} seeded requests: each its alone text ({R.RUNNER.stats['joint']} joint passes)"


class _Lane:
    """Slot 0's side lane with one waiting job: `serve` runs it (counted) at the holder's safe point."""

    def __init__(self):
        self.jobs, self.served = [object()], []      # a job always waits: every safe point serves one

    def serve(self, where):
        self.served.append(where)
        return 1


def test_slot_0_goes_with_the_runner_and_its_lane_is_served_between_rounds():
    from server import app
    lane = _Lane()
    real = T._setup

    def setup(*a, **kw):
        pool = real(*a, **kw)
        app.STATE["lane"] = lane
        return pool
    T._setup = setup
    try:
        out = _check(2)
    finally:
        T._setup = real
    st = R.RUNNER.stats
    assert set(lane.served) == {"decode"}, lane.served
    assert st["lane_jobs"] >= st["rounds"] - 1 and "lane" not in R.SKIPS, (st, R.SKIPS)
    assert 2 in R.RUNNER.stats["joint_hist"], R.RUNNER.stats["joint_hist"]
    return out + f"; slot 0's lane served at {st['lane_jobs']} of {st['rounds']} round starts"


def test_a_block_that_can_be_closed_or_a_supervisor_goes_with_the_runner():
    """SPD-249: a budget, stall arms or a supervisor go with the runner (handed back at SP1, SP2 and the
    budget); QSE_RUNNER_SUPERVISED=0 keeps them on the slot loop, counted, as before."""
    from engine.spec import ThinkBudget
    kw = dict(probe=None, lpr=None, ahead=None, drafter=object(), lane=None, turn=object())
    saved = R.SUPERVISED
    try:
        for on in (True, False):
            R.SUPERVISED = on
            R.SKIPS.clear()
            got = [R.why_not(sup=None, think=ThinkBudget(_Tok(5, 6), 64), **kw),
                   R.why_not(sup=None, think=ThinkBudget(_Tok(5, 6), 0, arms={"loop": None}), **kw),
                   R.why_not(sup=object(), think=ThinkBudget(_Tok(5, 6), 0), **kw),
                   R.why_not(sup=None, think=ThinkBudget(_Tok(5, 6), 0), **kw),
                   R.why_not(sup=None, think=None, **kw)]
            if on:
                assert got == [None] * 5 and R.SKIPS == {}, (got, R.SKIPS)
            else:
                assert got == ["think_budget", "think_budget", "supervisor", None, None], got
                assert R.SKIPS == {"think_budget": 2, "supervisor": 1}, R.SKIPS
        R.SUPERVISED = True
        R.SKIPS.clear()
        assert R.why_not(sup=object(), think=None, probe=None, lpr=object(), ahead=None, drafter=object(),
                         lane=None, turn=object()) == "logprobs"
    finally:
        R.SUPERVISED = saved
    return "budget, arms, supervisor: the runner; QSE_RUNNER_SUPERVISED=0: the slot loop (counted)"


def test_a_stream_read_half_way_and_closed_after_its_slot_went_back_leaves_the_turn_free():
    """SRV-709: a stream that ends at a stop string stops reading its generation half way. Its slot is
    given back (`_par_end`: the turn released, the slot's phase and owner cleared), and the generation is
    closed only later (when the handler's frame goes away). The runner's generator then must not take the
    slot's turn back: held for good, every lane waited (Ornith, 8 lanes, 2026-10-24)."""
    import threading
    import torch
    from server import app, slots
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    n = 40
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(2)]
    fulls = [p + T._greedy(cfg, w, p, n) for p in prompts]
    R.RUNNER = None
    pool = T._setup([T._engine(cfg, w) for _ in prompts], [T.OracleTree(f) for f in fulls])
    out0, errs = [], []
    go = threading.Barrier(2)
    left = threading.Event()

    def slot0():
        try:
            go.wait()
            with app.LOCK:
                with torch.no_grad():
                    for t in app.generate_stream(torch.tensor(prompts[0]), n, set()):
                        out0.append(t)
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    def slot1():
        s = pool.slots[1]
        try:
            go.wait()
            slots.bind(s)
            s.owner = "req-1"
            pool.turn.reset(1)
            pool.turn.acquire(1)
            gen = app.generate_stream(torch.tensor(prompts[1]), n, set())
            with torch.no_grad():
                for j, _ in enumerate(gen):
                    if j == 4:
                        break                                     # a stop string
            if pool.turn.held_by(1):                              # `_par_end`
                pool.turn.release(1)
            s.phase, s.owner = "", None
            slots.bind(None)
            left.set()
            gen.close()                                           # the frame went away
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    ths = [threading.Thread(target=slot0, daemon=True), threading.Thread(target=slot1, daemon=True)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(60)
    owner = pool.turn.owner
    alive = [th.is_alive() for th in ths]
    T._teardown()
    assert not errs, errs
    assert left.is_set() and alive == [False, False], alive
    assert owner is None, f"the turn held by {owner!r} after both requests ended"
    assert len(out0) == n, len(out0)
    return f"slot 1 read 5 of {n} tokens and closed late; slot 0 wrote its {len(out0)}; the turn free"


def _until(cond, what: str, limit_s: float = 30.0) -> None:
    import time
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > limit_s:
            raise AssertionError(f"waited {limit_s:.0f} s for {what}")
        time.sleep(0.002)


def _leave_behind_a_chunk(pipe: bool, regrant: bool = False) -> dict:
    """SRV-885, the order of 2026-11-21 (engine-arch/ima-1121/design.md 3). Slot 0 decodes through the runner; slot
    1's client leaves after its third token. A third holder (a prefill chunk, stood in for) takes the turn as soon as
    the runner gives it up, so the runner, its tasks picked, waits for it. Slot 1's handler then closes its stream and
    queues for the turn behind the holder, at a lower virtual time than the runner's (slots 1 and 6 were 0.04 s
    behind it): its teardown gets the turn first. The teardown holds the turn as the handler's does
    (`kv_trim_current`, then `_par_end`); `regrant`: it gives the slot to a second request (5 rows) before it lets
    the turn go. What lane 1's drafter and engine were asked after the teardown, the task's state when the close
    returned, and lane 1's rows at the teardown and at the end."""
    import threading
    import torch
    from engine import model as M
    from server import app, slots
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    ns = (60, 40)
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(2)]
    fulls = [p + T._greedy(cfg, w, p, n) for p, n in zip(prompts, ns)]
    R.RUNNER = None
    engines = [T._engine(cfg, w) for _ in prompts]
    drafters = [T.OracleTree(f) for f in fulls]
    pool = T._setup(engines, drafters)
    turn, eng1 = pool.turn, engines[1]
    seen: dict = {"torn": False, "calls": [], "errs": []}

    def spy(name, fn):
        def call(*a, **kw):
            if seen["torn"]:
                seen["calls"].append(name)
            return fn(*a, **kw)
        return call
    for name in ("forward", "forward_tree", "commit_tree"):
        setattr(eng1, name, spy(name, getattr(eng1, name)))
    drafters[1].propose_tree = spy("propose_tree", drafters[1].propose_tree)
    real_multi = M.forward_tree_multi

    def multi(items):
        if seen["torn"] and any(it[0] is eng1 for it in items):
            seen["calls"].append("forward_tree_multi")
        return real_multi(items)
    held, go, closing = threading.Event(), threading.Event(), threading.Event()
    out0: list = []

    def chunk():
        turn.acquire("chunk")
        held.set()
        go.wait(60)
        turn.release("chunk")

    def slot0():
        try:
            with app.LOCK:
                with torch.no_grad():
                    for t in app.generate_stream(torch.tensor(prompts[0]), ns[0], set()):
                        out0.append(t)
        except BaseException as exc:                               # noqa: BLE001
            seen["errs"].append(exc)

    def slot1():
        s = pool.slots[1]
        try:
            slots.bind(s)
            s.owner = "req-1"
            turn.reset(1)
            turn.acquire(1)
            gen = app.generate_stream(torch.tensor(prompts[1]), ns[1], set())
            with torch.no_grad():
                for j, _ in enumerate(gen):
                    if j == 2:
                        break                                     # the client left: the handler's write failed
            threading.Thread(target=chunk, daemon=True).start()
            held.wait(60)
            _until(lambda: "runner" in turn.report()["waiting"], "the runner to wait for the turn")
            with R.RUNNER.cv:
                task = next(t for t in R.RUNNER.tasks if t.slot is s)
            with turn._cv:
                turn._v[1] = turn._v.get("runner", 0.0) - 1.0      # behind the runner
            closing.set()
            gen.close()                                           # `_runner_decode`'s finally: cancel, the turn
            with R.RUNNER.cv:
                seen["closed"] = (task.done, task in R.RUNNER.tasks)
            seen["task"] = task
            if regrant:
                eng1.kv.length = 5                                # the next request's rows on the slot
            seen["len0"] = eng1.kv.length
            seen["torn"] = True                                   # `kv_trim_current`: the lane's pages go back
            if turn.held_by(1):                                   # `_par_end`
                turn.release(1)
            s.phase, s.owner = "", None
            slots.bind(None)
        except BaseException as exc:                               # noqa: BLE001
            seen["errs"].append(exc)
        finally:
            closing.set()

    saved_pipe = R.PIPE
    R.PIPE = pipe
    M.forward_tree_multi = multi
    ths = [threading.Thread(target=slot0, daemon=True), threading.Thread(target=slot1, daemon=True)]
    try:
        for th in ths:
            th.start()
        closing.wait(60)
        _until(lambda: 1 in turn.report()["waiting"] or not ths[1].is_alive(), "slot 1's teardown to wait")
        go.set()
        for th in ths:
            th.join(60)
        _until(lambda: not R.RUNNER.tasks, "the runner to be idle", 10)
    finally:
        go.set()
        R.PIPE = saved_pipe
        M.forward_tree_multi = real_multi
        seen.update(len1=eng1.kv.length, owner=turn.owner, alive=[th.is_alive() for th in ths], out0=len(out0),
                    errors=R.RUNNER.stats["errors"] if R.RUNNER else None)
        T._teardown()
    ends = []
    task = seen.get("task")
    while task is not None and not task.q.empty():
        m = task.q.get()
        if m[0] == "end":
            ends.append(m[1])
    seen["ends"] = ends
    return seen


def test_a_lane_torn_down_while_the_runner_waits_gets_no_round():
    """R2 (SRV-885): the runner picks its tasks, waits for the turn behind a prefill chunk, and the lane whose client
    left gets the turn first and tears down. No proposal, verify or commit may run on that lane after its teardown
    (on the box the stale round's draft read rows on pages the trim had just unmapped), with the tails' queued drafts
    (QSE_RUNNER_PIPE, the default) and without (P6's setting); the task ends "cancelled"."""
    got = []
    for pipe in (False, True):
        seen = _leave_behind_a_chunk(pipe)
        assert not seen["errs"], seen["errs"]
        assert seen["calls"] == [], (f"pipe {pipe}: {len(seen['calls'])} call(s) on the lane after its teardown: "
                                     f"{seen['calls']}")
        assert seen["ends"] == ["cancelled"] and seen["task"].done, (pipe, seen["ends"])
        assert seen["alive"] == [False, False] and seen["owner"] is None and seen["errors"] == 0, seen
        assert seen["out0"] == 60, seen["out0"]
        got.append(f"pipe {int(pipe)}: 0 calls after the teardown")
    return "; ".join(got) + "; the task ended cancelled; slot 0 wrote its 60; the turn free"


def test_a_closed_streams_task_is_out_of_the_runner_when_the_close_returns():
    """R3 (SRV-885): `_runner_decode`'s finally takes the turn back and the runner's task with it: when the stream's
    close returns (the handler holds the turn, no round is in flight), the task is done and no longer the runner's, so
    nothing the handler tears down after it can be read by a round."""
    seen = _leave_behind_a_chunk(False)
    assert not seen["errs"], seen["errs"]
    done, kept = seen["closed"]
    assert done and not kept, f"when the close returned the task was done={done}, still the runner's={kept}"
    return "when the close returned: the task done and out of runner.tasks"


def test_a_slot_given_to_the_next_request_keeps_its_rows():
    """R4 (SRV-885): the stale round's second effect needs no page at all. The leaving lane's slot goes to the next
    request (its 5 rows) before the runner gets the turn; no round of the old task may write into it."""
    seen = _leave_behind_a_chunk(False, regrant=True)
    assert seen["len1"] == seen["len0"] == 5 and seen["calls"] == [], (
        f"the next request's rows {seen['len0']} -> {seen['len1']}; calls on the lane after: {seen['calls']}; "
        f"errors {seen['errs']}")
    assert not seen["errs"] and seen["errors"] == 0, (seen["errs"], seen["errors"])
    return "the next request's 5 rows unchanged; no call on the lane after the old request's teardown"


def test_the_handlers_teardown_is_the_lanes_last_word():
    """E29 (SRV-885): R2's order through the handler on a real socket. Two streamed requests decode through the
    runner (C on slot 0, A on slot 1). A's handler is held in a write; a prefill chunk (stood in for) takes the turn
    as the runner gives it up, so the runner, its tasks picked, waits for it. A's write then fails as a closed
    socket's does (BrokenPipeError), and its teardown queues for the turn behind the chunk at a lower virtual time
    than the runner's. The handler's teardown runs first; after its `kv_trim_current` no engine call may reach the
    lane, and the request is off the running count as soon as the chunk ends."""
    import json
    import socket
    import threading
    import time
    from engine import model as M
    from server import app, slots
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    engines = [T._engine(cfg, w) for _ in range(2)]
    R.RUNNER = None
    pool = T._setup(engines, [T.OracleTree([1] * 400) for _ in range(2)])
    turn, eng1, side = pool.turn, engines[1], pool.slots[1]
    seen: dict = {"torn": None, "calls": [], "errs": []}
    pause, blocked, resume, held, go = (threading.Event() for _ in range(5))
    real_write, real_trim, real_multi = app._GoneOnTimeout.write, app.kv_trim_current, M.forward_tree_multi

    def write(self, data):
        if slots.current() is side and pause.is_set() and b'"text"' in data:
            blocked.set()
            resume.wait(60)
            if seen.get("trap"):
                raise BrokenPipeError(32, "Broken pipe")          # the client closed its socket
        return real_write(self, data)

    def trim():
        if slots.current() is side and seen["torn"] is None:
            seen["torn"] = time.monotonic()
        return real_trim()

    def spy(name, fn):
        def call(*a, **kw):
            if seen["torn"] is not None:
                seen["calls"].append(name)
            return fn(*a, **kw)
        return call
    for name in ("forward", "forward_tree", "commit_tree"):
        setattr(eng1, name, spy(name, getattr(eng1, name)))

    def multi(items):
        if seen["torn"] is not None and any(it[0] is eng1 for it in items):
            seen["calls"].append("forward_tree_multi")
        return real_multi(items)

    def chunk():
        turn.acquire("chunk")
        held.set()
        go.wait(60)
        turn.release("chunk")

    srv = app.EngineServer(("127.0.0.1", 0), app.Handler)
    port = srv.server_address[1]
    outs: dict = {}

    def post(name, prompt, n):
        try:
            body = json.dumps({"prompt": prompt, "max_tokens": n, "stream": True, "temperature": 0}).encode()
            c = socket.create_connection(("127.0.0.1", port), timeout=60)
            c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
            raw = b""
            while True:
                got = c.recv(65536)
                if not got:
                    break
                raw += got
                if name == "A" and raw.count(b'"text"') >= 3:
                    pause.set()                                   # A has its first tokens
            outs[name] = raw
            c.close()
        except BaseException as exc:                               # noqa: BLE001
            seen["errs"].append(exc)
    app._GoneOnTimeout.write, app.kv_trim_current, M.forward_tree_multi = write, trim, multi
    before = dict(app.INFLIGHT)
    ths = []
    try:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        ths.append(threading.Thread(target=post, args=("C", "the quick brown fox " * 3, 90), daemon=True))
        ths[0].start()
        _until(lambda: pool.slots[0].phase == "runner", "C to decode through the runner")
        ths.append(threading.Thread(target=post, args=("A", "jumps over the lazy dog " * 4, 60), daemon=True))
        ths[1].start()
        _until(blocked.is_set, "A's handler in a write")
        threading.Thread(target=chunk, daemon=True).start()
        held.wait(60)
        _until(lambda: "runner" in turn.report()["waiting"], "the runner to wait for the turn")
        with turn._cv:
            turn._v[1] = turn._v.get("runner", 0.0) - 1.0         # behind the runner, as slots 1 and 6 were
        seen["trap"] = True
        resume.set()
        _until(lambda: 1 in turn.report()["waiting"], "A's teardown to wait for the turn")
        t_go = time.monotonic()
        go.set()
        _until(lambda: app.INFLIGHT["running"] - before["running"] <= 1, "A off the running count", 10)
        seen["off_s"] = time.monotonic() - t_go
        for th in ths:
            th.join(60)
        _until(lambda: not R.RUNNER.tasks, "the runner to be idle", 10)
    finally:
        pause.clear()
        resume.set()
        go.set()
        app._GoneOnTimeout.write, app.kv_trim_current, M.forward_tree_multi = real_write, real_trim, real_multi
        srv.shutdown()
        srv.server_close()
        seen.update(owner=turn.owner, errors=R.RUNNER.stats["errors"] if R.RUNNER else None,
                    abandoned=app.INFLIGHT["abandoned"] - before["abandoned"])
        T._teardown()
    assert not seen["errs"], seen["errs"]
    assert seen["torn"] is not None and seen["abandoned"] == 1, (seen["torn"], seen["abandoned"])
    assert seen["calls"] == [], f"{len(seen['calls'])} engine call(s) on lane 1 after its kv_trim_current: {seen['calls']}"
    assert outs.get("C", b"").rstrip().endswith(b"data: [DONE]"), outs.get("C", b"")[-200:]
    assert seen["off_s"] < 2.0 and seen["owner"] is None and seen["errors"] == 0, seen
    return (f"A abandoned through its write; no engine call on lane 1 after its trim; off the running count "
            f"{seen['off_s'] * 1e3:.0f} ms after the chunk; C wrote to [DONE]")


def test_the_familys_rows_at_a_lane_count_bound_the_joint_cut():
    """SPD-233: `joint_policy` "rows_at" (the meeting's `rows_at`): a joint round of that many lanes cuts its
    trees to those rows (never above the cap, never under 2 a lane), the texts stay the lanes' alone texts."""
    from server import slots
    real_cut, real_setup, seen = slots.joint_cut, T._setup, []

    def cut(trees, max_rows, cap=None):
        seen.append((len(trees), max_rows))
        return real_cut(trees, max_rows, cap)

    def setup(*a, **kw):
        pool = real_setup(*a, **kw)
        pool.meeting.rows_at = {2: 4}
        return pool
    slots.joint_cut, T._setup = cut, setup
    try:
        out = _check(2)
    finally:
        slots.joint_cut, T._setup = real_cut, real_setup
    assert seen and all(r == 4 for e, r in seen if e == 2), seen
    return f"{out}; {len(seen)} cuts at 2 lanes to 4 rows"


def test_the_report_gives_each_phase_by_the_slots_in_the_round():
    # SPD-239: slot counts with fewer than 8 rounds are left out; the rest are ms a round
    d = {8: {"n": 10, "verify": 1180.0, "tails": 52.0}, 2: {"n": 3, "verify": 90.0}}
    assert R.Runner._by_e(d) == {8: {"n": 10, "tails": 5.2, "verify": 118.0}}


def test_host_counters_change_no_token_and_cut_each_round():
    """SPD-249 (QSE_RUNNER_COUNTERS): with the counters on, two requests through the runner write their alone texts;
    the report cuts the 2-lane rounds into host segments and counts their kept rows by depth and accepted lengths."""
    import gc
    old = R.COUNTERS
    R.COUNTERS = True
    try:
        out = _check(2)
        g = R.RUNNER.report()["counters"]
    finally:
        R.COUNTERS = old
        if R._gc_cb in gc.callbacks:
            gc.callbacks.remove(R._gc_cb)
    d = g["by_lanes"][2]
    assert {"rest", "cut", "verify", "walk", "tail_a", "commit", "tail_b", "end"} <= set(d["seg"]), d["seg"]
    assert all(len(v) == 4 and v[0] >= 0 for v in d["seg"].values()), d["seg"]
    assert sum(d["deepest"].values()) == 2 * d["rounds"] and sum(d["acc"].values()) == 2 * d["rounds"], d
    assert sum(d["depth"].values()) == sum(k * v for k, v in d["rows"].items()), d
    return f"{out}; {d['rounds']} rounds of 2 lanes counted, segments {sorted(d['seg'])}"



def test_lanes_take_the_mode_that_makes_more_tokens_a_ms():
    """SPD-233, QSE_RUNNER_LANE_PLAIN: at E lanes of joint-plain families the runner learns the drafted rounds'
    rate (4 rounds), then the plain rounds' (2), takes the better one with a probe of the other every
    LANE_PROBE-th round, and goes back when the other mode's rate passes it; a lane of a family that cannot join
    a plain step to the pass keeps drafting, and under "auto" so does a round with an engine that did not opt in."""
    from types import SimpleNamespace as NS
    saved = R.LANE_PLAIN, R.LANE_PROBE, R.LANE_MODE
    R.LANE_PLAIN, R.LANE_PROBE, R.LANE_MODE = True, 8, "1"
    try:
        r = R.Runner.__new__(R.Runner)
        r._lane = {}
        joint = NS(joint_plain=True)
        r.tasks = [NS(done=False, eng=NS(caps=joint), drafter=NS(lane_skip=False)) for _ in range(4)]
        modes = []
        for _ in range(40):
            plain = r._lane_plain()
            modes.append(plain)
            r._lane_note(4, plain, 4 / 40.0 if plain else 6 / 80.0)      # plain 0.1 tokens a ms, drafted 0.075
        assert modes[:4] == [False] * 4 and modes[4:6] == [True, True], modes
        assert all(m == ((i + 1) % 8 != 0) for i, m in enumerate(modes[6:], 6)), modes
        for _ in range(80):                                              # the drafts get better: 0.2 tokens a ms
            plain = r._lane_plain()
            modes.append(plain)
            r._lane_note(4, plain, 4 / 40.0 if plain else 16 / 80.0)
        tail = modes[-24:]
        assert tail.count(False) > tail.count(True) and r._lane[4]["plain"] is False, (tail, r._lane)
        r.tasks[1].eng = NS(caps=NS(joint_plain=False))
        assert r._lane_plain() is False and 4 in r._lane and 3 not in r._lane
        # "auto": only engines that opt in (`lane_plain`)
        R.LANE_MODE = "auto"
        r.tasks[1].eng = NS(caps=joint)
        assert r._lane_plain() is False
        for t in r.tasks:
            t.eng.lane_plain = True
        r._lane_plain()
        assert r._lane[4]["n"] > 120
    finally:
        R.LANE_PLAIN, R.LANE_PROBE, R.LANE_MODE = saved
    return f"plain after {modes.index(True)} drafted rounds; back to drafting when the drafts made more"


def test_the_lane_mode_is_decided_on_live_rounds_and_a_capture_sets_no_rate():
    """SPD-233: a round's `_propose` calls alternate as served (the round start's call of the tasks not yet drafted,
    empty, then the tail's for the next round): the mode is decided once a round, in the live call, so in plain
    mode the 16th decided round drafts (before, the counter stepped on both calls and the probe could land on the
    empty one every time); a round that captured a graph enters no rate, the next one does."""
    from types import SimpleNamespace as NS

    from engine.models import graph_lru
    saved = R.LANE_PLAIN, R.LANE_PROBE, R.LANE_MODE
    R.LANE_PLAIN, R.LANE_PROBE, R.LANE_MODE = True, 16, "1"

    def gen():
        return
        yield

    class Drafter:
        lane_skip = False

        def propose_tree_steps(self, ctx, k):
            return gen()
    try:
        r = R.Runner.__new__(R.Runner)
        r._lane, r._lane_at, r.stats = {}, (None, False), {"rounds": 0}
        r.ms = {k: 0.0 for k in ("prop", "packed")}
        r._ev, r._collect, r._mtp_collect = [], None, None
        r.pool = NS()
        r.app = NS(_row_cap=lambda pool, d: None, _launch=lambda steps: (None, None))
        joint = NS(joint_plain=True)
        r.tasks = [NS(done=False, pre=False, eng=NS(caps=joint), drafter=Drafter(), slot=NS(index=i), deadline=None,
                      ctx=[1, 2, 3], k=4, max_new=512, n_out=0, think=None) for i in range(8)]
        modes = []
        for _ in range(60):
            r.stats["rounds"] += 1
            r._propose([], 0.0)                                         # the round start: nothing left to draft
            r._propose(r.tasks, 0.0, deadline=False)                   # the tail: the next round's drafts
            plain = r.tasks[0].drafter.lane_skip
            modes.append(plain)
            r._lane_note(8, plain, 8 / 64.0 if plain else 11 / 114.0)
        st = r._lane[8]
        assert st["n"] == 60 and st["plain"] is True, st
        probes = [i for i, m in enumerate(modes) if not m and i >= 6]
        assert probes and all((i + 1) % 16 == 0 for i in probes), (probes, modes)
        assert all(m for i, m in enumerate(modes[6:], 6) if (i + 1) % 16), modes

        # a capture round's period is the capture's: no rate from it
        class Ev:
            def __init__(self, t):
                self.t = t

            def query(self):
                return True

            def elapsed_time(self, other):
                return other.t - self.t
        r._steady, r._gpu_e, r.gpu, r.gpu_n = {}, {}, {"verify": 0.0, "between": 0.0, "period": 0.0}, 0
        np0, p0 = st["np"], st["plain_rate"]
        r._ev_done = [([("start", Ev(0.0)), ("verify", Ev(300.0))], Ev(-1.0), 8, 8, 0, True, True)]
        r._gpu_read()
        assert st["np"] == np0 and st["plain_rate"] == p0, st
        r._ev_done = [([("start", Ev(0.0)), ("verify", Ev(64.0))], Ev(0.0), 8, 8, 0, True, False)]
        r._gpu_read()
        assert st["np"] == np0 + 1, st
        # what tells a round captured: the joint graph caches' count, a head's, an engine's flag
        for t in r.tasks:
            t.eng.fn = fn = NS(joint_graphs=graph_lru.GraphLRU())
        c0 = r._captures(r.tasks)
        fn.joint_graphs.captures += 1
        assert r._captures(r.tasks) != c0
        c0 = r._captures(r.tasks)
        r.tasks[3].drafter.head = NS(captures=1)
        assert r._captures(r.tasks) != c0
        c0 = r._captures(r.tasks)
        r.tasks[3].eng.captured = True
        assert r._captures(r.tasks) != c0
    finally:
        R.LANE_PLAIN, R.LANE_PROBE, R.LANE_MODE = saved
    return f"probes at decided rounds {[i + 1 for i in probes]}; a capture round left the plain rate as it was"


def test_a_family_that_commits_a_round_at_once_gets_one_call():
    # SPD-239: an engine with `commit_tree_multi` gets each joint round's paths in one call (here the engine's
    # own commit_tree a slot at a time inside it), and no tail commits again: each request writes its alone text
    from engine.model import Qwen38Engine
    calls = []

    def multi(items):
        calls.append(len(items))
        for eng, path in items:
            eng.commit_tree(path)
    Qwen38Engine.commit_tree_multi = staticmethod(multi)
    try:
        out = _check(3)
    finally:
        del Qwen38Engine.commit_tree_multi
    assert calls and all(n > 1 for n in calls), calls
    return f"{out}; {len(calls)} rounds committed in one call each"


# ------------------------------------------------------------------ SPD-249: hand-backs, runner vs slot loop

class _GapTree(T.OracleTree):
    """The oracle tree, with no draft at every third context length: the plain step (with `joint_plain`, the
    anchor alone in the joint pass)."""

    def propose_tree(self, ctx, count):
        if len(ctx) % 3 == 0:
            from engine.tree import DraftTree
            return DraftTree(tokens=[int(ctx[-1])], parents=[-1])
        return super().propose_tree(ctx, count)


_JP_ANCHORS = [0]


def _jp_engine(cfg, w):
    """The CPU engine as a family that joins a plain step to the joint pass (`joint_plain`): a one-row block
    is the plain step (its row written at once, nothing left to commit), every other block the tree verify."""
    import dataclasses
    from engine.model import forward_tree_multi as ftm
    from engine.models.qwen3_5.adapter import Qwen38Engine

    class JointPlain(Qwen38Engine):
        caps = dataclasses.replace(Qwen38Engine.caps, joint_plain=True)
        _anchor = False

        def forward_tree(self, block, parents, start=0):
            if len(parents) == 1:
                _JP_ANCHORS[0] += 1
                self._anchor, self.picks = True, None
                return self.forward(block, start=start, last_only=True)[0]
            self._anchor = False
            return super().forward_tree(block, parents, start=start)

        def commit_tree(self, path):
            if self._anchor:
                self._anchor = False
                return None
            return super().commit_tree(path)

        @staticmethod
        def forward_tree_multi(items):
            out = [None] * len(items)
            rest = [(k, it) for k, it in enumerate(items) if len(it[2]) > 1]
            for k, (eng, tokens, parents, start) in enumerate(items):
                if len(parents) == 1:
                    out[k] = eng.forward_tree(tokens, parents, start=start)
            if rest:
                for (k, it), lg in zip(rest, ftm([it for _, it in rest])):
                    it[0]._anchor = False
                    out[k] = lg
            return out

    eng = JointPlain(cfg, w, max_len=256, device="cpu")
    eng.kv.k = eng.kv.k.to(T.DT)
    eng.kv.v = eng.kv.v.to(T.DT)
    eng.state.conv = eng.state.conv.to(T.DT)
    return eng


def _serve(cfg, w, prompts, fulls, n, mk, *, runner, gap=False, joint_plain=None, consume=None):
    """The requests decoding at once on slot 0 and side slots, through the runner (`runner`) or each slot's
    own loop. `mk(i)` gives request i's generate_stream keywords (eos, think, sup, ...), fresh for each run;
    `consume(i, gen, pool)` reads its stream (all of it by default). Returns per request (tokens, hidden
    spans, keywords), and the runner's stats."""
    import threading
    import torch
    from server import app, slots
    import test_supervisor_frame as F
    saved_on = R.ON
    R.ON, R.RUNNER = runner, None
    engines = [(_jp_engine if joint_plain else T._engine)(cfg, w) for _ in prompts]
    mkd = (lambda f: _GapTree(f)) if gap else (lambda f: T.OracleTree(f))
    pool = T._setup(engines, [mkd(f) for f in fulls])
    app.STATE["tok"] = F.MonTok()
    kws = [mk(i) for i in range(len(prompts))]
    outs, spans, errs = {}, {}, []
    go = threading.Barrier(len(prompts))
    read = consume or (lambda i, gen, pool: list(gen))

    def run(i):
        kw = dict(kws[i])
        eos = kw.pop("eos", set())
        try:
            go.wait()
            if i == 0:
                with app.LOCK:
                    with torch.no_grad():
                        outs[i] = read(i, app.generate_stream(torch.tensor(prompts[i]), n, eos, **kw), pool)
                    spans[i] = [(a, list(b)) for a, b in app.STATE.get("hidden_spans") or []]
                return
            s = pool.slots[i]
            slots.bind(s)
            s.owner = f"req-{i}"
            pool.turn.reset(i)
            pool.turn.acquire(i)
            try:
                with torch.no_grad():
                    outs[i] = read(i, app.generate_stream(torch.tensor(prompts[i]), n, eos, **kw), pool)
                spans[i] = [(a, list(b)) for a, b in app.STATE.get("hidden_spans") or []]
            finally:
                if pool.turn.held_by(i):
                    pool.turn.release(i)
                s.phase, s.owner = "", None
                slots.bind(None)
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    ths = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(prompts))]
    try:
        with F.quiet():                         # the [think] lines; sys.stdout is the process's, never a thread's
            for th in ths:
                th.start()
            for th in ths:
                th.join(120)
        alive = [th.is_alive() for th in ths]
        owner = pool.turn.owner
        stats = dict(R.RUNNER.stats) if R.RUNNER is not None else None
        T._teardown()
    finally:
        R.ON = saved_on
    if errs:
        raise errs[0]
    assert not any(alive), f"a request never ended (deadlock?): {alive}"
    assert owner is None, f"the turn held by {owner!r} after every request ended"
    return [(outs[i], spans.get(i), kws[i]) for i in range(len(prompts))], stats


def _prompts(k, think=True):
    from test_supervisor_frame import OPEN
    base = [[(3 + 7 * i + 11 * j) % 88 + 1 for j in range(10 + 3 * i)] for i in range(k)]
    return [p + [OPEN] for p in base] if think else base


def _pair(mk, k=2, n=40, eos_at=None, gap=False, joint_plain=None, think=True, consume=None):
    """Runner vs slot loop over the same requests: (slot loop results, runner results, runner stats)."""
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=18)          # a seed whose greedy texts do not fall into a 2-cycle at once
    prompts = _prompts(k, think)
    refs = [T._greedy(cfg, w, p, n) for p in prompts]
    fulls = [p + r for p, r in zip(prompts, refs)]

    def mk2(i):
        kw = mk(i)
        if eos_at is not None and "eos" not in kw:
            # an end token the request writes at `eos_at` (its first time), so SP2 is asked there
            at = next(j for j in range(eos_at, n) if refs[i][j] not in refs[i][:j])
            kw["eos"] = {refs[i][at]}
        return kw
    R.SKIPS.clear()
    loop, _ = _serve(cfg, w, prompts, fulls, n, mk2, runner=False, gap=gap, joint_plain=joint_plain)
    skips0 = dict(R.SKIPS)
    run, stats = _serve(cfg, w, prompts, fulls, n, mk2, runner=True, gap=gap, joint_plain=joint_plain,
                        consume=consume)
    assert "supervisor" not in R.SKIPS and "think_budget" not in R.SKIPS, R.SKIPS
    assert stats is not None and stats["tasks"] >= k and stats["errors"] == 0, stats
    del skips0
    return loop, run, stats


def _same(loop, run, what=""):
    for i, ((a, sa, ka), (b, sb, kb)) in enumerate(zip(loop, run)):
        assert a == b, (what, i, "texts", a, b)
        assert sa == sb, (what, i, "hidden spans", sa, sb)
        sup_a, sup_b = ka.get("sup"), kb.get("sup")
        if sup_a is not None:
            assert (sup_a.acted, sup_a.gave_up, list(sup_a.cuts), sup_a.hidden_tokens) == \
                (sup_b.acted, sup_b.gave_up, list(sup_b.cuts), sup_b.hidden_tokens), (what, i, "supervisor")
        th_a, th_b = ka.get("think"), kb.get("think")
        if th_a is not None:
            assert (th_a.inside, th_a.done, th_a.n, th_a.reason) == (th_b.inside, th_b.done, th_b.n, th_b.reason), \
                (what, i, "think")


def _sup_kw(tasks, budget=0, arms=None, tools=(), max_tokens=64):
    """Request keywords: a fresh supervisor on `tasks` and its ThinkBudget (arms: the supervisor's own, or
    `arms`)."""
    from engine.spec import ThinkBudget
    import test_supervisor_frame as F
    mon = F.monitor("on", tasks)
    sup = F.begin(mon, tools=tools, max_tokens=max_tokens)
    return {"sup": sup, "think": ThinkBudget(F.MonTok(), budget=budget, arms=arms or sup.arms)}


def test_spd249_a_supervisor_that_never_acts_writes_the_slot_loops_text():
    """Every SP1 marker answered None and every SP2 ask passed: the slot loop's texts, nothing skipped, SP1's
    markers waited for (and the slots sat out while they waited)."""
    import test_supervisor_frame as F
    with F.rule("t249_pass1", "SP1", lambda ev, task, sup: None), \
            F.rule("t249_pass2", "SP2", lambda ev, task, sup: None):
        tasks = {"P1": {"rule": "t249_pass1", "mode": "act"}, "P2": {"rule": "t249_pass2", "mode": "act"}}
        loop, run, st = _pair(lambda i: _sup_kw(tasks), eos_at=20)
    _same(loop, run, "pass")
    assert all(len(o) < 40 and o[-1] in kw["eos"] for o, _, kw in run), [len(o) for o, _, _ in run]
    assert st["back"].get("sp2", 0) + st["back"].get("sp2_plain", 0) >= 2, st["back"]
    assert "sp1" not in st["back"] and st["sp1_marks"] > 0 and st["joint"] > 0, st
    return (f"no act: the slot loop's texts; {st['sp1_marks']} SP1 verdicts None, hand-backs {st['back']}, "
            f"{st['joint']} joint passes, {st['sat_out']} rounds sat out")


def test_spd249_sp2_hidden_continue_keeps_texts_and_hidden_spans():
    import test_supervisor_frame as F
    with F.rule("t249_cont", "SP2", F._continue_once):
        tasks = {"T": {"rule": "t249_cont", "mode": "act"}}
        loop, run, st = _pair(lambda i: _sup_kw(tasks), eos_at=12)
    _same(loop, run, "sp2")
    assert all(kw["sup"].acted and sp for _, sp, kw in run), [(sp, kw["sup"].acted) for _, sp, kw in run]
    assert st["back"].get("sp2", 0) + st["back"].get("sp2_plain", 0) >= 2, st["back"]
    return f"SP2 continued once a request: texts and hidden spans equal; hand-backs {st['back']}"


def test_spd249_sp1_closes_the_reasoning_at_a_block():
    import test_supervisor_frame as F
    loop, run, st = _pair(lambda i: _sup_kw(F.backstop(9 + 4 * i)))
    _same(loop, run, "sp1")
    assert all(kw["sup"].acted and sp for _, sp, kw in run), [sp for _, sp, _ in run]
    assert st["back"].get("sp1", 0) == 2, st["back"]
    return f"SP1 closed each reasoning block at its backstop; hand-backs {st['back']}"


def test_spd249_give_up_at_sp1_ends_the_stream():
    import test_supervisor_frame as F
    from tandemapp.conductor.monitor.policy import GIVE_UP
    from tandemapp.conductor.monitor import Action

    def give_up(ev, task, sup):
        return Action(GIVE_UP, reason="t") if ev.reasoning_tokens >= 7 else None
    with F.rule("t249_give", "SP1", give_up):
        loop, run, st = _pair(lambda i: _sup_kw({"G": {"rule": "t249_give", "mode": "act"}}))
    _same(loop, run, "give_up")
    assert all(kw["sup"].gave_up and len(o) < 40 for o, _, kw in run), [len(o) for o, _, _ in run]
    assert st["back"].get("sp1", 0) == 2, st["back"]
    return f"GIVE_UP at SP1: the stream ended where the slot loop ends it ({[len(o) for o, _, _ in run]})"


def test_spd249_a_d1_arm_stall_closes_through_sp1():
    """D1: the ThinkBudget's stall arms set the reason, the supervisor's reasoning_loop closes at SP1."""
    import test_supervisor_frame as F
    arms = {"loop": {"min_size": 1, "max_size": 8, "min_count": 2, "min_span": 6},
            "novelty": {"window": 8, "gram": 2, "min_tokens": 8, "below": 0.9}}
    tasks = {"D1": {"rule": "reasoning_loop", "mode": "act", "close": F.CLOSE_TEXT, "arms": arms}}
    loop, run, st = _pair(lambda i: _sup_kw(tasks), n=48)
    _same(loop, run, "d1")
    fired = [kw["think"].reason for _, _, kw in run]
    assert all(fired) and all(kw["sup"].acted for _, _, kw in run), fired
    assert st["back"].get("sp1", 0) == 2, st["back"]
    return f"the arms fired ({fired}) and SP1 closed: texts equal"


def _plain_refs(prompts, n, mk):
    """Each request decoded one token a forward (no drafter, no pool) with `mk(i)`'s keywords: the text a
    drafted request must write under the same cap."""
    import torch
    from server import app
    import test_supervisor_frame as F
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=18)
    out = []
    for i, p in enumerate(prompts):
        T._setup([T._engine(cfg, w)], [None])
        T._teardown()
        app.STATE["tok"] = F.MonTok()
        kw = mk(i)
        with F.quiet(), torch.no_grad():
            out.append(list(app.generate_stream(torch.tensor(p), n, set(), **kw)))
    return out


def test_a_spent_budget_closes_where_the_plain_decode_closes():
    """ENG-476 (fncheck, Hy4: the drafted close came 1 to 5 reasoning tokens after the plain one): a drafted
    block stops at the reasoning cap (`app._think_cut`), in the runner's tails as in the slot loop, with the
    runner's pipe and without it (`QSE_RUNNER_PIPE=0`, as Hy4 serves). Both write what one token a forward
    writes under the same budget, for caps at several offsets of a block."""
    from engine.spec import ThinkBudget
    import test_supervisor_frame as F
    lines, saved = [], R.PIPE
    try:
        for pipe in (True, False):
            R.PIPE = pipe
            for b0 in (5, 7, 10, 13):
                budgets = [b0, b0 + 3]
                def mk(i):
                    return {"think": ThinkBudget(F.MonTok(), budget=budgets[i])}
                refs = _plain_refs(_prompts(2), 40, mk)
                loop, run, st = _pair(mk)
                for i in range(2):
                    assert loop[i][0] == refs[i], (pipe, b0, i, "slot loop", refs[i], loop[i][0])
                    assert run[i][0] == refs[i], (pipe, b0, i, "runner", refs[i], run[i][0])
                    assert loop[i][2]["think"].n == run[i][2]["think"].n
                assert st["back"].get("budget", 0) == 2, st["back"]
                lines.append(f"{budgets}")
    finally:
        R.PIPE = saved
    return f"budgets {', '.join(lines[:4])}, the pipe on and off: the runner and the slot loop write the plain text"


def test_a_cap_routed_to_the_monitor_closes_where_the_plain_decode_closes():
    """ENG-476: the cap the monitor closes at SP1 (`route_budget`, the router's or the client's cap under a
    monitor that acts) is the ThinkBudget's `watch`: a drafted block stops there, SP1 is asked at the cap, and
    the hidden close lands where the plain decode's does, in the runner and in the slot loop."""
    from engine.spec import ThinkBudget
    import test_supervisor_frame as F
    caps, saved = [8, 12], R.PIPE

    def mk(i):
        mon = F.monitor("on", {})
        sup = F.begin(mon)
        assert sup.route_budget(caps[i], task="route")
        return {"sup": sup, "think": ThinkBudget(F.MonTok(), 0, arms=sup.arms, watch=(caps[i],))}
    try:
        for pipe in (True, False):
            R.PIPE = pipe
            refs = _plain_refs(_prompts(2), 40, mk)
            loop, run, st = _pair(mk)
            _same(loop, run, "routed cap")
            for i in range(2):
                assert loop[i][0] == refs[i] and run[i][0] == refs[i], (pipe, i, refs[i], loop[i][0], run[i][0])
                assert run[i][1] and run[i][2]["sup"].hidden_tokens > 0, (pipe, i, "the close was the monitor's")
            assert st["back"].get("sp1", 0) == 2, st["back"]
    finally:
        R.PIPE = saved
    return f"caps {caps} closed hidden at SP1, the pipe on and off: the plain decode's text in the runner and the slot loop"


def test_a_backstop_count_closes_where_the_plain_decode_closes():
    """engine-ext-v1 3.3 (ENG-476): D2's backstop is a count only the monitor knows; its supervisor names it in
    `close_counts`, the engine reads it (`app._watch_sync`, as the handler does after it builds the budget, and
    after each SP1 verdict), and a drafted block stops there. The runner and the slot loop, the pipe on and off,
    write the plain decode's text, D2's close where the plain decode's is."""
    import test_supervisor_frame as F
    from server import app
    lines, saved = [], R.PIPE

    def kw(cap):
        k = _sup_kw(F.backstop(cap))
        sync = getattr(app, "_watch_sync", None)           # the handler's step (3.3)
        if sync is not None:
            sync(k["sup"], k["think"])
        return k
    try:
        for pipe in (True, False):
            R.PIPE = pipe
            for caps in ((9, 14), (11, 7), (12, 17)):
                def mk(i):
                    return kw(caps[i])
                refs = _plain_refs(_prompts(2), 40, mk)
                loop, run, st = _pair(mk)
                _same(loop, run, "backstop")
                for i in range(2):
                    assert loop[i][0] == refs[i], (pipe, caps, i, "slot loop", refs[i], loop[i][0])
                    assert run[i][0] == refs[i], (pipe, caps, i, "runner", refs[i], run[i][0])
                    assert run[i][2]["sup"].hidden_tokens > 0, (pipe, caps, i, "D2 closed")
                lines.append(f"{caps}")
    finally:
        R.PIPE = saved
    return f"D2 at {', '.join(lines[:3])}, the pipe on and off: the plain decode's text"


def test_sp1_needed_skips_quiet_blocks_and_queues_pipe_drafts():
    """engine-ext-v1 3.4: a supervisor whose `sp1_needed` returns False below its cap or stall skips the runner's SP1
    gate (`sp1_marks == 0`) so `QSE_RUNNER_PIPE=1` queues ahead-drafts in `_tails`, and returns True at the cap so the
    close lands on the exact token of the slot loop and the plain decode."""
    from engine.spec import ThinkBudget
    from server import app
    import test_supervisor_frame as F
    tok = F.MonTok()
    close_ids = tok.encode(F.CLOSE_TEXT)
    vis_ids = tok.encode("</think>\n\n")

    class _MockSup34:
        watches_blocks = True

        def __init__(self, cap: int):
            self.cap = cap
            self.close_counts = (cap,)
            self.needed_calls = 0
            self.block_calls = 0
            self.acted = False
            self.gave_up = None
            self.cuts: list = []
            self.hidden_tokens = 0
            self.forwarding = None
            self.forwarded_at = 0.0
            self.resume_ms: list = []

        def sp1_needed(self, reasoning_tokens, stall, share) -> bool:
            self.needed_calls += 1
            return bool(stall is not None or reasoning_tokens >= self.cap)

        def at_block(self, ev, room):
            self.block_calls += 1
            if not self.acted and (ev.stall is not None or ev.reasoning_tokens >= self.cap):
                self.acted = True
                hidden = len(close_ids) - len(vis_ids)
                self.hidden_tokens += hidden
                from server import ext as ext_mod
                return ext_mod.Event({"kind": "CLOSE_REASONING", "task": "B", "reason": "cap", "text": None,
                                      "ids": list(close_ids), "visible": list(vis_ids), "hidden": hidden,
                                      "budget": None, "detail": {}})
            return None

        def at_finish(self, ev, room):
            return None

        def done(self, outcome, detail):
            return None

    def kw(cap: int):
        sup = _MockSup34(cap)
        th = ThinkBudget(tok, budget=0)
        app._watch_sync(sup, th)
        return {"sup": sup, "think": th}

    saved_pipe, real_prop, tail_seen = R.PIPE, R.Runner._propose, []

    def spy_prop(self, tasks, t0, *, deadline=True):
        if not deadline:
            tail_seen.append(len(tasks))
        return real_prop(self, tasks, t0, deadline=deadline)

    R.Runner._propose = spy_prop
    try:
        R.PIPE = True
        tail_seen.clear()
        loop, run, st = _pair(lambda i: kw(200), n=28)
        _same(loop, run, "mock34 quiet")
        tail_drafts = sum(tail_seen)
        assert st["sp1_marks"] == 0 and tail_drafts > 0, (st, tail_seen)
        assert sum(v["n"] for v in R.RUNNER._tails_e.values()) > 0, R.RUNNER._tails_e
        assert all(k["sup"].needed_calls > 0 and k["sup"].block_calls == 0 for _, _, k in run)
        for pipe in (True, False):
            R.PIPE = pipe
            caps = (9, 14)
            refs = _plain_refs(_prompts(2), 40, lambda i: kw(caps[i]))
            loop, run, st = _pair(lambda i: kw(caps[i]), n=40)
            _same(loop, run, f"mock34 cap pipe={pipe}")
            assert st["sp1_marks"] == 2 and st["back"].get("sp1", 0) == 2, (pipe, st)
            for i in range(2):
                assert loop[i][0] == refs[i] and run[i][0] == refs[i], (pipe, i, refs[i], run[i][0])
                assert run[i][2]["sup"].block_calls == 1 and run[i][2]["sup"].hidden_tokens > 0
    finally:
        R.PIPE = saved_pipe
        R.Runner._propose = real_prop
    return f"quiet: 0 SP1 marks, {tail_drafts} piped tail drafts; at caps (9, 14): 1 SP1 mark/lane == plain"


def test_sp1_needed_through_the_monitor_matches_caps_grey_and_arms():
    """engine-ext-v1 3.4 with TandemApp's Supervisor: quiet reasoning blocks skip SP1 and keep `QSE_RUNNER_PIPE=1`
    ahead-drafting when `Supervisor.sp1_needed` is present; D2's backstop, a routed cap, D1's grey band and D1's stall
    arms fire SP1 and match the slot loop's tokens, hidden spans and `COUNTS` (`_passes`) and the plain decode's text."""
    import yaml
    from engine.spec import ThinkBudget
    from server import app
    import test_supervisor_frame as F

    def done_record(kw):
        sup = kw["sup"]
        passes = dict(getattr(sup, "_passes", {}) or {})
        sup.finish("stop")
        evs = [(e.get("task"), e.get("decision"), e.get("counts"), e.get("reason"))
               for e in sup.monitor.journal.events()]
        return passes, evs

    def kw_backstop(cap: int):
        k = _sup_kw(F.backstop(cap))
        app._watch_sync(k["sup"], k["think"])
        return k

    def kw_routed(cap: int):
        mon = F.monitor("on", {})
        sup = F.begin(mon)
        assert sup.route_budget(cap, task="route")
        th = ThinkBudget(F.MonTok(), 0, arms=sup.arms, watch=(cap,))
        app._watch_sync(sup, th)
        return {"sup": sup, "think": th}

    base_d1 = yaml.safe_load(open(F.policy_mod.DEFAULT_PATH))["tasks"]["D1"]
    rep_grey = dict(base_d1["arms"]["repeat"], gram=1, window=12, min_tokens=16, every=4,
                    grey=0.01, act=0.99, in_a_row=10)
    grey_tasks = {"D1": {"rule": "reasoning_loop", "mode": "act", "close": F.CLOSE_TEXT,
                         "arms": {"repeat": rep_grey}}}
    stall_arms = {"loop": {"min_size": 1, "max_size": 8, "min_count": 2, "min_span": 6},
                  "novelty": {"window": 8, "gram": 2, "min_tokens": 8, "below": 0.9}}
    stall_tasks = {"D1": {"rule": "reasoning_loop", "mode": "act", "close": F.CLOSE_TEXT, "arms": stall_arms}}

    saved_pipe, real_prop, tail_seen = R.PIPE, R.Runner._propose, []

    def spy_prop(self, tasks, t0, *, deadline=True):
        if not deadline:
            tail_seen.append(len(tasks))
        return real_prop(self, tasks, t0, deadline=deadline)

    R.Runner._propose = spy_prop
    try:
        # 1. Quiet reasoning blocks below cap/stall
        R.PIPE = True
        tail_seen.clear()
        loop, run, st = _pair(lambda i: kw_backstop(200), n=24)
        _same(loop, run, "monitor quiet")
        has_34 = callable(getattr(run[0][2]["sup"], "sp1_needed", None))
        if has_34:
            assert st["sp1_marks"] == 0 and sum(tail_seen) > 0, (st, tail_seen)
        for i in range(2):
            assert done_record(loop[i][2]) == done_record(run[i][2]), ("quiet counts", i)

        # 2. D2 backstop, routed cap, D1 grey band, D1 stall arm (pipe on and off)
        cases = (
            ("d2", 40, lambda i: kw_backstop((9, 14)[i])),
            ("routed", 40, lambda i: kw_routed((8, 12)[i])),
            ("grey", 48, lambda i: _sup_kw(grey_tasks)),
            ("stall", 48, lambda i: _sup_kw(stall_tasks)),
        )
        for label, n_tok, mk in cases:
            for pipe in (True, False):
                R.PIPE = pipe
                tail_seen.clear()
                refs = _plain_refs(_prompts(2), n_tok, mk)
                loop, run, st = _pair(mk, n=n_tok)
                _same(loop, run, f"{label} pipe={pipe}")
                for i in range(2):
                    assert loop[i][0] == refs[i] and run[i][0] == refs[i], (label, pipe, i)
                    rec_l, rec_r = done_record(loop[i][2]), done_record(run[i][2])
                    assert rec_l == rec_r, (label, pipe, i, rec_l, rec_r)
                    if label == "grey":
                        assert any("_grey" in str(r or "") for _, _, _, r in rec_r[1]), (pipe, i, rec_r[1])
                if label == "grey" and has_34 and pipe:
                    assert sum(tail_seen) > 0, (label, st)
    finally:
        R.PIPE = saved_pipe
        R.Runner._propose = real_prop
    return f"monitor (3.4={has_34}): quiet, D2, routed cap, D1 grey and D1 stall match tokens, spans and COUNTS"


def test_a_raising_sp1_needed_detaches_cleanly_and_finishes():
    """engine-ext-v1 3.4: a supervisor whose `sp1_needed` raises detaches on that block, counts
    `qse_ext_errors_total{hook="sp1_needed"}` once per request, emits no SP1 marker (`at_block` is never asked), and
    finishes with the headless stream's tokens."""
    from engine.spec import ThinkBudget
    from server.api import metrics
    import test_supervisor_frame as F

    class _BoomSup:
        watches_blocks = True

        def __init__(self):
            self.block_calls = 0

        def sp1_needed(self, reasoning_tokens, stall, share) -> bool:
            raise RuntimeError("sp1_needed boom")

        def at_block(self, ev, room):
            self.block_calls += 1
            return None

        def at_finish(self, ev, room):
            return None

        def done(self, outcome, detail):
            return None

    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=18)
    prompts = _prompts(2)
    refs = [T._greedy(cfg, w, p, 28) for p in prompts]
    fulls = [p + r for p, r in zip(prompts, refs)]
    base, _ = _serve(cfg, w, prompts, fulls, 28,
                     lambda i: {"think": ThinkBudget(F.MonTok(), budget=0)}, runner=True)
    before = metrics.ext_errors_total.values.get(("sp1_needed",), 0.0)
    run, st = _serve(cfg, w, prompts, fulls, 28,
                     lambda i: {"sup": _BoomSup(), "think": ThinkBudget(F.MonTok(), budget=0)}, runner=True)
    after = metrics.ext_errors_total.values.get(("sp1_needed",), 0.0)
    assert after == before + 2, (before, after)
    assert st["sp1_marks"] == 0 and st["errors"] == 0, st
    for i in range(2):
        assert run[i][0] == base[i][0] and run[i][2]["sup"].block_calls == 0, (i, run[i][2]["sup"].block_calls)
    return "raising sp1_needed detached once a request, counted hook='sp1_needed', 0 SP1 marks, headless tokens"


def test_in_turn_narrator_slices_are_gated_when_parallel_slots_run():
    """With side slots (`par is not None`), the round runner drives GPU passes and graph captures on its own thread
    while the HTTP thread drains `task.q` without `par.turn` or `capture_lock.GUARD`; `use_voice`, `reader`,
    `sh_inline` and `thoughts` in `server/app.py` each require `par is None`."""
    import ast
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server", "app.py")).read()
    tree = ast.parse(src)
    guarded = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("use_voice", "reader", "sh_inline", "thoughts"):
                seg = ast.get_source_segment(src, node.value) or ""
                if "narr" in seg or "shadow_svc" in seg or "ui.voice" in seg:
                    guarded[name] = "par is None" in seg
    assert guarded == {"use_voice": True, "reader": True, "sh_inline": True, "thoughts": True}, guarded
    return "use_voice, reader, sh_inline and thoughts all require `par is None`"


def test_spd249_a_spent_budget_is_closed_on_the_slots_thread():
    """A client's reasoning budget, with and without a supervisor: the forced close (its phrase streamed) is
    the slot loop's."""
    from engine.spec import ThinkBudget
    import test_supervisor_frame as F
    for with_sup in (False, True):
        def mk(i):
            if with_sup:
                return _sup_kw({}, budget=6 + 5 * i)
            return {"think": ThinkBudget(F.MonTok(), budget=6 + 5 * i)}
        loop, run, st = _pair(mk)
        _same(loop, run, f"budget sup={with_sup}")
        assert all(kw["think"].done for _, _, kw in run), [kw["think"].n for _, _, kw in run]
        assert st["back"].get("budget", 0) == 2, st["back"]
    return f"the budget's forced close on the slot's thread, with and without a supervisor ({st['back']})"


def test_spd249_sp3_regenerate_records_the_same_cuts():
    import test_supervisor_frame as F
    from tandemapp.conductor.monitor import Action
    from tandemapp.conductor.monitor.policy import REGENERATE_CALL

    def regen(ev, task, sup):
        if sup.memo.get("regen"):
            return None
        sup.memo["regen"] = True
        a = Action(REGENERATE_CALL, reason="t", text="again")
        a.ids = sup.monitor.ids(sup.policy.templates["regen_turn"].replace("{text}", "again"))
        a.visible = []
        return a
    with F.rule("t249_regen", "SP2", regen):
        loop, run, st = _pair(lambda i: _sup_kw({"R": {"rule": "t249_regen", "mode": "act"}}), eos_at=10)
    _same(loop, run, "sp3")
    cuts = [list(kw["sup"].cuts) for _, _, kw in run]
    assert all(cuts), cuts
    return f"REGENERATE_CALL at SP2: the cuts {cuts} and texts equal"


def test_spd249_plain_steps_with_and_without_joint_plain():
    """No draft at every third block: the plain step alone (`_plain`, SP2 there too), or with `joint_plain`
    the anchor alone in the joint pass (the 27B's and LFM2.5's families): the slot loop's texts."""
    import test_supervisor_frame as F
    with F.rule("t249_cont", "SP2", F._continue_once):
        tasks = {"T": {"rule": "t249_cont", "mode": "act"}}
        for jp in (False, True):
            _JP_ANCHORS[0] = 0
            loop, run, st = _pair(lambda i: _sup_kw(tasks, budget=14 + 3 * i), eos_at=8, gap=True,
                                  joint_plain=jp)
            _same(loop, run, f"joint_plain={jp}")
            assert st["plain" if not jp else "joint"] > 0, st
            assert (_JP_ANCHORS[0] > 0) == jp, _JP_ANCHORS
            assert sum(st["back"].values()) >= 2, st["back"]
    return f"plain steps and joint anchors with hand-backs: texts equal ({st['back']})"


def test_spd249_a_slow_consumer_waits_alone():
    """SP1 is asked when the stream has read up to its marker: a slow reader keeps its task out of the
    rounds (no deadlock), and the other lane writes the slot loop's text."""
    import time
    import test_supervisor_frame as F
    with F.rule("t249_pass1", "SP1", lambda ev, task, sup: None):
        tasks = {"P1": {"rule": "t249_pass1", "mode": "act"}}

        def slow(i, gen, pool):
            out = []
            for t in gen:
                out.append(t)
                if i == 1:
                    time.sleep(0.02)
            return out
        loop, run, st = _pair(lambda i: _sup_kw(tasks), consume=slow, n=36)
    _same(loop, run, "slow")
    assert st["sat_out"] > 0, st
    return f"a slow reader: {st['sat_out']} rounds sat out, texts equal"


def test_spd249_a_client_that_leaves_during_a_hand_back_frees_the_turn():
    """The client of slot 1 stops reading inside a hand-back (the tokens before a dropped end token, after a
    hidden continue); its slot is given back and the stream closed later: the turn is free at the end, and
    slot 0 writes the slot loop's text."""
    import test_supervisor_frame as F

    def leave(i, gen, pool):
        out = []
        if i == 0:
            return list(gen)
        for t in gen:
            out.append(t)
            if len(out) >= 3 and _acted[0]:
                break
        if pool.turn.held_by(i):                              # `_par_end`
            pool.turn.release(i)
        s = pool.slots[i]
        s.phase, s.owner = "", None
        from server import slots
        slots.bind(None)
        gen.close()
        return out
    _acted = [False]

    def mk(i):
        kw = _sup_kw({"T": {"rule": "t249_cont", "mode": "act"}})
        if i == 1:
            real = kw["sup"].at_finish

            def at_finish(ev, room):
                a = real(ev, room)
                _acted[0] = _acted[0] or a is not None
                return a
            kw["sup"].at_finish = at_finish
        return kw
    with F.rule("t249_cont", "SP2", F._continue_once):
        loop, run, st = _pair(mk, eos_at=12, consume=leave)
    assert loop[0][0] == run[0][0], (loop[0][0], run[0][0])
    assert _acted[0] and len(run[1][0]) < len(loop[1][0]), (len(run[1][0]), len(loop[1][0]))
    return f"slot 1 left after {len(run[1][0])} tokens inside a hand-back; the turn free, slot 0's text kept"


def _hooked_multi(extra=None):
    """engine.model's joint pass with the family's GPU-wait hook after it (`busy.busy()`, as Flash-Next calls it between
    its pass's issue and its wait); `extra()` runs first. Returns (module, the real pass)."""
    import engine.model as M
    from engine.methods import busy
    real = M.forward_tree_multi

    def multi(items):
        out = real(items)
        if extra is not None:
            extra()
        busy.busy()
        return out
    M.forward_tree_multi = multi
    return M, real


def _knobs_off(M, real):
    from engine.methods import busy
    M.forward_tree_multi = real
    R.BUSY_WORK = R.GC_CTL = False
    busy.HOOK = None
    busy.hold(False)


def test_spd249_busy_work_hands_the_tokens_over_in_the_gpu_wait():
    """SPD-249 (QSE_RUNNER_BUSY_WORK): a joint round's tokens are held and handed to the slots' threads in the next
    pass's GPU wait (the family's `busy()`), a gated thread waits for that window; every request writes its alone text.
    A family that never calls the hook: nothing is held."""
    from engine.methods import busy
    M, real = _hooked_multi()
    R.BUSY_WORK = True
    try:
        out = _check(3)
        hk = dict(R.RUNNER.stats["busy"])
        rep = R.RUNNER.report()["host_work"]
        w0 = busy.report()["windows"]
    finally:
        _knobs_off(M, real)
    assert hk["waits"] > 0 and hk["flushed"] > 0, hk
    assert rep["busy_work"] and w0 > 0, (rep, w0)
    R.BUSY_WORK = True
    try:
        _check(2)
        hk2 = dict(R.RUNNER.stats["busy"])
    finally:
        _knobs_off(M, M.forward_tree_multi)
    assert hk2["waits"] == 0 and hk2["flushed"] == 0, hk2
    return f"{out}; held tokens handed over in {hk['waits']} GPU waits ({hk['flushed']} pushes, {hk['late']} late)"


def test_spd249_a_held_task_ends_hands_back_and_marks_in_order():
    """Busy work with the supervisor's hand-backs and SP1 markers: every message after the tokens held before it, no
    deadlock, the slot loop's texts."""
    M, real = _hooked_multi()
    R.BUSY_WORK = True
    try:
        out = test_spd249_a_supervisor_that_never_acts_writes_the_slot_loops_text()
        hk = dict(R.RUNNER.stats["busy"])
    finally:
        _knobs_off(M, real)
    assert hk["waits"] > 0, hk
    return f"{out}; {hk}"


def test_spd249_held_tokens_go_before_another_holder_takes_the_turn():
    """Busy work with a holder waiting for the turn (a prefill chunk, a burst, a lane job): before the runner releases the
    turn to it, the tokens it holds are on the slots' queues and its windows are given up, so neither a stream nor a
    gated thread waits through the other holder's work; the texts stay the alone texts."""
    import threading
    import time
    from engine.methods import busy
    from server import app
    seen: dict = {}
    th: list = []

    def holder(turn):
        turn.acquire("prefill")             # waits behind the runner's round
        try:
            r = R.RUNNER
            seen["held"] = sum(len(t.held) for t in list(r.tasks) + list(r._held.values()))
            seen["busy_held"] = busy.report()["held"]
            t0 = time.perf_counter()
            seen["gate"] = busy.gate(1.0)
            seen["gate_ms"] = 1e3 * (time.perf_counter() - t0)
            seen["round"] = r.stats["rounds"]
            time.sleep(0.05)                # the other holder's work
        finally:
            turn.release("prefill")

    def extra():
        r = R.RUNNER
        if th or r is None or r.stats["rounds"] < 3 or not r._held:
            return
        turn = app.LOCK.turn
        th.append(threading.Thread(target=holder, args=(turn,)))
        th[0].start()
        t_end = time.perf_counter() + 2.0
        while "prefill" not in turn._waiting and time.perf_counter() < t_end:
            time.sleep(0.001)                   # the holder queued behind this round before the round goes on
        seen["waiting"] = int("prefill" in turn._waiting)
    M, real = _hooked_multi(extra)
    R.BUSY_WORK = True
    try:
        out = _check(3)
        hk = dict(R.RUNNER.stats["busy"])
    finally:
        _knobs_off(M, real)
        for x in th:
            x.join(5.0)
    assert th and seen.get("waiting", 0) >= 1, seen
    assert seen["held"] == 0 and not seen["busy_held"], seen
    assert seen["gate"] and seen["gate_ms"] < 50, seen
    assert hk["handoff"] > 0 and hk["waits"] > 0, hk
    return (f"{out}; the other holder got the turn after round {seen['round']} with 0 tokens held, its gate at once "
            f"({seen['gate_ms']:.1f} ms); {hk['handoff']} pushes handed over before hand-offs")


def test_spd249_a_turn_that_would_wait_takes_the_held_tokens_first():
    """Busy work, the runner's acquire: a free turn keeps the held tokens for the next GPU wait; a turn another holder took
    between the rounds gets them onto the queues (and the windows given up) before the runner waits for it."""
    import threading
    import time
    import types
    from engine.methods import busy, draft_meet
    from server import slots
    R.BUSY_WORK, meet0 = True, draft_meet.MEET
    try:
        turn = slots.Turn(quantum_s=0.0)
        r = R.Runner(types.SimpleNamespace(turn=turn), None)
        t = R.Task(None, None, None, None, None, None, [], 0, 0, 0, 8, set(), None, 1, None, "cpu")
        t.hold([1, 2], 1)
        r._held[id(t)] = t
        r._busy_on = True
        busy.hold(True)
        r._acquire(turn)                                # free: no hand-off, the tokens wait for the GPU wait
        assert turn.held_by("runner") and t.held and t.q.empty() and busy.report()["held"]
        turn.release("runner")
        turn.acquire("prefill")                         # another holder between the rounds
        got = []
        th = threading.Thread(target=lambda: (r._acquire(turn), got.append(turn.held_by("runner"))), daemon=True)
        th.start()
        t_end = time.perf_counter() + 2.0
        while not turn.waiting() and time.perf_counter() < t_end:
            time.sleep(0.001)
        assert turn.waiting() == 1 and not got
        assert not t.held and t.q.get_nowait() == ("tokens", [1, 2]), t.held
        assert not busy.report()["held"] and busy.gate(1.0) and r.stats["busy"]["handoff"] == 1, (
            busy.report(), r.stats["busy"])                 # one held message (a push of two tokens)
        turn.release("prefill")
        th.join(2.0)
        assert got == [True], got
        turn.release("runner")
    finally:
        for who in ("prefill", "runner"):
            if turn.held_by(who):
                turn.release(who)
        R.BUSY_WORK, draft_meet.MEET = False, meet0
        busy.HOOK = None
        busy.hold(False)
    return "free turn: held for the GPU wait; taken turn: on the queue and the windows given up before the wait"


def test_spd249_a_stream_that_stops_early_ends_its_generation_before_the_bookkeeping():
    """SPD-249: `_serve`'s streamed loop breaks at the end token (a stop string, an argument loop) with the generation
    still open; `_end_generation` closes it right after the loop, before `_remember` (the state snapshot), so a
    runner-decoded slot has its GPU turn back (`_runner_decode`'s finally) while it clones its rows. 2026-10-31: the
    clone ran beside a joint graph capture and failed it (cudaErrorStreamCaptureInvalidated)."""
    import ast
    from server import app
    seen = []

    def gen():
        try:
            for t in (1, 2, 3, 99, 4):
                yield t
        finally:
            seen.append("end")                  # `_runner_decode`: the turn back
    g = gen()
    for t in g:
        if t == 99:
            break
    assert seen == []
    app._end_generation(g)
    assert seen == ["end"]
    app._end_generation(g)                      # closed already: nothing
    app._end_generation(None)
    assert seen == ["end"]
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server", "app.py")).read()
    tree = ast.parse(src)
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For) and isinstance(n.iter, ast.Name)
             and n.iter.id == "source" and any(isinstance(b, ast.Break) for b in ast.walk(n))]
    assert loops, "the streamed loop over `source` with its breaks"
    calls = [(c.lineno, c.func.id) for c in ast.walk(tree) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and c.func.id in ("_remember", "_end_generation")]
    for lp in loops:
        after = sorted(x for x in calls if x[0] > lp.end_lineno)
        first_rem = next(n for n, f in after if f == "_remember")
        assert any(f == "_end_generation" and lp.end_lineno < n < first_rem for n, f in after), (lp.lineno, after[:4])
    return f"the generation's end runs at once; {len(loops)} breaking stream loop(s) close it before `_remember`"


def test_spd249_task_messages_keep_their_order():
    t = R.Task(None, None, None, None, None, None, [], 0, 0, 0, 8, set(), None, 1, None, "cpu")
    t.hold([1, 2], 3)
    t.hold([3], 3)
    assert t.q.empty() and t.held_at == 3
    t.push([4])
    t.hold([5], 4)
    t.put(("sp1", None))
    t.hold([6], 5)
    t.end("eos")
    got = []
    while not t.q.empty():
        got.append(t.q.get())
    assert got == [("tokens", [1, 2]), ("tokens", [3]), ("tokens", [4]), ("tokens", [5]), ("sp1", None),
                   ("tokens", [6]), ("end", "eos")], got
    return "held, pushed, marked and ended: one order"


def test_spd249_a_gated_thread_waits_for_the_next_window():
    import threading
    import time
    from engine.methods import busy
    assert busy.gate(5.0)                               # no runner holds windows: at once
    busy.hold(True)
    busy.opened()                                       # an open window does not count: the next one does
    got = []
    th = threading.Thread(target=lambda: got.append((busy.gate(5.0), time.perf_counter())))
    th.start()
    time.sleep(0.05)
    assert not got
    t0 = time.perf_counter()
    busy.closed()
    busy.opened()
    th.join(2.0)
    assert got and got[0][0] and got[0][1] - t0 < 1.0, got
    assert not busy.gate(0.02)                          # held, no window: the timeout
    th = threading.Thread(target=lambda: got.append((busy.gate(5.0), 0)))
    th.start()
    time.sleep(0.02)
    busy.hold(False)                                    # the runner gives windows up: every waiter goes
    th.join(2.0)
    assert len(got) == 2 and got[1][0], got
    return "at once while not held; the next window; the timeout; a release lets waiters go"


class _Cyc:
    """Cyclic garbage the collector alone frees."""

    alive = 0

    def __init__(self):
        _Cyc.alive += 1
        self.me = self

    def __del__(self):
        _Cyc.alive -= 1


def test_spd249_no_automatic_collection_in_the_rounds_and_memory_stays_bounded():
    """SPD-249 (QSE_RUNNER_GC): the load frozen; no automatic collection while the rounds run, the young
    generations collected in the GPU waits, the full one every GC_FULL_ROUNDS rounds and in the idle gap, Python's
    collector back on when the runner idles; 300 cyclic objects a pass never pile up; every text its alone text."""
    import gc
    import time
    seen = {"auto_on": 0, "passes": 0, "peak": 0}

    def garbage():
        seen["passes"] += 1
        seen["auto_on"] += int(gc.isenabled())
        for _ in range(300):
            _Cyc()
        seen["peak"] = max(seen["peak"], _Cyc.alive)
    M, real = _hooked_multi(garbage)
    R.GC_CTL, full0, R.GC_FULL_ROUNDS = True, R.GC_FULL_ROUNDS, 7
    for k in [k for k in R.GC_STATS if k not in ("frozen", "load_ms")]:
        del R.GC_STATS[k]
    try:
        R.gc_after_load(log=lambda s: None)
        frozen = R.GC_STATS["frozen"]
        out = _check(3)
        t_end = time.perf_counter() + 5.0
        while time.perf_counter() < t_end and ("full_idle" not in R.GC_STATS or not gc.isenabled()):
            time.sleep(0.05)
        st = {k: v for k, v in R.GC_STATS.items()}
        rep = R.RUNNER.report()["host_work"]
    finally:
        gc.unfreeze()
        R.GC_FULL_ROUNDS = full0
        _knobs_off(M, real)
        gc.enable()
    assert frozen and frozen > 1000, frozen
    assert seen["passes"] > 0 and seen["auto_on"] == 0, seen
    assert st.get("young_busy", [0])[0] > 0 and st.get("full_busy", [0])[0] > 0, st
    assert "full_idle" in st and rep["gc_enabled"], (st, rep)
    gc.collect()
    assert seen["peak"] <= 300 * 4 and _Cyc.alive == 0, (seen, _Cyc.alive)
    return (f"{out}; {frozen} frozen, young in {st['young_busy'][0]} waits, full {st['full_busy'][0]} in waits + "
            f"{st['full_idle'][0]} idle, peak {seen['peak']} live cyclic objects")

# ------------------------------------------------------------------ ENG-485: lanes that take turns

def _no_meeting(engine_cls, k=2, n=40):
    """ENG-485: `k` requests decoding at once through the runner on a pool with no meeting (a family whose lanes
    take turns, `caps.joint_verify` False, or --parallel-batch off), each slot's engine an `engine_cls`:
    (the texts, each request's alone text, the runner's stats, the slots' phases after)."""
    import threading
    import torch
    from server import app, slots
    cfg = T.tiny_config()
    w = T.FakeWeights(cfg, seed=5)
    prompts = [[(3 + 7 * i + 11 * j) % 96 + 1 for j in range(10 + 3 * i)] for i in range(k)]
    refs = [T._greedy(cfg, w, p, n) for p in prompts]
    fulls = [p + r for p, r in zip(prompts, refs)]
    alone = [T._alone(cfg, w, p, f, n) for p, f in zip(prompts, fulls)]

    def engine():
        eng = engine_cls(cfg, w, max_len=256, device="cpu")
        eng.kv.k = eng.kv.k.to(T.DT)
        eng.kv.v = eng.kv.v.to(T.DT)
        eng.state.conv = eng.state.conv.to(T.DT)
        return eng
    pool = T._setup([engine() for _ in prompts], [T.OracleTree(f) for f in fulls])
    pool.meeting = None
    R.RUNNER = None
    outs, errs = {}, []
    go = threading.Barrier(k)

    def run(i):
        try:
            go.wait()
            if i == 0:
                with app.LOCK:
                    with torch.no_grad():
                        outs[i] = list(app.generate_stream(torch.tensor(prompts[i]), n, set()))
                return
            s = pool.slots[i]
            slots.bind(s)
            pool.turn.reset(i)
            pool.turn.acquire(i)
            try:
                with torch.no_grad():
                    outs[i] = list(app.generate_stream(torch.tensor(prompts[i]), n, set()))
            finally:
                if pool.turn.held_by(i):
                    pool.turn.release(i)
                slots.bind(None)
        except BaseException as exc:                               # noqa: BLE001
            errs.append(exc)

    ths = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(k)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(120)
    alive = [th.is_alive() for th in ths]
    stats = dict(R.RUNNER.stats) if R.RUNNER is not None else None
    phases = [s.phase for s in pool.slots]
    T._teardown()
    if errs:
        raise errs[0]
    assert not any(alive), f"a request never ended: {alive}"
    return [outs[i] for i in range(k)], alone, stats, phases


def test_no_meeting_means_one_lane_a_pass():
    """ENG-485 (the design's step 1, test 1): a family that takes turns (`joint_verify` False, no joint pass of its
    own) through the runner: each lane verifies alone, the 27B's joint pass is never called on its lanes, and each
    request writes its alone text. Before the fix the runner put both lanes into one pass and called the 27B's
    function on them."""
    import dataclasses
    import engine.model as M
    from engine.models.qwen3_5.adapter import Qwen38Engine

    class Turns(Qwen38Engine):
        caps = dataclasses.replace(Qwen38Engine.caps, joint_verify=False)
        forward_tree_multi = None
    called = []
    real = M.forward_tree_multi

    def foreign(items):
        called.append(len(items))
        raise AssertionError(f"another family's joint pass called with {len(items)} lanes")
    M.forward_tree_multi = foreign
    try:
        texts, alone, stats, phases = _no_meeting(Turns)
    finally:
        M.forward_tree_multi = real
    assert not called, called
    for i, (a, b) in enumerate(zip(texts, alone)):
        assert a == b, (i, b, a)
    assert stats is not None and stats["joint"] == 0 and stats["errors"] == 0 and stats["rounds"] > 0, stats
    assert all(p == "" for p in phases), phases
    return f"2 requests, {stats['rounds']} rounds, each lane its own verify; each its alone text"


def test_parallel_batch_off_cuts_nothing_and_shares_no_pass():
    """ENG-485 (test 2): --parallel-batch off on a family that has a joint pass: no meeting, so the runner neither
    cuts a tree nor hands two lanes to the family's pass (before the fix both lanes went to it uncut, past its row
    cap); each request writes its alone text."""
    import engine.model as M
    from engine.models.qwen3_5.adapter import Qwen38Engine
    from server import slots
    calls, cuts = [], []
    real_multi, real_cut = M.forward_tree_multi, slots.joint_cut

    class Joint(Qwen38Engine):
        @staticmethod
        def forward_tree_multi(items):
            calls.append(len(items))
            return real_multi(items)

    def cut(trees, *a, **kw):
        cuts.append(len(trees))
        return real_cut(trees, *a, **kw)
    slots.joint_cut = cut
    try:
        texts, alone, stats, _ = _no_meeting(Joint)
    finally:
        slots.joint_cut = real_cut
    assert not any(n > 1 for n in calls), calls
    assert not cuts, cuts
    for i, (a, b) in enumerate(zip(texts, alone)):
        assert a == b, (i, b, a)
    assert stats is not None and stats["errors"] == 0 and stats["joint"] == len(calls), (stats, calls)
    return f"{stats['rounds']} rounds, no pass of two lanes, no cut; each its alone text"


def test_track_propagates_early_close_even_with_another_reference():
    from server.api.usage import RequestRecord
    from server import app
    events = []
    def source():
        try:
            yield 1
            yield 2
        finally:
            events.append("released")
    inner = source()
    tracked = RequestRecord("test", "chat", False).track(inner)
    assert next(tracked) == 1
    app._end_generation(tracked)
    assert events == ["released"]
    assert list(inner) == []


def test_busy_gc_samples_survivors_without_skipping_collection():
    import gc
    from unittest.mock import patch
    from server import round_runner as rr
    runner = object.__new__(rr.Runner)
    with patch.dict(rr.GC_STATS, {}, clear=True), patch.object(gc, "collect") as collect, \
            patch.object(gc, "get_objects", return_value=[1, 2]) as objects:
        for i in range(17):
            runner._gc_collect(full=True, kind="busy")
        assert collect.call_count == 17 and objects.call_count == 2
        assert rr.GC_STATS["old_after_full"] == 2
        assert runner._gc_rounds == 0


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"  {name:70s} ok   {fn() or ''}")
            passed += 1
    print(f"{passed} passed")
