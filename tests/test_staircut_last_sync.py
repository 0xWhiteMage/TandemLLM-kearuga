"""Behavioral lifecycle tests for StairCut.last sync, path validation, and truncation safety.

Covers:
  - adaptive cut -> fixed_width / read_tree transitions (including multi-lane 1 -> 2 -> 1),
  - real accepted row-path pairing on branching sibling and merged lookup trees,
  - internal DraftTree.truncate() (shortening + score reordering + lookup backoff ownership)
    and external verify-width clamps,
  - StairCut.observe() validation across ordinary and merged cuts (no partial mutation, no print spam),
  - lifecycle resets (reset, state_resume, state_restore, warming, abandoned generator),
  - read_tree + read_q safety, observe_spec tokens=0 guard, and conditional report() mismatch output.
"""

from __future__ import annotations

import io
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from engine.methods.mtp_drafter import MTPTreeDrafter, NoHead  # noqa: E402
from engine.methods.staircut import PriceModel, StairCut  # noqa: E402
from engine.methods.walk import accept_tree  # noqa: E402
from engine.tree import DraftTree  # noqa: E402

PRICES = {"0": {"chain": {"1": 24.0, "2": 28.0, "3": 31.0, "4": 35.0, "5": 39.0, "6": 43.0}}}


def _cut(*, siblings: bool = False) -> StairCut:
    return StairCut(PriceModel(PRICES, 3.7), siblings=siblings)


class _StubEng:
    def __init__(self, *, cls: int = 0, captured: bool = False):
        self.cls = cls
        self.captured = captured
        self.commit_ms = 0.0
        self.plain_captured = False

    def price_class(self, n: int) -> int:
        return self.cls

    def last_streams(self) -> torch.Tensor:
        return torch.zeros((1, 4), dtype=torch.float32)


class _StubHead:
    def __init__(self, depth: int = 4, *, widths: dict | None = None, read_tree_fn=None, read_q_fn=None):
        self.depth = depth
        self.st = types.SimpleNamespace(length=0)
        self.captures = 0
        self.toks = [(10 + i, 20 + i) for i in range(depth)]
        self.probs = [(0.84, 0.05) for _ in range(depth)]
        self._widths = widths
        self._read_tree_fn = read_tree_fn
        self._read_q_fn = read_q_fn
        if read_tree_fn is not None:
            self.read_tree = read_tree_fn
        if read_q_fn is not None:
            self.read_q = read_q_fn
        self._views = [(torch.zeros((32, 4)), 0)]

    def fixed_width(self, lanes: int):
        if self._widths is None:
            return None
        return self._widths.get(lanes)

    def reset(self) -> None:
        self.st.length = 0

    def prime(self, rows, nexts) -> None:
        self.st.length += len(nexts)

    def launch(self, rows, nexts) -> None:
        self.st.length += len(nexts)

    def read(self):
        return list(self.toks), list(self.probs)

    def views(self):
        return self._views

    def resume(self, n: int) -> None:
        self.st.length = int(n)


class _StubNgram:
    def __init__(self, cont: list[int] | None = None, weight: float = 50.0, order: int = 4):
        self.cont = cont
        self.weight = weight
        self.order = order
        self.alpha = 1.0
        self.min_order = 3
        self.last_source = "local"
        self.last_support = 1

    def reset(self) -> None:
        pass

    def prime(self, tokens) -> None:
        pass

    def observe(self, tokens) -> None:
        pass

    def candidates(self, context, depth):
        if not self.cont:
            return 0, []
        return self.order, [(list(self.cont[:depth]), self.weight)]


def _hid(n: int) -> torch.Tensor:
    return torch.zeros((n, 4), dtype=torch.float32)


def _run_round(d: MTPTreeDrafter, ctx: list[int], k: int, picks_fn, *, verify_rows: int | None = None,
               pass_rows: bool = True, verify_ms: float = 8.0):
    tree = d.propose_tree(ctx, k)
    assert tree is not None
    tree.check()
    picks = picks_fn(tree)
    path, new = accept_tree(tree, picks)
    d.on_verify(len(tree.tokens) if verify_rows is None else verify_rows, verify_ms)
    toks = [tree.tokens[r] for r in path]
    if pass_rows:
        d.sync(toks, _hid(len(path)), len(ctx) - 1, rows=path)
    else:
        d.sync(toks, _hid(len(path)), len(ctx) - 1)
    d.observe(new)
    return tree, path, new


def _bin_state(cal, kind: str, p: float) -> tuple[float, float]:
    b = cal.cal[kind][min(int(p * 10), 9)]
    return (b[0], b[1])


def test_adaptive_to_fixed_width_and_multilane_transition_does_not_crash_or_misteach():
    """Adaptive anchor-only cut -> fixed-width round (1 -> 2 -> 1 lanes) clears stale cut.last,
    avoids IndexError, preserves old calibration bins, and keeps observe_spec intact."""
    cut = _cut(siblings=False)
    head = _StubHead(depth=4, widths={2: 4})
    eng = _StubEng()
    d = MTPTreeDrafter(eng, head, cut)
    ctx = [1, 2, 3, 4]
    d.sync(ctx, _hid(len(ctx)), 0)

    # Round A (lanes=1, adaptive): low prob forces anchor-only 1-row cut; runner switches lanes=2 before next round
    head.probs = [(0.05, 0.01)] * 4
    d.lanes = 1
    tree_a = d.propose_tree(ctx, 8)
    assert len(tree_a.tokens) == 1 and cut.last is not None and cut.last[2] == 1
    d.lanes = 2
    d.on_plain(24.0)
    d.sync([ctx[-1]], _hid(1), len(ctx) - 1, rows=[0])
    d.observe([5])
    ctx.append(5)

    # Round B (lanes=2 -> fixed_w=4): produces 4-row chain; runner drops back to lanes=1 before Round C drains
    head.probs = [(0.84, 0.05)] * 4
    tree_b, path_b, new_b = _run_round(d, ctx, 8, lambda t: [t.tokens[1], t.tokens[2], t.tokens[3], 999])
    assert len(tree_b.tokens) == 4 and path_b == [0, 1, 2, 3]
    assert cut.last is None and cut.last_scores is None
    ctx.extend(new_b)

    # Round C (lanes=1): drains Round B's deferred observation without touching adaptive cal/prices or raising
    d.lanes = 1
    cal_before = {k: [list(b) for b in v] for k, v in cut.cal.cal.items()}
    v_before = cut.prices.learned()
    d.propose_tree(ctx, 8)
    assert cut.mismatch == 0
    assert cut.cal.cal == cal_before
    assert cut.prices.learned() == v_before
    assert 0 in cut.spec  # observe_spec still recorded lone-lane speculative throughput
    return "adaptive -> fixed_w (1->2->1) cleared cleanly, zero mismatch, zero stale cal"


def test_adaptive_to_read_tree_clears_last_and_avoids_read_q_unbound_tok():
    """read_tree() clears prior cut.last/last_scores and does not trigger UnboundLocalError when read_q() exists."""
    cut = _cut(siblings=False)
    head = _StubHead(
        depth=3,
        read_tree_fn=lambda anchor, mx: DraftTree(tokens=[anchor, 10, 20], parents=[-1, 0, 0], scores=[1.0, 1.0, 1.0]),
        read_q_fn=lambda: [("dummy",)],
    )
    d = MTPTreeDrafter(_StubEng(), head, cut)
    ctx = [1, 2, 3]
    d.sync(ctx, _hid(len(ctx)), 0)
    cut.cut(1, [(8, 9)], [(0.23, 0.05)])
    assert cut.last is not None

    tree, _, new = _run_round(d, ctx, 8, lambda t: [t.tokens[1], 999, 999])
    assert tree.q is None and cut.last is None and cut.last_scores is None
    ctx.extend(new)
    cal_before = _bin_state(cut.cal, "spine", 0.23)
    d.propose_tree(ctx, 8)
    assert cut.mismatch == 0 and _bin_state(cut.cal, "spine", 0.23) == cal_before
    return "read_tree cleared cut.last and skipped read_q safely"


def test_branching_sibling_tree_uses_real_accepted_row_path():
    """On a sibling-first tree [anchor, sib0, spine0, ...], accepting spine0 at row 2 teaches
    a spine hit (not a sibling hit), and accepting sib0 at row 1 teaches a spine miss + sibling hit."""
    # Case 1: target accepts spine0 (row 2) -> spine bin 0.35 gets hit=1, sib bin 0.65 untouched
    cut1 = _cut(siblings=True)
    head1 = _StubHead(depth=3)
    head1.toks = [(10, 20), (11, 21), (12, 22)]
    head1.probs = [(0.35, 0.65), (0.85, 0.01), (0.85, 0.01)]
    d1 = MTPTreeDrafter(_StubEng(), head1, cut1)
    ctx = [1, 2, 3]
    d1.sync(ctx, _hid(len(ctx)), 0)

    def pick_spine0(tree):
        assert tree.tokens[1] == 20 and tree.tokens[2] == 10, tree.tokens
        picks = [999] * len(tree.tokens)
        picks[0] = 10  # accept row 2 (spine0), then reject row 2's children
        return picks

    _, path1, new1 = _run_round(d1, ctx, 16, pick_spine0)
    assert path1 == [0, 2], path1
    ctx.extend(new1)
    d1.propose_tree(ctx, 16)
    assert cut1.mismatch == 0
    assert _bin_state(cut1.cal, "spine", 0.35) == (1.0, 1.0)
    assert _bin_state(cut1.cal, "sib", 0.65) == (0.0, 0.0)
    assert _bin_state(cut1.cal, "spine", 0.85) == (0.0, 1.0)  # depth-1 spine reached and missed

    # Case 2: target accepts sib0 (row 1) -> spine bin 0.35 gets miss (0/1), sib bin 0.65 gets hit (1/1)
    cut2 = _cut(siblings=True)
    head2 = _StubHead(depth=3)
    head2.toks = [(10, 20), (11, 21), (12, 22)]
    head2.probs = [(0.35, 0.65), (0.85, 0.01), (0.85, 0.01)]
    d2 = MTPTreeDrafter(_StubEng(), head2, cut2)
    ctx2 = [1, 2, 3]
    d2.sync(ctx2, _hid(len(ctx2)), 0)

    def pick_sib0(tree):
        picks = [999] * len(tree.tokens)
        picks[0] = 20  # accept row 1 (sib0)
        return picks

    _, path2, new2 = _run_round(d2, ctx2, 16, pick_sib0)
    assert path2 == [0, 1], path2
    ctx2.extend(new2)
    d2.propose_tree(ctx2, 16)
    assert cut2.mismatch == 0
    assert _bin_state(cut2.cal, "spine", 0.35) == (0.0, 1.0)
    assert _bin_state(cut2.cal, "sib", 0.65) == (1.0, 1.0)
    return "sibling tree row [0,2] -> spine hit; row [0,1] -> spine miss + sib hit"


def test_merged_lookup_tree_uses_real_path_and_supports_nohead():
    """Merged tree [anchor, look0, spine0, ...] teaches spine hit on path [0,2] (not lookup hit),
    shared `both` hits both sources, and NoHead lookup-only chains work with empty prob."""
    cut = _cut(siblings=False)
    head = _StubHead(depth=3)
    head.toks = [(10, 20), (11, 21), (12, 22)]
    head.probs = [(0.65, 0.01), (0.84, 0.01), (0.84, 0.01)]
    ng = _StubNgram(cont=[90, 91, 92], weight=50.0)
    d = MTPTreeDrafter(_StubEng(), head, cut, ng)
    ctx = [1, 2, 3]
    d.sync(ctx, _hid(len(ctx)), 0)

    def pick_spine(tree):
        assert tree.tokens[1] == 90 and 10 in tree.tokens, tree.tokens
        picks = [999] * len(tree.tokens)
        picks[0] = 10
        return picks

    tree, path, new = _run_round(d, ctx, 16, pick_spine)
    assert path == [0, tree.tokens.index(10)] and path[1] > 1, path
    ctx.extend(new)
    d.propose_tree(ctx, 16)
    assert cut.mismatch == 0
    assert _bin_state(cut.cal, "spine", 0.65) == (1.0, 1.0)
    assert _bin_state(cut.cal, "look", 50.0 / 51.0) == (0.0, 1.0)

    # NoHead lookup-only chain (prob == [])
    cut_nh = _cut(siblings=False)
    ng_nh = _StubNgram(cont=[70, 71, 72], weight=50.0, order=4)
    d_nh = MTPTreeDrafter(_StubEng(), NoHead(), cut_nh, ng_nh)
    ctx_nh = [1, 2, 3, 4]
    d_nh.sync(ctx_nh, _hid(len(ctx_nh)), 0)
    _, path_nh, new_nh = _run_round(d_nh, ctx_nh, 16, lambda t: [t.tokens[1], 999, 999, 999])
    assert path_nh == [0, 1]
    ctx_nh.extend(new_nh)
    d_nh.propose_tree(ctx_nh, 16)
    assert cut_nh.mismatch == 0
    assert sum(b[1] for b in cut_nh.cal.cal["look"]) >= 2.0
    return "merged spine path [0,>1] and NoHead lookup-only chain verified"


def test_internal_truncation_reordering_external_trim_and_ml_backoff():
    """Internal truncate() skips cut calibration and keeps _ml_note ownership aligned across
    score-reordered merged trees; external verify-width trim also skips cut calibration."""
    # 1) Internal truncation on merged tree where truncate(3) reorders look/spine by score
    cut = _cut(siblings=False)
    head = _StubHead(depth=3)
    head.toks = [(10, 20), (11, 21), (12, 22)]
    # c1=0.55 > lq=(1-0.55)*0.98=0.44 with 1-token lookup [90]: _merged emits [anchor, 90(look), 10(spine), 11, 12],
    # and truncate(3) keeps {0, 1, 2} and reorders by descending score to [anchor, 10(spine), 90(look)]!
    head.probs = [(0.55, 0.01), (0.84, 0.01), (0.84, 0.01)]
    ng = _StubNgram(cont=[90], weight=50.0)
    d = MTPTreeDrafter(_StubEng(), head, cut, ng)
    d.mtp_look_backoff = 4
    ctx = [1, 2, 3]
    d.sync(ctx, _hid(len(ctx)), 0)

    d.lanes = 2  # trigger mtp_look_backoff tracking
    tree = d.propose_tree(ctx, 2)  # max_nodes=3 truncates the merged tree and reorders spine(10) before look(90)
    assert tree.tokens[1:] == [10, 90] and cut.last is None, tree.tokens
    # Verify _ml_note tracks token 90 (look) and NOT token 10 (spine) even after truncation reordering!
    assert d._ml_tree is not None
    ml_toks, _, own = d._ml_tree
    assert all(ml_toks[r] == 90 for r in own), (ml_toks, own)
    # Target accepts spine token 10 -> must count as a lookup MISS (increments _ml_streak), not a hit!
    d.sync([tree.tokens[0], 10], _hid(2), len(ctx) - 1, rows=[0, tree.tokens.index(10)])
    assert d._ml_streak == 1 and d._ml_left == 1
    d.observe([10, 999])
    ctx.extend([10, 999])
    d.lanes = 1
    d.propose_tree(ctx, 8)
    assert cut.mismatch == 0 and sum(b[1] for b in cut.cal.cal["spine"]) == 0.0

    # 2) External server-side trim: emitted 4 rows, on_verify reports 2 rows -> skip cut calibration/pricing
    cut2 = _cut(siblings=False)
    head2 = _StubHead(depth=3)
    head2.probs = [(0.84, 0.01)] * 3
    d2 = MTPTreeDrafter(_StubEng(), head2, cut2)
    ctx2 = [1, 2, 3]
    d2.sync(ctx2, _hid(len(ctx2)), 0)
    tree2, _, new2 = _run_round(d2, ctx2, 8, lambda t: [t.tokens[1], 999, 999, 999], verify_rows=2)
    assert len(tree2.tokens) == 4
    ctx2.extend(new2)
    d2.propose_tree(ctx2, 8)
    assert cut2.mismatch == 0
    assert sum(b[1] for b in cut2.cal.cal["spine"]) == 0.0
    assert cut2.prices.learned()[0] == {}
    return "truncated reordered _ml_note + external verify-width trim verified"


def test_staircut_observe_validation_ordinary_merged_and_quiet_report():
    """Malformed ordinary and merged paths increment mismatch once, clear last, leave all tables
    untouched, never print to stdout, and report() only emits mismatch when nonzero."""
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = buf
        # Ordinary cut (2 rows: [anchor, spine0])
        cut = _cut(siblings=False)
        for bad_path in ([0, 1, 2], [0, 2], [0, -1], [1], [], [0, 0], [0, 1, 1], [True]):
            cut.cut(1, [(10, 20)], [(0.84, 0.05)])
            cal_before = {k: [list(b) for b in v] for k, v in cut.cal.cal.items()}
            v_before = cut.prices.learned()
            d_before = dict(cut.draft)
            m0 = cut.mismatch
            cut.observe(bad_path, 12.0, 1.0)
            assert cut.mismatch == m0 + 1, (bad_path, cut.mismatch)
            assert cut.last is None and cut.last_scores is None
            assert cut.cal.cal == cal_before and cut.prices.learned() == v_before and cut.draft == d_before

        # observe() after drop_last() is a clean no-op (no TypeError, no mismatch increment)
        m_after = cut.mismatch
        cut.observe([0, 1], 12.0, 1.0)
        assert cut.mismatch == m_after

        # Merged cut validation (catches OOB, bad parent jump, duplicate, empty)
        cut_m = _cut(siblings=False)
        for bad_path in ([0, 99], [0, 99, 2, 3], [0, 2, 1], [0, -1], [], [1]):
            cut_m.cut(1, [(10, 20), (11, 21)], [(0.65, 0.01), (0.84, 0.01)], ([90, 91], 0.95))
            cal_before = {k: [list(b) for b in v] for k, v in cut_m.cal.cal.items()}
            v_before = cut_m.prices.learned()
            m0 = cut_m.mismatch
            cut_m.observe(bad_path, 12.0, 1.0)
            assert cut_m.mismatch == m0 + 1, (bad_path, cut_m.mismatch)
            assert cut_m.last is None
            assert cut_m.cal.cal == cal_before and cut_m.prices.learned() == v_before

        # observe_spec with tokens <= 0 does not divide by zero
        cut_m.observe_spec(20.0, 0, 0)
    finally:
        sys.stdout = old_stdout
    assert buf.getvalue() == "", f"unexpected stdout: {buf.getvalue()!r}"

    # report() hides mismatch=0, shows mismatch=N when nonzero, and preserves trailing stale=
    cut_r = _cut(siblings=False)
    head_r = _StubHead(depth=2)
    head_r.stats = {"stale": 3}
    d_r = MTPTreeDrafter(_StubEng(), head_r, cut_r)
    rep0 = d_r.report()
    assert "mismatch=" not in rep0 and rep0.endswith(" stale=3"), rep0
    cut_r.mismatch = 2
    rep1 = d_r.report()
    assert " mismatch=2" in rep1 and rep1.endswith(" stale=3"), rep1
    return "ordinary/merged path validation, no stdout spam, and conditional report() verified"


def test_lifecycle_resets_abandoned_generator_and_identity_mismatch():
    """reset, state_resume, state_restore, warming, and abandoned generators clear transient cut
    metadata while preserving learned tables; external cut.last overwrite increments mismatch."""
    cut = _cut(siblings=False)
    head = _StubHead(depth=3)
    head.probs = [(0.84, 0.05), (0.65, 0.05), (0.45, 0.05)]
    d = MTPTreeDrafter(_StubEng(), head, cut)
    ctx = [1, 2, 3]
    d.sync(ctx, _hid(len(ctx)), 0)

    # Teach 1 valid round so learned state is nonzero (depth 0 hit in 0.84, depth 1 miss in 0.65)
    _, _, new = _run_round(d, ctx, 8, lambda t: [t.tokens[1], 999, 999, 999])
    ctx.extend(new)
    d.propose_tree(ctx, 8)
    assert cut.last is not None and _bin_state(cut.cal, "spine", 0.84) == (1.0, 1.0)
    assert _bin_state(cut.cal, "spine", 0.65) == (0.0, 1.0)

    # reset() clears last/last_scores, keeps cal
    d.reset()
    assert cut.last is None and cut.last_scores is None and _bin_state(cut.cal, "spine", 0.84) == (1.0, 1.0)

    # state_resume() and state_restore() clear last/last_scores
    cut.cut(1, [(10, 20)], [(0.84, 0.05)])
    d.state_resume(4)
    assert cut.last is None and cut.last_scores is None

    snap = d.state_snapshot()
    cut.cut(1, [(10, 20)], [(0.84, 0.05)])
    d.state_restore(snap)
    assert cut.last is None and cut.last_scores is None

    # warming() clears last/last_scores on exit and restores frozen=False
    with d.warming():
        cut.cut(1, [(10, 20)], [(0.84, 0.05)])
    assert cut.last is None and cut.last_scores is None and not cut.frozen

    # Abandoned proposal generator clears prior cut.last immediately before yield
    d.sync(ctx, _hid(len(ctx)), 0)
    d.propose_tree(ctx, 8)
    assert cut.last is not None
    d.sync([ctx[-1]], _hid(1), len(ctx) - 1, rows=[0])
    gen = d.propose_tree_steps(ctx, 8)
    next(gen)
    gen.close()
    assert cut.last is None

    # External cut.last replacement between observe() and next propose_tree() increments mismatch
    d.reset()
    d.sync(ctx, _hid(len(ctx)), 0)
    _, _, new2 = _run_round(d, ctx, 8, lambda t: [t.tokens[1], 999, 999, 999])
    cut.cut(99, [(1, 2)], [(0.23, 0.01)])  # foreign overwrite
    m0 = cut.mismatch
    ctx.extend(new2)
    d.propose_tree(ctx, 8)
    assert cut.mismatch == m0 + 1
    return "lifecycle resets, abandoned generator, and identity mismatch verified"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
