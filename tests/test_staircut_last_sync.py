"""A fixed-width or read_tree round must leave StairCut.last on the block it emitted.

The sequence is a cut, then a round that does not call cut, then observe. On the
unfixed cut, observe indexed the previous block and raised IndexError once the
accepted path was longer than that block.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.methods.mtp_drafter import MTPTreeDrafter  # noqa: E402
from engine.methods.staircut import PriceModel, StairCut  # noqa: E402
from engine.tree import DraftTree  # noqa: E402


def _cut() -> StairCut:
    return StairCut(PriceModel({"0": {"chain": {"1": 24.0, "2": 28.0, "3": 31.0, "4": 35.0}}}, 3.7),
                    siblings=False)


def _drafter(cut: StairCut) -> MTPTreeDrafter:
    head = type("H", (), {"depth": 4})()
    drafter = MTPTreeDrafter(object(), head, cut)
    drafter.cls = 0
    return drafter


def test_a_longer_path_is_counted_and_does_not_raise():
    cut = _cut()
    cut.cut(1, [(8, 9)], [(0.2, 0.05)])
    rows = cut.last[2]
    cut.observe(list(range(rows + 2)), 12.0, 1.0)
    assert cut.mismatch == 1
    return "longer path counted"


def test_propose_then_fixed_width_then_observe():
    cut = _cut()
    cut.cut(1, [(8, 9)], [(0.2, 0.05)])
    prob = [(0.95, 0.02), (0.93, 0.02), (0.91, 0.02)]
    tree = DraftTree(tokens=[1, 2, 3, 4], parents=[-1, 0, 1, 2])
    before = cut.cal.q("spine", 0.95)
    _drafter(cut)._remember_round(tree, prob)
    assert cut.last[0] == [None, ("spine", 0), ("spine", 1), ("spine", 2)]
    assert cut.last[1] is prob and cut.last[2] == 4
    cut.observe([0, 1, 2, 3], 15.0, 1.5)
    assert cut.mismatch == 0
    assert cut.cal.q("spine", 0.95) != before
    return "fixed-width spine observed"


def test_a_tree_without_probabilities_is_not_paired():
    cut = _cut()
    cut.cut(1, [(8, 9)], [(0.2, 0.05)])
    tree = DraftTree(tokens=[1, 2, 3], parents=[-1, 0, 0])
    _drafter(cut)._remember_round(tree, [(0.9, 0.1), (0.8, 0.1)])
    assert cut.last is None and cut.mismatch == 0
    chain = DraftTree(tokens=[1, 2, 3], parents=[-1, 0, 1])
    _drafter(cut)._remember_round(chain, None)
    assert cut.last is None and cut.mismatch == 0
    return "read_tree cleared"


def test_both_rounds_record_the_block_they_emitted():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(root, "engine/methods/mtp_drafter.py"), encoding="utf-8").read()
    assert src.count("self._remember_round(") == 2
    return "both branches"


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            print(f"  {name:<62} ok   {fn() or ''}")
        except AssertionError as e:
            fails += 1
            print(f"  {name:<62} FAIL {e}")
        except Exception as e:
            fails += 1
            print(f"  {name:<62} FAIL {type(e).__name__}: {e}")
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
