"""ENG-494 (R3a): tools/family_check.py, the one check tool, on a tiny model (Hy4-flash's, plain torch on the CPU)
and on served records made up here.

  1  p6: the cache state's names in the family's order with dtypes and shapes; the same twice
  2  p3: every row's logits and the state through the pin's script; the same twice; one ulp on one weight
     moves it; a key on one side only is a difference
  3  p2: each case's launch record on a fresh lane, the same twice; a case the lane cannot hold is recorded
     as skipped, not dropped
  4  p4, p5 and speed: each rule of the record catches its case (drafted text, the self-check, accepted drafts;
     restored against cold; the live batch limit, requests decoding at once, the knobs, N users against one,
     the author's figure); a speed row more than 2 % under the tree before's fails
  5  records of other pins, families or hosts are not compared

Run: python tests/test_family_check.py
"""

from __future__ import annotations

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import family_check as FC  # noqa: E402

_D = {}


def _driver(perturb=False):
    if perturb not in _D:
        _D[perturb] = FC.driver("hy4_flash", perturb=perturb)
    return _D[perturb]


def _rec(pin, cases, family="hy4_flash"):
    return {"pin": pin, "family": family, "source": "tiny", "host": "h", "torch": "t", "cases": cases}


def test_p6_is_the_cache_states_layout():
    a = FC.record_p6(_driver())
    b = FC.record_p6(_driver())
    assert a == b
    names = a["order"]
    win = [n for n in names if n.startswith("s.win.")]
    assert names[:len(win)] == win and names[len(win)] == "s.engram.hist", names
    # ENG-485: the sparse layers' latents and indexer keys are two whole paged views (hy4_flash/serving.py)
    assert names[len(win) + 1:] == ["v.lat", "v.ik"], names
    assert all(a["layout"][n]["dtype"] for n in names)
    return f"{len(names)} names: {names[:3]} ..."


def test_p3_twice_equal_and_one_ulp_moves_it():
    a = FC.record_p3(_driver())
    b = FC.record_p3(_driver())
    assert FC.compare(_rec("p3", a), _rec("p3", b)) == []
    c = FC.record_p3(_driver(perturb=True))
    moved = FC.compare(_rec("p3", a), _rec("p3", c))
    assert moved and all(m.endswith("differs") for m in moved), moved
    short = dict(b)
    del short["tree"]
    assert FC.compare(_rec("p3", a), _rec("p3", short)) == ["p3 tree: only on the tree before"]
    steps = [k for k in a if k.startswith("step.")]
    assert len(steps) == FC.P3_STEPS and a["meta.lanes"] == "lone"
    return f"{len(a)} keys; one ulp moves {len(moved)}"


def test_p2_cases_on_fresh_lanes():
    a = FC.record_p2(_driver(), chunks=(9,), blocks=(1, 3, 33))
    b = FC.record_p2(_driver(), chunks=(9,), blocks=(1, 3, 33))
    assert set(a) == {"chunk.9", "block.1", "block.3", "block.33"}
    assert "skipped" in a["block.33"] and "32" in a["block.33"]["skipped"], a["block.33"]
    for k in ("chunk.9", "block.1", "block.3"):
        assert a[k]["launches"] > 0 and a[k]["digest"] == b[k]["digest"], k
    assert FC.compare(_rec("p2", a), _rec("p2", b)) == []
    other = copy.deepcopy(b)
    other["block.3"]["events"][-1]["name"] = "aten.something_else"
    other["block.3"]["digest"] = "x"
    bad = FC.compare(_rec("p2", a), _rec("p2", other))
    assert len(bad) == 1 and bad[0].startswith("p2 block.3: the launches differ"), bad
    return f"{sum(a[k]['launches'] for k in a if 'launches' in a[k])} launches over 3 cases; block.33 skipped"


def test_p2_records_attention_with_a_causal_bias():
    from torch.nn.attention.bias import CausalBias, causal_lower_right
    original = CausalBias.__new__
    for family in ("lightonocr", "paddleocr_vl"):
        record = FC.record_p2(FC.driver(family), chunks=(8,), blocks=(1,))
        for case in record.values():
            assert "skipped" not in case, case.get("skipped")
            assert any("attention" in str(e) for e in case["events"])
        assert CausalBias.__new__ is original
        assert causal_lower_right(2, 2).seq_len_q == 2


def test_the_served_records_rules():
    p4 = {"texts": {"q1": {"plain": "a b", "drafted": "a b"}}, "self_check": "[selfcheck] PASS", "accepted": 12}
    assert FC.check(_rec("p4", p4)) == []
    for change, want in (({"texts": {"q1": {"plain": "a b", "drafted": "a c"}}}, "drafted text"),
                         ({"self_check": "FAIL: speculation stays off"}, "self-check"),
                         ({"accepted": 0}, "no drafted token")):
        bad = FC.check(_rec("p4", {**p4, **change}))
        assert len(bad) == 1 and want in bad[0], bad
    p5 = {"restores": {"spill": {"restored": "x", "cold": "x"}, "disk": {"restored": "y", "cold": "z"}}}
    assert FC.check(_rec("p5", p5)) == ["p5 disk: the restored continuation is not the cold run's"]
    assert FC.check(_rec("p5", {"restores": {}})) == ["p5: no restore recorded"]
    row = {"workload": "prose", "concurrency": 8, "batch_limit_live": 8, "decoding_at_once": 8, "tok_s": 100.0,
           "queued": 0, "knobs": {"max_batch_size": 8}}
    one = {"workload": "prose", "concurrency": 1, "batch_limit_live": 8, "decoding_at_once": 1, "tok_s": 40.0,
           "queued": 0, "knobs": {"max_batch_size": 8}}
    assert FC.check(_rec("speed", {"rows": [one, row]})) == []
    cases = [({"batch_limit_live": 4}, "live batch limit"), ({"decoding_at_once": 4}, "decoded at once"),
             ({"knobs": {}}, "no limit knob"), ({"tok_s": 39.0}, "not above the 1-user rate"),
             ({"author_tok_s": 200.0}, "the author's")]
    for change, want in cases:
        bad = FC.check(_rec("speed", {"rows": [one, {**row, **change}]}))
        assert any(want in b for b in bad), (change, bad)
    before = _rec("speed", {"rows": [one, row]})
    after = _rec("speed", {"rows": [one, {**row, "tok_s": 97.9}]})
    assert FC.compare(before, after) == ["speed ('prose', 8): 97.9 after is more than 2% under 100.0 before"]
    after["cases"]["rows"][1]["tok_s"] = 98.1
    assert FC.compare(before, after) == []
    return "every rule catches its case"


def test_other_pins_families_or_hosts_are_not_compared():
    a = _rec("p3", {"x": "1"})
    for k, v in (("pin", "p6"), ("family", "lfm2_moe"), ("host", "other")):
        b = dict(a, **{k: v})
        bad = FC.compare(a, b)
        assert len(bad) == 1 and bad[0].startswith(k), bad


def test_the_command_records_and_compares(tmp_path):
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"restores": {"spill": {"restored": "x", "cold": "x"}}}))
    out = tmp_path / "p5.json"
    assert FC.main(["record", "p5", "--family", "hy4_flash", "--from", str(run), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["pin"] == "p5" and rec["source"] == "served" and rec["cases"]["restores"]["spill"]["cold"] == "x"
    assert FC.main(["compare", str(out), str(out)]) == 0
    assert FC.main(["check", str(out)]) == 0


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
