"""Deployment identity and strict calibration gates."""

from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import family_check as fc
from tools import portability as p


def _pairs():
    rows = []
    for family in ("a", "b"):
        for n in (1, 2):
            knobs = dict(batch_size=4, max_seqs=4, slots=4, chunk_size=128, cache_size=0, prefix_cache=False)
            row = {k: "example" for k in p.CONTEXT + p.BUILD}
            row.update({k: 1.0 for k in p.METRICS})
            row.update(knobs=knobs, family=family, tok_s=20*n, queued=0, concurrency=n,
                       decoding_at_once=n, batch_limit_live=4, bit_equal=True)
            rows.append(row)
    return [{"pair_id": str(i), "before": deepcopy(rows), "after": deepcopy(rows)} for i in range(3)]


def test_calibration_rejects_bad_evidence():
    assert len(p.calibrate(_pairs(), fc.SPEED_DROP, fc.AUTHOR_BOUND)) == 4
    for field in ("pair_id", "plan", "fingerprint", "entry"):
        pairs = _pairs()
        if field == "pair_id":
            pairs[0][field] = pairs[1][field]
        else:
            pairs[0]["after"][0][field] = "changed"
        try:
            p.calibrate(pairs, fc.SPEED_DROP, fc.AUTHOR_BOUND)
        except ValueError:
            continue
        raise AssertionError(field)
    for changes in (dict(queued=1), dict(decoding_at_once=1), dict(batch_limit_live=1), dict(knobs={}),
                    dict(peak_bytes=float("nan")), dict(bit_equal=False), dict(shape="other"),
                    dict(author_tok_s=2), dict(tok_s=19), dict(tok_s=38)):
        pairs = _pairs()
        for pair in pairs:
            pair["after"][1].update(changes)
        try:
            p.calibrate(pairs, fc.SPEED_DROP, fc.AUTHOR_BOUND)
        except ValueError:
            continue
        raise AssertionError(changes)


def test_migration_needs_all_gates_and_a_current_entry():
    selection = {k: "sample" for k in p.IDENTITY}
    reg = {"entry": "sample", "route": "shared"}
    evidence = dict(selection=selection.copy(), vendor=True, chunk=True, tree=True, multi_lane=True,
                    http=True, device=True)
    for pin in ("p1", "p2", "p3", "p4", "p5", "p6"):
        cases = {"digests": {"layer": "same"}}
        if pin == "p2":
            cases = {f"{kind}.{i}": {"digest": "same", "events": []}
                     for kind, sizes in (("chunk", fc.P2_CHUNKS), ("block", fc.P2_BLOCKS)) for i in sizes}
        if pin == "p3":
            cases = {k: "same" for k in ("prompt", "tree", "lane1.prompt", "lanes.0", "lanes.1")}
            cases.update({f"step.{i}": "same" for i in range(fc.P3_STEPS)})
            cases.update({f"round.{w}": "same" for w in fc.P3_WIDTHS})
        if pin == "p6":
            cases = {"order": ["x"], "layout": {"x": {"dtype": "bf16", "shape": [1]}}}
        if pin == "p4":
            cases = dict(texts={"1": dict(plain="x", drafted="x")}, accepted=1, self_check="PASS")
        if pin == "p5":
            cases = dict(restores={"disk": dict(cold="ok", restored="ok")})
        r = dict(pin=pin, family="sample", cases=cases, selection=selection.copy())
        evidence[pin] = {"before": deepcopy(r), "after": r}

    def qualify():
        return p.qualify(selection, evidence, reg, fc.compare)
    assert qualify()["migrated"]
    for pin, key in (("p2", "block.33"), ("p3", "tree"), ("p3", "lanes.1")):
        pair = deepcopy(evidence[pin])
        for record in evidence[pin].values():
            del record["cases"][key]
        assert not qualify()["migrated"]
        evidence[pin] = pair
    for record in evidence["p2"].values():
        record.update(source="tiny")
    assert not qualify()["migrated"]
    for record in evidence["p2"].values():
        record.pop("source")
    from unittest.mock import patch
    doc = dict(deployments=[dict(selection=selection, evidence=evidence)])
    with patch.object(p, "inventory", return_value={"families": [dict(reg, name="sample")]}):
        with patch.object(p, "fingerprint", return_value="sample"):
            assert p.matrix(doc, fc.compare, fc.SPEED_DROP, fc.AUTHOR_BOUND)["migrated"] == ["sample"]
        with patch.object(p, "fingerprint", return_value="different"):
            assert not p.matrix(doc, fc.compare, fc.SPEED_DROP, fc.AUTHOR_BOUND)["migrated"]
    reg["route"] = "separate"
    assert not qualify()["migrated"]
    reg["route"] = "shared"
    evidence["p5"]["after"]["cases"]["restores"]["disk"]["restored"] = "wrong"
    assert not qualify()["migrated"]
    selection["pack"] = "changed"
    assert qualify()["level"] == "Unknown" and "pack" in qualify()["reasons"][0]


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
