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
            row = {k: "example" for k in p.CONTEXT}
            row.update({k: 1.0 for k in p.METRICS})
            row.update(knobs=knobs, family=family, tok_s=20*n, queued=0, concurrency=n,
                       decoding_at_once=n, batch_limit_live=4, bit_equal=True)
            rows.append(row)
    return [{"before": deepcopy(rows), "after": deepcopy(rows)} for _ in range(3)]


def test_calibration_rejects_bad_evidence():
    assert len(p.calibrate(_pairs(), fc.SPEED_DROP, fc.AUTHOR_BOUND)) == 4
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
        if pin == "p4":
            cases = dict(texts={"1": dict(plain="x", drafted="x")}, accepted=1, self_check="PASS")
        if pin == "p5":
            cases = dict(restores={"disk": dict(cold="ok", restored="ok")})
        r = dict(pin=pin, family="sample", cases=cases, selection=selection.copy())
        evidence[pin] = {"before": deepcopy(r), "after": r}

    def qualify():
        return p.qualify(selection, evidence, reg, fc.compare)
    assert qualify()["migrated"]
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
