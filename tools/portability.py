"""Offline family qualification, compatibility reports and paired timing comparisons."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import median

from tools.family_inventory import inventory

#: D46's row cases: chunks around the 128-row switches, a decode step, the block's limit and one past it
P2_CHUNKS = (127, 128, 129)
P2_BLOCKS = (1, 32, 33)
#: P3: plain steps, the drafted rounds' widths
P3_STEPS = 32
P3_WIDTHS = (2, 3, 4, 5, 6, 8, 12, 16, 24, 32)

ROOT = Path(__file__).resolve().parents[1]
# A plan digest alone cannot identify the pack or the backend that executed it.
IDENTITY = ("family", "pack", "entry", "plan", "fingerprint", "device", "backend", "dtype", "workload")
CONTEXT = ("device", "driver", "runtime", "backend", "dtype", "family", "pack", "workload",
           "regime", "shape", "concurrency", "knobs")
BUILD = ("entry", "plan", "fingerprint")
LIMITS = ("batch_size", "max_seqs", "slots", "chunk_size", "cache_size", "prefix_cache")
METRICS = ("tok_s", "prefill_tok_s", "per_request_tok_s", "ttft_ms", "itl_ms", "p95_ms", "peak_bytes",
           "cold_load_ms")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _index(rows, bound):
    index = {}
    for row in rows:
        if not isinstance(row, dict) or not all(row.get(k) for k in CONTEXT + BUILD) or not all(
                _positive(row.get(k)) for k in METRICS):
            raise ValueError("incomplete timing or workload identity")
        n, knobs = row["concurrency"], row["knobs"]
        if not isinstance(knobs, dict) or set(LIMITS) - knobs.keys():
            raise ValueError("missing effective limits")
        if (type(knobs["prefix_cache"]) is not bool or any(
                type(knobs[k]) is not int or knobs[k] < (0 if k == "cache_size" else 1)
                for k in LIMITS[:-1])):
            raise ValueError("invalid effective limits")
        if (type(n) is not int or n < 1 or type(row.get("batch_limit_live")) is not int
                or min(row["batch_limit_live"], knobs["slots"], knobs["max_seqs"], knobs["batch_size"]) < n
                or type(row.get("decoding_at_once")) is not int or row["decoding_at_once"] != n
                or type(row.get("queued")) is not int or row["queued"] != 0):
            raise ValueError("unverified concurrency or queued requests")
        if row.get("bit_equal") is not True:
            raise ValueError("missing bit equality proof")
        author = row.get("author_tok_s")
        if author is not None and (not _positive(author) or not 1/bound <= row["tok_s"]/author <= bound):
            raise ValueError("verify the matched recipe before calibration")
        key = _digest({k: row[k] for k in CONTEXT})
        if key in index:
            raise ValueError("duplicate workload in one run")
        index[key] = row
    if not index:
        raise ValueError("empty calibration run")
    for row in rows:
        if row["concurrency"] > 1:
            one = _digest({k: 1 if k == "concurrency" else row[k] for k in CONTEXT})
            if one not in index or index[one]["tok_s"] >= row["tok_s"]:
                raise ValueError("missing single-user run or implausible scaling")
    return index


def calibrate(pairs, drop, bound):
    """Match complete runs and report medians. A change to a knob starts a new comparison."""
    if len(pairs) < 3:
        raise ValueError("calibration needs at least three matched runs")
    runs = []
    ids = set()
    for pair in pairs:
        sample = pair.get("pair_id")
        if not isinstance(sample, str) or not sample or sample in ids:
            raise ValueError("each pair needs a distinct pair_id")
        ids.add(sample)
        before, after = (_index(pair[side], bound) for side in ("before", "after"))
        if before.keys() != after.keys() or (runs and before.keys() != runs[0][0].keys()):
            raise ValueError("mismatched workloads, device or limits")
        for key in before:
            for i, index in enumerate((before, after)):
                if runs and any(index[key][k] != runs[0][i][key][k] for k in BUILD):
                    raise ValueError("different builds in one calibration arm")
            for field in ("batch_limit_live", "author_tok_s"):
                if (before[key].get(field) != after[key].get(field) or
                        (runs and before[key].get(field) != runs[0][0][key].get(field))):
                    raise ValueError(f"{field} changed between arms")
        runs.append((before, after))
    base = runs[0][0]
    if len({r["family"] for r in base.values()}) < 2:
        raise ValueError("a shared optimization needs two families")
    report = []
    for key in sorted(base):
        stats = [{m: median(run[i][key][m] for run in runs) for m in METRICS} for i in (0, 1)]
        for m in ("tok_s", "prefill_tok_s", "per_request_tok_s"):
            if stats[1][m] < stats[0][m] * (1-drop):
                raise ValueError(f"{base[key]['family']} {m} regression exceeds {drop:.0%}")
        builds = [{k: arm[key][k] for k in BUILD} for arm in runs[0]]
        report.append(dict(id=_digest([key, builds]), context={k: base[key][k] for k in CONTEXT},
                           baseline=builds[0], candidate=builds[1], pair_ids=sorted(ids),
                           batch_limit_live=base[key]["batch_limit_live"],
                           author_tok_s=base[key].get("author_tok_s"),
                           before=stats[0], after=stats[1], runs=len(runs)))
    return report


def qualify(selection, proof, registration, compare):
    """Evaluate one deployment. Missing evidence is a reason to keep the previous route."""
    if any(not selection.get(k) for k in IDENTITY):
        raise ValueError("incomplete deployment identity")
    why = []
    if not registration or registration["entry"] != selection["entry"]:
        why.append("registered entry changed")
    if not proof:
        return dict(selection=selection, level="Unknown", migrated=False, reasons=why + ["no evidence"])
    stale = [k for k in IDENTITY if selection[k] != proof.get("selection", {}).get(k)]
    if stale:
        return dict(selection=selection, level="Unknown", migrated=False,
                    reasons=why + ["stale " + ", ".join(stale)])
    if proof.get("unsupported") and not why:
        return dict(selection=selection, level="Unsupported", migrated=False, reasons=[proof["unsupported"]])
    for gate in ("vendor", "chunk", "tree", "multi_lane", "http", "device"):
        if proof.get(gate) is not True:
            why.append(f"missing or failed {gate}")
    for pin in ("p1", "p2", "p3", "p4", "p5", "p6"):
        pair = proof.get(pin) or {}
        left, right = pair.get("before"), pair.get("after")
        if not all(isinstance(r, dict) and r.get("pin") == pin and r.get("cases")
                   and r.get("family") == selection["family"] for r in (left, right)):
            why.append("missing " + pin)
            continue
        cases = right["cases"]
        if not isinstance(cases, dict) or not isinstance(left["cases"], dict):
            why.append("invalid " + pin)
            continue
        if pin == "p1" and not cases.get("digests"):
            why.append("missing family digests")
        if pin in ("p2", "p3", "p6") and right.get("source") == "tiny" and proof.get("reference") is not True:
            why.append(pin + " only covers a CPU fixture")
        if pin == "p2" and not ({f"chunk.{n}" for n in P2_CHUNKS} |
                                {f"block.{n}" for n in P2_BLOCKS}) <= cases.keys():
            why.append("missing launch shapes")
        if pin == "p2" and any(not isinstance(c, dict) or c.get("skipped") or not c.get("digest")
                               for c in cases.values()):
            why.append("incomplete launch evidence")
        if pin == "p3":
            required = {"prompt", "tree", "lanes.0", "lanes.1", "lane1.prompt"}
            required.update(f"step.{i}" for i in range(P3_STEPS))
            required.update(f"round.{i}" for i in P3_WIDTHS)
            if not all(cases.get(k) for k in required):
                why.append("incomplete prompt, decode, tree or lane evidence")
        if pin == "p6" and (not cases.get("layout") or set(cases["layout"]) != set(cases.get("order", []))):
            why.append("missing or inconsistent state layout")
        if pin == "p4" and not right["cases"].get("texts"):
            why.append("missing served text")
        if pin == "p4" and any(not isinstance(v.get("plain"), str) or not v["plain"]
                               for v in right["cases"].get("texts", {}).values()):
            why.append("empty served text")
        if pin == "p5" and any(not r.get("cold") for r in right["cases"].get("restores", {}).values()):
            why.append("missing cold restore evidence")
        if right.get("selection") != selection:
            why.append("stale " + pin)
        why.extend(compare(left, right))
    level = "Experimental" if why else "Supported"
    if proof.get("reference") is True and not why:
        level = "Reference"
    return dict(selection=selection, level=level,
                migrated=not why and level == "Supported" and registration["route"] == "shared",
                reasons=why, evidence=_digest(proof))


def fingerprint(family):
    """Use the same transitive source digest as the engine, with no request-specific extras."""
    from engine.models import REGISTRY
    from engine.methods import manifest
    return manifest.fingerprint(str(ROOT), REGISTRY[family].manifest_of(), {})


def matrix(doc, compare, drop, bound):
    families = {r["name"]: r for r in inventory(ROOT)["families"]}
    rows = []
    gains = calibrate(doc["calibration"], drop, bound) if doc.get("calibration") else []
    observed = {}
    for case in doc["deployments"]:
        sel = case["selection"]
        row = qualify(sel, case.get("evidence"), families.get(sel["family"]), compare)
        if row["level"] in ("Supported", "Reference"):
            family = sel["family"]
            if family not in observed:
                try:
                    observed[family] = fingerprint(family)
                except (ImportError, KeyError, OSError, RuntimeError):
                    observed[family] = None
            if observed[family] != sel["fingerprint"]:
                row.update(level="Unknown", migrated=False)
                row["reasons"].append("source fingerprint changed or unavailable")
        if row["level"] == "Supported":
            for g in gains:
                if (all(sel[k] == g["context"][k] for k in ("device", "backend", "family", "pack", "dtype", "workload"))
                        and all(sel[k] == g["candidate"][k] for k in BUILD)
                        and g["id"] == case.get("calibration_id") and g["after"]["tok_s"] > g["before"]["tok_s"]):
                    row.update(level="Optimized", calibration_id=g["id"])
        rows.append(row)
    return dict(deployments=rows, migrated=sorted({r["selection"]["family"] for r in rows if r["migrated"]}))


def commands(sub):
    sub.add_parser("inspect", help=HELP["inspect"])
    stamp = sub.add_parser("identity", help=HELP["identity"])
    stamp.add_argument("family")
    for name in ("scaffold", "explain", "validate", "matrix", "calibrate"):
        parser = sub.add_parser(name, help=HELP[name])
        parser.add_argument("file", type=Path)
        if name in ("explain", "validate"):
            parser.add_argument("--device", default="cpu")
        if name == "explain":
            parser.add_argument("--recurrent", action="store_true")


HELP = {"identity": "resolve the registered serve entry and current source fingerprint",
        "inspect": "show registered serving paths and model dependency sites",
        "scaffold": "generate bounded synthetic shapes from a config",
        "explain": "show bound steps, layouts and plan digests for a fixture",
        "validate": "run dense and recurrent conformance on the requested device",
        "matrix": "qualify deployments against the current registered entries",
        "calibrate": "validate paired timing runs and compare their medians"}


def run(args, compare, drop, bound):
    from tools import device_check
    if args.cmd == "inspect":
        return inventory(ROOT)
    if args.cmd == "identity":
        registrations = {r["name"]: r for r in inventory(ROOT)["families"]}
        if args.family not in registrations:
            raise ValueError(f"unknown family {args.family}")
        return dict(family=args.family, entry=registrations[args.family]["entry"],
                    fingerprint=fingerprint(args.family))
    data = json.loads(args.file.read_text(encoding="utf-8"))
    if args.cmd == "scaffold":
        return device_check.scaffold(data)
    if args.cmd == "matrix":
        return matrix(data, compare, drop, bound)
    if args.cmd == "calibrate":
        return calibrate(data, drop, bound)
    if args.cmd == "validate":
        return device_check.conformance(data, args.device)
    rt = device_check.runtime(data, device_check.select(args.device), args.recurrent)
    scratch = [dict(name=name, shape=shape, dtype=str(dtype))
               for name, shape, dtype in rt.model.scratch(rt.max_len)]
    return {"runtime": rt.backend.topology(), "tensors": data["tensors"], "scratch": scratch,
            "layout": "contiguous", "dtype": str(rt.model.dtype),
            "reason": "Eager reference selected for the conformance fixture.",
            "plans": {k: dict(rt.plan(k).describe(), digest=rt.plan(k).digest()) for k in ("row", "block", "chunk")}}
