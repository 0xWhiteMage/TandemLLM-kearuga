"""One check tool for every family (ENG-494, R3a; design D46 and section 5): records the pins P2 to P6 and the
speed rows of a family, checks a record's own rules, and compares the record of the tree before with the
record of the tree after.

    python tools/family_check.py record p2|p3|p6 --family F [--source tiny] --out FILE
    python tools/family_check.py record p4|p5|speed --from RUN.json --family F --out FILE
    python tools/family_check.py check FILE
    python tools/family_check.py compare BEFORE AFTER

Pins (D46):
    p2     the launch record (engine/methods/passes/trace.py) of a chunk of 127, 128 and 129 rows, a decode
           step, and blocks of 32 and 33 rows, each on a fresh lane after one unrecorded run of the same case (the
           steady pass, without a shape's first-call setup); with the shared kernels' flags and the attention
           backend context as events and Triton launches as events
    p3     the digests of every row's logits and of the cache state after a prompt (two chunks and a tail where
           the lane holds them), 32 plain steps, drafted rounds of every width (one row kept a round), a tree,
           and two lanes in one pass
    p6     the names, order, dtypes and shapes of the cache state's sections and views
    p4     a served run's greedy texts, plain and drafted, its self-check line and its accepted drafted tokens:
           drafted text equals plain text, the self-check passed, drafted tokens were accepted
    p5     a cross-tree restore: per tier the digest of the continuation after reading the tree before's files
           and of a cold run; they are equal
    speed  speed rows under the benchmarking rules: the live batch limit read from the running server is at
           least the workload's concurrency, the server showed that many requests decoding at once, every limit
           knob is recorded, an N-user total is above the 1-user rate, a row within 1.5x of the recipe author's
           figure; against the tree before, no row more than 2 % under it

`--source tiny` is the family's tiny model (tests/families/<F>.py) on this host; a box's served profiles are
read by the tree's own record of a served run (p4, p5, speed) or by a source a later step adds. Two records
compare only when they are the same pin, family and source; every key on one side must be on the other.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
for _p in (TESTS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.portability import P2_BLOCKS, P2_CHUNKS, P3_STEPS, P3_WIDTHS  # noqa: E402

#: the stop rule on a speed row: more than this far under the tree before's
SPEED_DROP = 0.02
#: the benchmarking rules' plausibility bound against the recipe author's figure for the same shape
AUTHOR_BOUND = 1.5


def _tokens(n: int, seed: int = 0) -> list[int]:
    """n tokens in [4, 60) (the smallest tiny vocabulary is 64; ids below 4 are special in some families)."""
    return [4 + (7 * i + 3 * seed) % 56 for i in range(n)]


def _head(pin: str, family: str, source: str) -> dict:
    import platform
    rev = None
    try:
        rev = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    out = {"pin": pin, "family": family, "source": source, "commit": rev,
           "host": f"{platform.machine()}-{sys.platform}"}
    try:
        import torch
        out["torch"] = torch.__version__
    except ImportError:
        out["torch"] = None
    return out


def driver(family: str, source: str = "tiny", perturb: bool = False):
    """The family's driver (tests/families/base.py `Driver`) from `source`."""
    from families import base
    if source != "tiny":
        raise SystemExit(f"source {source!r}: only the tiny models are a source in this tree")
    for k, v in base.cpu_env(base.FAMILIES[family]).items():
        os.environ.setdefault(k, v)
    return base.family(family).build(perturb=perturb)


# ------------------------------------------------------------------ P2
def _bias_metadata():
    """Let PyTorch create the storage-free attention mask while the recorder is installed.

    A dispatch mode returns a plain tensor during the subclass constructor on some
    versions. Suppress the recorder for that constructor alone. Materializing a mask
    and executing attention must still appear in the trace.
    """
    from contextlib import nullcontext
    from unittest.mock import patch
    try:
        from torch.nn.attention.bias import CausalBias
        from torch.utils._python_dispatch import _pop_mode_temporarily
    except ImportError:
        return nullcontext()
    allocate = CausalBias.__new__

    def create(cls, *args, **kwargs):
        with _pop_mode_temporarily():
            return allocate(cls, *args, **kwargs)

    return patch.object(CausalBias, "__new__", staticmethod(create))


def record_p2(d, chunks=P2_CHUNKS, blocks=P2_BLOCKS) -> dict:
    """Each case on a fresh lane under the recorder; a case the lane cannot hold is recorded as skipped."""
    from engine.methods.passes import trace as T
    cases = {}

    def one(name, fn):
        try:
            # once on a lane of its own first: an engine makes its constants and row buffers at a shape's first call
            # and keeps them, and the record is of the pass a graph captures, not of that first call
            fn(d.lane())
        except (ValueError, RuntimeError, IndexError, AssertionError) as e:
            cases[name] = {"skipped": f"{type(e).__name__}: {str(e)[:200]}"}
            return
        lane = d.lane()
        try:
            with T.Recorder() as rec:
                T.default_flags(rec)
                rec.wrap_triton()
                with _bias_metadata():
                    fn(lane)
        except (ValueError, RuntimeError, IndexError, AssertionError) as e:
            cases[name] = {"skipped": f"{type(e).__name__}: {str(e)[:200]}"}
            return
        cases[name] = {"digest": rec.digest(), "events": rec.events, "launches": len(rec.launches())}
    for n in chunks:
        one(f"chunk.{n}", lambda lane, n=n: d.prefill(lane, _tokens(n)))
    for m in blocks:
        def blk(lane, m=m):
            d.prefill(lane, _tokens(8, 1))
            if m == 1:
                d.decode(lane, 9)
            else:
                d.verify(lane, _tokens(m, 2), list(range(-1, m - 1)))
        one(f"block.{m}", blk)
    return cases


# ------------------------------------------------------------------ P3
def record_p3(d, chunk: int | None = None, cap: int | None = None) -> dict:
    """Digests of every row's logits and of the cache state through the script P3 names. `chunk`, `cap`: the
    lane's prompt chunk and capacity (the driver's own when it has them); without a chunk, a prompt of 24 rows."""
    import torch
    from byte_pins import digest
    chunk = chunk or getattr(d, "chunk", None)
    cap = cap or getattr(d, "cap", None)
    rows = 2 * chunk + chunk // 3 if chunk else 24
    if cap and rows + P3_STEPS + len(P3_WIDTHS) + max(P3_WIDTHS) + 16 > cap:
        rows = 24
    out: dict = {"meta.prompt_rows": rows}
    with torch.no_grad():
        a = d.lane()
        lg = d.prefill(a, _tokens(rows))
        out["prompt"] = digest(lg)
        tok = int(lg.argmax())
        for i in range(P3_STEPS):
            lg = d.decode(a, tok)
            out[f"step.{i}"] = digest(lg)
            tok = int(lg.argmax())
        for w in P3_WIDTHS:
            block = [tok] + _tokens(w - 1, w)
            got = d.verify(a, block, list(range(-1, w - 1)))
            out[f"round.{w}"] = digest(got)
            d.commit(a, [0])
            tok = int(got[0].argmax())
        tree = ([tok, 11, 12, 13, 14, 15, 16], [-1, 0, 1, 1, 0, 4, 4])
        out["tree"] = digest(d.verify(a, *tree))
        d.commit(a, [0, 4, 6])
        out.update({f"state.{k}": digest(v) for k, v in d.state(a).items()})
        b = d.lane()
        out["lane1.prompt"] = digest(d.prefill(b, _tokens(9, 5)))
        items = [(a, [21, 22, 23], [-1, 0, 1]), (b, [31, 32], [-1, 0])]
        joint = d.joint(items)
        for j, (lane, t, p) in enumerate(items):
            out[f"lanes.{j}"] = digest(joint[j] if joint is not None else d.verify(lane, t, p))
            d.commit(lane, [0, 1])
        out["meta.lanes"] = d.joint_kind
        for j, lane in enumerate((a, b)):
            out.update({f"lane{j}.state.{k}": digest(v) for k, v in d.state(lane).items()})
    return out


# ------------------------------------------------------------------ P6
def record_p6(d) -> dict:
    import torch
    with torch.no_grad():
        lane = d.lane()
        d.prefill(lane, _tokens(12))
        st = d.state(lane)
    return {"order": list(st), "layout": {k: {"dtype": str(v.dtype).replace("torch.", ""), "shape": list(v.shape)}
                                          for k, v in st.items()}}


# ------------------------------------------------------------------ the rules of a record
def check(rec: dict) -> list[str]:
    """A record's own rules (P4, P5, speed; the others have none of their own)."""
    pin, c = rec.get("pin"), rec.get("cases", {})
    bad = []
    if pin == "p4":
        for pid, t in sorted(c.get("texts", {}).items()):
            if t.get("plain") != t.get("drafted"):
                bad.append(f"p4 {pid}: the drafted text is not the plain text")
        if "PASS" not in str(c.get("self_check", "")):
            bad.append(f"p4: the self-check did not pass: {c.get('self_check')!r}")
        if not int(c.get("accepted", 0)) > 0:
            bad.append("p4: no drafted token was accepted (speculation may be off)")
    elif pin == "p5":
        for tier, r in sorted(c.get("restores", {}).items()):
            if r.get("restored") != r.get("cold"):
                bad.append(f"p5 {tier}: the restored continuation is not the cold run's")
        if not c.get("restores"):
            bad.append("p5: no restore recorded")
    elif pin == "speed":
        rows = c.get("rows", [])
        one = {r["workload"]: r["tok_s"] for r in rows if r.get("concurrency") == 1}
        for r in rows:
            name = f"speed {r.get('workload')} c{r.get('concurrency')}"
            n = int(r.get("concurrency", 0))
            if r.get("batch_limit_live") is None or int(r["batch_limit_live"]) < n:
                bad.append(f"{name}: the live batch limit {r.get('batch_limit_live')} is under the concurrency {n}")
            if r.get("decoding_at_once") is None or int(r["decoding_at_once"]) < n:
                bad.append(f"{name}: {r.get('decoding_at_once')} requests decoded at once, the workload has {n}")
            if type(r.get("queued")) is not int or r["queued"] != 0:
                bad.append(f"{name}: a queued run cannot establish throughput")
            if not r.get("knobs"):
                bad.append(f"{name}: no limit knob recorded")
            single = one.get(r.get("workload"))
            if n > 1 and single is not None and not float(r["tok_s"]) > float(single):
                bad.append(f"{name}: the {n}-user total {r['tok_s']} is not above the 1-user rate {single}")
            author = r.get("author_tok_s")
            if author:
                ratio = float(r["tok_s"]) / float(author)
                if not 1 / AUTHOR_BOUND <= ratio <= AUTHOR_BOUND:
                    bad.append(f"{name}: {r['tok_s']} is {ratio:.2f}x the author's {author}: a setup error until found")
    return bad


def compare(before: dict, after: dict) -> list[str]:
    """Every difference between two records of one pin, family and source; empty when they agree."""
    bad = []
    for k in ("pin", "family", "source", "host", "torch"):
        if before.get(k) != after.get(k):
            bad.append(f"{k}: {before.get(k)!r} before, {after.get(k)!r} after")
    if bad:
        return bad
    pin = before["pin"]
    cb, ca = before.get("cases", {}), after.get("cases", {})
    if pin == "speed":
        rb = {(r["workload"], r["concurrency"]): r for r in cb.get("rows", [])}
        ra = {(r["workload"], r["concurrency"]): r for r in ca.get("rows", [])}
        for key in sorted(set(rb) | set(ra)):
            if key not in rb or key not in ra:
                bad.append(f"speed {key}: only on the tree {'after' if key in ra else 'before'}")
            elif float(ra[key]["tok_s"]) < float(rb[key]["tok_s"]) * (1 - SPEED_DROP):
                bad.append(f"speed {key}: {ra[key]['tok_s']} after is more than {SPEED_DROP:.0%} under "
                           f"{rb[key]['tok_s']} before")
        return bad + check(after)
    for k in sorted(set(cb) | set(ca)):
        if k not in cb or k not in ca:
            bad.append(f"{pin} {k}: only on the tree {'after' if k in ca else 'before'}")
            continue
        x, y = cb[k], ca[k]
        if pin == "p2" and isinstance(x, dict) and "digest" in x and "digest" in y:
            if x["digest"] != y["digest"]:
                from engine.methods.passes.trace import compare as tcompare
                bad.append(f"p2 {k}: the launches differ: " + "; ".join(tcompare(x["events"], y["events"], 2)))
        elif x != y:
            bad.append(f"{pin} {k}: differs")
    return bad + check(after)


# ------------------------------------------------------------------ the command
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("pin", choices=("p1", "p2", "p3", "p4", "p5", "p6", "speed"))
    r.add_argument("--family", required=True)
    r.add_argument("--source", default="tiny")
    r.add_argument("--from", dest="src", help="p1: the family suite JSON. p4, p5, speed: the served run JSON")
    r.add_argument("--out", required=True)
    r.add_argument("--selection", help="attach a deployment identity for the compatibility matrix")
    c = sub.add_parser("check")
    c.add_argument("file")
    m = sub.add_parser("compare")
    m.add_argument("before")
    m.add_argument("after")
    from tools import portability
    portability.commands(sub)
    a = ap.parse_args(argv)
    if a.cmd in portability.HELP:
        try:
            result = portability.run(a, compare, SPEED_DROP, AUTHOR_BOUND)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        except (ValueError, KeyError, TypeError, OSError, ImportError, RuntimeError, OverflowError) as exc:
            ap.error(str(exc))
        return 0
    if a.cmd == "record":
        rec = _head(a.pin, a.family, a.source)
        package = a.family
        if a.pin in ("p1", "p2", "p3", "p6"):
            from families import base
            if package not in base.FAMILIES:
                from tools.family_inventory import inventory
                packages = {r["name"]: r["package"] for r in inventory(portability.ROOT)["families"]}
                package = packages.get(a.family, a.family)
        if a.pin == "p1":
            if not a.src:
                ap.error("p1 requires --from the family suite record")
            with open(a.src, encoding="utf-8") as file:
                suite = json.load(file)
            row = suite.get("families", {}).get(package, {})
            if (not row.get("digests") or row.get("perturbed") or package in suite.get("failed", {})
                    or not suite.get("host") or not suite.get("torch")):
                ap.error("p1 requires a successful, unperturbed family run with host and torch versions")
            rec.update(source="p1", host=suite["host"], torch=suite["torch"], commit=suite.get("commit"),
                       cases={"digests": row["digests"], "joint": row.get("joint")})
        elif a.pin in ("p4", "p5", "speed"):
            if not a.src:
                raise SystemExit(f"{a.pin}: --from the served run's JSON")
            with open(a.src) as f:
                rec["cases"] = json.load(f)
            rec["source"] = a.source if a.source != "tiny" else "served"
        else:
            if package not in base.FAMILIES:
                ap.error(f"no CPU fixture for {a.family}")
            d = driver(package, a.source)
            rec["cases"] = {"p2": record_p2, "p3": record_p3, "p6": record_p6}[a.pin](d)
        if a.selection:
            with open(a.selection, encoding="utf-8") as file:
                identity = json.load(file)
            if identity.get("family") != a.family or any(not identity.get(k) for k in portability.IDENTITY):
                ap.error("incomplete or mismatched deployment identity")
            rec["selection"] = identity
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        bad = check(rec)
        print(f"{a.pin} {a.family}: recorded to {a.out}" + ("" if not bad else "; its rules fail:\n" + "\n".join(bad)))
        return 1 if bad else 0
    if a.cmd == "check":
        with open(a.file) as f:
            bad = check(json.load(f))
        print("\n".join(bad) or "the record's rules hold")
        return 1 if bad else 0
    with open(a.before) as f:
        before = json.load(f)
    with open(a.after) as f:
        after = json.load(f)
    bad = compare(before, after)
    print("\n".join(bad) or f"{after.get('pin')} {after.get('family')}: equal")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
