"""A described model built and served (D54, D55): the record a description hands in, and the builder the registry's
`Arch.serve` names through the family's own two-line hook:

    def serve(a, ctx):                    # Arch.serve = "engine.models.<pkg>.describe:serve"
        return build.serve(a, ctx, FAMILY)

    Family(...)                           the family's data: its name, capabilities, manifest, loader, description
    build(family, path, max_len, ...)     the weights, the runtime, slot 0's `Serving`, the load-time self-check at
                                          every width -> (srv, info)
    serve(a, ctx, family)                 the server's builder: tokenizer, `build`, the family's vision tower through
                                          the server's `ctx.vision` (when its record names one), the state store's
                                          entry cap, the lookup drafter when the self-check passed -> the dict `_load`
                                          reads
    lookup_drafter(srv, family, path, corpus, log)
                                          the lookup cut by StairCut over the shared tree drafter, its prices from
                                          ops/prices/<model_id>/<profile>.<device>.json (none: learnt online)
    price_path(family, path, device)      that file's path, for the reader and the builder alike
    prices(family, path, max_len, text, contexts, ...)
                                          the file measured on this device as served (`build`, its self-check
                                          passed, engine/methods/staircut.py `measure_prices` and `price_doc`)
    corpus_text(store, n)                 a corpus store's first n tokens without its document marks (the text
                                          `prices` reads); `python -m engine.methods.serving.build prices` runs both
    weights_bytes(objs)                   the bytes of every tensor `objs` hold, each storage once

Capabilities are declared by the description and checked here against what the runtime derives; a mismatch stops
the start. A family that declares the joint pass (`joint_verify`, D4b) is served by `JointServing` (its lanes' blocks
in one `Runtime.verify_multi`), `joint_plain` with it; the side lane is refused.
"""

from __future__ import annotations

import os
import types
from dataclasses import dataclass, field
from typing import Callable

import torch

from engine.methods.serving import protocol
from engine.models.adapter import Capabilities

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
#: the server's own default `--store-entry-gb` (server/app.py's parser): a family's own cap replaces only it
SERVER_STORE_ENTRY_GB = 1.0
#: what the server reads off the loader's config (the vocabulary, the stream width, the layer count)
CFG_FIELDS = ("vocab_size", "hidden_size", "num_hidden_layers")


@dataclass(frozen=True)
class Family:
    """What a description hands the generic object. Only data and the family's own functions: shared code reads it
    and names no family."""
    label: str                              # log lines, `describe`, error texts
    model_id: str                           # ops/prices/<model_id>/, models/<model_id>/
    caps: Capabilities                      # declared; checked at build
    manifest: Callable                      # () -> Manifest (the function its Arch.manifest names)
    load: Callable                          # (path, device, log) -> (cfg, loaded, timing)
    describe: Callable                      # (cfg, loaded, device, max_len) -> passes.plan.Model
    tokenizer: Callable | None = None       # (path) -> tokenizer; None: AutoTokenizer.from_pretrained
    profile_of: Callable | None = None      # (path) -> the price file's profile; None: <model_id>-<dir>
    prefill_tok_s: float | None = None      # the measured prompt rate; None: the server's prior
    graphs: Callable | None = None          # () -> bool: the family's graph knob (a CPU has none either way)
    store_entry_gb: float | None = None     # the state store's entry cap; None: the server's
    check_prompt: Callable | None = None    # (tok) -> [ids]; None: the chat template's render of one user turn
    lane_graph_bytes: int = 0               # a side slot's graph pools, an estimate until measured
    price_class: Callable | None = None     # (n, cap) -> class; None: from the ops' context classes
    head: Callable | None = None            # (srv) -> (name, draft head); None: no draft head (the lookup alone)
    vision: Callable | None = None          # (path, cfg, device) -> (tower_of, config_of), the server's `ctx.vision`
                                            # hooks (config_of(path) None: no tower); None: text only
    weights_info: dict = field(default_factory=dict)   # format and KV cache words for /health
    cost: Callable | None = None            # (serving) -> CostModel: the family's own prices; None: `Serving.cost`
    prefill_window: int = 1                 # max consecutive chunks per layer-major prompt pass (1 = chunk-at-a-time)


def check_caps(family: Family, rt, arch_side_slots: bool | None = None) -> None:
    """D55: the declared capabilities against what the runtime and the registry say; a mismatch stops the start."""
    c, m, why = family.caps, rt.model, []
    if c.anchor_grid != m.chunk_rows:
        why.append(f"anchor_grid {c.anchor_grid} is not the prompt pass's cut {m.chunk_rows}")
    if c.joint_plain and not c.joint_verify:
        why.append("joint_plain needs joint_verify")
    if c.side_lane:
        why.append("side_lane: the side lane copies another engine's pending commit")
    if c.reread_end and not c.prompt_rows:
        why.append("reread_end needs prompt_rows")
    if arch_side_slots is not None and bool(arch_side_slots) != bool(c.side_slots):
        why.append(f"side_slots {c.side_slots} but the registry's spec says {arch_side_slots}")
    if why:
        raise ValueError(f"{family.label}: its declared capabilities do not hold: " + "; ".join(why))


def _check_prompt(family: Family, tok, vocab: int) -> list:
    if family.check_prompt is not None:
        return [int(t) for t in family.check_prompt(tok)]
    if tok is None:
        return [(7 * i + 3) % vocab for i in range(24)]
    text = tok.apply_chat_template([{"role": "user", "content": "Count from one to twenty in words."}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [int(t) for t in (ids.view(-1).tolist() if torch.is_tensor(ids) else ids)]


def build(family: Family, path: str, max_len: int, tok=None, mark=lambda stage: None, log=print, device=None,
          check: bool = True, kv_pool=None, arch_side_slots: bool | None = None):
    """The family's weights, its description on a runtime, slot 0's serving object and the load-time self-check
    (every chain width from 2 to the widest block, the tree, two lanes, the image). Returns (srv, info)."""
    from engine.methods.passes.runtime import Runtime
    from engine.methods.passes.selfcheck import self_check
    from engine.methods.serving import serving as SV
    from engine.methods.execution import bind
    backend = bind(device)
    device = str(backend.device)
    cfg, loaded, timing = family.load(path, device, log)
    mark("weights")
    missing = [f for f in CFG_FIELDS if not hasattr(cfg, f)]
    if missing:
        raise ValueError(f"{family.label}: the loader's config has no {', '.join(missing)} (the server reads them)")
    model = family.describe(cfg, loaded, device, max_len)
    rt = Runtime(model, backend, max_len)
    if kv_pool is not None:
        kv_pool()                           # the pool before the state that pages through it
    srv = SV.serving_class(family)(rt, max_len, family, cfg)
    srv.loaded = loaded
    check_caps(family, rt, arch_side_slots)
    bad = protocol.check(srv)
    if bad:
        raise ValueError(f"{family.label}: the serving object does not keep the protocol: {bad}")
    mark("engine")
    res = None
    if check:
        gc = None
        if srv.gc is not None:
            from engine.methods.passes.graphs import GraphCache
            gc = GraphCache(srv.graph_set, backend=backend)  # the check's own graphs (keyed by its states), dropped after it
        try:
            res = self_check(rt, _check_prompt(family, tok, model.vocab), graphs=gc, log=log)
        finally:
            if gc is not None:
                gc.drop()
            # the check's joint lanes are nobody's: their slabs go with it (slot 0's lane stays, the server's own)
            rt.release_lanes("joint")
        srv.restart()
    idx = getattr(loaded, "idx", None)
    info = {"pack": path, "load": timing, "device": device, "self_check": res,
            "formats": getattr(idx, "notes", None) if idx is not None else (timing or {}).get("notes"),
            "quant": getattr(idx, "quant", None)}
    return srv, info


def _arch_side_slots(path: str):
    """The registry's `spec.side_slots` for the checkpoint at `path`, or None when its config names no family."""
    try:
        from engine import models
        raw = models.read_checkpoint_config(path)
        return models.architecture(raw).spec.side_slots if raw is not None else None
    except (OSError, ValueError, KeyError):
        return None


def serve(a, ctx, family: Family) -> dict:
    """The family's model for the server (`--model <dir>`). Plain decode; with `--drafter` other than none the
    lookup cut by StairCut, when the load-time self-check passed."""
    from engine.methods.side_slot import open_pool
    from engine.spec import Relax
    ctx.keys(a.model, [a.model])
    if family.tokenizer is not None:
        tok = family.tokenizer(a.model)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    srv, info = build(family, a.model, a.max_len, tok, mark=ctx.mark, log=ctx.log, kv_pool=open_pool(a, ctx),
                      arch_side_slots=_arch_side_slots(a.model))
    if family.vision is not None and getattr(ctx, "vision", None) is not None:
        # the server's own loader (`_load_vision`: --vision, the processor, the embedding cache, the warm-up) over
        # the family's tower; one with its own `context` serves images on slot 0 only, unless it sets
        # `side_images` (server/app.py `_mm_keys`)
        tower_of, config_of = family.vision(a.model, srv.cfg, info["device"])
        ctx.vision(a.model, tower_of, config_of)
        ctx.mark("vision")
    if family.store_entry_gb is not None and getattr(a, "store_entry_gb", None) == SERVER_STORE_ENTRY_GB:
        a.store_entry_gb = float(family.store_entry_gb)
        ctx.log(f"[server] {family.label}: state store entries up to {a.store_entry_gb:g} GiB")
    drafter = None
    if a.drafter != "none":
        if info["self_check"] and info["self_check"]["ok"]:
            drafter = lookup_drafter(srv, family, a.model, a.corpus, ctx.log)
            # the loop hands a round k rows past the anchor: the lookup's copy runs up to what the cut admits
            a.k = max(int(a.k or 0), drafter.cut.max_rows - 1, int(getattr(drafter.head, "max_width", 0)) - 1)
        else:
            ctx.log(f"[server] {family.label} self-check FAILED: speculation off, plain decode only")
    ctx.mark("drafters")
    load_s = (info["load"] or {}).get("total_s") if isinstance(info["load"], dict) else None
    describe = (f"{family.label} {a.model}: load {load_s} s, drafter "
                f"{'lookup + StairCut' if drafter is not None else 'none'}, max_len {a.max_len:,},")
    drafters = None
    if drafter is not None:
        drafters = " + ".join(list(srv.heads) + ["lookup"]) if srv.heads else "lookup (no draft head)"
    winfo = {**family.weights_info, "weights": a.model, "load_s": load_s, "self_check": info["self_check"],
             "drafters": drafters}
    return {"engine": srv, "tok": tok, "drafter": drafter, "path": a.model, "device": info["device"], "cfg": None,
            "w": None, "describe": describe,
            "serving": {"tree": drafter is not None, "sampled_tree": "det", "relax": Relax(1.0, 1),
                        "weights_info": winfo}}


def lookup_drafter(srv, family: Family, path: str, corpus: str | None, log=print):
    """The lookup (the request's own text, `corpus`, the server's suffix store) cut by StairCut, through the shared
    tree drafter, over the family's draft head when it has one, else none (`NoHead`)."""
    from engine.drafters.ngram import NgramDrafter
    from engine.methods.device import device_id
    from engine.methods.mtp_drafter import MTPTreeDrafter, NoHead
    from engine.methods.staircut import PriceModel, StairCut
    from engine.tokfp import fingerprint
    ng = NgramDrafter(corpus_path=corpus or "", tokenizer_sha=fingerprint(path), min_order=3, max_depth=16,
                      min_corpus_order=8)
    prices = PriceModel.load(price_path(family, path, device_id()), log=log)
    name, head = family.head(srv) if family.head is not None else (None, NoHead())
    if name is not None:
        srv.heads[name] = head
    log(f"[server] {family.label} lookup drafter: corpus {(corpus or 'none') if ng.corpus is not None else 'none'}")
    d = MTPTreeDrafter(srv, head, StairCut(prices, siblings=False), ng)
    if hasattr(head, "pre_commit"):
        d.wants_rows = True
        d.hidden_free = True
    return d


def price_path(family: Family, path: str, device: str) -> str:
    """The price file the lookup's cut reads for the checkpoint at `path` on `device` (engine/methods/device.py
    `device_id`): ops/prices/<model_id>/<profile>.<device>.json, the profile the family's (`profile_of`) or
    <model_id>-<the checkpoint folder's name>."""
    prof = family.profile_of(path) if family.profile_of is not None else \
        f"{family.model_id}-{os.path.basename(os.path.normpath(path))}"
    return os.path.join(ROOT, "ops", "prices", family.model_id, f"{prof}.{device}.json")


def corpus_text(store: str, n: int) -> list:
    """The first `n` tokens of a lookup corpus store (tools/build_corpus.py), its document marks (meta.json
    `doc_sep`) left out: a long real text in the store's tokenizer, which `prices` reads its contexts and blocks
    from; fewer when the store holds fewer."""
    import json
    import numpy as np
    with open(os.path.join(store, "meta.json")) as f:
        sep = int(json.load(f).get("doc_sep", 1 << 30))
    toks = np.load(os.path.join(store, "tokens.npy"), mmap_mode="r")
    out, i, step = [], 0, 1 << 20
    while len(out) < n and i < len(toks):
        chunk = np.asarray(toks[i:i + step])
        out += chunk[chunk < sep].tolist()
        i += step
    return out[:n]


def prices(family: Family, path: str, max_len: int, text: list, contexts: list, rows: int | None = None,
           reps: int = 9, skip: int = 2, note: str = "", out: str | None = None, log=print, device=None,
           tok=None) -> tuple:
    """The family's price file for the checkpoint at `path`, measured on this device as it is served: `build` (its
    load-time self-check must pass: a block that fails it is never drafted, so it is never priced), then
    engine/methods/staircut.py `measure_prices` on slot 0's object at `contexts` (rows 1 .. the widest block
    unless `rows`), then `price_doc`. Written to `out`, else to `price_path` (what `lookup_drafter` reads).
    Returns (doc, records, info)."""
    import json
    from engine.methods.device import device_id
    from engine.methods.staircut import measure_prices, price_doc
    srv, info = build(family, path, max_len, tok, log=log, device=device)
    if not (info["self_check"] and info["self_check"]["ok"]):
        raise RuntimeError(f"{family.label}: the load-time self-check did not pass; nothing is priced")
    dev = info["device"]
    sync = srv.fn.backend.sync
    rows = int(rows or srv.fn.model.block_rows)
    recs = measure_prices(srv, text, contexts, rows, reps=reps, skip=skip, sync=sync, log=log)
    doc = price_doc(recs, note)
    dest = out or price_path(family, path, device_id() if str(dev).startswith("cuda") else "cpu")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(dest, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    log(f"[prices] {family.label}: {dest}, classes {[k for k in doc if k.lstrip('-').isdigit()]}")
    return doc, recs, {**info, "out": dest, "rows": rows, "reps": reps, "skip": skip, "max_len": max_len,
                       "block_rows": srv.fn.model.block_rows, "chunk_rows": srv.fn.model.chunk_rows,
                       "graphs": srv.gc is not None}


def main(argv=None) -> int:
    """python -m engine.methods.serving.build prices --family MOD:ATTR --model DIR --max-len N --text STORE
    --at C1,C2,.. [--rows R] [--reps 9] [--skip 2] [--out FILE] [--record FILE] [--note TEXT]

    MOD:ATTR names the family's record (a description's FAMILY); STORE is a lookup corpus store in the model's
    tokenizer (its fingerprint is checked); --record writes the raw measurements, the knobs and the self-check."""
    import argparse
    import importlib
    import json
    ap = argparse.ArgumentParser(prog="python -m engine.methods.serving.build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prices", help="measure and write the family's price file")
    p.add_argument("--family", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--max-len", type=int, required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--at", required=True)
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--reps", type=int, default=9)
    p.add_argument("--skip", type=int, default=2)
    p.add_argument("--out", default=None)
    p.add_argument("--record", default=None)
    p.add_argument("--note", default="")
    a = ap.parse_args(argv)
    mod, _, attr = a.family.partition(":")
    family = getattr(importlib.import_module(mod), attr or "FAMILY")
    from engine.tokfp import check_store, fingerprint
    with open(os.path.join(a.text, "meta.json")) as f:
        check_store(json.load(f), fingerprint(a.model), a.text)
    if family.tokenizer is not None:
        tok = family.tokenizer(a.model)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    contexts = [int(x) for x in a.at.split(",")]
    # what `measure_prices` reads: the last context, its blocks and plain steps (rows up to 64 unless given)
    need = max(contexts) + (a.rows or 64) * (a.reps + 1) + a.reps
    doc, recs, info = prices(family, a.model, a.max_len, corpus_text(a.text, need), contexts, rows=a.rows,
                             reps=a.reps, skip=a.skip, note=a.note, out=a.out, tok=tok)
    if a.record:
        with open(a.record, "w") as f:
            json.dump({"args": vars(a), "out": info["out"], "device": info["device"],
                       "knobs": {k: info[k] for k in ("rows", "reps", "skip", "max_len", "block_rows", "chunk_rows",
                                                      "graphs")},
                       "self_check": info["self_check"], "load": info["load"], "formats": info.get("formats"),
                       "doc": doc, "records": recs},
                      f, indent=1, default=str)
            f.write("\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


#: what the walk never enters: code, not weights
_CODE = (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)


def weights_bytes(objs, skip=(), device_type: str | None = None) -> int:
    """The bytes of every tensor `objs` hold (a tensor, a dict, a list or tuple, an object's attributes: a packed
    weight, a bank, a loader's record), each storage once. `skip`: objects the walk never enters (an owner a head
    points back to). `device_type`: only storages on that device (None: any). A paged tensor (engine/kvpool.py: an
    address range, its pages the pool's) counts nothing."""
    from engine import kvpool as _kvp
    seen_st, seen_obj, total = set(), {id(o) for o in skip}, 0
    stack = [(objs, 0)]
    while stack:
        o, depth = stack.pop()
        if o is None or isinstance(o, (str, bytes, int, float, bool, torch.dtype, torch.device)):
            continue
        if torch.is_tensor(o):
            if _kvp.paged(o) or (device_type is not None and o.device.type != device_type):
                continue
            s = o.untyped_storage()
            k = (s.data_ptr(), o.device.type) if s.data_ptr() else ("id", id(s))
            if k not in seen_st:
                seen_st.add(k)
                total += s.nbytes()
            continue
        if id(o) in seen_obj or depth > 6 or isinstance(o, _CODE):
            continue
        seen_obj.add(id(o))
        if isinstance(o, dict):
            stack += [(v, depth + 1) for v in o.values()]
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack += [(v, depth + 1) for v in o]
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            stack += [(v, depth + 1) for v in vars(o).values()]
    return total
