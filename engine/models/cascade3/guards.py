"""Cascade-3 family-scoped runtime, graph, commit, and joint-prefill guards.

Keeps all P0.3, P0.4, P0.6, and P1.4 safety invariants strictly inside `engine/models/cascade3/`
without modifying shared `engine/methods/passes/runtime.py` or `engine/methods/serving/{build,serving}.py`:
  - P0.4: Pre-`self_check` CUDA graph eligibility gating (`ops_graph_safe` -> `last_graph_safe`)
    plus full verification-path disablement (`joint_verify`, `joint_plain`, `JointServing`, graphs,
    `drafter`) whenever `self_check` fails.
  - P0.3 + P0.4 + P1.4: Hardened `Runtime.commit` & `Runtime.commit_multi` bound onto Cascade-3
    runtimes (`st.block is None` guard, logical bounds `0 <= r < min(len(tokens), _logical_block_len)`
    before parent chain check, consumed-block clearing `st.block = None`, ALL-item pre-validation
    before sequential fallback or empty-path consumption, all-group `can_commit_layers_multi`
    preflight without redundant re-validation, post-mutation fallback `RuntimeError` guard, and
    order-independent interleaved commit collapse `7 Mamba + 6 KV -> 1 Mamba + 1 KV`).
  - P0.6: Hardened `_prefill_joint_ok` bound onto slot 0 and every created side slot rejecting
    `T == 1 and start > 0` when `caps.prompt_rows` is False.
  - P1.4 (bonus): Family-local `decode_plain_multi(items)` executing direct-write (`write=True`)
    multi-lane plain decode in one pass (zero separate commit launch) without altering
    transactional `forward_tree_multi` + `commit_tree_multi`.
"""

from __future__ import annotations

import threading
import types
from dataclasses import replace

import torch

from engine.settings import SETTINGS as _S

_GRAPH_SAFE_TLS = threading.local()
_LAST_GRAPH_SAFE_GLOBAL = True


def ops_graph_safe(ops, device) -> bool:
    """True when every op (and nested sub-op) declares itself free of host sync on `device`."""
    seen: set[int] = set()
    stack = list(ops)
    while stack:
        op = stack.pop()
        if op is None or id(op) in seen:
            continue
        seen.add(id(op))
        fn = getattr(op, "graph_safe", None)
        if fn is not None and not fn(device):
            return False
        for attr in ("experts", "route", "combine", "shared", "qkv", "out", "in_proj", "out_proj"):
            sub = getattr(op, attr, None)
            if sub is not None and hasattr(sub, "graph_safe"):
                stack.append(sub)
    return True


def set_last_graph_safe(ok: bool) -> None:
    """Record resolved CUDA graph eligibility from `describe()` before `Serving.__init__` runs."""
    global _LAST_GRAPH_SAFE_GLOBAL
    flag = bool(ok)
    _GRAPH_SAFE_TLS.ok = flag
    _LAST_GRAPH_SAFE_GLOBAL = flag


def last_graph_safe() -> bool:
    """Return the most recent resolved graph eligibility for this thread (or global fallback)."""
    return bool(getattr(_GRAPH_SAFE_TLS, "ok", _LAST_GRAPH_SAFE_GLOBAL))


def _validate_commit_path(st, path: list[int]) -> tuple:
    if st.block is None:
        raise ValueError("no uncommitted block on state")
    tokens, parents, paths, rbkey = st.block
    n_phys = len(tokens)
    n_log = getattr(st, "_logical_block_len", None)
    n_bound = min(n_phys, int(n_log)) if n_log is not None else n_phys
    if any(r < 0 or r >= n_bound for r in path):
        raise ValueError(f"{path} has row index outside logical bounds [0, {n_bound}) (physical {n_phys})")
    if path and (path[0] != 0 or any(parents[b] != a for a, b in zip(path, path[1:]))):
        raise ValueError(f"{path} is not a root path of the last block")
    return tokens, parents, paths, rbkey


def _clear_block(st) -> None:
    st.block = None
    st._logical_block_len = None


def _exec_commit_group(op_cls, ops_list: list, entries: list[tuple]) -> bool:
    """Invoke unchecked multi-commit when preflight already ran and the method wasn't overridden."""
    unchecked = getattr(op_cls, "_commit_layers_multi_unchecked", None)
    default_fn = getattr(op_cls, "_commit_layers_multi_default", None)
    cur_fn = getattr(op_cls.commit_layers_multi, "__func__", None)
    if unchecked is not None and default_fn is not None and cur_fn is default_fn:
        return bool(unchecked(ops_list, entries))
    return bool(op_cls.commit_layers_multi(ops_list, entries))


def install_commit_guards(rt) -> None:
    """Bind hardened `verify`, `verify_multi`, `commit`, and `commit_multi` (P0.3/P0.4/P1.4) onto `rt`."""
    if getattr(rt, "_cascade3_commit_guards", False):
        return
    orig_verify = rt.verify
    orig_verify_multi = rt.verify_multi
    orig_commit = rt.commit

    @torch.no_grad()
    def _verify(self, tokens, parents, st, key=None, trace=None, graphs=None, inputs=None):
        rb = orig_verify(tokens, parents, st, key=key, trace=trace, graphs=graphs, inputs=inputs)
        st._logical_block_len = len(tokens)
        return rb

    @torch.no_grad()
    def _verify_multi(self, items: list, trace=None, keys=None):
        rbs = orig_verify_multi(items, trace=trace, keys=keys)
        for it in items:
            it[2]._logical_block_len = len(it[0])
        return rbs

    @torch.no_grad()
    def _commit(self, st, path: list, trace=None, graphs=None) -> None:
        p = [int(r) for r in path]
        _validate_commit_path(st, p)
        orig_commit(st, p, trace=trace, graphs=graphs)
        _clear_block(st)

    @torch.no_grad()
    def _commit_multi(self, items: list, trace=None, graphs=None) -> None:
        if not items:
            return
        norm_items = []
        for it in items:
            if len(it) == 3:
                st, path, gc = it
            else:
                st, path, gc = it[0], it[1], graphs
            norm_items.append((st, [int(r) for r in path], gc))

        # Validate ALL lanes & distinct states BEFORE either sequential fallback or any state mutation!
        if len({id(st) for st, _, _ in norm_items}) != len(norm_items):
            raise ValueError("commit_multi requires distinct states")
        validated = []
        for st, path, gc in norm_items:
            _, _, _, rbkey = _validate_commit_path(st, path)
            validated.append((st, path, gc, rbkey))

        multi_ops = [op for op in self.committers if hasattr(type(op), "commit_layers_multi")]
        if trace is not None or self.parkers or not multi_ops or len(validated) < 2:
            for st, path, gc, _ in validated:
                self.commit(st, path, trace=trace, graphs=gc)
            return

        other_ops = [op for op in self.committers if not hasattr(type(op), "commit_layers_multi")]
        all_other_moved_only = all(getattr(op, "commit_on_moved_only", False) for op in other_ops)

        batchable = []
        fallback = []
        empty_states = []
        for st, path, gc, rbkey in validated:
            n = len(path)
            if n == 0:
                empty_states.append(st)
                continue
            moved = any(path[j] != j for j in range(n))
            can_batch = (
                (not other_ops or (not moved and all_other_moved_only))
                and n <= 32
                and max(path) < 256
            )
            if can_batch:
                batchable.append((st, self._rb[rbkey], path, gc))
            else:
                fallback.append((st, path, gc))

        for st in empty_states:
            _clear_block(st)

        if len(batchable) >= 2:
            # Collapse interleaved committers whose class declares `commit_multi_order_independent`
            # (each layer touches strictly its own disjoint state tensors -> 1 Mamba + 1 KV launch).
            op_groups = []
            by_indep_cls = {}
            for op in multi_ops:
                cls = type(op)
                if getattr(cls, "commit_multi_order_independent", False):
                    grp = by_indep_cls.get(cls)
                    if grp is None:
                        grp = (cls, [])
                        by_indep_cls[cls] = grp
                        op_groups.append(grp)
                    grp[1].append(op)
                elif op_groups and op_groups[-1][0] is cls:
                    op_groups[-1][1].append(op)
                else:
                    op_groups.append((cls, [op]))

            for i0 in range(0, len(batchable), 8):
                chunk = batchable[i0 : i0 + 8]
                entries = [(st, rb, path) for st, rb, path, _ in chunk]
                # Preflight every op group BEFORE mutating any lane state.
                preflight_ok = True
                for op_cls, ops_list in op_groups:
                    can_fn = getattr(op_cls, "can_commit_layers_multi", None)
                    if can_fn is not None and not can_fn(ops_list, entries):
                        preflight_ok = False
                        break
                if not preflight_ok:
                    for st, _, path, gc in chunk:
                        self.commit(st, path, trace=trace, graphs=gc)
                    continue

                mutated = False
                ok = True
                for op_cls, ops_list in op_groups:
                    if not _exec_commit_group(op_cls, ops_list, entries):
                        if mutated:
                            raise RuntimeError(
                                f"{op_cls.__name__}.commit_layers_multi returned False after earlier "
                                "commit group(s) already mutated state"
                            )
                        ok = False
                        break
                    mutated = True
                if ok:
                    for st, _, path, _ in chunk:
                        st.length += len(path)
                        _clear_block(st)
                else:
                    for st, _, path, gc in chunk:
                        self.commit(st, path, trace=trace, graphs=gc)
        else:
            for st, _, path, gc in batchable:
                fallback.append((st, path, gc))

        for st, path, gc in fallback:
            self.commit(st, path, trace=trace, graphs=gc)

    rt.verify = types.MethodType(_verify, rt)
    rt.verify_multi = types.MethodType(_verify_multi, rt)
    rt.commit = types.MethodType(_commit, rt)
    rt.commit_multi = types.MethodType(_commit_multi, rt)
    rt._cascade3_commit_guards = True


@torch.no_grad()
def _cascade3_forward_tree_multi(items: list) -> list:
    """Wrap `JointServing.forward_tree_multi` to record each lane's true logical width before padding."""
    from engine.methods.serving.serving import JointServing

    orig_lens = [int(block.numel()) if torch.is_tensor(block) else len(block) for _, block, _, _ in items]
    outs = JointServing.forward_tree_multi(items)
    for (s, _, _, _), n_log in zip(items, orig_lens):
        if s.st.block is not None:
            s.st._logical_block_len = n_log
    return outs


@torch.no_grad()
def _cascade3_commit_tree_multi(items: list) -> None:
    """Wrap `JointServing.commit_tree_multi` to reject duplicate lanes BEFORE mutating any state."""
    from engine.methods.serving.serving import JointServing

    if len(items) > 1 and len({id(s.st) for s, _ in items}) != len(items):
        raise ValueError("commit_tree_multi requires distinct lanes/states")
    return JointServing.commit_tree_multi(items)


@torch.no_grad()
def decode_plain_multi(items: list) -> list:
    """Direct-write (`write=True`) multi-lane plain decode `[(serving, token, start)]` in one pass.

    Eliminates the separate `commit_tree_multi` launch for pure plain-decode bursts while keeping
    `forward_tree_multi` + `commit_tree_multi` strictly transactional for speculative verify rounds.
    """
    if not items:
        return []
    if len(items) == 1:
        s, tok, start = items[0]
        st_pos = int(start)
        s._settle_chain()
        s._at(st_pos)
        if st_pos < 0 or st_pos + 1 > int(s.max_len) or st_pos + 1 > int(s.st.cap):
            raise ValueError(
                f"decode_plain_multi: lane at start={st_pos} exceeds window/cap ({s.max_len}/{s.st.cap})"
            )
        t_t = tok if torch.is_tensor(tok) else torch.tensor([int(tok)], dtype=torch.long)
        return [s.forward(t_t, st_pos)]

    order = sorted(range(len(items)), key=lambda idx: id(items[idx][0].st))
    ordered = [items[idx] for idx in order]
    rt = ordered[0][0].fn
    if any(s.fn is not rt for s, _, _ in ordered) or len({id(s.st) for s, _, _ in ordered}) != len(ordered):
        raise ValueError("decode_plain_multi takes lanes of one runtime, each on its own state")

    # Validate ALL lanes BEFORE staging ANY lane so an error leaves zero dangling `st.block`.
    parsed: list[tuple] = []
    for s, tok, start in ordered:
        tok_id = int(tok.view(-1)[0].item()) if torch.is_tensor(tok) else int(tok)
        st_pos = int(start)
        s._settle_chain()
        s._at(st_pos)
        if st_pos < 0 or st_pos + 1 > int(s.max_len) or st_pos + 1 > int(s.st.cap):
            raise ValueError(
                f"decode_plain_multi: lane at start={st_pos} exceeds window/cap ({s.max_len}/{s.st.cap})"
            )
        parsed.append((s, tok_id, st_pos))

    for s, _, st_pos in parsed:
        s._ensure(st_pos + 1)

    parts = []
    for s, tok_id, _ in parsed:
        s.graph_set.used()
        k1 = s._key(1)
        parts.append(rt.stage(s.st, [tok_id], [-1], k1 if k1 is not None else ("plain", id(s.st))))

    if getattr(rt, "_joint_graphs", False) and all(s.gc is not None for s, _, _ in ordered):
        from engine.methods import busy as busy_mod
        from engine.methods.passes import graphs as G
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet

        jgc = getattr(rt, "_joint_gc", None)
        if jgc is None:
            jgc = rt._joint_gc = GraphCache(GraphSet(), warmups=0, max_graphs=64, backend=rt.backend)
        jseen = rt.__dict__.setdefault("_joint_plain_seen", {})
        r0 = 0
        for p in parts:
            p.sl = slice(r0, r0 + p.M)
            r0 += p.M
        plan = rt.plans["row" if r0 == 1 else "block"]
        gk = G.key(plan, parts, True)
        jseen[gk] = jseen.get(gk, 0) + 1
        allow_cap = (gk in jgc.graphs) or (jseen[gk] >= 2)
        if allow_cap:
            if getattr(jgc, "graph_set", None) is not None:
                jgc.graph_set.used()
            if gk in jgc.graphs:
                jgc.graphs[gk] = jgc.graphs.pop(gk)
            rt.rows(parts, write=True, graphs=jgc)
        else:
            rt.rows(parts, write=True, graphs=None)
        busy_mod.busy()
        rt._sync()
    else:
        rt.rows(parts, write=True, graphs=None)
        rt._sync()

    out = [None] * len(items)
    for orig_i, (s, _, _), p in zip(order, ordered, parts):
        rb = p.rb
        s.st.length += 1
        _clear_block(s.st)
        s._hidden = rb["hidden"][:1].view(1, 1, -1)
        if s.heads:
            s._last = rb["hidden"][:1].clone()
        s.stats["decode_steps"] += 1
        out[orig_i] = rb["logits"][:1].view(1, 1, -1)
    return out


def _install_prefill_joint_guard(srv) -> None:
    """Bind hardened `_prefill_joint_ok` (P0.6) rejecting `T == 1, start > 0` when `prompt_rows` is False."""
    if getattr(srv, "_cascade3_prefill_guard", False):
        return
    orig = getattr(srv, "_prefill_joint_ok", None)
    if orig is None:
        return

    def _prefill_joint_ok(self, T: int, start: int) -> bool:
        T_i, start_i = int(T), int(start)
        if T_i == 1 and start_i > 0 and not getattr(self.caps, "prompt_rows", False):
            return False
        return bool(orig(T_i, start_i))

    srv._prefill_joint_ok = types.MethodType(_prefill_joint_ok, srv)
    srv._cascade3_prefill_guard = True


def _is_multi_row_verify_key(k) -> bool:
    """True for `M > 1` block-verify graph keys `(digest, 'block', rows, ...)`; False for M=1 or commit keys."""
    if not isinstance(k, tuple) or len(k) < 3:
        return False
    if k[0] == "commit":
        return False
    return k[1] == "block" and isinstance(k[2], int) and k[2] > 1


def _install_lazy_graph_gate(srv) -> None:
    """Prevent cold-slot capture stalls on one-off StairCut verify widths (`M > 1`).

    - Sets `gc.warmups = 1` (kernels are already JIT-compiled; cuts first-hit capture latency).
    - `M == 1` (`row` / `rows == 1`) and `commit` keys capture on hit 1.
    - `M > 1` verify keys execute eagerly on hit 1 and capture only on hit 2 (`seen[k] >= 2`),
      unless already in `gc.graphs` or running inside explicit boot precapture (`srv._in_precapture`).
    - Registers `seen.clear` with `gc.add_on_drop` so dropped caches reset hit counts.
    """
    gc = getattr(srv, "gc", None)
    if gc is None or getattr(gc, "_cascade3_lazy_gate", False):
        return
    gc.warmups = 1
    seen: dict = {}
    if hasattr(gc, "add_on_drop"):
        gc.add_on_drop(seen.clear)
    orig_run = gc.run

    def _gated_run(self, k, fn, states=()) -> None:
        if k in self.graphs or getattr(srv, "_in_precapture", False) or not _is_multi_row_verify_key(k):
            return orig_run(k, fn, states)
        cnt = seen.get(k, 0) + 1
        seen[k] = cnt
        if cnt < 2:
            fn()
            return
        return orig_run(k, fn, states)

    gc.run = types.MethodType(_gated_run, gc)
    gc._cascade3_lazy_gate = True
    gc._cascade3_lazy_seen = seen


def _install_joint_serving_hooks(srv) -> None:
    """Attach logical-width-tracking `forward_tree_multi`, duplicate-safe `commit_tree_multi`,
    and `decode_plain_multi` on joint serving slots."""
    from engine.methods.serving import serving as SV

    if isinstance(srv, SV.JointServing):
        srv.forward_tree_multi = _cascade3_forward_tree_multi
        srv.commit_tree_multi = _cascade3_commit_tree_multi
        srv.decode_plain_multi = decode_plain_multi


def disable_verification_paths(srv) -> None:
    """Disable every verification-based serving path (`joint_verify`, `joint_plain`, graphs) on failed self-check."""
    from engine.methods.serving import serving as SV

    plain_caps = replace(srv.caps, joint_verify=False, joint_plain=False)
    srv.caps = plain_caps
    srv.family = replace(srv.family, caps=plain_caps, graphs=lambda: False)
    if srv.gc is not None:
        srv.gc.drop()
        srv.gc = None
    rt = srv.fn
    rt._joint_graphs = False
    rt._joint_gc = None
    rt._joint_prefill = False
    rt._short_prompt_graphs = False
    rt._precapture_fn = None
    for attr in ("forward_tree_multi", "commit_tree_multi", "decode_plain_multi"):
        if attr in srv.__dict__:
            del srv.__dict__[attr]
    if isinstance(srv, SV.JointServing):
        srv.__class__ = SV.WindowServing if isinstance(srv, SV._WindowMixin) else SV.Serving


def install_cascade3_runtime_guards(
    srv,
    self_check_res: dict | None = None,
    *,
    lane_plain: bool | None = None,
):
    """Install all Cascade-3 family-scoped guards (`commit`/`commit_multi`, logical bounds, graph
    eligibility, lazy verify-graph gate, failed self-check disablement, `_prefill_joint_ok`,
    `decode_plain_multi`, and side-slot propagation) onto `srv`."""
    rt = srv.fn
    install_commit_guards(rt)

    # Pin this engine instance's resolved graph eligibility onto `srv.family` (thread-safe for future side slots).
    graph_ok = ops_graph_safe(rt.model.ops(), rt.device)
    if not graph_ok and srv.gc is not None:
        srv.gc.drop()
        srv.gc = None
    srv.family = replace(
        srv.family,
        graphs=lambda _ok=graph_ok: _ok and (_S.get("CASCADE3_GRAPHS") != "0"),
    )

    if self_check_res is not None and not self_check_res.get("ok"):
        disable_verification_paths(srv)

    if lane_plain is not None:
        srv.lane_plain = bool(lane_plain)

    _install_lazy_graph_gate(srv)
    _install_prefill_joint_guard(srv)
    _install_joint_serving_hooks(srv)

    if not getattr(srv, "_cascade3_side_slot_wrapped", False):
        orig_side_slot = srv.side_slot

        def _side_slot_cascade3(max_len: int, drafter0=None):
            e2, d2 = orig_side_slot(max_len, drafter0)
            _install_lazy_graph_gate(e2)
            _install_prefill_joint_guard(e2)
            _install_joint_serving_hooks(e2)
            if lane_plain is not None:
                e2.lane_plain = bool(lane_plain)
            return e2, d2

        srv.side_slot = _side_slot_cascade3
        srv._cascade3_side_slot_wrapped = True
    return srv


__all__ = [
    "decode_plain_multi",
    "disable_verification_paths",
    "install_cascade3_runtime_guards",
    "install_commit_guards",
    "last_graph_safe",
    "ops_graph_safe",
    "set_last_graph_safe",
]
