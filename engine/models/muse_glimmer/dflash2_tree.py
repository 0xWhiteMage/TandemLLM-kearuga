"""Calibrated DFS pre-order DFlash-2 verified tree specs and GPU/CPU multi-sibling walker for Muse Glimmer 1.5.

Every tree spec is strictly validated at import time for:
  - `1 <= E <= 16` (`dflash2_tree_walk_cuda` hard cap)
  - `1 <= S <= 15` (`BLK = 16` physical assistant block slots)
  - Exact slot-depth alignment (`edge_slot[e] == depth(edge_par[e])`)
  - Strict DFS pre-order (`DraftTree.check()` passes with contiguous subtrees)

Supports all three lossless verification modes in 1 warp-level CUDA launch (`dflash2_tree_walk_cuda`)
plus an exact pure-PyTorch CPU/fallback implementation:
  1. Greedy multi-sibling walk (`inv_t <= 0`): distinct top candidates per parent, 100% lossless.
  2. Unseeded q-aware multi-sibling rejection sampling (`inv_t > 0`, `noise_keys is None`): exact
     renormalized conditional `q` over remaining unused siblings matching `engine/sample.py`.
  3. Seeded coupled Philox Gumbel-max (`inv_t > 0`, `noise_keys is not None`): exact `Sampler.coupled`.
"""

from __future__ import annotations

from typing import Sequence

import torch

from engine.settings import SETTINGS as _S
from engine.tree import DraftTree


def _branch(parent: int, next_node: int, length: int, depth: int = 0) -> list[tuple[int, int]]:
    """Build a contiguous DFS branch of `length` edges hanging off `parent` at `depth`."""
    edges = [(int(parent), int(depth))]
    for step in range(1, int(length)):
        edges.append((int(next_node) + step - 1, int(depth) + step))
    return edges


def _dfs_spec(edges: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Validate and freeze a `(parent_node, draft_slot)` edge list in strict DFS pre-order."""
    spec = tuple((int(p), int(s)) for p, s in edges)
    E = len(spec)
    if not 1 <= E <= 16:
        raise ValueError(f"Tree edge count E={E} outside [1, 16]")
    depths = [0]
    parents = [-1]
    for e, (p, s) in enumerate(spec):
        if not 0 <= p <= e:
            raise ValueError(f"Edge {e}: parent {p} breaks topological order [0, {e}]")
        if s != depths[p]:
            raise ValueError(f"Edge {e}: slot {s} != depth(parent {p})={depths[p]}")
        if not 0 <= s <= 14:
            raise ValueError(f"Edge {e}: slot {s} outside [0, 14]")
        depths.append(depths[p] + 1)
        parents.append(p)
    # Enforce strict DFS pre-order (contiguous subtrees) using DraftTree.check().
    DraftTree(tokens=list(range(E + 1)), parents=parents).check()
    return spec


def _chain(n_edges: int) -> tuple[tuple[int, int], ...]:
    return _dfs_spec([(i, i) for i in range(n_edges)])


# Validated strict-DFS tree topologies for Muse Glimmer 1.5 (BLK = 16, E <= 15 for <= 16 verify rows).
MUSE_TREE_SPECS: dict[str, tuple[tuple[int, int], ...]] = {
    # 16-row verify blocks (E = 15, C1..C4)
    "chain16": _chain(15),
    "tree16_12_3": _dfs_spec(
        [(i, i) for i in range(12)]
        + [(0, 0), (13, 1), (14, 2)]
    ),
    "tree16_11_4": _dfs_spec(
        [(i, i) for i in range(11)]
        + _branch(0, 12, 4)
    ),
    "tree16_11_3_1": _dfs_spec(
        [(i, i) for i in range(11)]
        + _branch(0, 12, 3)
        + [(0, 0)]
    ),
    "tree16_10_4_1": _dfs_spec(
        [(i, i) for i in range(10)]
        + [(0, 0), (11, 1), (12, 2), (13, 3)]
        + [(0, 0)]
    ),
    "tree16_10_3_2": _dfs_spec(
        [(i, i) for i in range(10)]
        + [(0, 0), (11, 1), (12, 2)]
        + [(0, 0), (14, 1)]
    ),
    "tree16_10_3_1_d1": _dfs_spec(
        [(i, i) for i in range(10)]
        + [(1, 1)]
        + _branch(0, 12, 3)
        + [(0, 0)]
    ),
    "tree16_9_4_2": _dfs_spec(
        [(i, i) for i in range(9)]
        + [(0, 0), (10, 1), (11, 2), (12, 3)]
        + [(0, 0), (14, 1)]
    ),
    "tree16_9_3_2_1": _dfs_spec(
        [(i, i) for i in range(9)]
        + [(0, 0), (10, 1), (11, 2)]
        + [(0, 0), (13, 1)]
        + [(0, 0)]
    ),
    "tree16_9_3_1_d12": _dfs_spec(
        [(i, i) for i in range(9)]
        + [(1, 1), (10, 2)]
        + _branch(0, 12, 3)
        + [(0, 0)]
    ),
    "tree16_8_4_2_1": _dfs_spec(
        [(i, i) for i in range(8)]
        + [(0, 0), (9, 1), (10, 2), (11, 3)]
        + [(0, 0), (13, 1)]
        + [(0, 0)]
    ),
    "tree16_8_3_2_d12": _dfs_spec(
        [(i, i) for i in range(8)]
        + [(1, 1), (9, 2)]
        + [(0, 0), (11, 1), (12, 2)]
        + [(0, 0), (14, 1)]
    ),
    "tree16_7_3_2_d1_d2": _dfs_spec(
        [(i, i) for i in range(7)]
        + [(2, 2)]
        + [(1, 1), (9, 2)]
        + [(0, 0), (11, 1), (12, 2)]
        + [(0, 0), (14, 1)]
    ),
    # 12-row verify blocks (E = 11, C5)
    "chain12": _chain(11),
    "tree12_9_2": _dfs_spec([(i, i) for i in range(9)] + [(0, 0), (10, 1)]),
    "tree12_8_3": _dfs_spec([(i, i) for i in range(8)] + [(0, 0), (9, 1), (10, 2)]),
    "tree12_7_3_1": _dfs_spec([(i, i) for i in range(7)] + [(0, 0), (8, 1), (9, 2)] + [(0, 0)]),
    # 10-row verify blocks (E = 9, C6)
    "chain10": _chain(9),
    "tree10_7_2": _dfs_spec([(i, i) for i in range(7)] + [(0, 0), (8, 1)]),
    "tree10_6_2_1": _dfs_spec([(i, i) for i in range(6)] + [(0, 0), (7, 1)] + [(0, 0)]),
    # 9-row verify blocks (E = 8, C7)
    "chain9": _chain(8),
    "tree9_6_2": _dfs_spec([(i, i) for i in range(6)] + [(0, 0), (7, 1)]),
    # 8-row verify blocks (E = 7, C8)
    "chain8": _chain(7),
    "tree8_6_1": _dfs_spec([(i, i) for i in range(6)] + [(0, 0)]),
    "tree8_5_2": _dfs_spec([(i, i) for i in range(5)] + [(0, 0), (6, 1)]),
    "tree8_5_1_d1": _dfs_spec([(i, i) for i in range(5)] + [(1, 1)] + [(0, 0)]),
    "tree8_4_2_1": _dfs_spec([(i, i) for i in range(4)] + [(0, 0), (5, 1)] + [(0, 0)]),
}

# Empirically tuned default concurrency schedule on DGX Spark GB10 (verified across EXL3-SC & NVFP4, greedy & sampled).
DEFAULT_TREE_BY_CONCURRENCY: dict[int, str] = {
    1: "tree16_12_3",
    2: "tree16_8_3_2_d12",
    3: "tree16_8_3_2_d12",
    4: "tree16_8_3_2_d12",
    5: "tree12_9_2",
    6: "tree10_7_2",
    7: "tree9_6_2",
    8: "tree8_6_1",
}

_TREE_DEV_CACHE: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, list[int], list[int], int]] = {}


def tree_spec_for_lanes(lanes: int) -> str:
    """Resolve tree topology name for `lanes` concurrent requests (`QWEN38_MUSE_DFLASH_TREE` override)."""
    raw = (_S.get("MUSE_DFLASH_TREE") or "auto").strip()
    b = max(1, int(lanes))
    if raw and raw not in ("auto", "1"):
        if raw == "0" or raw == "chain":
            return {1: "chain16", 2: "chain16", 3: "chain16", 4: "chain16",
                    5: "chain12", 6: "chain10", 7: "chain9", 8: "chain8"}.get(b, "chain8")
        if raw in MUSE_TREE_SPECS:
            return raw
        if ":" in raw:
            pairs: list[tuple[int, str]] = []
            for item in raw.split(","):
                if ":" in item:
                    k_s, v_s = item.split(":", 1)
                    v_s = v_s.strip()
                    if v_s in MUSE_TREE_SPECS:
                        pairs.append((int(k_s.strip()), v_s))
            if pairs:
                pairs.sort()
                for thr, name in pairs:
                    if b <= thr:
                        return name
                return pairs[-1][1]
    return DEFAULT_TREE_BY_CONCURRENCY.get(b, "chain8")


def tree_spec_info(name: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int], int]:
    """Return cached `(edge_par_d, edge_slot_d, parents_list, slots_list, required_slots)` for `name`."""
    key = (name, str(device))
    got = _TREE_DEV_CACHE.get(key)
    if got is None:
        edges = MUSE_TREE_SPECS[name]
        pars = [int(p) for p, _ in edges]
        slots = [int(s) for _, s in edges]
        req_slots = max(slots) + 1
        got = (
            torch.tensor(pars, dtype=torch.int32, device=device),
            torch.tensor(slots, dtype=torch.int32, device=device),
            pars,
            slots,
            req_slots,
        )
        _TREE_DEV_CACHE[key] = got
    return got


def tree_width_for_lanes(lanes: int) -> int:
    """Total verify rows (`anchor + E` draft nodes) for `lanes` concurrent requests."""
    return len(MUSE_TREE_SPECS[tree_spec_for_lanes(lanes)]) + 1


def tree_slots_for_lanes(lanes: int) -> int:
    """Number of assistant `lm_head` slots `S` needed to materialize the active tree spec."""
    edges = MUSE_TREE_SPECS[tree_spec_for_lanes(lanes)]
    return max(s for _, s in edges) + 1


def _walk_tree_cpu_ref(
    cand_ids: torch.Tensor,
    scores: torch.Tensor,
    parents: list[int],
    slots: list[int],
    *,
    inv_ts: list[float],
    uniforms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference matching `dflash2_tree_walk_cuda` (greedy & unseeded q-aware)."""
    B, _S, K = cand_ids.shape
    E = len(parents)
    dev = cand_ids.device
    out_tok = torch.empty((B, E), dtype=torch.long, device=dev)
    out_q = torch.zeros((B, E, K), dtype=torch.float32, device=dev)
    out_vq = torch.zeros((B, E), dtype=torch.uint8, device=dev)

    for b in range(B):
        inv_t = float(inv_ts[b])
        used_mask = [0] * (E + 1)
        node_cand = [0] * (E + 1)
        for e in range(E):
            pnode = parents[e]
            s = slots[e]
            prev = 0 if s == 0 else node_cand[pnode]
            used = used_mask[pnode]
            avail = torch.tensor([((used >> k) & 1) == 0 for k in range(K)], dtype=torch.bool, device=dev)
            raw = scores[b, s, prev].float()
            if inv_t > 0.0:
                sc_t = torch.where(avail, raw * inv_t, torch.full_like(raw, -1e38))
                t_max = sc_t.max()
                q_e = torch.where(avail, torch.exp(sc_t - t_max), torch.zeros_like(sc_t))
                q_sum = float(q_e.sum().item())
                if q_sum > 1e-12:
                    q_s = q_e / q_sum
                    out_q[b, e] = q_s
                    cdf = torch.cumsum(q_s, dim=-1)
                    us = float(uniforms[b, e].item()) if uniforms is not None else 0.0
                    gt = torch.nonzero(avail & (cdf > us), as_tuple=False)
                    if gt.numel() > 0:
                        pick = int(gt[0].item())
                    else:
                        av_idx = torch.nonzero(avail, as_tuple=False)
                        pick = int(av_idx[-1].item()) if av_idx.numel() > 0 else 0
                    out_vq[b, e] = 1
                else:
                    av_idx = torch.nonzero(avail, as_tuple=False)
                    pick = int(av_idx[0].item()) if av_idx.numel() > 0 else 0
                    out_vq[b, e] = 0
            else:
                r_av = torch.where(avail, raw, torch.full_like(raw, -1e38))
                pick = int(r_av.argmax().item())
                out_vq[b, e] = 0
            used_mask[pnode] = used | (1 << pick)
            node_cand[e + 1] = pick
            out_tok[b, e] = cand_ids[b, s, pick]
    return out_tok, out_q, out_vq


@torch.inference_mode()
def walk_tree_batch(
    cand_ids: torch.Tensor,
    scores: torch.Tensor,
    spec_name: str,
    *,
    inv_ts: list[float],
    uniforms: torch.Tensor | None = None,
    noise_keys: list[list[int] | None] | None = None,
    s_policy: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Run lossless DFlash-2 tree walk for `B` lanes (`cand_ids: [B, S, 16]`, `scores: [B, S, 16, 16]`).

    Returns `(out_tok [B, E], out_q [B, E, 16], out_vq [B, E], parents [E], slots [E])`.
    """
    dev = cand_ids.device
    B, S, K = cand_ids.shape
    ep_d, es_d, pars, slots, req_s = tree_spec_info(spec_name, dev)
    if S < req_s:
        raise ValueError(f"Tree spec {spec_name!r} needs {req_s} slots, got S={S}")
    E = len(pars)

    use_cuda_walk = False
    if cand_ids.is_cuda and K == 16:
        try:
            from tools.k_sm121_mma import dflash2_tree_walk_cuda, is_sm12x_cuda
            use_cuda_walk = is_sm12x_cuda(dev)
        except Exception:  # noqa: BLE001
            use_cuda_walk = False

    if use_cuda_walk:
        from tools.k_sm121_mma import dflash2_tree_walk_cuda
        out_tok = torch.empty((B, E), dtype=torch.long, device=dev)
        out_q = torch.empty((B, E, 16), dtype=torch.float32, device=dev)
        out_vq = torch.empty((B, E), dtype=torch.uint8, device=dev)
        u_t = torch.zeros((B, E), dtype=torch.float32, device=dev) if uniforms is None else uniforms.contiguous()
        kds = noise_keys if noise_keys is not None else [None] * B
        all_keyed = all(k is not None for k in kds)
        any_keyed = any(k is not None for k in kds)

        if all_keyed and len(set(inv_ts)) == 1:
            nk = torch.tensor([k[:S] for k in kds], dtype=torch.int64, device=dev)
            dflash2_tree_walk_cuda(
                cand_ids, scores, u_t, ep_d, es_d, out_tok, out_q, out_vq, float(inv_ts[0]),
                noise_keys=nk, S_policy=int(s_policy),
            )
        elif not any_keyed and len(set(inv_ts)) == 1:
            dflash2_tree_walk_cuda(
                cand_ids, scores, u_t, ep_d, es_d, out_tok, out_q, out_vq, float(inv_ts[0]),
            )
        else:
            for b in range(B):
                if kds[b] is not None:
                    nk = torch.tensor([kds[b][:S]], dtype=torch.int64, device=dev)
                    dflash2_tree_walk_cuda(
                        cand_ids[b:b + 1], scores[b:b + 1], u_t[b:b + 1], ep_d, es_d,
                        out_tok[b:b + 1], out_q[b:b + 1], out_vq[b:b + 1], float(inv_ts[b]),
                        noise_keys=nk, S_policy=int(s_policy),
                    )
                else:
                    dflash2_tree_walk_cuda(
                        cand_ids[b:b + 1], scores[b:b + 1], u_t[b:b + 1], ep_d, es_d,
                        out_tok[b:b + 1], out_q[b:b + 1], out_vq[b:b + 1], float(inv_ts[b]),
                    )
        return out_tok, out_q, out_vq, pars, slots

    out_tok, out_q, out_vq = _walk_tree_cpu_ref(cand_ids, scores, pars, slots, inv_ts=inv_ts, uniforms=uniforms)
    return out_tok, out_q, out_vq, pars, slots
