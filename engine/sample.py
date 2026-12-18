"""Sampling: the decoder the greedy fixed point cannot be.

The engine's exact path is greedy, and under greedy a repeated token is a stable point no
penalty can break (measured; see the knowledge card on greedy loops). The model is designed to
run with sampling -- temperature, top-p and the presence penalty are its own loop-breakers -- so
a request that asks for sampling must get real sampling, not a 400.

`temperature`, `min_p`, `top-k` and `top-p` are applied to a row AFTER the penalties, `logit_bias`
and the no-repeat rule (deterministic transforms, still meaningful under sampling), with a
per-request `torch.Generator` so a `seed` reproduces a request exactly. `min_p` keeps the
tokens whose probability is at least `min_p` times the top one's, after the temperature. Like the other filters it is part of `_filter`, the one function every target row goes
through -- the single draw, `probs_rows` for the chain and the tree, the keyed draws -- so the
walks below accept against the filtered distribution and stay exact; a sampling drafter draws its
proposal through the same filter, and its q is what it drew from, which is all the q-aware accept
asks of it. Under greedy it is a no-op: the argmax always survives it.

Both halves are here. The single-token path samples one row (`__call__`). The speculative path
verifies a draft chain or a draft tree by rejection sampling (`chain_pick`, `tree_walk`): the
target's OWN token is drawn at each node, and a drafted token survives exactly while the draw
lands on it -- if the draw lands elsewhere, that draw IS the rejection's residual sample. This
is the textbook sampler specialised to a deterministic drafter: with proposal q = delta_d,

    accept with min(1, p(d)/q(d)) = p(d), and the residual (p - q)+ is p restricted to x != d,

which is precisely what "draw x ~ p; if x == d accept, else x is the token" computes -- the same
distribution, with no q to estimate and no second draw. The output therefore follows the
target's own sampled distribution, speculation or not, which is the property `verify_lossless`
checks for greedy and `test_sample.py` checks statistically here.

Greedy is untouched: `temperature = 0` is the argmax it always was, byte for byte.

**A seed reproduces a request, whatever the drafter did.** One generator stream shared
by every draw cannot promise that: the drafter's own proposals and the accept's draws come off it
in an order the drafter decides, and the length router decides the block width from wall-clock
timing, so two runs of the same seeded request consumed the stream differently and diverged. A
seeded request therefore draws with noise KEYED BY POSITION instead: the token at sequence index
`t` is `argmax(log p_t + G_t)`, with `G_t` Gumbel noise from a generator seeded by `(seed, t)` --
the Gumbel-max trick, so `x_t ~ p_t` exactly. The drafter proposes with the SAME `G_t` against its
own `q_t` (`argmax(log q_t + G_t)`), so its proposal and the target's draw agree whenever the two
distributions put the same token on top of that noise, and the accept is "keep the draft while it
equals the target's draw" -- the walk. Every emitted token is the target's own keyed draw,
so the output is the drafter-less, width-less keyed sample, identical across widths, arms, trees
and lookup proposals (to the same one-ulp row arithmetic greedy carries). An unseeded request keeps
the q-aware `min(1, p/q)` accept, which accepts more; a seeded one trades that for reproduction.
"""

from __future__ import annotations

import math
import os

import torch

from engine.settings import SETTINGS as _S

# The top-p filter without the full-row sort (`_top_p_fast`): the nucleus is read off the row's
# top TOPP_K logits whenever their mass already crosses top_p (a row whose nucleus is wider falls
# back to the sort). The kept set is the sort's; the cumulative mass is summed under the full
# row's logsumexp instead of the sorted row's softmax normaliser, which can move a token whose
# cumulative mass sits within float rounding of top_p (counted by tools/sample_filter_check.py).
# 0 = the sort, as before.
TOPP_K = int(_S.get("SAMPLE_TOPP_K") or 0)
# The tree walk's and the drafter's draws batched on the device and brought to the host in ONE
# copy (`tree_walk_batched`): every node's draw is taken up front, which leaves each visited
# node's draw distributed exactly as the one-at-a-time walk's. Unseeded requests only (a seeded
# request keeps its position-keyed draws). 0 = one draw and one copy a node, as before.
BATCH = _S.get("SAMPLE_BATCH") == "1"
# The batched walk's draws taken inside each row's nucleus (`row_draws`): the kept set is
# `_top_p_fast`'s, computed by the same ops on the same tensors (bit-identical), and the draw is a
# multinomial over that row's top TOPP_K slice instead of over the [n, V] probabilities `_filter`
# materialises (four full-vocabulary passes fewer a row). The same distribution: p(i) proportional
# to exp(logit_i / T) over the nucleus either way. A row whose nucleus is wider than TOPP_K takes the
# sort as `_top_p_fast` does. Unseeded det walks only (no q, no min_p / top_k); everything else is
# `probs_rows` + `tree_walk` as before. Default on since 2026-10-09 19:10 (sampled 50-prompt row
# base vs nucleus 2 x 2 runs a side: no class worse beyond the run-to-run spread; board gate
# tools/sampled_dist.py nospec/det/cool PASS, greedy identical). 0 = the probs_rows path.
NUCLEUS = _S.get("SAMPLE_NUCLEUS") == "1"
# SPD-201: a joint round's keyed draws (`round_walks`, seeded requests) from one kernel: every (slot,
# depth) noise row is `torch.rand` after its `manual_seed(_key(seed, position))` bit for bit
# (engine/keyed_noise.py, held per torch version by tests/test_keyed_noise.py), the noise and argmax
# torch's own ops over all rows at once, and each generator left as the walk leaves it. The draws are
# the same bits; 0 = a seed, a launch and four elementwise launches a depth and slot, as before.
KEYED_KERNEL = _S.get("SAMPLE_KEYED_KERNEL") == "1"
# SPD-201: a joint round's keyed draws over each row's kept set (`keyed_noise.sparse_keyed_draws`): the top
# candidates, `_filter`'s steps on them and the noise at their ids, for every slot of a profile in one kernel;
# no [n, V] distribution or noise rows. Rows with top_k in 1..48 and a temperature; the rest as before. The
# draws are the dense walk's but where a softmax or cumulative sum of the kept values rounds differently
# (another summation order): an ulp, at a tie. 0 = the dense walk
SPARSE_KEYED = _S.get("SAMPLE_SPARSE_KEYED") == "1"


_MASK64 = (1 << 64) - 1


def _key(seed: int, index: int) -> int:
    """A generator seed for position `index` of a request seeded with `seed` (splitmix64)."""
    x = (int(seed) * 0x9E3779B97F4A7C15 + int(index) + 1) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) >> 1


class Sampler:
    """Temperature / top-k / top-p over rows of target logits, one per request."""

    __slots__ = ("temperature", "top_p", "top_k", "seed", "generator", "draft_temperature",
                 "min_p")

    def __init__(self, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                 seed: int | None = None, draft_temperature: float | None = None,
                 min_p: float = 0.0):
        if temperature < 0.0 or not temperature == temperature:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if not 0.0 <= min_p <= 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {min_p}")
        self.min_p = float(min_p)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = None if seed is None else int(seed)
        # how sharply the DRAFTER's proposal distribution is tempered, relative to the
        # request. A cooler draft is sharper, and `min(1, p(d)/q(d))` then approaches `p(d)`.
        # None -> the drafter's own default (QWEN38_DRAFT_TEMP).
        self.draft_temperature = None if draft_temperature is None else float(draft_temperature)
        if self.draft_temperature is not None and not 0.02 <= self.draft_temperature <= 1.0:
            raise ValueError(f"draft_temperature must be in [0.02, 1], got {draft_temperature}")
        self.generator: torch.Generator | None = None

    @property
    def on(self) -> bool:
        # `temperature = 0` is greedy whatever top-p and top-k say -- OpenAI's reading, and the
        # only one that makes sense: both filters shrink a candidate set the argmax is
        # already the maximum of. Reading a lone top-p as "sampling on" made
        # `{"temperature": 0, "top_p": 0.95}` sample the RAW logits, because `_filter` divides by
        # the temperature only when there is one, and it also took the request out of the response
        # cache, which the server consults only for a greedy answer.
        return self.temperature > 0.0

    @property
    def coupled(self) -> bool:
        """Draws keyed by position, so a seed reproduces the request exactly."""
        return self.on and self.seed is not None

    def key(self) -> tuple:
        """Joins the response-cache key: sampled answers are not memoised at all today (the
        server skips the cache when sampling is on), but the identity is kept for completeness."""
        return (round(self.temperature, 6), round(self.top_p, 6), self.top_k, self.seed,
                round(self.min_p, 6))

    def for_choice(self, i: int) -> "Sampler":
        """Choice `i` of an `n > 1` request: the same profile and its own draws. A seeded
        request derives the choice's seed from its own, so every choice reproduces and no two
        share their noise; choice 0 is the request itself."""
        if i == 0:
            return self
        return Sampler(self.temperature, self.top_p, self.top_k,
                       seed=None if self.seed is None else _key(self.seed, -1 - i),
                       draft_temperature=self.draft_temperature, min_p=self.min_p)

    def _rng(self, device) -> torch.Generator:
        if self.generator is None:
            self.generator = torch.Generator(device=device)
            seed = self.seed if self.seed is not None else int.from_bytes(os.urandom(8), "little")
            self.generator.manual_seed(seed)
        return self.generator

    @torch.no_grad()
    def _filter(self, logits: torch.Tensor) -> torch.Tensor:
        """The requested distribution over the last dim of a `[..., V]` float tensor.

        The top-p filter is the HF one: sort descending, keep the shortest prefix whose cumulative
        mass exceeds `top_p`, always keep at least the first token.
        """
        if self.temperature > 0.0:
            logits = logits / self.temperature
        if self.min_p > 0.0:
            # p_i >= min_p * p_max  <=>  logit_i >= logit_max + log(min_p), on the tempered row
            floor = logits.amax(dim=-1, keepdim=True) + math.log(self.min_p)
            logits = logits.masked_fill(logits < floor, float("-inf"))
        if self.top_k > 0:
            k = min(self.top_k, logits.shape[-1])
            cutoff = torch.topk(logits, k, dim=-1).values[..., -1, None]
            logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)
        if self.top_p < 1.0 and TOPP_K > 0:
            logits = self._top_p_fast(logits, TOPP_K)
        elif self.top_p < 1.0:
            sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            drop = cumulative > self.top_p
            drop[..., 1:] = drop[..., :-1].clone()   # keep the first token that crosses
            drop[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
            logits = torch.empty_like(logits).scatter_(-1, order, sorted_logits)
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def _top_p_fast(self, logits: torch.Tensor, k0: int) -> torch.Tensor:
        """`_filter`'s top-p step from the top `k0` logits of each row (see TOPP_K)."""
        V = logits.shape[-1]
        k0 = min(int(k0), V)
        flat = logits.reshape(-1, V)
        vals, idx = torch.topk(flat, k0, dim=-1, sorted=True)
        lse = torch.logsumexp(flat, dim=-1, keepdim=True)
        cumulative = torch.cumsum(torch.exp(vals - lse), dim=-1)
        drop = cumulative > self.top_p
        drop[..., 1:] = drop[..., :-1].clone()   # keep the first token that crosses
        drop[..., 0] = False
        out = torch.full_like(flat, float("-inf")).scatter_(-1, idx, vals.masked_fill(drop, float("-inf")))
        wide = cumulative[:, -1] <= self.top_p    # the nucleus is wider than k0: the sort
        # SPD-161: after a top-k of at most k0 every finite logit is among the k0 taken, so their mass is the
        # row's (1 to a few ulp) and above any top-p <= 0.999: no row is wide, and the host need not ask
        # (a synchronize a walk). Bit for bit the asked path (tests/test_sample_batch.py).
        confined = 0 < self.top_k <= k0 and self.top_p <= 0.999
        if k0 < V and not confined and bool(wide.any()):
            rows = wide.nonzero().flatten()
            sorted_logits, order = torch.sort(flat[rows], descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            d = cum > self.top_p
            d[..., 1:] = d[..., :-1].clone()
            d[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(d, float("-inf"))
            out[rows] = torch.empty_like(sorted_logits).scatter_(-1, order, sorted_logits)
        return out.view_as(logits)

    def nucleus_ok(self) -> bool:
        """`row_draws` applies: sampling with a top-p and no other filter, the fast filter on."""
        return (self.on and TOPP_K > 0 and self.top_p < 1.0 and self.top_k == 0
                and self.min_p == 0.0)

    def sparse_topk_ok(self) -> bool:
        """Fast sparse top-k path: sampling with `0 < top_k <= 64` (handles min_p and top_p exactly)."""
        return self.on and 0 < self.top_k <= 64

    @torch.no_grad()
    def _sparse_topk_dist(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact filtered `(top_idx [n, k], probs [n, k])` without materializing `[n, V]`."""
        V = rows.shape[-1]
        k = min(self.top_k, V)
        # temperature > 0 is strictly monotonic: run topk before scaling to avoid a full [n, V] pass.
        vals, idx = torch.topk(rows.reshape(-1, V), k, dim=-1, sorted=True)
        vals = vals.float() / self.temperature
        if self.min_p > 0.0:
            floor = vals[:, :1] + math.log(self.min_p)
            vals = vals.masked_fill(vals < floor, float("-inf"))
        if self.top_p < 1.0:
            pr = torch.softmax(vals, dim=-1)
            cum = torch.cumsum(pr, dim=-1)
            drop = cum > self.top_p
            drop[..., 1:] = drop[..., :-1].clone()
            drop[..., 0] = False
            vals = vals.masked_fill(drop, float("-inf"))
        return idx, torch.softmax(vals, dim=-1)

    @torch.no_grad()
    def sparse_topk_draws(self, rows: torch.Tensor) -> torch.Tensor:
        """One token per row drawn from `_sparse_topk_dist(rows)` with zero `[n, V]` allocation."""
        idx, p_k = self._sparse_topk_dist(rows)
        pick = torch.multinomial(p_k, 1, generator=self._rng(rows.device))
        return idx.gather(1, pick).squeeze(1)

    @staticmethod
    def _has_multi_q(parents: list[int], q: list | None) -> bool:
        if q is None:
            return False
        seen: set[int] = set()
        for c in range(1, len(parents)):
            if c < len(q) and q[c] is not None:
                p = parents[c]
                if p in seen:
                    return True
                seen.add(p)
        return False

    @staticmethod
    def _sparse_multi_q_pack_from_dist(
        idx: torch.Tensor, p_k: torch.Tensor, tokens: list[int], parents: list[int], q: list, g: torch.Generator
    ) -> tuple[torch.Tensor, tuple]:
        """Pack `[n, K]` sparse target dist + per-child `q` tuples + uniforms into ONE float64 tensor for lossless multi-sibling walk."""
        n, K = int(idx.shape[0]), int(idx.shape[1])
        dev = idx.device
        kids: list[list[int]] = [[] for _ in range(n)]
        for c in range(1, n):
            kids[parents[c]].append(c)
        q_children = [c for c in range(1, n) if q[c] is not None]
        m = len(q_children)
        u_acc = torch.rand(m, generator=g, device=dev) if m else torch.empty(0, device=dev)
        u_res = torch.rand(n, generator=g, device=dev)
        parts = [idx.reshape(-1).double(), p_k.reshape(-1).double(), u_acc.double(), u_res.double()]
        q_lens: list[int] = []
        if m:
            q_ids_l = [q[c][0].to(dev, dtype=torch.long).reshape(-1) for c in q_children]
            q_pr_l = [q[c][1].to(dev, dtype=torch.float32).reshape(-1) for c in q_children]
            q_lens = [int(t.numel()) for t in q_ids_l]
            parts.append(torch.cat(q_ids_l).double())
            parts.append(torch.cat(q_pr_l).double())
        pack = torch.cat(parts)
        return pack, ("multi", n, K, kids, q_children, q_lens)

    @staticmethod
    def _walk_sparse_multi_q_host(
        host: list[float], tokens: list[int], parents: list[int], meta: tuple
    ) -> tuple[list[int], list[int]]:
        """Exact lossless multi-sibling sequential rejection sampling on host over sparse `[n, K]` target distributions."""
        _, n, K, kids, q_children, q_lens = meta
        m = len(q_children)
        off = 0
        pi_flat = [int(v) for v in host[off:off + n * K]]
        off += n * K
        pp_flat = host[off:off + n * K]
        off += n * K
        u_acc = host[off:off + m]
        off += m
        u_res = host[off:off + n]
        off += n
        tot_q = sum(q_lens)
        q_ids_flat = [int(v) for v in host[off:off + tot_q]]
        off += tot_q
        q_pr_flat = host[off:off + tot_q]
        q_info: dict[int, tuple[int, list[int], list[float]]] = {}
        qpos = 0
        for j, (c, ql) in enumerate(zip(q_children, q_lens)):
            q_info[c] = (j, q_ids_flat[qpos:qpos + ql], q_pr_flat[qpos:qpos + ql])
            qpos += ql
        path, node = [0], 0
        while True:
            ch = kids[node]
            pi = pi_flat[node * K:(node + 1) * K]
            p_cur = list(pp_flat[node * K:(node + 1) * K])
            accepted_c = None
            for c in ch:
                info = q_info.get(c)
                if info is None:
                    continue
                j, q_ids, q_pr = info
                dc = tokens[c]
                pd = 0.0
                for k_i, tid in enumerate(pi):
                    if tid == dc:
                        pd += p_cur[k_i]
                qd = 0.0
                for tid, pr in zip(q_ids, q_pr):
                    if tid == dc:
                        qd += pr
                if qd > 0.0 and u_acc[j] * qd < pd:
                    accepted_c = c
                    break
                q_map: dict[int, float] = {}
                for tid, pr in zip(q_ids, q_pr):
                    q_map[tid] = q_map.get(tid, 0.0) + pr
                tot = 0.0
                r = [0.0] * K
                for k_i, tid in enumerate(pi):
                    rv = p_cur[k_i] - q_map.get(tid, 0.0)
                    if rv > 0.0:
                        r[k_i] = rv
                        tot += rv
                if tot > 0.0:
                    inv = 1.0 / tot
                    p_cur = [rv * inv for rv in r]
            if accepted_c is not None:
                path.append(accepted_c)
                node = accepted_c
                continue
            ur = u_res[node]
            cdf = 0.0
            pick = K - 1
            last_pos = 0
            for k_i, pv in enumerate(p_cur):
                if pv > 0.0:
                    last_pos = k_i
                cdf += pv
                if cdf > ur:
                    pick = k_i
                    break
            else:
                pick = last_pos
            x = pi[pick]
            nxt = next((c for c in ch if c not in q_info and tokens[c] == x), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        return path, [tokens[i] for i in path[1:]] + [x]

    @torch.no_grad()
    def _sparse_q_pack(
        self, rows: torch.Tensor, tokens: list[int], parents: list[int], q: list
    ) -> tuple[torch.Tensor, tuple]:
        """Device half of sparse-`q` rejection sampling over `_sparse_topk_dist` (exact `(p - q)+` on support of `p`)."""
        n = len(tokens)
        idx, p_k = self._sparse_topk_dist(rows[:n])
        dev = idx.device
        g = self._rng(dev)
        if self._has_multi_q(parents, q):
            return self._sparse_multi_q_pack_from_dist(idx, p_k, tokens, parents, q, g)
        kids: list[list[int]] = [[] for _ in range(n)]
        for c in range(1, n):
            kids[parents[c]].append(c)
        qc = [next((c for c in kids[i] if q[c] is not None), None) for i in range(n)]
        x_all = idx.gather(1, torch.multinomial(p_k, 1, generator=g)).squeeze(1)
        qn = [i for i in range(n) if qc[i] is not None]
        if not qn:
            return x_all.double(), (n, qn, kids, qc)
        row_t = torch.tensor(qn, device=dev, dtype=torch.long)
        pi = idx[row_t]                                                    # [m, K]
        pp = p_k[row_t]                                                    # [m, K]
        q_ids = torch.stack([q[qc[i]][0] for i in qn]).to(dev, dtype=torch.long)
        q_pr = torch.stack([q[qc[i]][1] for i in qn]).to(dev, dtype=pp.dtype)
        d = torch.tensor([tokens[qc[i]] for i in qn], device=dev, dtype=torch.long).view(-1, 1)
        pd = (pp * (pi == d).to(pp.dtype)).sum(-1)
        qd = (q_pr * (q_ids == d).to(pp.dtype)).sum(-1)
        u = torch.rand(len(qn), generator=g, device=dev)
        q_on_p = ((pi.unsqueeze(2) == q_ids.unsqueeze(1)).to(pp.dtype) * q_pr.unsqueeze(1)).sum(-1)
        r = torch.clamp(pp - q_on_p, min=0.0)
        tot = r.sum(-1, keepdim=True)
        r = torch.where(tot > 0.0, r / tot.clamp_min(1e-38), pp)
        xr = pi.gather(1, torch.multinomial(r, 1, generator=g)).squeeze(1)
        pack = torch.cat([x_all.double(), pd.double(), qd.double(), u.double(), xr.double()])
        return pack, (n, qn, kids, qc)

    @staticmethod
    def _walk_q_host(host: list[float], tokens: list[int], parents: list[int], meta: tuple
                     ) -> tuple[list[int], list[int]]:
        """Host half of `_sparse_q_pack`: walks the tree with the exact acceptance & residual draws."""
        if meta and meta[0] == "multi":
            return Sampler._walk_sparse_multi_q_host(host, tokens, parents, meta)
        n, qn, kids, qc = meta
        m = len(qn)
        xs = [int(v) for v in host[:n]]
        pdl = host[n:n + m]
        qdl = host[n + m:n + 2 * m]
        ul = host[n + 2 * m:n + 3 * m]
        xrl = [int(v) for v in host[n + 3 * m:]]
        slot = {i: j for j, i in enumerate(qn)}
        path, node = [0], 0
        while True:
            c = qc[node]
            if c is not None:
                j = slot[node]
                if qdl[j] > 0.0 and ul[j] * qdl[j] < pdl[j]:
                    path.append(c)
                    node = c
                    continue
                x = xrl[j]
            else:
                x = xs[node]
            nxt = next((k for k in kids[node] if tokens[k] == x), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        return path, [tokens[i] for i in path[1:]] + [x]

    @torch.no_grad()
    def row_draws(self, rows: torch.Tensor) -> torch.Tensor:
        """One token a row of `rows` [n, V] (logits, penalties applied), drawn from `_filter`'s
        distribution without building it (`nucleus_ok()` must hold). The kept set is computed by
        `_top_p_fast`'s own ops on the same tensors; the draw is a multinomial over the kept part
        of the row's top-k slice. Rows whose nucleus is wider than k take the sort, as there."""
        V = rows.shape[-1]
        flat = rows.reshape(-1, V).float() / self.temperature
        k0 = min(int(TOPP_K), V)
        vals, idx = torch.topk(flat, k0, dim=-1, sorted=True)
        lse = torch.logsumexp(flat, dim=-1, keepdim=True)
        cumulative = torch.cumsum(torch.exp(vals - lse), dim=-1)
        drop = cumulative > self.top_p
        drop[..., 1:] = drop[..., :-1].clone()   # keep the first token that crosses
        drop[..., 0] = False
        g = self._rng(rows.device)
        pick = torch.multinomial(torch.softmax(vals.masked_fill(drop, float("-inf")), dim=-1),
                                 1, generator=g)
        x = idx.gather(1, pick).squeeze(1)
        wide = cumulative[:, -1] <= self.top_p
        if k0 < V and bool(wide.any()):
            rws = wide.nonzero().flatten()
            sorted_logits, order = torch.sort(flat[rws], descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            d = cum > self.top_p
            d[..., 1:] = d[..., :-1].clone()
            d[..., 0] = False
            p = torch.softmax(sorted_logits.masked_fill(d, float("-inf")), dim=-1)
            x[rws] = order.gather(1, torch.multinomial(p, 1, generator=g)).squeeze(1)
        return x

    def walk_draws(self, xs: list[int], tokens: list[int], parents: list[int]
                   ) -> tuple[list[int], list[int]]:
        """`tree_walk` on draws already taken, one a node (`row_draws`; no q)."""
        n = len(tokens)
        kids: list[list[int]] = [[] for _ in range(n)]
        for c in range(1, n):
            kids[parents[c]].append(c)
        path, node = [0], 0
        while True:
            x = xs[node]
            nxt = next((k for k in kids[node] if tokens[k] == x), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        return path, [tokens[i] for i in path[1:]] + [x]

    def tree_walk_logits(self, rows: torch.Tensor, tokens: list[int], parents: list[int],
                         start: int | None = None, q: list | None = None
                         ) -> tuple[list[int], list[int]]:
        """`tree_walk(probs_rows(rows), ...)`, by `row_draws` or sparse top-k where BATCH allows."""
        keyed = self.coupled and start is not None
        has_q = q is not None and any(v is not None for v in q)
        has_sparse_q = has_q and all(v is None or isinstance(v, tuple) for v in q)
        if BATCH and not keyed and not has_q:
            n = len(tokens)
            if self.sparse_topk_ok():
                return self.walk_draws(self.sparse_topk_draws(rows[:n]).tolist(), tokens, parents)
            if NUCLEUS and self.nucleus_ok():
                return self.walk_draws(self.row_draws(rows[:n]).tolist(), tokens, parents)
        if BATCH and not keyed and has_sparse_q and self.sparse_topk_ok():
            pack, meta = self._sparse_q_pack(rows[:len(tokens)], tokens, parents, q)
            return self._walk_q_host(pack.tolist(), tokens, parents, meta)
        return self.tree_walk(self.probs_rows(rows), tokens, parents, start=start, q=q)

    @torch.no_grad()
    def draws(self, probs: torch.Tensor) -> torch.Tensor:
        """One token from every row of `probs` [n, V], on the device, on the request's RNG."""
        return torch.multinomial(probs, 1, generator=self._rng(probs.device)).squeeze(-1)

    @torch.no_grad()
    def probs_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """`[n, V]` distributions for a verified block's rows (penalties already applied)."""
        return self._filter(rows.float())

    def pick(self, probs_row: torch.Tensor) -> int:
        """One token from one distribution row, in generation order on the request's RNG."""
        return int(torch.multinomial(probs_row, 1, generator=self._rng(probs_row.device)))

    @torch.no_grad()
    def pick_at(self, probs_row: torch.Tensor, index: int) -> int:
        """The token for sequence position `index`: Gumbel-max under the position's own noise.

        `argmax(log p + G)` with `G` iid Gumbel is a draw from `p`, and `G` depends only on
        `(seed, index)` -- so the same position gets the same draw whichever path reached it, and
        a drafter handed a different row gets the same noise (see the module docstring).
        """
        g = self._rng(probs_row.device)
        g.manual_seed(_key(self.seed if self.seed is not None else 0, index))
        u = torch.rand(probs_row.shape[-1], generator=g, device=probs_row.device)
        gumbel = -torch.log(-torch.log(u.clamp_min(1e-20)))
        return int(torch.argmax(torch.log(probs_row.float()) + gumbel))

    @torch.no_grad()
    def chain_accept(self, dists: torch.Tensor, draft: list[int],
                     qrows: list[torch.Tensor | None] | None = None,
                     start: int | None = None) -> tuple[int, int]:
        """Accept a draft chain, q-aware where the drafter sampled its proposal.

        Each position either carries a real proposal distribution `q` -- the drafter sampled the
        token from it, so the textbook rule applies: accept with `min(1, p(d)/q(d))`, and on
        rejection draw from the residual `(p - q)+` renormalised -- or none, which is a
        deterministic drafter whose point mass `q = delta_d` makes the accept `p(d)` and the
        residual the draw itself (the `chain_pick` shortcut). Mixing the two per position is
        exact: every position's acceptance uses the distribution its token was proposed from.
        Returns `(accepted, first new token)`, the same contract as `chain_pick`.

        `start` is the sequence index of the first row's token. A seeded request passes it and
        takes the keyed walk instead, whatever `qrows` says.
        """
        if self.coupled and start is not None:
            return self.chain_pick(dists, draft, start=start)
        for i, d in enumerate(draft):
            if qrows is None or qrows[i] is None:
                x = self.pick(dists[i])
                if x != d:
                    return i, x
                continue
            p_row, q_row = dists[i], qrows[i]
            pd, qd = float(p_row[d]), float(q_row[d])
            u = float(torch.rand(1, generator=self._rng(p_row.device),
                               device=p_row.device))
            if qd > 0.0 and u * qd < pd:
                continue
            r = torch.clamp(p_row - q_row, min=0.0)
            total = float(r.sum())
            x = self.pick(r / total) if total > 0.0 else self.pick(p_row)
            return i, x
        return len(draft), self.pick(dists[len(draft)])

    @torch.no_grad()
    def __call__(self, row: torch.Tensor, index: int | None = None) -> int:
        """One token from one logits row. `temperature = 0` is the argmax, exactly as before.
        `index` is the token's sequence position, which a seeded request draws against."""
        if not self.on:
            return int(row.argmax())
        if self.coupled and index is not None:
            return self.pick_at(self._filter(row.float()), index)
        return self.pick(self._filter(row.float()))

    @torch.no_grad()
    def chain_pick(self, dists: torch.Tensor, draft: list[int],
                   start: int | None = None) -> tuple[int, int]:
        """Accept a draft chain by rejection sampling; returns `(accepted, first new token)`.

        `dists` is `[len(draft) + 1, V]`: every draft position's row plus the bonus row after the
        last draft. Accepted drafts keep the block's later rows valid; the first draw that lands
        off the draft ends the block there, and that draw is the token. With `start` on a seeded
        request each row draws against its own position's noise.
        """
        keyed = self.coupled and start is not None

        def draw(i):
            return self.pick_at(dists[i], start + i) if keyed else self.pick(dists[i])

        for i, d in enumerate(draft):
            x = draw(i)
            if x != d:
                return i, x
        return len(draft), draw(len(draft))

    @torch.no_grad()
    def tree_walk(self, dists: torch.Tensor, tokens: list[int], parents: list[int],
                  start: int | None = None, q: list | None = None) -> tuple[list[int], list[int]]:
        """The same accept, down a draft tree; returns `(node path, new tokens)`.

        At each node the target's own token is drawn and the walk follows the child carrying it.
        Where no child carries it, the draw is the token and the walk stops -- byte-for-byte the
        greedy `accept_tree` walk with the sample in place of the argmax. With `start` on a seeded
        request a node at depth j draws against position `start + j`'s noise.

        `q` (`engine/tree.py::spine_tree`): per node, the distribution its token was sampled
        from, or None. A node whose child carries one is recursive rejection sampling with that child
        first: accept it with `min(1, p(d)/q(d))`; otherwise draw from the residual `(p - q)+` and
        follow any child carrying the draw -- the spine child included, which the residual can still
        land on -- the other children being deterministic candidates, for which "draw, then look" IS
        the rejection step. A seeded request ignores q and takes the keyed walk (as `chain_accept`).
        """
        keyed = self.coupled and start is not None
        multi_q = (not keyed) and self._has_multi_q(parents, q)
        if BATCH and not keyed and not multi_q:
            return self._tree_walk_batched(dists, tokens, parents, q)
        if BATCH and keyed:
            return self._tree_walk_keyed(dists, tokens, parents, start)
        path, node = [0], 0
        while True:
            kids = [c for c in range(node + 1, len(tokens)) if parents[c] == node]
            q_kids = ([c for c in kids if q[c] is not None]
                      if q is not None and not keyed else [])
            p_cur = dists[node]
            if q_kids:
                accepted_c = None
                for qc in q_kids:
                    d, q_entry = tokens[qc], q[qc]
                    pd = float(p_cur[d])
                    if isinstance(q_entry, tuple):
                        q_ids, q_pr = q_entry
                        q_ids = q_ids.to(p_cur.device, dtype=torch.long)
                        q_pr = q_pr.to(p_cur.device, dtype=p_cur.dtype)
                        qd = float((q_pr * (q_ids == d).to(p_cur.dtype)).sum())
                    else:
                        qd = float(q_entry[d])
                    u = float(torch.rand(1, generator=self._rng(p_cur.device), device=p_cur.device))
                    if qd > 0.0 and u * qd < pd:
                        accepted_c = qc
                        break
                    if isinstance(q_entry, tuple):
                        r = p_cur.clone()
                        r.scatter_add_(0, q_ids, -q_pr)
                        r.clamp_(min=0.0)
                    else:
                        r = torch.clamp(p_cur - q_entry, min=0.0)
                    total = float(r.sum())
                    if total > 0.0:
                        p_cur = r / total
                if accepted_c is not None:
                    path.append(accepted_c)
                    node = accepted_c
                    continue
                x = self.pick(p_cur)
                nxt = next((c for c in kids if (q[c] is None or not multi_q) and tokens[c] == x), None)
                if nxt is None:
                    break
                path.append(nxt)
                node = nxt
                continue
            else:
                x = (self.pick_at(p_cur, start + len(path) - 1) if keyed else self.pick(p_cur))
            nxt = next((c for c in kids if tokens[c] == x), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        new = [tokens[i] for i in path[1:]] + [x]
        return path, new

    @torch.no_grad()
    @torch.no_grad()
    def _tree_walk_keyed(self, dists: torch.Tensor, tokens: list[int], parents: list[int],
                         start: int) -> tuple[list[int], list[int]]:
        """`tree_walk` for a seeded request (SPD-163 step 2) with every node's keyed draw taken up front
        and brought over in one copy. A node at depth d draws `argmax(log p + G_(start + d))`, `pick_at`'s
        statements: the noise of a position is a function of the seed and the position alone, so the
        nodes of one depth share one noise row, made once (one row a depth, not one a visited node with
        a copy each). The same draws, bit for bit, at every node the walk visits. The generator is left as
        the one-at-a-time walk left it: last seeded at the position the walk stopped on."""
        n = len(tokens)
        dev = dists.device
        depth = [0] * n
        kids: list[list[int]] = [[] for _ in range(n)]
        for c in range(1, n):
            depth[c] = depth[parents[c]] + 1
            kids[parents[c]].append(c)
        D = max(depth) + 1
        V = dists.shape[-1]
        g = self._rng(dev)
        seed = self.seed if self.seed is not None else 0
        noise = []
        for d in range(D):
            g.manual_seed(_key(seed, start + d))
            u = torch.rand(V, generator=g, device=dev)
            noise.append(-torch.log(-torch.log(u.clamp_min(1e-20))))
        G = torch.stack(noise)
        rows = torch.log(dists[:n].float()) + (G[torch.tensor(depth, device=dev)] if D > 1 else G)
        xs = torch.argmax(rows, dim=-1).tolist()
        path, node = [0], 0
        while True:
            x = xs[node]
            nxt = next((k for k in kids[node] if tokens[k] == x), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        last = len(path) - 1
        if last != D - 1:
            g.manual_seed(_key(seed, start + last))
            torch.rand(V, generator=g, device=dev)
        return path, [tokens[i] for i in path[1:]] + [x]

    def _tree_walk_batched(self, dists: torch.Tensor, tokens: list[int], parents: list[int],
                           q: list | None) -> tuple[list[int], list[int]]:
        """`tree_walk` (unseeded) with every node's randomness drawn up front on the device and
        brought over in one copy: per node the target's own draw from p, and where a child
        carries a q, the accept's uniform, p(d), q(d) and a draw from the residual (p - q)+ (from
        p where the residual is empty). Each visited node uses exactly the draws the one-at-a-time
        walk would take there, all independent: the same distribution of paths."""
        n = len(tokens)
        kids: list[list[int]] = [[] for _ in range(n)]
        for c in range(1, n):
            kids[parents[c]].append(c)
        qc = [next((c for c in kids[i] if q[c] is not None), None) if q is not None else None
              for i in range(n)]
        dev = dists.device
        g = self._rng(dev)
        x_all = torch.multinomial(dists[:n], 1, generator=g).squeeze(-1)
        qn = [i for i in range(n) if qc[i] is not None]
        if qn:
            rows = torch.tensor(qn, device=dev)
            p_rows = dists[rows]
            d = torch.tensor([tokens[qc[i]] for i in qn], device=dev).view(-1, 1)
            pd = p_rows.gather(1, d).squeeze(1)
            if all(isinstance(q[qc[i]], tuple) for i in qn):
                q_ids = torch.stack([q[qc[i]][0] for i in qn]).to(dev, dtype=torch.long)
                q_pr = torch.stack([q[qc[i]][1] for i in qn]).to(dev, dtype=p_rows.dtype)
                qd = (q_pr * (q_ids == d).to(p_rows.dtype)).sum(-1)
                r = p_rows.clone()
                r.scatter_add_(1, q_ids, -q_pr)
                r.clamp_(min=0.0)
            else:
                q_rows = torch.stack([q[qc[i]] for i in qn]).to(p_rows.dtype)
                qd = q_rows.gather(1, d).squeeze(1)
                r = torch.clamp(p_rows - q_rows, min=0.0)
            u = torch.rand(len(qn), generator=g, device=dev)
            total = r.sum(-1, keepdim=True)
            r = torch.where(total > 0.0, r / total.clamp_min(1e-38), p_rows)
            xr = torch.multinomial(r, 1, generator=g).squeeze(-1)
            host = torch.cat([x_all.double(), pd.double(), qd.double(), u.double(),
                              xr.double()]).tolist()
            m = len(qn)
            xs = [int(v) for v in host[:n]]
            pdl, qdl, ul = host[n:n + m], host[n + m:n + 2 * m], host[n + 2 * m:n + 3 * m]
            xrl = [int(v) for v in host[n + 3 * m:]]
            slot = {i: j for j, i in enumerate(qn)}
        else:
            xs = x_all.tolist()
        path, node = [0], 0
        while True:
            c = qc[node]
            if c is not None:
                j = slot[node]
                if qdl[j] > 0.0 and ul[j] * qdl[j] < pdl[j]:
                    path.append(c)
                    node = c
                    continue
                x = xrl[j]
            else:
                x = xs[node]
            nxt = next((k for k in kids[node] if tokens[k] == x), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        new = [tokens[i] for i in path[1:]] + [x]
        return path, new


@torch.no_grad()
def round_walks(specs: list) -> list:
    """SPD-161: the walks of a joint round's slots in one batch (the round runner, `server/app.py
    _run_round`), each bit for bit what the slot's own walk computes, with one copy to the host for all.

    `specs`: per slot None (the slot walks itself) or dict(sampler, rows [T, V] (penalties applied), tokens,
    parents, start, q, picks (the verify graph's argmax on the device, or None)). Returns per slot None, or
    ("picks", list) for a greedy slot (the slot's engine walks them: `accept_tree`), or ("walk", (path,
    new)) for a sampled one. Each slot's rows are filtered alone, on the tensor its own walk filters (a
    reduction's split on CUDA can depend on the row count); the draws stay each slot's own (its generator,
    its keyed noise), copied to the host in one go. Taken here: greedy; a seeded request's keyed walk
    (`_tree_walk_keyed`); an unseeded one's batched walk without q (`_tree_walk_batched`) and its nucleus
    draws (`row_draws`). Anything else (a q-aware spine, BATCH off): None."""
    out: list = [None] * len(specs)
    dev_vals: list = []                  # (slot, kind, device tensor of draws, extra)
    sq_vals: list = []                   # (slot, float64 packed tensor, meta) for sparse-q walks
    sq_groups: dict = {}                 # batched homogeneous sparse-q specs (1 topk across all lanes!)
    groups: dict = {}
    for i, sp in enumerate(specs):
        if sp is None:
            continue
        sm, rows, n = sp["sampler"], sp["rows"], len(sp["tokens"])
        if sm is None or not sm.on:
            x = sp.get("picks")
            dev_vals.append((i, "picks", (x if x is not None else rows.argmax(-1))[:n].reshape(-1), None))
            continue
        if not BATCH:
            continue
        keyed = sm.coupled and sp.get("start") is not None
        q = sp.get("q")
        has_q = q is not None and any(v is not None for v in q)
        if not keyed and has_q:
            if sm.sparse_topk_ok() and all(v is None or isinstance(v, tuple) for v in q):
                sq_groups.setdefault(
                    (sm.temperature, sm.top_p, sm.top_k, sm.min_p, rows.device, rows.shape[-1]), []
                ).append(i)
            continue
        if not keyed and sm.sparse_topk_ok():
            dev_vals.append((i, "draws", sm.sparse_topk_draws(rows[:n]), None))
            continue
        if not keyed and NUCLEUS and sm.nucleus_ok():
            dev_vals.append((i, "draws", sm.row_draws(rows[:n]), None))
            continue
        groups.setdefault((sm.temperature, sm.top_p, sm.top_k, sm.min_p), []).append(i)
    for idxs in sq_groups.values():
        if len(idxs) == 1:
            i = idxs[0]
            sp = specs[i]
            pack, meta = sp["sampler"]._sparse_q_pack(sp["rows"][:len(sp["tokens"])], sp["tokens"], sp["parents"], sp["q"])
            sq_vals.append((i, pack, meta))
            continue
        # Batch all homogeneous sparse-q lanes into ONE topk + ONE D2H!
        sm0 = specs[idxs[0]]["sampler"]
        rows_cat = torch.cat([specs[i]["rows"][:len(specs[i]["tokens"])] for i in idxs], dim=0)
        idx_all, p_all = sm0._sparse_topk_dist(rows_cat)
        dev = idx_all.device
        g = sm0._rng(dev)
        any_multi = any(Sampler._has_multi_q(specs[i]["parents"], specs[i]["q"]) for i in idxs)
        if any_multi:
            row_off = 0
            for i in idxs:
                sp = specs[i]
                n = len(sp["tokens"])
                pack, meta = Sampler._sparse_multi_q_pack_from_dist(
                    idx_all[row_off:row_off + n], p_all[row_off:row_off + n],
                    sp["tokens"], sp["parents"], sp["q"], g,
                )
                sq_vals.append((i, pack, meta))
                row_off += n
            continue
        x_cat = idx_all.gather(1, torch.multinomial(p_all, 1, generator=g)).squeeze(1)
        row_off = 0
        metas_b = []
        q_row_idx, q_ids_l, q_pr_l, d_tok_l = [], [], [], []
        for i in idxs:
            sp = specs[i]
            toks, pars, q = sp["tokens"], sp["parents"], sp["q"]
            n = len(toks)
            kids: list[list[int]] = [[] for _ in range(n)]
            for c in range(1, n):
                kids[pars[c]].append(c)
            qc = [next((c for c in kids[j] if q[c] is not None), None) for j in range(n)]
            qn = [j for j in range(n) if qc[j] is not None]
            q0 = len(q_row_idx)
            for j in qn:
                q_row_idx.append(row_off + j)
                q_ids_l.append(q[qc[j]][0])
                q_pr_l.append(q[qc[j]][1])
                d_tok_l.append(toks[qc[j]])
            metas_b.append((i, row_off, n, q0, len(qn), (n, qn, kids, qc)))
            row_off += n
        if q_row_idx:
            rt_t = torch.tensor(q_row_idx, device=dev, dtype=torch.long)
            pi = idx_all[rt_t]
            pp = p_all[rt_t]
            q_ids = torch.stack(q_ids_l).to(dev, dtype=torch.long)
            q_pr = torch.stack(q_pr_l).to(dev, dtype=pp.dtype)
            d_t = torch.tensor(d_tok_l, device=dev, dtype=torch.long).view(-1, 1)
            pd = (pp * (pi == d_t).to(pp.dtype)).sum(-1)
            qd = (q_pr * (q_ids == d_t).to(pp.dtype)).sum(-1)
            u = torch.rand(len(q_row_idx), generator=g, device=dev)
            q_on_p = ((pi.unsqueeze(2) == q_ids.unsqueeze(1)).to(pp.dtype) * q_pr.unsqueeze(1)).sum(-1)
            r = torch.clamp(pp - q_on_p, min=0.0)
            tot = r.sum(-1, keepdim=True)
            r = torch.where(tot > 0.0, r / tot.clamp_min(1e-38), pp)
            xr = pi.gather(1, torch.multinomial(r, 1, generator=g)).squeeze(1)
            for i, ro, n, q0, qm, meta in metas_b:
                if qm:
                    pack = torch.cat([
                        x_cat[ro:ro + n].double(),
                        pd[q0:q0 + qm].double(),
                        qd[q0:q0 + qm].double(),
                        u[q0:q0 + qm].double(),
                        xr[q0:q0 + qm].double(),
                    ])
                else:
                    pack = x_cat[ro:ro + n].double()
                sq_vals.append((i, pack, meta))
        else:
            for i, ro, n, _q0, _qm, meta in metas_b:
                sq_vals.append((i, x_cat[ro:ro + n].double(), meta))
    many: list = []                     # keyed slots for the one-kernel draws (KEYED_KERNEL)
    for key_, idx in list(groups.items()):
        sm0 = specs[idx[0]]["sampler"]
        if not (SPARSE_KEYED and sm0.temperature > 0.0):
            continue
        is_sparse = 0 < sm0.top_k <= _sparse_topk_max()
        is_dense_fast = (sm0.top_k == 0 and sm0.top_p >= 1.0)
        if not (is_sparse or is_dense_fast):
            continue
        keyed = [i for i in idx if specs[i]["sampler"].coupled and specs[i].get("start") is not None
                 and specs[i]["rows"].is_cuda]
        if not keyed:
            continue
        fn_many = _keyed_sparse_many if is_sparse else _keyed_dense_many
        got = fn_many([(specs[i]["sampler"], specs[i]["rows"], specs[i]["tokens"],
                        specs[i]["parents"], specs[i]["start"]) for i in keyed])
        for i, (xs, extra) in zip(keyed, got):
            dev_vals.append((i, "keyed", xs, extra))
        rest = [i for i in idx if i not in keyed]
        if rest:
            groups[key_] = rest
        else:
            del groups[key_]
    for idx in groups.values():
        sm0 = specs[idx[0]]["sampler"]
        # SPD-201: each slot's rows filtered alone, on the tensor its own walk filters (`probs_rows`): a
        # reduction over [n, V] (logsumexp, top-k, softmax) may split differently by n on CUDA, and a token at
        # the top-p boundary then enters or leaves the kept set -- the draws would depend on the batch
        dists = [sm0._filter(specs[i]["rows"].float()) for i in idx]
        for i, d in zip(idx, dists):
            sp = specs[i]
            sm, n = sp["sampler"], len(sp["tokens"])
            if sm.coupled and sp.get("start") is not None:
                if KEYED_KERNEL and d.is_cuda:
                    many.append((i, sm, d, sp))
                    continue
                xs, depth = _keyed_draws(sm, d, sp["tokens"], sp["parents"], sp["start"])
                dev_vals.append((i, "keyed", xs, depth))
            else:
                x = torch.multinomial(d[:n], 1, generator=sm._rng(d.device)).squeeze(-1)
                dev_vals.append((i, "draws", x, None))
    if many:
        got = _keyed_draws_many([(sm, d, sp["tokens"], sp["parents"], sp["start"]) for _, sm, d, sp in many])
        for (i, _, _, _), (xs, extra) in zip(many, got):
            dev_vals.append((i, "keyed", xs, extra))
    if sq_vals:
        sq_flat = torch.cat([p for _, p, _ in sq_vals]).tolist()
        spos = 0
        for i, p, meta in sq_vals:
            k = p.numel()
            sp = specs[i]
            out[i] = ("walk", sp["sampler"]._walk_q_host(sq_flat[spos:spos + k], sp["tokens"], sp["parents"], meta))
            spos += k
    if not dev_vals:
        return out
    flat = torch.cat([v.reshape(-1).to(torch.long) for _, _, v, _ in dev_vals]).tolist()
    pos = 0
    for i, kind, v, extra in dev_vals:
        k = v.numel()
        xs, pos = [int(t) for t in flat[pos:pos + k]], pos + k
        sp = specs[i]
        if kind == "picks":
            out[i] = ("picks", xs)
        elif kind == "draws":
            out[i] = ("walk", sp["sampler"].walk_draws(xs, sp["tokens"], sp["parents"]))
        else:
            out[i] = ("walk", _keyed_walk(sp["sampler"], xs, extra, sp["tokens"], sp["parents"], sp["start"],
                                          sp["rows"].shape[-1], sp["rows"].device))
    return out


def _keyed_draws(sm: "Sampler", dists: torch.Tensor, tokens: list, parents: list, start: int):
    """`_tree_walk_keyed`'s device part: every node's keyed draw (one noise row a depth)."""
    n = len(tokens)
    dev = dists.device
    depth = [0] * n
    for c in range(1, n):
        depth[c] = depth[parents[c]] + 1
    D = max(depth) + 1
    V = dists.shape[-1]
    g = sm._rng(dev)
    seed = sm.seed if sm.seed is not None else 0
    noise = []
    for d in range(D):
        g.manual_seed(_key(seed, start + d))
        u = torch.rand(V, generator=g, device=dev)
        noise.append(-torch.log(-torch.log(u.clamp_min(1e-20))))
    G = torch.stack(noise)
    rows = torch.log(dists[:n].float()) + (G[torch.tensor(depth, device=dev)] if D > 1 else G)
    return torch.argmax(rows, dim=-1), (depth, D)


def _keyed_draws_many(items: list) -> list:
    """`_keyed_draws` for several slots at once (`KEYED_KERNEL`): items (sampler, dists, tokens, parents,
    start); returns per slot (draws, (depth, D, True)). Every noise row is the one `_keyed_draws` takes
    (engine/keyed_noise.py), the ops after it the same ops on the rows of all slots; no generator is
    touched (`_keyed_walk` leaves each as the one-at-a-time walk does)."""
    from engine import keyed_noise as KN
    out: list = [None] * len(items)
    by_v: dict = {}
    for j, it in enumerate(items):
        by_v.setdefault((it[1].shape[-1], it[1].device), []).append(j)
    for (V, dev), js in by_v.items():
        keys, sel, metas = [], [], []
        for j in js:
            sm, d, tokens, parents, start = items[j]
            n = len(tokens)
            depth = [0] * n
            for c in range(1, n):
                depth[c] = depth[parents[c]] + 1
            D = max(depth) + 1
            seed = sm.seed if sm.seed is not None else 0
            base = len(keys)
            keys.extend(_key(seed, start + k) for k in range(D))
            sel.extend(base + x for x in depth)
            metas.append((j, n, depth, D))
        G = KN.uniforms(keys, V, dev)
        G = G.clamp_min_(1e-20).log_().neg_().log_().neg_()     # -log(-log(u)), as `_keyed_draws`
        logd = torch.cat([items[j][1][:n].float() for j, n, _, _ in metas]).log_()
        xs = torch.argmax(logd + G[torch.tensor(sel).to(dev, non_blocking=True)], dim=-1)
        pos = 0
        for (j, n, depth, D) in metas:
            out[j] = (xs[pos:pos + n], (depth, D, True))
            pos += n
    return out


def _sparse_topk_max() -> int:
    from engine import keyed_noise as KN
    return KN.SPARSE_TOPK_MAX


def _keyed_sparse_many(items: list) -> list:
    """`_keyed_draws_many` over each row's kept set (SPARSE_KEYED): items (sampler, rows [T, V] logits, tokens,
    parents, start) of one sampling profile; per slot (draws, (depth, D, True)), the generators left as the
    kernel walk leaves them (`_keyed_walk`)."""
    from engine import keyed_noise as KN
    sm0 = items[0][0]
    rows, keys, metas = [], [], []
    for sm, lg, tokens, parents, start in items:
        n = len(tokens)
        depth = [0] * n
        for c in range(1, n):
            depth[c] = depth[parents[c]] + 1
        seed = sm.seed if sm.seed is not None else 0
        keys.extend(_key(seed, start + d) for d in depth)
        rows.append(lg[:n])
        metas.append((n, depth, max(depth) + 1))
    xs = KN.sparse_keyed_draws(rows, keys, rows[0].shape[-1], sm0.temperature, sm0.top_k, sm0.top_p, sm0.min_p,
                               rows[0].device)
    out, pos = [], 0
    for n, depth, D in metas:
        out.append((xs[pos:pos + n], (depth, D, True)))
        pos += n
    return out


def _keyed_dense_many(items: list) -> list:
    """Fused zero-copy Split-V keyed draws for `top_k == 0, top_p >= 1.0, min_p >= 0.0`."""
    from engine import keyed_noise as KN
    sm0 = items[0][0]
    rows, keys, metas = [], [], []
    for sm, lg, tokens, parents, start in items:
        n = len(tokens)
        depth = [0] * n
        for c in range(1, n):
            depth[c] = depth[parents[c]] + 1
        seed = sm.seed if sm.seed is not None else 0
        keys.extend(_key(seed, start + d) for d in depth)
        rows.append(lg[:n])
        metas.append((n, depth, max(depth) + 1))
    xs = KN.dense_keyed_draws(rows, keys, rows[0].shape[-1], sm0.temperature, sm0.min_p, rows[0].device)
    out, pos = [], 0
    for n, depth, D in metas:
        out.append((xs[pos:pos + n], (depth, D, True)))
        pos += n
    return out


def _keyed_walk(sm: "Sampler", xs: list, extra, tokens: list, parents: list, start: int, V: int, dev):
    """`_tree_walk_keyed`'s host part on its draws, the generator left as that walk leaves it."""
    depth, D = extra[0], extra[1]
    kernel = len(extra) > 2 and extra[2]
    n = len(tokens)
    kids: list[list[int]] = [[] for _ in range(n)]
    for c in range(1, n):
        kids[parents[c]].append(c)
    path, node = [0], 0
    while True:
        x = xs[node]
        nxt = next((k for k in kids[node] if tokens[k] == x), None)
        if nxt is None:
            break
        path.append(nxt)
        node = nxt
    last = len(path) - 1
    if kernel:
        # the draws took no generator: it is left where the one-at-a-time walk leaves it, seeded at
        # the last node's position and one `torch.rand(V)` on (no launch)
        from engine import keyed_noise as KN
        g = sm._rng(dev)
        g.manual_seed(_key(sm.seed if sm.seed is not None else 0, start + last))
        g.set_offset(KN.policy(V, dev)[1])
    elif last != D - 1:
        g = sm._rng(dev)
        g.manual_seed(_key(sm.seed if sm.seed is not None else 0, start + last))
        torch.rand(V, generator=g, device=dev)
    return path, [tokens[i] for i in path[1:]] + [x]
