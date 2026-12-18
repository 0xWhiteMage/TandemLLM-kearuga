"""Shared 1-stream Sequential Multi-Token Prediction (MTP) draft head for `MTPTreeDrafter`.

Model-agnostic implementation built purely on TandemEngine's shared kernels and formats:
  - Input fusion: `mtp_linear([RMSNorm(embed[tok], norm_e), RMSNorm(hidden, norm_h)])`
  - 1-stream decoder layer:
      * NoPE Sparse MQA (`fp8_kv_cache=False`, BF16 KV cache + FP8 DSA indexer)
      * Shortcut latent MoE (`MXFP4MoEBank` + `NormRMS` + clamped-ReLU2 shared `DenseMLP`)
      * Final `RMSNorm(..., mtp_norm)`
  - Reduced-vocab NVFP4 `draft_head` (e.g. 32k/48k rows from `tools/draft_head.py`) or full target `lm_head`
  - Coupled (Gumbel-keyed) draft picking with `temperature`, `top_k`, `top_p`, and `min_p` filtering,
    strictly hashing Philox noise on original full-vocabulary global token IDs (`hids[local_id]`)
  - Full CUDA Graph capture for `(feed_n, k_bucket, keyed)` chains (zero Python loop during replay)
  - Full `MTPTreeDrafter` protocol: `depth`, `max_width`, `st`, `captures`, `reset`, `views`, `resume`,
    `prime`, `capture_all`, `launch`, `read`, `keyed_for`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from engine.methods.formats.mxfp4 import MXFP4MoEBank
from engine.methods.formats.mxfp8 import MXFP8Weight
from engine.sample import _key as _sample_key
from tools.k_dsa import (
    dsa_bypass_rows_multi,
    dsa_prep_q,
    dsa_select_chunk,
    dsa_select_rows,
    dsa_write_k_cache,
    dsa_write_k_cache_multi,
    layernorm_rows,
)
from tools.k_mxfp4_moe import mxfp4_moe_chunk, mxfp4_moe_rows, sigmoid_bias_topk
from tools.k_mxfp8_moe import mxfp8_linear
from tools.k_sparse_mqa import sparse_mqa_fwd, sparse_mqa_fwd_multi, write_kv_bf16_multi
from tools.k_wide_residual import rmsnorm_rows

#: Candidate shortlist width for coupled draft pick (covers top-k / top-p / min-p nuclei cleanly).
COUPLED_KP = 64
#: Coupled parameter vector layout: [tau, top_k, top_p, min_p, on]
COUPLED_NPAR = 5
#: DSA k_bucket progression for MTP KV cache (0 = bypass <= topk)
_K_BUCKETS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)


def _bucket_of(vis: int, topk: int) -> int:
    if vis <= topk:
        return 0
    for b in _K_BUCKETS:
        if vis <= b:
            return b
    return ((vis + 65535) // 65536) * 65536


def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    from engine.methods.formats.expert_bank import apply_expert_activation

    return apply_expert_activation(x, "clamped_relu2", gated=False, clamp_scale=clamp_scale)


def _proj(x: torch.Tensor, w, *, f32: bool = False) -> torch.Tensor:
    """Evaluate any TandemEngine weight format (`EXL3Block`, `MXFP8Weight`, `NVFP4Block`, `Tensor`, or list)."""
    if isinstance(w, (list, tuple)):
        return torch.cat([_proj(x, p, f32=f32) for p in w], dim=-1)
    if isinstance(w, MXFP8Weight):
        y = mxfp8_linear(x, w.weight, w.scale_inv)
        return y.float() if f32 else y
    tname = type(w).__name__
    if tname == "EXL3Block":
        from tools import exl3_linear as X
        from tools import fn_kernels as FK

        if x.is_cuda and x.shape[0] == 1:
            y = FK.dense(x, w)
        elif x.is_cuda and x.shape[0] <= 32:
            y = FK.dense_rows(x, w)
        else:
            y = X.exl3_matmul(x, w)
        return y.float() if f32 else y
    if tname == "NVFP4Block":
        from tools.nvfp4_linear import nvfp4_matmul

        y = nvfp4_matmul(x, w)
        return y.float() if f32 else y
    y = F.linear(x, w if w.dtype == x.dtype else w.to(x.dtype))
    return y.float() if f32 else y


try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _ld
    from triton.language.random import philox_impl

    @triton.jit
    def _coupled_pick_minp_kernel(
        VALS,
        IDS,
        KEYS,
        PAR,
        OUT_TOK,
        OUT_PROB,
        S_STRIDE,
        KP: tl.constexpr,
    ):
        r = tl.program_id(0)
        o = tl.arange(0, KP)
        tau = tl.load(PAR + r * 5 + 0)
        top_k = tl.load(PAR + r * 5 + 1).to(tl.int32)
        top_p = tl.load(PAR + r * 5 + 2)
        min_p = tl.load(PAR + r * 5 + 3)
        on = tl.load(PAR + r * 5 + 4)

        v = tl.load(VALS + r * KP + o)
        ids = tl.load(IDS + r * KP + o)
        ninf = float("-inf")

        # Scaled logits + min_p + top_k + top_p filter matching `engine/sample.py::_filter`
        x = _ld.div_rn(v, tl.maximum(tau, 1e-6))
        mx = tl.max(x, axis=0)
        keep = x > ninf
        # min_p: keep tokens with prob >= min_p * max_prob -> x >= mx + log(min_p)
        cut_minp = tl.where(min_p > 0.0, mx + _ld.log(tl.maximum(min_p, 1e-20)), ninf)
        keep = keep & ((x >= cut_minp) | (o == 0))
        # top_k: keep ties at cut
        nk = tl.sum(keep.to(tl.int32), axis=0)
        kth = tl.sum(tl.where(o == top_k - 1, x, 0.0), axis=0)
        cut_k = tl.where((top_k > 0) & (top_k - 1 < nk), kth, ninf)
        keep = keep & (x >= cut_k)
        # top_p: keep shortest prefix crossing top_p
        xm = tl.where(keep, x, ninf)
        e = tl.where(keep, _ld.exp(xm - mx), 0.0)
        lse = mx + _ld.log(tl.maximum(tl.sum(e, axis=0), 1e-30))
        cum = tl.cumsum(tl.where(keep, _ld.exp(xm - lse), 0.0), axis=0)
        drop = (cum > top_p) & (top_p < 1.0)
        prev = tl.cumsum(drop.to(tl.int32), axis=0) - drop.to(tl.int32)
        keep = keep & ((prev == 0) | (o == 0))

        xm = tl.where(keep, x, ninf)
        e2 = tl.where(keep, _ld.exp(xm - mx), 0.0)
        logq = xm - mx - _ld.log(tl.maximum(tl.sum(e2, axis=0), 1e-30))

        # Exact target Philox Gumbel noise indexed by original full-vocab global token IDs `ids`
        key = tl.load(KEYS + r).to(tl.uint64)
        k0 = (key & 0xFFFFFFFF).to(tl.uint32)
        k1 = ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)
        j = ids.to(tl.int64)
        it = j // (4 * S_STRIDE)
        rem = j - it * (4 * S_STRIDE)
        ii = rem // S_STRIDE
        idx = rem - ii * S_STRIDE
        z0 = (o * 0).to(tl.uint32)
        o0, o1, o2, o3 = philox_impl(it.to(tl.uint32), z0, idx.to(tl.uint32), z0, k0, k1, 10)
        w = tl.where(ii == 0, o0, tl.where(ii == 1, o1, tl.where(ii == 2, o2, o3)))
        u = w.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
        u = tl.where(u == 1.0, 0.0, u)
        g = -_ld.log(-_ld.log(tl.maximum(u, 1e-20)))

        sc = tl.where(keep, logq + g, ninf)
        best = tl.max(sc, axis=0)
        i1 = tl.min(tl.where(sc == best, o, KP), axis=0)
        sc2 = tl.where(o == i1, ninf, sc)
        sec = tl.max(sc2, axis=0)
        has2 = sec > ninf
        i2 = tl.min(tl.where(sc2 == sec, o, KP), axis=0)
        i2 = tl.where(has2, i2, tl.where(i1 == 0, 1, 0))

        t1 = tl.sum(tl.where(o == i1, ids, 0), axis=0)
        t2 = tl.sum(tl.where(o == i2, ids, 0), axis=0)

        # Coupled Gumbel-margin acceptance statistic for StairCut (`STAT_MARGIN`: 1 - exp(-m / 2))
        margin = tl.where(has2, best - sec, 1e9)
        s1 = tl.where(has2, 1.0 - _ld.exp(-0.5 * margin), 1.0)
        s2 = tl.where(has2, _ld.exp(-0.5 * margin), 0.0)

        live = on != 0.0
        tl.store(OUT_TOK + r * 2 + 0, t1.to(tl.int64), mask=live)
        tl.store(OUT_TOK + r * 2 + 1, t2.to(tl.int64), mask=live)
        tl.store(OUT_PROB + r * 2 + 0, s1, mask=live)
        tl.store(OUT_PROB + r * 2 + 1, s2, mask=live)

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False


def pick_top2_or_coupled(
    logits_rv: torch.Tensor,
    hids: torch.Tensor | None,
    vocab_size: int,
    out_tok_rx2: torch.Tensor,
    out_prob_rx2: torch.Tensor,
    *,
    key_1: torch.Tensor | None = None,
    par_1x5: torch.Tensor | None = None,
    all_coupled: bool = False,
) -> None:
    """Pick `(top1, top2)` global token IDs and probabilities from `logits_rv [R, Vh]` (graph-capturable).

    When `key_1` `[R]` & `par_1x5` `[R, 5]` are given, overwrites rows with `par[:, 4] != 0` with coupled
    Philox Gumbel picks filtered by `(tau, top_k, top_p, min_p)` using global `vocab_size` IDs `hids[local_idx]`.
    When `all_coupled=True` on CUDA Triton path, skips the redundant greedy `topk(2)` pass since every row
    is overwritten by the coupled kernel.
    """
    lg = logits_rv.float()
    R = int(lg.shape[0])

    kp = min(COUPLED_KP, int(lg.shape[-1]))
    skip_greedy = (
        all_coupled
        and key_1 is not None
        and par_1x5 is not None
        and _HAVE_TRITON
        and lg.is_cuda
        and kp == COUPLED_KP
    )
    if not skip_greedy:
        mx = lg.max(dim=-1, keepdim=True).values
        z_sum = torch.exp(lg - mx).sum(dim=-1)  # [R]
        # Compute greedy top-2 with `k=2` so mixed greedy+coupled packed waves have 0-bit tie-order parity
        v2, i2 = torch.topk(lg, 2, dim=-1, sorted=True)
        t2 = hids.index_select(0, i2.reshape(-1)).view(R, 2) if hids is not None else i2.to(torch.int64)
        p2 = torch.exp(v2 - mx) / z_sum.clamp_min(1e-30).unsqueeze(-1)
        out_tok_rx2.copy_(t2)
        out_prob_rx2.copy_(p2)

    if key_1 is None or par_1x5 is None:
        return

    vk, ik = torch.topk(lg, kp, dim=-1, sorted=True)
    tk = hids.index_select(0, ik.reshape(-1)).view(R, kp) if hids is not None else ik.to(torch.int64)

    if _HAVE_TRITON and lg.is_cuda and kp == COUPLED_KP:
        from engine import keyed_noise as KN

        assert out_tok_rx2.is_contiguous() and out_prob_rx2.is_contiguous(), "out_tok/out_prob must be contiguous [R, 2]"
        S_stride, _ = KN.policy(vocab_size, lg.device)
        _coupled_pick_minp_kernel[(R,)](
            vk.contiguous(),
            tk.contiguous(),
            key_1.contiguous(),
            par_1x5.contiguous(),
            out_tok_rx2,
            out_prob_rx2,
            S_stride,
            KP=COUPLED_KP,
            num_warps=2,
        )
        return

    # CPU / fallback exact reference matching `engine/sample.py`
    for r in range(R):
        if float(par_1x5[r, 4].item()) == 0.0:
            continue
        tau = max(float(par_1x5[r, 0].item()), 1e-6)
        top_k = int(par_1x5[r, 1].item())
        top_p = float(par_1x5[r, 2].item())
        min_p = float(par_1x5[r, 3].item())
        x = vk[r] / tau
        xm = x.max()
        keep = torch.isfinite(x)
        if min_p > 0.0:
            keep &= (x >= xm + math.log(min_p)) | (torch.arange(kp, device=x.device) == 0)
        if 0 < top_k <= int(keep.sum()):
            keep &= x >= x[top_k - 1]
        if top_p < 1.0:
            lse = torch.logsumexp(x.masked_fill(~keep, float("-inf")), 0)
            cum = torch.cumsum(torch.exp(x - lse).masked_fill(~keep, 0.0), 0)
            drop = cum > top_p
            prev = torch.cumsum(drop.to(torch.int32), 0) - drop.to(torch.int32)
            keep &= (prev == 0) | (torch.arange(kp, device=x.device) == 0)
        xm_k = x.masked_fill(~keep, float("-inf"))
        logq = xm_k - torch.logsumexp(xm_k, 0)
        gen = torch.Generator(device="cpu").manual_seed(int(key_1[r].item()))
        u_full = torch.rand(vocab_size, generator=gen, dtype=torch.float32)
        u = u_full[tk[r].cpu().long()].to(x.device).clamp_min(1e-20)
        g = -torch.log(-torch.log(u))
        sc = torch.where(keep, logq + g, torch.tensor(float("-inf"), device=x.device))
        order = torch.argsort(sc, descending=True, stable=True)
        i1_idx = int(order[0].item())
        has2 = bool(torch.isfinite(sc[order[1]]).item()) if kp > 1 else False
        i2_idx = int(order[1].item()) if has2 else (1 if i1_idx == 0 else 0)
        out_tok_rx2[r, 0] = tk[r, i1_idx]
        out_tok_rx2[r, 1] = tk[r, i2_idx]
        margin = float((sc[i1_idx] - sc[i2_idx]).item()) if has2 else 1e9
        out_prob_rx2[r, 0] = (1.0 - math.exp(-0.5 * margin)) if has2 else 1.0
        out_prob_rx2[r, 1] = math.exp(-0.5 * margin) if has2 else 0.0


class _MTPChainGraph:
    """Captured CUDA graph for one `(feed_n, eff_depth, k_bucket, keyed)` sequential MTP rollout."""

    def __init__(self, head: "SequentialMTPHead", n: int, eff_depth: int, k_bucket: int, keyed: bool):
        self.head = head
        self.n = int(n)
        self.eff_depth = int(eff_depth)
        self.k_bucket = int(k_bucket)
        self.keyed = bool(keyed)
        self.graph: torch.cuda.CUDAGraph | None = None

    def capture(self) -> None:
        h = self.head
        # Shared Execution.capture acquires capture_lock.LOCK (prevents off-thread spill/disk CUDA race),
        # reuses the head's leased GraphSet stream + memory pool, warms up twice, and synchronizes cleanly.
        self.graph = h._exec.capture(
            lambda: h._run_chain_device(self.n, self.eff_depth, self.k_bucket, self.keyed),
            warmups=2,
            graph_set=h._graph_set,
        )


class SequentialMTPHead:
    """Shared 1-stream SparseMQA + Shortcut-Latent-MoE Sequential MTP head for `MTPTreeDrafter`."""

    def __init__(
        self,
        *,
        embed: torch.Tensor,
        lm_head,
        mtp_weights: dict,
        vocab_size: int,
        hidden_size: int,
        heads: int,
        head_dim: int,
        dsa_n_heads: int,
        dsa_head_dim: int,
        dsa_topk: int,
        dsa_norm_eps: float,
        rms_norm_eps: float,
        moe_topk: int,
        moe_routed_scale: float,
        moe_bias_space: str,
        activation_clamp_scale: float,
        depth: int = 3,
        cap: int = 32768,
        draft_head: tuple | None = None,
        use_graphs: bool = True,
        fn=None,
    ):
        self.fn = fn
        self.embed = embed
        self.lm_head = lm_head
        self.W = mtp_weights
        self.vocab_size = int(vocab_size)
        self.H = int(hidden_size)
        self.n_heads = int(heads)
        self.head_dim = int(head_dim)
        self.q_size = self.n_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dsa_n_heads = int(dsa_n_heads)
        self.dsa_head_dim = int(dsa_head_dim)
        self.dsa_topk = int(dsa_topk)
        self.dsa_norm_eps = float(dsa_norm_eps)
        self.rms_norm_eps = float(rms_norm_eps)
        self.moe_topk = int(moe_topk)
        self.moe_routed_scale = float(moe_routed_scale)
        self.moe_bias_space = str(moe_bias_space)
        self.clamp_scale = float(activation_clamp_scale)

        self.depth = max(1, int(depth))
        self.max_width = self.depth + 1
        self.cap = int(cap)
        self.device = embed.device
        self.dtype = embed.dtype
        self.use_graphs = bool(use_graphs and self.device.type == "cuda")

        # Optional reduced-vocab NVFP4 draft head (`(NVFP4Block, hids [Vh])`)
        self.draft_head = draft_head[0] if draft_head is not None else None
        self.draft_hids = draft_head[1].to(device=self.device, dtype=torch.int64).contiguous() if draft_head is not None else None

        # MTP layer state: BF16 K/V (`fp8_kv_cache=False`) + FP8 DSA indexer K cache
        # Reserve `cap + 2 * depth + 12` slots so rollout + per-slot padded scratch indices never OOB or race
        alloc_cap = self.cap + 2 * self.depth + 12
        self.k_cache = torch.zeros((alloc_cap, self.head_dim), dtype=self.dtype, device=self.device)
        self.v_cache = torch.zeros((alloc_cap, self.head_dim), dtype=self.dtype, device=self.device)
        self.ik_cache = torch.zeros((alloc_cap, self.dsa_head_dim), dtype=torch.uint8, device=self.device)
        self.iks_cache = torch.zeros((alloc_cap,), dtype=torch.float32, device=self.device)

        self.st = type("SequentialMTPState", (), {"length": 0})()
        self.captures = 0
        self.keyed = None
        self._graphs: dict[tuple[int, int, int, bool], _MTPChainGraph] = {}
        self._graph_set = None
        self._exec = None
        if self.use_graphs:
            from engine.methods import execution as _exec_mod
            from engine.models.graph_set import GraphSet

            self._graph_set = GraphSet()
            self._exec = _exec_mod.bind(self.device)
        self._n = 0
        self._last_eff_depth = self.depth
        self._pack_in = None
        self._pack_ev = None
        self._pack_out = None
        self._last_par = None

        # Static graph-safe persistent staging & output buffers (single async H2D copy per lone launch)
        max_feed = self.depth + 1
        self._max_feed = max_feed
        self._buf_rows = torch.zeros((max_feed, self.H), dtype=self.dtype, device=self.device)
        self._rel_feed = torch.arange(max_feed, dtype=torch.int64, device=self.device)
        self._rel_step = torch.arange(self.depth, dtype=torch.int64, device=self.device)
        pin = self.device.type == "cuda"
        # Packed int64 staging layout: [pos0, nexts[0..max_feed-1], keys[0..depth-1]]
        self._stage_i64_h = torch.zeros((1 + max_feed + self.depth,), dtype=torch.int64, pin_memory=pin)
        self._stage_i64_d = torch.zeros((1 + max_feed + self.depth,), dtype=torch.int64, device=self.device)
        self._stage_par_h = torch.zeros((COUPLED_NPAR,), dtype=torch.float32, pin_memory=pin)
        self._stage_par_d = torch.zeros((1, COUPLED_NPAR), dtype=torch.float32, device=self.device)
        self._buf_tok = torch.zeros((self.depth, 2), dtype=torch.int64, device=self.device)
        self._buf_prob = torch.zeros((self.depth, 2), dtype=torch.float32, device=self.device)

        self._tok_h = torch.zeros((self.depth, 2), dtype=torch.int64, pin_memory=pin)
        self._prob_h = torch.zeros((self.depth, 2), dtype=torch.float32, pin_memory=pin)

    def fixed_width(self, lanes: int) -> int | None:
        """Optional declarative fixed tree width per active lane count from `fn._joint_policy['fixed_widths']`."""
        jpol = getattr(self.fn, "_joint_policy", None) if self.fn is not None else None
        if not isinstance(jpol, dict):
            return None
        fw = jpol.get("fixed_widths")
        if callable(fw):
            w = fw(int(lanes))
            return int(w) if w is not None else None
        if isinstance(fw, dict):
            w = fw.get(int(lanes))
            return int(w) if w is not None else None
        return None

    # --- MTPTreeDrafter protocol -----------------------------------------------------------------
    def reset(self) -> None:
        if self.device.type == "cuda" and self._pack_ev is not None:
            self._pack_ev.synchronize()
        self.st.length = 0
        self._n = 0
        self._pack_in = None
        self._pack_ev = None
        self._pack_out = None

    def views(self) -> list:
        """Position-indexed KV & DSA indexer caches for prefix/resident/disk caching (`(tensor, token_axis)`)."""
        return [
            (self.k_cache[: self.cap], 0),
            (self.v_cache[: self.cap], 0),
            (self.ik_cache[: self.cap], 0),
            (self.iks_cache[: self.cap], 0),
        ]

    def resume(self, n: int) -> None:
        self.st.length = int(n)

    def keyed_for(self, sampler, start: int):
        """Stage Gumbel noise keys & filter parameters (`tau, top_k, top_p, min_p`) for coupled sampling."""
        if sampler is None or getattr(sampler, "seed", None) is None or float(getattr(sampler, "temperature", 0.0)) <= 0.0:
            return None
        seed = int(sampler.seed)
        keys = [_sample_key(seed, int(start) + d) for d in range(self.depth)]
        tau = float(getattr(sampler, "temperature", 1.0))
        top_k = float(getattr(sampler, "top_k", 0) or 0)
        top_p = float(getattr(sampler, "top_p", 1.0) or 1.0)
        min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
        return keys, (tau, top_k, top_p, min_p, 1.0)

    def _lone_eff_depth(self) -> int:
        fw = self.fixed_width(1)
        if fw is not None and fw >= 2:
            return min(self.depth, fw - 1)
        return self.depth

    def capture_all(self) -> None:
        if not self.use_graphs:
            return
        eff_d = self._lone_eff_depth()
        k_b = _bucket_of(self.st.length + eff_d + 2, self.dsa_topk)
        for n in range(1, eff_d + 2):
            for keyed in (False, True):
                gk = (n, eff_d, k_b, keyed)
                if gk not in self._graphs:
                    self._stage_dummy(n)
                    g = _MTPChainGraph(self, n, eff_d, k_b, keyed)
                    g.capture()
                    self._graphs[gk] = g
                    self.captures += 1

    def _stage_dummy(self, n: int) -> None:
        self._buf_rows[:n].zero_()
        self._stage_i64_h.zero_()
        self._stage_i64_d.zero_()
        self._stage_par_h.zero_()
        self._stage_par_h[0] = 1.0
        self._stage_par_h[2] = 1.0
        self._stage_par_d[0].copy_(self._stage_par_h)
        self._last_par = None

    # --- Core 1-layer forward --------------------------------------------------------------------
    def _layer_step(
        self,
        tok_ids: torch.Tensor,
        h_in: torch.Tensor,
        slots: torch.Tensor,
        ctl: torch.Tensor | None,
        k_bucket: int,
        *,
        is_chunk: bool = False,
        chunk_start: int = 0,
        last_only: bool = False,
    ) -> torch.Tensor:
        """Exact 1-stream Sequential MTP layer (`[M]` tok_ids + `[M, H]` hidden -> `[M_out, H]` post-`mtp_norm`).

        When `last_only=True` (and `not is_chunk`), updates KV/DSA caches for all `M` rows then computes
        attention + MoE + shared FFN + norm ONLY for the final row `M-1` (exact for 1-layer MTP).
        """
        W = self.W
        M = int(h_in.shape[0])

        # 1. Megatron MTP fusion: RMSNorm(embed) || RMSNorm(hidden) -> mtp_linear
        e = rmsnorm_rows(self.embed.index_select(0, tok_ids), W["mtp_norm_e"], self.rms_norm_eps)
        hn = rmsnorm_rows(h_in, W["mtp_norm_h"], self.rms_norm_eps)
        x = _proj(torch.cat((e, hn), dim=-1), W["mtp_linear"])
        residual = x

        # 2. Pre-attention norm + shortcut capture
        normed_attn = rmsnorm_rows(residual, W["attn_norm"], self.rms_norm_eps)
        shortcut_in = residual

        # 3. NoPE Sparse MQA (BF16 KV cache + FP8 DSA indexer): write K/V/IK for all M rows
        qkv = _proj(normed_attn, W["smqa_qkv"])
        q = qkv[:, : self.q_size].view(M, self.n_heads, self.head_dim)
        k = qkv[:, self.q_size : self.q_size + self.head_dim]
        v = qkv[:, self.q_size + self.head_dim : self.q_size + 2 * self.head_dim]

        k_raw = _proj(normed_attn, W["idx_wk"])
        dsa_write_k_cache(
            k_raw,
            W["idx_k_norm_w"],
            W["idx_k_norm_b"],
            self.dsa_norm_eps,
            self.ik_cache,
            self.iks_cache,
            slots,
        )
        self.k_cache.index_copy_(0, slots, k.to(self.k_cache.dtype))
        self.v_cache.index_copy_(0, slots, v.to(self.v_cache.dtype))

        # Narrow to final query row only when `last_only=True` (skips discarded attention/MoE/FFN rows!)
        if last_only and not is_chunk and M > 1:
            q = q[-1:]
            residual = residual[-1:]
            shortcut_in = shortcut_in[-1:]
            normed_attn = normed_attn[-1:]
            ctl = ctl[-1:]
            M = 1

        # DSA indexer query/weights (bypassed completely on short contexts `k_bucket == 0`)
        if is_chunk or k_bucket != 0:
            q_idx_in = layernorm_rows(normed_attn, W["idx_q_in_w"], W["idx_q_in_b"], self.dsa_norm_eps)
            q_raw = _proj(q_idx_in, W["idx_wq_b"])
            w_raw = _proj(normed_attn, W["idx_weights_proj"])
            q_u8, w_eff = dsa_prep_q(q_raw, w_raw, self.dsa_n_heads, self.dsa_head_dim)
        else:
            q_u8, w_eff = None, None

        if is_chunk:
            topk_idx = dsa_select_chunk(q_u8, w_eff, self.ik_cache, self.iks_cache, chunk_start, self.dsa_topk)
        else:
            topk_idx = dsa_select_rows(
                q_u8,
                w_eff,
                self.ik_cache,
                self.iks_cache,
                ctl,
                None,
                self.dsa_topk,
                k_bucket=k_bucket,
            )

        ao = sparse_mqa_fwd(q, self.k_cache, self.v_cache, topk_idx, scaling=self.scaling, fp8=False)
        attn_out = _proj(ao.reshape(M, self.q_size), W["smqa_wo"])
        residual = (residual.float() + attn_out.float()).to(self.dtype)

        # 4. Shortcut Latent MoE + Shared FFN
        normed_ffn = rmsnorm_rows(residual, W["ffn_norm"], self.rms_norm_eps)
        routed_in = rmsnorm_rows(shortcut_in, W["sc_norm"], self.rms_norm_eps)

        r_logits = _proj(routed_in, W["moe_gate"], f32=True)
        ids, wts = sigmoid_bias_topk(
            r_logits,
            W["moe_router_bias"],
            self.moe_topk,
            routed_scale=self.moe_routed_scale,
            bias_space=self.moe_bias_space,
        )
        z = _proj(routed_in, W["moe_down"])
        bank: MXFP4MoEBank = W["moe_bank"]
        if is_chunk and M > 64:
            yd = mxfp4_moe_chunk(z, ids, bank, activation="clamped_relu2", clamp_scale=self.clamp_scale)
        else:
            yd = mxfp4_moe_rows(z, ids, bank, activation="clamped_relu2", clamp_scale=self.clamp_scale)
        comb = (yd.view(M, self.moe_topk, -1) * wts.float().unsqueeze(-1)).sum(dim=1).to(self.dtype)
        routed_out = _proj(rmsnorm_rows(comb, W["moe_latent_norm"], self.rms_norm_eps), W["moe_up"])

        sh_h = _clamped_relu2(_proj(normed_ffn, W["shared_w1"]), self.clamp_scale)
        shared_out = _proj(sh_h, W["shared_w2"])
        residual = (residual.float() + routed_out.float() + shared_out.float()).to(self.dtype)

        # 5. Final MTP RMSNorm
        return rmsnorm_rows(residual, W["mtp_norm"], self.rms_norm_eps)

    def _head_logits(self, h_1xH: torch.Tensor) -> torch.Tensor:
        if self.draft_head is not None:
            return _proj(h_1xH, self.draft_head, f32=True)
        return _proj(h_1xH, self.lm_head, f32=True)

    def _run_chain_device(self, n: int, eff_depth: int, k_bucket: int, keyed: bool) -> None:
        """Pure device-side feed(`n`) + sequential `eff_depth` rollout (CUDA-graph capturable)."""
        pos0_d = self._stage_i64_d[0]
        nexts_d = self._stage_i64_d[1 : 1 + n]
        feed_slots = pos0_d + self._rel_feed[:n]
        feed_ctl = (feed_slots + 1).to(torch.int32).unsqueeze(1).expand(n, 2)
        step_slots = (pos0_d + n + self._rel_step[:eff_depth]).unsqueeze(1)
        step_ctl = (step_slots + 1).to(torch.int32).unsqueeze(2).expand(eff_depth, 1, 2)
        keys_off = 1 + self._max_feed
        keys_d = self._stage_i64_d[keys_off : keys_off + eff_depth]

        # Step 0: feed `n` rows (`n >= 1`) into MTP KV/indexer cache; compute attention+MoE+FFN ONLY for row `n-1`
        h_cur = self._layer_step(
            nexts_d,
            self._buf_rows[:n],
            feed_slots,
            feed_ctl,
            k_bucket,
            is_chunk=False,
            last_only=True,
        )
        for d in range(eff_depth):
            lg = self._head_logits(h_cur)
            pick_top2_or_coupled(
                lg,
                self.draft_hids,
                self.vocab_size,
                self._buf_tok[d : d + 1],
                self._buf_prob[d : d + 1],
                key_1=keys_d[d : d + 1] if keyed else None,
                par_1x5=self._stage_par_d if keyed else None,
                all_coupled=keyed,
            )
            if d + 1 < eff_depth:
                tok_next = self._buf_tok[d : d + 1, 0]
                h_cur = self._layer_step(
                    tok_next,
                    h_cur,
                    step_slots[d],
                    step_ctl[d],
                    k_bucket,
                    is_chunk=False,
                )
        self._tok_h[:eff_depth].copy_(self._buf_tok[:eff_depth], non_blocking=True)
        self._prob_h[:eff_depth].copy_(self._buf_prob[:eff_depth], non_blocking=True)

    def _prime_kv_chunk(self, tok_ids: torch.Tensor, h_in: torch.Tensor, slots: torch.Tensor) -> None:
        """Exact KV/DSA-only prime for 1-layer Sequential MTP (0-bit identical cache, skips discarded FFN/MoE)."""
        W = self.W
        e = rmsnorm_rows(self.embed.index_select(0, tok_ids), W["mtp_norm_e"], self.rms_norm_eps)
        hn = rmsnorm_rows(h_in, W["mtp_norm_h"], self.rms_norm_eps)
        x = _proj(torch.cat((e, hn), dim=-1), W["mtp_linear"])
        normed_attn = rmsnorm_rows(x, W["attn_norm"], self.rms_norm_eps)

        # Write SMQA K/V cache (skip Q computation when smqa_qkv is a list of [wq, wk, wv] or slice k,v)
        smqa_qkv = W["smqa_qkv"]
        if isinstance(smqa_qkv, (list, tuple)) and len(smqa_qkv) == 3:
            k = _proj(normed_attn, smqa_qkv[1])
            v = _proj(normed_attn, smqa_qkv[2])
        else:
            qkv = _proj(normed_attn, smqa_qkv)
            k = qkv[:, self.q_size : self.q_size + self.head_dim]
            v = qkv[:, self.q_size + self.head_dim : self.q_size + 2 * self.head_dim]

        k_raw = _proj(normed_attn, W["idx_wk"])
        dsa_write_k_cache(
            k_raw,
            W["idx_k_norm_w"],
            W["idx_k_norm_b"],
            self.dsa_norm_eps,
            self.ik_cache,
            self.iks_cache,
            slots,
        )
        self.k_cache.index_copy_(0, slots, k.to(self.k_cache.dtype))
        self.v_cache.index_copy_(0, slots, v.to(self.v_cache.dtype))

    @torch.no_grad()
    def prime(self, rows: torch.Tensor, nexts: list[int]) -> None:
        """Feed backlog rows `[N, H]` paired with `nexts` into MTP KV/indexer cache in chunks."""
        total = len(nexts)
        if total == 0:
            return
        rows_d = rows.reshape(total, self.H).to(device=self.device, dtype=self.dtype)
        toks_d = torch.tensor(nexts, dtype=torch.int64, device=self.device)
        chunk = 4096
        pos = int(self.st.length)
        for a in range(0, total, chunk):
            b = min(total, a + chunk)
            m = b - a
            slots = torch.arange(pos, pos + m, dtype=torch.int64, device=self.device)
            self._prime_kv_chunk(toks_d[a:b], rows_d[a:b], slots)
            pos += m
        self.st.length = pos

    @staticmethod
    def _layer_step_packed(
        heads: list["SequentialMTPHead"],
        tok_ids: torch.Tensor,
        h_in: torch.Tensor,
        slices: list[slice],
        slots_list: list[torch.Tensor],
        ctl_list: list[torch.Tensor],
        k_buckets: list[int],
        *,
        last_idx: torch.Tensor | None = None,
        last_ctl_list: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Batched 1-stream MTP step reading shared weights ONCE across all active lanes.

        When `last_idx` (`[E]`) is given, writes KV & DSA indexer caches for all `M` feed rows, then
        narrows to ONLY the `E` final rows (`1` per lane) before attention, `smqa_wo`, `MoE` (2-3x fewer
        routed experts!), shared FFN, and `mtp_norm`.
        """
        h0 = heads[0]
        W = h0.W
        M = int(h_in.shape[0])
        E = len(heads)

        # 1. Megatron MTP fusion across all feed rows
        e = rmsnorm_rows(h0.embed.index_select(0, tok_ids), W["mtp_norm_e"], h0.rms_norm_eps)
        hn = rmsnorm_rows(h_in, W["mtp_norm_h"], h0.rms_norm_eps)
        x = _proj(torch.cat((e, hn), dim=-1), W["mtp_linear"])
        residual = x

        # 2. Pre-attention norm + shared QKV/IK projections across all feed rows
        normed_attn = rmsnorm_rows(residual, W["attn_norm"], h0.rms_norm_eps)
        shortcut_in = residual
        qkv = _proj(normed_attn, W["smqa_qkv"])
        q_all = qkv[:, : h0.q_size].view(M, h0.n_heads, h0.head_dim)
        k_all = qkv[:, h0.q_size : h0.q_size + h0.head_dim]
        v_all = qkv[:, h0.q_size + h0.head_dim : h0.q_size + 2 * h0.head_dim]
        k_raw = _proj(normed_attn, W["idx_wk"])

        # 3a. Per-lane KV/DSA cache writes for ALL feed rows (fused Ptr8 multi-lane when uniform E<=8!)
        ik_caches = [h.ik_cache for h in heads]
        iks_caches = [h.iks_cache for h in heads]
        k_caches = [h.k_cache for h in heads]
        v_caches = [h.v_cache for h in heads]
        if not dsa_write_k_cache_multi(k_raw, W["idx_k_norm_w"], W["idx_k_norm_b"], h0.dsa_norm_eps, ik_caches, iks_caches, slots_list):
            for h, sl, slots in zip(heads, slices, slots_list):
                dsa_write_k_cache(
                    k_raw[sl],
                    W["idx_k_norm_w"],
                    W["idx_k_norm_b"],
                    h0.dsa_norm_eps,
                    h.ik_cache,
                    h.iks_cache,
                    slots,
                )
        if not write_kv_bf16_multi(k_all, v_all, k_caches, v_caches, slots_list):
            for h, sl, slots in zip(heads, slices, slots_list):
                h.k_cache.index_copy_(0, slots, k_all[sl].to(h.k_cache.dtype))
                h.v_cache.index_copy_(0, slots, v_all[sl].to(h.v_cache.dtype))

        # 3b. Narrow to ONLY the E final query rows when feeding multi-row histories!
        if last_idx is not None:
            q_all = q_all.index_select(0, last_idx)
            residual = residual.index_select(0, last_idx)
            shortcut_in = residual
            normed_attn = normed_attn.index_select(0, last_idx)
            q_slices = [slice(i, i + 1) for i in range(E)]
            q_ctls = last_ctl_list
            M_q = E
        else:
            q_slices = slices
            q_ctls = ctl_list
            M_q = M

        # Short-context DSA bypass (`k_bucket == 0` for all lanes): skip unused Q/weights projections!
        if all(kb == 0 for kb in k_buckets):
            q_u8, w_eff = None, None
        else:
            q_idx_in = layernorm_rows(normed_attn, W["idx_q_in_w"], W["idx_q_in_b"], h0.dsa_norm_eps)
            q_raw = _proj(q_idx_in, W["idx_wq_b"])
            w_raw = _proj(normed_attn, W["idx_weights_proj"])
            q_u8, w_eff = dsa_prep_q(q_raw, w_raw, h0.dsa_n_heads, h0.dsa_head_dim)

        # 3c. Per-lane DSA selection & sparse MQA over the `M_q` active query rows (fused Ptr8 when uniform E<=8!)
        ao = None
        if q_u8 is None and 1 < E <= 8:
            topk_all = dsa_bypass_rows_multi(q_ctls, [None] * E, h0.dsa_topk)
            if topk_all is not None:
                ao = sparse_mqa_fwd_multi(q_all, k_caches, v_caches, topk_all, scaling=h0.scaling, fp8=False)
        if ao is None:
            ao = torch.empty((M_q, h0.n_heads, h0.head_dim), dtype=h0.dtype, device=h0.device)
            for h, qsl, qctl, kb in zip(heads, q_slices, q_ctls, k_buckets):
                topk_idx = dsa_select_rows(
                    None if q_u8 is None else q_u8[qsl],
                    None if w_eff is None else w_eff[qsl],
                    h.ik_cache,
                    h.iks_cache,
                    qctl,
                    None,
                    h0.dsa_topk,
                    k_bucket=kb,
                )
                ao[qsl] = sparse_mqa_fwd(q_all[qsl], h.k_cache, h.v_cache, topk_idx, scaling=h0.scaling, fp8=False)

        attn_out = _proj(ao.reshape(M_q, h0.q_size), W["smqa_wo"])
        residual = (residual.float() + attn_out.float()).to(h0.dtype)

        # 4. Shared Shortcut Latent MoE + Shared FFN across ONLY `M_q` rows!
        normed_ffn = rmsnorm_rows(residual, W["ffn_norm"], h0.rms_norm_eps)
        routed_in = rmsnorm_rows(shortcut_in, W["sc_norm"], h0.rms_norm_eps)
        r_logits = _proj(routed_in, W["moe_gate"], f32=True)
        ids, wts = sigmoid_bias_topk(
            r_logits,
            W["moe_router_bias"],
            h0.moe_topk,
            routed_scale=h0.moe_routed_scale,
            bias_space=h0.moe_bias_space,
        )
        z = _proj(routed_in, W["moe_down"])
        bank: MXFP4MoEBank = W["moe_bank"]
        yd = mxfp4_moe_rows(z, ids, bank, activation="clamped_relu2", clamp_scale=h0.clamp_scale)
        comb = (yd.view(M_q, h0.moe_topk, -1) * wts.float().unsqueeze(-1)).sum(dim=1).to(h0.dtype)
        routed_out = _proj(rmsnorm_rows(comb, W["moe_latent_norm"], h0.rms_norm_eps), W["moe_up"])

        sh_h = _clamped_relu2(_proj(normed_ffn, W["shared_w1"]), h0.clamp_scale)
        shared_out = _proj(sh_h, W["shared_w2"])
        residual = (residual.float() + routed_out.float() + shared_out.float()).to(h0.dtype)

        # 5. Final MTP RMSNorm
        return rmsnorm_rows(residual, W["mtp_norm"], h0.rms_norm_eps)

    @torch.no_grad()
    def launch(self, rows: torch.Tensor, nexts: list[int]) -> None:
        """Stage feed rows `[n, H]` + `nexts`; joins round runner's packed draft when active, else runs lone graph."""
        from engine.methods import draft_meet

        n = len(nexts)
        assert 1 <= n <= self.depth + 1, f"SequentialMTPHead feed n={n} exceeds depth+1={self.depth + 1}"
        if draft_meet.MEET is not None and self.fn is not None and draft_meet.MEET(self):
            self._pack_in = (rows, list(nexts), self.keyed)
            self._n = n
            return
        self._launch_lone(rows, nexts, self.keyed)

    @torch.no_grad()
    def _launch_lone(self, rows: torch.Tensor, nexts: list[int], kd) -> None:
        n = len(nexts)
        pos0 = int(self.st.length)
        eff_depth = self._lone_eff_depth()
        max_vis = pos0 + n + eff_depth
        k_bucket = _bucket_of(max_vis, self.dsa_topk)
        is_keyed = kd is not None

        # Zero-alloc persistent staging: 1 D2D row copy + 1 tiny pinned int64 H2D copy (slots/ctl derived inside graph!)
        r_view = rows.reshape(n, self.H)
        if r_view.device != self.device or r_view.dtype != self.dtype:
            r_view = r_view.to(device=self.device, dtype=self.dtype)
        self._buf_rows[:n].copy_(r_view, non_blocking=True)

        sh = self._stage_i64_h
        sh[0] = pos0
        for i in range(n):
            sh[1 + i] = int(nexts[i])
        if is_keyed:
            keys, par = kd
            koff = 1 + self._max_feed
            for d in range(eff_depth):
                sh[koff + d] = int(keys[d])
            if par != self._last_par:
                ph = self._stage_par_h
                for j in range(COUPLED_NPAR):
                    ph[j] = float(par[j])
                self._stage_par_d[0].copy_(ph, non_blocking=True)
                self._last_par = par
        self._stage_i64_d.copy_(sh, non_blocking=True)

        self._n = n
        self._last_eff_depth = eff_depth
        self._pack_ev = None
        self._pack_out = None
        if self.use_graphs:
            gk = (n, eff_depth, k_bucket, is_keyed)
            g = self._graphs.get(gk)
            if g is None:
                g = _MTPChainGraph(self, n, eff_depth, k_bucket, is_keyed)
                g.capture()
                self._graphs[gk] = g
                self.captures += 1
            g.graph.replay()
        else:
            self._run_chain_device(n, eff_depth, k_bucket, is_keyed)

    @staticmethod
    def _get_packed_graph(
        heads: list["SequentialMTPHead"],
        n_pad: int,
        eff_depth: int,
        k_buckets: list[int],
        any_keyed: bool,
        all_coupled: bool,
    ):
        """Fetch or capture a shared CUDA graph for packed multi-lane MTP rollout."""
        from engine import capture_lock
        from engine.models.graph_set import GraphSet

        h0 = heads[0]
        E = len(heads)
        dev, dt = h0.device, h0.dtype
        cache = h0.fn.__dict__.setdefault("_mtp_pack_graphs", {})
        pack_gs = h0.fn.__dict__.get("_mtp_pack_graph_set")
        if pack_gs is None:
            pack_gs = h0.fn.__dict__["_mtp_pack_graph_set"] = GraphSet()
        gk = (tuple(id(h) for h in heads), n_pad, eff_depth, tuple(k_buckets), bool(any_keyed), bool(all_coupled))
        entry = cache.get(gk)
        if entry is not None:
            pack_gs.used()
            return entry
        if len(cache) >= 64:
            with capture_lock.GUARD:
                pack_gs.drop([e["graph"] for e in cache.values()])
                cache.clear()
                h0._exec.trim()
                capture_lock.graphs_reset()

        M_feed = E * n_pad
        s_d = max(eff_depth - 1, 0)
        # Packed int64 layout: [nexts(M_feed), feed_slots(M_feed), feed_vis(M_feed), last_idx(E),
        #                       step_slots(E*s_d), step_vis(E*s_d), keys(eff_depth*E)]
        off_fslots = M_feed
        off_fvis = 2 * M_feed
        off_last = 3 * M_feed
        off_sslots = off_last + E
        off_svis = off_sslots + E * s_d
        off_keys = off_svis + E * s_d
        tot_i64 = off_keys + eff_depth * E

        rows_d = torch.zeros((M_feed, h0.H), dtype=dt, device=dev)
        stage_i64_h = torch.zeros((tot_i64,), dtype=torch.int64, pin_memory=True)
        stage_i64_d = torch.zeros((tot_i64,), dtype=torch.int64, device=dev)
        par_h = torch.zeros((E, COUPLED_NPAR), dtype=torch.float32, pin_memory=True)
        par_h[:, 0] = 1.0
        par_h[:, 2] = 1.0
        par_h[:, 4] = 1.0 if all_coupled else 0.0
        par_d = torch.zeros((E, COUPLED_NPAR), dtype=torch.float32, device=dev)
        par_d.copy_(par_h)
        out_tok_d = torch.zeros((eff_depth, E, 2), dtype=torch.int64, device=dev)
        out_prob_d = torch.zeros((eff_depth, E, 2), dtype=torch.float32, device=dev)
        out_tok_h = torch.zeros((E, eff_depth, 2), dtype=torch.int64, pin_memory=True)
        out_prob_h = torch.zeros((E, eff_depth, 2), dtype=torch.float32, pin_memory=True)

        # Initialize safe dummy staging indices before warmup/capture (unique per-slot scratch indices, zero write races)
        for i, h in enumerate(heads):
            sc_base = h.cap + h.depth + 4
            for k_i in range(n_pad):
                idx = i * n_pad + k_i
                stage_i64_h[off_fslots + idx] = sc_base + k_i
                stage_i64_h[off_fvis + idx] = 1
            stage_i64_h[off_last + i] = i * n_pad
            for d_i in range(s_d):
                stage_i64_h[off_sslots + i * s_d + d_i] = sc_base + d_i
                stage_i64_h[off_svis + i * s_d + d_i] = 1
        stage_i64_d.copy_(stage_i64_h)

        slices = [slice(i * n_pad, (i + 1) * n_pad) for i in range(E)]
        unit_slices = [slice(i, i + 1) for i in range(E)]
        nexts_d = stage_i64_d[0:M_feed]
        fslots_d = stage_i64_d[off_fslots:off_fvis]
        fvis_d = stage_i64_d[off_fvis:off_last]
        last_d = stage_i64_d[off_last:off_sslots]
        sslots_d = stage_i64_d[off_sslots:off_svis].view(E, s_d) if s_d > 0 else None
        svis_d = stage_i64_d[off_svis:off_keys].view(E, s_d) if s_d > 0 else None
        keys_d = stage_i64_d[off_keys:tot_i64].view(eff_depth, E)

        def run_device():
            fctl_d = fvis_d.to(torch.int32).unsqueeze(1).expand(M_feed, 2)
            slots_list = [fslots_d[sl] for sl in slices]
            ctl_list = [fctl_d[sl] for sl in slices]
            if n_pad > 1:
                last_ctl_d = fctl_d.index_select(0, last_d)
                last_ctl_list = [last_ctl_d[i : i + 1] for i in range(E)]
                h_cur = SequentialMTPHead._layer_step_packed(
                    heads, nexts_d, rows_d, slices, slots_list, ctl_list, k_buckets,
                    last_idx=last_d, last_ctl_list=last_ctl_list,
                )
            else:
                h_cur = SequentialMTPHead._layer_step_packed(
                    heads, nexts_d, rows_d, slices, slots_list, ctl_list, k_buckets
                )
            sctl_d = svis_d.to(torch.int32).unsqueeze(2).expand(E, s_d, 2) if s_d > 0 else None
            for d in range(eff_depth):
                lg = h0._head_logits(h_cur)
                pick_top2_or_coupled(
                    lg,
                    h0.draft_hids,
                    h0.vocab_size,
                    out_tok_d[d],
                    out_prob_d[d],
                    key_1=keys_d[d] if any_keyed else None,
                    par_1x5=par_d if any_keyed else None,
                    all_coupled=all_coupled,
                )
                if d + 1 < eff_depth:
                    step_slots = [sslots_d[i, d : d + 1] for i in range(E)]
                    step_ctls = [sctl_d[i, d : d + 1] for i in range(E)]
                    h_cur = SequentialMTPHead._layer_step_packed(
                        heads, out_tok_d[d, :, 0], h_cur, unit_slices, step_slots, step_ctls, k_buckets
                    )
            out_tok_h.copy_(out_tok_d.transpose(0, 1).contiguous(), non_blocking=True)
            out_prob_h.copy_(out_prob_d.transpose(0, 1).contiguous(), non_blocking=True)

        graph = h0._exec.capture(run_device, warmups=2, graph_set=pack_gs)
        pack_gs.used()
        h0.captures += 1
        entry = {
            "graph": graph,
            "rows_d": rows_d,
            "stage_i64_h": stage_i64_h,
            "stage_i64_d": stage_i64_d,
            "par_h": par_h,
            "par_d": par_d,
            "out_tok_d": out_tok_d,
            "out_prob_d": out_prob_d,
            "out_tok_h": out_tok_h,
            "out_prob_h": out_prob_h,
            "offsets": (off_fslots, off_fvis, off_last, off_sslots, off_svis, off_keys, s_d),
            "ev": torch.cuda.Event(),
            "last_par": None,
            "recorded": False,
        }
        cache[gk] = entry
        return entry

    @staticmethod
    @torch.no_grad()
    def run_packed(heads: list["SequentialMTPHead"]) -> None:
        """SPD-235: execute all active lanes' sequential MTP drafts together, reading shared weights once."""
        if not heads:
            return
        if len(heads) == 1 or len({h.depth for h in heads}) != 1:
            for h in heads:
                pack = h._pack_in
                h._pack_in = None
                if pack is not None:
                    h._launch_lone(*pack)
            return

        # Canonical ordering by head identity eliminates E! duplicate packed CUDA graphs across lane permutations.
        heads = sorted(heads, key=id)
        h0 = heads[0]
        dev, dt = h0.device, h0.dtype
        depth = h0.depth
        E = len(heads)
        eff_depth = depth
        jpol = getattr(h0.fn, "_joint_policy", None) if h0.fn is not None else None
        if isinstance(jpol, dict):
            max_r = int(jpol.get("max_rows", 32))
            tcap = jpol.get("tree_cap")
            cap_e = int(tcap(E, max_r)) if callable(tcap) else None
            if cap_e is None:
                shares = jpol.get("shares") or {}
                if E in shares:
                    cap_e = int(shares[E])
            if cap_e is not None and cap_e >= 2:
                eff_depth = min(depth, cap_e - 1)

        packs = []
        k_buckets = []
        max_n = 1
        any_keyed = False
        for h in heads:
            rows, nexts, kd = h._pack_in
            h._pack_in = None
            n = len(nexts)
            if n > max_n:
                max_n = n
            if kd is not None:
                any_keyed = True
            pos0 = int(h.st.length)
            k_buckets.append(_bucket_of(pos0 + n + eff_depth, h.dsa_topk))
            packs.append((h, rows, nexts, kd, n, pos0))

        # Fast CUDA-graphed packed rollout: exact `n_pad = max_n` + last-query-only feed + 1 pinned int64 H2D + 1 event!
        all_coupled = any_keyed and all(kd is not None for _, _, _, kd, _, _ in packs)
        if dev.type == "cuda" and h0.use_graphs and h0._exec is not None and max_n <= depth + 1:
            n_pad = max_n
            entry = SequentialMTPHead._get_packed_graph(heads, n_pad, eff_depth, k_buckets, any_keyed, all_coupled)
            if entry["recorded"]:
                entry["ev"].synchronize()
            off_fslots, off_fvis, off_last, off_sslots, off_svis, off_keys, s_d = entry["offsets"]
            sh = entry["stage_i64_h"]
            rows_d = entry["rows_d"]
            par_sig = [] if any_keyed else None
            for i, (h, rows, nexts, kd, n, pos0) in enumerate(packs):
                r_v = rows.reshape(n, h.H)
                if r_v.device != dev or r_v.dtype != dt:
                    r_v = r_v.to(device=dev, dtype=dt)
                base = i * n_pad
                rows_d[base : base + n].copy_(r_v, non_blocking=True)
                sc_base = h.cap + h.depth + 4
                for k_i in range(n):
                    sh[base + k_i] = int(nexts[k_i])
                    sh[off_fslots + base + k_i] = pos0 + k_i
                    sh[off_fvis + base + k_i] = pos0 + k_i + 1
                for k_i in range(n, n_pad):
                    sh[base + k_i] = 0
                    sh[off_fslots + base + k_i] = sc_base + k_i
                    sh[off_fvis + base + k_i] = 1
                sh[off_last + i] = base + n - 1
                for d_i in range(s_d):
                    sh[off_sslots + i * s_d + d_i] = pos0 + n + d_i
                    sh[off_svis + i * s_d + d_i] = pos0 + n + d_i + 1
                if any_keyed:
                    if kd is not None:
                        keys_i, par_i = kd
                        for d in range(eff_depth):
                            sh[off_keys + d * E + i] = int(keys_i[d])
                        par_sig.append(tuple(float(v) for v in par_i))
                    else:
                        for d in range(eff_depth):
                            sh[off_keys + d * E + i] = 0
                        par_sig.append((1.0, 0.0, 1.0, 0.0, 0.0))
            entry["stage_i64_d"].copy_(sh, non_blocking=True)
            if any_keyed:
                pt = tuple(par_sig)
                if pt != entry["last_par"]:
                    ph = entry["par_h"]
                    for i, pv in enumerate(pt):
                        for j in range(COUPLED_NPAR):
                            ph[i, j] = pv[j]
                    entry["par_d"].copy_(ph, non_blocking=True)
                    entry["last_par"] = pt
            entry["graph"].replay()
            ev = entry["ev"]
            ev.record(torch.cuda.current_stream(dev))
            entry["recorded"] = True
            ot, op = entry["out_tok_h"], entry["out_prob_h"]
            for i, h in enumerate(heads):
                h._last_eff_depth = eff_depth
                h._pack_ev = ev
                h._pack_out = (ot[i], op[i])
            return

        rows_parts, nexts_all = [], []
        slices, last_idx, kds = [], [], []
        feed_slots_host: list[int] = []
        feed_vis_host: list[int] = []
        step_slots_host: list[int] = []
        step_vis_host: list[int] = []
        off = 0
        for h, rows, nexts, kd, n, pos0 in packs:
            rows_parts.append(rows.reshape(n, h.H).to(device=dev, dtype=dt))
            nexts_all.extend(nexts)
            slices.append(slice(off, off + n))
            for k_i in range(n):
                feed_slots_host.append(pos0 + k_i)
                feed_vis_host.append(pos0 + k_i + 1)
            for d_i in range(max(eff_depth - 1, 0)):
                step_slots_host.append(pos0 + n + d_i)
                step_vis_host.append(pos0 + n + d_i + 1)
            last_idx.append(off + n - 1)
            kds.append(kd)
            off += n

        # Single batched H2D upload for all lanes' feed + rollout control arrays (eliminates ~48 tiny H2D calls/round).
        feed_slots_d = torch.tensor(feed_slots_host, dtype=torch.int64, device=dev)
        feed_ctl_d = torch.tensor(feed_vis_host, dtype=torch.int32, device=dev).unsqueeze(1).expand(off, 2)
        slots_list = [feed_slots_d[sl] for sl in slices]
        ctl_list = [feed_ctl_d[sl] for sl in slices]
        if eff_depth > 1:
            step_slots_d = torch.tensor(step_slots_host, dtype=torch.int64, device=dev).view(E, eff_depth - 1)
            step_ctl_d = (
                torch.tensor(step_vis_host, dtype=torch.int32, device=dev)
                .view(E, eff_depth - 1, 1)
                .expand(E, eff_depth - 1, 2)
            )
        else:
            step_slots_d = step_ctl_d = None

        last_idx_d = torch.tensor(last_idx, dtype=torch.int64, device=dev)
        if off > E:
            last_ctl_d = feed_ctl_d.index_select(0, last_idx_d)
            last_ctl_list = [last_ctl_d[i : i + 1] for i in range(E)]
            h_cur = SequentialMTPHead._layer_step_packed(
                heads,
                torch.tensor(nexts_all, dtype=torch.int64, device=dev),
                torch.cat(rows_parts, dim=0),
                slices,
                slots_list,
                ctl_list,
                k_buckets,
                last_idx=last_idx_d,
                last_ctl_list=last_ctl_list,
            )
        else:
            h_cur = SequentialMTPHead._layer_step_packed(
                heads,
                torch.tensor(nexts_all, dtype=torch.int64, device=dev),
                torch.cat(rows_parts, dim=0),
                slices,
                slots_list,
                ctl_list,
                k_buckets,
            )

        # Shape `[depth, E, 2]` so each depth slice `out_tok_d[d]` is strictly contiguous `[E, 2]` for Triton!
        out_tok_d = torch.zeros((depth, E, 2), dtype=torch.int64, device=dev)
        out_prob_d = torch.zeros((depth, E, 2), dtype=torch.float32, device=dev)
        unit_slices = [slice(i, i + 1) for i in range(E)]

        if any_keyed:
            keys_h = [[0] * E for _ in range(eff_depth)]
            par_h = [[1.0, 0.0, 1.0, 0.0, 0.0] for _ in range(E)]
            for i, kd in enumerate(kds):
                if kd is not None:
                    keys_i, par_i = kd
                    for d in range(eff_depth):
                        keys_h[d][i] = int(keys_i[d])
                    par_h[i] = [float(v) for v in par_i]
            keys_all = torch.tensor(keys_h, dtype=torch.int64, device=dev)
            par_all = torch.tensor(par_h, dtype=torch.float32, device=dev)

        for d in range(eff_depth):
            lg = h0._head_logits(h_cur)  # [E, Vh] — ONE batched draft_head projection for all E lanes!
            pick_top2_or_coupled(
                lg,
                h0.draft_hids,
                h0.vocab_size,
                out_tok_d[d],
                out_prob_d[d],
                key_1=keys_all[d] if any_keyed else None,
                par_1x5=par_all if any_keyed else None,
            )
            if d + 1 < eff_depth:
                step_slots = [step_slots_d[i, d : d + 1] for i in range(E)]
                step_ctls = [step_ctl_d[i, d : d + 1] for i in range(E)]
                h_cur = SequentialMTPHead._layer_step_packed(
                    heads,
                    out_tok_d[d, :, 0],
                    h_cur,
                    unit_slices,
                    step_slots,
                    step_ctls,
                    k_buckets,
                )

        # Transpose `[eff_depth, E, 2] -> [E, eff_depth, 2]` once, copy valid rows, record 1 shared completion event
        out_tok_ed = out_tok_d[:eff_depth].transpose(0, 1).contiguous()
        out_prob_ed = out_prob_d[:eff_depth].transpose(0, 1).contiguous()
        for i, h in enumerate(heads):
            h._last_eff_depth = eff_depth
            h._pack_out = None
            h._tok_h[:eff_depth].copy_(out_tok_ed[i], non_blocking=True)
            h._prob_h[:eff_depth].copy_(out_prob_ed[i], non_blocking=True)
        ev = None
        if dev.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
        for h in heads:
            h._pack_ev = ev

    def read(self) -> tuple[list[list[int]], list[list[float]]]:
        """Synchronize launched rollout, advance committed MTP cache length by `n`, return `(toks, probs)`."""
        if self.device.type == "cuda":
            ev = self._pack_ev
            self._pack_ev = None
            if ev is not None:
                ev.synchronize()
            else:
                torch.cuda.current_stream(self.device).synchronize()
        self.st.length += self._n
        po = self._pack_out
        self._pack_out = None
        if po is not None:
            return po[0].tolist(), po[1].tolist()
        d = int(self._last_eff_depth)
        return self._tok_h[:d].tolist(), self._prob_h[:d].tolist()


__all__ = ["SequentialMTPHead", "pick_top2_or_coupled"]
