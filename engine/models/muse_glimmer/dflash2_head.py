"""Muse Glimmer 1.5 DFlash-2 assistant drafter (`DFlash2DraftModel`) and TapSink ring.

Key contracts verified against `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` and SGLang PR #59492:
- Four distinct dimensions (never conflated):
    `BLK = 16`         physical bidirectional assistant block rows (always 16 for exact conv/attn semantics)
    `S = 1..15`        selected proposal slots sent to shared raw `lm_head` (`output_multiplier=1.0`, no softcap)
    `E = 1..16`        tree edges (`dflash2_tree_walk` hard cap `E <= 16`)
    `M_verify = E + 1` target verification rows
- Five entry-of-layer target taps: `target_layer_ids = (1, 13, 25, 37, 49)` stored in a bounded per-lane
  ring (`cap = 2176`, ~140 MiB/lane) with `(generation, valid_from, valid_to)` metadata so any target cache
  restore whose range is not covered cleanly invalidates and re-primes or falls back to plain decode.
- Exact `DFlashGroupedConv`: `taps = 2`, `group_size = 16` (`num_groups = H // 16 = 416`), strictly causal
  within each 16-row block (`position = row_idx % BLK`; zero bleed across block/lane boundaries).
- Exact assistant attention: bidirectional within the 16-row block + causal sliding-window (`W = 2048`,
  `p < n and n + r - p < 2048`) to context KV projected from `hidden_norm(fc(concat_5_taps))`.
- Exact `CandidateSelector`: rank-256 bilinear transition scoring over top-16 candidates per slot,
  supporting both deterministic greedy path walk and coupled speculative sampling (`q_rows`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.models.muse_glimmer.config import MuseAssistantConfig
from engine.models.muse_glimmer.dflash2_graph import DFlash2GraphCache
from engine.models.muse_glimmer.dflash2_tree import (
    MUSE_TREE_SPECS,
    tree_slots_for_lanes,
    tree_spec_for_lanes,
    tree_width_for_lanes,
    walk_tree_batch,
)
from engine.models.muse_glimmer.names import LoadedMuseAssistant, MuseNVFP4Weight
from engine.settings import SETTINGS as _S
from tools import k_muse_exl3_rows as KEX
from tools import k_muse_glimmer as KMG

# Explicit validated C1..C8 chain schedules (number of drafted proposal slots S <= 15, matching BLOCK_ROWS=64).
DEFAULT_CHAIN_BY_CONCURRENCY: dict[int, int] = {
    1: 15,
    2: 15,
    3: 15,
    4: 15,
    5: 11,
    6: 9,
    7: 8,
    8: 7,
}


def validate_tree_topology(
    *,
    block_size: int,
    slots: int,
    parents: list[int] | tuple[int, ...],
    top_k: int = 16,
) -> tuple[int, int, int]:
    """Host-side topology validation before execution or graph capture."""
    if block_size != 16:
        raise ValueError(f"DFlash-2 requires physical block_size=16, got {block_size}")
    if not 1 <= slots <= block_size - 1:
        raise ValueError(f"proposal slots S must lie in [1, {block_size - 1}], got {slots}")
    E = len(parents)
    if not 1 <= E <= 16:
        raise ValueError(f"tree edge count E must lie in [1, 16], got {E}")
    if top_k != 16:
        raise ValueError(f"DFlash-2 CandidateSelector requires top_k=16, got {top_k}")
    depths = [0]
    for e, p in enumerate(parents):
        if not 0 <= int(p) <= e:
            raise ValueError(f"invalid parent {p} at edge {e} (must satisfy 0 <= parent <= {e})")
        d = depths[int(p)] + 1
        if d > slots:
            raise ValueError(f"edge {e} depth {d} exceeds proposal slots S={slots}")
        depths.append(d)
    return slots, E, E + 1


def _rms_norm_qwen3(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Uncentered Qwen3-style RMSNorm (`weight * (xf * rsqrt(var + eps)).to(dt)`)."""
    if x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and KMG.HAVE_TRITON:
        return KMG.dflash_rms_qwen3(x, weight, eps)
    dt = x.dtype
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w = weight if weight.dtype == dt else weight.to(dt)
    return (xf * inv).to(dt) * w


def _neox_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Apply NeoX RoPE to `[R, H, D]` using exact absolute positions."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = angles.cos().unsqueeze(1)  # [R, 1, D/2]
    sin = angles.sin().unsqueeze(1)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return out.to(x.dtype)


def _linear_w4a16(x: torch.Tensor, w, *, out_fp32: bool = False, allow_fp4: bool = False) -> torch.Tensor:
    """Assistant linear: strict W4A16 for `M <= 24`/head, dynamic W4A4 FP4 for `M > 24` (`2.8-3.0x` faster)."""
    if isinstance(w, list):
        parts = [_linear_w4a16(x, p, out_fp32=out_fp32, allow_fp4=allow_fp4) for p in w]
        return torch.cat(parts, dim=-1)
    if isinstance(w, MuseNVFP4Weight):
        if x.is_cuda and KMG.HAVE_TRITON and w.w_s2.numel() == 1 and w.K % 128 == 0:
            if (allow_fp4 and not out_fp32 and int(x.shape[0]) > 24
                    and w.N % 128 == 0 and KMG._have_flashinfer_fp4()):
                return KMG.nvfp4_dynamic_w4a4(x, w)
            return KMG.nvfp4_w4a16(x, w, f32=out_fp32)
        return w.matmul_ref(x, mode="w4a16", f32=out_fp32)
    # Plain BF16 / EXL3 fallback
    if hasattr(w, "t") and hasattr(w, "suh") and hasattr(w, "svh"):
        if x.is_cuda and int(x.shape[0]) <= 64 and KEX._inline_ok(x.device):
            return KEX.muse_exl3_rows(x.to(torch.bfloat16), w, f32=out_fp32)
        from tools.exl3_linear import exl3_matmul
        y = exl3_matmul(x.to(torch.bfloat16), w)
        return y.float() if out_fp32 else y.to(x.dtype)
    if out_fp32:
        return F.linear(x.float(), w.float())
    return F.linear(x, w if w.dtype == x.dtype else w.to(x.dtype))


def grouped_causal_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    *,
    block_size: int = 16,
    group_size: int = 16,
    taps: int = 2,
) -> torch.Tensor:
    """Exact block-local causal depthwise grouped convolution (`[M, H]`).

    Strictly isolates every `block_size`-row block so row `block_size - 1` of lane `i`
    never bleeds into row `0` of lane `i + 1`.
    """
    M, H = hidden_states.shape
    if M == 0:
        return hidden_states.clone()
    if M % block_size != 0:
        raise ValueError(f"DFlashGroupedConv rows M={M} must be a multiple of block_size={block_size}")
    if (hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
            and taps == 2 and KMG.HAVE_TRITON):
        return KMG.dflash_grouped_conv2(hidden_states, delta, base, block_size=block_size, group_size=group_size)
    num_groups = H // group_size
    xf = hidden_states.to(torch.float32).view(M, num_groups, group_size)
    coeff = base.to(torch.float32).view(1, taps, num_groups, group_size) + delta.to(torch.float32).unsqueeze(-1)
    out = coeff[:, 0] * xf
    pos = torch.arange(M, device=hidden_states.device) % block_size
    for tap in range(1, taps):
        shifted = F.pad(xf[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((pos >= tap).view(-1, 1, 1), shifted, torch.zeros_like(shifted))
        out = out + coeff[:, tap] * shifted
    return out.view(M, H).to(hidden_states.dtype)


class TapSink:
    """Bounded per-lane target tap ring with `(generation, valid_from, valid_to)` restore tracking.

    Stores entry-of-layer target hidden states for `target_layer_ids` (`5` layers) in a ring of
    `cap` positions (default `2176`, covering the full 2048 sliding window plus speculative margin).
    Any target cache restore outside `[valid_from, valid_to]` increments `generation` and marks
    missing positions invalid so stale or cross-conversation taps can NEVER feed the assistant.
    """

    def __init__(
        self,
        num_taps: int,
        hidden_size: int,
        *,
        cap: int = 2176,
        max_block: int = 96,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ):
        self.num_taps = int(num_taps)
        self.hidden_size = int(hidden_size)
        self.cap = int(cap)
        self.max_block = int(max_block)
        self.device = torch.device(device)
        self.dtype = dtype

        self.ring = torch.zeros((self.cap, self.num_taps, self.hidden_size), dtype=dtype, device=self.device)
        self.pos = torch.full((self.cap,), -1, dtype=torch.long, device=self.device)
        self.scratch = torch.zeros((self.max_block, self.num_taps, self.hidden_size), dtype=dtype, device=self.device)
        self.generation: int = 0
        self.valid_from: int = 0
        self.valid_to: int = 0  # exclusive
        self.fed_to: int = 0

    def reset(self) -> None:
        self.pos.fill_(-1)
        self.generation += 1
        self.valid_from = 0
        self.valid_to = 0
        self.fed_to = 0

    def record_chunk(self, tap_idx: int, start_pos: int, h: torch.Tensor) -> None:
        """Write prompt chunk rows `[T, H]` into the tap ring at absolute positions `start_pos..start_pos+T-1`."""
        T = int(h.shape[0])
        if T == 0:
            return
        keep = min(T, self.cap)
        src = h[T - keep:]
        p0 = start_pos + (T - keep)
        abs_pos = torch.arange(p0, start_pos + T, device=self.device, dtype=torch.long)
        slots = abs_pos % self.cap
        self.ring[:, tap_idx].index_copy_(0, slots, src.to(self.device, self.dtype))
        if tap_idx == self.num_taps - 1:
            self.pos.index_copy_(0, slots, abs_pos)
            self.valid_to = start_pos + T
            self.valid_from = max(self.valid_from, self.valid_to - self.cap)
            if self.valid_from > self.valid_to:
                self.valid_from = p0

    def record_rows_write(self, tap_idx: int, slot: torch.Tensor, h: torch.Tensor) -> None:
        """CUDA-graph-safe plain-decode scatter using device `slot` (zero host syncs / baked length)."""
        M = int(h.shape[0])
        if M == 0:
            return
        abs_pos = slot.to(self.device, dtype=torch.long)
        ring_idx = abs_pos % self.cap
        self.ring[:, tap_idx].index_copy_(0, ring_idx, h.to(self.device, self.dtype))
        if tap_idx == self.num_taps - 1:
            self.pos.index_copy_(0, ring_idx, abs_pos)
            if not abs_pos.is_cuda:
                new_end = int(abs_pos[-1].item()) + 1
                self.valid_to = new_end
                self.valid_from = max(self.valid_from, self.valid_to - self.cap)

    def record_scratch(self, tap_idx: int, h: torch.Tensor) -> None:
        """Record speculative block rows `[M, H]` into scratch (never mutating the committed ring)."""
        M = int(h.shape[0])
        if M > self.max_block:
            raise ValueError(f"TapSink scratch overflow: M={M} > max_block={self.max_block}")
        self.scratch[:M, tap_idx].copy_(h.to(self.device, self.dtype))

    def commit_scratch(self, accepted_idx: torch.Tensor, dst_pos: torch.Tensor) -> None:
        """Scatter accepted speculative rows from scratch into the ring at `dst_pos % cap` (graph-safe on CUDA)."""
        k = int(accepted_idx.numel())
        if k == 0:
            return
        idx = accepted_idx.to(self.device, dtype=torch.long)
        dst = dst_pos.to(self.device, dtype=torch.long)
        slots = dst % self.cap
        self.ring.index_copy_(0, slots, self.scratch.index_select(0, idx))
        self.pos.index_copy_(0, slots, dst)
        if not dst.is_cuda:
            new_end = int(dst[-1].item()) + 1
            self.valid_to = new_end
            self.valid_from = max(self.valid_from, self.valid_to - self.cap)

    def has_range(self, start_pos: int, end_pos: int) -> bool:
        """Check whether exact positions `[start_pos, end_pos)` are present in the device ring."""
        if end_pos <= start_pos:
            return True
        if end_pos - start_pos > self.cap:
            return False
        abs_p = torch.arange(start_pos, end_pos, device=self.device, dtype=torch.long)
        slots = abs_p % self.cap
        return bool((self.pos.index_select(0, slots) == abs_p).all())

    def on_target_restore(self, restored_length: int) -> bool:
        """Validate tap coverage after a target cache restore/rollback.

        Returns True iff `[max(0, restored_length - 2048), restored_length)` is intact in the ring;
        otherwise invalidates the sink (bumping `generation`) and returns False.
        """
        L = int(restored_length)
        if L == 0:
            self.reset()
            return True
        need_from = max(0, L - 2048)
        if self.has_range(need_from, L):
            self.pos.masked_fill_(self.pos >= L, -1)
            self.generation += 1
            self.valid_to = L
            self.valid_from = max(self.valid_from, L - self.cap)
            self.fed_to = min(self.fed_to, L)
            return True
        self.reset()
        return False

    def contiguous_suffix_start(self, start_pos: int, end_pos: int) -> int | None:
        """Return start of the longest valid contiguous suffix ending at `end_pos` within `[start_pos, end_pos)`.

        Returns `None` if `end_pos - 1` is absent (no fresh taps for the current turn yet).
        Allows DFlash-2 to immediately draft on the freshly prefilled suffix after a prefix-cache anchor
        restore (e.g. anchor at 4096 + 800 new prompt tokens) instead of falling back to plain decode.
        """
        if end_pos <= start_pos:
            return int(start_pos)
        lo = max(int(start_pos), int(end_pos) - self.cap)
        abs_p = torch.arange(lo, int(end_pos), device=self.device, dtype=torch.long)
        slots = abs_p % self.cap
        ok = self.pos.index_select(0, slots) == abs_p
        if bool(ok.all()):
            return lo
        if not bool(ok[-1]):
            return None
        bad_idx = torch.nonzero(~ok, as_tuple=False)
        last_bad = int(bad_idx[-1].item())
        return lo + last_bad + 1

    def gather_range(self, start_pos: int, end_pos: int) -> torch.Tensor:
        """Gather concatenated `[end_pos - start_pos, num_taps * H]` taps for exact positions."""
        if end_pos <= start_pos:
            return torch.empty((0, self.num_taps * self.hidden_size), dtype=self.dtype, device=self.device)
        abs_p = torch.arange(start_pos, end_pos, device=self.device, dtype=torch.long)
        slots = abs_p % self.cap
        if not bool((self.pos.index_select(0, slots) == abs_p).all()):
            raise RuntimeError(f"TapSink position mismatch on range [{start_pos}, {end_pos})")
        return self.ring.index_select(0, slots).reshape(end_pos - start_pos, self.num_taps * self.hidden_size)


@dataclass
class AssistantLaneState:
    k_ring: torch.Tensor   # [L_draft, Hk, W, D]
    v_ring: torch.Tensor   # [L_draft, Hk, W, D]
    wpos: torch.Tensor     # [W] int64 (-1 = empty)
    ctx_len: int = 0
    ctx_floor: int = 0
    sink_gen: int = -1
    pool_idx: int = -1


class MuseDFlash2Head:
    """Muse Glimmer 1.5 5-layer DFlash-2 assistant drafter (CPU reference & fast SM121a GPU kernels)."""

    def __init__(
        self,
        loaded: LoadedMuseAssistant,
        embed_weight,
        lm_head_weight,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        max_pool_lanes: int = 8,
        max_len: int = 262144,
    ):
        self.cfg: MuseAssistantConfig = loaded.cfg
        self.W = loaded.W
        self.embed_weight = embed_weight  # Raw un-normed target embed_tokens (W4A16 or BF16)
        self.lm_head_weight = lm_head_weight  # Raw target lm_head (multiplier=1.0, NO softcap!)
        self.device = KMG._canon_device(device)
        self.dtype = dtype
        self._max_pool = int(max_pool_lanes)
        self._next_pool = 0
        # Pooled zero-copy `[L_draft, MAX_LANES, Hk, W, D]` KV rings on CUDA for 1-launch packed attention.
        self._k_pool: torch.Tensor | None = None
        self._v_pool: torch.Tensor | None = None
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._use_fp4 = _S.get("MUSE_DFLASH_FP4") != "0"
        self._use_graphs = _S.get("MUSE_DFLASH_GRAPHS") != "0"
        self._graphs: DFlash2GraphCache | None = None
        if self.device.type == "cuda":
            c = self.cfg
            self._k_pool = torch.zeros(
                (c.num_hidden_layers, self._max_pool, c.num_key_value_heads, c.sliding_window, c.head_dim),
                dtype=self.dtype, device=self.device,
            )
            self._v_pool = torch.zeros_like(self._k_pool)
            # Pre-allocate RoPE tables covering `max_len` (shared via `KMG._ROPE_CACHE`) so Graph A & B pointers never move.
            rope_cap = max(262144, int(max_len) + 64)
            self._rope_cos, self._rope_sin = KMG.rope_tables_f32(rope_cap, c.head_dim, c.rope_theta, self.device)
            # Pre-swizzle assistant NVFP4 weight scales once at load (never during CUDA graph capture).
            for v in self.W.values():
                if isinstance(v, MuseNVFP4Weight):
                    KMG.warmup_nvfp4_dynamic(v)
                elif isinstance(v, list):
                    for p in v:
                        if isinstance(p, MuseNVFP4Weight):
                            KMG.warmup_nvfp4_dynamic(p)
            if self._use_graphs and KMG.HAVE_TRITON:
                self._graphs = DFlash2GraphCache(self)
        # Pre-cast small FP32/BF16 linear projection weights once at load time (zero per-round `.to()` overhead).
        for k, v in list(self.W.items()):
            if (torch.is_tensor(v) and v.dtype != self.dtype
                    and (k.endswith(".kernel_projection.weight") or k == "candidate_selector.hidden_projection.weight")):
                self.W[k] = v.to(self.dtype).contiguous()

    def make_lane_state(self) -> AssistantLaneState:
        c = self.cfg
        if self._k_pool is not None and self._next_pool < self._max_pool:
            idx = self._next_pool
            self._next_pool += 1
            return AssistantLaneState(
                k_ring=self._k_pool[:, idx],
                v_ring=self._v_pool[:, idx],
                wpos=torch.full((c.sliding_window,), -1, dtype=torch.long, device=self.device),
                ctx_len=0,
                sink_gen=-1,
                pool_idx=idx,
            )
        return AssistantLaneState(
            k_ring=torch.zeros((c.num_hidden_layers, c.num_key_value_heads, c.sliding_window, c.head_dim),
                               dtype=self.dtype, device=self.device),
            v_ring=torch.zeros((c.num_hidden_layers, c.num_key_value_heads, c.sliding_window, c.head_dim),
                               dtype=self.dtype, device=self.device),
            wpos=torch.full((c.sliding_window,), -1, dtype=torch.long, device=self.device),
            ctx_len=0,
            sink_gen=-1,
            pool_idx=-1,
        )

    def reset_lane(self, state: AssistantLaneState) -> None:
        state.wpos.fill_(-1)
        state.ctx_len = 0
        state.ctx_floor = 0
        state.sink_gen = -1

    def _raw_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        if isinstance(self.embed_weight, MuseNVFP4Weight):
            if token_ids.is_cuda and KMG.HAVE_TRITON:
                return KMG.nvfp4_embed_lookup(self.embed_weight, token_ids, eps=None, out_dtype=self.dtype)
            return self.embed_weight.lookup_rows(token_ids, out_dtype=self.dtype)
        return self.embed_weight.index_select(0, token_ids.reshape(-1).long()).to(self.dtype).view(*token_ids.shape, -1)

    @torch.inference_mode()
    def feed_context(self, state: AssistantLaneState, sink: TapSink, target_len: int) -> bool:
        """Project any newly committed target taps `[ctx_len, target_len)` into the assistant SWA-2048 KV rings.

        Returns False if `sink` does not cover the required context window (caller falls back to plain decode).
        """
        c = self.cfg
        W = c.sliding_window
        if target_len == 0:
            self.reset_lane(state)
            state.sink_gen = sink.generation
            return True
        if state.sink_gen != sink.generation or target_len < state.ctx_len:
            self.reset_lane(state)
            state.sink_gen = sink.generation

        need_start = max(state.ctx_len, target_len - W)
        if need_start >= target_len:
            return True
        eff_start = sink.contiguous_suffix_start(need_start, target_len)
        if eff_start is None:
            self.reset_lane(state)
            return False
        if state.ctx_len == 0:
            state.ctx_floor = eff_start

        taps = sink.gather_range(eff_start, target_len).to(self.device, self.dtype)
        pos = torch.arange(eff_start, target_len, device=self.device, dtype=torch.long)
        slots = pos % W

        ctx_h = _linear_w4a16(taps, self.W["fc"])
        ctx_h = _rms_norm_qwen3(ctx_h, self.W["hidden_norm.weight"], c.rms_norm_eps)

        Hk, D = c.num_key_value_heads, c.head_dim
        use_cuda_k = bool(ctx_h.is_cuda and KMG.HAVE_TRITON and ctx_h.dtype == torch.bfloat16)
        cos, sin = (
            KMG.rope_tables_f32(max(target_len + 64, 4096), D, c.rope_theta, self.device)
            if use_cuda_k else (None, None)
        )
        for li in range(c.num_hidden_layers):
            sa = f"layers.{li}.self_attn."
            kv = _linear_w4a16(ctx_h, self.W[sa + "kv_proj"])
            k, v = kv.split(Hk * D, dim=-1)
            k = k.view(-1, Hk, D).contiguous()
            v = v.view(-1, Hk, D)
            if use_cuda_k:
                _, k = KMG.dflash_qk_norm_rope(None, k, None, self.W[sa + "k_norm.weight"], pos, cos, sin, c.rms_norm_eps)
            else:
                k = _rms_norm_qwen3(k, self.W[sa + "k_norm.weight"], c.rms_norm_eps)
                k = _neox_rope(k, pos, c.rope_theta)
            state.k_ring[li].index_copy_(1, slots, k.transpose(0, 1))
            state.v_ring[li].index_copy_(1, slots, v.transpose(0, 1))
        state.wpos.index_copy_(0, slots, pos)
        state.ctx_len = target_len
        sink.fed_to = target_len
        return True

    @torch.inference_mode()
    def feed_context_batch(
        self,
        items: list[tuple[AssistantLaneState, TapSink | None, int]],
    ) -> list[bool]:
        """Batch-project newly committed target taps across multiple active lanes in ONE `fc` + `kv_proj` pass.

        Eliminates `B x` weight reads of `fc` (`110 MB`) and `5 x kv_proj` under concurrent `C2..C8` drafting.
        """
        c = self.cfg
        W = c.sliding_window
        results: list[bool] = [False] * len(items)
        taps_list: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        meta: list[tuple[int, AssistantLaneState, TapSink, int, int, int]] = []  # (orig_i, st, sink, target_len, off0, off1)
        offset = 0

        for idx, (state, sink, target_len) in enumerate(items):
            target_len = int(target_len)
            if sink is None:
                results[idx] = False
                continue
            if target_len == 0:
                self.reset_lane(state)
                state.sink_gen = sink.generation
                results[idx] = True
                continue
            if state.sink_gen != sink.generation or target_len < state.ctx_len:
                self.reset_lane(state)
                state.sink_gen = sink.generation
            need_start = max(state.ctx_len, target_len - W)
            if need_start >= target_len:
                results[idx] = True
                continue
            eff_start = sink.contiguous_suffix_start(need_start, target_len)
            if eff_start is None:
                self.reset_lane(state)
                results[idx] = False
                continue
            if state.ctx_len == 0:
                state.ctx_floor = eff_start
            taps = sink.gather_range(eff_start, target_len).to(self.device, self.dtype)
            pos = torch.arange(eff_start, target_len, device=self.device, dtype=torch.long)
            cnt = int(taps.shape[0])
            taps_list.append(taps)
            pos_list.append(pos)
            meta.append((idx, state, sink, target_len, offset, offset + cnt))
            offset += cnt
            results[idx] = True

        if not taps_list:
            return results

        all_taps = taps_list[0] if len(taps_list) == 1 else torch.cat(taps_list, dim=0)
        all_pos = pos_list[0] if len(pos_list) == 1 else torch.cat(pos_list, dim=0)
        all_slots = all_pos % W
        all_pooled = bool(
            all_taps.is_cuda and KMG.HAVE_TRITON and self._k_pool is not None
            and all(m[1].pool_idx >= 0 for m in meta)
        )
        if all_pooled:
            self._ensure_rope(max(m[3] for m in meta) + 64)
            lane_ids_list = []
            for _i, state, _sink, _tl, a0, a1 in meta:
                lane_ids_list.extend([state.pool_idx] * (a1 - a0))
            all_lanes = torch.tensor(lane_ids_list, dtype=torch.int32, device=self.device)
            if self._graphs is not None and self._graphs.run_feed(all_taps, all_pos, all_lanes, all_slots):
                for _i, state, sink, target_len, _a0, _a1 in meta:
                    state.ctx_len = target_len
                    sink.fed_to = target_len
                return results
            n_val = torch.tensor([int(all_taps.shape[0])], dtype=torch.int64, device=self.device)
            self._feed_body_pooled(all_taps, all_pos, all_lanes, all_slots, n_val)
            for _i, state, sink, target_len, _a0, _a1 in meta:
                state.ctx_len = target_len
                sink.fed_to = target_len
            return results

        ctx_h = _linear_w4a16(all_taps, self.W["fc"], allow_fp4=self._use_fp4)
        ctx_h = _rms_norm_qwen3(ctx_h, self.W["hidden_norm.weight"], c.rms_norm_eps)

        Hk, D = c.num_key_value_heads, c.head_dim
        use_cuda_k = bool(ctx_h.is_cuda and KMG.HAVE_TRITON and ctx_h.dtype == torch.bfloat16)
        max_len_needed = max(m[3] for m in meta)
        cos, sin = (
            self._get_rope(max_len_needed + 64)
            if use_cuda_k else (None, None)
        )
        for li in range(c.num_hidden_layers):
            sa = f"layers.{li}.self_attn."
            kv = _linear_w4a16(ctx_h, self.W[sa + "kv_proj"], allow_fp4=self._use_fp4)
            k, v = kv.split(Hk * D, dim=-1)
            k = k.view(-1, Hk, D).contiguous()
            v = v.view(-1, Hk, D)
            if use_cuda_k:
                _, k = KMG.dflash_qk_norm_rope(None, k, None, self.W[sa + "k_norm.weight"], all_pos, cos, sin, c.rms_norm_eps)
            else:
                k = _rms_norm_qwen3(k, self.W[sa + "k_norm.weight"], c.rms_norm_eps)
                k = _neox_rope(k, all_pos, c.rope_theta)
            kt = k.transpose(0, 1)
            vt = v.transpose(0, 1)
            for _i, state, _sink, _tl, a0, a1 in meta:
                sl = all_slots[a0:a1]
                state.k_ring[li].index_copy_(1, sl, kt[:, a0:a1])
                state.v_ring[li].index_copy_(1, sl, vt[:, a0:a1])

        for _i, state, sink, target_len, a0, a1 in meta:
            state.wpos.index_copy_(0, all_slots[a0:a1], all_pos[a0:a1])
            state.ctx_len = target_len
            sink.fed_to = target_len
        return results

    def _ensure_rope(self, min_len: int) -> None:
        """Grow RoPE tables on demand (e.g., >262k up to 1M+) and drop captured graphs if pointers move."""
        need = max(262144, int(min_len))
        if self._rope_cos is None or self._rope_cos.shape[0] < need:
            self._rope_cos, self._rope_sin = KMG.rope_tables_f32(
                need + 64, self.cfg.head_dim, self.cfg.rope_theta, self.device
            )
            if self._graphs is not None:
                self._graphs.drop()

    def _get_rope(self, min_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_rope(min_len)
        return self._rope_cos, self._rope_sin

    def _feed_body_pooled(
        self,
        taps: torch.Tensor,
        pos: torch.Tensor,
        lanes: torch.Tensor,
        slots: torch.Tensor,
        n_valid: torch.Tensor,
    ) -> None:
        """Pure GPU Graph-A body: `fc -> hidden_norm -> 5 x (kv_proj + k_norm_rope + pool scatter)`."""
        c = self.cfg
        Hk, D = c.num_key_value_heads, c.head_dim
        ctx_h = _linear_w4a16(taps, self.W["fc"], allow_fp4=self._use_fp4)
        ctx_h = _rms_norm_qwen3(ctx_h, self.W["hidden_norm.weight"], c.rms_norm_eps)
        cos, sin = self._rope_cos, self._rope_sin
        for li in range(c.num_hidden_layers):
            sa = f"layers.{li}.self_attn."
            kv = _linear_w4a16(ctx_h, self.W[sa + "kv_proj"], allow_fp4=self._use_fp4)
            k, v = kv.split(Hk * D, dim=-1)
            k = k.view(-1, Hk, D).contiguous()
            v = v.view(-1, Hk, D)
            _, k = KMG.dflash_qk_norm_rope(None, k, None, self.W[sa + "k_norm.weight"], pos, cos, sin, c.rms_norm_eps)
            KMG.dflash_kv_scatter_pool(k, v, self._k_pool[li], self._v_pool[li], lanes, slots, n_valid)

    @torch.inference_mode()
    def forward_blocks(
        self,
        states: list[AssistantLaneState],
        anchor_token_ids: torch.Tensor,
        start_positions: list[int],
    ) -> torch.Tensor:
        """Run the 5-layer DFlash-2 backbone on `B` packed lanes (`M = B * 16` rows).

        Returns `[B, 16, H]` final assistant hidden states (slots `1..15` predict next tokens).
        """
        c = self.cfg
        B = len(states)
        BLK = c.block_size
        M = B * BLK
        H = c.hidden_size
        Hq, Hk, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        rep = Hq // Hk
        W = c.sliding_window
        scale = D ** -0.5

        # Build `[B, 16]` noise token block: slot 0 = anchor token, slots 1..15 = mask_token_id
        toks = torch.full((B, BLK), c.mask_token_id, dtype=torch.long, device=self.device)
        toks[:, 0] = anchor_token_ids.to(self.device, dtype=torch.long)
        p_starts_t = torch.tensor([int(p) for p in start_positions], dtype=torch.long, device=self.device)
        ctx_floors_t = torch.tensor([int(st.ctx_floor) for st in states], dtype=torch.long, device=self.device)
        pos_flat = (p_starts_t[:, None] + torch.arange(BLK, device=self.device, dtype=torch.long)[None, :]).reshape(M)

        h = self._raw_embed(toks).reshape(M, H)
        use_cuda_k = bool(h.is_cuda and KMG.HAVE_TRITON and h.dtype == torch.bfloat16)
        cos, sin = (
            KMG.rope_tables_f32(max(max(start_positions, default=0) + BLK + 64, 4096), D, c.rope_theta, self.device)
            if use_cuda_k else (None, None)
        )
        all_pooled = bool(use_cuda_k and self._k_pool is not None and all(st.pool_idx >= 0 for st in states))
        lane_ids_t = (
            torch.tensor([st.pool_idx for st in states], dtype=torch.int32, device=self.device)
            if all_pooled else None
        )

        for li in range(c.num_hidden_layers):
            lp = f"layers.{li}."
            sa = lp + "self_attn."
            ml = lp + "mlp."

            residual = h
            x = _rms_norm_qwen3(h, self.W[lp + "input_layernorm.weight"], c.rms_norm_eps)

            # attention_conv prepare
            a_coeff = F.linear(x, self.W[lp + "attention_conv.kernel_projection.weight"].to(x.dtype))
            a_coeff = a_coeff.view(M, 2, c.conv_kernel_size, H // c.conv_group_size)
            x = grouped_causal_conv(
                x, a_coeff[:, 0], self.W[lp + "attention_conv.base_kernel"][0],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )

            # Q, K, V projections (share dynamic FP4 quantization when M > 24!)
            wq = self.W[sa + "q_proj"]
            wkv = self.W[sa + "kv_proj"]
            if (self._use_fp4 and use_cuda_k and M > 24
                    and isinstance(wq, MuseNVFP4Weight) and isinstance(wkv, MuseNVFP4Weight)
                    and KMG._have_flashinfer_fp4() and wq.N % 128 == 0 and wkv.N % 128 == 0):
                aq, asf, am = KMG.quantize_nvfp4_dynamic(x)
                q = KMG.nvfp4_dynamic_mm_prequant(aq, asf, am, wq).view(M, Hq, D).contiguous()
                kv = KMG.nvfp4_dynamic_mm_prequant(aq, asf, am, wkv)
            else:
                q = _linear_w4a16(x, wq, allow_fp4=self._use_fp4).view(M, Hq, D).contiguous()
                kv = _linear_w4a16(x, wkv, allow_fp4=self._use_fp4)
            k_blk, v_blk = kv.split(Hk * D, dim=-1)
            k_blk = k_blk.view(M, Hk, D).contiguous()
            v_blk = v_blk.view(M, Hk, D).contiguous()

            if use_cuda_k:
                q, k_blk = KMG.dflash_qk_norm_rope(
                    q, k_blk, self.W[sa + "q_norm.weight"], self.W[sa + "k_norm.weight"],
                    pos_flat, cos, sin, c.rms_norm_eps,
                )
                if all_pooled:
                    attn_flat = KMG.dflash_attn_packed(
                        q, k_blk, v_blk, self._k_pool[li], self._v_pool[li], p_starts_t,
                        ctx_floors=ctx_floors_t, lane_ids=lane_ids_t, block_size=BLK, window=W,
                    )
                else:
                    kr = torch.stack([st.k_ring[li] for st in states], dim=0)
                    vr = torch.stack([st.v_ring[li] for st in states], dim=0)
                    attn_flat = KMG.dflash_attn_packed(
                        q, k_blk, v_blk, kr, vr, p_starts_t,
                        ctx_floors=ctx_floors_t, block_size=BLK, window=W,
                    )
            else:
                q = _neox_rope(_rms_norm_qwen3(q, self.W[sa + "q_norm.weight"], c.rms_norm_eps), pos_flat, c.rope_theta)
                k_blk = _neox_rope(_rms_norm_qwen3(k_blk, self.W[sa + "k_norm.weight"], c.rms_norm_eps), pos_flat, c.rope_theta)
                attn_outs = []
                for bi, st in enumerate(states):
                    r0, r1 = bi * BLK, (bi + 1) * BLK
                    qb, kb, vb = q[r0:r1], k_blk[r0:r1], v_blk[r0:r1]
                    p_start = int(start_positions[bi])
                    q_pos = pos_flat[r0:r1]
                    valid_mask = (st.wpos >= 0) & (st.wpos < p_start) & ((p_start + BLK - 1 - st.wpos) < W)
                    valid_slots = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                    if valid_slots.numel() > 0:
                        c_pos = st.wpos.index_select(0, valid_slots)
                        order = torch.argsort(c_pos)
                        valid_slots = valid_slots.index_select(0, order)
                        c_pos = c_pos.index_select(0, order)
                        kc = st.k_ring[li].index_select(1, valid_slots).transpose(0, 1)
                        vc = st.v_ring[li].index_select(1, valid_slots).transpose(0, 1)
                        k_all = torch.cat((kc, kb), dim=0)
                        v_all = torch.cat((vc, vb), dim=0)
                        ctx_allow = (q_pos[:, None] - c_pos[None, :]) < W
                        blk_allow = torch.ones((BLK, BLK), dtype=torch.bool, device=self.device)
                        allow = torch.cat((ctx_allow, blk_allow), dim=1)
                    else:
                        k_all, v_all = kb, vb
                        allow = torch.ones((BLK, BLK), dtype=torch.bool, device=self.device)
                    qf = qb.transpose(0, 1).float()
                    kf = k_all.transpose(0, 1).repeat_interleave(rep, dim=0).float()
                    vf = v_all.transpose(0, 1).repeat_interleave(rep, dim=0).float()
                    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
                    scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    ob = torch.matmul(probs, vf).transpose(0, 1).to(self.dtype).reshape(BLK, Hq * D)
                    attn_outs.append(ob)
                attn_flat = torch.cat(attn_outs, dim=0)

            o = _linear_w4a16(attn_flat, self.W[sa + "o_proj"], allow_fp4=self._use_fp4)
            o = grouped_causal_conv(
                o, a_coeff[:, 1], self.W[lp + "attention_conv.base_kernel"][1],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            h = (residual + o).to(self.dtype)

            # MLP with mlp_conv
            residual = h
            x2 = _rms_norm_qwen3(h, self.W[lp + "post_attention_layernorm.weight"], c.rms_norm_eps)
            m_coeff = F.linear(x2, self.W[lp + "mlp_conv.kernel_projection.weight"].to(x2.dtype))
            m_coeff = m_coeff.view(M, 2, c.conv_kernel_size, H // c.conv_group_size)
            x2 = grouped_causal_conv(
                x2, m_coeff[:, 0], self.W[lp + "mlp_conv.base_kernel"][0],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            gu = _linear_w4a16(x2, self.W[ml + "gate_up"], allow_fp4=self._use_fp4)
            act = KMG.swiglu_bf16(gu) if use_cuda_k else (F.silu(gu[:, :c.intermediate_size].float()) * gu[:, c.intermediate_size:].float()).to(self.dtype)
            m_out = _linear_w4a16(act, self.W[ml + "down_proj"], allow_fp4=self._use_fp4)
            m_out = grouped_causal_conv(
                m_out, m_coeff[:, 1], self.W[lp + "mlp_conv.base_kernel"][1],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            h = (residual + m_out).to(self.dtype)

        if "norm.weight" in self.W:
            h = _rms_norm_qwen3(h, self.W["norm.weight"], c.rms_norm_eps)
        return h.view(B, BLK, H)

    def _propose_core_pooled(
        self,
        anchor_buf: torch.Tensor,
        p_starts_buf: torch.Tensor,
        ctx_floors_buf: torch.Tensor,
        lane_ids_buf: torch.Tensor,
        toks_buf: torch.Tensor,
        arange_blk: torch.Tensor,
        *,
        slots: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure GPU Graph-B body: 5L DFlash-2 backbone + raw lm_head + topk16 + CandidateSelector + greedy path."""
        c = self.cfg
        B = int(anchor_buf.shape[0])
        BLK = c.block_size
        M = B * BLK
        H = c.hidden_size
        Hq, Hk, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        W = c.sliding_window
        top_k = c.selector_top_k

        toks_buf[:, 0].copy_(anchor_buf)
        pos_flat = (p_starts_buf[:, None] + arange_blk[None, :]).reshape(M)
        h = self._raw_embed(toks_buf).reshape(M, H)
        cos, sin = self._rope_cos, self._rope_sin

        for li in range(c.num_hidden_layers):
            lp = f"layers.{li}."
            sa = lp + "self_attn."
            ml = lp + "mlp."

            residual = h
            x = _rms_norm_qwen3(h, self.W[lp + "input_layernorm.weight"], c.rms_norm_eps)
            a_coeff = F.linear(x, self.W[lp + "attention_conv.kernel_projection.weight"])
            a_coeff = a_coeff.view(M, 2, c.conv_kernel_size, H // c.conv_group_size)
            x = grouped_causal_conv(
                x, a_coeff[:, 0], self.W[lp + "attention_conv.base_kernel"][0],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            wq = self.W[sa + "q_proj"]
            wkv = self.W[sa + "kv_proj"]
            if (self._use_fp4 and M > 24
                    and isinstance(wq, MuseNVFP4Weight) and isinstance(wkv, MuseNVFP4Weight)
                    and KMG._have_flashinfer_fp4() and wq.N % 128 == 0 and wkv.N % 128 == 0):
                aq, asf, am = KMG.quantize_nvfp4_dynamic(x)
                q = KMG.nvfp4_dynamic_mm_prequant(aq, asf, am, wq).view(M, Hq, D).contiguous()
                kv = KMG.nvfp4_dynamic_mm_prequant(aq, asf, am, wkv)
            else:
                q = _linear_w4a16(x, wq, allow_fp4=self._use_fp4).view(M, Hq, D).contiguous()
                kv = _linear_w4a16(x, wkv, allow_fp4=self._use_fp4)
            k_blk, v_blk = kv.split(Hk * D, dim=-1)
            k_blk = k_blk.view(M, Hk, D).contiguous()
            v_blk = v_blk.view(M, Hk, D).contiguous()
            q, k_blk = KMG.dflash_qk_norm_rope(
                q, k_blk, self.W[sa + "q_norm.weight"], self.W[sa + "k_norm.weight"],
                pos_flat, cos, sin, c.rms_norm_eps,
            )
            attn_flat = KMG.dflash_attn_packed(
                q, k_blk, v_blk, self._k_pool[li], self._v_pool[li], p_starts_buf,
                ctx_floors=ctx_floors_buf, lane_ids=lane_ids_buf, block_size=BLK, window=W,
            )
            o = _linear_w4a16(attn_flat, self.W[sa + "o_proj"], allow_fp4=self._use_fp4)
            o = grouped_causal_conv(
                o, a_coeff[:, 1], self.W[lp + "attention_conv.base_kernel"][1],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            h = (residual + o).to(self.dtype)

            residual = h
            x2 = _rms_norm_qwen3(h, self.W[lp + "post_attention_layernorm.weight"], c.rms_norm_eps)
            m_coeff = F.linear(x2, self.W[lp + "mlp_conv.kernel_projection.weight"])
            m_coeff = m_coeff.view(M, 2, c.conv_kernel_size, H // c.conv_group_size)
            x2 = grouped_causal_conv(
                x2, m_coeff[:, 0], self.W[lp + "mlp_conv.base_kernel"][0],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            gu = _linear_w4a16(x2, self.W[ml + "gate_up"], allow_fp4=self._use_fp4)
            act = KMG.swiglu_bf16(gu)
            m_out = _linear_w4a16(act, self.W[ml + "down_proj"], allow_fp4=self._use_fp4)
            m_out = grouped_causal_conv(
                m_out, m_coeff[:, 1], self.W[lp + "mlp_conv.base_kernel"][1],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            h = (residual + m_out).to(self.dtype)

        if "norm.weight" in self.W:
            h = _rms_norm_qwen3(h, self.W["norm.weight"], c.rms_norm_eps)
        slot_h = h.view(B, BLK, H)[:, 1:1 + slots, :].reshape(B * slots, H)
        logits = _linear_w4a16(slot_h, self.lm_head_weight, out_fp32=True)
        if logits.shape[-1] > c.vocab_size:
            logits = logits[:, :c.vocab_size]
        from engine.drafters import topk_small
        unary_vals, cand_ids = topk_small.topk(logits, top_k)
        unary_vals = unary_vals.view(B, slots, top_k)
        cand_ids = cand_ids.view(B, slots, top_k)

        h_proj = F.linear(
            slot_h, self.W["candidate_selector.hidden_projection.weight"]
        ).float().view(B, slots, c.selector_rank)
        pred_cb = self.W["candidate_selector.predecessor_codebook"]
        succ_cb = self.W["candidate_selector.successor_codebook"]
        if slots == 1:
            pred_ids = anchor_buf[:, None, None].expand(B, 1, top_k)
        else:
            pred_ids = torch.cat((anchor_buf[:, None, None].expand(B, 1, top_k), cand_ids[:, :-1, :]), dim=1)
        preds = pred_cb[pred_ids].float()
        keys = succ_cb[cand_ids].float()
        scores = unary_vals[:, :, None, :] + torch.einsum("bspr,bscr->bspc", preds * h_proj[:, :, None, :], keys)

        init_idx = scores[:, 0, 0, :].argmax(dim=-1)
        path = [init_idx]
        if slots > 1:
            local_maps = scores[:, 1:, :, :].argmax(dim=-1)
            cur = init_idx
            for s in range(slots - 1):
                cur = local_maps[:, s, :].gather(-1, cur[:, None])[:, 0]
                path.append(cur)
        path_idx = torch.stack(path, dim=1)
        tokens_g = cand_ids.gather(-1, path_idx.unsqueeze(-1)).squeeze(-1)
        q_g = F.one_hot(path_idx, top_k).float()
        return scores, cand_ids, tokens_g, q_g

    @torch.inference_mode()
    def propose_lattice(
        self,
        states: list[AssistantLaneState],
        anchor_token_ids: torch.Tensor,
        start_positions: list[int],
        *,
        slots: int = 15,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run DFlash-2 backbone + raw shared `lm_head` + CandidateSelector -> `(cand_ids [B, S, 16], scores [B, S, 16, 16])`."""
        c = self.cfg
        B = len(states)
        top_k = c.selector_top_k
        if not 1 <= slots <= c.block_size - 1:
            raise ValueError(f"proposal slots S={slots} outside [1, {c.block_size - 1}]")
        if self.device.type == "cuda":
            self._ensure_rope(max(start_positions, default=0) + c.block_size + 64)
        if (self._graphs is not None and self._k_pool is not None
                and 1 <= B <= self._max_pool
                and all(st.pool_idx >= 0 for st in states)
                and self._rope_cos is not None
                and max(start_positions, default=0) + c.block_size + 64 <= self._rope_cos.shape[0]):
            scores, cand_ids, _, _ = self._graphs.run_propose(
                anchor_token_ids,
                [int(p) for p in start_positions],
                [int(st.ctx_floor) for st in states],
                [int(st.pool_idx) for st in states],
                slots=slots,
            )
            return cand_ids, scores

        block_h = self.forward_blocks(states, anchor_token_ids, start_positions)
        slot_h = block_h[:, 1:1 + slots, :].reshape(B * slots, c.hidden_size)
        logits = _linear_w4a16(slot_h, self.lm_head_weight, out_fp32=True)
        if logits.shape[-1] > c.vocab_size:
            logits = logits[:, :c.vocab_size]
        if logits.is_cuda and KMG.HAVE_TRITON:
            from engine.drafters import topk_small
            unary_vals, cand_ids = topk_small.topk(logits, top_k)
        else:
            unary_vals, cand_ids = torch.topk(logits, top_k, dim=-1)
        unary_vals = unary_vals.view(B, slots, top_k)
        cand_ids = cand_ids.view(B, slots, top_k)

        h_proj = F.linear(
            slot_h.to(self.dtype), self.W["candidate_selector.hidden_projection.weight"].to(self.dtype)
        ).float().view(B, slots, c.selector_rank)
        pred_cb = self.W["candidate_selector.predecessor_codebook"]
        succ_cb = self.W["candidate_selector.successor_codebook"]
        anchor = anchor_token_ids.to(self.device, dtype=torch.long)
        if slots == 1:
            pred_ids = anchor[:, None, None].expand(B, 1, top_k)
        else:
            pred_ids = torch.cat((anchor[:, None, None].expand(B, 1, top_k), cand_ids[:, :-1, :]), dim=1)
        preds = pred_cb[pred_ids].float()
        keys = succ_cb[cand_ids].float()
        scores = unary_vals[:, :, None, :] + torch.einsum("bspr,bscr->bspc", preds * h_proj[:, :, None, :], keys)
        return cand_ids, scores

    @torch.inference_mode()
    def propose_chains(
        self,
        states: list[AssistantLaneState],
        anchor_token_ids: torch.Tensor,
        start_positions: list[int],
        *,
        slots: int = 15,
        greedy_mask: torch.Tensor | None = None,
        temperatures: torch.Tensor | None = None,
        uniforms: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run DFlash-2 backbone + raw shared `lm_head` + CandidateSelector walk.

        Returns `(proposed_tokens [B, S], candidate_ids [B, S, 16], q_rows [B, S, 16])`.
        `output_multiplier = 1.0`, `softcap = None` on the assistant head (exact upstream contract).
        """
        c = self.cfg
        B = len(states)
        top_k = c.selector_top_k
        validate_tree_topology(block_size=c.block_size, slots=slots, parents=list(range(slots)), top_k=top_k)

        all_greedy = (greedy_mask is None)
        if self.device.type == "cuda":
            self._ensure_rope(max(start_positions, default=0) + c.block_size + 64)
        if (self._graphs is not None and self._k_pool is not None
                and 1 <= B <= self._max_pool
                and all(st.pool_idx >= 0 for st in states)
                and self._rope_cos is not None
                and max(start_positions, default=0) + c.block_size + 64 <= self._rope_cos.shape[0]):
            scores, cand_ids, tokens_g, q_g = self._graphs.run_propose(
                anchor_token_ids,
                [int(p) for p in start_positions],
                [int(st.ctx_floor) for st in states],
                [int(st.pool_idx) for st in states],
                slots=slots,
            )
            if all_greedy:
                return tokens_g, cand_ids, q_g
        else:
            block_h = self.forward_blocks(states, anchor_token_ids, start_positions)  # [B, 16, H]
            slot_h = block_h[:, 1:1 + slots, :].reshape(B * slots, c.hidden_size)

            # Raw shared target lm_head (output_multiplier=1.0, NO softcap!)
            logits = _linear_w4a16(slot_h, self.lm_head_weight, out_fp32=True)
            if logits.shape[-1] > c.vocab_size:
                logits = logits[:, :c.vocab_size]
            if logits.is_cuda and KMG.HAVE_TRITON:
                from engine.drafters import topk_small
                unary_vals, cand_ids = topk_small.topk(logits, top_k)
            else:
                unary_vals, cand_ids = torch.topk(logits, top_k, dim=-1)
            unary_vals = unary_vals.view(B, slots, top_k)
            cand_ids = cand_ids.view(B, slots, top_k)

            h_proj = F.linear(
                slot_h.to(self.dtype), self.W["candidate_selector.hidden_projection.weight"].to(self.dtype)
            ).float().view(B, slots, c.selector_rank)
            pred_cb = self.W["candidate_selector.predecessor_codebook"]
            succ_cb = self.W["candidate_selector.successor_codebook"]

            anchor = anchor_token_ids.to(self.device, dtype=torch.long)
            if slots == 1:
                pred_ids = anchor[:, None, None].expand(B, 1, top_k)
            else:
                pred_ids = torch.cat((anchor[:, None, None].expand(B, 1, top_k), cand_ids[:, :-1, :]), dim=1)
            preds = pred_cb[pred_ids].float()
            keys = succ_cb[cand_ids].float()
            scores = unary_vals[:, :, None, :] + torch.einsum("bspr,bscr->bspc", preds * h_proj[:, :, None, :], keys)

            if all_greedy:
                init_idx = scores[:, 0, 0, :].argmax(dim=-1)
                path = [init_idx]
                if slots > 1:
                    local_maps = scores[:, 1:, :, :].argmax(dim=-1)
                    cur = init_idx
                    for s in range(slots - 1):
                        cur = local_maps[:, s, :].gather(-1, cur[:, None])[:, 0]
                        path.append(cur)
                path_idx = torch.stack(path, dim=1)
                tokens = cand_ids.gather(-1, path_idx.unsqueeze(-1)).squeeze(-1)
                q_rows = F.one_hot(path_idx, top_k).float()
                return tokens, cand_ids, q_rows

        greedy_mask = greedy_mask.to(self.device, dtype=torch.bool)
        if temperatures is None:
            temperatures = torch.ones((B,), dtype=torch.float32, device=self.device)
        else:
            temperatures = temperatures.to(self.device, dtype=torch.float32).clamp(min=1e-6)
        if uniforms is None:
            uniforms = torch.rand((B, slots), dtype=torch.float32, device=self.device)
        else:
            uniforms = uniforms.to(self.device, dtype=torch.float32)

        temps = temperatures.view(B, 1)
        init_probs = torch.softmax(scores[:, 0, 0, :] / temps, dim=-1)
        init_idx = uniforms[:, :1].ge(init_probs.cumsum(dim=-1)).sum(dim=-1).clamp_max(top_k - 1)
        init_idx = torch.where(greedy_mask, scores[:, 0, 0, :].argmax(dim=-1), init_idx)

        path = [init_idx]
        q_list = [torch.where(greedy_mask[:, None], F.one_hot(init_idx, top_k).float(), init_probs)]
        if slots > 1:
            trans_probs = torch.softmax(scores[:, 1:, :, :] / temps[:, None, None], dim=-1)
            local_maps = uniforms[:, 1:, None, None].ge(trans_probs.cumsum(dim=-1)).sum(dim=-1).clamp_max(top_k - 1)
            local_maps = torch.where(greedy_mask[:, None, None], scores[:, 1:, :, :].argmax(dim=-1), local_maps)
            cur = init_idx
            for s in range(slots - 1):
                nxt = local_maps[:, s, :].gather(-1, cur[:, None])[:, 0]
                row_q = trans_probs[:, s, :, :].gather(1, cur[:, None, None].expand(B, 1, top_k))[:, 0, :]
                row_q = torch.where(greedy_mask[:, None], F.one_hot(nxt, top_k).float(), row_q)
                path.append(nxt)
                q_list.append(row_q)
                cur = nxt

        path_idx = torch.stack(path, dim=1)  # [B, S]
        tokens = cand_ids.gather(-1, path_idx.unsqueeze(-1)).squeeze(-1)
        q_rows = torch.stack(q_list, dim=1)  # [B, S, K]
        return tokens, cand_ids, q_rows


class MuseDFlash2MTPTreeAdapter:
    """`MTPTreeDrafter` head adapter wrapping `MuseDFlash2Head` + per-slot `TapSink` + `AssistantLaneState`.

    Integrates cleanly with `engine/methods/serving/build.py` (`Family.head`), `MTPTreeDrafter`,
    `draft_meet.MEET` (`run_packed` across active lanes `B = 2..8`), and `side_slot` (`for_slot`).
    """

    ignores_streams = True

    def __init__(
        self,
        model: MuseDFlash2Head,
        srv,
        *,
        tap_cap: int = 2176,
    ):
        self.model = model
        self.fn = model
        self.cfg = model.cfg
        self.srv = srv
        self.depth = self.cfg.block_size - 1
        self.max_width = self.cfg.block_size
        self.captures = 0
        self.stats = {"stale": 0, "rounds": 0}
        self.st = type("MuseDFlash2State", (), {"length": 0})()
        self._pos = 0
        self._pend: tuple[int, int] | None = None
        self._last_tokens: list[list[int]] = []
        self._last_probs: list[list[float]] = []
        self._last_q: list | None = None
        self._last_tree_data: tuple | None = None
        self._sampler = None
        self._lane = model.make_lane_state()
        self._tap_cap = int(tap_cap)
        self.keyed = None
        self._s_policy: int | None = None
        if srv is not None:
            self._attach_sink(srv)

    def set_sampling(self, sampler) -> None:
        self._sampler = sampler

    def pre_commit(self, path: list[int]) -> None:
        """Under `QSE_RUNNER_PIPE=1`, commit accepted target rows + taps before launching the next draft."""
        if self.srv is not None and hasattr(self.srv, "pre_commit_tree"):
            self.srv.pre_commit_tree(path)

    def fixed_width(self, lanes: int) -> int:
        """Exact verify block width (anchor + E proposals) bounded cleanly to BLOCK_ROWS = 64 across C1..C8."""
        return tree_width_for_lanes(lanes)

    def _policy_s(self, dev: torch.device) -> int:
        if self._s_policy is None:
            from engine import keyed_noise as KN
            V = int(self.srv.fn.model.vocab) if self.srv is not None else int(self.cfg.vocab_size)
            self._s_policy = int(KN.policy(V, dev)[0])
        return self._s_policy

    def _attach_sink(self, srv) -> None:
        if getattr(srv.st, "tap_sink", None) is None:
            srv.st.tap_sink = TapSink(
                num_taps=len(self.cfg.target_layer_ids),
                hidden_size=self.cfg.hidden_size,
                cap=self._tap_cap,
                device=self.model.device,
                dtype=self.model.dtype,
            )
        if getattr(srv, "_muse_dflash2_hooks", False):
            return
        orig_restart = srv.restart
        orig_resume = getattr(srv, "resume_at", None)

        def _restart_hook():
            orig_restart()
            sink = getattr(srv.st, "tap_sink", None)
            if sink is not None:
                sink.reset()
            for h in srv.heads.values():
                if hasattr(h, "reset"):
                    h.reset()

        srv.restart = _restart_hook
        if callable(orig_resume):
            def _resume_hook(n: int):
                orig_resume(n)
                sink = getattr(srv.st, "tap_sink", None)
                if sink is not None:
                    sink.on_target_restore(int(n))
                for h in srv.heads.values():
                    if hasattr(h, "resume"):
                        h.resume(int(n))

            srv.resume_at = _resume_hook
        srv._muse_dflash2_hooks = True

    def for_slot(self, slot_srv) -> "MuseDFlash2MTPTreeAdapter":
        """Create a side-slot adapter sharing the exact same `MuseDFlash2Head` weights."""
        return MuseDFlash2MTPTreeAdapter(self.model, slot_srv, tap_cap=self._tap_cap)

    def reset(self) -> None:
        self._pos = 0
        self.st.length = 0
        self._pend = None
        self._last_tokens = []
        self._last_probs = []
        self._last_q = None
        self._last_tree_data = None
        self._sampler = None
        self.keyed = None
        self.model.reset_lane(self._lane)
        sink = None if self.srv is None else getattr(self.srv.st, "tap_sink", None)
        if sink is not None:
            sink.reset()

    def resume(self, n: int) -> None:
        n = int(n)
        self._pos = n
        self.st.length = n
        self._pend = None
        self._last_tokens = []
        self._last_probs = []
        self._last_q = None
        self._last_tree_data = None
        self.model.reset_lane(self._lane)

    def views(self) -> list:
        return []

    def capture_all(self) -> None:
        pass

    def keyed_for(self, sampler, start: int):
        """Stage exact position-keyed Philox seeds for seeded coupled sampling (`Sampler.coupled`)."""
        if sampler is None or not getattr(sampler, "coupled", False):
            return None
        from engine.sample import _key
        seed = sampler.seed
        keys = [_key(seed, int(start) + s) for s in range(self.depth)]
        temp = sampler.draft_temperature if getattr(sampler, "draft_temperature", None) is not None else sampler.temperature
        return (keys, 1.0 / max(float(temp), 1e-4))

    @torch.no_grad()
    def _sync_context(self, target_len: int) -> bool:
        sink = None if self.srv is None else getattr(self.srv.st, "tap_sink", None)
        if sink is None:
            return False
        ok = self.model.feed_context(self._lane, sink, target_len=int(target_len))
        if not ok:
            self.stats["stale"] += 1
        return ok

    @torch.no_grad()
    def prime(self, rows, nexts: list[int]) -> None:
        if not nexts:
            return
        self._pos += len(nexts)
        self.st.length = self._pos
        self._sync_context(self._pos)

    @torch.no_grad()
    def _run_pending(self) -> None:
        pend = self._pend
        self._pend = None
        if pend is None:
            return
        anchor, p1 = pend
        if not self._sync_context(p1):
            self._last_tokens = []
            self._last_probs = []
            self._last_q = None
            self._last_tree_data = None
            return
        self._run_batch([self], [anchor], [p1])

    @staticmethod
    @torch.no_grad()
    def _run_batch(heads: list["MuseDFlash2MTPTreeAdapter"], anchors: list[int], starts: list[int]) -> None:
        model = heads[0].model
        dev = model.device
        B = len(heads)
        spec_name = tree_spec_for_lanes(B)
        slots = tree_slots_for_lanes(B)
        E = len(MUSE_TREE_SPECS[spec_name])
        anchor_t = torch.tensor(anchors, dtype=torch.long, device=dev)
        states = [h._lane for h in heads]

        cands, scores = model.propose_lattice(states, anchor_t, starts, slots=slots)

        inv_ts: list[float] = []
        kds: list[list[int] | None] = []
        sampled_q_flags: list[bool] = []
        uniforms_rows: list[torch.Tensor] = []
        any_unif = False
        for h in heads:
            kd = h.keyed
            if kd is not None:
                keys_l, k_iv = kd
                kds.append(keys_l)
                inv_ts.append(float(k_iv))
                sampled_q_flags.append(False)
                uniforms_rows.append(torch.zeros((E,), device=dev, dtype=torch.float32))
            else:
                sm = h._sampler
                is_sampled = bool(sm is not None and getattr(sm, "on", False) and not getattr(sm, "coupled", False))
                kds.append(None)
                if is_sampled:
                    temp = sm.draft_temperature if getattr(sm, "draft_temperature", None) is not None else sm.temperature
                    inv_ts.append(1.0 / max(float(temp), 1e-4))
                    sampled_q_flags.append(True)
                    rng = sm._rng(dev) if hasattr(sm, "_rng") else None
                    uniforms_rows.append(torch.rand((E,), generator=rng, device=dev, dtype=torch.float32))
                    any_unif = True
                else:
                    inv_ts.append(0.0)
                    sampled_q_flags.append(False)
                    uniforms_rows.append(torch.zeros((E,), device=dev, dtype=torch.float32))

        unif_t = torch.stack(uniforms_rows, dim=0) if any_unif else None
        s_pol = heads[0]._policy_s(dev) if any(k is not None for k in kds) else 0
        toks_e, q_e, vq_e, pars, slot_of_e = walk_tree_batch(
            cands, scores, spec_name, inv_ts=inv_ts, uniforms=unif_t, noise_keys=kds, s_policy=s_pol,
        )
        toks_cpu = toks_e.cpu().tolist()
        vq_cpu = vq_e.cpu().tolist() if any(sampled_q_flags) else None
        ones_probs = [[1.0] for _ in range(E)]
        for b, h in enumerate(heads):
            t_b = [int(t) for t in toks_cpu[b]]
            h._last_tokens = [[t] for t in t_b]
            h._last_probs = ones_probs
            h._last_q = None
            h._last_tree_data = (
                t_b, pars, slot_of_e, cands[b], q_e[b],
                vq_cpu[b] if vq_cpu is not None else None,
                sampled_q_flags[b],
            )
            h.stats["rounds"] += 1

    @torch.no_grad()
    def launch(self, rows, nexts: list[int]) -> None:
        if not nexts:
            return
        anchor = int(nexts[-1])
        self._pos += len(nexts)
        # Prefer exact target state length when bound to a real Serving lane (immune to plain-turn/restore skips).
        srv_len = getattr(getattr(self.srv, "st", None), "length", None)
        if isinstance(srv_len, int) and srv_len >= 0:
            self._pos = srv_len
        self.st.length = self._pos
        self._pend = (anchor, self._pos)
        from engine.methods import draft_meet
        if draft_meet.MEET is not None and draft_meet.MEET(self):
            return
        self._run_pending()

    @staticmethod
    @torch.no_grad()
    def run_packed(heads: list["MuseDFlash2MTPTreeAdapter"]) -> None:
        active = [h for h in heads if h._pend is not None]
        if not active:
            return
        model = active[0].model
        items = []
        pends = []
        for h in active:
            anchor, p1 = h._pend
            h._pend = None
            sink = None if h.srv is None else getattr(h.srv.st, "tap_sink", None)
            items.append((h._lane, sink, int(p1)))
            pends.append((anchor, int(p1)))
        ok_flags = model.feed_context_batch(items)
        ready, anchors, starts = [], [], []
        for h, ok, (anchor, p1) in zip(active, ok_flags, pends):
            if ok:
                ready.append(h)
                anchors.append(anchor)
                starts.append(p1)
            else:
                h.stats["stale"] += 1
                h._last_tokens = []
                h._last_probs = []
                h._last_q = None
                h._last_tree_data = None
        if ready:
            MuseDFlash2MTPTreeAdapter._run_batch(ready, anchors, starts)

    def read_tree(self, anchor: int, max_nodes: int):
        """Return a lossless DFS pre-order `DraftTree` (with exact per-node `q` when sampled)."""
        from engine.tree import DraftTree
        data = self._last_tree_data
        m = max(0, int(max_nodes) - 1)
        if data is None or m <= 0:
            return DraftTree(tokens=[int(anchor)], parents=[-1], scores=[1.0], q=None)
        t_b, pars, slot_of_e, cands_b, q_b, vq_b, is_sampled_q = data
        k_keep = min(m, len(pars))
        toks = [int(anchor)] + t_b[:k_keep]
        parents = [-1] + list(pars[:k_keep])
        scores = [1.0] * len(toks)
        if is_sampled_q and vq_b is not None:
            q_list = [None] + [
                (cands_b[slot_of_e[e]], q_b[e]) if vq_b[e] else None
                for e in range(k_keep)
            ]
            if not any(v is not None for v in q_list):
                q_list = None
        else:
            q_list = None
        return DraftTree(tokens=toks, parents=parents, scores=scores, q=q_list)

    def read(self) -> tuple[list, list]:
        return self._last_tokens, self._last_probs

    def read_q(self):
        # Always populate `tree.q` directly inside `read_tree()` so `mtp_drafter.py` never touches unbound `tok`.
        return None
