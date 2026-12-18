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
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.models.muse_glimmer.config import MuseAssistantConfig
from engine.models.muse_glimmer.names import LoadedMuseAssistant, MuseNVFP4Weight

# Explicit validated C1..C8 chain schedules (number of drafted proposal slots S <= 15).
DEFAULT_CHAIN_BY_CONCURRENCY: dict[int, int] = {
    1: 15,
    2: 15,
    3: 9,
    4: 7,
    5: 5,
    6: 4,
    7: 3,
    8: 3,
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


def _linear_w4a16(x: torch.Tensor, w, *, out_fp32: bool = False) -> torch.Tensor:
    """Strict W4A16 (or BF16) linear for DFlash-2 assistant projections (never W4A4/FP8)."""
    if isinstance(w, list):
        parts = [_linear_w4a16(x, p, out_fp32=out_fp32) for p in w]
        return torch.cat(parts, dim=-1)
    if isinstance(w, MuseNVFP4Weight):
        return w.matmul_ref(x, mode="w4a16", f32=out_fp32)
    # Plain BF16 / EXL3 fallback
    if hasattr(w, "trellis"):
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
        max_block: int = 32,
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
        self.ring[slots, tap_idx].copy_(src.to(self.device, self.dtype))
        if tap_idx == self.num_taps - 1:
            self.pos.index_copy_(0, slots, abs_pos)
            self.valid_to = start_pos + T
            self.valid_from = max(self.valid_from, self.valid_to - self.cap)
            if self.valid_from > self.valid_to:
                self.valid_from = p0

    def record_scratch(self, tap_idx: int, h: torch.Tensor) -> None:
        """Record speculative block rows `[M, H]` into scratch (never mutating the committed ring)."""
        M = int(h.shape[0])
        if M > self.max_block:
            raise ValueError(f"TapSink scratch overflow: M={M} > max_block={self.max_block}")
        self.scratch[:M, tap_idx].copy_(h.to(self.device, self.dtype))

    def commit_scratch(self, accepted_idx: torch.Tensor, dst_pos: torch.Tensor) -> None:
        """Scatter accepted speculative rows from scratch into the ring at `dst_pos % cap`."""
        k = int(accepted_idx.numel())
        if k == 0:
            return
        idx = accepted_idx.to(self.device, dtype=torch.long)
        dst = dst_pos.to(self.device, dtype=torch.long)
        slots = dst % self.cap
        self.ring[slots].copy_(self.scratch.index_select(0, idx))
        self.pos.index_copy_(0, slots, dst)
        new_end = int(dst[-1].item()) + 1
        self.valid_to = new_end
        self.valid_from = max(self.valid_from, self.valid_to - self.cap)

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
        if L <= self.valid_to and need_from >= self.valid_from:
            # Verify slot positions match verbatim (guards against overwritten wraparound).
            abs_p = torch.arange(need_from, L, device=self.device, dtype=torch.long)
            slots = abs_p % self.cap
            if bool((self.pos.index_select(0, slots) == abs_p).all()):
                self.valid_to = L
                self.fed_to = min(self.fed_to, L)
                return True
        self.reset()
        return False

    def gather_range(self, start_pos: int, end_pos: int) -> torch.Tensor:
        """Gather concatenated `[end_pos - start_pos, num_taps * H]` taps for exact positions."""
        if end_pos <= start_pos:
            return torch.empty((0, self.num_taps * self.hidden_size), dtype=self.dtype, device=self.device)
        if start_pos < self.valid_from or end_pos > self.valid_to:
            raise RuntimeError(
                f"TapSink missing range [{start_pos}, {end_pos}); valid=[{self.valid_from}, {self.valid_to})"
            )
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
    sink_gen: int = -1


class MuseDFlash2Head:
    """Muse Glimmer 1.5 5-layer DFlash-2 assistant drafter (CPU/GPU reference & serving interface)."""

    def __init__(
        self,
        loaded: LoadedMuseAssistant,
        embed_weight,
        lm_head_weight,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.cfg: MuseAssistantConfig = loaded.cfg
        self.W = loaded.W
        self.embed_weight = embed_weight  # Raw un-normed target embed_tokens (W4A16 or BF16)
        self.lm_head_weight = lm_head_weight  # Raw target lm_head (multiplier=1.0, NO softcap!)
        self.device = torch.device(device)
        self.dtype = dtype

    def make_lane_state(self) -> AssistantLaneState:
        c = self.cfg
        return AssistantLaneState(
            k_ring=torch.zeros((c.num_hidden_layers, c.num_key_value_heads, c.sliding_window, c.head_dim),
                               dtype=self.dtype, device=self.device),
            v_ring=torch.zeros((c.num_hidden_layers, c.num_key_value_heads, c.sliding_window, c.head_dim),
                               dtype=self.dtype, device=self.device),
            wpos=torch.full((c.sliding_window,), -1, dtype=torch.long, device=self.device),
            ctx_len=0,
            sink_gen=-1,
        )

    def reset_lane(self, state: AssistantLaneState) -> None:
        state.wpos.fill_(-1)
        state.ctx_len = 0
        state.sink_gen = -1

    def _raw_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        if isinstance(self.embed_weight, MuseNVFP4Weight):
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
        if need_start < sink.valid_from or target_len > sink.valid_to:
            self.reset_lane(state)
            return False
        if need_start >= target_len:
            return True

        taps = sink.gather_range(need_start, target_len).to(self.device, self.dtype)
        pos = torch.arange(need_start, target_len, device=self.device, dtype=torch.long)
        slots = pos % W

        ctx_h = _linear_w4a16(taps, self.W["fc"])
        ctx_h = _rms_norm_qwen3(ctx_h, self.W["hidden_norm.weight"], c.rms_norm_eps)

        Hk, D = c.num_key_value_heads, c.head_dim
        for li in range(c.num_hidden_layers):
            sa = f"layers.{li}.self_attn."
            kv = _linear_w4a16(ctx_h, self.W[sa + "kv_proj"])
            k, v = kv.split(Hk * D, dim=-1)
            k = _rms_norm_qwen3(k.view(-1, Hk, D), self.W[sa + "k_norm.weight"], c.rms_norm_eps)
            k = _neox_rope(k, pos, c.rope_theta)
            v = v.view(-1, Hk, D)
            state.k_ring[li].index_copy_(1, slots, k.transpose(0, 1))
            state.v_ring[li].index_copy_(1, slots, v.transpose(0, 1))
        state.wpos.index_copy_(0, slots, pos)
        state.ctx_len = target_len
        sink.fed_to = target_len
        return True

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
        pos_list = [torch.arange(int(p), int(p) + BLK, device=self.device, dtype=torch.long) for p in start_positions]
        pos_flat = torch.cat(pos_list, dim=0)  # [M]

        h = self._raw_embed(toks).reshape(M, H)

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

            # Q, K, V projections (strict W4A16)
            q = _linear_w4a16(x, self.W[sa + "q_proj"]).view(M, Hq, D)
            kv = _linear_w4a16(x, self.W[sa + "kv_proj"])
            k_blk, v_blk = kv.split(Hk * D, dim=-1)
            k_blk = k_blk.view(M, Hk, D)
            v_blk = v_blk.view(M, Hk, D)

            q = _neox_rope(_rms_norm_qwen3(q, self.W[sa + "q_norm.weight"], c.rms_norm_eps), pos_flat, c.rope_theta)
            k_blk = _neox_rope(_rms_norm_qwen3(k_blk, self.W[sa + "k_norm.weight"], c.rms_norm_eps), pos_flat, c.rope_theta)

            # Per-lane bidirectional-in-block + sliding-window-causal-to-context attention
            attn_outs = []
            for bi, st in enumerate(states):
                r0, r1 = bi * BLK, (bi + 1) * BLK
                qb = q[r0:r1]          # [BLK, Hq, D]
                kb = k_blk[r0:r1]      # [BLK, Hk, D]
                vb = v_blk[r0:r1]      # [BLK, Hk, D]
                p_start = int(start_positions[bi])
                q_pos = pos_list[bi]   # [BLK]

                # Gather valid context ring rows strictly before p_start within sliding window
                valid_mask = (st.wpos >= 0) & (st.wpos < p_start) & ((p_start + BLK - 1 - st.wpos) < W)
                # Keep exact ordering by position for deterministic accumulation
                valid_slots = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                if valid_slots.numel() > 0:
                    c_pos = st.wpos.index_select(0, valid_slots)
                    order = torch.argsort(c_pos)
                    valid_slots = valid_slots.index_select(0, order)
                    c_pos = c_pos.index_select(0, order)
                    kc = st.k_ring[li].index_select(1, valid_slots).transpose(0, 1)  # [Nc, Hk, D]
                    vc = st.v_ring[li].index_select(1, valid_slots).transpose(0, 1)
                    k_all = torch.cat((kc, kb), dim=0)
                    v_all = torch.cat((vc, vb), dim=0)
                    # Mask: context row p visible to query q_pos[r] iff q_pos[r] - p < W; block rows always visible
                    ctx_allow = (q_pos[:, None] - c_pos[None, :]) < W  # [BLK, Nc]
                    blk_allow = torch.ones((BLK, BLK), dtype=torch.bool, device=self.device)
                    allow = torch.cat((ctx_allow, blk_allow), dim=1)  # [BLK, Nc + BLK]
                else:
                    k_all, v_all = kb, vb
                    allow = torch.ones((BLK, BLK), dtype=torch.bool, device=self.device)

                # Compute exact FP32 attention scores over [Hq, BLK, Nk]
                qf = qb.transpose(0, 1).float()  # [Hq, BLK, D]
                kf = k_all.transpose(0, 1).repeat_interleave(rep, dim=0).float()  # [Hq, Nk, D]
                vf = v_all.transpose(0, 1).repeat_interleave(rep, dim=0).float()
                scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
                scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                ob = torch.matmul(probs, vf).transpose(0, 1).to(self.dtype).reshape(BLK, Hq * D)
                attn_outs.append(ob)

            o = _linear_w4a16(torch.cat(attn_outs, dim=0), self.W[sa + "o_proj"])
            o = grouped_causal_conv(
                o, a_coeff[:, 1], self.W[lp + "attention_conv.base_kernel"][1],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            h = (residual.float() + o.float()).to(self.dtype)

            # MLP with mlp_conv
            residual = h
            x2 = _rms_norm_qwen3(h, self.W[lp + "post_attention_layernorm.weight"], c.rms_norm_eps)
            m_coeff = F.linear(x2, self.W[lp + "mlp_conv.kernel_projection.weight"].to(x2.dtype))
            m_coeff = m_coeff.view(M, 2, c.conv_kernel_size, H // c.conv_group_size)
            x2 = grouped_causal_conv(
                x2, m_coeff[:, 0], self.W[lp + "mlp_conv.base_kernel"][0],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            gu = _linear_w4a16(x2, self.W[ml + "gate_up"])
            g, u = gu.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(self.dtype)
            m_out = _linear_w4a16(act, self.W[ml + "down_proj"])
            m_out = grouped_causal_conv(
                m_out, m_coeff[:, 1], self.W[lp + "mlp_conv.base_kernel"][1],
                block_size=BLK, group_size=c.conv_group_size, taps=c.conv_kernel_size,
            )
            h = (residual.float() + m_out.float()).to(self.dtype)

        return h.view(B, BLK, H)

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
        validate_tree_topology(block_size=c.block_size, slots=slots, parents=list(range(slots)), top_k=c.selector_top_k)

        block_h = self.forward_blocks(states, anchor_token_ids, start_positions)  # [B, 16, H]
        slot_h = block_h[:, 1:1 + slots, :].reshape(B * slots, c.hidden_size)

        # Raw shared target lm_head (output_multiplier=1.0, NO softcap!)
        logits = _linear_w4a16(slot_h, self.lm_head_weight, out_fp32=True)
        if logits.shape[-1] > c.vocab_size:
            logits = logits[:, :c.vocab_size]
        top_k = c.selector_top_k
        unary_vals, cand_ids = torch.topk(logits, top_k, dim=-1)
        unary_vals = unary_vals.view(B, slots, top_k)
        cand_ids = cand_ids.view(B, slots, top_k)

        # CandidateSelector lattice scoring:
        #   score[b, s, p, c] = unary[b, s, c] + <A[pred[b, s, p]] * proj(h[b, s]), B[c]>
        h_proj = F.linear(
            slot_h.float(), self.W["candidate_selector.hidden_projection.weight"].float()
        ).view(B, slots, c.selector_rank)
        pred_cb = self.W["candidate_selector.predecessor_codebook"].float()
        succ_cb = self.W["candidate_selector.successor_codebook"].float()

        anchor = anchor_token_ids.to(self.device, dtype=torch.long)
        if slots == 1:
            pred_ids = anchor[:, None, None].expand(B, 1, top_k)
        else:
            pred_ids = torch.cat((anchor[:, None, None].expand(B, 1, top_k), cand_ids[:, :-1, :]), dim=1)
        preds = pred_cb[pred_ids]  # [B, S, K, R]
        keys = succ_cb[cand_ids]   # [B, S, K, R]
        scores = unary_vals[:, :, None, :] + torch.einsum("bspr,bscr->bspc", preds * h_proj[:, :, None, :], keys)

        if greedy_mask is None:
            greedy_mask = torch.ones((B,), dtype=torch.bool, device=self.device)
        else:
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

    def __init__(
        self,
        model: MuseDFlash2Head,
        srv,
        *,
        tap_cap: int = 2176,
    ):
        self.model = model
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
        self._lane = model.make_lane_state()
        self._tap_cap = int(tap_cap)
        self._keyed = None
        if srv is not None:
            self._attach_sink(srv)

    def _attach_sink(self, srv) -> None:
        if getattr(srv.st, "tap_sink", None) is None:
            srv.st.tap_sink = TapSink(
                n_taps=len(self.cfg.target_layer_ids),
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
        self.model.reset_lane(self._lane)

    def views(self) -> list:
        return []

    def capture_all(self) -> None:
        pass

    def keyed_for(self, sampler, start: int):
        self._keyed = (sampler, int(start))
        return None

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
            return
        self._run_batch([self], [anchor], [p1])

    @staticmethod
    @torch.no_grad()
    def _run_batch(heads: list["MuseDFlash2MTPTreeAdapter"], anchors: list[int], starts: list[int]) -> None:
        model = heads[0].model
        dev = model.device
        B = len(heads)
        slots = model.cfg.block_size - 1
        anchor_t = torch.tensor(anchors, dtype=torch.long, device=dev)
        states = [h._lane for h in heads]
        toks, _cands, q_rows = model.propose_chains(states, anchor_t, starts, slots=slots)
        toks_cpu = toks.cpu().tolist()
        # Use max q_row probability as confidence proxy for StairCut (1.0 under greedy walk)
        probs_cpu = q_rows.max(dim=-1).values.cpu().tolist()
        for b, h in enumerate(heads):
            h._last_tokens = [[int(t)] for t in toks_cpu[b]]
            h._last_probs = [[float(p)] for p in probs_cpu[b]]
            h.stats["rounds"] += 1

    @torch.no_grad()
    def launch(self, rows, nexts: list[int]) -> None:
        if not nexts:
            return
        anchor = int(nexts[-1])
        self._pos += len(nexts)
        self.st.length = self._pos
        self._pend = (anchor, self._pos)
        from engine.drafters import draft_meet
        if draft_meet.MEET is not None and draft_meet.MEET(self):
            return
        self._run_pending()

    @staticmethod
    @torch.no_grad()
    def run_packed(heads: list["MuseDFlash2MTPTreeAdapter"]) -> None:
        active = [h for h in heads if h._pend is not None]
        if not active:
            return
        ready, anchors, starts = [], [], []
        for h in active:
            anchor, p1 = h._pend
            h._pend = None
            if h._sync_context(p1):
                ready.append(h)
                anchors.append(anchor)
                starts.append(p1)
            else:
                h._last_tokens = []
                h._last_probs = []
        if ready:
            MuseDFlash2MTPTreeAdapter._run_batch(ready, anchors, starts)

    def read(self) -> tuple[list, list]:
        return self._last_tokens, self._last_probs
