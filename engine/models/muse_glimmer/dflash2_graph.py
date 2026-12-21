"""CUDA Graph cache (Graph A: context feed, Graph B: packed proposal) for Muse DFlash-2 assistant.

Both graphs operate strictly on static pooled KV rings (`_k_pool`, `_v_pool`) and pre-allocated
RoPE tables (sized to `max(262144, max_len + 64)` and shared via `KMG._ROPE_CACHE`; invalidated and
recaptured cleanly via `_ensure_rope` if a sequence grows beyond the pre-allocated table). Dynamic SWA context windows
(`[max(ctx_floor, p_start - 2047), p_start)`) execute natively on-device inside `dflash_attn_packed`
with zero host syncs and zero padding to 2048.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine import capture_lock
from tools import k_muse_glimmer as KMG

FEED_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64)


def _pick_feed_bucket(n: int) -> int | None:
    for b in FEED_BUCKETS:
        if n <= b:
            return b
    return None


class DFlash2GraphCache:
    """Dedicated CUDA Graph cache for `MuseDFlash2Head` (`feed_context_batch` and `propose_chains`)."""

    def __init__(self, head):
        self.head = head
        self.device = head.device
        self._stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None
        self._feed_graphs: dict[int, tuple] = {}
        self._propose_graphs: dict[tuple[int, int], tuple] = {}

    def drop(self) -> None:
        self._feed_graphs.clear()
        self._propose_graphs.clear()

    def _build_feed_graph(self, bucket: int):
        h = self.head
        c = h.cfg
        dev = self.device
        taps_buf = torch.zeros((bucket, 5 * c.hidden_size), dtype=h.dtype, device=dev)
        pos_buf = torch.zeros((bucket,), dtype=torch.long, device=dev)
        lanes_buf = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        slots_buf = torch.zeros((bucket,), dtype=torch.long, device=dev)
        n_valid_buf = torch.zeros((1,), dtype=torch.int64, device=dev)

        def body():
            h._feed_body_pooled(taps_buf, pos_buf, lanes_buf, slots_buf, n_valid_buf)

        # Warm up outside capture on private stream (n_valid=0 so KV rings are NOT mutated during warmup/capture!).
        with capture_lock.GUARD:
            cur = torch.cuda.current_stream(dev)
            self._stream.wait_stream(cur)
            with torch.cuda.stream(self._stream):
                for _ in range(2):
                    body()
            cur.wait_stream(self._stream)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with capture_lock.LOCK, torch.cuda.graph(g, pool=self._pool, stream=self._stream):
                body()
            torch.cuda.synchronize(dev)

        entry = (g, taps_buf, pos_buf, lanes_buf, slots_buf, n_valid_buf)
        self._feed_graphs[bucket] = entry
        return entry

    def run_feed(
        self,
        taps: torch.Tensor,
        pos: torch.Tensor,
        lanes: torch.Tensor,
        slots: torch.Tensor,
    ) -> bool:
        n = int(taps.shape[0])
        bucket = _pick_feed_bucket(n)
        if bucket is None or self._stream is None:
            return False
        entry = self._feed_graphs.get(bucket)
        if entry is None:
            entry = self._build_feed_graph(bucket)
        g, taps_buf, pos_buf, lanes_buf, slots_buf, n_valid_buf = entry
        taps_buf[:n].copy_(taps)
        pos_buf[:n].copy_(pos)
        if n < bucket:
            pos_buf[n:].zero_()
        lanes_buf[:n].copy_(lanes)
        slots_buf[:n].copy_(slots)
        n_valid_buf.fill_(n)
        g.replay()
        return True

    def _build_propose_graph(self, B: int, slots: int):
        h = self.head
        c = h.cfg
        dev = self.device
        anchor_buf = torch.zeros((B,), dtype=torch.long, device=dev)
        meta_i64_buf = torch.zeros((2 * B,), dtype=torch.long, device=dev)
        p_starts_buf = meta_i64_buf[:B]
        ctx_floors_buf = meta_i64_buf[B:]
        lane_ids_buf = torch.zeros((B,), dtype=torch.int32, device=dev)
        # Pre-filled `[B, BLK]` mask tokens buffer (slot 0 overwritten in graph from `anchor_buf`).
        toks_buf = torch.full((B, c.block_size), c.mask_token_id, dtype=torch.long, device=dev)
        arange_blk = torch.arange(c.block_size, dtype=torch.long, device=dev)

        out_holder: list = []

        def body():
            scores, cand_ids, tokens_g, q_g = h._propose_core_pooled(
                anchor_buf, p_starts_buf, ctx_floors_buf, lane_ids_buf,
                toks_buf, arange_blk, slots=slots,
            )
            out_holder.clear()
            out_holder.append((scores, cand_ids, tokens_g, q_g))

        # Capture under GUARD on private stream (read-only on KV rings, safe to warm up directly).
        with capture_lock.GUARD:
            cur = torch.cuda.current_stream(dev)
            self._stream.wait_stream(cur)
            with torch.cuda.stream(self._stream):
                for _ in range(2):
                    body()
            cur.wait_stream(self._stream)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with capture_lock.LOCK, torch.cuda.graph(g, pool=self._pool, stream=self._stream):
                body()
            torch.cuda.synchronize(dev)

        scores_out, cand_out, toks_out, q_out = out_holder[0]
        entry = (
            g, anchor_buf, meta_i64_buf, lane_ids_buf, toks_buf, arange_blk,
            scores_out, cand_out, toks_out, q_out,
        )
        self._propose_graphs[(B, slots)] = entry
        return entry

    def run_propose(
        self,
        anchor_token_ids: torch.Tensor,
        p_starts: list[int],
        ctx_floors: list[int],
        lane_ids: list[int],
        slots: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(p_starts)
        key = (B, int(slots))
        entry = self._propose_graphs.get(key)
        if entry is None:
            entry = self._build_propose_graph(B, int(slots))
        (
            g, anchor_buf, meta_i64_buf, lane_ids_buf, _toks_buf, _arange_blk,
            scores_out, cand_out, toks_out, q_out,
        ) = entry
        anchor_buf.copy_(anchor_token_ids.to(self.device, dtype=torch.long))
        meta_i64_buf.copy_(torch.tensor(p_starts + ctx_floors, dtype=torch.long, device=self.device))
        lane_ids_buf.copy_(torch.tensor(lane_ids, dtype=torch.int32, device=self.device))
        g.replay()
        return scores_out, cand_out, toks_out, q_out
