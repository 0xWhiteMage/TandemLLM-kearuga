"""SPD-374: consecutive prompt chunks of one Hy4-flash sequence LAYER-major on the fixed-order prefill pass,
each chunk's rows bit for bit its own chunk-major forward's (`Hy4FlashEngine.prefill`, chunk after chunk).

A chunk-major prefill runs each 4,096-row chunk through all 42 layers before the next chunk starts, reading
every MoE layer's 512 routed experts once per chunk. Here consecutive chunks in a window (default 8,192 rows =
2x4,096) pass layer `li` together: attention runs a chunk at a time in chunk order (writing `st.lat[li]`,
`st.ik[li]`, `st.gk[li]`, and `st.win[li]` so chunk `c + 1` sees chunk `c`'s exact state), and each MoE layer's
routed experts run ONCE across all chunks in the window (`_moe_joint` -> `NV.moe_grouped_hy4`), decoding each
layer's EXL3 slabs once (`slab_cache_*`) and reusing workspace buffers via `NV.pf_workspace()`.
"""

from __future__ import annotations

import torch

from engine.settings import SETTINGS as _S

#: SPD-374: max rows per layer-major prefill window (multiple of PREFILL_CHUNK); 0 disables layer-major
ROWS = int(_S.get("HY4_PF_WINDOW") or 0)
#: extra device memory per row beyond one chunk (held streams + merged expert buffers)
ROW_BYTES = 180 * 1024
#: free memory headroom preserved for unified memory and concurrent decode slots
MARGIN = 6 << 30
#: window memory pricing above chunk-major workspace (`window_bytes`, gated by cache.py WINDOW_GRANT)
WIN_FIXED = int(1.00 * (1 << 30))
WIN_ROW = 180_000
WIN_MARGIN = 1.15


def rows_now(chunk: int, cap: int) -> int:
    """Largest layer-major window that fits in current free device memory less `MARGIN` (multiple of `chunk`)."""
    if cap <= chunk:
        return chunk
    if not torch.cuda.is_available():
        return cap
    from engine.cache import cuda_stats
    free, _ = torch.cuda.mem_get_info()
    reserved, allocated = cuda_stats("reserved_bytes.all.current", "allocated_bytes.all.current")
    free += reserved - allocated
    fit = chunk + max(0, free - MARGIN) // ROW_BYTES
    return max(chunk, min(cap, fit // chunk * chunk))


def window_bytes(rows: int, chunk: int) -> int:
    """Extra bytes a window of `rows` rows takes above chunk-major workspace; 0 for one chunk or less."""
    if rows <= chunk:
        return 0
    return int(WIN_MARGIN * (WIN_FIXED + WIN_ROW * (rows - chunk)))


def plan_bytes(lens: list, cap: int, chunk: int, section: int = 0, lines: bool = False) -> int:
    """Peak extra memory asked of the server memory policy (`WINDOW_GRANT`) before running a window plan."""
    wins = [sum(int(lens[i]) for i in g) for g in groups(lens, cap) if len(g) > 1]
    if not wins:
        return 0
    return max(window_bytes(w, chunk) for w in wins) + (len(lens) * int(section) if lines else 0)


def groups(lens: list, cap: int) -> list:
    """Partition chunk indices in order into consecutive windows totaling at most `cap` rows."""
    out, cur, n = [], [], 0
    for i, T in enumerate(lens):
        if cur and n + int(T) > cap:
            out.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += int(T)
    if cur:
        out.append(cur)
    return out


def ok(fn, st) -> bool:
    """Whether layer-major prefill can run on `st`: fixed-order fused CUDA prefill, text only."""
    return bool(fn.prefill_v2 and fn.fused and st.mm is None and not st.delta)


@torch.no_grad()
def window(fn, toks: list, st, head: bool = True, snap=None) -> tuple:
    """Run consecutive chunks `toks` `[T_c]` layer-major from `st.length` on ->
    `(logits fp32 [1, vocab] of last chunk's last row or None, [hidden [T_c, H] per chunk])`.
    Leaves `st` bit-equal to chunk-major `fn.prefill` across all layers and states.

    `snap(ci, li)` is called right after chunk `ci` (for `ci < len(toks) - 1`) finishes layer `li` attention
    so `Hy4FlashServing.prefill_window` can capture per-chunk `win.{li}` rings and `pick_q`/`pick_ok`.
    """
    from engine.models.hy4_flash import engine as E_
    from engine.models.hy4_flash import native as NV
    from tools import exl3_linear as X

    cfg = fn.cfg
    C = len(toks)
    L0 = st.length
    n_ctx = st.hist.shape[0]
    n_gram = cfg.engram_max_ngram_size
    dev = fn.device

    if st.gk_dirty:
        E_._mirror(st, cfg.index_kpool)

    # Prepare chunk metadata and sequential n-gram histories before launching layers
    toks_cpu = [t.reshape(-1).to(torch.int64).cpu() for t in toks]
    total = sum(int(t.shape[0]) for t in toks_cpu)
    if L0 + total > st.cap:
        raise ValueError(f"the state holds {L0} of {st.cap} rows: no room for {total} more")

    hist_cur = torch.tensor(st.hist_host, dtype=torch.int64) if st.hist_host is not None else st.hist.cpu()
    begun = []
    cur_l = L0
    for t in toks_cpu:
        T = int(t.shape[0])
        slots = torch.arange(cur_l, cur_l + T, device=dev)
        live = t != cfg.engram_pad_id
        for skip in (cfg.image_token_id, cfg.video_token_id):
            if skip is not None:
                live = live & (t != skip)
        full = torch.cat((hist_cur, t))
        hist_cur = full[-n_ctx:]
        grams = torch.stack([full[n_ctx - j: n_ctx - j + T] for j in range(n_gram)], dim=-1) if fn.hashes else None
        begun.append((t, T, cur_l, slots, live, full, grams))
        cur_l += T

    # Submit Engram reads layer-by-layer across chunks so Layer 1 lands before Layer 11
    reads = [{} for _ in range(C)]
    if fn.hashes:
        if fn._reader is None:
            from concurrent.futures import ThreadPoolExecutor
            fn._reader = ThreadPoolExecutor(1, thread_name_prefix="hy4-table-rows")
        for li in fn._elayers:
            for ci, b in enumerate(begun):
                ids = fn.hashes[li].ids(b[6])
                reads[ci][li] = fn._submit_engram(li, ids)

    cs = []
    for ci, (t, T, cL0, slots, live, full, _) in enumerate(begun):
        rope = None
        if fn.prefill_fast:
            pos3 = fn._pos3_at(st, torch.arange(cL0, cL0 + T))
            rope = {kind: tuple(v.contiguous() for v in fn.rope(pos3, kind)) for kind in set(cfg.layer_types)}
        h = fn._embed_chunk(t, st, cL0).unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        cs.append({
            "st": st, "T": T, "L0": cL0, "slots": slots, "live": live.to(dev),
            "full": full, "reads": reads[ci], "h": h, "pend": None, "rope": rope,
        })

    X.slab_cache_on()
    try:
        with NV.pf_workspace():
            for li in range(cfg.num_hidden_layers):
                xs = []
                for ci, c in enumerate(cs):
                    st.length = c["L0"]
                    xs.append(fn._v2_attn(c, li))
                    if snap is not None and ci < C - 1:
                        snap(ci, li)
                if cfg.is_dense_mlp(li) or li not in fn.banks or not fn._experts_joinable([x for x, _ in xs]):
                    for c, (x, post) in zip(cs, xs):
                        c["pend"] = (fn._mlp_chunk_v2(x, li), post)
                else:
                    ys = fn._moe_joint([x for x, _ in xs], li)
                    for c, (x, post), y in zip(cs, xs, ys):
                        c["pend"] = (y, post)
                X.slab_cache_clear()
                if li + 1 < cfg.num_hidden_layers:
                    fn._yield_layer()
    except Exception:
        st.length = L0
        raise
    finally:
        X.slab_cache_off()

    hs = [fn._final_v2(c["h"], c["pend"]) for c in cs]
    last_tail = cs[-1]["full"][-n_ctx:]
    st.hist.copy_(last_tail)
    st.hist_host = [int(v) for v in last_tail.tolist()]
    st.length = cur_l
    st.picks_at = st.length if fn.pick_layers else -1
    st.btok, st.bparents = [], []
    st.prompt_hidden = fn.prompt_hidden = hs[-1]
    fn.stats["prefill_rows"] += total
    lg = fn.head(hs[-1][-1:]) if head else None
    return lg, hs
