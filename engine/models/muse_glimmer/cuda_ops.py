"""CUDA format, attention, fast-commit, and runtime dispatch helpers for Muse Glimmer 1.5."""

from __future__ import annotations

import torch

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props
from engine.models.muse_glimmer.names import MuseNVFP4Weight
from engine.settings import SETTINGS as _S
from tools import k_muse_exl3_prefill as PFP8
from tools import k_muse_exl3_rows as KEX
from tools import k_muse_glimmer as KMG


class MuseNVFP4Format(Format):
    """Strict ModelOpt NVFP4 format (`static_w4a4`, `dynamic_w4a4`, or `w4a16`) with exact row-invariant fallback."""

    name = "muse_nvfp4"

    def __init__(self, rows_max: int = 64):
        self.rows_max = int(rows_max)

    def handles(self, w) -> bool:
        return isinstance(w, MuseNVFP4Weight)

    def bind(self, w: MuseNVFP4Weight, regime: str, device=None, rows: int | None = None) -> Product:
        dev = torch.device(device) if device is not None else w.device
        fast_static = bool(
            dev.type == "cuda"
            and w.product == "static_w4a4"
            and w.input_scale is not None
            and w.w_s2.numel() == 1
            and w.N % 128 == 0
            and w.K % 128 == 0
            and KMG._have_flashinfer_fp4()
        )
        fast_w4a16 = bool(
            dev.type == "cuda"
            and w.product == "w4a16"
            and w.w_s2.numel() == 1
            and w.K % 128 == 0
            and KMG.HAVE_TRITON
        )
        if fast_static:
            KMG.warmup_nvfp4_weight(w)

            def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                y = KMG.nvfp4_static_w4a4(x2, w, out=None if f32 else out)
                if f32:
                    y = y.to(torch.float32)
                    return y if out is None else out.copy_(y)
                return y

            launch_tag = "muse_nvfp4.fi_cutlass_w4a4"
        elif fast_w4a16:
            use_fp8_attn = bool(
                regime == "chunk"
                and not w.out_fp32
                and w.N <= 16384
                and _S.get("MUSE_NVFP4_FP8_ATTN") != "0"
            )
            if use_fp8_attn:
                PFP8.prepare_nvfp4_fp8_cache(w)

                def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                    if not f32 and int(x2.shape[0]) >= 512:
                        return PFP8.nvfp4_attn_prefill_fp8(x2, w, out=out)
                    return KMG.nvfp4_w4a16(x2, w, out=out, f32=bool(f32 or w.out_fp32))

                launch_tag = "muse_nvfp4.fp8_attn_prefill"
            else:
                def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                    return KMG.nvfp4_w4a16(x2, w, out=out, f32=bool(f32 or w.out_fp32))

                launch_tag = "muse_nvfp4.sm121_w4a16"
        else:
            def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                y = w.matmul_ref(x2, mode=w.product, f32=bool(f32 or w.out_fp32))
                return y if out is None else out.copy_(y)

            launch_tag = f"muse_nvfp4.{w.product}_ref"

        props = Props(True, "R", regime == "chunk")
        return Product(
            run,
            props,
            launches=(launch_tag,),
            scalars={
                "format": self.name,
                "product": w.product,
                "N": w.N,
                "K": w.K,
                "has_input_scale": w.input_scale is not None,
                "out_fp32": bool(w.out_fp32),
            },
        )


def apply_gate(o_flat: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if o_flat.is_cuda:
        return (o_flat.float() * torch.sigmoid(gate.float())).to(o_flat.dtype)
    rows = int(o_flat.shape[0])
    return torch.cat(
        [(o_flat[i:i + 1].float() * torch.sigmoid(gate[i:i + 1].float())).to(o_flat.dtype) for i in range(rows)],
        dim=0,
    )


def attend_rows_lane_cuda(op, p, qkvg_lane: torch.Tensor, *, write: bool) -> torch.Tensor | None:
    if not (qkvg_lane.is_cuda and KMG.HAVE_TRITON and qkvg_lane.dtype == torch.bfloat16):
        return None
    d, st = p.d, p.state
    M = int(qkvg_lane.shape[0])
    qd = op.hq * op.D
    gate = qkvg_lane[:, -qd:]
    pos = d["pos"]
    slot = d["slot"]
    cos, sin = op._get_rope(qkvg_lane.device, st.cap + 64)
    bufs = p.rb.setdefault("attn", {})
    if op.window is not None:
        W = op.window
        sc = p.rb["scratch"]
        bk, bv = sc[op.bk], sc[op.bv]
        q = KMG.attn_prep_cuda(
            qkvg_lane, pos, slot, bk, bv,
            hq=op.hq, hk=op.hk, d=op.D,
            qk_eps=op.qk_eps, qk_scale=op.qk_scale,
            cos=cos, sin=sin, use_slot=False,
        )
        gated = KMG.attn_rows_cuda(
            q, gate, st[op.k], st[op.v], bk, bv,
            d["ctl"], d["anc"], KMG.SWA_NS, window=W, bufs=bufs,
        )
        if write:
            slot_l = slot.to(torch.long)
            dst = slot_l % W
            st[op.k].index_copy_(1, dst, bk[:, :M, :])
            st[op.v].index_copy_(1, dst, bv[:, :M, :])
            st[op.wpos].index_copy_(0, dst, slot_l + 1)
        return gated
    kc, vc = st[op.k], st[op.v]
    q = KMG.attn_prep_cuda(
        qkvg_lane, pos, slot, kc, vc,
        hq=op.hq, hk=op.hk, d=op.D,
        qk_eps=op.qk_eps, qk_scale=op.qk_scale,
        cos=cos, sin=sin, use_slot=True,
    )
    ns = p.cls.get(op.cls_key) if getattr(p, "cls", None) else None
    if ns is None:
        ns = KMG.class_of(st.length + M, st.cap)
    return KMG.attn_rows_cuda(
        q, gate, kc, vc, None, None,
        d["ctl"], d["anc"], int(ns), window=None, bufs=bufs,
    )


def attend_chunk_lane_cuda(op, p, qkvg_lane: torch.Tensor, L: int, snap=None) -> torch.Tensor | None:
    if not (qkvg_lane.is_cuda and KMG.HAVE_TRITON and qkvg_lane.dtype == torch.bfloat16):
        return None
    d, st = p.d, p.state
    T = int(qkvg_lane.shape[0])
    qd = op.hq * op.D
    gate = qkvg_lane[:, -qd:]
    pos = d["pos"]
    slot = d["slot"]
    cos, sin = op._get_rope(qkvg_lane.device, max(st.cap + 64, L + T + 64))
    if op.window is not None:
        W = op.window
        k_new = torch.empty((op.hk, T, op.D), dtype=op.dtype, device=qkvg_lane.device)
        v_new = torch.empty_like(k_new)
        q = KMG.attn_prep_cuda(
            qkvg_lane, pos, slot, k_new, v_new,
            hq=op.hq, hk=op.hk, d=op.D,
            qk_eps=op.qk_eps, qk_scale=op.qk_scale,
            cos=cos, sin=sin, use_slot=False,
        )
        gated = KMG.attn_swa_chunk_cuda(q, gate, st[op.k], st[op.v], k_new, v_new, L, window=W)
        keep = min(T, W)
        tail_slot = slot[T - keep:].to(torch.long)
        tail_ring = tail_slot % W
        st[op.k].index_copy_(1, tail_ring, k_new[:, T - keep:, :])
        st[op.v].index_copy_(1, tail_ring, v_new[:, T - keep:, :])
        st[op.wpos].index_copy_(0, tail_ring, tail_slot + 1)
        if snap is not None:
            snap(p, (op.k, op.v, op.wpos), st)
        return gated
    kc, vc = st[op.k], st[op.v]
    q = KMG.attn_prep_cuda(
        qkvg_lane, pos, slot, kc, vc,
        hq=op.hq, hk=op.hk, d=op.D,
        qk_eps=op.qk_eps, qk_scale=op.qk_scale,
        cos=cos, sin=sin, use_slot=True,
    )
    return KMG.attn_global_chunk_cuda(q, gate, kc, vc, L, T)


def attend_rows_multi_cuda(op, parts: list, qkvg: torch.Tensor, shared_bufs: dict) -> torch.Tensor | None:
    """Packed 3-launch multi-lane target attention (`1,248 -> 156` launches at C8, bit-identical)."""
    if not (qkvg.is_cuda and KMG.HAVE_TRITON and qkvg.dtype == torch.bfloat16):
        return None
    dev = qkvg.device
    has_blk = op.window is not None
    D = op.D
    na0 = int(parts[0].d["anc"].shape[1])
    G = 8 if (op.hq // op.hk) >= 8 else 4
    max_cap = 0
    eff_ns = KMG.SWA_NS if has_blk else 1
    sig_items = []
    desc_rows = []
    row_lanes = []
    row_locals = []
    rg_lanes = []
    rg_r0s = []

    for b, p in enumerate(parts):
        d, st = p.d, p.state
        kc, vc = st[op.k], st[op.v]
        if has_blk:
            sc = p.rb["scratch"]
            kb, vb = sc[op.bk], sc[op.bv]
            kdst, vdst = kb, vb
        else:
            kb, vb = kc, vc
            kdst, vdst = kc, vc
            ns_b = p.cls.get(op.cls_key) if getattr(p, "cls", None) else None
            if ns_b is None:
                ns_b = KMG.class_of(st.length + p.M, st.cap)
            if int(ns_b) > eff_ns:
                eff_ns = int(ns_b)
        if (kc.stride(1) != D or kc.stride(2) != 1 or vc.stride(1) != D or vc.stride(2) != 1
                or kb.stride(1) != D or kb.stride(2) != 1 or vb.stride(1) != D or vb.stride(2) != 1
                or int(d["anc"].shape[1]) != na0):
            return None
        if st.cap > max_cap:
            max_cap = int(st.cap)
        row0 = int(p.sl.start)
        M_b = int(p.M)
        row_tup = (
            row0, M_b,
            int(d["pos"].data_ptr()), int(d["slot"].data_ptr()),
            int(kc.data_ptr()), int(vc.data_ptr()),
            int(kb.data_ptr()), int(vb.data_ptr()),
            int(d["ctl"].data_ptr()), int(d["anc"].data_ptr()),
            int(kc.stride(0)), int(vc.stride(0)),
            int(kb.stride(0)), int(vb.stride(0)),
            int(d["ctl"].stride(0)), int(d["anc"].stride(0)),
            int(kdst.data_ptr()), int(vdst.data_ptr()),
        )
        sig_items.append(row_tup)
        desc_rows.append(row_tup)
        for r in range(M_b):
            row_lanes.append(b)
            row_locals.append(r)
        for r0 in range(0, M_b, G):
            rg_lanes.append(b)
            rg_r0s.append(r0)

    sig = tuple(sig_items)
    cached = op._multi_desc_cache.get(sig)
    if cached is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        cached = (
            torch.tensor(row_lanes, dtype=torch.int32, device=dev),
            torch.tensor(row_locals, dtype=torch.int32, device=dev),
            torch.tensor(rg_lanes, dtype=torch.int32, device=dev),
            torch.tensor(rg_r0s, dtype=torch.int32, device=dev),
            torch.tensor(desc_rows, dtype=torch.int64, device=dev),
        )
        if len(op._multi_desc_cache) >= 256:
            op._multi_desc_cache.pop(next(iter(op._multi_desc_cache)))
        op._multi_desc_cache[sig] = cached
    row_lane_t, row_local_t, rg_lane_t, rg_r0_t, desc_t = cached
    cos, sin = op._get_rope(dev, max_cap + 64)
    bufs = shared_bufs.setdefault(str(dev), {})
    return KMG.attn_multi_rows_cuda(
        qkvg, row_lane_t, row_local_t, rg_lane_t, rg_r0_t, desc_t,
        hq=op.hq, hk=op.hk, d=D,
        qk_eps=op.qk_eps, qk_scale=op.qk_scale,
        cos=cos, sin=sin, window=op.window, ns=eff_ns, na=na0, bufs=bufs,
    )


def use_fused_silu_fp4(dev: torch.device | None, down_w) -> bool:
    return bool(
        dev is not None
        and dev.type == "cuda"
        and isinstance(down_w, MuseNVFP4Weight)
        and down_w.product == "static_w4a4"
        and down_w.input_scale is not None
        and down_w.w_s2.numel() == 1
        and down_w.N % 128 == 0
        and KMG._have_flashinfer_silu_fp4()
    )


def use_fused_nvfp4_head(dev: torch.device | None, w, vocab_size: int) -> bool:
    return bool(
        dev is not None
        and dev.type == "cuda"
        and isinstance(w, MuseNVFP4Weight)
        and w.w_s2.numel() == 1
        and w.N == vocab_size
        and w.K % 128 == 0
        and KMG.HAVE_TRITON
    )


def try_exl3_head_rows(
    n: torch.Tensor,
    w,
    out: torch.Tensor | None,
    vcut: int,
    mult: float,
    softcap: float,
    block_rows: int,
) -> torch.Tensor | None:
    if n.is_cuda and n.dtype == torch.bfloat16 and int(n.shape[0]) <= block_rows:
        return KEX.muse_exl3_rows(n, w, out=out, f32=True, v_cut=vcut, mult=mult, softcap=softcap)
    return None


def prewarm_attn_rope(attn, dev: torch.device) -> None:
    if dev.type == "cuda" and attn.rope_theta > 0.0:
        attn._get_rope(dev, attn._max_len)


def make_muse_fast_commit_fn(rt, attn_cls):
    """Build a 1-launch SM121a CUDA fast commit across all 39 SWA layers + moved Global layers + 5-tap TapSink."""
    attn_ops = [op for op in rt.model.ops() if isinstance(op, attn_cls)]
    swa_ops = [a for a in attn_ops if a.window is not None]
    glb_ops = [a for a in attn_ops if a.window is None]
    if not swa_ops:
        return None
    W = int(swa_ops[0].window)
    Hk, D = int(swa_ops[0].hk), int(swa_ops[0].D)
    if (D & 7) != 0 or any(int(a.window) != W or int(a.hk) != Hk or int(a.D) != D for a in swa_ops):
        return None
    if any(int(a.hk) != Hk or int(a.D) != D for a in glb_ops):
        return None

    desc_cache: dict = {}
    stage_cache: dict = {}

    def fast_commit(st, path: list) -> bool:
        if st.block is None or rt.parked(st):
            return False
        _tokens, parents, _paths, rbkey = st.block
        p_list = [int(r) for r in path]
        if p_list and (p_list[0] != 0 or any(parents[b] != a for a, b in zip(p_list, p_list[1:]))):
            raise ValueError(f"{p_list} is not a root path of the last block")
        n = len(p_list)
        if n == 0:
            return True
        moved = any(p_list[j] != j for j in range(n))
        kr0 = st[swa_ops[0].k]
        if not (kr0.is_cuda and kr0.dtype == torch.bfloat16 and KMG._have_sm121_e2m1()):
            return False
        rb = rt._rb.get(rbkey)
        if rb is None or "scratch" not in rb:
            return False
        sc = rb["scratch"]
        dev = kr0.device
        sink = getattr(st, "tap_sink", None)
        tap_sig = (
            (sink.ring.data_ptr(), sink.scratch.data_ptr(), sink.pos.data_ptr(), sink.num_taps, sink.cap, sink.hidden_size)
            if (sink is not None and sink.ring.is_cuda and sink.ring.dtype == torch.bfloat16 and (sink.hidden_size & 7) == 0)
            else None
        )
        ckey = (id(st), rbkey)
        desc = desc_cache.get(ckey)
        sig = (
            kr0.data_ptr(),
            sc[swa_ops[0].bk].data_ptr(),
            st[glb_ops[0].k].data_ptr() if glb_ops else 0,
            st[glb_ops[0].k].stride(0) if glb_ops else 0,
            tap_sig,
        )
        if desc is None or desc["sig"] != sig:
            i64 = lambda vals: torch.tensor(vals, dtype=torch.int64, device=dev)
            desc = {
                "sig": sig,
                "bk_rows": int(sc[swa_ops[0].bk].shape[1]),
                "kr": i64([st[a.k].data_ptr() for a in swa_ops]),
                "vr": i64([st[a.v].data_ptr() for a in swa_ops]),
                "bk": i64([sc[a.bk].data_ptr() for a in swa_ops]),
                "bv": i64([sc[a.bv].data_ptr() for a in swa_ops]),
                "wp": i64([st[a.wpos].data_ptr() for a in swa_ops]),
                "gk": i64([st[a.k].data_ptr() for a in glb_ops]) if glb_ops else i64([]),
                "gv": i64([st[a.v].data_ptr() for a in glb_ops]) if glb_ops else i64([]),
                "gsh": i64([st[a.k].stride(0) for a in glb_ops]) if glb_ops else i64([]),
                "tap": tap_sig or (0, 0, 0, 0, 1, 0),
            }
            if len(desc_cache) >= 256:
                desc_cache.pop(next(iter(desc_cache)))
            desc_cache[ckey] = desc

        sb = stage_cache.get(n)
        if sb is None:
            hbuf = torch.zeros(3 * n, dtype=torch.int64, pin_memory=True)
            dbuf = torch.zeros(3 * n, dtype=torch.int64, device=dev)
            ev = torch.cuda.Event()
            ev.record()
            sb = stage_cache[n] = (hbuf, dbuf, ev)
        hbuf, dbuf, ev = sb
        ev.synchronize()
        L = int(st.length)
        hv = hbuf.numpy()
        hv[:n] = p_list
        hv[n:2 * n] = [L + r for r in p_list]
        hv[2 * n:3 * n] = range(L, L + n)
        dbuf.copy_(hbuf, non_blocking=True)
        ev.record()
        tr_p, tsc_p, tp_p, n_taps, tap_cap, tap_H = desc["tap"]
        KMG.commit_muse_all_cuda(
            desc["kr"], desc["vr"], desc["bk"], desc["bv"], desc["wp"],
            desc["gk"], desc["gv"], desc["gsh"],
            tr_p, tsc_p, tp_p,
            dbuf[:n], dbuf[n:2 * n], dbuf[2 * n:3 * n],
            Hk, W, desc["bk_rows"], D, n_taps, tap_cap, tap_H, moved,
        )
        st.length += n
        return True

    return fast_commit


def configure_cuda_serving(rt, block_rows: int, graphs_enabled: bool, attn_cls) -> None:
    if rt is not None and rt.device.type == "cuda" and graphs_enabled:
        rt._joint_graphs = True
        rt._joint_policy = {
            "max_rows": block_rows,
            "shares": {2: 16, 3: 16, 4: 16, 5: 12, 6: 10, 7: 9, 8: 8},
        }
        fc = make_muse_fast_commit_fn(rt, attn_cls)
        if fc is not None:
            rt._fast_commit_fn = fc


def prewarm_side_slot_rope(e2, out: dict, max_len: int, attn_cls) -> None:
    need_rope = max(32768, int(max_len) + 128)
    dev_t = getattr(getattr(e2, "fn", None), "device", None)
    if dev_t is not None and dev_t.type == "cuda":
        dev_t = KMG._canon_device(dev_t)
        rt2 = getattr(e2, "fn", None)
        if rt2 is not None and getattr(rt2, "model", None) is not None:
            for op in rt2.model.ops():
                if isinstance(op, attn_cls) and op.rope_theta > 0.0:
                    op._max_len = max(op._max_len, need_rope)
                    op._get_rope(dev_t, op._max_len)
        eng0 = out.get("engine")
        loaded = getattr(eng0, "loaded", None) or getattr(e2, "loaded", None) or out.get("w")
        dhead = getattr(loaded, "_shared_dflash2_head", None)
        if dhead is not None:
            dhead._ensure_rope(int(max_len) + 64)
