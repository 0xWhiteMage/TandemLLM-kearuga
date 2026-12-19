"""Two-minute GB10 kernel & stage micro-profiler for Muse Glimmer 1.5 30B (EXL3-SC & NVFP4)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter

for _d in (os.path.dirname(sys.executable), os.path.dirname(os.path.realpath(sys.executable)), "/usr/local/cuda/bin"):
    if _d and os.path.isdir(_d) and _d not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{_d}{os.pathsep}{os.environ.get('PATH', '')}"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from engine.methods.serving import build
from engine.models.muse_glimmer.config import load_muse_glimmer_config
from engine.models.muse_glimmer.describe import FAMILY, _make_muse_fast_commit_fn
from engine.models.muse_glimmer.dflash2_head import MuseDFlash2Head, TapSink
from engine.models.muse_glimmer.names import MuseNVFP4Weight, load_muse_assistant_weights
from engine.models.muse_glimmer.tokenizer import load_tokenizer
from tools import exl3_linear as X
from tools import exl3_slab_gemm as SG
from tools import fn_kernels as FK
from tools import k_muse_exl3_rows as KEX
from tools import k_muse_glimmer as KMG


@torch.inference_mode()
def bench_cuda(fn, *, warmup: int = 3, repeats: int = 9) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
    t0 = time.perf_counter()
    for s, e in pairs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3 / repeats
    times = [s.elapsed_time(e) for s, e in pairs]
    return {
        "median_ms": round(statistics.median(times), 4),
        "min_ms": round(min(times), 4),
        "wall_ms": round(wall_ms, 4),
    }


def inventory(loaded) -> list[dict]:
    shapes: Counter = Counter()
    bytes_by: Counter = Counter()
    for _name, val in loaded.W.items():
        parts = val if isinstance(val, list) else [val]
        for w in parts:
            if KEX.is_muse_exl3_weight(w):
                k = ("exl3", w.N, w.K, w.kb, tuple(w.sizes or [w.N]), bool(w.out_fp32))
                shapes[k] += 1
                bytes_by[k] += w.nbytes
            elif isinstance(w, MuseNVFP4Weight):
                k = ("nvfp4", w.N, w.K, w.product, w.input_scale is not None, bool(w.out_fp32))
                shapes[k] += 1
                bytes_by[k] += w.w_q.numel() + w.w_sf.numel()
    rows = []
    for k, cnt in sorted(shapes.items()):
        rec = {"kind": k[0], "N": k[1], "K": k[2], "count": cnt, "mb": round(bytes_by[k] / 1e6, 2)}
        if k[0] == "exl3":
            rec.update({"kb": k[3], "sizes": list(k[4]), "out_fp32": k[5], "tile": list(KEX.muse_tile(k[1], k[2], k[3]))})
        else:
            rec.update({"product": k[3], "has_input_scale": k[4], "out_fp32": k[5]})
        rows.append(rec)
    return rows


def profile_exl3_projections(loaded, dev) -> list[dict]:
    by_role: dict[str, list] = {}
    for li in range(52):
        for role, key in (
            ("gate_up", f"layers.{li}.mlp.gate_up"),
            ("down", f"layers.{li}.mlp.down_proj"),
            ("qkv_gate", f"layers.{li}.self_attn.qkv_gate"),
            ("o_proj", f"layers.{li}.self_attn.o_proj"),
        ):
            v = loaded.W.get(key)
            if isinstance(v, list):
                by_role.setdefault(role, []).append(v[0])
            elif KEX.is_muse_exl3_weight(v):
                by_role.setdefault(role, []).append(v)
    if KEX.is_muse_exl3_weight(loaded.W.get("lm_head")):
        by_role["lm_head"] = [loaded.W["lm_head"]]

    out_rows = []
    for role, blks in by_role.items():
        kb_counts = Counter(b.kb for b in blks)
        top_kb = kb_counts.most_common(1)[0][0]
        cands = [b for b in blks if b.kb == top_kb][:6]
        w0 = cands[0]
        odt = torch.float32 if w0.out_fp32 else torch.bfloat16
        x64 = torch.randn(64, w0.K, dtype=torch.bfloat16, device=dev)
        y1_ref = KEX.muse_exl3_rows(x64[:1], w0)
        for M in (1, 16, 32, 33, 48, 64):
            x = x64[:M]
            y_k = torch.empty(M, w0.N, dtype=odt, device=dev)
            KEX.muse_exl3_rows(x, w0, out=y_k)
            row_inv = bool(torch.equal(y1_ref[0], y_k[0]))

            def run_kex():
                for w in cands:
                    KEX.muse_exl3_rows(x, w, out=y_k)

            t_k = bench_cuda(run_kex, warmup=2, repeats=7)["median_ms"] / len(cands)
            out_rows.append({
                "role": role, "N": w0.N, "K": w0.K, "kb": w0.kb, "M": M,
                "kex_us": round(t_k * 1e3, 1), "row_inv_m1": row_inv,
                "n_cycled": len(cands),
            })
    return out_rows


def profile_prefill_ops(loaded, dev) -> dict:
    from tools.exl3_linear import EXL3Block
    M = 4096
    res = {}
    w_gu = loaded.W["layers.0.mlp.gate_up"]
    w_dn = loaded.W["layers.0.mlp.down_proj"]
    w_qkv = loaded.W["layers.0.self_attn.qkv_gate"]
    w_o = loaded.W["layers.0.self_attn.o_proj"]

    x_h = torch.randn(M, 6656, dtype=torch.bfloat16, device=dev)
    x_i = torch.randn(M, 19968, dtype=torch.bfloat16, device=dev)
    gu_in = torch.randn(M, 39936, dtype=torch.bfloat16, device=dev)
    x_o = torch.randn(M, 4096, dtype=torch.bfloat16, device=dev)

    res["swiglu_bf16_ms"] = bench_cuda(lambda: KMG.swiglu_bf16(gu_in))["median_ms"]

    if isinstance(w_gu, EXL3Block):
        # EXL3 prefill breakdown on gate_up (N=39936, K=6656) and down (N=6656, K=19968)
        for tag, w, x in (("gate_up", w_gu, x_h), ("down", w_dn, x_i), ("o_proj", w_o, x_o)):
            if isinstance(w, list):
                w = w[0]
            t_rot = bench_cuda(lambda: X.rotate_in(x, w))["median_ms"]
            xh = X.rotate_in(x, w)
            segs = list(X.segments(w, X.SLAB_N))
            t_recon = bench_cuda(lambda: [w.inner(n0, n1) for _, n0, n1 in segs], warmup=1, repeats=5)["median_ms"]
            wis = [(g, n0, n1, w.inner(n0, n1)) for g, n0, n1 in segs]
            out_b = torch.empty(M, w.N, dtype=torch.bfloat16, device=dev)

            def run_slab_rot():
                for g, n0, n1, wi in wis:
                    SG.slab_rot(xh[g], wi, w.svh[n0:n1], out_b[:, n0:n1])

            def run_cublas_rot():
                for g, n0, n1, wi in wis:
                    yp = X._mm_fp32(xh[g], wi)
                    X._module().exl3_rot_out(yp, w.svh[n0:n1], out_b[:, n0:n1])

            t_srot = bench_cuda(run_slab_rot, warmup=2, repeats=5)["median_ms"]
            t_crot = bench_cuda(run_cublas_rot, warmup=2, repeats=5)["median_ms"]
            del wis
            torch.cuda.empty_cache()
            res[f"exl3_{tag}"] = {
                "N": w.N, "K": w.K, "kb": w.kb,
                "rot_in_ms": t_rot, "recon_ms": t_recon,
                "slab_rot_ms": t_srot, "cublas_plus_rot_out_ms": t_crot,
                "total_slab_rot_ms": round(t_rot + t_recon + t_srot, 3),
                "tflops_slab_rot": round((2.0 * M * w.N * w.K / 1e12) / (t_srot / 1e3), 1),
                "tflops_cublas_rot": round((2.0 * M * w.N * w.K / 1e12) / (t_crot / 1e3), 1),
            }
    elif isinstance(w_dn, MuseNVFP4Weight):
        # NVFP4 prefill breakdown + check fused SwiGLU vs separate SwiGLU + static_w4a4 (both M=4096 and M=16!)
        KMG.warmup_nvfp4_weight(w_gu)
        KMG.warmup_nvfp4_weight(w_dn)
        t_gu = bench_cuda(lambda: KMG.nvfp4_static_w4a4(x_h, w_gu))["median_ms"]
        t_dn_sep = bench_cuda(lambda: KMG.nvfp4_static_w4a4(KMG.swiglu_bf16(gu_in), w_dn))["median_ms"]
        t_dn_fus = bench_cuda(lambda: KMG.nvfp4_swiglu_down(gu_in, w_dn))["median_ms"]
        t_qkv = bench_cuda(lambda: KMG.nvfp4_w4a16(x_h, w_qkv))["median_ms"]
        t_o = bench_cuda(lambda: KMG.nvfp4_w4a16(x_o, w_o))["median_ms"]

        # Check M=16 parity & speed of nvfp4_swiglu_down vs separate
        gu16 = torch.randn(16, 39936, dtype=torch.bfloat16, device=dev)
        y_sep16 = KMG.nvfp4_static_w4a4(KMG.swiglu_bf16(gu16), w_dn)
        y_fus16 = KMG.nvfp4_swiglu_down(gu16, w_dn)
        # Also verify row-invariance M=1 == M=16 of nvfp4_swiglu_down itself!
        y_fus1 = KMG.nvfp4_swiglu_down(gu16[:1], w_dn)
        t_dn16_sep = bench_cuda(lambda: KMG.nvfp4_static_w4a4(KMG.swiglu_bf16(gu16), w_dn))["median_ms"]
        t_dn16_fus = bench_cuda(lambda: KMG.nvfp4_swiglu_down(gu16, w_dn))["median_ms"]
        res["nvfp4_prefill"] = {
            "gate_up_4096_ms": t_gu,
            "down_sep_4096_ms": t_dn_sep,
            "down_fused_4096_ms": t_dn_fus,
            "down_fused_save_us_per_tok_52L": round((t_dn_sep - t_dn_fus) * 52 * 1e3 / M, 2),
            "qkv_gate_w4a16_4096_ms": t_qkv,
            "o_proj_w4a16_4096_ms": t_o,
            "attn_w4a16_52L_us_per_tok": round((t_qkv + t_o) * 52 * 1e3 / M, 2),
            "m16_sep_ms": t_dn16_sep,
            "m16_fused_ms": t_dn16_fus,
            "m16_fused_vs_sep_max_diff": round(float((y_sep16.float() - y_fus16.float()).abs().max().item()), 6),
            "m16_fused_row_invariant_m1_eq_m16": bool(torch.equal(y_fus1[0], y_fus16[0])),
        }
    return res


def profile_assistant(srv, ckpt_dir, asst_dir, dev) -> dict:
    cfg = load_muse_glimmer_config(ckpt_dir)
    dhead = getattr(srv.loaded, "_shared_dflash2_head", None)
    if dhead is None:
        aloaded = load_muse_assistant_weights(asst_dir, device=str(dev))
        dhead = MuseDFlash2Head(aloaded, srv.loaded.W["embed_tokens"], srv.loaded.W["lm_head"], device=str(dev))

    res = {}
    lanes = [dhead.make_lane_state() for _ in range(8)]
    sinks = [TapSink(5, cfg.hidden_size, cap=2176, max_block=96, device=dev, dtype=torch.bfloat16) for _ in range(8)]
    for sk in sinks:
        for ti in range(5):
            sk.record_chunk(ti, 0, torch.randn(64, cfg.hidden_size, dtype=torch.bfloat16, device=dev))
    dhead.feed_context_batch([(lanes[i], sinks[i], 64) for i in range(8)])

    for tag, B, S in (("C1_S15", 1, 15), ("C4_S15", 4, 15), ("C8_S7", 8, 7)):
        st = lanes[:B]
        anc = torch.randint(100, 10000, (B,), dtype=torch.long, device=dev)
        starts = [64] * B
        # Measure forward_blocks (5L backbone) vs propose_chains (backbone + head + topk + selector)
        t_bb = bench_cuda(lambda: dhead.forward_blocks(st, anc, starts), warmup=3, repeats=7)
        t_prop = bench_cuda(lambda: dhead.propose_chains(st, anc, starts, slots=S), warmup=3, repeats=7)
        # Measure feed_context_batch for 5 newly committed tokens per lane
        def run_feed():
            for i in range(B):
                lanes[i].ctx_len = 59
            dhead.feed_context_batch([(lanes[i], sinks[i], 64) for i in range(B)])

        t_feed = bench_cuda(run_feed, warmup=2, repeats=7)
        res[tag] = {
            "B": B, "S": S, "phys_M": B * 16, "head_M": B * S,
            "backbone_ms": t_bb["median_ms"],
            "propose_total_ms": t_prop["median_ms"],
            "head_plus_sel_ms": round(t_prop["median_ms"] - t_bb["median_ms"], 3),
            "feed_5tok_ms": t_feed["median_ms"],
            "total_draft_est_ms": round(t_prop["median_ms"] + t_feed["median_ms"], 3),
        }
    return res


def profile_e2e_target(srv, dev) -> dict:
    # Measure graph-warmed target verify across C1x1, C1x16, C2x16, C4x8, C4x16, C8x4, C8x8
    from engine.methods.passes.graphs import GraphCache
    from engine.models.graph_set import GraphSet
    rt = srv.fn
    states = [srv.st] + [rt.new_state(4096) for _ in range(7)]
    for st in states:
        st.reset_inplace()
        rt.prompt(st, list(range(100, 356)), head="last")  # 256-tok context

    res = {}
    # C1x1 decode (reset st.length back to 256 each iter so decode stays at constant ctx)
    def run_c1x1():
        states[0].length = 256
        rt.decode(42, states[0], key=("p", 1, 1), graphs=srv.gc)
    res["C1x1_ms"] = bench_cuda(run_c1x1, warmup=3, repeats=7)["median_ms"]
    states[0].length = 256

    toks16 = [42] + list(range(50, 65))
    par16 = list(range(-1, 15))
    res["C1x16_ms"] = bench_cuda(lambda: rt.verify(toks16, par16, states[0], key=("p", 16, 1), graphs=srv.gc), warmup=3, repeats=7)["median_ms"]

    jgc = GraphCache(GraphSet(), warmups=1, backend=rt.backend)
    try:
        for tag, B, M_lane in (("C2x16", 2, 16), ("C4x8", 4, 8), ("C4x16", 4, 16), ("C8x4", 8, 4), ("C8x8", 8, 8)):
            toks = [42] + list(range(50, 50 + M_lane - 1))
            pars = list(range(-1, M_lane - 1))
            def run_multi(B=B, M_lane=M_lane, toks=toks, pars=pars):
                parts = [rt.stage(states[i], toks, pars, ("joint", i, M_lane)) for i in range(B)]
                r0 = 0
                for p in parts:
                    p.sl = slice(r0, r0 + p.M)
                    r0 += p.M
                rt.rows(parts, graphs=jgc)
            res[f"{tag}_ms"] = bench_cuda(run_multi, warmup=3, repeats=7)["median_ms"]
    finally:
        jgc.drop()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--assistant", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    asst = args.assistant or (args.model.rstrip("/") + "-assistant")
    if os.path.isdir(asst):
        os.environ["QWEN38_MUSE_ASSISTANT_CKPT"] = asst
    args.assistant = asst
    dev = torch.device("cuda")
    tok = load_tokenizer(args.model)
    srv, binfo = build.build(FAMILY, args.model, max_len=135168, tok=tok, check=bool(args.check))
    if args.check:
        print(f"[0] Self-check: {binfo['self_check']}", flush=True)
    fc = _make_muse_fast_commit_fn(srv.fn)
    if fc is not None:
        srv.fn._fast_commit_fn = fc

    print(f"=== MUSE MICROPROFILE: {args.model} ({binfo['load']}) ===", flush=True)
    report = {
        "model": args.model,
        "load": binfo["load"],
        "inventory": inventory(srv.loaded),
    }
    print("[1] Inventory:", json.dumps(report["inventory"], indent=2), flush=True)

    is_exl3 = any(r["kind"] == "exl3" for r in report["inventory"])
    if is_exl3:
        report["exl3_projections"] = profile_exl3_projections(srv.loaded, dev)
        print("[2] Muse EXL3 Projections (k_muse_exl3_rows):", flush=True)
        for r in report["exl3_projections"]:
            print(f"  {r['role']:8s} kb={r['kb']} M={r['M']:2d} | KEX={r['kex_us']:7.1f}us  row_inv_m1={r['row_inv_m1']}", flush=True)

    report["prefill_ops"] = profile_prefill_ops(srv.loaded, dev)
    print("[3] Prefill Ops (M=4096):", json.dumps(report["prefill_ops"], indent=2), flush=True)

    report["assistant"] = profile_assistant(srv, args.model, args.assistant, dev)
    print("[4] DFlash-2 Assistant (C1/C4/C8):", json.dumps(report["assistant"], indent=2), flush=True)

    report["e2e_target"] = profile_e2e_target(srv, dev)
    print("[5] End-to-End Target Graph Verify (256-tok ctx):", json.dumps(report["e2e_target"], indent=2), flush=True)

    # Also measure real 8k prefill after Phase 1 SwiGLU fix!
    seed_ids = tok._tok.encode("Distributed systems balance consistency, availability, and partition tolerance.\n", add_special_tokens=False)
    corpus8k = (seed_ids * ((8192 // len(seed_ids)) + 2))[:8192]
    srv.restart()
    torch.cuda.synchronize()
    tp0 = time.perf_counter()
    srv.forward(corpus8k, start=0, last_only=True, prompt=True)
    torch.cuda.synchronize()
    dt8k = time.perf_counter() - tp0
    report["prefill_8k"] = {"s": round(dt8k, 3), "tok_s": round(8192 / dt8k, 1)}
    print(f"[6] 8k Prefill: {report['prefill_8k']['tok_s']} tok/s ({dt8k:.3f}s)", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
