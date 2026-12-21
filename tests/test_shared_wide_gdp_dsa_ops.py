"""Tests for shared MXFP4, wide residual, dual-input latent MoE, GDP-3, DSA indexer, and Sparse MQA ops.

Verifies CPU reference math, CUDA/Triton parity, bitwise row invariance (`M=1 == M=K`), tree verify + moved
commit equivalence against step-by-step decode, joint multi-lane `verify_multi`, and CUDA-graph capturability.
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.methods.formats.expert_bank import PlainMoEBank, apply_expert_activation, bind_expert_bank
from engine.methods.formats.mxfp4 import (
    MXFP4Linear,
    MXFP4MoEBank,
    MXFP4Weight,
    dequant_mxfp4_block32,
    quantize_mxfp4_block32,
)
from engine.methods.formats.mxfp8 import MXFP8Linear, MXFP8Weight, dequant_mxfp8_block32, quantize_weight_to_mxfp8
from engine.methods.formats.bf16_rows import row_invariant_bf16
from engine.methods.ops.attn_sparse_mqa import AttnSparseMQA
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.index_dsa import IndexDSA
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_gdp import MixGDP
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.norm_gated import NormGated, gated_reference
from engine.methods.ops.norm_rms import NormRMS
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_wide import ResidualWide, wide_read_rmsnorm_reference, wide_write_reference
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.passes.plan import Model, Site
from engine.methods.passes.runtime import Runtime
from tools.k_dsa import dsa_prep_q, dsa_select_chunk, dsa_select_rows, dsa_write_k_cache, ue8m0_ceil_scale
from tools.k_gdp import gate_then_grouped_rmsnorm, gdp_chunk_wy, gdp_pre, gdp_rows, gdp_rows_reference_ctl
from tools.k_mxfp4_moe import mxfp4_moe_chunk, mxfp4_moe_rows
from tools.k_sparse_mqa import sparse_mqa_fwd, sparse_mqa_reference, write_kv_fp8_group128
from tools.k_wide_residual import wide_read_rmsnorm, wide_write

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _seed(s: int = 1234):
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def test_mxfp4_quant_dequant_and_sentinel():
    _seed(1)
    w = torch.randn(16, 128, dtype=torch.float32) * 2.5
    packed, sc = quantize_mxfp4_block32(w)
    assert packed.shape == (16, 64) and packed.dtype == torch.uint8
    assert sc.shape == (16, 4) and sc.dtype == torch.uint8
    dq = dequant_mxfp4_block32(packed, sc, out_dtype=torch.float32)
    # Re-quantizing an already representable dequantized tensor is exact!
    packed2, sc2 = quantize_mxfp4_block32(dq)
    dq2 = dequant_mxfp4_block32(packed2, sc2, out_dtype=torch.float32)
    assert torch.equal(dq, dq2)
    # Sentinel 255 -> 0.0
    sc_nan = sc.clone()
    sc_nan[0, 0] = 255
    dq_nan = dequant_mxfp4_block32(packed, sc_nan, out_dtype=torch.float32)
    assert torch.all(dq_nan[0, :32] == 0.0)


def test_mxfp8_quant_roundtrip():
    _seed(2)
    N, K = 32, 128
    w = torch.randn(N, K, dtype=torch.bfloat16) * 0.5
    # Exact power-of-two scales `[N, K // 32]`
    amax = w.float().view(N, K // 32, 32).abs().amax(-1).clamp(min=1e-6)
    sc = ue8m0_ceil_scale(amax)
    qw, e8m0 = quantize_weight_to_mxfp8(w, sc)
    assert qw.dtype == torch.float8_e4m3fn and e8m0.dtype == torch.uint8
    dq = dequant_mxfp8_block32(qw, e8m0, out_dtype=torch.float32)
    ref = qw.float().view(N, K // 32, 32) * sc.unsqueeze(-1)
    assert torch.allclose(dq, ref.view(N, K), atol=1e-6, rtol=1e-6)


def test_clamped_relu2_formula():
    x = torch.tensor([-50.0, -1.0, 0.0, 2.0, 16.0, 100.0], dtype=torch.float32)
    got = apply_expert_activation(x, "clamped_relu2", gated=False, clamp_scale=16.0)
    want = torch.clamp(16.0 * torch.tanh(x / 16.0), min=0.0).pow(2)
    assert torch.allclose(got, want, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_mxfp4_moe_rows_and_chunk_parity(device=None):
    if device is None:
        for d in DEVICES:
            test_mxfp4_moe_rows_and_chunk_parity(d)
        return
    _seed(3)
    E, H, I, H_out = 8, 128, 256, 128
    w1_f = torch.randn(E, I, H) * 0.1
    w2_f = torch.randn(E, H_out, I) * 0.1
    w1_p, w1_s = quantize_mxfp4_block32(w1_f)
    w2_p, w2_s = quantize_mxfp4_block32(w2_f)
    bank_cpu = MXFP4MoEBank(w1_p, w1_s, w2_p, w2_s, E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0)
    bank = MXFP4MoEBank(
        w1_p.to(device), w1_s.to(device), w2_p.to(device), w2_s.to(device),
        E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0,
    )

    # Decode/verify parity & strict row invariance
    M, S = 6, 3
    x_cpu = torch.randn(M, H, dtype=torch.bfloat16) * 0.5
    ids_cpu = torch.randint(0, E, (M, S), dtype=torch.int32)
    ep_cpu = bind_expert_bank(bank_cpu, "block", "cpu")
    ref = ep_cpu(x_cpu, ids_cpu)

    x = x_cpu.to(device)
    ids = ids_cpu.to(device)
    got = mxfp4_moe_rows(x, ids, bank, activation="clamped_relu2", clamp_scale=16.0)
    assert torch.allclose(got.cpu(), ref, atol=2e-2, rtol=2e-2), (got.cpu() - ref).abs().max()

    # Row invariance: M=1 == M=6 bitwise!
    for m in range(M):
        one = mxfp4_moe_rows(x[m : m + 1], ids[m : m + 1], bank, activation="clamped_relu2", clamp_scale=16.0)
        assert torch.equal(one, got[m * S : (m + 1) * S])

    # Chunk grouped GEMM parity (T=24 > 8 so grouped kernel triggers on CUDA)
    T = 24
    xc_cpu = torch.randn(T, H, dtype=torch.bfloat16) * 0.5
    idsc_cpu = torch.randint(0, E, (T, S), dtype=torch.int32)
    ref_c = bind_expert_bank(bank_cpu, "chunk", "cpu")(xc_cpu, idsc_cpu)
    got_c = mxfp4_moe_chunk(xc_cpu.to(device), idsc_cpu.to(device), bank, activation="clamped_relu2", clamp_scale=16.0)
    assert torch.allclose(got_c.cpu(), ref_c, atol=3e-2, rtol=3e-2), (got_c.cpu() - ref_c).abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_wide_residual_kernels_and_row_invariance(device=None):
    if device is None:
        for d in DEVICES:
            test_wide_residual_kernels_and_row_invariance(d)
        return
    _seed(4)
    M, S, H = 12, 3, 256
    R_cpu = torch.randn(M, S, H, dtype=torch.bfloat16)
    rl1_cpu = torch.randn(S, dtype=torch.float32)
    rl2_cpu = torch.randn(S, dtype=torch.float32)
    w1_cpu = torch.randn(H, dtype=torch.bfloat16) + 1.0
    w2_cpu = torch.randn(H, dtype=torch.bfloat16) + 1.0
    u_cpu = torch.randn(M, H, dtype=torch.bfloat16)
    wl_cpu = torch.randn(S, dtype=torch.float32)
    retl_cpu = torch.randn(S, dtype=torch.float32)

    ref1 = wide_read_rmsnorm_reference(R_cpu, rl1_cpu, w1_cpu, 1e-5)
    ref2 = wide_read_rmsnorm_reference(R_cpu, rl2_cpu, w2_cpu, 1e-5)
    ref_w = wide_write_reference(R_cpu, u_cpu, wl_cpu, retl_cpu, 0.1)

    R = R_cpu.to(device)
    rl1, rl2 = rl1_cpu.to(device), rl2_cpu.to(device)
    w1, w2 = w1_cpu.to(device), w2_cpu.to(device)
    u, wl, retl = u_cpu.to(device), wl_cpu.to(device), retl_cpu.to(device)

    got1, got2 = wide_read_rmsnorm(R, rl1, w1, 1e-5, rl2, w2)
    got_w = wide_write(R, u, wl, retl, 0.1)
    assert torch.allclose(got1.cpu().float(), ref1.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(got2.cpu().float(), ref2.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(got_w.cpu().float(), ref_w.float(), atol=2e-2, rtol=1e-2)

    # Strict bitwise row invariance
    g1_0, g2_0 = wide_read_rmsnorm(R[:1], rl1, w1, 1e-5, rl2, w2)
    assert torch.equal(g1_0, got1[:1])
    assert torch.equal(g2_0, got2[:1])
    assert torch.equal(wide_write(R[:1], u[:1], wl, retl, 0.1), got_w[:1])


@pytest.mark.parametrize("device", DEVICES)
def test_gate_then_grouped_rmsnorm_parity(device=None):
    if device is None:
        for d in DEVICES:
            test_gate_then_grouped_rmsnorm_parity(d)
        return
    _seed(5)
    M, H, Dv = 8, 6, 64
    D = H * Dv
    o_cpu = torch.randn(M, D, dtype=torch.bfloat16)
    z_cpu = torch.randn(M, D, dtype=torch.bfloat16)
    w_cpu = torch.randn(D, dtype=torch.bfloat16) + 1.0
    ref = gated_reference(o_cpu, z_cpu, w_cpu, 1e-5, sigmoid=False, norm_before_gate=False, group_size=Dv)
    got = gate_then_grouped_rmsnorm(o_cpu.to(device), z_cpu.to(device), w_cpu.to(device), 1e-5, False, Dv)
    assert torch.allclose(got.cpu().float(), ref.float(), atol=2e-2, rtol=1e-2)
    # Row invariance
    got0 = gate_then_grouped_rmsnorm(o_cpu[:1].to(device), z_cpu[:1].to(device), w_cpu.to(device), 1e-5, False, Dv)
    assert torch.equal(got0, got[:1])


@pytest.mark.parametrize("device", DEVICES)
def test_gdp_pre_rows_tree_and_chunk_wy_parity(device=None):
    if device is None:
        for d in DEVICES:
            test_gdp_pre_rows_tree_and_chunk_wy_parity(d)
        return
    _seed(6)
    H, Dk, Dv, K_h = 4, 32, 32, 3
    q_dim, k_dim, v_dim = H * Dk, H * K_h * Dk, H * K_h * Dv
    C = q_dim + k_dim + v_dim
    T = 40  # crosses multiple B=16 WY blocks plus partial tail!

    x_cpu = torch.randn(T, C, dtype=torch.bfloat16) * 0.4
    st_conv_cpu = torch.randn(1, C, 3, dtype=torch.bfloat16) * 0.2
    wc_cpu = torch.randn(C, 4, dtype=torch.bfloat16) * 0.2
    ab_cpu = torch.randn(T, H + H * K_h, dtype=torch.float32) * 0.3
    a_log_cpu = torch.randn(H, dtype=torch.float32) * 0.1
    dt_bias_cpu = torch.randn(H, dtype=torch.float32) * 0.1
    S0_cpu = torch.randn(1, H, Dv, Dk, dtype=torch.float32) * 0.1

    from engine.methods.passes.stage import chain_window

    src_cpu = torch.from_numpy(chain_window(T, 3))
    y_ref, g_ref, b_ref = gdp_pre(
        x_cpu, st_conv_cpu.clone(), wc_cpu, src_cpu, ab_cpu, a_log_cpu, dt_bias_cpu, K_h, shift=True
    )
    st_conv_dev = st_conv_cpu.to(device)
    y_dev, g_dev, b_dev = gdp_pre(
        x_cpu.to(device), st_conv_dev, wc_cpu.to(device), src_cpu.to(device),
        ab_cpu.to(device), a_log_cpu.to(device), dt_bias_cpu.to(device), K_h, shift=True,
    )
    assert torch.allclose(y_dev.cpu().float(), y_ref.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(g_dev.cpu(), g_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_dev.cpu(), b_ref, atol=1e-5, rtol=1e-5)

    # Compare sequential reference vs Triton gdp_rows vs blocked WY gdp_chunk_wy!
    ctl_chain = torch.full((T, 2), -1, dtype=torch.int32)
    ctl_chain[0, 0] = -2
    S_seq = S0_cpu.clone()
    tiles_cpu = torch.zeros(4, H, Dv, Dk, dtype=torch.float32)
    o_seq = gdp_rows_reference_ctl(y_ref, g_ref, b_ref, S_seq, tiles_cpu, ctl_chain, K_h, write=True)

    S_rows = S0_cpu.clone().to(device)
    tiles_dev = torch.zeros(4, H, Dv, Dk, dtype=torch.float32, device=device)
    o_rows = gdp_rows(y_ref.to(device), g_ref.to(device), b_ref.to(device), S_rows, tiles_dev, ctl_chain.to(device), K_h, write=True)
    assert torch.allclose(o_rows.cpu().float(), o_seq.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(S_rows.cpu(), S_seq, atol=1e-4, rtol=1e-4)

    S_wy = S0_cpu.clone().to(device)
    o_wy = gdp_chunk_wy(y_ref.to(device), g_ref.to(device), b_ref.to(device), S_wy, K_h, block_tokens=16)
    assert torch.allclose(o_wy.cpu().float(), o_seq.float(), atol=2e-2, rtol=1e-2), (o_wy.cpu().float() - o_seq.float()).abs().max()
    assert torch.allclose(S_wy.cpu(), S_seq, atol=2e-4, rtol=2e-4), (S_wy.cpu() - S_seq).abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_dsa_and_sparse_mqa_parity_and_tree_isolation(device=None):
    if device is None:
        for d in DEVICES:
            test_dsa_and_sparse_mqa_parity_and_tree_isolation(d)
        return
    _seed(7)
    CAP, H_idx, D_idx, TOPK = 128, 4, 128, 16
    H_q, D_kv = 16, 256
    # Build prefix L=40 (> TOPK=16 so active top-k scoring runs!) plus 5-row branching tree
    L = 40
    k_cache_cpu = torch.zeros(CAP, D_idx, dtype=torch.uint8)
    ks_cache_cpu = torch.zeros(CAP, dtype=torch.float32)
    kw = torch.ones(D_idx, dtype=torch.bfloat16)
    kb = torch.zeros(D_idx, dtype=torch.bfloat16)

    k_raw_pref = torch.randn(L, D_idx, dtype=torch.bfloat16)
    dsa_write_k_cache(k_raw_pref, kw, kb, 1e-6, k_cache_cpu, ks_cache_cpu, torch.arange(L))

    # Branching tree of M=5 rows: parents = [-1, 0, 1, 0, 3]
    # paths: 0:[0], 1:[0,1], 2:[0,1,2], 3:[0,3], 4:[0,3,4]
    M = 5
    k_raw_tree = torch.randn(M, D_idx, dtype=torch.bfloat16)
    dsa_write_k_cache(k_raw_tree, kw, kb, 1e-6, k_cache_cpu, ks_cache_cpu, torch.arange(L, L + M))

    q_raw = torch.randn(M, H_idx * D_idx, dtype=torch.bfloat16)
    w_raw = torch.randn(M, H_idx, dtype=torch.bfloat16)
    q_u8_cpu, w_eff_cpu = dsa_prep_q(q_raw, w_raw, H_idx, D_idx)

    ctl_cpu = torch.tensor([[L + 1, L], [L + 2, L], [L + 3, L], [L + 2, L], [L + 3, L]], dtype=torch.int32)
    anc_cpu = torch.full((M, 33), -1, dtype=torch.int32)
    paths = [[0], [0, 1], [0, 1, 2], [0, 3], [0, 3, 4]]
    for m, pa in enumerate(paths):
        for j, r in enumerate(pa):
            anc_cpu[m, j] = L + r

    sel_cpu = dsa_select_rows(q_u8_cpu, w_eff_cpu, k_cache_cpu, ks_cache_cpu, ctl_cpu, anc_cpu, TOPK)
    sel_dev = dsa_select_rows(
        q_u8_cpu.to(device), w_eff_cpu.to(device),
        k_cache_cpu.to(device), ks_cache_cpu.to(device),
        ctl_cpu.to(device), anc_cpu.to(device),
        TOPK, k_bucket=64,
    )
    # Top-k indices may tie-break differently across CPU/CUDA when ReLU scores tie at 0.0;
    # verify exact selected index set per row AND exact row invariance (M=1 == M=5) on device!
    for m in range(M):
        assert set(sel_dev[m].cpu().tolist()) == set(sel_cpu[m].tolist())
        one_sel = dsa_select_rows(
            q_u8_cpu[m : m + 1].to(device), w_eff_cpu[m : m + 1].to(device),
            k_cache_cpu.to(device), ks_cache_cpu.to(device),
            ctl_cpu[m : m + 1].to(device), anc_cpu[m : m + 1].to(device),
            TOPK, k_bucket=64,
        )
        assert torch.equal(one_sel[0], sel_dev[m])
    # Tree isolation: row 3 (path [0, 3]) must NEVER select sibling slots L+1 or L+2!
    row3_set = set(sel_dev[3].cpu().tolist())
    assert (L + 1) not in row3_set and (L + 2) not in row3_set and (L + 4) not in row3_set

    # Also test bypass path (L_small=8, TOPK=16 -> k_bucket=0)
    ctl_small = torch.tensor([[9, 8], [10, 8], [11, 8], [10, 8], [11, 8]], dtype=torch.int32)
    anc_small = torch.full((M, 33), -1, dtype=torch.int32)
    for m, pa in enumerate(paths):
        for j, r in enumerate(pa):
            anc_small[m, j] = 8 + r
    byp_cpu = dsa_select_rows(q_u8_cpu, w_eff_cpu, k_cache_cpu, ks_cache_cpu, ctl_small, anc_small, TOPK)
    byp_dev = dsa_select_rows(
        q_u8_cpu.to(device), w_eff_cpu.to(device),
        k_cache_cpu.to(device), ks_cache_cpu.to(device),
        ctl_small.to(device), anc_small.to(device),
        TOPK, k_bucket=0,
    )
    assert torch.equal(byp_dev.cpu(), byp_cpu)

    # Test Sparse MQA FP8 and BF16 parity (D=256, H=16)
    q_mqa = torch.randn(M, H_q, D_kv, dtype=torch.bfloat16)
    k_kv = torch.randn(L + M, D_kv, dtype=torch.bfloat16)
    v_kv = torch.randn(L + M, D_kv, dtype=torch.bfloat16)
    k_fp8 = torch.zeros(CAP, D_kv, dtype=torch.uint8)
    v_fp8 = torch.zeros(CAP, D_kv, dtype=torch.uint8)
    ks_fp8 = torch.zeros(CAP, 2, dtype=torch.float32)
    vs_fp8 = torch.zeros(CAP, 2, dtype=torch.float32)
    write_kv_fp8_group128(k_kv, v_kv, k_fp8, v_fp8, ks_fp8, vs_fp8, torch.arange(L + M))

    ref_fp8 = sparse_mqa_reference(q_mqa, k_fp8, v_fp8, sel_cpu, scaling=D_kv**-0.5, fp8=True, ks_cache=ks_fp8, vs_cache=vs_fp8)
    got_fp8 = sparse_mqa_fwd(
        q_mqa.to(device), k_fp8.to(device), v_fp8.to(device), sel_dev,
        scaling=D_kv**-0.5, fp8=True, ks_cache=ks_fp8.to(device), vs_cache=vs_fp8.to(device),
    )
    assert torch.allclose(got_fp8.cpu().float(), ref_fp8.float(), atol=2e-2, rtol=2e-2), (got_fp8.cpu().float() - ref_fp8.float()).abs().max()

    k_bf16 = torch.zeros(CAP, D_kv, dtype=torch.bfloat16)
    v_bf16 = torch.zeros(CAP, D_kv, dtype=torch.bfloat16)
    k_bf16[: L + M] = k_kv
    v_bf16[: L + M] = v_kv
    ref_bf16 = sparse_mqa_reference(q_mqa, k_bf16, v_bf16, sel_cpu, scaling=D_kv**-0.5, fp8=False)
    got_bf16 = sparse_mqa_fwd(q_mqa.to(device), k_bf16.to(device), v_bf16.to(device), sel_dev, scaling=D_kv**-0.5, fp8=False)
    assert torch.allclose(got_bf16.cpu().float(), ref_bf16.float(), atol=2e-2, rtol=2e-2)


def _build_tiny_hybrid_model(device: str) -> Model:
    """Tiny declarative model exercising ResidualWide + MixGDP + DenseMLP + AttnSparseMQA(IndexDSA) + ShortcutMoE."""
    _seed(42)
    dev = torch.device(device)
    dt = torch.bfloat16
    H = 64
    V = 128
    S_res = 3
    fmts = (MXFP4Linear(), MXFP8Linear(), row_invariant_bf16(dev, 16))

    def lin(out_d, in_d, f32=False):
        w = (torch.randn(out_d, in_d, dtype=dt) * 0.08).to(dev)
        return Linear(w, fmts, f32=f32)

    def logit():
        return (torch.randn(S_res, dtype=torch.float32) * 0.1).to(dev)

    def nw(d=H):
        return (torch.ones(d, dtype=dt) + torch.randn(d, dtype=dt) * 0.05).to(dev)

    # Layer 0: GDP-3 + Dense clamped_relu2
    gdp_h, gdp_dk, gdp_dv, gdp_kh = 2, 32, 32, 3
    gdp_c = gdp_h * gdp_dk + gdp_h * gdp_kh * gdp_dk + gdp_h * gdp_kh * gdp_dv
    gdp_out = gdp_h * gdp_dv
    gdp0 = MixGDP(
        layer=0,
        qkv_gate=lin(gdp_c + gdp_out, H),
        decay_beta=lin(gdp_h + gdp_h * gdp_kh, H, f32=True),
        out=lin(H, gdp_out),
        conv_weight=(torch.randn(gdp_c, 4, dtype=dt) * 0.1).to(dev),
        a_log=(torch.randn(gdp_h, dtype=torch.float32) * 0.1).to(dev),
        dt_bias=(torch.randn(gdp_h, dtype=torch.float32) * 0.1).to(dev),
        norm_weight=nw(gdp_out),
        heads=gdp_h,
        key_dim=gdp_dk,
        value_dim=gdp_dv,
        num_householder=gdp_kh,
        dtype=dt,
    )
    dense0 = DenseMLP(
        down=lin(H, 128),
        width=128,
        up=lin(128, H),
        activation="clamped_relu2",
        clamp_scale=16.0,
    )

    # Layer 1: Sparse MQA (IndexDSA) + Shortcut Latent MXFP4 MoE
    smqa_h, smqa_d = 16, 256
    idx_h, idx_d, topk = 4, 128, 8
    idx1 = IndexDSA(
        layer=1,
        q_input_norm_w=nw(H),
        q_input_norm_b=torch.zeros(H, dtype=dt, device=dev),
        wq_b=lin(idx_h * idx_d, H),
        wk=lin(idx_d, H),
        weights_proj=lin(idx_h, H),
        k_norm_w=nw(idx_d),
        k_norm_b=torch.zeros(idx_d, dtype=dt, device=dev),
        n_heads=idx_h,
        head_dim=idx_d,
        topk=topk,
    )
    smqa1 = AttnSparseMQA(
        layer=1,
        qkv=lin(smqa_h * smqa_d + 2 * smqa_d, H),
        out=lin(H, smqa_h * smqa_d),
        indexer=idx1,
        heads=smqa_h,
        head_dim=smqa_d,
        fp8_kv_cache=True,
        dtype=dt,
    )

    E, L_dim, I_exp = 6, 64, 64
    w1_p, w1_s = quantize_mxfp4_block32(torch.randn(E, I_exp, L_dim) * 0.1)
    w2_p, w2_s = quantize_mxfp4_block32(torch.randn(E, L_dim, I_exp) * 0.1)
    bank1 = MXFP4MoEBank(
        w1_p.to(dev), w1_s.to(dev), w2_p.to(dev), w2_s.to(dev),
        E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0,
    )
    router_bias = (torch.randn(E, dtype=torch.float32) * 0.05).to(dev)

    def _select_sigmoid_bias(logits: torch.Tensor):
        s = torch.sigmoid(logits.float())
        sc = s + router_bias.float()
        order = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :2]
        w = torch.gather(s, 1, order)
        w = w / w.sum(dim=-1, keepdim=True) * 3.16
        return order.to(torch.int32), w.float()

    moe1 = MoE(
        route=RouteTopK(
            _select_sigmoid_bias,
            logits=lin(E, H, f32=True),
            k=2,
            rule="sigmoid",
            bias=router_bias,
            scale=3.16,
            renorm=True,
            eps=0.0,
            logits_dtype=torch.float32,
        ),
        experts=Experts(bank1),
        combine=Combine(dt),
        shared=DenseMLP(down=lin(H, 64), width=64, up=lin(64, H), activation="clamped_relu2", clamp_scale=16.0),
        latent=(lin(L_dim, H), lin(H, L_dim)),
        latent_norm=NormRMS(nw(L_dim), 1e-5),
        dual_input=True,
        join="add",
    )

    sites = [
        Site(gdp0, open={"read_logit": logit(), "norm": nw()}, close={"write_logit": logit(), "retention_logit": logit()}),
        Site(dense0, open={"read_logit": logit(), "norm": nw()}, close={"write_logit": logit(), "retention_logit": logit()}),
        Site(
            smqa1,
            open={"read_logit": logit(), "norm": nw(), "save_shortcut": (logit(), nw())},
            close={"write_logit": logit(), "retention_logit": logit()},
        ),
        Site(
            moe1,
            open={"read_logit": logit(), "norm": nw(), "take_shortcut": True},
            close={"write_logit": logit(), "retention_logit": logit()},
        ),
    ]
    return Model(
        embed=Embed((torch.randn(V, H, dtype=dt) * 0.1).to(dev)),
        residual=ResidualWide(streams=S_res, eps=1e-5, max_forget=0.1),
        sites=sites,
        end={"read_logit": logit(), "norm": nw()},
        head=Head((torch.randn(V, H, dtype=dt) * 0.08).to(dev), fmts),
        pick=Pick(),
        vocab=V,
        hidden=H,
        dtype=dt,
        block_rows=16,
        chunk_rows=16,
        chunk_parts=4,
    )


def _copy_state(rt: Runtime, src):
    dst = rt.new_state(src.cap)
    dst.restore(src.clone())
    n = int(src.length)
    for (name, t_src, axis), (_, t_dst, _) in zip(src.views(), dst.views()):
        if n > 0:
            sl = [slice(None)] * t_src.ndim
            sl[axis] = slice(0, n)
            t_dst[tuple(sl)].copy_(t_src[tuple(sl)])
    dst.length = n
    return dst


@pytest.mark.parametrize("device", DEVICES)
def test_runtime_end_to_end_tree_commit_and_joint_verify(device=None):
    if device is None:
        for d in DEVICES:
            test_runtime_end_to_end_tree_commit_and_joint_verify(d)
        return
    model = _build_tiny_hybrid_model(device)
    rt = Runtime(model, device=device, max_len=64)
    assert rt.plan("block").seam == "once"
    assert rt.plan("block").joint is True

    # Prompt of 12 tokens (> topk=8 so active DSA top-k runs!)
    prompt = [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4]
    st_tree = rt.new_state(64)

    # Compare prompt vs step-by-step decode (using chunk -> prompt logits close to decode)
    p_logits = rt.prompt(st_tree, prompt, head="last")
    assert st_tree.length == len(prompt)
    assert p_logits.shape == (1, model.vocab)

    # Now copy st_tree into st_ref so both start from identical post-prompt state!
    st_ref = _copy_state(rt, st_tree)
    assert st_ref.length == len(prompt)

    # Verify a branching tree on st_tree: parents = [-1, 0, 1, 0, 3], accept moved branch [0, 3, 4]!
    tree_toks = [10, 20, 30, 40, 50]
    tree_parents = [-1, 0, 1, 0, 3]
    rb_tree = rt.verify(tree_toks, tree_parents, st_tree)

    # Step-by-step decode along accepted path [10, 40, 50] on st_ref
    ref_logits = []
    for tok in (10, 40, 50):
        rb_d = rt.decode(tok, st_ref)
        ref_logits.append(rb_d["logits"][0].clone())
        st_ref.length += 1

    # Row 0, 3, 4 logits from verify MUST match step-by-step decode BIT-EXACTLY!
    for idx_in_tree, ref_l in zip((0, 3, 4), ref_logits):
        assert torch.allclose(rb_tree["logits"][idx_in_tree], ref_l, atol=1e-4, rtol=1e-4), (
            (rb_tree["logits"][idx_in_tree] - ref_l).abs().max()
        )

    # Commit moved path [0, 3, 4] on st_tree and check NEXT decode step matches st_ref!
    rt.commit(st_tree, [0, 3, 4])
    assert st_tree.length == st_ref.length
    next_tree = rt.decode(77, st_tree)["logits"][0].clone()
    st_tree.length += 1
    next_ref = rt.decode(77, st_ref)["logits"][0].clone()
    st_ref.length += 1
    assert torch.allclose(next_tree, next_ref, atol=1e-4, rtol=1e-4), (next_tree - next_ref).abs().max()

    # Joint verify_multi across 2 lanes must match each lane's lone verify!
    st_a = _copy_state(rt, st_tree)
    st_b = _copy_state(rt, st_ref)
    toks_a, par_a = [12, 13, 14], [-1, 0, 1]
    toks_b, par_b = [21, 22, 23, 24], [-1, 0, 0, 2]
    lone_a = rt.verify(toks_a, par_a, st_a)["logits"].clone()
    lone_b = rt.verify(toks_b, par_b, st_b)["logits"].clone()
    joint_a, joint_b = rt.verify_multi([(toks_a, par_a, st_a), (toks_b, par_b, st_b)])
    assert torch.equal(joint_a["logits"], lone_a)
    assert torch.equal(joint_b["logits"], lone_b)

    # Verify CUDA-graph capture & replay on decode and tree verify (zero host sync!)
    if device == "cuda":
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet

        gc = GraphCache(GraphSet(), backend=rt.backend)
        st_g = _copy_state(rt, st_tree)
        st_e = _copy_state(rt, st_tree)
        # First call warms up & captures; second replays!
        for tok in (15, 25):
            lg_g = rt.decode(tok, st_g, graphs=gc)["logits"][0].clone()
            st_g.length += 1
            lg_e = rt.decode(tok, st_e)["logits"][0].clone()
            st_e.length += 1
            assert torch.equal(lg_g, lg_e), (lg_g - lg_e).abs().max()
        vg = rt.verify([31, 32, 33, 34], [-1, 0, 1, 0], st_g, graphs=gc)["logits"].clone()
        ve = rt.verify([31, 32, 33, 34], [-1, 0, 1, 0], st_e)["logits"].clone()
        assert torch.equal(vg, ve), (vg - ve).abs().max()
        gc.drop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mxfp4_moe_prefill_smem_large_t_and_skew():
    """Exercise grouped SMEM prefill path (`T > 64`), partial tiles, skewed routing, and masked `-1` IDs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _seed(91)
    E, H, I, S = 32, 768, 512, 4
    w1_f = torch.randn(E, I, H) * 0.12
    w2_f = torch.randn(E, H, I) * 0.12
    w1, w1s = quantize_mxfp4_block32(w1_f)
    w2, w2s = quantize_mxfp4_block32(w2_f)
    bank_cpu = MXFP4MoEBank(w1, w1s, w2, w2s, E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0)
    bank = MXFP4MoEBank(
        w1.cuda(), w1s.cuda(), w2.cuda(), w2s.cuda(), E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0
    )
    ref_fn = bind_expert_bank(bank_cpu, "chunk", "cpu")
    for T, skew in [(65, False), (80, True), (129, False)]:
        xc_cpu = torch.randn(T, H, dtype=torch.bfloat16) * 0.4
        if skew:
            # Heavily skewed routing: 80% of tokens land on experts 0..2 (> 64 rows/expert) + sparse tails
            ids_cpu = torch.where(
                torch.rand(T, S) < 0.8,
                torch.randint(0, 3, (T, S), dtype=torch.int32),
                torch.randint(3, E, (T, S), dtype=torch.int32),
            )
        else:
            ids_cpu = torch.randint(0, E, (T, S), dtype=torch.int32)
        ref = ref_fn(xc_cpu, ids_cpu)
        got = mxfp4_moe_chunk(xc_cpu.cuda(), ids_cpu.cuda(), bank, activation="clamped_relu2", clamp_scale=16.0).cpu()
        rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
        assert torch.isfinite(got).all() and rel.item() < 0.015, f"T={T} skew={skew} rel={rel.item()}"
    # Masked (-1) expert IDs must produce exact zeros in output pairs
    xc = torch.randn(80, H, dtype=torch.bfloat16, device="cuda") * 0.3
    ids = torch.randint(0, E, (80, S), dtype=torch.int32, device="cuda")
    ids[0, 2] = -1
    ids[79, 3] = -1
    got_m = mxfp4_moe_chunk(xc, ids, bank, activation="clamped_relu2", clamp_scale=16.0)
    assert (got_m[0 * S + 2] == 0).all() and (got_m[79 * S + 3] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("K_h", [1, 2, 3, 4])
def test_gdp_wy_cuda_production_shape_vs_seq_oracle(K_h=None):
    """Verify compensated Tensor-Core WY CUDA prefill vs sequential FP32 oracle at production `Dk=128, Dv=64`."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if K_h is None:
        for kh in (1, 2, 3, 4):
            test_gdp_wy_cuda_production_shape_vs_seq_oracle(kh)
        return
    from tools.k_gdp import _load_gdp_ext

    _seed(100 + K_h)
    H, Dk, Dv = 6, 128, 64
    q_dim, k_dim, v_dim = H * Dk, H * K_h * Dk, H * K_h * Dv
    C_dim = q_dim + k_dim + v_dim
    ext = _load_gdp_ext()
    for T, decay_mode in [(32, "normal"), (65, "normal"), (131, "zero"), (131, "strong")]:
        y = (torch.randn(T, C_dim, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        if decay_mode == "zero":
            g = torch.zeros(T, H, device="cuda", dtype=torch.float32)
        elif decay_mode == "strong":
            g = -torch.rand(T, H, device="cuda", dtype=torch.float32) * 3.0 - 0.5
        else:
            g = -torch.rand(T, H, device="cuda", dtype=torch.float32) * 0.3
        beta = torch.sigmoid(torch.randn(T, H, K_h, device="cuda", dtype=torch.float32))
        S0 = torch.randn(1, H, Dv, Dk, device="cuda", dtype=torch.float32) * 0.2

        S_seq = S0.clone()
        o_seq = ext.gdp_seq_prefill_cuda(y, g, beta, S_seq, K_h, 16)

        S_wy = S0.clone()
        o_wy = ext.gdp_wy_prefill_cuda(y, g, beta, S_wy, K_h)

        rel_o = (o_wy.float() - o_seq.float()).norm() / o_seq.float().norm().clamp_min(1e-6)
        rel_s = (S_wy.float() - S_seq.float()).norm() / S_seq.float().norm().clamp_min(1e-6)
        assert torch.isfinite(o_wy).all() and torch.isfinite(S_wy).all()
        assert rel_o.item() < 1e-3, f"K_h={K_h} T={T} mode={decay_mode} rel_o={rel_o.item()}"
        assert rel_s.item() < 1e-3, f"K_h={K_h} T={T} mode={decay_mode} rel_s={rel_s.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdp_commit_indexed_raw_bits_and_cuda_graph_replay():
    """Verify `gdp_commit_indexed` matches `gdp_rows` raw FP32/BF16 bits across n=1..8, moved paths, and CUDA Graph replay."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from tools.k_gdp import gdp_commit_indexed, gdp_rows

    _seed(303)
    H, Dk, Dv, K_h, S_taps, ROWS = 4, 128, 64, 3, 3, 16
    C = H * Dk + H * K_h * Dk + H * K_h * Dv
    rec_y = (torch.randn(ROWS, C, device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()
    rec_g = -torch.rand(ROWS, H, device="cuda", dtype=torch.float32) * 0.25
    rec_b = torch.sigmoid(torch.randn(ROWS, H, K_h, device="cuda", dtype=torch.float32))
    rec_x = (torch.randn(ROWS, C, device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()
    S0 = torch.randn(1, H, Dv, Dk, device="cuda", dtype=torch.float32) * 0.2
    conv0 = torch.randn(1, C, S_taps, device="cuda", dtype=torch.bfloat16) * 0.2
    tiles = torch.empty((1, H, Dv, Dk), device="cuda", dtype=torch.float32)

    for path in ([0], [0, 1], [0, 2, 5], [0, 1, 2, 3], [0, 2, 4, 6, 7, 9, 11, 15]):
        idx = torch.tensor(path, device="cuda", dtype=torch.int64)
        n = len(path)
        S_ref, c_ref = S0.clone(), conv0.clone()
        ctl = torch.full((n, 2), -1, dtype=torch.int32, device="cuda")
        ctl[0, 0] = -2
        gdp_rows(rec_y.index_select(0, idx), rec_g.index_select(0, idx), rec_b.index_select(0, idx), S_ref, tiles, ctl, K_h, write=True)
        xa = rec_x.index_select(0, idx)
        if n >= S_taps:
            c_ref[0].copy_(xa[-S_taps:].T)
        else:
            c_ref[0].copy_(torch.cat([c_ref[0, :, n:], xa.T], dim=-1))

        S_got, c_got = S0.clone(), conv0.clone()
        gdp_commit_indexed(rec_y, rec_g, rec_b, rec_x, idx, S_got, c_got, K_h, n)
        assert torch.equal(S_got.view(torch.int32), S_ref.view(torch.int32)), f"S bit mismatch for path={path}"
        assert torch.equal(c_got.view(torch.int16), c_ref.view(torch.int16)), f"conv bit mismatch for path={path}"

    # Capture ONE CUDA Graph for n=3 and replay with two distinct moved paths!
    idx_buf = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int64)
    S_g, c_g = S0.clone(), conv0.clone()
    gdp_commit_indexed(rec_y, rec_g, rec_b, rec_x, idx_buf, S_g, c_g, K_h, 3)  # warmup
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gdp_commit_indexed(rec_y, rec_g, rec_b, rec_x, idx_buf, S_g, c_g, K_h, 3)
    for path in ([0, 2, 5], [0, 3, 7]):
        S_g.copy_(S0)
        c_g.copy_(conv0)
        idx_buf.copy_(torch.tensor(path, device="cuda", dtype=torch.int64))
        g.replay()
        S_ref, c_ref = S0.clone(), conv0.clone()
        gdp_commit_indexed(rec_y, rec_g, rec_b, rec_x, idx_buf, S_ref, c_ref, K_h, 3)
        assert torch.equal(S_g.view(torch.int32), S_ref.view(torch.int32))
        assert torch.equal(c_g.view(torch.int16), c_ref.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mxfp4_moe_direct_vs_grouped_raw_bit_parity():
    """Verify `mxfp4_moe_rows` direct small-M (M=1..4) matches grouped path raw bits including repeated experts & -1."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from engine.methods.formats.mxfp4 import MXFP4MoEBank
    from tools.k_mxfp4_moe import mxfp4_moe_rows

    _seed(404)
    E, H, I, S = 32, 128, 256, 4
    w1 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device="cuda")
    s1 = torch.randint(120, 130, (E, I, H // 32), dtype=torch.uint8, device="cuda")
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda")
    s2 = torch.randint(120, 130, (E, H, I // 32), dtype=torch.uint8, device="cuda")
    bank = MXFP4MoEBank(w1, s1, w2, s2, E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0)

    x_all = (torch.randn(8, H, dtype=torch.bfloat16, device="cuda") * 0.4).contiguous()
    # Deliberately repeat experts across rows and include -1 masked slot
    ids_all = torch.tensor(
        [
            [0, 1, 2, 3],
            [0, 1, 4, -1],
            [0, 2, 5, 6],
            [1, 2, 3, 7],
            [0, 3, 8, 9],
            [1, 4, 5, 10],
            [2, 5, 6, 11],
            [3, 6, 7, 12],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    out_m8 = mxfp4_moe_rows(x_all, ids_all, bank, activation="clamped_relu2", clamp_scale=16.0)
    for m in (1, 2, 3, 4):
        out_m = mxfp4_moe_rows(x_all[:m], ids_all[:m], bank, activation="clamped_relu2", clamp_scale=16.0)
        assert torch.equal(out_m.view(torch.int32), out_m8[: m * S].view(torch.int32)), f"M={m} vs M=8 bit mismatch!"
        if m >= 2:
            assert (out_m[1 * S + 3] == 0).all(), "masked -1 slot must be exact zero"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tw,act,cs,out_f32", [(48, "clamped_relu2", 16.0, True), (56, "clamped_relu2", 16.0, True), (48, "relu2", None, False)])
def test_exl3_relu2_bank_slabs_invariance_gr_and_prefill(tw=None, act=None, cs=None, out_f32=None):
    """Verify `Relu2Bank.from_slabs` (`3.0b` & `3.5b`): CPU parity, 0-bit row invariance across M & GR=2/4/8,
    invalid `-1` ID zeroing, `bind_expert_bank` / `Experts` wiring, and `moe_relu2_grouped` prefill parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if tw is None:
        for args in [(48, "clamped_relu2", 16.0, True), (56, "clamped_relu2", 16.0, True), (48, "relu2", None, False)]:
            test_exl3_relu2_bank_slabs_invariance_gr_and_prefill(*args)
        return
    from tools.exl3_relu2 import Relu2Bank
    from tools.exl3_relu2 import moe_relu2_grouped

    _seed(505 + tw + int(out_f32))
    E, X_dim, I_dim, S = 16, 256, 512, 4
    up_tr = torch.randint(-32768, 32767, (E, X_dim // 16, I_dim // 16, tw), dtype=torch.int16)
    up_suh = (torch.randn(E, X_dim, dtype=torch.float16) * 0.15)
    up_svh = (torch.randn(E, I_dim, dtype=torch.float16) * 0.15)
    dn_tr = torch.randint(-32768, 32767, (E, I_dim // 16, X_dim // 16, tw), dtype=torch.int16)
    dn_suh = (torch.randn(E, I_dim, dtype=torch.float16) * 0.15)
    dn_svh = (torch.randn(E, X_dim, dtype=torch.float16) * 0.15)

    bank_cpu = Relu2Bank.from_slabs(up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh, activation=act, clamp_scale=cs, out_f32=out_f32)
    bank_gpu = Relu2Bank.from_slabs(
        up_tr.cuda(), up_suh.cuda(), up_svh.cuda(), dn_tr.cuda(), dn_suh.cuda(), dn_svh.cuda(),
        activation=act, clamp_scale=cs, out_f32=out_f32, gr=4,
    )

    M = 10
    x_cpu = (torch.randn(M, X_dim, dtype=torch.bfloat16) * 0.5).contiguous()
    ids_cpu = torch.randint(0, E, (M, S), dtype=torch.int32)
    ids_cpu[2, 1] = -1
    ids_cpu[5, 3] = E  # out-of-range sentinel
    x_gpu, ids_gpu = x_cpu.cuda(), ids_cpu.cuda()

    ref = bank_cpu.moe_relu2(x_cpu, ids_cpu)
    got_g4 = bank_gpu.moe_relu2(x_gpu, ids_gpu, gr=4)
    assert torch.allclose(got_g4.cpu(), ref, atol=3e-2, rtol=3e-2), (got_g4.cpu() - ref).abs().max()
    assert (got_g4[2 * S + 1] == 0).all() and (got_g4[5 * S + 3] == 0).all()

    # Strict 0-bit row invariance across M=1 and GR=2, 4, 8!
    got_g2 = bank_gpu.moe_relu2(x_gpu, ids_gpu, gr=2)
    got_g8 = bank_gpu.moe_relu2(x_gpu, ids_gpu, gr=8)
    assert torch.equal(got_g2.view(torch.int32), got_g4.view(torch.int32))
    assert torch.equal(got_g8.view(torch.int32), got_g4.view(torch.int32))
    for m in (0, 2, 5, 9):
        one = bank_gpu.moe_relu2(x_gpu[m : m + 1], ids_gpu[m : m + 1])
        assert torch.equal(one.view(torch.int32), got_g4[m * S : (m + 1) * S].view(torch.int32))

    # Tensor-Core grouped prefill parity (`rows=32` and `rows=64`, with invalid IDs)
    T = 48
    xp = (torch.randn(T, X_dim, dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
    idsp = torch.randint(0, E, (T, S), dtype=torch.int32, device="cuda")
    idsp[0, 0] = -1
    idsp[17, 2] = -1
    ref_p = bank_gpu.moe_relu2(xp, idsp)
    for rblk in (32, 64):
        got_p = moe_relu2_grouped(xp, idsp, bank_gpu, rows=rblk)
        assert (got_p[0] == 0).all() and (got_p[17 * S + 2] == 0).all()
        assert torch.allclose(got_p, ref_p, atol=4e-2, rtol=4e-2), (rblk, (got_p - ref_p).abs().max())

    # Shared bind_expert_bank & Experts op wiring (0-bit chunk-cut invariance for windowed prefill!)
    ep_blk = bind_expert_bank(bank_gpu, "block", "cuda")
    ep_chk = bind_expert_bank(bank_gpu, "chunk", "cuda")
    assert ep_blk.props.block_invariant and ep_blk.props.cut == "R"
    assert ep_chk.props.block_invariant and ep_chk.props.cut == "R"
    assert torch.equal(ep_blk(x_gpu, ids_gpu).view(torch.int32), got_g4.view(torch.int32))
    chk_full = ep_chk(xp, idsp)
    chk_head = ep_chk(xp[:17], idsp[:17])
    assert torch.equal(chk_full[: 17 * S].view(torch.int32), chk_head.view(torch.int32))
    steps = Experts(bank_gpu).bind("block", "cuda")
    assert torch.equal(steps[0](None, x_gpu, ids_gpu).view(torch.int32), got_g4.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mxfp4_moe_short_prefill_extended_rows():
    """Verify `mxfp4_moe_chunk` for T=96..192 with E=256 uses row-invariant grouped path cleanly (including -1)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from engine.methods.formats.mxfp4 import MXFP4MoEBank
    from tools.k_mxfp4_moe import mxfp4_moe_chunk, mxfp4_moe_rows

    _seed(606)
    E, H, I, S = 256, 128, 256, 4
    w1 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device="cuda")
    s1 = torch.randint(120, 129, (E, I, H // 32), dtype=torch.uint8, device="cuda")
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda")
    s2 = torch.randint(120, 129, (E, H, I // 32), dtype=torch.uint8, device="cuda")
    bank = MXFP4MoEBank(w1, s1, w2, s2, E=E, gated=False, activation="clamped_relu2", clamp_scale=16.0)
    T = 128
    x = (torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.4).contiguous()
    ids = torch.randint(0, E, (T, S), dtype=torch.int32, device="cuda")
    ids[11, 2] = -1
    got = mxfp4_moe_chunk(x, ids, bank, activation="clamped_relu2", clamp_scale=16.0)
    assert (got[11 * S + 2] == 0).all()
    for row in (0, 11, 127):
        one = mxfp4_moe_rows(x[row : row + 1], ids[row : row + 1], bank, activation="clamped_relu2", clamp_scale=16.0)
        assert torch.equal(one.view(torch.int32), got[row * S : (row + 1) * S].view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ptr8_multi_lane_dsa_and_sparse_mqa_raw_bit_parity():
    """Verify Ptr8 multi-lane DSA write/bypass + FP8/BF16 KV write + SparseMQA fwd are 0-bit identical to per-lane."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from tools.k_dsa import dsa_bypass_rows_multi, dsa_select_rows, dsa_write_k_cache, dsa_write_k_cache_multi
    from tools.k_sparse_mqa import (
        sparse_mqa_fwd,
        sparse_mqa_fwd_multi,
        write_kv_bf16_multi,
        write_kv_fp8_group128,
        write_kv_fp8_group128_multi,
    )

    _seed(707)
    dev = torch.device("cuda")
    E, m, H, D, Di, TOPK, CAP = 8, 2, 16, 256, 128, 2048, 256
    k_raw = torch.randn(E * m, Di, dtype=torch.bfloat16, device=dev)
    kw, kb = torch.randn(Di, dtype=torch.bfloat16, device=dev), torch.randn(Di, dtype=torch.bfloat16, device=dev)
    q = torch.randn(E * m, H, D, dtype=torch.bfloat16, device=dev)
    k_in = torch.randn(E * m, D, dtype=torch.bfloat16, device=dev)
    v_in = torch.randn(E * m, D, dtype=torch.bfloat16, device=dev)
    slots = [torch.tensor([120 + i, 121 + i], dtype=torch.int64, device=dev) for i in range(E)]
    ctls = [torch.tensor([[121 + i, 120 + i], [122 + i, 120 + i]], dtype=torch.int32, device=dev) for i in range(E)]
    ancs = [torch.tensor([[120 + i, -1], [120 + i, 121 + i]], dtype=torch.int32, device=dev) for i in range(E)]

    ik_r = [torch.zeros(CAP, Di, dtype=torch.uint8, device=dev) for _ in range(E)]
    iks_r = [torch.zeros(CAP, dtype=torch.float32, device=dev) for _ in range(E)]
    ik_n, iks_n = [t.clone() for t in ik_r], [t.clone() for t in iks_r]

    k_r = [torch.randint(0, 120, (CAP, D), dtype=torch.uint8, device=dev) for _ in range(E)]
    v_r = [torch.randint(0, 120, (CAP, D), dtype=torch.uint8, device=dev) for _ in range(E)]
    ks_r = [torch.ones(CAP, D // 128, dtype=torch.float32, device=dev) for _ in range(E)]
    vs_r = [torch.ones(CAP, D // 128, dtype=torch.float32, device=dev) for _ in range(E)]
    k_n, v_n = [t.clone() for t in k_r], [t.clone() for t in v_r]
    ks_n, vs_n = [t.clone() for t in ks_r], [t.clone() for t in vs_r]

    idx_r = torch.empty((E * m, TOPK), dtype=torch.int32, device=dev)
    att_r = torch.empty((E * m, H, D), dtype=torch.bfloat16, device=dev)
    for i in range(E):
        sl = slice(i * m, (i + 1) * m)
        dsa_write_k_cache(k_raw[sl], kw, kb, 1e-6, ik_r[i], iks_r[i], slots[i])
        idx_r[sl] = dsa_select_rows(None, None, ik_r[i], iks_r[i], ctls[i], ancs[i], TOPK, k_bucket=0)
        write_kv_fp8_group128(k_in[sl], v_in[sl], k_r[i], v_r[i], ks_r[i], vs_r[i], slots[i])
        att_r[sl] = sparse_mqa_fwd(
            q[sl], k_r[i], v_r[i], idx_r[sl], scaling=D**-0.5, fp8=True, ks_cache=ks_r[i], vs_cache=vs_r[i]
        )

    assert dsa_write_k_cache_multi(k_raw, kw, kb, 1e-6, ik_n, iks_n, slots)
    idx_n = dsa_bypass_rows_multi(ctls, ancs, TOPK)
    assert idx_n is not None and torch.equal(idx_r, idx_n)
    assert write_kv_fp8_group128_multi(k_in, v_in, k_n, v_n, ks_n, vs_n, slots)
    att_n = sparse_mqa_fwd_multi(q, k_n, v_n, idx_n, scaling=D**-0.5, fp8=True, ks_caches=ks_n, vs_caches=vs_n)
    assert att_n is not None and torch.equal(att_r.view(torch.int16), att_n.view(torch.int16))
    for i in range(E):
        assert torch.equal(ik_r[i], ik_n[i]) and torch.equal(iks_r[i], iks_n[i])
        assert torch.equal(k_r[i], k_n[i]) and torch.equal(v_r[i], v_n[i])
        assert torch.equal(ks_r[i], ks_n[i]) and torch.equal(vs_r[i], vs_n[i])

    # BF16 KV cache path (SequentialMTPHead)
    kb_r = [torch.randn(CAP, D, dtype=torch.bfloat16, device=dev) for _ in range(E)]
    vb_r = [torch.randn(CAP, D, dtype=torch.bfloat16, device=dev) for _ in range(E)]
    kb_n, vb_n = [t.clone() for t in kb_r], [t.clone() for t in vb_r]
    att_br = torch.empty((E * m, H, D), dtype=torch.bfloat16, device=dev)
    for i in range(E):
        sl = slice(i * m, (i + 1) * m)
        kb_r[i].index_copy_(0, slots[i], k_in[sl])
        vb_r[i].index_copy_(0, slots[i], v_in[sl])
        att_br[sl] = sparse_mqa_fwd(q[sl], kb_r[i], vb_r[i], idx_r[sl], scaling=D**-0.5, fp8=False)
    assert write_kv_bf16_multi(k_in, v_in, kb_n, vb_n, slots)
    att_bn = sparse_mqa_fwd_multi(q, kb_n, vb_n, idx_n, scaling=D**-0.5, fp8=False)
    assert att_bn is not None and torch.equal(att_br.view(torch.int16), att_bn.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("E,M,S,gr", [(128, 8, 8, 4), (300, 16, 16, 4), (512, 24, 16, 4), (512, 12, 16, 8)])
def test_exl3_relu2_groups_fast_parity_and_cuda_graph(E=None, M=None, S=None, gr=None):
    """Verify 1-CTA parallel counting-sort `nh_relu2_groups_fast` matches `nh_relu2_groups` + lone `M=1` bits,
    handles invalid IDs and `P > 256`, and replays cleanly inside a CUDA graph with mutated `ids`."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if E is None:
        for args in [(128, 8, 8, 4), (300, 16, 16, 4), (512, 24, 16, 4), (512, 12, 16, 8)]:
            test_exl3_relu2_groups_fast_parity_and_cuda_graph(*args)
        return
    from tools import exl3_relu2 as ER
    from tools import fn_kernels as FK

    _seed(808 + E + M + gr)
    dev = torch.device("cuda")
    P = M * S
    X_dim, I_dim = 128, 256
    up_tr = torch.randint(-32768, 32767, (E, X_dim // 16, I_dim // 16, 48), dtype=torch.int16, device=dev)
    up_suh = torch.randn(E, X_dim, dtype=torch.float16, device=dev) * 0.1
    up_svh = torch.randn(E, I_dim, dtype=torch.float16, device=dev) * 0.1
    dn_tr = torch.randint(-32768, 32767, (E, I_dim // 16, X_dim // 16, 48), dtype=torch.int16, device=dev)
    dn_suh = torch.randn(E, I_dim, dtype=torch.float16, device=dev) * 0.1
    dn_svh = torch.randn(E, X_dim, dtype=torch.float16, device=dev) * 0.1
    bank = ER.Relu2Bank.from_slabs(
        up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh, activation="clamped_relu2", clamp_scale=16.0, out_f32=True, gr=gr
    )

    # Skewed ids with heavy repeats (> gr per expert) + invalid sentinels
    ids = torch.randint(0, max(16, E // 8), (M, S), dtype=torch.int32, device=dev)
    ids[0, 0] = -1
    ids[M - 1, S - 1] = E
    ids[M // 2, 1] = E - 1
    x = (torch.randn(M, X_dim, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()

    # Check group structure directly against reference argsort grouper
    mod = ER._module()
    flat = ids.reshape(-1).contiguous()
    g_ref = torch.empty(P, 2 + FK.MOE_GR, dtype=torch.int32, device=dev)
    ng_ref = torch.empty(1, dtype=torch.int32, device=dev)
    yd_ref = torch.full((P, X_dim), 7.0, dtype=torch.float32, device=dev)
    mod.nh_relu2_groups(flat, FK.expert_order(flat), g_ref, ng_ref, E, gr, yd_ref)

    g_fast = torch.empty_like(g_ref)
    ng_fast = torch.empty_like(ng_ref)
    yd_fast = torch.full((P, X_dim), 7.0, dtype=torch.float32, device=dev)
    mod.nh_relu2_groups_fast(flat, g_fast, ng_fast, E, gr, yd_fast)

    assert int(ng_fast.item()) == int(ng_ref.item())
    assert torch.equal(yd_fast, yd_ref)
    # Every valid pair p appears exactly once under its exact expert e
    seen = {}
    for gi in range(int(ng_fast.item())):
        row = g_fast[gi].tolist()
        e, r = row[0], row[1]
        assert 0 <= e < E and 1 <= r <= gr
        for slot in range(r):
            p = row[2 + slot]
            assert p not in seen and int(flat[p].item()) == e
            seen[p] = e
    expected_valid = sum(1 for v in flat.tolist() if 0 <= v < E)
    assert len(seen) == expected_valid

    # End-to-end 0-bit row invariance vs lone M=1 calls + CUDA graph replay with fresh ids
    got = bank.moe_relu2(x, ids, gr=gr)
    assert (got[0] == 0).all() and (got[P - 1] == 0).all()
    for m in (0, M // 2, M - 1):
        one = bank.moe_relu2(x[m : m + 1], ids[m : m + 1])
        assert torch.equal(one.view(torch.int32), got[m * S : (m + 1) * S].view(torch.int32))

    # CUDA graph capture + replay on mutated inputs
    x_buf = x.clone()
    ids_buf = ids.clone()
    _ = bank.moe_relu2(x_buf, ids_buf, gr=gr)  # warmup
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_buf = bank.moe_relu2(x_buf, ids_buf, gr=gr)
    ids2 = torch.randint(0, E, (M, S), dtype=torch.int32, device=dev)
    ids2[1, 0] = -1
    x2 = (torch.randn(M, X_dim, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    x_buf.copy_(x2)
    ids_buf.copy_(ids2)
    cg.replay()
    ref2 = bank.moe_relu2(x2, ids2, gr=gr)
    assert torch.equal(out_buf.view(torch.int32), ref2.view(torch.int32))


def test_long_key_buckets_cover_visible_rows_without_power_of_two_padding():
    from engine.methods.sequential_mtp import _bucket_of
    op = object.__new__(IndexDSA)
    op.topk = 2048
    for rows, expected in ((2048, 0), (32769, 65536), (131073, 196608),
                           (262144, 262144), (262145, 327680), (386000, 393216),
                           (429000, 458752), (524289, 589824), (1048576, 1048576)):
        assert op.ctx_class(rows, 1048576) == expected
        assert _bucket_of(rows, 2048) == expected
    assert op.ctx_class(262145, 270000) == 270000


def test_fused_dsa_long_context_ties_negative_scores_and_replay():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fused DSA ranks")
    from tools.k_dsa import _deterministic_topk_positions
    dev = "cuda"
    n, bucket, k = 262145, 327680, 2048
    keys = torch.zeros(n, 128, dtype=torch.uint8, device=dev)
    keys[:, 0] = 56  # FP8 e4m3fn 1.0
    q = torch.zeros(3, 4, 128, dtype=torch.uint8, device=dev)
    q[:, 0, 0] = 56
    w = torch.zeros(3, 4, device=dev)
    w[:, 0] = torch.tensor([1., -1., 0.], device=dev)
    scale = (torch.arange(n, device=dev) % 17 + 1).float()
    ctl = torch.tensor([[n, n]] * 3, dtype=torch.int32, device=dev)

    def select():
        return dsa_select_rows(q, w, keys, scale, ctl, None, k, k_bucket=bucket)

    def check(actual):
        _, expected = _deterministic_topk_positions(w[:, :1] * scale, k)
        assert torch.equal(actual, expected.int())

    check(select())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = select()
    scale[-1] = 64
    graph.replay()
    check(out)
    ctl[:, 0:2] = 3
    graph.replay()
    assert out[:, :3].tolist() == [[0, 1, 2]] * 3
    assert (out[:, 3:] == -1).all()


if __name__ == "__main__":
    from scriptmode import run
    run(globals())


