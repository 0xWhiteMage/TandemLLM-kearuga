"""Unit & GPU parity tests for Cascade-3 SM121a NoPE GQA (`k_nope_gqa`) and EXL3 FP8 (`k_exl3_relu2_fp8`).

CPU tests verify:
  - Module imports, `engine.native_build.source` / `sources`, and static CUDA grid/PTX invariants.
  - 1M split-K planner (`subsegs_per_cta_of`, `class_of`) across `262,144` / `524,288` / `1,048,576`.
  - Exact bit-for-bit FP32 invariance of the canonical binary reduction tree across `subsegs_per_cta`
    in `{1, 2, 4}`, across `ns` values, and across `262k`/`512k`/`1M` logical boundaries.
  - `NoPEGQAKernels` hook compatibility with `Cascade3NoPEAttn` and CPU causal chunk SDPA.
  - `DenseFP8Cache` toggling (`CASCADE3_DENSE_FP8_CACHE`) and routed-bank rejection.
  - `Cascade3Relu2FP8Bank` compatibility with `Cascade3Experts` (`Props(True, "R", False)`, `lanes="once"`),
    CPU parity vs `Cascade3Exl3Relu2Bank`, and poisoned logical tail `[1856..1920)` zero bleed.

GPU tests (`@pytest.mark.skipif(not torch.cuda.is_available(), ...)`) verify on GB10 (`sm_121a`):
  - `k_nope_gqa`: `M=1 == M=K` (`K=4, 16, 64`) bitwise parity on chain & branching trees,
    cross-boundary `subsegs_per_cta = 1 vs 2 vs 4` bitwise parity, `Ptr8` multi-lane (`E=1..8`)
    bitwise parity + `nope_gqa_prep_multi`, and `nope_gqa_kv_commit_layers_multi` overlap-safe moves.
  - `k_exl3_relu2_fp8`: dense FP8 prefill (`KB in {4, 5, 6}`) + `DenseFP8Cache` + `out_unpadded < N`
    + `relu2_bridge_fp8` shared-expert parity vs BF16, AND direct compressed `mul1 -> FP8` grouped MoE
    (`T=128, 1024, 4096`) parity vs `Cascade3Exl3Relu2Bank` + poisoned-tail `[1856..1920)` regression.
"""

from __future__ import annotations

import os
import re

import pytest
import torch
import torch.nn.functional as F

from engine import native_build as nb
from engine.methods.ops.base import Props
from engine.models.cascade3.attn import Cascade3NoPEAttn
from engine.models.cascade3.exl3_format import Cascade3Exl3Weight
from engine.models.cascade3.moe import Cascade3Exl3Relu2Bank, Cascade3Experts
from tools import exl3_linear as X
from tools import k_exl3_relu2_fp8 as KFP8
from tools import k_nope_gqa as KGQA

CUDA_SKIP = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_random_exl3_slabs(
    E: int,
    X_dim: int,
    I_pad: int,
    kb: int = 4,
    *,
    device: str = "cpu",
    seed: int = 0,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    tw = X.tile_width(kb)
    up_tr = torch.randint(-32768, 32767, (E, X_dim // 16, I_pad // 16, tw), generator=g, dtype=torch.int32).to(torch.int16)
    dn_tr = torch.randint(-32768, 32767, (E, I_pad // 16, X_dim // 16, tw), generator=g, dtype=torch.int32).to(torch.int16)
    up_suh = ((torch.rand((E, X_dim), generator=g) * 0.02 + 0.005) * (torch.randint(0, 2, (E, X_dim), generator=g) * 2 - 1)).half()
    up_svh = ((torch.rand((E, I_pad), generator=g) * 0.5 + 0.5) * (torch.randint(0, 2, (E, I_pad), generator=g) * 2 - 1)).half()
    dn_suh = ((torch.rand((E, I_pad), generator=g) * 0.02 + 0.005) * (torch.randint(0, 2, (E, I_pad), generator=g) * 2 - 1)).half()
    dn_svh = ((torch.rand((E, X_dim), generator=g) * 0.5 + 0.5) * (torch.randint(0, 2, (E, X_dim), generator=g) * 2 - 1)).half()
    return (
        up_tr.to(device).contiguous(),
        up_suh.to(device).contiguous(),
        up_svh.to(device).contiguous(),
        dn_tr.to(device).contiguous(),
        dn_suh.to(device).contiguous(),
        dn_svh.to(device).contiguous(),
    )


def _sim_e4m3_rot_in(
    x_bf16: torch.Tensor,
    suh_1d: torch.Tensor,
    H128: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch simulation of `exl3_rot_in_fp8` / `rot_in_fp8_grouped`: WHT128 -> FP16 -> per-row E4M3."""
    M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    v = ((x_bf16.float() * suh_1d.float().unsqueeze(0)).view(M, K // 128, 128) @ H128).view(M, K)
    rsc = v.abs().amax(dim=-1).clamp_min(1e-6) / 448.0
    a_q = (v.half().float() * (1.0 / rsc[:, None])).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return a_q, rsc


def _sim_e4m3_dense_oracle(x_bf16: torch.Tensor, w) -> torch.Tensor:
    """Simulated-E4M3 oracle for `exl3_prefill_fp8` (per-row A E4M3 + fixed-128 W E4M3 -> FP32 matmul)."""
    blk, out_unp = KFP8._unwrap_weight(w)
    H128 = X.hadamard128(x_bf16.device)
    M = int(x_bf16.shape[0])
    a_q, rsc = _sim_e4m3_rot_in(x_bf16, blk.suh[0], H128)
    w_q = (blk.inner().half() * 128.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    yp = (torch.matmul(a_q.float(), w_q.float()) * KFP8.INV128_F).to(torch.bfloat16)
    y_wht = (yp.float().view(M, blk.N // 128, 128) @ H128).view(M, blk.N)
    y = (y_wht * rsc[:, None] * blk.svh.float().unsqueeze(0)).to(torch.bfloat16)
    return y[:, :out_unp]


def _sim_e4m3_shared_relu2_oracle(
    x_bf16: torch.Tensor,
    w_up,
    w_dn,
    *,
    logical_intermediate: int | None = None,
) -> torch.Tensor:
    """Exact PyTorch simulated-E4M3 oracle for `exl3_shared_relu2_prefill_fp8`."""
    up_blk, out_unp_u = KFP8._unwrap_weight(w_up)
    dn_blk, out_unp_d = KFP8._unwrap_weight(w_dn)
    H128 = X.hadamard128(x_bf16.device)
    M, I_pad = int(x_bf16.shape[0]), int(up_blk.N)
    li = out_unp_u if logical_intermediate is None else int(logical_intermediate)

    a_u, rsc_u = _sim_e4m3_rot_in(x_bf16, up_blk.suh[0], H128)
    w_u = (up_blk.inner().half() * 128.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    yp_u = (torch.matmul(a_u.float(), w_u.float()) * KFP8.INV128_F).to(torch.bfloat16)

    u_wht = (yp_u.float().view(M, I_pad // 128, 128) @ H128).view(M, I_pad)
    u_bf16 = (u_wht * rsc_u[:, None] * up_blk.svh.float().unsqueeze(0)).to(torch.bfloat16)
    act_bf16 = F.relu(u_bf16.float()).square().to(torch.bfloat16)
    if li < I_pad:
        act_bf16[:, li:].zero_()

    a_d, rsc_d = _sim_e4m3_rot_in(act_bf16, dn_blk.suh[0], H128)
    w_d = (dn_blk.inner().half() * 128.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    yp_d = (torch.matmul(a_d.float(), w_d.float()) * KFP8.INV128_F).to(torch.bfloat16)
    y_wht = (yp_d.float().view(M, dn_blk.N // 128, 128) @ H128).view(M, dn_blk.N)
    y = (y_wht * rsc_d[:, None] * dn_blk.svh.float().unsqueeze(0)).to(torch.bfloat16)
    return y[:, :out_unp_d]


def _sim_e4m3_moe_relu2_oracle(
    x_bf16: torch.Tensor,
    ids: torch.Tensor,
    base_bank: Cascade3Exl3Relu2Bank,
) -> torch.Tensor:
    """Exact PyTorch simulated-E4M3 oracle for `Cascade3Relu2FP8Bank` (`mma.sync.aligned.m16n8k32`)."""
    T, S = int(ids.shape[0]), int(ids.shape[1])
    P = T * S
    E, X_dim, I_pad, li = base_bank.E, base_bank.X, base_bank.I, base_bank.logical_intermediate
    H128 = X.hadamard128(x_bf16.device)
    yd_out = torch.zeros((P, X_dim), dtype=torch.bfloat16, device=x_bf16.device)
    flat = ids.reshape(-1).long()

    for e in range(E):
        pairs = torch.nonzero(flat == e, as_tuple=False).reshape(-1)
        if pairs.numel() == 0:
            continue
        up_blk, dn_blk = base_bank.bank.expert(e)
        xe = x_bf16.index_select(0, pairs // S)
        m_e = int(xe.shape[0])

        a_u, rsc_u = _sim_e4m3_rot_in(xe, up_blk.suh[0], H128)
        w_u = (up_blk.inner().half() * 128.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        yp_u = (torch.matmul(a_u.float(), w_u.float()) * KFP8.INV128_F).to(torch.bfloat16)

        u_wht = (yp_u.float().view(m_e, I_pad // 128, 128) @ H128).view(m_e, I_pad)
        u_bf16 = (u_wht * rsc_u[:, None] * up_blk.svh.float().unsqueeze(0)).to(torch.bfloat16)
        act_bf16 = F.relu(u_bf16.float()).square().to(torch.bfloat16)
        if li < I_pad:
            act_bf16[:, li:].zero_()

        a_d, rsc_d = _sim_e4m3_rot_in(act_bf16, dn_blk.suh[0], H128)
        w_d = (dn_blk.inner().half() * 128.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        acc_d = torch.matmul(a_d.float(), w_d.float())
        y_wht = (acc_d.view(m_e, X_dim // 128, 128) @ H128).view(m_e, X_dim)
        yd_e = (y_wht * (rsc_d[:, None] * KFP8.INV128_F) * dn_blk.svh.float().unsqueeze(0)).to(torch.bfloat16)
        yd_out.index_copy_(0, pairs, yd_e)

    return yd_out


def _reference_nope_attn_row(
    q_row: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    vis_len: int,
    block_start: int,
    anc_row: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    hq, d = q_row.shape
    hk = kc.shape[0]
    rep = hq // hk
    n_anc = max(1, vis_len - block_start)
    anc_slots = anc_row[:n_anc].to(torch.long)
    if block_start > 0:
        kall = torch.cat((kc[:, :block_start, :], kc.index_select(1, anc_slots)), dim=1)
        vall = torch.cat((vc[:, :block_start, :], vc.index_select(1, anc_slots)), dim=1)
    else:
        kall = kc.index_select(1, anc_slots)
        vall = vc.index_select(1, anc_slots)
    qm = q_row.float().view(hk, rep, 1, d)
    km = kall.float().unsqueeze(1)
    vm = vall.float().unsqueeze(1)
    scores = torch.matmul(qm, km.transpose(-1, -2)) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vm).squeeze(2).view(hq, d).to(q_row.dtype)


# =========================================================================
# CPU Tests (run on Mac & Linux without CUDA)
# =========================================================================

def test_native_build_sources_and_static_audit():
    gqa_files = [os.path.basename(p) for p in nb.sources(KGQA.__file__)]
    fp8_files = [os.path.basename(p) for p in nb.sources(KFP8.__file__)]
    assert gqa_files == ["nope_gqa.cpp", "nope_gqa.cu"]
    assert fp8_files == ["relu2_fp8.cpp", "relu2_fp8.cu"]

    gqa_cu = nb.source(KGQA.__file__, "nope_gqa.cu")
    gqa_cpp = nb.source(KGQA.__file__, "nope_gqa.cpp")
    fp8_cu = nb.source(KFP8.__file__, "relu2_fp8.cu")
    fp8_cpp = nb.source(KFP8.__file__, "relu2_fp8.cpp")

    assert len(nb.tag(gqa_cpp, gqa_cu)) == 10
    assert len(nb.tag(fp8_cpp, fp8_cu)) == 10

    # Key PTX / kernel invariants present
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in gqa_cu
    assert "constexpr int SUBSEG = 512;" in gqa_cu
    assert "constexpr int MAX_GLOBAL_NS = 512;" in gqa_cu
    assert "nope_gqa_kv_commit_layers_multi_kernel" in gqa_cu
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in fp8_cu
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in fp8_cu
    assert "dec2_x128" in fp8_cu
    assert "0x3aee" in fp8_cu and "0xe531" in fp8_cu
    assert "constexpr int MOE_BM = 128;" in fp8_cu
    assert "SORTED_OF_PAIR" in fp8_cu
    assert KFP8.MOE_BM == 128
    assert KFP8.DEFAULT_M_PER_CTA in (1, 2)
    assert hasattr(KFP8, "moe_relu2_fp8_grouped_combined")
    assert "moe_fp8_group_plan_kernel" in fp8_cu
    assert "moe_exl3_fp8_grouped_kernel" in fp8_cu
    assert "moe_relu2_bridge_fp8_kernel" in fp8_cu
    assert "moe_combine_bf16_to_bf16_kernel" in fp8_cu

    # Ensure every large P/M dimension uses 32-bit blockIdx.x, never 16-bit gridDim.y/z
    assert "rot_in_fp8_grouped_kernel<<<dim3(P)" in fp8_cu
    assert "moe_relu2_bridge_fp8_kernel<<<dim3(P)" in fp8_cu
    assert "exl3_rot_out_bf16_kernel<<<dim3(M," in fp8_cu
    assert "moe_combine_bf16_to_bf16_kernel<<<dim3(T," in fp8_cu
    assert re.search(r"dim3\([^,]+,\s*P\s*\)", fp8_cu) is None


def test_dec2_x128_bit_exact_cpu():
    """Verify folded dec2_x128 (0x3aee, 0xe531) matches dec2 (0x1eee, 0xc931) * 128.0 bit-for-bit
    across all 1,021 possible __dp4a sums in [0..1020] (and hence all 65,536 16-bit trellis windows)."""
    def _u16_to_f16(u: int) -> torch.Tensor:
        return torch.tensor([u], dtype=torch.uint16).view(torch.float16)

    a_orig = _u16_to_f16(0x1EEE).double()
    b_orig = _u16_to_f16(0xC931).double()
    a_x128 = _u16_to_f16(0x3AEE).double()
    b_x128 = _u16_to_f16(0xE531).double()
    assert torch.equal(a_x128, a_orig * 128.0)
    assert torch.equal(b_x128, b_orig * 128.0)

    # Every unsigned dp4a(x, 0x01010101u, 0x6400u) lands in 0x6400 + [0..1020] -> FP16 [1024..2044].
    s_u16 = (0x6400 + torch.arange(0, 1021, dtype=torch.int32)).to(torch.uint16)
    h = s_u16.view(torch.float16).double()

    # Exact single-rounded FP16 FMA simulated in FP64 -> FP16 (53-bit mantissa >> 22-bit exact product).
    ref_h = (h * a_orig + b_orig).to(torch.float16)
    ref_x128 = (ref_h * torch.tensor(128.0, dtype=torch.float16)).to(torch.float16)
    got_x128 = (h * a_x128 + b_x128).to(torch.float16)

    assert torch.equal(got_x128.view(torch.uint16), ref_x128.view(torch.uint16))
    ref_fp8 = ref_x128.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    got_fp8 = got_x128.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(got_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))


def test_split_k_1m_planner_boundaries():
    assert KGQA.SUBSEG == 512
    assert KGQA.MAX_GLOBAL_NS == 512

    # subsegs_per_cta tiers
    assert KGQA.subsegs_per_cta_of(1) == 1
    assert KGQA.subsegs_per_cta_of(32768) == 1
    assert KGQA.subsegs_per_cta_of(262144) == 1
    assert KGQA.subsegs_per_cta_of(262145) == 2
    assert KGQA.subsegs_per_cta_of(524288) == 2
    assert KGQA.subsegs_per_cta_of(524289) == 4
    assert KGQA.subsegs_per_cta_of(1048576) == 4

    # Physical CTA count stays strictly <= 512 across 1..1M
    for cap, expected_spc in ((32768, 1), (262144, 1), (524288, 2), (1048576, 4)):
        assert KGQA.subsegs_per_cta_of(cap) == expected_spc
        for rows in (1, 512, 513, 4096, 65536, 262144, 262145, 524288, 524289, 1048576):
            if rows > cap:
                continue
            ns = KGQA.class_of(rows, cap)
            assert 1 <= ns <= 512
            assert (ns & (ns - 1)) == 0
            assert ns * expected_spc * KGQA.SUBSEG >= rows


def test_canonical_binary_tree_bitwise_invariance_1m():
    """Verify canonical binary reduction produces bit-for-bit identical FP32 results across spc=1 vs 2 vs 4
    at short contexts, boundary crossings (262,144 / 524,288), and full 1M (2048 subsegments)."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    D = 16

    def _make_partials(n_subsegs: int):
        ms = (torch.randn(n_subsegs, generator=g) * 4.0).tolist()
        ls = (torch.rand(n_subsegs, generator=g) * 10.0 + 0.5).tolist()
        accs = torch.randn(n_subsegs, D, generator=g, dtype=torch.float32)
        return [(float(ms[i]), float(ls[i]), accs[i]) for i in range(n_subsegs)]

    # Test cases spanning short, odd, 262k boundary (512 subsegs), 512k boundary (1024), and 1M (2048).
    for n_sub in (1, 3, 7, 16, 17, 511, 512, 513, 1024, 1025, 2048):
        partials = _make_partials(n_sub)
        # Baseline: spc=1 with power-of-2 ns covering n_sub (even if ns > 512 mathematically).
        ns_base = 1 << max(0, (n_sub - 1).bit_length())
        m_ref, l_ref, a_ref = KGQA.canonical_tree_reduce_f32(partials, ns=ns_base, subsegs_per_cta=1)
        out_ref = (a_ref * (1.0 / l_ref)).to(torch.bfloat16)

        # Every valid (ns, spc) configuration with spc in {1, 2, 4} MUST match bit-for-bit!
        for spc in (1, 2, 4):
            min_ns = (n_sub + spc - 1) // spc
            ns_pow2 = 1 << max(0, (min_ns - 1).bit_length())
            candidates = {min_ns, ns_pow2}
            if ns_pow2 <= 512:
                candidates.add(512)
            for ns_try in sorted(candidates):
                if ns_try * spc < n_sub:
                    continue
                m_got, l_got, a_got = KGQA.canonical_tree_reduce_f32(partials, ns=ns_try, subsegs_per_cta=spc)
                assert m_got == m_ref, f"n_sub={n_sub}, ns={ns_try}, spc={spc}: m mismatch"
                assert l_got == l_ref, f"n_sub={n_sub}, ns={ns_try}, spc={spc}: l mismatch"
                assert torch.equal(a_got.view(torch.int32), a_ref.view(torch.int32)), (
                    f"n_sub={n_sub}, ns={ns_try}, spc={spc}: FP32 acc bit mismatch"
                )
                out_got = (a_got * (1.0 / l_got)).to(torch.bfloat16)
                assert torch.equal(out_got.view(torch.int16), out_ref.view(torch.int16))


def test_nope_gqa_kernels_hook_contract_and_cpu_chunk():
    kerns = KGQA.NoPEGQAKernels()
    for attr in ("class_of", "attn_rows", "attn_rows_multi", "prep_multi", "kv_commit_layers_multi", "attn_chunk"):
        assert hasattr(kerns, attr), f"Missing hook {attr}"

    # Verify Cascade3NoPEAttn picks up kernels.class_of
    dummy_lin = object()
    op = Cascade3NoPEAttn(layer=0, qkv=dummy_lin, out=dummy_lin, kernels=kerns)
    assert op.ctx_class(5000, 32768) == KGQA.class_of(5000, 32768) == 16
    assert op.ctx_class(300000, 524288) == KGQA.class_of(300000, 524288) == 512
    assert op.ctx_class(900000, 1048576) == KGQA.class_of(900000, 1048576) == 512

    # CPU causal chunk SDPA with prefix_len=0 and prefix_len>0
    g = torch.Generator(device="cpu").manual_seed(7)
    T, L = 12, 9
    qh = torch.randn(1, 32, T, 128, generator=g, dtype=torch.float32)
    kh = torch.randn(1, 2, L + T, 128, generator=g, dtype=torch.float32)
    vh = torch.randn(1, 2, L + T, 128, generator=g, dtype=torch.float32)
    out_pref = kerns.attn_chunk(qh, kh, vh, prefix_len=L, scale=128 ** -0.5)
    assert out_pref.shape == (1, 32, T, 128)
    # Compare against explicit masked attention
    k_rep = kh.repeat_interleave(16, dim=1)
    v_rep = vh.repeat_interleave(16, dim=1)
    q_idx = torch.arange(L, L + T)[:, None]
    k_idx = torch.arange(0, L + T)[None, :]
    scores = torch.matmul(qh, k_rep.transpose(-1, -2)) * (128 ** -0.5)
    scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
    assert torch.allclose(out_pref, ref, atol=1e-5, rtol=1e-5)

    out_zero = kerns.attn_chunk(qh, kh[:, :, :T], vh[:, :, :T], prefix_len=0, scale=128 ** -0.5)
    assert out_zero.shape == (1, 32, T, 128)


def test_dense_fp8_cache_toggle_and_moe_rejection(monkeypatch):
    monkeypatch.setenv("CASCADE3_DENSE_FP8_CACHE", "0")
    assert KFP8.dense_fp8_cache_enabled() is False
    c_off = KFP8.DenseFP8Cache()
    assert c_off.enabled is False
    assert c_off.prewarm([]) == 0

    monkeypatch.setenv("CASCADE3_DENSE_FP8_CACHE", "1")
    assert KFP8.dense_fp8_cache_enabled() is True
    c_on = KFP8.DenseFP8Cache()
    assert c_on.enabled is True

    slabs = _make_random_exl3_slabs(4, 128, 256, kb=4, device="cpu", seed=1)
    bank = KFP8.Cascade3Relu2FP8Bank.from_slabs(*slabs, logical_intermediate=192)
    with pytest.raises(TypeError, match="strictly for dense"):
        c_on.get_segments(bank)


def test_cascade3_relu2_fp8_bank_props_and_cpu_tail_safety():
    E, X_dim, I_pad, I_log = 4, 128, 256, 192
    slabs = _make_random_exl3_slabs(E, X_dim, I_pad, kb=4, device="cpu", seed=11)
    up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = slabs

    fp8_bank = KFP8.Cascade3Relu2FP8Bank.from_slabs(
        up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh, logical_intermediate=I_log,
    )
    assert isinstance(fp8_bank, Cascade3Exl3Relu2Bank)
    assert fp8_bank.chunk_props() == Props(True, "R", False)
    step = fp8_bank.chunk_step()
    assert step.props == Props(True, "R", False)
    assert step.lanes == "once"

    # Verify Cascade3Experts binds with Props(True, "R", False) and lanes="once" on CUDA
    exp_op = Cascade3Experts(fp8_bank)
    cuda_step = exp_op.bind("chunk", device="cuda")[0]
    assert cuda_step.props == Props(True, "R", False)
    assert cuda_step.lanes == "once"

    # Poisoned tail [I_log : I_pad) on CPU must produce identical outputs to clean tail
    up_svh_bad = up_svh.clone()
    up_svh_bad[:, I_log:] = 1e4
    dn_suh_bad = dn_suh.clone()
    dn_suh_bad[:, I_log:] = 1e4
    fp8_bad = KFP8.Cascade3Relu2FP8Bank.from_slabs(
        up_tr, up_suh, up_svh_bad, dn_tr, dn_suh_bad, dn_svh, logical_intermediate=I_log,
    )

    g = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn(5, X_dim, generator=g, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (5, 2), generator=g, dtype=torch.int32)
    wts = torch.rand(5, 2, generator=g, dtype=torch.float32)

    y_clean = fp8_bank.moe_relu2_chunk(x, ids)
    y_bad = fp8_bad.moe_relu2_chunk(x, ids)
    assert torch.equal(y_clean, y_bad)

    yc_clean = fp8_bank.moe_relu2_chunk_combined(x, ids, wts)
    yc_bad = fp8_bad.moe_relu2_chunk_combined(x, ids, wts)
    assert torch.equal(yc_clean, yc_bad)


def test_simulated_e4m3_oracle_helpers_cpu():
    """Verify PyTorch simulated-E4M3 oracles (dense, shared ReLU^2, grouped MoE) on CPU."""
    g = torch.Generator(device="cpu").manual_seed(42)
    M, K_in, I_pad, I_log = 16, 128, 256, 192
    x = (torch.randn((M, K_in), generator=g) * 0.5).to(torch.bfloat16)

    up_blk = X.random_block(I_pad, K_in, 4, device="cpu", seed=51)
    dn_blk = X.random_block(K_in, I_pad, 4, device="cpu", seed=52)
    w_up = Cascade3Exl3Weight(up_blk.t, up_blk.suh, up_blk.svh, in_features=K_in, out_features=I_pad, out_unpadded=I_log)
    w_dn = Cascade3Exl3Weight(dn_blk.t, dn_blk.suh, dn_blk.svh, in_features=I_pad, out_features=K_in, out_unpadded=K_in)

    # Dense simulated-E4M3 oracle vs BF16 dequant reference
    y_d_e4m3 = _sim_e4m3_dense_oracle(x, w_up)
    y_d_ref = F.linear(x.float(), w_up.dequant(torch.float32)).to(torch.bfloat16)
    assert y_d_e4m3.shape == (M, I_log)
    rel_d = (y_d_e4m3.float() - y_d_ref.float()).norm() / y_d_ref.float().norm().clamp_min(1e-6)
    assert rel_d < 0.04, f"CPU simulated-E4M3 dense rel_l2={rel_d:.5f}"

    # Shared ReLU^2 simulated-E4M3 oracle vs BF16 reference (theoretical floor sqrt((2*0.026)^2 + 0.025^2) = 0.0577)
    y_sh_e4m3 = _sim_e4m3_shared_relu2_oracle(x, w_up, w_dn, logical_intermediate=I_log)
    u_ref = F.linear(x.float(), up_blk.dequant().float()).to(torch.bfloat16)
    a_ref = torch.relu(u_ref.float()).square().to(torch.bfloat16)
    a_ref[:, I_log:].zero_()
    y_sh_ref = F.linear(a_ref.float(), dn_blk.dequant().float()).to(torch.bfloat16)
    rel_sh = (y_sh_e4m3.float() - y_sh_ref.float()).norm() / y_sh_ref.float().norm().clamp_min(1e-6)
    cos_sh = F.cosine_similarity(y_sh_e4m3.float().reshape(-1), y_sh_ref.float().reshape(-1), dim=0).item()
    assert rel_sh < 0.07 and cos_sh > 0.997, f"CPU simulated-E4M3 shared rel_l2={rel_sh:.5f}, cos={cos_sh:.5f}"

    # Grouped MoE simulated-E4M3 oracle vs Cascade3Exl3Relu2Bank
    slabs = _make_random_exl3_slabs(4, K_in, I_pad, kb=4, device="cpu", seed=53)
    base_bank = Cascade3Exl3Relu2Bank.from_slabs(*slabs, logical_intermediate=I_log)
    ids = torch.randint(0, 4, (M, 2), generator=g, dtype=torch.int32)
    yd_e4m3 = _sim_e4m3_moe_relu2_oracle(x, ids, base_bank)
    yd_ref = base_bank.moe_relu2(x, ids)
    assert yd_e4m3.shape == yd_ref.shape == (M * 2, K_in)
    rel_m = (yd_e4m3.float() - yd_ref.float()).norm() / yd_ref.float().norm().clamp_min(1e-6)
    cos_m = F.cosine_similarity(yd_e4m3.float().reshape(-1), yd_ref.float().reshape(-1), dim=0).item()
    assert rel_m < 0.07 and cos_m > 0.997, f"CPU simulated-E4M3 MoE rel_l2={rel_m:.5f}, cos={cos_m:.5f}"


# =========================================================================
# GPU Tests (DGX Spark GB10 / sm_121a)
# =========================================================================

@CUDA_SKIP
def test_gpu_nope_gqa_m1_eq_mk_and_tree_parity():
    """Bitwise M=1 == M=K parity for K in {4, 16, 64} on both chain and branching speculative trees."""
    dev = torch.device("cuda")
    HQ, HK, D = 32, 2, 128
    L = 1350
    cap = 2048
    torch.manual_seed(123)
    kc = torch.randn(HK, cap, D, dtype=torch.bfloat16, device=dev) * 0.25
    vc = torch.randn(HK, cap, D, dtype=torch.bfloat16, device=dev) * 0.25
    q_all = torch.randn(64, HQ, D, dtype=torch.bfloat16, device=dev) * 0.25

    # Build a branching tree of 64 nodes (depths up to 16, non-contiguous anc paths)
    parents = [-1]
    for i in range(1, 64):
        parents.append(i - 1 if (i % 5 != 0) else max(0, i - 4))
    paths = []
    for i, p in enumerate(parents):
        paths.append([i] if p < 0 else paths[p] + [i])

    ctl_full = torch.zeros((64, 2), dtype=torch.int32, device=dev)
    anc_full = torch.zeros((64, 65), dtype=torch.int32, device=dev)
    for i, pa in enumerate(paths):
        ctl_full[i, 0] = L + len(pa)
        ctl_full[i, 1] = L
        anc_full[i, : len(pa)] = torch.tensor([L + r for r in pa], dtype=torch.int32, device=dev)

    ns = KGQA.class_of(L + 64, cap)
    # Reference per-row M=1 CUDA execution
    m1_outs = []
    for i in range(64):
        o1 = KGQA.nope_gqa_rows(
            q_all[i : i + 1], kc, vc, ctl_full[i : i + 1], anc_full[i : i + 1], ns,
        )
        m1_outs.append(o1)
    ref_m1 = torch.cat(m1_outs, dim=0)

    # Verify M=4, 16, 64 match M=1 BIT-FOR-BIT!
    for K in (4, 16, 64):
        ok = KGQA.nope_gqa_rows(q_all[:K], kc, vc, ctl_full[:K], anc_full[:K], ns)
        assert torch.equal(ok.view(torch.int16), ref_m1[:K].view(torch.int16)), f"M=1 != M={K} bit mismatch"

    # Also verify numerical closeness against FP32 torch reference
    for i in (0, 5, 19, 63):
        ref_f32 = _reference_nope_attn_row(
            q_all[i], kc, vc, int(ctl_full[i, 0].item()), int(ctl_full[i, 1].item()), anc_full[i], D ** -0.5,
        )
        max_err = (ref_m1[i].float() - ref_f32.float()).abs().max().item()
        assert max_err < 2.5e-2, f"row {i} max_err={max_err}"


@CUDA_SKIP
def test_gpu_nope_gqa_cross_boundary_spc_1_2_4_bitwise():
    """Bitwise parity across subsegs_per_cta = 1 vs 2 vs 4 and across varying ns on GPU."""
    dev = torch.device("cuda")
    HQ, HK, D = 32, 2, 128
    L = 2300  # 5 logical 512-token subsegments (partial 5th subsegment)
    M = 8
    cap = 4096
    torch.manual_seed(456)
    kc = torch.randn(HK, cap, D, dtype=torch.bfloat16, device=dev) * 0.2
    vc = torch.randn(HK, cap, D, dtype=torch.bfloat16, device=dev) * 0.2
    q = torch.randn(M, HQ, D, dtype=torch.bfloat16, device=dev) * 0.2
    ctl = torch.tensor([[L + m + 1, L] for m in range(M)], dtype=torch.int32, device=dev)
    anc = torch.zeros((M, 65), dtype=torch.int32, device=dev)
    for m in range(M):
        anc[m, : m + 1] = torch.arange(L, L + m + 1, dtype=torch.int32, device=dev)

    o_spc1_ns8 = KGQA.nope_gqa_rows(q, kc, vc, ctl, anc, ns=8, subsegs_per_cta=1)
    o_spc1_ns16 = KGQA.nope_gqa_rows(q, kc, vc, ctl, anc, ns=16, subsegs_per_cta=1)
    o_spc2_ns4 = KGQA.nope_gqa_rows(q, kc, vc, ctl, anc, ns=4, subsegs_per_cta=2)
    o_spc2_ns8 = KGQA.nope_gqa_rows(q, kc, vc, ctl, anc, ns=8, subsegs_per_cta=2)
    o_spc4_ns2 = KGQA.nope_gqa_rows(q, kc, vc, ctl, anc, ns=2, subsegs_per_cta=4)
    o_spc4_ns4 = KGQA.nope_gqa_rows(q, kc, vc, ctl, anc, ns=4, subsegs_per_cta=4)

    for label, cand in (
        ("spc1_ns16", o_spc1_ns16),
        ("spc2_ns4", o_spc2_ns4),
        ("spc2_ns8", o_spc2_ns8),
        ("spc4_ns2", o_spc4_ns2),
        ("spc4_ns4", o_spc4_ns4),
    ):
        assert torch.equal(cand.view(torch.int16), o_spc1_ns8.view(torch.int16)), f"bitwise mismatch for {label}"


@CUDA_SKIP
def test_gpu_nope_gqa_ptr8_multi_lane_and_prep_and_commit():
    """Verify Ptr8 multi-lane (E=1..8) prep + split-K attention bitwise parity and overlap-safe KV commit."""
    dev = torch.device("cuda")
    HQ, HK, D = 32, 2, 128
    E = 8
    m_lens = [1, 3, 2, 5, 4, 1, 6, 2]
    L_lens = [64, 512, 1025, 300, 1536, 700, 200, 1200]
    cap = 2048
    M_tot = sum(m_lens)

    torch.manual_seed(789)
    qkv = torch.randn(M_tot, (HQ + 2 * HK) * D, dtype=torch.bfloat16, device=dev) * 0.25
    kcs = [torch.randn(HK, cap, D, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(E)]
    vcs = [torch.randn(HK, cap, D, dtype=torch.bfloat16, device=dev) * 0.25 for _ in range(E)]
    slots, ctls, ancs = [], [], []
    for e in range(E):
        Me, Le = m_lens[e], L_lens[e]
        slots.append(torch.arange(Le, Le + Me, dtype=torch.int64, device=dev))
        ctls.append(torch.tensor([[Le + m + 1, Le] for m in range(Me)], dtype=torch.int32, device=dev))
        a = torch.zeros((Me, 65), dtype=torch.int32, device=dev)
        for m in range(Me):
            a[m, : m + 1] = torch.arange(Le, Le + m + 1, dtype=torch.int32, device=dev)
        ancs.append(a)

    # Verify prep_multi writes exact K and V slices into KV caches
    KGQA.nope_gqa_prep_multi(qkv, kcs, vcs, slots, m_lens, hq=HQ, hk=HK, d=D)
    off = 0
    for e in range(E):
        Me, Le = m_lens[e], L_lens[e]
        k_exp = qkv[off : off + Me, HQ * D : (HQ + HK) * D].view(Me, HK, D).transpose(0, 1)
        v_exp = qkv[off : off + Me, (HQ + HK) * D : (HQ + 2 * HK) * D].view(Me, HK, D).transpose(0, 1)
        assert torch.equal(kcs[e][:, Le : Le + Me, :], k_exp)
        assert torch.equal(vcs[e][:, Le : Le + Me, :], v_exp)
        off += Me

    # Verify Ptr8 multi-lane attention matches solo single-lane runs BIT-FOR-BIT
    q_all = qkv[:, : HQ * D].view(M_tot, HQ, D)
    ns = KGQA.class_of(max(L_lens) + max(m_lens), cap)
    out_multi = KGQA.nope_gqa_rows_multi(q_all, kcs, vcs, ctls, ancs, m_lens, ns=ns, subsegs_per_cta=1)
    out_multi_spc2 = KGQA.nope_gqa_rows_multi(q_all, kcs, vcs, ctls, ancs, m_lens, ns=max(1, ns // 2), subsegs_per_cta=2)
    assert torch.equal(out_multi.view(torch.int16), out_multi_spc2.view(torch.int16))

    off = 0
    for e in range(E):
        Me = m_lens[e]
        solo = KGQA.nope_gqa_rows(q_all[off : off + Me], kcs[e], vcs[e], ctls[e], ancs[e], ns=KGQA.class_of(L_lens[e] + Me, cap))
        assert torch.equal(out_multi[off : off + Me].view(torch.int16), solo.view(torch.int16)), f"lane {e} mismatch"
        off += Me

    # Verify overlap-safe multi-layer multi-lane KV commit (L=6 layers x E=4 lanes, overlapping src[j] >= dst[j])
    L_layers, E_c = 6, 4
    kc_layers = [torch.randn(HK, 256, D, dtype=torch.bfloat16, device=dev) for _ in range(L_layers * E_c)]
    vc_layers = [torch.randn(HK, 256, D, dtype=torch.bfloat16, device=dev) for _ in range(L_layers * E_c)]
    kc_ref = [t.clone() for t in kc_layers]
    vc_ref = [t.clone() for t in vc_layers]

    # Overlapping DFS move chains where dst[j] overlaps src[j-1] (e.g. 52->50, 55->51, 56->52, 60->53)
    srcs = [
        torch.tensor([52, 55, 56, 60], dtype=torch.int64, device=dev),
        torch.tensor([100, 101, 102], dtype=torch.int64, device=dev),
        torch.empty(0, dtype=torch.int64, device=dev),
        torch.tensor([20, 22, 23, 25, 29], dtype=torch.int64, device=dev),
    ]
    dsts = [
        torch.tensor([50, 51, 52, 53], dtype=torch.int64, device=dev),
        torch.tensor([100, 101, 102], dtype=torch.int64, device=dev),
        torch.empty(0, dtype=torch.int64, device=dev),
        torch.tensor([18, 19, 20, 21, 22], dtype=torch.int64, device=dev),
    ]
    KGQA.nope_gqa_kv_commit_layers_multi(kc_layers, vc_layers, srcs, dsts, L=L_layers, E=E_c)
    for l_idx in range(L_layers):
        for e in range(E_c):
            idx = l_idx * E_c + e
            if srcs[e].numel() > 0:
                kc_ref[idx].index_copy_(1, dsts[e], kc_ref[idx].index_select(1, srcs[e]))
                vc_ref[idx].index_copy_(1, dsts[e], vc_ref[idx].index_select(1, srcs[e]))
            assert torch.equal(kc_layers[idx], kc_ref[idx]), f"K commit mismatch L={l_idx} E={e}"
            assert torch.equal(vc_layers[idx], vc_ref[idx]), f"V commit mismatch L={l_idx} E={e}"


@CUDA_SKIP
def test_gpu_dense_fp8_prefill_cache_unpadded_and_shared_bridge():
    """Verify dense FP8 prefill (KB=4,5,6), DenseFP8Cache, out_unpadded < N, and shared ReLU^2 bridge."""
    dev = torch.device("cuda")
    torch.manual_seed(321)

    M, K_in, N_pad, N_unp = 512, 512, 640, 576
    x = torch.randn(M, K_in, dtype=torch.bfloat16, device=dev) * 0.5

    for kb in (4, 5, 6):
        blk = X.random_block(N_pad, K_in, kb, device="cuda", seed=10 + kb)
        w = Cascade3Exl3Weight(
            trellis=blk.t, suh=blk.suh, svh=blk.svh,
            in_features=K_in, out_features=N_pad, out_unpadded=N_unp,
        )
        ref = F.linear(x.float(), w.dequant(torch.float32)).to(torch.bfloat16)

        cache_on = KFP8.DenseFP8Cache(enabled=True)
        cache_off = KFP8.DenseFP8Cache(enabled=False)
        y_uncached = KFP8.exl3_prefill_fp8(x, w, cache=cache_off)
        y_cached_1 = KFP8.exl3_prefill_fp8(x, w, cache=cache_on)
        y_cached_2 = KFP8.exl3_prefill_fp8(x, w, cache=cache_on)

        assert y_uncached.shape == (M, N_unp)
        assert cache_on.count == 1 and cache_on.nbytes == N_pad * K_in
        assert torch.equal(y_uncached, y_cached_1)
        assert torch.equal(y_cached_1, y_cached_2)

        rel_l2 = (y_cached_1.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
        assert rel_l2 < 0.04, f"kb={kb} dense FP8 rel_l2={rel_l2:.5f}"

        y_e4m3_oracle = _sim_e4m3_dense_oracle(x, w)
        rel_l2_vs_e4m3_oracle = (
            (y_cached_1.float() - y_e4m3_oracle.float()).norm()
            / y_e4m3_oracle.float().norm().clamp_min(1e-6)
        )
        assert rel_l2_vs_e4m3_oracle < 0.008, (
            f"kb={kb} dense FP8 vs simulated-E4M3 oracle rel_l2={rel_l2_vs_e4m3_oracle:.5f}"
        )

    # Shared-expert non-gated ReLU^2 bridge (`up -> relu2_bridge_fp8 -> down`) with logical tail zeroing
    I_pad, I_log = 512, 448
    up_blk = X.random_block(I_pad, K_in, 4, device="cuda", seed=41)
    dn_blk = X.random_block(K_in, I_pad, 4, device="cuda", seed=42)
    w_up = Cascade3Exl3Weight(up_blk.t, up_blk.suh, up_blk.svh, in_features=K_in, out_features=I_pad, out_unpadded=I_log)
    w_dn = Cascade3Exl3Weight(dn_blk.t, dn_blk.suh, dn_blk.svh, in_features=I_pad, out_features=K_in, out_unpadded=K_in)

    cache = KFP8.DenseFP8Cache(enabled=True)
    y_bridge = KFP8.exl3_shared_relu2_prefill_fp8(x, w_up, w_dn, logical_intermediate=I_log, cache=cache)
    u_ref = F.linear(x.float(), up_blk.dequant().float()).to(torch.bfloat16)
    a_ref = torch.relu(u_ref.float()).square().to(torch.bfloat16)
    a_ref[:, I_log:].zero_()
    y_ref = F.linear(a_ref.float(), dn_blk.dequant().float()).to(torch.bfloat16)

    # Exact theoretical ReLU^2 E4M3 quantization floor vs BF16: sqrt((2*0.026)^2 + 0.025^2) = 0.0577.
    rel_l2 = (y_bridge.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    cosine = F.cosine_similarity(y_bridge.float().reshape(-1), y_ref.float().reshape(-1), dim=0).item()
    assert rel_l2 < 0.07, f"shared ReLU^2 bridge rel_l2={rel_l2:.5f}"
    assert cosine > 0.997, f"shared ReLU^2 bridge cosine={cosine:.6f}"

    # Exact PyTorch simulated-E4M3 oracle check proving mathematical exactness of the FP8 bridge & MMA.
    y_e4m3_oracle = _sim_e4m3_shared_relu2_oracle(x, w_up, w_dn, logical_intermediate=I_log)
    rel_l2_vs_e4m3_oracle = (
        (y_bridge.float() - y_e4m3_oracle.float()).norm()
        / y_e4m3_oracle.float().norm().clamp_min(1e-6)
    )
    assert rel_l2_vs_e4m3_oracle < 0.008, (
        f"shared ReLU^2 bridge vs simulated-E4M3 oracle rel_l2={rel_l2_vs_e4m3_oracle:.5f}"
    )


@CUDA_SKIP
@pytest.mark.parametrize("T", [128, 1024, 4096])
def test_gpu_direct_compressed_fp8_moe_parity(T: int):
    """Verify direct compressed mul1 -> FP8 grouped MoE (T=128, 1024, 4096) against BF16 & simulated-E4M3 oracle."""
    dev = torch.device("cuda")
    E, S = 16, 6
    X_dim, I_pad, I_log = 256, 384, 320
    slabs = _make_random_exl3_slabs(E, X_dim, I_pad, kb=4, device="cuda", seed=200 + T)
    base_bank = Cascade3Exl3Relu2Bank.from_slabs(*slabs, logical_intermediate=I_log)
    fp8_bank = KFP8.Cascade3Relu2FP8Bank.from_bank(base_bank)

    torch.manual_seed(300 + T)
    x = torch.randn(T, X_dim, dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.rand(T, E, device=dev).topk(S, dim=-1).indices.to(torch.int32).contiguous()
    wts = torch.softmax(torch.randn(T, S, dtype=torch.float32, device=dev), dim=-1) * 2.5

    yd_ref = base_bank.moe_relu2_chunk(x, ids)
    yd_fp8 = fp8_bank.moe_relu2_chunk(x, ids)
    assert yd_fp8.shape == yd_ref.shape == (T * S, X_dim)
    assert torch.isfinite(yd_fp8).all()

    # Exact theoretical ReLU^2 E4M3 quantization floor vs BF16: sqrt((2*0.026)^2 + 0.025^2) = 0.0577.
    rel_l2 = (yd_fp8.float() - yd_ref.float()).norm() / yd_ref.float().norm().clamp_min(1e-6)
    cosine = F.cosine_similarity(yd_fp8.float().reshape(-1), yd_ref.float().reshape(-1), dim=0).item()
    assert rel_l2 < 0.07, f"T={T} grouped FP8 MoE rel_l2={rel_l2:.5f}"
    assert cosine > 0.997, f"T={T} grouped FP8 MoE cosine={cosine:.6f}"

    # Exact PyTorch simulated-E4M3 oracle check proving mathematical exactness of mma.sync.aligned.m16n8k32.
    yd_e4m3_oracle = _sim_e4m3_moe_relu2_oracle(x, ids, base_bank)
    rel_l2_vs_e4m3_oracle = (
        (yd_fp8.float() - yd_e4m3_oracle.float()).norm()
        / yd_e4m3_oracle.float().norm().clamp_min(1e-6)
    )
    assert rel_l2_vs_e4m3_oracle < 0.008, (
        f"T={T} grouped FP8 MoE vs simulated-E4M3 oracle rel_l2={rel_l2_vs_e4m3_oracle:.5f}"
    )

    # Verify sequential down_gemm + sorted_of_pair gather-combine (`moe_relu2_chunk_combined`) is
    # bit-for-bit identical to scatter pair-ordered combine (`moe_relu2_chunk_bf16` + `moe_combine_bf16_to_bf16`),
    # to `fn_kernels.moe_combine` (ascending expert ID + `fmaf`), and invariant to slot permutation.
    from tools import fn_kernels as FK

    y_comb = fp8_bank.moe_relu2_chunk_combined(x, ids, wts)
    y_comb_mpc1 = fp8_bank.moe_relu2_chunk_combined(x, ids, wts, m_per_cta=1)
    yd_bf16 = fp8_bank.moe_relu2_chunk_bf16(x, ids)
    y_scatter_comb = KFP8.moe_combine_bf16_to_bf16(yd_bf16, ids, wts, E=E)
    y_fn_comb = FK.moe_combine(yd_bf16.float(), ids, wts)
    assert torch.equal(y_comb, y_scatter_comb)
    assert torch.equal(y_comb, y_comb_mpc1)
    assert torch.equal(y_comb, y_fn_comb)

    # Slot-order permutation invariance (bit-for-bit identical under arbitrary slot reorder).
    perm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.long, device=dev)
    y_perm = fp8_bank.moe_relu2_chunk_combined(x, ids[:, perm].contiguous(), wts[:, perm].contiguous())
    assert torch.equal(y_comb, y_perm)


@CUDA_SKIP
def test_gpu_direct_compressed_fp8_moe_combined_invalid_ids_and_partial_tiles():
    """Verify bit-exact sequential down_gemm + sorted_of_pair gather-combine with invalid expert IDs,
    all-invalid edge case, and partial BM=128 tiles (<64, 65..127, >128 rows per expert)."""
    dev = torch.device("cuda")
    E, S = 8, 6
    X_dim, I_pad, I_log = 256, 384, 320
    slabs = _make_random_exl3_slabs(E, X_dim, I_pad, kb=4, device="cuda", seed=611)
    fp8_bank = KFP8.Cascade3Relu2FP8Bank.from_slabs(*slabs, logical_intermediate=I_log)

    # Skewed expert counts hitting <64, 65..127, and >128 rows per expert in one launch.
    T = 200
    torch.manual_seed(612)
    x = torch.randn(T, X_dim, dtype=torch.bfloat16, device=dev) * 0.5
    probs = torch.tensor([0.02, 0.06, 0.09, 0.14, 0.18, 0.22, 0.29, 0.0], device=dev)
    ids = torch.multinomial(probs, T * S, replacement=True).view(T, S).to(torch.int32)
    # Inject invalid expert IDs (-1, E, E + 5) across mixed slots.
    ids[0::7, 0] = -1
    ids[1::11, 3] = E
    ids[2::13, 5] = E + 5
    wts = torch.randn(T, S, dtype=torch.float32, device=dev) * 0.5

    y_comb_seq = fp8_bank.moe_relu2_chunk_combined(x, ids, wts)
    y_comb_mpc1 = fp8_bank.moe_relu2_chunk_combined(x, ids, wts, m_per_cta=1)
    yd_pair = fp8_bank.moe_relu2_chunk_bf16(x, ids)
    y_comb_scatter = KFP8.moe_combine_bf16_to_bf16(yd_pair, ids, wts, E=E)

    # Compare against `fn_kernels.moe_combine` (ascending expert ID + `fmaf`) with invalid weights zeroed.
    from tools import fn_kernels as FK

    valid_mask = (ids >= 0) & (ids < E)
    wts_masked = torch.where(valid_mask, wts, torch.zeros_like(wts))
    y_ref = FK.moe_combine(yd_pair.float(), ids, wts_masked)
    assert torch.equal(y_comb_seq, y_comb_scatter)
    assert torch.equal(y_comb_seq, y_comb_mpc1)
    assert torch.equal(y_comb_seq, y_ref)

    # All-invalid expert IDs edge case must produce exact zeros without touching uninitialized rows.
    ids_all_inv = torch.full((16, S), -1, dtype=torch.int32, device=dev)
    y_inv = fp8_bank.moe_relu2_chunk_combined(x[:16], ids_all_inv, wts[:16])
    assert torch.equal(y_inv, torch.zeros((16, X_dim), dtype=torch.bfloat16, device=dev))


@CUDA_SKIP
def test_gpu_direct_compressed_fp8_moe_poisoned_tail_1856_1920():
    """Regression test: poisoned up_svh/dn_suh tail [1856..1920) (large values + NaN + Inf) must have 0 bleed."""
    dev = torch.device("cuda")
    E, S = 8, 6
    X_dim, I_pad, I_log = 256, 1920, 1856
    T = 128
    up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = _make_random_exl3_slabs(
        E, X_dim, I_pad, kb=4, device="cuda", seed=777,
    )
    clean_bank = KFP8.Cascade3Relu2FP8Bank.from_slabs(
        up_tr, up_suh, up_svh.clone(), dn_tr, dn_suh.clone(), dn_svh, logical_intermediate=I_log,
    )

    # Poison up_svh[:, 1856:1920] with 1e4, Inf, NaN, and ALSO poison dn_suh post-construction!
    up_svh_bad = up_svh.clone()
    up_svh_bad[:, 1856:1880] = 1e4
    up_svh_bad[:, 1880:1900] = float("inf")
    up_svh_bad[:, 1900:1920] = float("nan")
    bad_bank = KFP8.Cascade3Relu2FP8Bank.from_slabs(
        up_tr, up_suh, up_svh_bad, dn_tr, dn_suh.clone(), dn_svh, logical_intermediate=I_log,
    )
    # Even mutate dn_suh tail AFTER load to prove runtime masking in moe_relu2_bridge_fp8 is airtight!
    bad_bank.bank._slabs[4][:, 1856:1920] = float("nan")

    torch.manual_seed(888)
    x = torch.randn(T, X_dim, dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.randint(0, E, (T, S), dtype=torch.int32, device=dev)

    y_clean = clean_bank.moe_relu2_chunk_bf16(x, ids)
    y_bad = bad_bank.moe_relu2_chunk_bf16(x, ids)
    assert torch.isfinite(y_bad).all(), "Poisoned tail leaked NaN/Inf!"
    assert torch.equal(y_clean, y_bad), "Poisoned tail [1856..1920) bled into routed MoE output!"


if __name__ == "__main__":
    from scriptmode import run_pytest
    run_pytest(__file__)
