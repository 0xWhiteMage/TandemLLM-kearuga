"""Unit and CUDA parity tests for Cascade-3 SM121a decode/prefill kernels.

Covers:
  - Pure-Python/CPU checks (run on any host without CUDA):
      * Lazy module imports and `engine.native_build` source discovery/binding consistency
      * `CASCADE3_TILE_TABLE` coverage and strict `(S, wk)` constancy across `M=1..64`
      * `EXL3Rows128Group` / `Cascade3Exl3Weight` adapter helpers
      * `Mamba2SM121Kernels` hook contract compatibility with `MixMamba2` and `NormGated`
  - CUDA tests (executed on DGX Spark GB10 / sm_121a):
      * `exl3_rows128`: BF16 predicated `v_cut=10304` (and odd `v_cut`), FP32 `lm_head`,
        strict `M=1 == M=K` (`K=4,8,16,32,64`) bitwise equality, fused `relu2_rot_in`
        (exact + poisoned padded tail), and `sweep_tiles`
      * `mamba2_conv_dyn_multi` + `mamba2_ssm_walk_multi` + `mamba2_commit_indexed` +
        `mamba2_commit_layers_multi` (`L=23, E=1..8`) bitwise parity vs `MixMamba2` reference
        on chains and branching trees
      * `mamba2_chunk_ssd` + `mamba2_chunk_ssd_fused` parity vs step-by-step recurrence on
        `T=135` (partial tail), `T=1024`, and `T=4096`
      * `mamba2_gated_rmsnorm` parity vs `NormGated` reference (strided `z`, `M=1..64` invariant)
"""

from __future__ import annotations

import inspect
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine import native_build as nb  # noqa: E402
from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.mix_mamba2 import (  # noqa: E402
    MixMamba2,
    _compute_dt,
    _conv_rows_ref,
    _m2_ctl,
    _M2Src,
    _ssm_rows_ref,
    ssd_chunked,
)
from engine.methods.ops.norm_gated import NormGated, gated_reference  # noqa: E402
from engine.models.cascade3.exl3_format import MUL1, Cascade3Exl3Weight  # noqa: E402
from tools import exl3_linear as X  # noqa: E402
from tools import k_exl3_rows128 as R128  # noqa: E402
from tools import k_mamba2_sm121 as M2K  # noqa: E402

NEED_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_random_exl3_group(
    N: int,
    K: int,
    kb: int,
    *,
    device: str = "cpu",
    sizes: list[int] | None = None,
    out_unpadded: int = 0,
    out_fp32: bool = False,
    seed: int = 123,
) -> R128.EXL3Rows128Group:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tw = X.tile_width(kb)
    trellis = torch.randint(-32768, 32768, (K // 16, N // 16, tw), generator=g, dtype=torch.int16)
    G = 1 if sizes is None else len(sizes)
    signs_u = (torch.randint(0, 2, (G, K), generator=g) * 2 - 1).to(torch.float16)
    signs_v = ((torch.randint(0, 2, (N,), generator=g) * 2 - 1).float() * 0.25).to(torch.float16)
    return R128.EXL3Rows128Group(
        trellis.to(device),
        signs_u.to(device),
        signs_v.to(device),
        sizes=sizes,
        out_unpadded=out_unpadded,
        out_fp32=out_fp32,
    )


def _make_tree_window(parents: list[int]):
    M = len(parents)
    paths = []
    for i in range(M):
        p = []
        cur = i
        while cur >= 0:
            p.append(cur)
            cur = parents[cur]
        p.reverse()
        paths.append(p)
    is_chain = all(parents[i] == i - 1 for i in range(M))
    return SimpleNamespace(M=M, parents=parents, paths=paths, chain=is_chain)


def _step_by_step_ssm_ref(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    S0: torch.Tensor,
    d_skip: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sequential step-by-step Mamba-2 recurrence reference."""
    T, H, D = x.shape
    G, N = B.shape[1], B.shape[2]
    rep = H // G
    S = S0.float().clone()
    ys = []
    for t in range(T):
        S_g = S.view(G, rep, D, N)
        dA = torch.exp(dt[t].float() * A.float()).view(G, rep, 1, 1)
        dx = (dt[t].float()[:, None] * x[t].float()).view(G, rep, D, 1)
        S = (S_g * dA + dx * B[t].float().view(G, 1, 1, N)).view(H, D, N)
        y_t = (S.view(G, rep, D, N) * C[t].float().view(G, 1, 1, N)).sum(dim=-1).view(H, D)
        if d_skip is not None:
            y_t = y_t + d_skip.float()[:, None] * x[t].float()
        ys.append(y_t)
    return (torch.stack(ys, dim=0) if ys else x.new_empty((0, H, D), dtype=torch.float32)), S


# ---------------------------------------------------------------------------
# Pure-Python / CPU Tests
# ---------------------------------------------------------------------------
def test_native_sources_and_binding_consistency():
    """Verify native_build loads all .cpp/.cu sources and every binding matches 1-to-1."""
    r128_files = [os.path.basename(p) for p in nb.sources(R128.__file__)]
    assert r128_files == ["rows128.cpp", "rows128.cu"]
    r128_cpp = nb.source(R128.__file__, "rows128.cpp")
    r128_cu = nb.source(R128.__file__, "rows128.cu")
    assert len(nb.tag(r128_cpp, r128_cu)) == 10
    assert "EXL3_R128_ST" in r128_cu and "EXL3_R128_PDL" in r128_cu
    for fn in ("exl3_r128_rot_in", "exl3_relu2_rot_in", "exl3_r128_gemm"):
        assert f"void {fn}(" in r128_cpp
        assert f"void {fn}(" in r128_cu

    m2_files = [os.path.basename(p) for p in nb.sources(M2K.__file__)]
    assert m2_files == ["mamba2.cpp", "mamba2.cu"]
    m2_cpp = nb.source(M2K.__file__, "mamba2.cpp")
    m2_cu = nb.source(M2K.__file__, "mamba2.cu")
    assert len(nb.tag(m2_cpp, m2_cu)) == 10
    assert "static_assert(sizeof(M2Layers32) <= 16384" in m2_cu

    expected_m2_fns = (
        "mamba2_conv_dyn_multi_cuda",
        "mamba2_ssm_walk_multi_cuda",
        "mamba2_commit_indexed_cuda",
        "mamba2_commit_layers_multi_cuda",
        "mamba2_chunk_conv_dyn_cuda",
        "mamba2_chunk_conv_dyn_bf16_cuda",
        "mamba2_ssd_prep_cuda",
        "mamba2_ssd_prep_bf16_cuda",
        "mamba2_ssd_pack_bc_cuda",
        "mamba2_ssd_pack_bc_bf16_cuda",
        "mamba2_ssd_mask_cb_cuda",
        "mamba2_ssd_mask_cb_bf16_cuda",
        "mamba2_ssd_state_scan_cuda",
        "mamba2_ssd_state_scan_bf16_cuda",
        "mamba2_ssd_epilogue_f32_cuda",
        "mamba2_ssd_epilogue_skip_bf16_cuda",
        "mamba2_ssd_epilogue_bf16_to_f32_cuda",
        "mamba2_ssd_epilogue_bf16_skip_bf16_cuda",
        "mamba2_gated_rmsnorm_cuda",
    )
    for fn in expected_m2_fns:
        assert f"void {fn}(" in m2_cpp, f"missing declaration {fn} in mamba2.cpp"
        assert f"void {fn}(" in m2_cu, f"missing definition {fn} in mamba2.cu"

    # Verify cpp declarations match functions=[...] in Python loader source.
    m2_py = open(M2K.__file__, encoding="utf-8").read()
    for fn in expected_m2_fns:
        assert f'"{fn}"' in m2_py
    r128_py = open(R128.__file__, encoding="utf-8").read()
    for fn in ("exl3_r128_rot_in", "exl3_relu2_rot_in", "exl3_r128_gemm"):
        assert f'"{fn}"' in r128_py


def test_cascade3_tile_table_coverage_and_invariance():
    """Verify CASCADE3_TILE_TABLE covers all Cascade-3 shapes and fixes (S, wk) across M=1..64."""
    ns = (256, 2688, 3712, 4096, 4608, 10368, 131072)
    ks = (2688, 3712, 4096)
    kbs = (4, 5, 6)
    for n in ns:
        for k in ks:
            for kb in kbs:
                assert (n, k, kb) in R128.CASCADE3_TILE_TABLE
                entry = R128.cascade3_tile(n, k, kb)
                assert len(entry) == 5
                S, wk, cfg16, cfg32, cfg64 = entry
                assert S in (1, 2, 4)
                assert wk in (4, 8)
                assert all(c in (0, 1, 2, 3, 4) for c in (cfg16, cfg32, cfg64))
                # Crucial: (S, wk) MUST be invariant across ALL M=1..64!
                swks = {R128._resolve_tile(entry, m)[:2] for m in range(1, 65)}
                assert swks == {(S, wk)}, f"(S, wk) drifted across M=1..64 for {(n, k, kb)}: {swks}"

    # Verify 3-tuple, 4-tuple, and 5-tuple overrides.
    assert R128._resolve_tile((2, 8, 1), 1) == (2, 8, 1)
    assert R128._resolve_tile((2, 8, 1), 64) == (2, 8, 1)
    assert R128._resolve_tile((1, 4, 0, 2), 16) == (1, 4, 0)
    assert R128._resolve_tile((1, 4, 0, 2), 17) == (1, 4, 2)
    assert R128._resolve_tile((1, 8, 4, 1, 2), 16) == (1, 8, 4)
    assert R128._resolve_tile((1, 8, 4, 1, 2), 32) == (1, 8, 1)
    assert R128._resolve_tile((1, 8, 4, 1, 2), 64) == (1, 8, 2)


def test_exl3_rows128_group_and_cascade3_weight_interop():
    """Verify EXL3Rows128Group and Cascade3Exl3Weight adapter helpers on CPU."""
    w1 = _make_random_exl3_group(256, 128, 4, out_unpadded=240, seed=1)
    assert w1.shape == (240, 128)
    assert w1.N == 256 and w1.K == 128 and w1.out_unpadded == 240
    assert R128._bounds3(w1) == (1 << 30, 1 << 30, 1 << 30)
    dq = w1.dequant()
    assert dq.shape == (240, 128) and dq.dtype == torch.bfloat16

    # 3-way fused QKV-style group
    wq = _make_random_exl3_group(256, 128, 4, seed=2)
    wk = _make_random_exl3_group(128, 128, 4, seed=3)
    wv = _make_random_exl3_group(128, 128, 4, seed=4)
    grp = R128.EXL3Rows128Group.from_blocks([wq, wk, wv], ["q", "k", "v"])
    assert grp.N == 512 and grp.sizes == [256, 128, 128]
    assert R128._bounds3(grp) == (2, 3, 1 << 30)

    # Cascade3Exl3Weight interop (trellis attribute, sizes, out_unpadded)
    cw = Cascade3Exl3Weight(
        trellis=w1.t.clone(),
        suh=w1.suh.clone(),
        svh=w1.svh.clone(),
        mul1=MUL1,
        in_features=128,
        out_features=256,
        out_unpadded=240,
    )
    assert R128._trellis(cw).shape == w1.t.shape
    assert R128._tile_n(cw) == 256
    assert R128._bounds3(cw) == (1 << 30, 1 << 30, 1 << 30)

    cw_q = Cascade3Exl3Weight(trellis=wq.t, suh=wq.suh, svh=wq.svh)
    cw_k = Cascade3Exl3Weight(trellis=wk.t, suh=wk.suh, svh=wk.svh)
    cw_v = Cascade3Exl3Weight(trellis=wv.t, suh=wv.suh, svh=wv.svh)
    cw_qkv = Cascade3Exl3Weight.group([cw_q, cw_k, cw_v], ["q", "k", "v"])
    assert R128._bounds3(cw_qkv) == (2, 3, 1 << 30)


def test_mamba2_sm121_kernels_hook_contract_with_mix_mamba2_cpu():
    """Verify Mamba2SM121Kernels satisfies MixMamba2's exact kernels= hook contract on CPU."""
    kern = M2K.Mamba2SM121Kernels(n_groups=2)
    assert kern.bf16_bmm is True
    assert M2K.Mamba2SM121Kernels(n_groups=2, bf16_bmm=False).bf16_bmm is False
    for attr in (
        "gated_norm",
        "gated_norm_chunk",
        "verify_multi",
        "rows_step",
        "commit_step",
        "commit_layers_multi",
        "chunk_ssd",
    ):
        assert callable(getattr(kern, attr)), f"missing callable hook {attr}"

    # Verify parameter signatures match MixMamba2 call sites.
    assert list(inspect.signature(kern.gated_norm).parameters)[:5] == ["o", "z", "w", "eps", "sigmoid"]
    assert list(inspect.signature(kern.chunk_ssd).parameters) == ["x", "dt", "A", "B", "C", "S0", "chunk_size"]
    assert list(inspect.signature(kern.commit_layers_multi).parameters) == ["ops", "entries"]

    # End-to-end MixMamba2 CPU parity with kernels=Mamba2SM121Kernels vs kernels=None.
    g = torch.Generator().manual_seed(77)
    H, D, N, G = 4, 16, 16, 2
    I = H * D
    CD = I + 2 * G * N
    in_dim = I + CD + H
    hid = 32
    conv_k = 4

    in_w = (torch.randn((in_dim, hid), generator=g) * 0.05).to(torch.bfloat16)
    out_w = (torch.randn((hid, I), generator=g) * 0.05).to(torch.bfloat16)
    wc = (torch.randn((CD, conv_k), generator=g) * 0.1).to(torch.bfloat16)
    cb = (torch.randn((CD,), generator=g) * 0.05).to(torch.bfloat16)
    a_log = (torch.randn((H,), generator=g) * 0.4 - 1.0).float()
    d_skip = (torch.randn((H,), generator=g) * 0.2 + 1.0).float()
    dt_bias = (torch.randn((H,), generator=g) * 0.3 - 1.2).float()
    nw = (1.0 + 0.1 * torch.randn((I,), generator=g)).to(torch.bfloat16)

    fmts = (Plain(),)
    op_ref = MixMamba2(
        0, Linear(in_w, fmts), Linear(out_w, fmts), wc, cb, a_log, d_skip, dt_bias, nw,
        num_heads=H, head_dim=D, state_size=N, n_groups=G, conv_kernel=conv_k, chunk_size=32, kernels=None,
    )
    op_k = MixMamba2(
        0, Linear(in_w, fmts), Linear(out_w, fmts), wc, cb, a_log, d_skip, dt_bias, nw,
        num_heads=H, head_dim=D, state_size=N, n_groups=G, conv_kernel=conv_k, chunk_size=32, kernels=kern,
    )

    # Check chunk regime with partial tail T=37 (chunk_size=32).
    T = 37
    x = (torch.randn((T, hid), generator=g) * 0.2).to(torch.bfloat16)
    st_ref = {
        op_ref.S_name: torch.zeros((1, H, D, N), dtype=torch.float32),
        op_ref.conv_name: torch.zeros((1, CD, conv_k - 1), dtype=torch.bfloat16),
    }
    st_k = {k: v.clone() for k, v in st_ref.items()}

    part_ref = SimpleNamespace(sl=slice(0, T), M=T, state=st_ref, rb=None, d={})
    part_k = SimpleNamespace(sl=slice(0, T), M=T, state=st_k, rb=None, d={})
    ctx_ref = SimpleNamespace(parts=[part_ref], write=True, snap=None)
    ctx_k = SimpleNamespace(parts=[part_k], write=True, snap=None)

    y_ref = op_ref.bind("chunk", "cpu")[0](ctx_ref, x)
    y_k = op_k.bind("chunk", "cpu")[0](ctx_k, x)
    assert torch.equal(y_ref, y_k)
    assert torch.equal(st_ref[op_ref.S_name], st_k[op_k.S_name])
    assert torch.equal(st_ref[op_ref.conv_name], st_k[op_k.conv_name])

    # Check rows/block verify + commit_step CPU parity with kernels=Mamba2SM121Kernels.
    win = _make_tree_window([-1, 0, 1, 0, 3])
    M = win.M
    x_blk = (torch.randn((M, hid), generator=g) * 0.2).to(torch.bfloat16)
    csrc_t = torch.from_numpy(_M2Src(conv_k - 1)(win))
    ctl_t = torch.from_numpy(_m2_ctl(win))
    rb_ref = {
        "scratch": {
            op_ref.tiles_name: torch.zeros((8, H, D, N), dtype=torch.float32),
            op_ref.rec_x: torch.zeros((16, CD), dtype=torch.bfloat16),
            op_ref.rec_y: torch.zeros((16, CD), dtype=torch.bfloat16),
            op_ref.rec_dt: torch.zeros((16, H), dtype=torch.float32),
        }
    }
    rb_k = {"scratch": {k: v.clone() for k, v in rb_ref["scratch"].items()}}
    p_ref = SimpleNamespace(sl=slice(0, M), M=M, state=st_ref, rb=rb_ref, d={op_ref.src_col: csrc_t, op_ref.ctl_col: ctl_t})
    p_k = SimpleNamespace(sl=slice(0, M), M=M, state=st_k, rb=rb_k, d={op_k.src_col: csrc_t, op_k.ctl_col: ctl_t})
    yr_ref = op_ref.bind("block", "cpu", rows=M)[0](SimpleNamespace(parts=[p_ref], write=False, snap=None), x_blk)
    yr_k = op_k.bind("block", "cpu", rows=M)[0](SimpleNamespace(parts=[p_k], write=False, snap=None), x_blk)
    assert torch.equal(yr_ref, yr_k)

    # Commit accepted branching path [0, 3, 4] via commit_step on both ops.
    idx_path = torch.tensor([0, 3, 4], dtype=torch.int64)
    op_ref.commit_step()(SimpleNamespace(state=st_ref, rb=rb_ref, d={"idx": idx_path}, n=3))
    op_k.commit_step()(SimpleNamespace(state=st_k, rb=rb_k, d={"idx": idx_path}, n=3))
    assert torch.equal(st_ref[op_ref.S_name], st_k[op_k.S_name])
    assert torch.equal(st_ref[op_ref.conv_name], st_k[op_k.conv_name])

    # Check NormGated CPU fallback parity.
    o_t = torch.randn((6, I), generator=g).to(torch.bfloat16)
    z_t = torch.randn((6, I), generator=g).to(torch.bfloat16)
    ng = NormGated(nw, 1e-5, sigmoid=False, norm_before_gate=False, group_size=I // G)
    assert torch.equal(kern.gated_norm(o_t, z_t, nw, 1e-5, False), ng.reference(None, o_t, z_t))

    # Check mamba2_chunk_ssd_fused CPU fallback vs step-by-step recurrence on partial tail T=37.
    proj = (torch.randn((T, in_dim + 16), generator=g) * 0.1).to(torch.bfloat16)  # padded columns!
    cs0 = torch.zeros((1, CD, conv_k - 1), dtype=torch.bfloat16)
    S0 = torch.randn((1, H, D, N), generator=g, dtype=torch.float32) * 0.05
    cs_f = cs0.clone()
    S_f = S0.clone()
    y_fused = M2K.mamba2_chunk_ssd_fused(
        proj, cs_f, S_f, wc, cb, op_ref.A, op_ref.d_skip_f32, op_ref.dt_bias_f32,
        H=H, D=D, N=N, G=G, chunk_size=32,
    )
    # Reference step-by-step
    win = torch.cat([cs0[0], proj[:, I : I + CD].T], dim=1)
    xbc_act = F.silu(F.conv1d(win.float().unsqueeze(0), wc.float().unsqueeze(1), cb.float(), groups=CD)[0].T).to(torch.bfloat16)
    dt_ref = _compute_dt(proj[:, I + CD : I + CD + H], op_ref.dt_bias_f32, 0.0, float("inf"))
    y_step, S_step = _step_by_step_ssm_ref(
        xbc_act[:, :I].float().view(T, H, D),
        dt_ref,
        op_ref.A,
        xbc_act[:, I : I + G * N].float().view(T, G, N),
        xbc_act[:, I + G * N : I + 2 * G * N].float().view(T, G, N),
        S0[0],
        d_skip=op_ref.d_skip_f32,
    )
    assert torch.equal(cs_f[0], win[:, -(conv_k - 1) :])
    assert torch.allclose(S_f[0], S_step, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_fused.float(), y_step.reshape(T, I), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# CUDA Tests (DGX Spark GB10 / sm_121a)
# ---------------------------------------------------------------------------
@NEED_CUDA
def test_cuda_exl3_rows128_vcut_invariance_and_lm_head():
    """Verify BF16 v_cut=10304 (and odd v_cut), M=1==M=K bitwise equality, and FP32 lm_head."""
    dev = "cuda"
    # Cascade-3 Mamba in_proj padded shape: N=10368, K=2688, v_cut=10304.
    w = _make_random_exl3_group(10368, 2688, 4, device=dev, seed=101)
    g = torch.Generator(device="cpu").manual_seed(202)
    x64 = (torch.randn((64, 2688), generator=g) * 0.25).to(device=dev, dtype=torch.bfloat16)

    # 1. BF16 v_cut=10304 exact parity vs full [M, 10368][:, :10304]
    for m in (1, 4, 16, 32, 64):
        y_full = R128.exl3_rows128(x64[:m], w)
        y_cut = R128.exl3_rows128(x64[:m], w, v_cut=10304)
        assert y_full.shape == (m, 10368) and y_cut.shape == (m, 10304)
        assert torch.equal(y_cut, y_full[:, :10304]), f"BF16 v_cut=10304 mismatch at M={m}"

    # 2. Odd (non-multiple-of-4) v_cut=10303 with OOB canary guard
    canary = torch.full((8, 10312), 7.5, dtype=torch.bfloat16, device=dev)
    y_odd_view = canary[:, :10303]
    R128.exl3_rows128(x64[:8], w, out=y_odd_view, v_cut=10303)
    y_full8 = R128.exl3_rows128(x64[:8], w)
    assert torch.equal(y_odd_view, y_full8[:, :10303])
    assert bool((canary[:, 10303:] == 7.5).all().item()), "OOB write past odd v_cut!"

    # 3. Strict M=1 == M=K bitwise invariance across K in {4, 8, 16, 32, 64}
    y1 = R128.exl3_rows128(x64[:1], w, v_cut=10304)
    for k in (4, 8, 16, 32, 64):
        yk = R128.exl3_rows128(x64[:k], w, v_cut=10304)
        assert torch.equal(y1[0], yk[0]), f"M=1 != M={k} bitwise drift on v_cut=10304"

    # 4. Tile override (S, wk, cfg) and FP32 lm_head path with v_cut, mult, softcap
    w_head = _make_random_exl3_group(512, 2688, 6, device=dev, out_fp32=True, seed=303)
    yh_full = R128.exl3_rows128(x64[:4], w_head, f32=True, tile=(1, 8, 1))
    yh_cut = R128.exl3_rows128(x64[:4], w_head, f32=True, v_cut=503, mult=0.5, softcap=15.0, tile=(1, 8, 1))
    ref_cut = 15.0 * torch.tanh((yh_full[:, :503] * 0.5) / 15.0)
    assert yh_cut.dtype == torch.float32 and yh_cut.shape == (4, 503)
    assert torch.allclose(yh_cut, ref_cut, atol=1e-5, rtol=1e-5)

    # 5. Sweep API smoke test on compact Cascade-3-like shape
    w_sw = _make_random_exl3_group(256, 2688, 4, device=dev, seed=404)
    res = R128.sweep_tiles(w_sw, ms=(1, 16, 64), S_list=(1, 2), wk_list=(4, 8), cfg_list=(1, 4), warmup=2, iters=5)
    assert res["best"] is not None and len(res["best"]) == 5


@NEED_CUDA
def test_cuda_exl3_relu2_rot_in_parity_and_poisoned_tail():
    """Verify fused relu2_rot_in matches exact bf16(relu(bf16(u))^2) -> rot_in (incl. poisoned tail)."""
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(505)

    # Shared expert shape K=3712 (29 * 128), no padding.
    w_shared = _make_random_exl3_group(2688, 3712, 4, device=dev, seed=506)
    u = (torch.randn((16, 3712), generator=g) * 1.5).to(device=dev, dtype=torch.bfloat16)
    xh_fused = R128.relu2_rot_in(u, w_shared)
    a_ref = F.relu(u.float()).square().to(torch.bfloat16)
    xh_ref = R128.rot_in(a_ref, w_shared)
    assert torch.equal(xh_fused, xh_ref), "relu2_rot_in mismatch on shared expert width=3712"

    # Padded expert width 1920 with logical_width=1856 and poisoned NaN/Inf tail.
    w_pad = _make_random_exl3_group(2688, 1920, 4, device=dev, seed=507)
    u_pad = (torch.randn((8, 1920), generator=g) * 1.2).to(device=dev, dtype=torch.bfloat16)
    u_pad[:, 1856:] = float("nan")
    u_pad[0, 1857] = float("inf")
    xh_pad = R128.relu2_rot_in(u_pad, w_pad, logical_width=1856)
    assert bool(torch.isfinite(xh_pad).all().item()), "NaN/Inf leaked from padded tail"
    a_pad_ref = F.relu(u_pad[:, :1856].float()).square().to(torch.bfloat16)
    a_pad_ref = F.pad(a_pad_ref, (0, 1920 - 1856))
    xh_pad_ref = R128.rot_in(a_pad_ref, w_pad)
    assert torch.equal(xh_pad, xh_pad_ref), "relu2_rot_in padded logical_width=1856 mismatch"


@NEED_CUDA
@pytest.mark.parametrize("E", [1, 4, 8])
def test_cuda_mamba2_conv_ssm_and_commit_layers_multi(E: int):
    """Verify multi-lane conv+dyn, persistent SSM walk, and 1-launch L=23 commit vs reference."""
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(600 + E)

    # Real Cascade-3 per-head state geometry (N=128, D=64, H=64, G=8, S_taps=3, padded in_proj=10368).
    H, D, N, G, S_taps = 64, 64, 128, 8, 3
    I = H * D          # 4096
    CD = I + 2 * G * N # 6144
    in_pad = 10368     # > 10304 (explicit logical offset check)

    wc = (torch.randn((CD, S_taps + 1), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    cb = (torch.randn((CD,), generator=g) * 0.05).to(device=dev, dtype=torch.bfloat16)
    A = (-torch.exp(torch.randn((H,), generator=g) * 0.4 - 1.0)).to(device=dev, dtype=torch.float32)
    d_skip = (torch.randn((H,), generator=g) * 0.2 + 1.0).to(device=dev, dtype=torch.float32)
    dt_bias = (torch.randn((H,), generator=g) * 0.3 - 1.5).to(device=dev, dtype=torch.float32)

    # Branching speculative tree of M=8 tokens:
    # 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5, 1 -> 6 -> 7
    parents = [-1, 0, 1, 2, 0, 4, 1, 6]
    win = _make_tree_window(parents)
    M = win.M
    csrc_np = _M2Src(S_taps)(win)
    ctl_np = _m2_ctl(win)
    csrc_t = torch.from_numpy(csrc_np).to(device=dev, dtype=torch.int32)
    ctl_t = torch.from_numpy(ctl_np).to(device=dev, dtype=torch.int32)

    proj = (torch.randn((E * M, in_pad), generator=g) * 0.15).to(device=dev, dtype=torch.bfloat16)
    # Poison padded columns [10304:10368] to confirm strict logical offsets!
    proj[:, 10304:] = float("nan")

    conv_states = [
        (torch.randn((1, CD, S_taps), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
        for _ in range(E)
    ]
    Ss = [(torch.randn((1, H, D, N), generator=g) * 0.05).to(device=dev, dtype=torch.float32) for _ in range(E)]
    tiles = [torch.empty((8, H, D, N), dtype=torch.float32, device=dev) for _ in range(E)]
    rec_xs = [torch.empty((16, CD), dtype=torch.bfloat16, device=dev) for _ in range(E)]
    rec_ys = [torch.empty((16, CD), dtype=torch.bfloat16, device=dev) for _ in range(E)]
    rec_dts = [torch.empty((16, H), dtype=torch.float32, device=dev) for _ in range(E)]
    out_all = torch.empty((E * M, I), dtype=torch.bfloat16, device=dev)

    conv_ref = [c.clone() for c in conv_states]
    S_ref = [s.clone() for s in Ss]

    # 1. Verify pass (write=False)
    M2K.mamba2_conv_dyn_multi(
        proj, wc, cb, dt_bias, conv_states, [csrc_t] * E, rec_ys, rec_dts, M,
        I=I, conv_dim=CD, H=H, out_xs=rec_xs, write=False,
    )
    M2K.mamba2_ssm_walk_multi(rec_ys, rec_dts, A, d_skip, Ss, tiles, [ctl_t] * E, out_all, M, G, write=False)

    # Compare lane-by-lane against MixMamba2 reference.
    for e in range(E):
        xp = proj[e * M : (e + 1) * M]
        xbc_raw = xp[:, I : I + CD]
        dt_raw = xp[:, I + CD : I + CD + H]
        y_xbc_r = _conv_rows_ref(xbc_raw, conv_ref[e][0], wc, cb, csrc_t, S_taps, torch.bfloat16, write=False)
        dt_r = _compute_dt(dt_raw, dt_bias, 0.0, float("inf"))
        t_r = torch.empty_like(tiles[e])
        y_ssm_r = _ssm_rows_ref(y_xbc_r, dt_r, S_ref[e][0], t_r, ctl_t, A, d_skip, H, D, N, G, torch.bfloat16, write=False)
        assert torch.allclose(rec_ys[e][:M].float(), y_xbc_r.float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(rec_dts[e][:M], dt_r, atol=1e-5, rtol=1e-5)
        assert torch.equal(rec_xs[e][:M], xbc_raw)
        assert torch.allclose(out_all[e * M : (e + 1) * M].float(), y_ssm_r.float(), atol=2e-2, rtol=2e-2)

    # 2. Strict M=1 == M=K bitwise invariance on chain prefix (node 0)
    win1 = _make_tree_window([-1])
    csrc1 = torch.from_numpy(_M2Src(S_taps)(win1)).to(device=dev, dtype=torch.int32)
    ctl1 = torch.from_numpy(_m2_ctl(win1)).to(device=dev, dtype=torch.int32)
    ry1 = torch.empty((1, CD), dtype=torch.bfloat16, device=dev)
    rdt1 = torch.empty((1, H), dtype=torch.float32, device=dev)
    o1 = torch.empty((1, I), dtype=torch.bfloat16, device=dev)
    M2K.mamba2_conv_dyn_multi(
        proj[:1], wc, cb, dt_bias, [conv_states[0]], [csrc1], [ry1], [rdt1], 1,
        I=I, conv_dim=CD, H=H, write=False,
    )
    M2K.mamba2_ssm_walk_multi([ry1], [rdt1], A, d_skip, [Ss[0]], [tiles[0]], [ctl1], o1, 1, G, write=False)
    assert torch.equal(ry1[0], rec_ys[0][0]), "conv+SiLU M=1 != M=8 bitwise drift"
    assert torch.equal(rdt1[0], rec_dts[0][0]), "dt M=1 != M=8 bitwise drift"
    assert torch.equal(o1[0], out_all[0]), "SSM M=1 != M=8 bitwise drift"

    # 2b. Verify write=True (in-place conv_state shift + S update) on a chain matches reference.
    win_c = _make_tree_window([-1, 0, 1, 2, 3, 4, 5, 6])
    csrc_c = torch.from_numpy(_M2Src(S_taps)(win_c)).to(device=dev, dtype=torch.int32)
    ctl_c = torch.from_numpy(_m2_ctl(win_c)).to(device=dev, dtype=torch.int32)
    conv_w = [c.clone() for c in conv_states]
    S_w = [s.clone() for s in Ss]
    conv_w_ref = [c.clone() for c in conv_states]
    S_w_ref = [s.clone() for s in Ss]
    out_w = torch.empty((E * M, I), dtype=torch.bfloat16, device=dev)
    M2K.mamba2_conv_dyn_multi(
        proj, wc, cb, dt_bias, conv_w, [csrc_c] * E, rec_ys, rec_dts, M,
        I=I, conv_dim=CD, H=H, write=True,
    )
    M2K.mamba2_ssm_walk_multi(rec_ys, rec_dts, A, d_skip, S_w, tiles, [ctl_c] * E, out_w, M, G, write=True)
    for e in range(E):
        xp = proj[e * M : (e + 1) * M]
        y_xbc_w = _conv_rows_ref(xp[:, I : I + CD], conv_w_ref[e][0], wc, cb, csrc_c, S_taps, torch.bfloat16, write=True)
        dt_w = _compute_dt(xp[:, I + CD : I + CD + H], dt_bias, 0.0, float("inf"))
        y_ssm_w = _ssm_rows_ref(y_xbc_w, dt_w, S_w_ref[e][0], torch.empty_like(tiles[e]), ctl_c, A, d_skip, H, D, N, G, torch.bfloat16, write=True)
        assert torch.equal(conv_w[e], conv_w_ref[e]), f"write=True conv_state mismatch on lane {e}"
        assert torch.allclose(S_w[e], S_w_ref[e], atol=2e-4, rtol=2e-4)
        assert torch.allclose(out_w[e * M : (e + 1) * M].float(), y_ssm_w.float(), atol=2e-2, rtol=2e-2)

    # Restore verify records from the branching tree pass for commit test below!
    M2K.mamba2_conv_dyn_multi(
        proj, wc, cb, dt_bias, conv_states, [csrc_t] * E, rec_ys, rec_dts, M,
        I=I, conv_dim=CD, H=H, out_xs=rec_xs, write=False,
    )

    # 3. 1-launch L=23 multi-layer x E-lane commit parity vs single-lane indexed commit (0-bit exact!)
    L = 23
    cand_paths = [[0, 1, 2, 3], [0, 4, 5], [0, 1, 6, 7], [0]]
    paths = [cand_paths[e % len(cand_paths)] for e in range(E)]

    all_ry, all_rdt, all_rx, all_S, all_conv, all_A = [], [], [], [], [], []
    ref_S, ref_conv = [], []
    # Reuse compact per-layer tensors with distinct A per layer for realistic L=23 launch test.
    for l in range(L):
        Al = A * (0.9 + 0.01 * l)
        all_A.append(Al)
        for e in range(E):
            all_ry.append(rec_ys[e])
            all_rdt.append(rec_dts[e])
            all_rx.append(rec_xs[e])
            s_le = Ss[e].clone()
            c_le = conv_states[e].clone()
            all_S.append(s_le)
            all_conv.append(c_le)
            ref_S.append(s_le.clone())
            ref_conv.append(c_le.clone())

    M2K.mamba2_commit_layers_multi(all_ry, all_rdt, all_rx, all_S, all_conv, all_A, paths, L, E, G)

    for l in range(L):
        for e in range(E):
            idx_le = l * E + e
            idx_t = torch.tensor(paths[e], dtype=torch.int64, device=dev)
            M2K.mamba2_commit_indexed(
                all_rx[idx_le], all_ry[idx_le], all_rdt[idx_le], idx_t,
                ref_S[idx_le], ref_conv[idx_le], all_A[l], len(paths[e]), H, D, N, G, S_taps,
            )
            assert torch.equal(all_S[idx_le], ref_S[idx_le]), f"S mismatch at layer={l}, lane={e}"
            assert torch.equal(all_conv[idx_le], ref_conv[idx_le]), f"conv mismatch at layer={l}, lane={e}"


@NEED_CUDA
@pytest.mark.parametrize("T", [135, 1024, 4096])
def test_cuda_mamba2_chunk_ssd_parity(T: int):
    """Verify BF16 Tensor-Core and pure-FP32 mamba2_chunk_ssd (+ fused) match reference on T=135/1024/4096."""
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(700 + T)
    H, D, N, G, S_taps = 64, 64, 128, 8, 3
    I = H * D
    CD = I + 2 * G * N

    x = (torch.randn((T, H, D), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    B = (torch.randn((T, G, N), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    C = (torch.randn((T, G, N), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    A = (-torch.exp(torch.randn((H,), generator=g) * 0.3 - 1.2)).to(device=dev, dtype=torch.float32)
    dt = F.softplus(torch.randn((T, H), generator=g) * 0.3 - 1.5).to(device=dev, dtype=torch.float32)
    S0 = (torch.randn((H, D, N), generator=g) * 0.05).to(device=dev, dtype=torch.float32)

    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.float(), b.float()
        return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))

    y_ref, S_ref = ssd_chunked(x.float(), dt, A, B.float(), C.float(), S0, chunk_size=128)

    # 1. Pure IEEE FP32 path (`bf16_bmm=False`): strict < 1e-4 parity.
    y_f32, S_f32 = M2K.mamba2_chunk_ssd(
        x.float(), dt, A, B.float(), C.float(), S0, chunk_size=128, bf16_bmm=False
    )
    assert y_f32.dtype == torch.float32 and S_f32.dtype == torch.float32
    assert torch.allclose(y_f32, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(S_f32, S_ref, atol=1e-4, rtol=1e-4)

    # 2. BF16 Tensor-Core default path (`bf16_bmm=True`): tight mixed-precision parity (rel_l2 < 1e-2).
    y_bf, S_bf = M2K.mamba2_chunk_ssd(
        x.float(), dt, A, B.float(), C.float(), S0, chunk_size=128, bf16_bmm=True
    )
    assert y_bf.dtype == torch.float32 and S_bf.dtype == torch.float32
    assert _rel_l2(y_bf, y_ref) < 1e-2, f"BF16 TC chunk_ssd y rel_l2={_rel_l2(y_bf, y_ref):.4g} at T={T}"
    assert _rel_l2(S_bf, S_ref) < 1e-2, f"BF16 TC chunk_ssd S_final rel_l2={_rel_l2(S_bf, S_ref):.4g} at T={T}"

    # Also verify Mamba2SM121Kernels().chunk_ssd defaults to BF16 TC path and matches y_bf / S_bf.
    y_hook, S_hook = M2K.Mamba2SM121Kernels().chunk_ssd(x.float(), dt, A, B.float(), C.float(), S0, chunk_size=128)
    assert torch.equal(y_hook, y_bf) and torch.equal(S_hook, S_bf)

    # For T=135 (partial tail!), verify against exact sequential step-by-step recurrence AND fused prefill!
    if T == 135:
        y_seq, S_seq = _step_by_step_ssm_ref(x.float(), dt, A, B.float(), C.float(), S0)
        assert torch.allclose(y_f32, y_seq, atol=1e-4, rtol=1e-4)
        assert torch.allclose(S_f32, S_seq, atol=1e-4, rtol=1e-4)
        assert _rel_l2(y_bf, y_seq) < 1e-2
        assert _rel_l2(S_bf, S_seq) < 1e-2

        wc = (torch.randn((CD, S_taps + 1), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
        cb = (torch.randn((CD,), generator=g) * 0.05).to(device=dev, dtype=torch.bfloat16)
        d_skip = (torch.randn((H,), generator=g) * 0.2 + 1.0).to(device=dev, dtype=torch.float32)
        dt_bias = (torch.randn((H,), generator=g) * 0.3 - 1.5).to(device=dev, dtype=torch.float32)
        proj = (torch.randn((T, 10368), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
        proj[:, 10304:] = float("nan")

        cs0 = (torch.randn((1, CD, S_taps), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
        win = torch.cat([cs0[0], proj[:, I : I + CD].T], dim=1)
        xbc_act = F.silu(F.conv1d(win.float().unsqueeze(0), wc.float().unsqueeze(1), cb.float(), groups=CD)[0].T).to(torch.bfloat16)
        dt_f = _compute_dt(proj[:, I + CD : I + CD + H], dt_bias, 0.0, float("inf"))
        y_seq2, S_seq2 = _step_by_step_ssm_ref(
            xbc_act[:, :I].float().view(T, H, D), dt_f, A,
            xbc_act[:, I : I + G * N].float().view(T, G, N),
            xbc_act[:, I + G * N : I + 2 * G * N].float().view(T, G, N),
            S0, d_skip=d_skip,
        )

        # Fused pure-FP32 path
        cs_f32 = cs0.clone()
        S_f32_fused = S0.unsqueeze(0).clone()
        y_fused_f32 = M2K.mamba2_chunk_ssd_fused(
            proj, cs_f32, S_f32_fused, wc, cb, A, d_skip, dt_bias,
            H=H, D=D, N=N, G=G, chunk_size=128, bf16_bmm=False,
        )
        assert torch.equal(cs_f32[0], win[:, -S_taps:])
        assert torch.allclose(S_f32_fused[0], S_seq2, atol=1e-4, rtol=1e-4)
        assert torch.allclose(y_fused_f32.float(), y_seq2.reshape(T, I), atol=2e-2, rtol=2e-2)

        # Fused BF16 Tensor-Core path (default)
        cs_bf = cs0.clone()
        S_bf_fused = S0.unsqueeze(0).clone()
        y_fused_bf = M2K.mamba2_chunk_ssd_fused(
            proj, cs_bf, S_bf_fused, wc, cb, A, d_skip, dt_bias,
            H=H, D=D, N=N, G=G, chunk_size=128, bf16_bmm=True,
        )
        assert torch.equal(cs_bf[0], win[:, -S_taps:])
        assert _rel_l2(S_bf_fused[0], S_seq2) < 1e-2
        assert _rel_l2(y_fused_bf.float(), y_seq2.reshape(T, I)) < 1e-2


@NEED_CUDA
def test_cuda_mamba2_gated_rmsnorm_parity_and_invariance():
    """Verify 512-ch grouped gated RMSNorm parity vs NormGated, strided z, and M=1..64 invariance."""
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(808)
    I, G, gs = 4096, 8, 512
    eps = 1e-5

    proj = (torch.randn((64, 10304), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
    o = (torch.randn((64, I), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
    z_strided = proj[:, :I]  # stride(0) == 10304 (non-contiguous!)
    w_bf16 = (1.0 + 0.1 * torch.randn((I,), generator=g)).to(device=dev, dtype=torch.bfloat16)
    w_f32 = w_bf16.float()

    for w in (w_bf16, w_f32):
        for sig in (False, True):
            y_k = M2K.mamba2_gated_rmsnorm(o, z_strided, w, eps=eps, sigmoid=sig, group_size=gs)
            y_ref = gated_reference(o, z_strided, w, eps, sig, norm_before_gate=False, group_size=gs)
            assert torch.allclose(y_k.float(), y_ref.float(), atol=2e-2, rtol=2e-2)

    # Strict M=1 == M=K bitwise invariance.
    y1 = M2K.mamba2_gated_rmsnorm(o[:1], z_strided[:1], w_bf16, eps=eps, sigmoid=False, group_size=gs)
    for k in (4, 16, 64):
        yk = M2K.mamba2_gated_rmsnorm(o[:k], z_strided[:k], w_bf16, eps=eps, sigmoid=False, group_size=gs)
        assert torch.equal(y1[0], yk[0]), f"gated_rmsnorm M=1 != M={k} bitwise drift"


def test_cascade3_ops_cuda_sources_and_manifest_contract_cpu():
    """CPU static check for P0.0 (per-lane n_tok_arr in mamba2.cu) and P0.1/P1.1 (cascade3/kernels.py)."""
    from engine.models.cascade3 import kernels as C3K
    from engine.models.cascade3.describe import manifest

    # P0.0: mamba2.cu must use per-lane `Int8 n_tok_arr` instead of a single `min_n_tok` clamp.
    m2_cu = nb.source(M2K.__file__, "mamba2.cu")
    assert "Int8 n_tok_arr" in m2_cu and "lane_min_tok" in m2_cu
    assert "min_n_tok" not in m2_cu, "mamba2.cu must not clamp all lanes to min(cap_e)"

    # P0.1 + P1.1: engine/models/cascade3/kernels.py + csrc/kernels/{residual.cu, router.cu, bindings.cpp}.
    srcs = nb.sources(C3K.__file__)
    names = {os.path.basename(p) for p in srcs}
    assert names == {"residual.cu", "router.cu", "bindings.cpp"}, f"Unexpected csrc files: {names}"

    cpp = nb.source(C3K.__file__, "bindings.cpp")
    cu_res = nb.source(C3K.__file__, "residual.cu")
    cu_rtr = nb.source(C3K.__file__, "router.cu")
    for fn in (
        "cascade3_rmsnorm_cuda",
        "cascade3_add_rms_cuda",
        "cascade3_add2_rms_cuda",
        "cascade3_router_gemv_cuda",
        "cascade3_router_topk_renorm_cuda",
    ):
        assert fn in cpp, f"Missing {fn} declaration in bindings.cpp"
        assert (fn in cu_res) or (fn in cu_rtr), f"Missing {fn} definition in residual.cu/router.cu"

    ext_src = inspect.getsource(C3K._cuda_ext)
    assert "--use_fast_math" not in ext_src, "Cascade-3 deterministic kernels must never use --use_fast_math"

    from engine.methods import manifest as MNF

    man = manifest()
    assert "engine/models/cascade3/kernels.py" in man.modules
    man_files = {os.path.relpath(p, ROOT).replace("\\", "/") for p in MNF.files(ROOT, man)}
    assert "engine/models/cascade3/csrc/kernels/residual.cu" in man_files
    assert "engine/models/cascade3/csrc/kernels/router.cu" in man_files
    assert "engine/models/cascade3/csrc/kernels/bindings.cpp" in man_files


@NEED_CUDA
@pytest.mark.parametrize(
    "widths,paths_cfg",
    [
        ((1, 4), ([0], [0, 2, 3])),          # moved path on wider lane after cap=1 lane
        ((4, 1), ([0, 1, 3], [0])),          # wider lane first, cap=1 second
        ((2, 8, 3), ([0, 1], [0, 4, 6, 7], [0, 2])),
        ((1, 9), ([0], [0, 1, 2, 5, 8])),    # contiguous + moved beyond lane 0 cap
        ((1, 4), ([0], [0, 1, 2, 3])),       # contiguous full path on lane 1 with cap=1 on lane 0
    ],
)
def test_cuda_mamba2_commit_layers_multi_mixed_widths(widths, paths_cfg):
    """P0.0: Mixed physical widths across lanes must NOT truncate wider lanes to min(cap_e)."""
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(900 + sum(widths))
    E = len(widths)
    L = 6
    H, D, N, G, S_taps = 64, 64, 128, 8, 3
    I = H * D
    CD = I + 2 * G * N

    all_ry, all_rdt, all_rx, all_S, all_conv, all_A = [], [], [], [], [], []
    ref_S, ref_conv = [], []
    for l in range(L):
        Al = (-torch.exp(torch.randn((H,), generator=g) * 0.4 - 1.0)).to(device=dev, dtype=torch.float32)
        all_A.append(Al)
        for e, cap_e in enumerate(widths):
            # Distinct per-lane physical record capacities `cap_e` (e.g. 1 vs 4 or 1 vs 9)!
            rx = (torch.randn((cap_e, CD), generator=g) * 0.2).to(device=dev, dtype=torch.bfloat16)
            ry = (torch.randn((cap_e, CD), generator=g) * 0.2).to(device=dev, dtype=torch.bfloat16)
            rdt = F.softplus(torch.randn((cap_e, H), generator=g) * 0.3 - 1.2).to(device=dev, dtype=torch.float32)
            s_le = (torch.randn((1, H, D, N), generator=g) * 0.05).to(device=dev, dtype=torch.float32)
            c_le = (torch.randn((1, CD, S_taps), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
            all_rx.append(rx)
            all_ry.append(ry)
            all_rdt.append(rdt)
            all_S.append(s_le)
            all_conv.append(c_le)
            ref_S.append(s_le.clone())
            ref_conv.append(c_le.clone())

    paths = [list(p) for p in paths_cfg]
    M2K.mamba2_commit_layers_multi(all_ry, all_rdt, all_rx, all_S, all_conv, all_A, paths, L, E, G)

    for l in range(L):
        for e in range(E):
            idx_le = l * E + e
            idx_t = torch.tensor(paths[e], dtype=torch.int64, device=dev)
            M2K.mamba2_commit_indexed(
                all_rx[idx_le], all_ry[idx_le], all_rdt[idx_le], idx_t,
                ref_S[idx_le], ref_conv[idx_le], all_A[l], len(paths[e]), H, D, N, G, S_taps,
            )
            assert torch.equal(all_S[idx_le], ref_S[idx_le]), f"Mixed-width S mismatch layer={l} lane={e} widths={widths}"
            assert torch.equal(all_conv[idx_le], ref_conv[idx_le]), f"Mixed-width conv mismatch layer={l} lane={e} widths={widths}"

    # Verify a subsequent decode step from committed states is also bit-exact across every lane.
    wc = (torch.randn((CD, S_taps + 1), generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16)
    cb = (torch.randn((CD,), generator=g) * 0.05).to(device=dev, dtype=torch.bfloat16)
    d_skip = (torch.randn((H,), generator=g) * 0.2 + 1.0).to(device=dev, dtype=torch.float32)
    dt_bias = (torch.randn((H,), generator=g) * 0.3 - 1.5).to(device=dev, dtype=torch.float32)
    proj = (torch.randn((E, I + CD + H), generator=g) * 0.15).to(device=dev, dtype=torch.bfloat16)
    win1 = _make_tree_window([-1])
    csrc1 = torch.from_numpy(_M2Src(S_taps)(win1)).to(device=dev, dtype=torch.int32)
    ctl1 = torch.from_numpy(_m2_ctl(win1)).to(device=dev, dtype=torch.int32)
    tiles = [torch.empty((2, H, D, N), dtype=torch.float32, device=dev) for _ in range(E)]
    ry_m = [torch.empty((1, CD), dtype=torch.bfloat16, device=dev) for _ in range(E)]
    rdt_m = [torch.empty((1, H), dtype=torch.float32, device=dev) for _ in range(E)]
    out_m = torch.empty((E, I), dtype=torch.bfloat16, device=dev)
    ry_r = [torch.empty((1, CD), dtype=torch.bfloat16, device=dev) for _ in range(E)]
    rdt_r = [torch.empty((1, H), dtype=torch.float32, device=dev) for _ in range(E)]
    out_r = torch.empty((E, I), dtype=torch.bfloat16, device=dev)
    M2K.mamba2_conv_dyn_multi(proj, wc, cb, dt_bias, all_conv[:E], [csrc1] * E, ry_m, rdt_m, 1, I=I, conv_dim=CD, H=H, write=False)
    M2K.mamba2_ssm_walk_multi(ry_m, rdt_m, all_A[0], d_skip, all_S[:E], tiles, [ctl1] * E, out_m, 1, G, write=False)
    M2K.mamba2_conv_dyn_multi(proj, wc, cb, dt_bias, ref_conv[:E], [csrc1] * E, ry_r, rdt_r, 1, I=I, conv_dim=CD, H=H, write=False)
    M2K.mamba2_ssm_walk_multi(ry_r, rdt_r, all_A[0], d_skip, ref_S[:E], tiles, [ctl1] * E, out_r, 1, G, write=False)
    assert torch.equal(out_m, out_r), f"Subsequent decode diverged after mixed-width commit widths={widths}"


@NEED_CUDA
def test_cuda_cascade3_residual_rmsnorm_bitwise_invariance_and_two_rounding():
    """P0.1: Fused deterministic Residual+RMSNorm (RMS_ONLY/ADD_RMS/ADD2_RMS) bitwise invariance & 2-rounding."""
    from engine.models.cascade3 import kernels as C3K

    dev = "cuda"
    eps = 1e-5
    g = torch.Generator(device="cpu").manual_seed(1111)

    def _ref_rmsnorm_cpu(h_bf: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
        hf = h_bf.cpu().float()
        wf = w_t.cpu().float()
        return (wf * (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps))).to(torch.bfloat16)

    # 1. Cascade-3 hidden size H=2688 (vectorized uint4 path) + scalar fallback H=260 + unaligned stride!
    for H, unaligned in ((2688, False), (260, False), (2688, True)):
        M_big = 4096 if (H == 2688 and not unaligned) else 64
        pad = 2 if unaligned else 0
        h_full = (torch.randn((M_big, H + pad), generator=g) * 1.5).to(device=dev, dtype=torch.bfloat16)[:, :H]
        d1_full = (torch.randn((M_big, H + pad), generator=g) * 0.7).to(device=dev, dtype=torch.bfloat16)[:, :H]
        d2_full = (torch.randn((M_big, H + pad), generator=g) * 0.7).to(device=dev, dtype=torch.bfloat16)[:, :H]
        w_bf = (1.0 + 0.1 * torch.randn((H,), generator=g)).to(device=dev, dtype=torch.bfloat16)
        w_f32 = w_bf.float()

        for w in (w_bf, w_f32):
            h0_before = h_full[:1].clone()
            n0_only = C3K.rmsnorm_cuda(h_full[:1], w, eps)
            assert torch.equal(h_full[:1], h0_before), "RES_RMS_ONLY must not mutate h"

            oh0_1, on0_1 = C3K.add_rms_cuda(h_full[:1], d1_full[:1], w, eps)
            oh0_2, on0_2 = C3K.add2_rms_cuda(h_full[:1], d1_full[:1], d2_full[:1], w, eps)

            # Bitwise row invariance M=1 == M=k across decode/verify/prefill widths!
            ks = (2, 4, 8, 16, 64, 4096) if M_big >= 4096 else (2, 4, 8, 16, 64)
            for k in ks:
                nk_only = C3K.rmsnorm_cuda(h_full[:k], w, eps)
                ohk_1, onk_1 = C3K.add_rms_cuda(h_full[:k], d1_full[:k], w, eps)
                ohk_2, onk_2 = C3K.add2_rms_cuda(h_full[:k], d1_full[:k], d2_full[:k], w, eps)
                assert torch.equal(n0_only[0], nk_only[0]), f"RMS_ONLY drift H={H} unaligned={unaligned} k={k}"
                assert torch.equal(oh0_1[0], ohk_1[0]) and torch.equal(on0_1[0], onk_1[0]), f"ADD_RMS drift H={H} k={k}"
                assert torch.equal(oh0_2[0], ohk_2[0]) and torch.equal(on0_2[0], onk_2[0]), f"ADD2_RMS drift H={H} k={k}"

            # Parity vs exact CPU oracle (out_h bitwise exact, out_norm within 1 BF16 ULP).
            ref_h1 = (h_full[:16].cpu().float() + d1_full[:16].cpu().float()).to(torch.bfloat16)
            ref_moe = (d1_full[:16].cpu().float() + d2_full[:16].cpu().float()).to(torch.bfloat16)
            ref_h2 = (h_full[:16].cpu().float() + ref_moe.float()).to(torch.bfloat16)
            oh16_1, on16_1 = C3K.add_rms_cuda(h_full[:16], d1_full[:16], w, eps)
            oh16_2, on16_2 = C3K.add2_rms_cuda(h_full[:16], d1_full[:16], d2_full[:16], w, eps)
            assert torch.equal(oh16_1.cpu(), ref_h1), f"ADD_RMS out_h mismatch H={H}"
            assert torch.equal(oh16_2.cpu(), ref_h2), f"ADD2_RMS out_h mismatch H={H}"
            assert torch.allclose(on16_1.cpu().float(), _ref_rmsnorm_cpu(ref_h1, w).float(), atol=2e-2, rtol=2e-2)
            assert torch.allclose(on16_2.cpu().float(), _ref_rmsnorm_cpu(ref_h2, w).float(), atol=2e-2, rtol=2e-2)

    # 2. Adversarial 2-rounding MoE proof: h=256.0, d_routed=0.75, d_shared=0.75.
    #    Two-rounding: BF16(0.75 + 0.75) = 1.5 -> BF16(256.0 + 1.5) = 258.0 (ties-to-even).
    #    Single-rounding: BF16(256.0 + 0.75) = 256.0 -> BF16(256.0 + 0.75) = 256.0.
    H = 2688
    h_adv = torch.full((4, H), 256.0, dtype=torch.bfloat16, device=dev)
    d1_adv = torch.full((4, H), 0.75, dtype=torch.bfloat16, device=dev)
    d2_adv = torch.full((4, H), 0.75, dtype=torch.bfloat16, device=dev)
    w_one = torch.ones((H,), dtype=torch.bfloat16, device=dev)
    oh_adv, _ = C3K.add2_rms_cuda(h_adv, d1_adv, d2_adv, w_one, eps)
    expected_2r = (
        h_adv.cpu().float() + (d1_adv.cpu().float() + d2_adv.cpu().float()).to(torch.bfloat16).float()
    ).to(torch.bfloat16)
    assert torch.equal(oh_adv.cpu(), expected_2r)
    assert float(oh_adv[0, 0].item()) == 258.0, "ADD2_RMS folded the two BF16 additions!"

    # 3. M=0 empty tensor guard.
    z0 = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
    assert C3K.rmsnorm_cuda(z0, w_one, eps).shape == (0, H)
    oh0, on0 = C3K.add2_rms_cuda(z0, z0, z0, w_one, eps)
    assert oh0.shape == (0, H) and on0.shape == (0, H)


@NEED_CUDA
def test_cuda_cascade3_router_gemv_and_topk_adversarial_ties_and_invariance():
    """P1.1: Fused FP32 router GEMV + deterministic warp top-k tie-breaks & M=1==M=k invariance."""
    from engine.models.cascade3 import kernels as C3K
    from engine.models.cascade3.moe import route_select_cascade3

    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(2222)

    # 1. Stage 1 GEMV bitwise row-position invariance across RM in {1, 2, 4, 8} + VEC4 & scalar K + BF16/FP32 x.
    for K in (2688, 262):
        E = 128
        w = (torch.randn((E, K), generator=g) * 0.05).to(device=dev, dtype=torch.float32)
        x_bf = (torch.randn((64, K), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
        x_f32 = x_bf.float()
        for x_in in (x_bf, x_f32):
            for sig in (False, True):
                # Compute per-row M=1 ground truth for every row 0..15.
                solo = torch.cat([C3K.router_gemv_cuda(x_in[r : r + 1], w, apply_sigmoid=sig) for r in range(16)], dim=0)
                for M in (2, 3, 4, 5, 8, 16, 64):
                    bat = C3K.router_gemv_cuda(x_in[:M], w, apply_sigmoid=sig)
                    check_n = min(M, 16)
                    assert torch.equal(bat[:check_n], solo[:check_n]), (
                        f"router_gemv M=1 != M={M} bitwise drift (K={K}, dtype={x_in.dtype}, sig={sig})"
                    )
                # Accuracy vs FP64 reference.
                ref64 = x_in[:16].cpu().double() @ w.cpu().double().T
                if sig:
                    ref64 = torch.sigmoid(ref64)
                assert torch.allclose(solo.cpu().double(), ref64, atol=1e-5, rtol=1e-5)

    # 2. Stage 2 Top-k adversarial tie-break suite (E=128 register path AND E=600 general fallback!).
    for E in (128, 600):
        k = 6
        rows_logits = []
        rows_bias = []

        # Row 0: All identical logits -> must pick [0, 1, 2, 3, 4, 5].
        rows_logits.append(torch.full((E,), 0.25, dtype=torch.float32))
        rows_bias.append(torch.zeros((E,), dtype=torch.float32))

        # Row 1: Bias-induced exact ties between distinct scores (verify unbiased scores used in renorm!).
        l1 = torch.full((E,), -10.0, dtype=torch.float32)
        b1 = torch.zeros((E,), dtype=torch.float32)
        s_a = torch.sigmoid(torch.tensor(0.0)).item()   # 0.5
        s_b = torch.sigmoid(torch.tensor(2.0)).item()   # ~0.8808
        for idx_a in (10, 20, 30, 40):
            l1[idx_a] = 0.0
            b1[idx_a] = float(s_b - s_a)                # sel = s_b (exact tie with l1=2.0, b=0!)
        for idx_b in (5, 15, 25, 35):
            l1[idx_b] = 2.0
            b1[idx_b] = 0.0
        rows_logits.append(l1)
        rows_bias.append(b1)

        # Row 2: 1-ULP near-tie at rank 6/7 boundary.
        l2 = torch.linspace(-2.0, 1.0, E, dtype=torch.float32)
        b2 = torch.zeros((E,), dtype=torch.float32)
        base_v = torch.tensor(0.75, dtype=torch.float32)
        ulp_up = torch.nextafter(base_v, torch.tensor(float("inf"), dtype=torch.float32))
        l2[50] = base_v
        l2[60] = ulp_up
        l2[70] = base_v
        rows_logits.append(l2)
        rows_bias.append(b2)

        # Row 3: Extreme finite logits (-1000, +1000, 0, -88.7, +88.7).
        l3 = torch.full((E,), -1000.0, dtype=torch.float32)
        l3[3], l3[7], l3[11], l3[19], l3[23], l3[29], l3[31] = 1000.0, 1000.0, 88.7, 0.0, -88.7, -1000.0, 1000.0
        rows_logits.append(l3)
        rows_bias.append(torch.zeros((E,), dtype=torch.float32))

        # Row 4: All -inf biases (degenerate tie-break: must pick 0..5 without duplicates or NaN!).
        rows_logits.append(torch.randn((E,), generator=g, dtype=torch.float32))
        rows_bias.append(torch.full((E,), float("-inf"), dtype=torch.float32))

        for r_idx, (lr, br) in enumerate(zip(rows_logits, rows_bias)):
            l_gpu = lr.unsqueeze(0).to(dev)
            b_gpu = br.to(dev)
            ids_gpu, wts_gpu = C3K.router_topk_renorm_cuda(l_gpu, b_gpu, k, scale=2.5, eps=1e-20, apply_sigmoid=True)
            ids_cpu, wts_cpu = route_select_cascade3(lr.unsqueeze(0), br, k, scale=2.5, eps=1e-20)
            assert len(set(ids_gpu[0].tolist())) == k, f"Duplicate expert IDs at E={E}, row={r_idx}"
            assert torch.equal(ids_gpu.cpu(), ids_cpu), (
                f"Tie-break mismatch E={E} row={r_idx}: gpu={ids_gpu[0].tolist()} vs cpu={ids_cpu[0].tolist()}"
            )
            assert torch.allclose(wts_gpu.cpu(), wts_cpu, atol=1e-6, rtol=1e-6)
            if r_idx in (0, 4):
                assert ids_gpu[0].tolist() == [0, 1, 2, 3, 4, 5]

        # Batched row-position invariance M=1..4096 on random logits + bias.
        M_big = 4096 if E == 128 else 64
        l_rand = (torch.randn((M_big, E), generator=g) * 2.0).to(dev)
        b_rand = (torch.randn((E,), generator=g) * 0.2).to(dev)
        solo_ids = torch.cat([C3K.router_topk_renorm_cuda(l_rand[i : i + 1], b_rand, k)[0] for i in range(16)], dim=0)
        solo_wts = torch.cat([C3K.router_topk_renorm_cuda(l_rand[i : i + 1], b_rand, k)[1] for i in range(16)], dim=0)
        for M in (2, 4, 8, 16, 64, M_big):
            bi, bw = C3K.router_topk_renorm_cuda(l_rand[:M], b_rand, k)
            nchk = min(M, 16)
            assert torch.equal(bi[:nchk], solo_ids[:nchk]), f"topk IDs M=1 != M={M} drift at E={E}"
            assert torch.equal(bw[:nchk], solo_wts[:nchk]), f"topk wts M=1 != M={M} drift at E={E}"

    # 3. End-to-end fused 2-launch router_forward_cuda == gemv(sigmoid=True) -> topk(sigmoid=False) bitwise.
    w128 = (torch.randn((128, 2688), generator=g) * 0.05).to(device=dev, dtype=torch.float32)
    b128 = (torch.randn((128,), generator=g) * 0.1).to(device=dev, dtype=torch.float32)
    x16 = (torch.randn((16, 2688), generator=g) * 0.5).to(device=dev, dtype=torch.bfloat16)
    id_f, wt_f = C3K.router_forward_cuda(x16, w128, b128, k=6)
    id_1, wt_1 = C3K.router_forward_cuda(x16[:1], w128, b128, k=6)
    assert torch.equal(id_f[0], id_1[0]) and torch.equal(wt_f[0], wt_1[0])
    id_s, wt_s = C3K.router_topk_renorm_cuda(C3K.router_gemv_cuda(x16, w128, apply_sigmoid=False), b128, 6, apply_sigmoid=True)
    assert torch.equal(id_f, id_s) and torch.equal(wt_f, wt_s)


if __name__ == "__main__":
    from scriptmode import run_pytest
    run_pytest(__file__)
