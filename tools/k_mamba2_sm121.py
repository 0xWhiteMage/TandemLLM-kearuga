"""SM121a Mamba-2 selective state-space CUDA kernels and `MixMamba2` hook adapter for Cascade-3.

Provides 5 CUDA kernel primitives + a drop-in `Mamba2SM121Kernels` object matching
`engine/methods/ops/mix_mamba2.py`'s `kernels=` hook interface:
  1. `mamba2_conv_dyn_multi`: 1-launch packed `Ptr8` causal conv1d + bias + SiLU + FP32 `dt`
     across `E=1..8` lanes (in-place register-snapshot shift when `write=True`, verify record
     capture when `write=False`). Reads `[z | xBC | dt]` strictly by logical offsets (`I`, `I+CD`).
  2. `mamba2_ssm_walk_multi`: persistent register-resident FP32 selective SSM walk (`N=128` in
     registers, `BD=16/8`, `grid=(H, D/BD, E)`, 0-bit row-invariant across `M=1..64` chains & trees).
  3. `mamba2_commit_layers_multi` (+ `mamba2_commit_indexed`): TRUE 1-launch multi-layer (`L<=32`)
     x multi-lane (`E<=8`) fused `S` + `conv_state` commit using by-value `M2Layers32`/`Ptr8`/`Int8`/`Path8x32`
     (0-bit identical to verify, zero H2D staging, 100% CUDA-Graph safe).
  4. `mamba2_chunk_ssd` (+ `mamba2_chunk_ssd_fused`): numerically stable `128`-token chunked SSD
     prefill with FP32 log-decay, explicit `dt=0.0` tail masking after softplus, zero `repeat_interleave`,
     batched Tensor-Core matmuls, FP32 boundary states, and single-launch persistent state scan.
  5. `mamba2_gated_rmsnorm`: dedicated SM121a 512-ch grouped gate-before-RMSNorm (`grid=(M, G)`,
     `block=(256)`, 2 elements/thread in FP32 registers, zero-copy strided `z` reads, `M=1..64` invariant).
"""

from __future__ import annotations

import functools
import os
import sys

import torch

from tools import gpu as _gpu


def _ensure_toolchain_on_path() -> None:
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep) if cur else []
    for d in (
        os.path.dirname(sys.executable),
        os.path.dirname(os.path.realpath(sys.executable)),
        "/usr/local/cuda/bin",
    ):
        if d and os.path.isdir(d) and d not in parts:
            parts.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(parts)


@functools.lru_cache(maxsize=1)
def _cuda_ext():
    """Compile and cache `tools/csrc/k_mamba2_sm121/mamba2.{cu,cpp}` for SM121a."""
    _ensure_toolchain_on_path()
    from engine import native_build as nb

    cu = nb.source(__file__, "mamba2.cu")
    cpp = nb.source(__file__, "mamba2.cpp")
    tag = nb.tag(cpp, cu)
    return nb.load(
        f"mamba2_sm121_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[cu],
        functions=[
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
        ],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("fn_seq_kernels")],
        verbose=False,
    )


def _as_unit_stride_2d(t: torch.Tensor) -> torch.Tensor:
    return t if (t.dim() == 2 and t.stride(1) == 1) else t.contiguous()


def mamba2_conv_dyn_multi(
    proj_or_xbc: torch.Tensor,
    wc: torch.Tensor,
    cb: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_states: list[torch.Tensor],
    srcs: list[torch.Tensor],
    out_ys: list[torch.Tensor],
    out_dts: list[torch.Tensor],
    M: int,
    *,
    I: int = 0,
    conv_dim: int = 0,
    H: int = 0,
    dt_raw: torch.Tensor | None = None,
    out_xs: list[torch.Tensor] | None = None,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    write: bool = False,
) -> None:
    """1-launch packed `Ptr8` causal conv1d + bias + SiLU + FP32 `dt` across `E=1..8` lanes.

    When `dt_raw is None`, reads `[xBC | dt]` from packed `proj_or_xbc [E*M, >= I + conv_dim + H]`
    strictly via explicit logical offsets `I`, `I + conv_dim`, `I + conv_dim + H` (never negative indexing).
    When `dt_raw` is supplied, reads `xbc` directly from `proj_or_xbc` and `dt_raw` separately.
    """
    if M <= 0:
        return
    CD = int(conv_dim) if conv_dim > 0 else int(wc.shape[0])
    Hh = int(H) if H > 0 else int(dt_bias.numel())
    if dt_raw is None:
        xbc_all = _as_unit_stride_2d(proj_or_xbc[:, I : I + CD])
        dt_raw_all = _as_unit_stride_2d(proj_or_xbc[:, I + CD : I + CD + Hh])
    else:
        xbc_all = _as_unit_stride_2d(proj_or_xbc[:, :CD])
        dt_raw_all = _as_unit_stride_2d(dt_raw[:, :Hh])

    wcc = wc if wc.is_contiguous() else wc.contiguous()
    cbc = cb if cb.is_contiguous() else cb.contiguous()
    dtbc = dt_bias if (dt_bias.dtype == torch.float32 and dt_bias.is_contiguous()) else dt_bias.float().contiguous()
    srccs = [s if (s.dtype == torch.int32 and s.stride(1) == 1) else s.to(torch.int32).contiguous() for s in srcs]
    save_x = (not write) and (out_xs is not None)
    ext = _cuda_ext()
    ext.mamba2_conv_dyn_multi_cuda(
        xbc_all,
        dt_raw_all,
        wcc,
        cbc,
        dtbc,
        conv_states,
        srccs,
        out_ys,
        out_dts,
        out_xs if save_x else [],
        int(M),
        float(dt_limit[0]),
        float(dt_limit[1]),
        bool(save_x),
        bool(write),
    )


def mamba2_ssm_walk_multi(
    ys: list[torch.Tensor],
    dts: list[torch.Tensor],
    A: torch.Tensor,
    d_skip: torch.Tensor,
    Ss: list[torch.Tensor],
    tiles: list[torch.Tensor],
    ctls: list[torch.Tensor],
    out_all: torch.Tensor,
    M: int,
    G: int,
    *,
    write: bool = False,
) -> torch.Tensor:
    """Persistent register-resident FP32 selective SSM walk (`N=128`, `E=1..8`, `M=1..64` invariant)."""
    if M <= 0:
        return out_all
    Ac = A if (A.dtype == torch.float32 and A.is_contiguous()) else A.float().contiguous()
    dsc = d_skip if (d_skip.dtype == torch.float32 and d_skip.is_contiguous()) else d_skip.float().contiguous()
    ctlcs = [c if (c.dtype == torch.int32 and c.is_contiguous()) else c.to(torch.int32).contiguous() for c in ctls]
    ext = _cuda_ext()
    ext.mamba2_ssm_walk_multi_cuda(
        ys, dts, Ac, dsc, Ss, tiles, ctlcs, out_all, int(M), int(G), bool(write)
    )
    return out_all


def mamba2_commit_indexed(
    rec_x: torch.Tensor,
    rec_y: torch.Tensor,
    rec_dt: torch.Tensor,
    idx: torch.Tensor,
    S: torch.Tensor,
    conv_st: torch.Tensor,
    A: torch.Tensor,
    n: int,
    H: int,
    D: int,
    N: int,
    G: int,
    S_taps: int,
) -> None:
    """Single-launch CUDA-Graph-safe indexed commit of persistent `S` and `conv_st` along `idx[:n]`."""
    n = int(n)
    if n <= 0:
        return
    if (
        S.is_cuda
        and N == 128
        and (D % 8) == 0
        and 1 <= S_taps <= 4
        and rec_x.dtype == torch.bfloat16
        and rec_y.dtype == torch.bfloat16
        and conv_st.dtype == torch.bfloat16
    ):
        idx64 = idx if (idx.dtype == torch.int64 and idx.is_contiguous()) else idx.to(torch.int64).contiguous()
        Ac = A if (A.dtype == torch.float32 and A.is_contiguous()) else A.float().contiguous()
        ry = rec_y if (rec_y.stride(1) == 1 and (rec_y.stride(0) % 4) == 0) else rec_y.contiguous()
        rx = rec_x if rec_x.stride(1) == 1 else rec_x.contiguous()
        rdt = rec_dt if (rec_dt.dtype == torch.float32 and rec_dt.stride(1) == 1) else rec_dt.float().contiguous()
        _cuda_ext().mamba2_commit_indexed_cuda(rx, ry, rdt, idx64, S, conv_st, Ac, int(G), n)
        return

    # Reference fallback for non-CUDA or non-N128 shapes.
    idx_n = idx[:n]
    conv_2d = conv_st[0]
    picked_xbc = rec_x.index_select(0, idx_n).transpose(0, 1)
    conv_2d.copy_(torch.cat([conv_2d, picked_xbc], dim=1)[:, -S_taps:])
    I = H * D
    GN = G * N
    rep = H // G
    S_cur = S[0]
    for j in range(n):
        ij = idx_n[j : j + 1]
        xbc_j = rec_y.index_select(0, ij)[0]
        dt_j = rec_dt.index_select(0, ij)[0]
        S_g = S_cur.view(G, rep, D, N)
        dA = torch.exp(dt_j * A).view(G, rep, 1, 1)
        x_j = xbc_j[:I].float().view(H, D)
        dx = (dt_j[:, None] * x_j).view(G, rep, D, 1)
        B_g = xbc_j[I : I + GN].float().view(G, 1, 1, N)
        S_cur = (S_g * dA + dx * B_g).view(H, D, N)
    S[0].copy_(S_cur)


def mamba2_commit_layers_multi(
    rec_ys: list[torch.Tensor],
    rec_dts: list[torch.Tensor],
    rec_xs: list[torch.Tensor],
    Ss: list[torch.Tensor],
    convs: list[torch.Tensor],
    As: list[torch.Tensor],
    paths: list[list[int]],
    L: int,
    E: int,
    G: int,
) -> None:
    """TRUE 1-launch multi-layer (`L<=32`) x multi-lane (`E<=8`) fused `S` + `conv_state` commit."""
    _cuda_ext().mamba2_commit_layers_multi_cuda(
        rec_ys, rec_dts, rec_xs, Ss, convs, As, paths, int(L), int(E), int(G)
    )


def _ssd_core_cuda(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_pack: torch.Tensor,
    C_pack: torch.Tensor,
    S0: torch.Tensor,
    *,
    G: int,
    chunk_size: int = 128,
    d_skip: torch.Tensor | None = None,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Core SM121a chunked SSD using zero-`repeat_interleave` batched GEMMs & FP32 boundary states."""
    T, H, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    N = int(B_pack.shape[3])
    rep = H // G
    Q = int(chunk_size)
    nc = (T + Q - 1) // Q
    dev = x.device
    ext = _cuda_ext()

    xc = x if x.is_contiguous() else x.contiguous()
    dtc = dt if (dt.dtype == torch.float32 and dt.is_contiguous()) else dt.float().contiguous()
    Ac = A if (A.dtype == torch.float32 and A.is_contiguous()) else A.float().contiguous()
    S0c = S0 if (S0.dtype == torch.float32 and S0.is_contiguous()) else S0.float().contiguous()

    acum = torch.empty((nc, G, rep, Q), dtype=torch.float32, device=dev)
    exp_acum = torch.empty((nc, G, rep, Q), dtype=torch.float32, device=dev)
    tot_decay = torch.empty((nc, H), dtype=torch.float32, device=dev)
    xdt = torch.empty((nc, G, rep, Q, D), dtype=torch.float32, device=dev)
    xdt_dec_T = torch.empty((nc, G, rep, D, Q), dtype=torch.float32, device=dev)
    ext.mamba2_ssd_prep_cuda(xc, dtc, Ac, acum, exp_acum, tot_decay, xdt, xdt_dec_T, int(G), Q)

    # GEMM 1: CB = C @ B^T per (chunk, group) -- zero repeat_interleave!
    B_bmm = B_pack.view(nc * G, Q, N)
    C_bmm = C_pack.view(nc * G, Q, N)
    CB = torch.bmm(C_bmm, B_bmm.transpose(1, 2))  # [nc*G, Q, Q] fp32

    # Fused causal lower-triangular log-decay mask: Mx[c,g,r,i,j] = CB[c,g,i,j] * exp(acum[i]-acum[j]).
    Mx = torch.empty((nc, G, rep, Q, Q), dtype=torch.float32, device=dev)
    ext.mamba2_ssd_mask_cb_cuda(CB, acum, Mx)

    # GEMM 2: y_intra = Mx @ xdt ([nc*H, Q, Q] @ [nc*H, Q, D] -> [nc*H, Q, D]).
    y_intra = torch.bmm(Mx.view(nc * H, Q, Q), xdt.view(nc * H, Q, D)).view(nc, G, rep, Q, D)

    # GEMM 3: chunk_states = xdt_dec^T @ B ([nc*G, rep*D, Q] @ [nc*G, Q, N] -> [nc*G, rep*D, N]) -- zero repeat!
    chunk_states = torch.bmm(xdt_dec_T.view(nc * G, rep * D, Q), B_bmm).view(nc, H, D, N)

    # Single-launch persistent-register FP32 boundary state scan across all chunks.
    S_in = torch.empty((nc, H, D, N), dtype=torch.float32, device=dev)
    S_final = torch.empty((H, D, N), dtype=torch.float32, device=dev)
    ext.mamba2_ssd_state_scan_cuda(S0c, chunk_states, tot_decay, S_in, S_final)

    # GEMM 4: y_inter = C @ S_in^T ([nc*G, Q, N] @ [nc*G, N, rep*D] -> [nc*G, Q, rep*D]) -- zero repeat!
    y_inter = torch.bmm(C_bmm, S_in.view(nc * G, rep * D, N).transpose(1, 2)).view(nc, G, Q, rep, D)

    if out_bf16:
        assert d_skip is not None
        dsc = d_skip if (d_skip.dtype == torch.float32 and d_skip.is_contiguous()) else d_skip.float().contiguous()
        y_out = torch.empty((T, H * D), dtype=torch.bfloat16, device=dev)
        ext.mamba2_ssd_epilogue_skip_bf16_cuda(y_intra, y_inter, exp_acum, xc, dsc, y_out, T)
        return y_out, S_final

    y_out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ext.mamba2_ssd_epilogue_f32_cuda(y_intra, y_inter, exp_acum, y_out, T)
    return y_out, S_final


def _ssd_core_bf16_cuda(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_pack_bf16: torch.Tensor,
    C_pack_bf16: torch.Tensor,
    S0: torch.Tensor,
    *,
    G: int,
    chunk_size: int = 128,
    d_skip: torch.Tensor | None = None,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixed-precision BF16 Tensor-Core chunked SSD with exact FP32 decay & FP32 boundary state scan."""
    T, H, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    N = int(B_pack_bf16.shape[3])
    rep = H // G
    Q = int(chunk_size)
    nc = (T + Q - 1) // Q
    dev = x.device
    ext = _cuda_ext()

    xc = x if x.is_contiguous() else x.contiguous()
    dtc = dt if (dt.dtype == torch.float32 and dt.is_contiguous()) else dt.float().contiguous()
    Ac = A if (A.dtype == torch.float32 and A.is_contiguous()) else A.float().contiguous()
    S0c = S0 if (S0.dtype == torch.float32 and S0.is_contiguous()) else S0.float().contiguous()

    acum = torch.empty((nc, G, rep, Q), dtype=torch.float32, device=dev)
    exp_acum = torch.empty((nc, G, rep, Q), dtype=torch.float32, device=dev)
    tot_decay = torch.empty((nc, H), dtype=torch.float32, device=dev)
    xdt_bf16 = torch.empty((nc, G, rep, Q, D), dtype=torch.bfloat16, device=dev)
    xdt_dec_T_bf16 = torch.empty((nc, G, rep, D, Q), dtype=torch.bfloat16, device=dev)
    ext.mamba2_ssd_prep_bf16_cuda(xc, dtc, Ac, acum, exp_acum, tot_decay, xdt_bf16, xdt_dec_T_bf16, int(G), Q)

    # GEMM 1 (BF16 Tensor Cores): CB = C @ B^T per (chunk, group) -- zero repeat_interleave!
    B_bmm = B_pack_bf16.view(nc * G, Q, N)
    C_bmm = C_pack_bf16.view(nc * G, Q, N)
    CB_bf16 = torch.bmm(C_bmm, B_bmm.transpose(1, 2))  # [nc*G, Q, Q] bf16

    # Fused causal lower-triangular FP32 log-decay mask -> BF16 Mx.
    Mx_bf16 = torch.empty((nc, G, rep, Q, Q), dtype=torch.bfloat16, device=dev)
    ext.mamba2_ssd_mask_cb_bf16_cuda(CB_bf16, acum, Mx_bf16)
    del CB_bf16, acum

    # GEMM 2 (BF16 Tensor Cores): y_intra = Mx @ xdt.
    y_intra_bf16 = torch.bmm(Mx_bf16.view(nc * H, Q, Q), xdt_bf16.view(nc * H, Q, D)).view(nc, G, rep, Q, D)
    del Mx_bf16, xdt_bf16

    # GEMM 3 (BF16 Tensor Cores): chunk_states = xdt_dec^T @ B -- zero repeat_interleave!
    chunk_states_bf16 = torch.bmm(xdt_dec_T_bf16.view(nc * G, rep * D, Q), B_bmm).view(nc, H, D, N)
    del xdt_dec_T_bf16

    # Single-launch persistent-register EXACT FP32 boundary state scan -> FP32 S_final, BF16 S_in.
    S_in_bf16 = torch.empty((nc, H, D, N), dtype=torch.bfloat16, device=dev)
    S_final = torch.empty((H, D, N), dtype=torch.float32, device=dev)
    ext.mamba2_ssd_state_scan_bf16_cuda(S0c, chunk_states_bf16, tot_decay, S_in_bf16, S_final)
    del chunk_states_bf16, tot_decay

    # GEMM 4 (BF16 Tensor Cores): y_inter = C @ S_in^T -- zero repeat_interleave!
    y_inter_bf16 = torch.bmm(C_bmm, S_in_bf16.view(nc * G, rep * D, N).transpose(1, 2)).view(nc, G, Q, rep, D)
    del S_in_bf16

    if out_bf16:
        assert d_skip is not None
        dsc = d_skip if (d_skip.dtype == torch.float32 and d_skip.is_contiguous()) else d_skip.float().contiguous()
        y_out = torch.empty((T, H * D), dtype=torch.bfloat16, device=dev)
        ext.mamba2_ssd_epilogue_bf16_skip_bf16_cuda(y_intra_bf16, y_inter_bf16, exp_acum, xc, dsc, y_out, T)
        return y_out, S_final

    y_out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ext.mamba2_ssd_epilogue_bf16_to_f32_cuda(y_intra_bf16, y_inter_bf16, exp_acum, y_out, T)
    return y_out, S_final


def mamba2_chunk_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    S0: torch.Tensor,
    *,
    chunk_size: int = 128,
    d_skip: torch.Tensor | None = None,
    out_bf16: bool = False,
    bf16_bmm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable 128-token chunked SSD prefill (`(y, S_final)`).

    Matches `MixMamba2`'s `chunk_ssd(x_f32, dt, A, B_f32, C_f32, S0, chunk_size=Q)` hook contract
    when `out_bf16=False`, and optionally fuses `+ d_skip * x -> bf16` when `out_bf16=True`.
    Uses BF16 Tensor-Core GEMMs with exact FP32 decay & FP32 boundary state scan by default on CUDA
    (`bf16_bmm=True`); pass `bf16_bmm=False` for pure IEEE FP32 GEMMs.
    Falls back cleanly to `engine.methods.ops.mix_mamba2.ssd_chunked` on CPU or unsupported `Q`.
    """
    T, H, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    G, N = int(B.shape[1]), int(B.shape[2])
    Q = int(chunk_size)
    if T == 0:
        if out_bf16:
            return x.new_empty((0, H * D), dtype=torch.bfloat16), S0.float().clone()
        return x.new_empty((0, H, D), dtype=torch.float32), S0.float().clone()

    if not (x.is_cuda and 1 <= Q <= 256 and (D * N) % 4 == 0 and H % G == 0):
        from engine.methods.ops.mix_mamba2 import ssd_chunked

        y_ssm, S_final = ssd_chunked(x.float(), dt.float(), A.float(), B.float(), C.float(), S0.float(), chunk_size=Q)
        if out_bf16 and d_skip is not None:
            y_bf = (y_ssm + d_skip.float()[None, :, None] * x.float()).reshape(T, H * D).to(torch.bfloat16)
            return y_bf, S_final
        return y_ssm, S_final

    nc = (T + Q - 1) // Q
    Bc = B if B.is_contiguous() else B.contiguous()
    Cc = C if C.is_contiguous() else C.contiguous()
    if bf16_bmm:
        B_pack_bf16 = torch.empty((nc, G, Q, N), dtype=torch.bfloat16, device=x.device)
        C_pack_bf16 = torch.empty((nc, G, Q, N), dtype=torch.bfloat16, device=x.device)
        _cuda_ext().mamba2_ssd_pack_bc_bf16_cuda(Bc, Cc, B_pack_bf16, C_pack_bf16, Q)
        return _ssd_core_bf16_cuda(
            x, dt, A, B_pack_bf16, C_pack_bf16, S0, G=G, chunk_size=Q, d_skip=d_skip, out_bf16=out_bf16
        )

    B_pack = torch.empty((nc, G, Q, N), dtype=torch.float32, device=x.device)
    C_pack = torch.empty((nc, G, Q, N), dtype=torch.float32, device=x.device)
    _cuda_ext().mamba2_ssd_pack_bc_cuda(Bc, Cc, B_pack, C_pack, Q)
    return _ssd_core_cuda(
        x, dt, A, B_pack, C_pack, S0, G=G, chunk_size=Q, d_skip=d_skip, out_bf16=out_bf16
    )


def mamba2_chunk_ssd_fused(
    proj: torch.Tensor,
    conv_st: torch.Tensor,
    S0: torch.Tensor,
    wc: torch.Tensor,
    cb: torch.Tensor,
    A: torch.Tensor,
    d_skip: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    H: int = 64,
    D: int = 64,
    N: int = 128,
    G: int = 8,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    chunk_size: int = 128,
    bf16_bmm: bool = True,
) -> torch.Tensor:
    """End-to-end fused prefill core: tiled conv1d + bias + SiLU + conv_st shift + dt + chunked SSD + D-skip.

    Reads `[z | xBC | dt]` from `proj [T, >= I + CD + H]` using explicit logical offsets,
    updates `conv_st [1, CD, S_taps]` and `S0 [1, H, D, N]` (or `[H, D, N]`) in place,
    and returns BF16 `y [T, H * D]`.
    """
    T = int(proj.shape[0])
    I = H * D
    GN = G * N
    CD = I + 2 * GN
    Q = int(chunk_size)
    if T == 0:
        return proj.new_empty((0, I), dtype=torch.bfloat16)

    S_3d = S0[0] if S0.dim() == 4 else S0
    xbc_raw = _as_unit_stride_2d(proj[:, I : I + CD])
    dt_raw = _as_unit_stride_2d(proj[:, I + CD : I + CD + H])
    S_taps = int(wc.shape[1]) - 1

    if not (
        proj.is_cuda
        and proj.dtype == torch.bfloat16
        and wc.dtype == torch.bfloat16
        and cb.dtype == torch.bfloat16
        and conv_st.dtype == torch.bfloat16
        and 1 <= S_taps <= 4
        and 1 <= Q <= 256
        and (D * N) % 4 == 0
    ):
        import torch.nn.functional as F
        from engine.methods.ops.mix_mamba2 import _compute_dt, ssd_chunked

        c2 = conv_st[0] if conv_st.dim() == 3 else conv_st
        win = torch.cat([c2, xbc_raw.transpose(0, 1)], dim=1)
        conv_out = F.conv1d(win.float().unsqueeze(0), wc.float().unsqueeze(1), cb.float(), groups=CD)[0].transpose(0, 1)
        xbc_act = F.silu(conv_out).to(torch.bfloat16)
        c2.copy_(win[:, -S_taps:])
        dt = _compute_dt(dt_raw, dt_bias.float(), float(dt_limit[0]), float(dt_limit[1]))
        x_f = xbc_act[:, :I].float().view(T, H, D)
        B_f = xbc_act[:, I : I + GN].float().view(T, G, N)
        C_f = xbc_act[:, I + GN : I + 2 * GN].float().view(T, G, N)
        y_ssm, S_final = ssd_chunked(x_f, dt, A.float(), B_f, C_f, S_3d.float(), chunk_size=Q)
        S_3d.copy_(S_final)
        return (y_ssm + d_skip.float()[None, :, None] * x_f).reshape(T, I).to(torch.bfloat16)

    nc = (T + Q - 1) // Q
    dev = proj.device
    wcc = wc if wc.is_contiguous() else wc.contiguous()
    cbc = cb if cb.is_contiguous() else cb.contiguous()
    dtbc = dt_bias if (dt_bias.dtype == torch.float32 and dt_bias.is_contiguous()) else dt_bias.float().contiguous()
    cst = conv_st if conv_st.dim() == 3 else conv_st.unsqueeze(0)

    x_bf16 = torch.empty((T, H, D), dtype=torch.bfloat16, device=dev)
    dt_f32 = torch.empty((T, H), dtype=torch.float32, device=dev)

    if bf16_bmm:
        B_pack_bf16 = torch.empty((nc, G, Q, N), dtype=torch.bfloat16, device=dev)
        C_pack_bf16 = torch.empty((nc, G, Q, N), dtype=torch.bfloat16, device=dev)
        _cuda_ext().mamba2_chunk_conv_dyn_bf16_cuda(
            xbc_raw,
            dt_raw,
            cst,
            wcc,
            cbc,
            dtbc,
            x_bf16,
            B_pack_bf16,
            C_pack_bf16,
            dt_f32,
            int(H),
            int(D),
            int(N),
            int(G),
            Q,
            float(dt_limit[0]),
            float(dt_limit[1]),
        )
        y_bf, S_final = _ssd_core_bf16_cuda(
            x_bf16, dt_f32, A, B_pack_bf16, C_pack_bf16, S_3d, G=G, chunk_size=Q, d_skip=d_skip, out_bf16=True
        )
        S_3d.copy_(S_final)
        return y_bf

    B_pack = torch.empty((nc, G, Q, N), dtype=torch.float32, device=dev)
    C_pack = torch.empty((nc, G, Q, N), dtype=torch.float32, device=dev)
    _cuda_ext().mamba2_chunk_conv_dyn_cuda(
        xbc_raw,
        dt_raw,
        cst,
        wcc,
        cbc,
        dtbc,
        x_bf16,
        B_pack,
        C_pack,
        dt_f32,
        int(H),
        int(D),
        int(N),
        int(G),
        Q,
        float(dt_limit[0]),
        float(dt_limit[1]),
    )
    y_bf, S_final = _ssd_core_cuda(
        x_bf16, dt_f32, A, B_pack, C_pack, S_3d, G=G, chunk_size=Q, d_skip=d_skip, out_bf16=True
    )
    S_3d.copy_(S_final)
    return y_bf


def mamba2_gated_rmsnorm(
    o: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-5,
    sigmoid: bool = False,
    *,
    group_size: int = 512,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM121a grouped gate-before-RMSNorm: `rmsnorm_grouped(FP32(o) * act(FP32(z)), eps) * w -> bf16`.

    Fast register-resident 512-ch path (`grid=(M, G), block=(256)`, 2 elements/thread) accepts
    strided `z` views (e.g., `proj[:, :I]`) with zero copy and strict `M=1..64` bitwise invariance.
    """
    orig_shape = o.shape
    M = int(orig_shape[0])
    gs = int(group_size)
    if M == 0:
        return o.new_empty(orig_shape) if out is None else out.reshape(orig_shape)

    if not (o.is_cuda and o.dtype == torch.bfloat16 and z.is_cuda and z.dtype == torch.bfloat16):
        from engine.methods.ops.norm_gated import gated_reference

        y = gated_reference(o, z, w, float(eps), bool(sigmoid), norm_before_gate=False, group_size=gs)
        return y if out is None else out.copy_(y)

    o2 = o.view(M, -1) if (o.dim() == 2 and o.stride(1) == 1) else o.reshape(M, -1).contiguous()
    z2 = z.view(M, -1) if (z.dim() == 2 and z.stride(1) == 1) else z.reshape(M, -1).contiguous()
    D = int(o2.shape[1])
    if D % gs != 0:
        raise ValueError(f"group_size {gs} does not divide total dim {D}")
    wc = w.reshape(-1)
    if not wc.is_contiguous():
        wc = wc.contiguous()
    if wc.dtype not in (torch.bfloat16, torch.float32):
        wc = wc.float().contiguous()
    out2 = out.reshape(M, D) if (out is not None and out.stride(-1) == 1) else torch.empty((M, D), dtype=torch.bfloat16, device=o.device)

    _cuda_ext().mamba2_gated_rmsnorm_cuda(o2, z2, wc, out2, float(eps), gs, bool(sigmoid))
    if out is not None and out2.data_ptr() != out.data_ptr():
        out.reshape(M, D).copy_(out2)
        return out
    return out2.reshape(orig_shape)


class Mamba2SM121Kernels:
    """Drop-in SM121a CUDA kernel bundle matching `engine/methods/ops/mix_mamba2.py`'s `kernels=` contract.

    Exposes:
      - `verify_multi(...) -> bool`
      - `rows_step(...) -> torch.Tensor`
      - `commit_step(...) -> None`
      - `commit_layers_multi(ops, entries) -> bool`
      - `chunk_ssd(x_f32, dt, A, B_f32, C_f32, S0, chunk_size=128) -> (y_ssm, S_final)`
      - `gated_norm(o, z, w, eps, sigmoid=False) -> torch.Tensor`
      - `gated_norm_chunk(o, z, w, eps, sigmoid=False) -> torch.Tensor`
    """

    def __init__(self, *, n_groups: int = 8, group_size: int | None = None, bf16_bmm: bool = True):
        self.n_groups = int(n_groups)
        self.group_size = None if group_size is None else int(group_size)
        self.bf16_bmm = bool(bf16_bmm)

    def _resolve_group_size(self, total_dim: int) -> int:
        if self.group_size is not None:
            return self.group_size
        if total_dim % self.n_groups == 0:
            return total_dim // self.n_groups
        return total_dim

    def gated_norm(
        self,
        o: torch.Tensor,
        z: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        sigmoid: bool = False,
    ) -> torch.Tensor:
        D = int(o.numel() // max(1, o.shape[0])) if o.shape[0] > 0 else int(w.numel())
        return mamba2_gated_rmsnorm(
            o, z, w, eps=float(eps), sigmoid=bool(sigmoid), group_size=self._resolve_group_size(D)
        )

    def gated_norm_chunk(
        self,
        o: torch.Tensor,
        z: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        sigmoid: bool = False,
    ) -> torch.Tensor:
        return self.gated_norm(o, z, w, eps, sigmoid)

    def verify_multi(
        self,
        proj: torch.Tensor,
        y_all: torch.Tensor,
        parts,
        *,
        wc: torch.Tensor,
        cb: torch.Tensor,
        A: torch.Tensor,
        d_skip: torch.Tensor,
        dt_bias: torch.Tensor,
        dt_limit: tuple[float, float],
        H: int,
        D: int,
        N: int,
        G: int,
        S_taps: int,
        S_name: str,
        conv_name: str,
        tiles_name: str,
        rx: str,
        ry: str,
        rdt: str,
        src_col: str,
        ctl_col: str,
        write: bool,
    ) -> bool:
        E = len(parts)
        if not (1 <= E <= 8):
            return False
        m = int(parts[0].M)
        if m == 0 and all(int(p.M) == 0 for p in parts):
            return True
        if m <= 0 or any(int(p.M) != m for p in parts):
            return False
        if not (
            proj.is_cuda
            and proj.dtype == torch.bfloat16
            and proj.stride(1) == 1
            and y_all.is_cuda
            and y_all.dtype == torch.bfloat16
            and y_all.stride(1) == 1
            and wc.dtype == torch.bfloat16
            and cb.dtype == torch.bfloat16
            and N == 128
            and (D % 8) == 0
            and 1 <= S_taps <= 4
            and (H % G) == 0
        ):
            return False
        # Verify packed contiguous lane slices `[e*m : (e+1)*m]`.
        for e, p in enumerate(parts):
            sl = p.sl
            if sl.start != e * m or sl.stop != (e + 1) * m or sl.step not in (None, 1):
                return False

        I = H * D
        CD = I + 2 * G * N
        if proj.shape[1] < I + CD + H or (CD % 4) != 0:
            return False

        conv_states = [p.state[conv_name] for p in parts]
        if any(cs.dtype != torch.bfloat16 for cs in conv_states):
            return False
        srcs = [p.d[src_col] for p in parts]
        Ss = [p.state[S_name] for p in parts]
        tiles = [p.rb["scratch"][tiles_name] for p in parts]
        ctls = [p.d[ctl_col] for p in parts]

        has_rec_bufs = all(
            p.rb is not None
            and "scratch" in p.rb
            and ry in p.rb["scratch"]
            and rdt in p.rb["scratch"]
            and p.rb["scratch"][ry].shape[0] >= m
            and p.rb["scratch"][rdt].shape[0] >= m
            for p in parts
        )
        if not write:
            if not (has_rec_bufs and all(rx in p.rb["scratch"] and p.rb["scratch"][rx].shape[0] >= m for p in parts)):
                return False
            out_ys = [p.rb["scratch"][ry] for p in parts]
            out_dts = [p.rb["scratch"][rdt] for p in parts]
            out_xs = [p.rb["scratch"][rx] for p in parts]
        elif has_rec_bufs:
            # Reuse scratch buffers with zero temporary allocation (100% CUDA-Graph safe).
            out_ys = [p.rb["scratch"][ry] for p in parts]
            out_dts = [p.rb["scratch"][rdt] for p in parts]
            out_xs = None
        else:
            tmp_y = torch.empty((E, m, CD), dtype=torch.bfloat16, device=proj.device)
            tmp_dt = torch.empty((E, m, H), dtype=torch.float32, device=proj.device)
            out_ys = [tmp_y[e] for e in range(E)]
            out_dts = [tmp_dt[e] for e in range(E)]
            out_xs = None

        mamba2_conv_dyn_multi(
            proj,
            wc,
            cb,
            dt_bias,
            conv_states,
            srcs,
            out_ys,
            out_dts,
            m,
            I=I,
            conv_dim=CD,
            H=H,
            out_xs=out_xs,
            dt_limit=dt_limit,
            write=write,
        )
        mamba2_ssm_walk_multi(out_ys, out_dts, A, d_skip, Ss, tiles, ctls, y_all, m, G, write=write)
        return True

    def rows_step(
        self,
        xbc_raw: torch.Tensor,
        dt_raw: torch.Tensor,
        conv_st: torch.Tensor,
        S: torch.Tensor,
        tiles: torch.Tensor,
        csrc: torch.Tensor,
        ctl: torch.Tensor,
        wc: torch.Tensor,
        cb: torch.Tensor,
        A: torch.Tensor,
        d_skip: torch.Tensor,
        dt_bias: torch.Tensor,
        dt_limit: tuple[float, float],
        H: int,
        D: int,
        N: int,
        G: int,
        S_taps: int,
        *,
        rec_x: torch.Tensor | None = None,
        rec_y: torch.Tensor | None = None,
        rec_dt: torch.Tensor | None = None,
        write: bool = False,
    ) -> torch.Tensor:
        """Single-lane fallback hook for non-uniform multi-lane batches or `E > 8`."""
        m = int(xbc_raw.shape[0])
        I = H * D
        CD = I + 2 * G * N
        if m == 0:
            return xbc_raw.new_empty((0, I), dtype=torch.bfloat16)

        if not (
            xbc_raw.is_cuda
            and xbc_raw.dtype == torch.bfloat16
            and wc.dtype == torch.bfloat16
            and cb.dtype == torch.bfloat16
            and conv_st.dtype == torch.bfloat16
            and N == 128
            and (D % 8) == 0
            and 1 <= S_taps <= 4
        ):
            from engine.methods.ops.mix_mamba2 import _compute_dt, _conv_rows_ref, _ssm_rows_ref

            xbc_act = _conv_rows_ref(xbc_raw, conv_st[0], wc, cb, csrc, S_taps, xbc_raw.dtype, write)
            dt = _compute_dt(dt_raw, dt_bias, float(dt_limit[0]), float(dt_limit[1]))
            if not write:
                if rec_x is not None:
                    rec_x.copy_(xbc_raw)
                if rec_y is not None:
                    rec_y.copy_(xbc_act)
                if rec_dt is not None:
                    rec_dt.copy_(dt)
            return _ssm_rows_ref(xbc_act, dt, S[0], tiles, ctl, A, d_skip, H, D, N, G, xbc_raw.dtype, write=write)

        oy = rec_y if rec_y is not None else torch.empty((m, CD), dtype=torch.bfloat16, device=xbc_raw.device)
        odt = rec_dt if rec_dt is not None else torch.empty((m, H), dtype=torch.float32, device=xbc_raw.device)
        oxs = [rec_x] if ((not write) and rec_x is not None) else None
        out = torch.empty((m, I), dtype=torch.bfloat16, device=xbc_raw.device)
        mamba2_conv_dyn_multi(
            xbc_raw,
            wc,
            cb,
            dt_bias,
            [conv_st],
            [csrc],
            [oy],
            [odt],
            m,
            conv_dim=CD,
            H=H,
            dt_raw=dt_raw,
            out_xs=oxs,
            dt_limit=dt_limit,
            write=write,
        )
        mamba2_ssm_walk_multi([oy], [odt], A, d_skip, [S], [tiles], [ctl], out, m, G, write=write)
        return out

    def commit_step(
        self,
        rec_x: torch.Tensor,
        rec_y: torch.Tensor,
        rec_dt: torch.Tensor,
        idx: torch.Tensor,
        S: torch.Tensor,
        conv_st: torch.Tensor,
        A: torch.Tensor,
        n: int,
        H: int,
        D: int,
        N: int,
        G: int,
        S_taps: int,
    ) -> None:
        mamba2_commit_indexed(rec_x, rec_y, rec_dt, idx, S, conv_st, A, n, H, D, N, G, S_taps)

    def can_commit_layers_multi(self, ops: list, entries: list[tuple]) -> bool:
        """Preflight check matching every precondition of `commit_layers_multi` without mutating state."""
        if not ops or not entries or len(entries) > 8:
            return False
        st0 = entries[0][0]
        if not st0[ops[0].S_name].is_cuda:
            return False
        for op in ops:
            if op.kernels is not self:
                return False
            if not (
                op.N == 128
                and (op.D % 8) == 0
                and 1 <= op.S_taps <= 4
                and (op.conv_dim % 4) == 0
                and op.dtype == torch.bfloat16
                and op.A.is_cuda
                and op.A.dtype == torch.float32
                and op.A.is_contiguous()
            ):
                return False
        paths = [[int(r) for r in path] for _, _, path in entries]
        if any(len(p) > 32 or any(r < 0 or r >= 256 for r in p) for p in paths):
            return False

        groups: dict[tuple, list] = {}
        for op in ops:
            groups.setdefault((op.H, op.D, op.N, op.G, op.conv_dim, op.S_taps), []).append(op)

        for gops in groups.values():
            ldy = ld_dt = ldx = stride_cc = None
            for op in gops:
                ry, rdt, rx, sn, cn = op.rec_y, op.rec_dt, op.rec_x, op.S_name, op.conv_name
                for (st, rb, _), p in zip(entries, paths):
                    sc = rb["scratch"]
                    t_ry, t_rdt, t_rx = sc[ry], sc[rdt], sc[rx]
                    t_s, t_c = st[sn], st[cn]
                    if not (
                        t_ry.is_cuda and t_rdt.is_cuda and t_rx.is_cuda and t_s.is_cuda and t_c.is_cuda
                        and t_ry.dtype == torch.bfloat16 and t_rx.dtype == torch.bfloat16
                        and t_rdt.dtype == torch.float32 and t_s.dtype == torch.float32
                        and t_c.dtype == torch.bfloat16
                        and t_ry.stride(1) == 1 and t_rdt.stride(1) == 1 and t_rx.stride(1) == 1
                        and t_c.stride(2) == 1 and t_s.is_contiguous()
                    ):
                        return False
                    if ldy is None:
                        ldy, ld_dt, ldx, stride_cc = (
                            t_ry.stride(0), t_rdt.stride(0), t_rx.stride(0), t_c.stride(1)
                        )
                        if (ldy % 4) != 0:
                            return False
                    elif (
                        t_ry.stride(0) != ldy
                        or t_rdt.stride(0) != ld_dt
                        or t_rx.stride(0) != ldx
                        or t_c.stride(1) != stride_cc
                    ):
                        return False
                    if p:
                        cap = min(int(t_rx.shape[0]), int(t_ry.shape[0]), int(t_rdt.shape[0]))
                        if max(p) >= cap:
                            return False
        return True

    def commit_layers_multi_unchecked(self, ops: list, entries: list[tuple]) -> bool:
        """Execute batched multi-layer multi-lane commit after `can_commit_layers_multi` already succeeded."""
        paths = [[int(r) for r in path] for _, _, path in entries]
        E = len(entries)
        groups: dict[tuple, list] = {}
        for op in ops:
            groups.setdefault((op.H, op.D, op.N, op.G, op.conv_dim, op.S_taps), []).append(op)

        for (_, _, _, G, _, _), gops in groups.items():
            rec_ys: list[torch.Tensor] = []
            rec_dts: list[torch.Tensor] = []
            rec_xs: list[torch.Tensor] = []
            Ss: list[torch.Tensor] = []
            convs: list[torch.Tensor] = []
            As: list[torch.Tensor] = []
            for op in gops:
                As.append(op.A)
                ry, rdt, rx, sn, cn = op.rec_y, op.rec_dt, op.rec_x, op.S_name, op.conv_name
                for st, rb, _ in entries:
                    sc = rb["scratch"]
                    rec_ys.append(sc[ry])
                    rec_dts.append(sc[rdt])
                    rec_xs.append(sc[rx])
                    Ss.append(st[sn])
                    convs.append(st[cn])
            mamba2_commit_layers_multi(rec_ys, rec_dts, rec_xs, Ss, convs, As, paths, len(gops), E, G)
        return True

    def commit_layers_multi(self, ops: list, entries: list[tuple]) -> bool:
        if not self.can_commit_layers_multi(ops, entries):
            return False
        return self.commit_layers_multi_unchecked(ops, entries)

    def chunk_ssd(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        S0: torch.Tensor,
        chunk_size: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return mamba2_chunk_ssd(
            x, dt, A, B, C, S0, chunk_size=chunk_size, out_bf16=False, bf16_bmm=self.bf16_bmm
        )

    def prefill_fused(
        self,
        proj: torch.Tensor,
        conv_st: torch.Tensor,
        S0: torch.Tensor,
        wc: torch.Tensor,
        cb: torch.Tensor,
        A: torch.Tensor,
        d_skip: torch.Tensor,
        dt_bias: torch.Tensor,
        *,
        H: int,
        D: int,
        N: int,
        G: int,
        dt_limit: tuple[float, float] = (0.0, float("inf")),
        chunk_size: int = 128,
    ) -> torch.Tensor:
        return mamba2_chunk_ssd_fused(
            proj,
            conv_st,
            S0,
            wc,
            cb,
            A,
            d_skip,
            dt_bias,
            H=H,
            D=D,
            N=N,
            G=G,
            dt_limit=dt_limit,
            chunk_size=chunk_size,
            bf16_bmm=self.bf16_bmm,
        )


__all__ = [
    "Mamba2SM121Kernels",
    "mamba2_chunk_ssd",
    "mamba2_chunk_ssd_fused",
    "mamba2_commit_indexed",
    "mamba2_commit_layers_multi",
    "mamba2_conv_dyn_multi",
    "mamba2_gated_rmsnorm",
    "mamba2_ssm_walk_multi",
]
