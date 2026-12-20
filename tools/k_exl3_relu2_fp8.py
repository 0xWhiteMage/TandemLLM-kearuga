"""SM121a direct `mul1 -> FP8 E4M3` prefill kernels for Cascade-3 dense projections & routed ReLU^2 MoE.

Algebraic property of EXL3 `mul1` codebook:
  Across all 65,536 16-bit trellis windows, `Wi in [-3.453125, +3.34765625]`, so
  `Wi * 128.0 in [-442.0, +428.5] <= 448.0` (exact E4M3 finite range, exact inverse `1/128.0`,
  zero weight-side amax reduction).

Part A — Dense Prefill + Dense-Only FP8 Cache (`~1.49 GB`) + Non-Gated `ReLU^2` Shared Bridge:
  - `exl3_recon_fp8_col` (`KB in {2..8, 15, 25, 35}`), `exl3_rot_in_fp8`, tensor-wise
    `torch._scaled_mm(..., scale_a=1.0, scale_b=1/128.0, out_dtype=torch.bfloat16)`, and
    `exl3_rot_out_bf16` supporting padded weights (`out_unpadded < N`, e.g. `10304 < 10368`).
  - `DenseFP8Cache`: optional persistent cache (`CASCADE3_DENSE_FP8_CACHE`) pre-expanding ONLY
    dense projections (Mamba `in/out`, Attn `q/k/v/o`, Shared `up/down`, NEVER routed experts).
  - `exl3_relu2_bridge_fp8`: 1-launch fused `WHT128(yp_up) * (rsc_up * RSQRT128) * svh_up -> bf16
    -> ReLU^2 -> bf16 -> optional exact logical_i tail zeroing -> * suh_dn -> WHT128 * RSQRT128
    -> per-row amax -> FP8 E4M3 xh8_dn + row_scale_dn`.

Part B — Direct Compressed-to-FP8 Grouped SM121a MoE (`Cascade3Relu2FP8Bank`):
  - Zero DRAM FP8 expert slab materialization (never expands 128 experts to FP8 in DRAM).
  - Direct register-level `mul1*128 -> E4M3` decode (`dec2_x128`: `0x3aee`, `0xe531`) into
    `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (`BM=128, BN=128, BK=64`) with
    software-pipelined `ldmatrix.sync.aligned.m8n8.x4.shared.b16` A loads, L2-pinned `(e, n_tile)`
    M-tile inner grouping, flattened 1D/32-bit grid axes safe past `98,304 > 65,535`, exact logical
    tail masking at `[1856..1920)`, coalesced sequential BF16 `down_gemm` (`528 MB` vs `1.06 GB`
    FP32 at 16k), deterministic ascending-slot FP32 gather-combine via `sorted_of_pair`, and
    `Props(True, "R", False)` compatibility so `Cascade3Experts` / `MoE` runs the bank once per window.
"""

from __future__ import annotations

import functools
import os
import sys

import torch

from engine.methods.ops.base import Props, Step
from engine.models.cascade3.moe import Cascade3Exl3Relu2Bank
from tools import exl3_linear as X
from tools import gpu as _gpu

RSQRT128_F = 0.08838834764831845
INV128_F = 1.0 / 128.0
SLAB_N_FP8 = 16384
MOE_BM = 128
DEFAULT_M_PER_CTA = 1  # GB10 silicon winner with BM=128 (7.25ms@4k, 13.25ms@8k, 25.96ms@16k)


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
    _ensure_toolchain_on_path()
    from engine import native_build as nb

    cu = nb.source(__file__, "relu2_fp8.cu")
    cpp = nb.source(__file__, "relu2_fp8.cpp")
    tag = nb.tag(cpp, cu)
    return nb.load(
        f"cascade3_exl3_relu2_fp8_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[cu],
        functions=[
            "exl3_recon_fp8_col",
            "exl3_rot_in_fp8",
            "exl3_rot_out_bf16",
            "exl3_relu2_bridge_fp8",
            "moe_fp8_group_plan",
            "rot_in_fp8_grouped",
            "moe_exl3_up_fp8_grouped",
            "moe_relu2_bridge_fp8",
            "moe_exl3_dn_fp8_grouped",
            "moe_combine_bf16_to_bf16",
        ],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("exl3_linear")],
        verbose=False,
    )


def dense_fp8_cache_enabled() -> bool:
    """Read `CASCADE3_DENSE_FP8_CACHE` knob/environment (default enabled)."""
    env = os.environ.get("CASCADE3_DENSE_FP8_CACHE")
    if env is not None:
        return env != "0"
    try:
        from engine.settings import SETTINGS as _S

        val = _S.get("CASCADE3_DENSE_FP8_CACHE")
        if val is not None:
            return str(val) != "0"
    except Exception:  # noqa: BLE001
        pass
    return True


_SCALAR_CACHE: dict[tuple[str, float], torch.Tensor] = {}


def _scalar_f32(device: torch.device, val: float) -> torch.Tensor:
    key = (str(device), float(val))
    t = _SCALAR_CACHE.get(key)
    if t is None:
        t = torch.tensor([float(val)], dtype=torch.float32, device=device)
        _SCALAR_CACHE[key] = t
    return t


def _unwrap_weight(w):
    """Return `(blk: EXL3Block, out_unpadded: int)` for `Cascade3Exl3Weight` or `EXL3Block`."""
    if hasattr(w, "block") and callable(w.block):
        blk = w.block()
        out_unp = int(getattr(w, "out_unpadded", blk.N))
        return blk, out_unp
    return w, int(getattr(w, "out_unpadded", w.N))


def _align_bf16_2d(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    if x.stride(1) != 1 or x.stride(0) % 4 != 0 or x.data_ptr() % 8 != 0:
        x = x.contiguous()
        if x.data_ptr() % 8 != 0:
            x = x.clone()
    return x


# ------------------------------------------------------------------ Part A: Dense EXL3 FP8 Prefill
def recon_fp8_slab(w, n0: int, n1: int) -> torch.Tensor:
    """Reconstruct EXL3 trellis columns `[n0, n1)` directly into `[n1-n0, K]` `float8_e4m3fn` (scale=128)."""
    blk, _ = _unwrap_weight(w)
    wi8 = torch.empty((n1 - n0, blk.K), dtype=torch.float8_e4m3fn, device=blk.t.device)
    _cuda_ext().exl3_recon_fp8_col(blk.t, wi8, int(blk.kb), int(n0))
    return wi8


def rot_in_fp8(x: torch.Tensor, w) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused WHT128 input rotation + per-row FP8 E4M3 quantization -> `(xh8 [G, M, K], row_scale [G, M])`."""
    blk, _ = _unwrap_weight(w)
    x = _align_bf16_2d(x)
    M = int(x.shape[0])
    G = int(blk.suh.shape[0])
    xh8 = torch.empty((G, M, blk.K), dtype=torch.float8_e4m3fn, device=x.device)
    rsc = torch.empty((G, M), dtype=torch.float32, device=x.device)
    _cuda_ext().exl3_rot_in_fp8(x, blk.suh, xh8, rsc)
    return xh8, rsc


def rot_out_bf16(
    yp: torch.Tensor,
    row_scale: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    *,
    out_unpadded: int = 0,
) -> torch.Tensor:
    """Fused inverse WHT128 + `(row_scale * RSQRT128) * svh` -> BF16 with optional `out_unpadded < N`."""
    yp = _align_bf16_2d(yp)
    _cuda_ext().exl3_rot_out_bf16(yp, row_scale.contiguous(), svh.contiguous(), out, int(out_unpadded))
    return out


def relu2_bridge_fp8(
    yp_up: torch.Tensor,
    rsc_up: torch.Tensor,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    *,
    logical_intermediate: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch non-gated `ReLU^2` shared-expert bridge: `yp_up -> WHT128 -> bf16 -> ReLU^2 -> bf16
    -> optional tail zero -> suh_dn -> WHT128 -> FP8 E4M3 (xh8_dn, rsc_dn)`."""
    yp_up = _align_bf16_2d(yp_up)
    M, I = int(yp_up.shape[0]), int(yp_up.shape[1])
    li = I if logical_intermediate is None else int(logical_intermediate)
    suh_1d = suh_dn.reshape(-1).contiguous()
    xh8_dn = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=yp_up.device)
    rsc_dn = torch.empty((M,), dtype=torch.float32, device=yp_up.device)
    _cuda_ext().exl3_relu2_bridge_fp8(
        yp_up, rsc_up.contiguous(), svh_up.contiguous(), suh_1d, xh8_dn, rsc_dn, li,
    )
    return xh8_dn, rsc_dn


class DenseFP8Cache:
    """Optional persistent cache of contiguous FP8 E4M3 `[N_seg, K]` slabs for dense EXL3 projections ONLY.

    Pre-expanding Cascade-3's 52-layer dense weights (23 Mamba `in/out`, 6 Attn `qkv/o`, 23 Shared
    `up/down`) consumes ~1.49 GB and eliminates all dense EXL3 reconstruction traffic during prefill.
    Routed MoE expert banks are explicitly rejected so experts never expand into DRAM FP8 slabs.
    """

    def __init__(self, *, enabled: bool | None = None, slab_n: int = SLAB_N_FP8):
        self._enabled_override = enabled
        self.slab_n = int(slab_n)
        self._entries: dict[int, tuple[object, list[tuple[int, int, int, torch.Tensor]]]] = {}

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return bool(self._enabled_override)
        return dense_fp8_cache_enabled()

    @property
    def count(self) -> int:
        return len(self._entries)

    @property
    def nbytes(self) -> int:
        total = 0
        for _, segs in self._entries.values():
            for _, _, _, wi8 in segs:
                total += int(wi8.numel()) * int(wi8.element_size())
        return total

    def clear(self) -> None:
        self._entries.clear()

    @staticmethod
    def _reject_moe_bank(w) -> None:
        if hasattr(w, "moe_relu2") or hasattr(w, "moe_relu2_chunk"):
            raise TypeError(
                "DenseFP8Cache is strictly for dense projections; routed MoE expert banks must use "
                "direct compressed-to-FP8 grouped execution (Cascade3Relu2FP8Bank)"
            )

    def get_segments(self, w) -> list[tuple[int, int, int, torch.Tensor]]:
        """Return `[(g, n0, n1, wi8_col), ...]`, caching persistently when `self.enabled`."""
        self._reject_moe_bank(w)
        blk, _ = _unwrap_weight(w)
        if not self.enabled:
            return [(g, n0, n1, recon_fp8_slab(blk, n0, n1)) for g, n0, n1 in X.segments(blk, self.slab_n)]
        key = id(blk.t)
        hit = self._entries.get(key)
        if hit is not None and hit[0] is blk.t:
            return hit[1]
        segs = [(g, n0, n1, recon_fp8_slab(blk, n0, n1)) for g, n0, n1 in X.segments(blk, self.slab_n)]
        self._entries[key] = (blk.t, segs)
        return segs

    def prewarm(self, weights) -> int:
        """Eagerly expand an iterable of dense EXL3 weights into the cache; returns total cached bytes."""
        if not self.enabled:
            return 0
        for w in weights:
            self.get_segments(w)
        return self.nbytes


def scaled_mm_rot_fp8(
    a_fp8: torch.Tensor,
    b_col_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    *,
    out_unpadded: int = 0,
    strip_m: int = 4096,
) -> torch.Tensor:
    """Tensor-wise `torch._scaled_mm(scale_a=1.0, scale_b=1/128.0)` + `exl3_rot_out_bf16`."""
    M = int(a_fp8.shape[0])
    if M == 0:
        return out
    dev = a_fp8.device
    s_one = _scalar_f32(dev, 1.0)
    s_inv = _scalar_f32(dev, INV128_F)
    b_t = b_col_fp8.T
    unp = int(out_unpadded) if out_unpadded > 0 else int(b_col_fp8.shape[0])
    if M <= strip_m:
        yp = torch._scaled_mm(a_fp8, b_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        rot_out_bf16(yp, row_scale, svh, out, out_unpadded=unp)
        return out
    for m0 in range(0, M, strip_m):
        m1 = min(M, m0 + strip_m)
        yp = torch._scaled_mm(a_fp8[m0:m1], b_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        rot_out_bf16(yp, row_scale[m0:m1].contiguous(), svh, out[m0:m1], out_unpadded=unp)
    return out


def exl3_prefill_fp8(
    x: torch.Tensor,
    w,
    *,
    out: torch.Tensor | None = None,
    cache: DenseFP8Cache | None = None,
    strip_m: int = 4096,
    slab_n: int = SLAB_N_FP8,
) -> torch.Tensor:
    """Direct `mul1 -> FP8 E4M3` dense EXL3 prefill supporting `out_unpadded < N` and `DenseFP8Cache`."""
    blk, out_unp = _unwrap_weight(w)
    M = int(x.shape[0])
    odt = torch.float32 if blk.out_fp32 else torch.bfloat16
    if M == 0:
        res = x.new_empty((0, out_unp), dtype=odt)
        return res if out is None else out
    xh8, row_scale = rot_in_fp8(x, blk)
    out_bf16 = (
        out
        if (out is not None and out.dtype == torch.bfloat16 and int(out.shape[1]) >= out_unp)
        else torch.empty((M, out_unp), dtype=torch.bfloat16, device=x.device)
    )
    segs = (
        cache.get_segments(w)
        if cache is not None
        else [(g, n0, n1, recon_fp8_slab(blk, n0, n1)) for g, n0, n1 in X.segments(blk, slab_n)]
    )
    for g, n0, n1, wi8 in segs:
        if n0 >= out_unp:
            continue
        seg_unp = min(n1, out_unp) - n0
        dst_slice = out_bf16[:, n0 : n0 + seg_unp]
        scaled_mm_rot_fp8(
            xh8[g], wi8, row_scale[g], blk.svh[n0:n1], dst_slice,
            out_unpadded=seg_unp, strip_m=strip_m,
        )
    if odt == torch.float32:
        res = out_bf16.float()
        return res if out is None else out.copy_(res)
    return out_bf16 if (out is None or out_bf16 is out) else out.copy_(out_bf16)


def exl3_shared_relu2_prefill_fp8(
    x: torch.Tensor,
    w_up,
    w_down,
    *,
    logical_intermediate: int | None = None,
    cache: DenseFP8Cache | None = None,
    strip_m: int = 4096,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused shared-expert non-gated `ReLU^2` EXL3 FP8 prefill using `exl3_relu2_bridge_fp8`.

    Eliminates the `[M, I]` BF16 intermediate DRAM round-trip between `up_proj` and `down_proj`.
    """
    blk_u, out_unp_u = _unwrap_weight(w_up)
    blk_d, out_unp_d = _unwrap_weight(w_down)
    if blk_u.suh.shape[0] != 1 or blk_d.suh.shape[0] != 1:
        raise ValueError("exl3_shared_relu2_prefill_fp8 expects ungrouped up/down weights")
    if blk_u.N != blk_d.K:
        raise ValueError(f"up N={blk_u.N} != down K={blk_d.K}")
    li = out_unp_u if logical_intermediate is None else int(logical_intermediate)

    M = int(x.shape[0])
    dev = x.device
    res = (
        out
        if (out is not None and out.dtype == torch.bfloat16 and int(out.shape[1]) >= out_unp_d)
        else torch.empty((M, out_unp_d), dtype=torch.bfloat16, device=dev)
    )
    if M == 0:
        return res

    segs_u = cache.get_segments(w_up) if cache is not None else [(0, 0, blk_u.N, recon_fp8_slab(blk_u, 0, blk_u.N))]
    segs_d = cache.get_segments(w_down) if cache is not None else [(0, 0, blk_d.N, recon_fp8_slab(blk_d, 0, blk_d.N))]
    if len(segs_u) != 1 or len(segs_d) != 1:
        # Fallback for extraordinarily wide projections (> SLAB_N_FP8)
        u_bf16 = exl3_prefill_fp8(x, w_up, cache=cache, strip_m=strip_m)
        a_bf16 = torch.relu(u_bf16.float()).square().to(torch.bfloat16)
        if li < blk_u.N:
            a_bf16[:, li:].zero_()
        return exl3_prefill_fp8(a_bf16, w_down, out=out, cache=cache, strip_m=strip_m)

    wi8_u_t = segs_u[0][3].T
    wi8_d_t = segs_d[0][3].T
    s_one = _scalar_f32(dev, 1.0)
    s_inv = _scalar_f32(dev, INV128_F)
    svh_u = blk_u.svh.contiguous()
    suh_d = blk_d.suh[0].contiguous()
    svh_d = blk_d.svh.contiguous()

    for m0 in range(0, M, strip_m):
        m1 = min(M, m0 + strip_m)
        xh8_u, rsc_u = rot_in_fp8(x[m0:m1], blk_u)
        yp_u = torch._scaled_mm(xh8_u[0], wi8_u_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        xh8_d, rsc_d = relu2_bridge_fp8(yp_u, rsc_u[0], svh_u, suh_d, logical_intermediate=li)
        yp_d = torch._scaled_mm(xh8_d, wi8_d_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        rot_out_bf16(yp_d, rsc_d, svh_d, res[m0:m1], out_unpadded=out_unp_d)
    return res if (out is None or res is out) else out.copy_(res)


class Cascade3Exl3PrefillKernels:
    """Hook bundle for `Cascade3Exl3Format(kernels=...)` wrapping `DenseFP8Cache` + shared bridge."""

    def __init__(self, *, cache: DenseFP8Cache | None = None, strip_m: int = 4096):
        self.cache = DenseFP8Cache() if cache is None else cache
        self.strip_m = int(strip_m)

    def exl3_prefill_fp8(self, x: torch.Tensor, w, *, out: torch.Tensor | None = None) -> torch.Tensor:
        return exl3_prefill_fp8(x, w, out=out, cache=self.cache, strip_m=self.strip_m)

    def shared_relu2_prefill_fp8(
        self,
        x: torch.Tensor,
        w_up,
        w_down,
        *,
        logical_intermediate: int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return exl3_shared_relu2_prefill_fp8(
            x, w_up, w_down,
            logical_intermediate=logical_intermediate,
            cache=self.cache,
            strip_m=self.strip_m,
            out=out,
        )


# ------------------------------------------------------------------ Part B: Direct Compressed FP8 Grouped MoE
def moe_fp8_group_plan(
    ids_flat: torch.Tensor,
    E: int,
    *,
    bm_chunk: int = MOE_BM * DEFAULT_M_PER_CTA,
    yd_inv: torch.Tensor | None = None,
    build_sorted_of_pair: bool = True,
) -> dict[str, torch.Tensor | None]:
    """Device-side 1-CTA counting sort + exclusive offsets + chunk-CTA scan + scatter (zero host sync)."""
    ids_i32 = ids_flat if (ids_flat.dtype == torch.int32 and ids_flat.is_contiguous()) else ids_flat.to(torch.int32).contiguous()
    P = int(ids_i32.numel())
    dev = ids_i32.device
    cnt = torch.empty((E,), dtype=torch.int32, device=dev)
    off = torch.empty((E + 1,), dtype=torch.int32, device=dev)
    cta_end = torch.empty((E,), dtype=torch.int32, device=dev)
    pair_of_sorted = torch.empty((P,), dtype=torch.int32, device=dev)
    eid_of_sorted = torch.empty((P,), dtype=torch.int32, device=dev)
    sorted_of_pair = torch.empty((P,), dtype=torch.int32, device=dev) if build_sorted_of_pair else None
    _cuda_ext().moe_fp8_group_plan(
        ids_i32, int(E), int(bm_chunk), cnt, off, cta_end, pair_of_sorted, eid_of_sorted, sorted_of_pair, yd_inv,
    )
    return {
        "cnt": cnt,
        "off": off,
        "cta_end": cta_end,
        "pair_of_sorted": pair_of_sorted,
        "eid_of_sorted": eid_of_sorted,
        "sorted_of_pair": sorted_of_pair,
    }


def moe_combine_bf16_to_bf16(
    yd_pair: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    E: int = 0,
    sorted_of_pair: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic ascending-slot (`s = 0..top_k-1`) FP32 weighted combine from BF16 pair/sorted buffer -> BF16 `[T, X]`."""
    T, S = int(wts.shape[0]), int(wts.shape[1])
    X_dim = int(yd_pair.shape[1])
    if out is None:
        out = torch.empty((T, X_dim), dtype=torch.bfloat16, device=yd_pair.device)
    if T == 0:
        return out
    yd_c = yd_pair if (yd_pair.dtype == torch.bfloat16 and yd_pair.is_contiguous()) else yd_pair.to(torch.bfloat16).contiguous()
    ids_c = ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
    wts_c = wts if (wts.dtype == torch.float32 and wts.is_contiguous()) else wts.to(torch.float32).contiguous()
    sop_c = None
    if sorted_of_pair is not None:
        sop_c = (
            sorted_of_pair
            if (sorted_of_pair.dtype == torch.int32 and sorted_of_pair.is_contiguous())
            else sorted_of_pair.to(torch.int32).contiguous()
        )
    _cuda_ext().moe_combine_bf16_to_bf16(yd_c, ids_c, wts_c, out, int(E), sop_c)
    return out


def _moe_relu2_fp8_grouped_core(
    x: torch.Tensor,
    ids: torch.Tensor,
    up_tr: torch.Tensor,
    up_suh: torch.Tensor,
    up_svh: torch.Tensor,
    dn_tr: torch.Tensor,
    dn_suh: torch.Tensor,
    dn_svh: torch.Tensor,
    *,
    logical_intermediate: int,
    m_per_cta: int,
    scatter_pairs: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
    T, S = int(ids.shape[0]), int(ids.shape[1])
    P = T * S
    E = int(up_tr.shape[0])
    X_dim = int(up_tr.shape[1]) * 16
    I_pad = int(up_tr.shape[2]) * 16
    if P == 0:
        return x.new_empty((0, X_dim), dtype=torch.bfloat16), {"sorted_of_pair": None}

    x_c = _align_bf16_2d(x)
    kb_u = X.kb_of(int(up_tr.shape[3]))
    kb_d = X.kb_of(int(dn_tr.shape[3]))
    dev = x_c.device
    mpc = max(1, int(m_per_cta))
    ext = _cuda_ext()

    yd_out = torch.empty((P, X_dim), dtype=torch.bfloat16, device=dev)
    plan = moe_fp8_group_plan(
        ids.reshape(-1),
        E,
        bm_chunk=MOE_BM * mpc,
        yd_inv=yd_out if scatter_pairs else None,
        build_sorted_of_pair=not scatter_pairs,
    )
    cnt, off, cta_end = plan["cnt"], plan["off"], plan["cta_end"]
    pair_of_sorted, eid_of_sorted = plan["pair_of_sorted"], plan["eid_of_sorted"]

    xh8_up = torch.empty((P, X_dim), dtype=torch.float8_e4m3fn, device=dev)
    rsc_up = torch.empty((P,), dtype=torch.float32, device=dev)
    ext.rot_in_fp8_grouped(x_c, pair_of_sorted, eid_of_sorted, off, up_suh, xh8_up, rsc_up, int(S))

    yp_up = torch.empty((P, I_pad), dtype=torch.bfloat16, device=dev)
    ext.moe_exl3_up_fp8_grouped(xh8_up, up_tr, cnt, off, cta_end, yp_up, int(kb_u), mpc)
    del xh8_up

    xh8_dn = torch.empty((P, I_pad), dtype=torch.float8_e4m3fn, device=dev)
    rsc_dn = torch.empty((P,), dtype=torch.float32, device=dev)
    ext.moe_relu2_bridge_fp8(
        yp_up, rsc_up, eid_of_sorted, off, up_svh, dn_suh, xh8_dn, rsc_dn, int(logical_intermediate),
    )
    del yp_up, rsc_up

    ext.moe_exl3_dn_fp8_grouped(
        xh8_dn,
        dn_tr,
        rsc_dn,
        dn_svh,
        cnt,
        off,
        cta_end,
        pair_of_sorted if scatter_pairs else None,
        yd_out,
        int(kb_d),
        mpc,
    )
    return yd_out, plan


def moe_relu2_fp8_grouped_bf16(
    x: torch.Tensor,
    ids: torch.Tensor,
    up_tr: torch.Tensor,
    up_suh: torch.Tensor,
    up_svh: torch.Tensor,
    dn_tr: torch.Tensor,
    dn_suh: torch.Tensor,
    dn_svh: torch.Tensor,
    *,
    logical_intermediate: int,
    m_per_cta: int = DEFAULT_M_PER_CTA,
) -> torch.Tensor:
    """Direct compressed `mul1 -> E4M3` grouped SM121a MoE returning pair-ordered BF16 `[T*S, X]`."""
    yd_pair, _ = _moe_relu2_fp8_grouped_core(
        x, ids, up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
        logical_intermediate=logical_intermediate,
        m_per_cta=m_per_cta,
        scatter_pairs=True,
    )
    return yd_pair


def moe_relu2_fp8_grouped_combined(
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    up_tr: torch.Tensor,
    up_suh: torch.Tensor,
    up_svh: torch.Tensor,
    dn_tr: torch.Tensor,
    dn_suh: torch.Tensor,
    dn_svh: torch.Tensor,
    *,
    logical_intermediate: int,
    out: torch.Tensor | None = None,
    m_per_cta: int = DEFAULT_M_PER_CTA,
) -> torch.Tensor:
    """Direct compressed `mul1 -> E4M3` grouped SM121a MoE with sequential coalesced `down_gemm` +
    deterministic ascending-slot gather-combine via `sorted_of_pair` -> `[T, X]` BF16."""
    T, S = int(ids.shape[0]), int(ids.shape[1])
    E = int(up_tr.shape[0])
    X_dim = int(up_tr.shape[1]) * 16
    if T == 0:
        res = x.new_empty((0, X_dim), dtype=torch.bfloat16)
        return res if out is None else out
    if S == 0:
        if out is None:
            return torch.zeros((T, X_dim), dtype=torch.bfloat16, device=x.device)
        return out.zero_()
    yd_sorted, plan = _moe_relu2_fp8_grouped_core(
        x, ids, up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
        logical_intermediate=logical_intermediate,
        m_per_cta=m_per_cta,
        scatter_pairs=False,
    )
    return moe_combine_bf16_to_bf16(
        yd_sorted, ids, wts, E=E, sorted_of_pair=plan["sorted_of_pair"], out=out,
    )


class Cascade3Relu2FP8Bank(Cascade3Exl3Relu2Bank):
    """Direct compressed `mul1 -> E4M3` grouped SM121a MoE bank compatible with `Cascade3Experts` / `MoE`.

    Inherits from `Cascade3Exl3Relu2Bank` so:
      - Decode/verify (`moe_relu2`) uses the exact row-invariant path (`M=1 == M=K`).
      - `Cascade3Experts(fp8_bank).bind("chunk", device="cuda")` binds with `Props(True, "R", False)`
        and `lanes="once"`, running the bank EXACTLY ONCE per layer per 16k prefill window (`23` calls).
      - `moe_relu2_chunk_bf16` / `moe_relu2_chunk_combined` expose the half-size BF16 pair buffer
        (`528 MB` vs `1.06 GB` FP32 at 16k) + deterministic ascending-slot FP32 combine.
    """

    #: Exact engine chunk step properties for once-per-window execution in `MoE`.
    CHUNK_PROPS = Props(True, "R", False)

    def __init__(self, bank, *, logical_intermediate: int, m_per_cta: int = DEFAULT_M_PER_CTA):
        super().__init__(bank, logical_intermediate=logical_intermediate)
        self.m_per_cta = max(1, int(m_per_cta))
        self._stacked_slabs = None

    @classmethod
    def from_bank(
        cls,
        bank,
        *,
        logical_intermediate: int | None = None,
        m_per_cta: int = DEFAULT_M_PER_CTA,
    ) -> "Cascade3Relu2FP8Bank":
        """Wrap an existing `Cascade3Exl3Relu2Bank` or `Relu2Bank` with zero weight copy."""
        if isinstance(bank, Cascade3Exl3Relu2Bank):
            li = bank.logical_intermediate if logical_intermediate is None else int(logical_intermediate)
            return cls(bank.bank, logical_intermediate=li, m_per_cta=m_per_cta)
        li = int(bank.I) if logical_intermediate is None else int(logical_intermediate)
        return cls(bank, logical_intermediate=li, m_per_cta=m_per_cta)

    @classmethod
    def from_slabs(
        cls,
        up_tr: torch.Tensor,
        up_suh: torch.Tensor,
        up_svh: torch.Tensor,
        dn_tr: torch.Tensor,
        dn_suh: torch.Tensor,
        dn_svh: torch.Tensor,
        *,
        logical_intermediate: int,
        gr: int = 4,
        layer: int | None = None,
        m_per_cta: int = DEFAULT_M_PER_CTA,
    ) -> "Cascade3Relu2FP8Bank":
        base = Cascade3Exl3Relu2Bank.from_slabs(
            up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
            logical_intermediate=logical_intermediate, gr=gr, layer=layer,
        )
        return cls(base.bank, logical_intermediate=logical_intermediate, m_per_cta=m_per_cta)

    @staticmethod
    def chunk_props() -> Props:
        """Exact `Props(True, "R", False)` for once-per-16k-window MoE chunk execution."""
        return Props(True, "R", False)

    def chunk_step(self, *, name: str = "cascade3.experts/chunk", combined: bool = False) -> Step:
        """Build a declarative `Step` with `Props(True, "R", False)` and `lanes="once"`."""
        if combined:
            run = lambda ctx, n, ids, wts: self.moe_relu2_chunk_combined(n, ids, wts)
            launch = "Cascade3Relu2FP8Bank.chunk_combined"
        else:
            run = lambda ctx, n, ids: self.moe_relu2_chunk(n, ids)
            launch = "Cascade3Relu2FP8Bank.chunk"
        return Step(
            "cascade3.experts",
            name,
            run,
            self.chunk_props(),
            lanes="once",
            launches=(launch,),
            scalars={
                "bank": type(self).__name__,
                "E": self.E,
                "I": self.I,
                "logical_intermediate": self.logical_intermediate,
            },
        )

    def _get_uniform_slabs(self):
        if self.bank._slabs is not None:
            return self.bank._slabs
        if self._stacked_slabs is not None:
            return self._stacked_slabs
        if self.bank.blocks is None:
            return None
        kbs_u = {u.kb for u, _ in self.bank.blocks}
        kbs_d = {d.kb for _, d in self.bank.blocks}
        if len(kbs_u) != 1 or len(kbs_d) != 1:
            return None
        up_tr = torch.stack([u.t for u, _ in self.bank.blocks], dim=0).contiguous()
        up_suh = torch.stack([u.suh[0] for u, _ in self.bank.blocks], dim=0).contiguous()
        up_svh = torch.stack([u.svh for u, _ in self.bank.blocks], dim=0).contiguous()
        dn_tr = torch.stack([d.t for _, d in self.bank.blocks], dim=0).contiguous()
        dn_suh = torch.stack([d.suh[0] for _, d in self.bank.blocks], dim=0).contiguous()
        dn_svh = torch.stack([d.svh for _, d in self.bank.blocks], dim=0).contiguous()
        self._stacked_slabs = (up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh)
        return self._stacked_slabs

    def moe_relu2_chunk_sorted_bf16(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        *,
        m_per_cta: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Direct compressed `mul1 -> E4M3` grouped MoE with sequential coalesced `down_gemm`
        (`scatter_pairs=False`, `DST == nullptr`), returning `(yd_sorted [T*S, X] bf16, sorted_of_pair [T*S] int32)`."""
        T, S = int(ids.shape[0]), int(ids.shape[1])
        if T * S == 0:
            return x.new_empty((0, self.X), dtype=torch.bfloat16), None
        if not x.is_cuda:
            return super().moe_relu2(x, ids).to(torch.bfloat16), None
        slabs = self._get_uniform_slabs()
        if slabs is None:
            return super().moe_relu2_chunk(x, ids).to(torch.bfloat16), None
        up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = slabs
        mpc = self.m_per_cta if m_per_cta is None else int(m_per_cta)
        yd_sorted, plan = _moe_relu2_fp8_grouped_core(
            x, ids, up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
            logical_intermediate=self.logical_intermediate,
            m_per_cta=mpc,
            scatter_pairs=False,
        )
        return yd_sorted, plan["sorted_of_pair"]

    def moe_relu2_chunk_bf16(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        *,
        m_per_cta: int | None = None,
    ) -> torch.Tensor:
        """Direct compressed `mul1 -> E4M3` grouped MoE returning BF16 pair buffer `[T*S, X]`."""
        T, S = int(ids.shape[0]), int(ids.shape[1])
        if T * S == 0:
            return x.new_empty((0, self.X), dtype=torch.bfloat16)
        if not x.is_cuda:
            return super().moe_relu2(x, ids).to(torch.bfloat16)
        slabs = self._get_uniform_slabs()
        if slabs is None:
            return super().moe_relu2_chunk(x, ids).to(torch.bfloat16)
        up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = slabs
        mpc = self.m_per_cta if m_per_cta is None else int(m_per_cta)
        return moe_relu2_fp8_grouped_bf16(
            x, ids, up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
            logical_intermediate=self.logical_intermediate,
            m_per_cta=mpc,
        )

    def moe_relu2_chunk_combined(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        wts: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        m_per_cta: int | None = None,
    ) -> torch.Tensor:
        """End-to-end direct compressed FP8 MoE + coalesced sequential `down_gemm` +
        deterministic ascending-expert-ID gather-combine via `sorted_of_pair` -> `[T, X]` BF16."""
        T, S = int(ids.shape[0]), int(ids.shape[1])
        if T == 0:
            res = x.new_empty((0, self.X), dtype=torch.bfloat16)
            return res if out is None else out
        if x.is_cuda:
            slabs = self._get_uniform_slabs()
            if slabs is not None:
                up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = slabs
                mpc = self.m_per_cta if m_per_cta is None else int(m_per_cta)
                return moe_relu2_fp8_grouped_combined(
                    x, ids, wts, up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
                    logical_intermediate=self.logical_intermediate,
                    out=out,
                    m_per_cta=mpc,
                )
        yd_bf16 = self.moe_relu2_chunk_bf16(x, ids, m_per_cta=m_per_cta)
        if not x.is_cuda:
            from engine.models.cascade3.moe import _combine_bf16_cpu

            res = _combine_bf16_cpu(yd_bf16, ids, wts, dtype=torch.bfloat16, E=self.E, sorted_of_pair=None)
            return res if out is None else out.copy_(res)
        return moe_combine_bf16_to_bf16(yd_bf16, ids, wts, E=self.E, out=out)

    def moe_relu2_chunk(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        *,
        rows: int = 64,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Drop-in `Cascade3Exl3Relu2Bank.moe_relu2_chunk` backed by direct compressed `mul1 -> FP8` MMA."""
        T, S = int(ids.shape[0]), int(ids.shape[1])
        if T * S == 0:
            return x.new_empty((0, self.X), dtype=out_dtype)
        if not x.is_cuda:
            yd = super().moe_relu2(x, ids)
            return yd if yd.dtype == out_dtype else yd.to(out_dtype)
        yd_bf16 = self.moe_relu2_chunk_bf16(x, ids)
        return yd_bf16 if out_dtype == torch.bfloat16 else yd_bf16.to(out_dtype)


__all__ = [
    "Cascade3Exl3PrefillKernels",
    "Cascade3Relu2FP8Bank",
    "DEFAULT_M_PER_CTA",
    "DenseFP8Cache",
    "INV128_F",
    "MOE_BM",
    "RSQRT128_F",
    "SLAB_N_FP8",
    "dense_fp8_cache_enabled",
    "exl3_prefill_fp8",
    "exl3_shared_relu2_prefill_fp8",
    "moe_combine_bf16_to_bf16",
    "moe_fp8_group_plan",
    "moe_relu2_fp8_grouped_bf16",
    "moe_relu2_fp8_grouped_combined",
    "recon_fp8_slab",
    "relu2_bridge_fp8",
    "rot_in_fp8",
    "rot_out_bf16",
    "scaled_mm_rot_fp8",
]
