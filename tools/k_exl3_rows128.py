"""SM121a EXL3 decode/verify kernels (`M=1..64`) for Cascade-3.

Upgrades over baseline 64-row EXL3 decode:
  1. BF16-safe predicated `v_cut` (e.g., `v_cut=10304` on `N=10368` Mamba `in_proj`): runs full
     inverse WHT128 + `svh` on the final 128-block and predicates BF16 stores strictly on `n < v_cut`
     (zero out-of-bounds writes, zero extra slice/copy kernel). Preserves the FP32 `lm_head` path.
  2. Fused `relu2_rot_in` (`exl3_relu2_rot_in`): single-launch `bf16(relu(bf16(u))^2)` with optional
     `logical_width` tail zeroing + `suh` + WHT128 * `RSQRT128` -> FP16 for non-gated ReLU^2 MLPs.
  3. Cascade-3 tile table (`CASCADE3_TILE_TABLE`) with fixed `(S, wk)` per `(N, K, kb)` across
     `M=1..64` (bitwise `M=1 == M=K` invariance), `tile=(S, wk, cfg)` override, and `sweep_tiles()`.
"""

from __future__ import annotations

import functools
import os
import sys

import torch

from tools import exl3_linear as X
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
    """Compile and cache `tools/csrc/k_exl3_rows128/rows128.{cu,cpp}` for SM121a."""
    _ensure_toolchain_on_path()
    from engine import native_build as nb

    cu = nb.source(__file__, "rows128.cu")
    cpp = nb.source(__file__, "rows128.cpp")
    pdl = int(_gpu.profile().pdl())
    src = f"#define EXL3_R128_ST 3\n#define EXL3_R128_PDL {pdl}\n" + cu
    tag = nb.tag(cpp, src)
    return nb.load(
        f"exl3_rows128_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[src],
        functions=["exl3_r128_rot_in", "exl3_relu2_rot_in", "exl3_r128_gemm"],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("exl3_linear")],
        verbose=False,
    )


class EXL3Rows128Group:
    """EXL3 weight container supporting 1..4 fused members and optional logical `out_unpadded` width."""

    __slots__ = (
        "t",
        "suh",
        "svh",
        "kb",
        "N",
        "K",
        "out_unpadded",
        "sizes",
        "names",
        "bounds3",
        "out_fp32",
        "_bf16",
        "tile_n",
    )

    def __init__(
        self,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        *,
        sizes: list[int] | None = None,
        names: list[str] | None = None,
        out_unpadded: int = 0,
        out_fp32: bool = False,
    ):
        assert trellis.dtype == torch.int16 and trellis.dim() == 3, (trellis.dtype, trellis.shape)
        kb = X.kb_of(int(trellis.shape[2]))
        assert trellis.shape[2] == X.tile_width(kb) and kb in X.KS + X.HALF_KS, (trellis.shape, kb)
        self.t = (
            trellis
            if (trellis.stride(2) == 1 and trellis.stride(1) == trellis.shape[2])
            else trellis.contiguous()
        )
        self.kb = kb
        self.K = int(trellis.shape[0]) * 16
        self.N = int(trellis.shape[1]) * 16
        assert self.K % 128 == 0 and self.N % 128 == 0, (self.K, self.N)
        self.out_unpadded = int(out_unpadded) if out_unpadded > 0 else self.N
        assert 0 < self.out_unpadded <= self.N, (self.out_unpadded, self.N)
        suh = suh.to(torch.float16)
        self.suh = (suh if suh.dim() == 2 else suh.view(1, -1)).contiguous()
        self.svh = svh.to(torch.float16).contiguous().view(-1)
        assert self.suh.shape[1] == self.K and self.svh.numel() == self.N
        self.sizes = list(sizes) if sizes is not None else [self.N]
        self.names = list(names) if names else None
        G = int(self.suh.shape[0])
        assert 1 <= G <= 4 and len(self.sizes) == G and sum(self.sizes) == self.N
        assert all(s % 128 == 0 for s in self.sizes), self.sizes
        starts = [sum(self.sizes[:i]) // 128 for i in range(1, G)]
        starts += [1 << 30] * (3 - len(starts))
        self.bounds3 = tuple(starts[:3])
        self.out_fp32 = bool(out_fp32)
        self._bf16 = None
        self.tile_n = self.N

    @classmethod
    def from_blocks(cls, blocks: list, names: list[str] | None = None) -> "EXL3Rows128Group":
        assert 1 <= len(blocks) <= 4
        assert len({b.kb for b in blocks}) == 1 and len({b.K for b in blocks}) == 1
        t = torch.cat([_trellis(b) for b in blocks], dim=1).contiguous()
        suh = torch.cat([b.suh for b in blocks], dim=0).contiguous()
        svh = torch.cat([b.svh for b in blocks], dim=0).contiguous()
        return cls(
            t,
            suh,
            svh,
            sizes=[int(b.N) for b in blocks],
            names=names,
            out_fp32=bool(getattr(blocks[0], "out_fp32", False)),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_unpadded, self.K)

    @property
    def nbytes(self) -> int:
        return int(self.t.numel() * 2 + self.suh.numel() * 2 + self.svh.numel() * 2)

    def numel(self) -> int:
        return self.nbytes

    def element_size(self) -> int:
        return 1

    @property
    def device(self) -> torch.device:
        return self.t.device

    def inner(self, n0: int = 0, n1: int | None = None) -> torch.Tensor:
        n1 = self.N if n1 is None else n1
        wi = torch.empty(self.K, n1 - n0, dtype=torch.float16, device=self.t.device)
        if self.t.is_cuda and _gpu.profile(self.t.device).inline("exl3_linear"):
            X._module().exl3_recon(self.t, wi, self.kb, n0)
        else:
            wi.copy_(X.decode_trellis(self.t, n0 // 16, n1 // 16))
        return wi

    def dequant(self) -> torch.Tensor:
        out = torch.empty(self.N, self.K, dtype=torch.bfloat16, device=self.t.device)
        H = X.hadamard128(self.t.device)
        for g, n0, n1 in X.segments(self):
            wi = self.inner(n0, n1).float()
            w = (H @ wi.view(-1, 128, n1 - n0)).view(self.K, n1 - n0)
            w = w * self.suh[g].float().view(-1, 1)
            w = (w.view(self.K, -1, 128) @ H).view(self.K, n1 - n0)
            w = w * self.svh[n0:n1].float().view(1, -1)
            out[n0:n1] = w.T.to(torch.bfloat16)
        return out[: self.out_unpadded] if self.out_unpadded < self.N else out

    def bf16_cached(self) -> torch.Tensor:
        if self._bf16 is None:
            self._bf16 = self.dequant()
        return self._bf16


def _trellis(w) -> torch.Tensor:
    t = w.t if hasattr(w, "t") else w.trellis
    if t.stride(2) == 1 and t.stride(1) == t.size(2):
        return t
    return t.contiguous()


def _suh2d(w) -> torch.Tensor:
    s = w.suh
    if s.dim() == 1:
        s = s.view(1, -1)
    if s.dtype != torch.float16 or not s.is_contiguous():
        s = s.to(torch.float16).contiguous()
    return s


def _bounds3(w) -> tuple[int, int, int]:
    if hasattr(w, "bounds3"):
        b1, b2, b3 = w.bounds3
        return (int(b1), int(b2), int(b3))
    if hasattr(w, "bounds"):
        b1, b2 = w.bounds
        return (int(b1), int(b2), 1 << 30)
    sizes = getattr(w, "sizes", None)
    if sizes and len(sizes) > 1:
        starts = [sum(sizes[:i]) // 128 for i in range(1, len(sizes))]
        starts += [1 << 30] * (3 - len(starts))
        return (int(starts[0]), int(starts[1]), int(starts[2]))
    return (1 << 30, 1 << 30, 1 << 30)


def _tile_n(w) -> int:
    return int(getattr(w, "tile_n", w.N))


def _default_swk_cfgs(N: int, K: int, kb: int) -> tuple[int, int, int, int, int]:
    cbs = N // 128
    kt = K // 16
    if N >= 65536:
        return (1, 8, 1, 2, 2)
    if cbs <= 4:
        # Narrow projections (e.g., k_proj/v_proj N=256, cbs=2): split K across cluster for occupancy.
        S = 4 if kt >= 32 else (2 if kt >= 16 else 1)
        wk = 4 if (kt // S) < 48 else 8
        return (S, wk, 4, 2, 2)
    if cbs < 28:
        # Medium-narrow projections (e.g., out_proj/o_proj/down_proj N=2688, cbs=21 -> 42 CTAs on 48 SMs).
        S = 2 if kt >= 64 else 1
        wk = 8 if (kt // S) >= 48 else 4
        return (S, wk, 4, 1, 2)
    # Wide projections (N >= 3712, cbs >= 29): S=1 avoids cluster sync overhead with full SM utilization.
    wk = 8 if kt >= 64 else 4
    return (1, wk, 4, 1, 2)


# Cascade-3 SM121a tile table: `(N, K, kb) -> (S, wk, cfg16, cfg32, cfg64)`.
# Crucially `(S, wk)` is constant across `M=1..64` so every row's K-reduction order is fixed
# and `M=1 == M=K` bitwise invariance holds strictly across decode and verify blocks.
_CASCADE3_NS = (256, 2688, 3712, 4096, 4608, 10368, 131072)
_CASCADE3_KS = (2688, 3712, 4096)
_CASCADE3_KBS = (4, 5, 6)

# GB10 (sm_121a) silicon-tuned tile winners from `sweep_tiles(ms=(1,4,8,16,32,64))`:
# cuts dense decode latency by ~0.46 ms/tok vs heuristic defaults while keeping M1==MK exact.
_GB10_MEASURED_TILES: dict[tuple[int, int, int], tuple[int, int, int, int, int]] = {
    (10368, 2688, 4): (1, 4, 1, 2, 2),
    (10368, 2688, 5): (1, 4, 1, 2, 2),
    (10368, 2688, 6): (1, 4, 1, 2, 2),
    (2688, 4096, 4): (2, 8, 1, 2, 2),
    (2688, 4096, 5): (2, 8, 1, 2, 2),
    (2688, 4096, 6): (2, 8, 1, 2, 2),
    (4608, 2688, 4): (1, 8, 1, 2, 2),
    (4608, 2688, 5): (1, 8, 1, 2, 2),
    (4608, 2688, 6): (1, 8, 1, 2, 2),
    (3712, 2688, 4): (1, 4, 1, 2, 4),
    (3712, 2688, 5): (1, 8, 1, 2, 2),
    (3712, 2688, 6): (1, 8, 1, 2, 2),
    (2688, 3712, 4): (2, 4, 1, 2, 2),
    (2688, 3712, 5): (2, 8, 1, 2, 2),
    (2688, 3712, 6): (2, 8, 1, 2, 2),
    (131072, 2688, 6): (1, 4, 0, 4, 4),
}

CASCADE3_TILE_TABLE: dict[tuple[int, int, int], tuple[int, int, int, int, int]] = {
    (n, k, kb): _GB10_MEASURED_TILES.get((n, k, kb), _default_swk_cfgs(n, k, kb))
    for n in _CASCADE3_NS
    for k in _CASCADE3_KS
    for kb in _CASCADE3_KBS
}


def cascade3_tile(N: int, K: int, kb: int) -> tuple[int, int, int, int, int]:
    """Return `(S, wk, cfg16, cfg32, cfg64)` for `(N, K, kb)`. `(S, wk)` is constant across `M=1..64`."""
    hit = CASCADE3_TILE_TABLE.get((int(N), int(K), int(kb)))
    if hit is not None:
        return hit
    return _default_swk_cfgs(int(N), int(K), int(kb))


def _resolve_tile(tcfg: tuple, M: int) -> tuple[int, int, int]:
    """Resolve a 3-, 4-, or 5-tuple tile spec into `(S, wk, cfg)` for row count `M`."""
    if len(tcfg) == 3:
        S, wk, cfg = tcfg
        return int(S), int(wk), int(cfg)
    if len(tcfg) == 4:
        S, wk, cfg16, cfg32 = tcfg
        return int(S), int(wk), int(cfg16 if M <= 16 else cfg32)
    if len(tcfg) == 5:
        S, wk, cfg16, cfg32, cfg64 = tcfg
        return int(S), int(wk), int(cfg16 if M <= 16 else (cfg32 if M <= 32 else cfg64))
    raise ValueError(f"tile must be a 3-, 4-, or 5-tuple, got {tcfg!r}")


def _align_bf16_rows(x: torch.Tensor) -> torch.Tensor:
    if x.stride(1) != 1 or (x.stride(0) % 4) != 0 or (x.data_ptr() % 8) != 0:
        x = x.contiguous()
        if (x.data_ptr() % 8) != 0:
            x = x.clone()
    return x


def rot_in(x: torch.Tensor, w, *, xh: torch.Tensor | None = None) -> torch.Tensor:
    """Rotate BF16 `[M, K]` input into FP16 `[G, M, K]` (`G = 1..4`) using `w.suh`."""
    M = int(x.shape[0])
    suh = _suh2d(w)
    G = int(suh.shape[0])
    x = _align_bf16_rows(x)
    if xh is None:
        xh = torch.empty((G, M, int(w.K)), dtype=torch.float16, device=x.device)
    if M == 0:
        return xh
    _cuda_ext().exl3_r128_rot_in(x, suh, xh)
    return xh


def relu2_rot_in(
    u: torch.Tensor,
    w_down,
    *,
    logical_width: int = 0,
    xh: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused `bf16(relu(bf16(u))^2)` (+ optional tail zero) + `suh` + WHT128 -> FP16."""
    M = int(u.shape[0])
    suh = _suh2d(w_down)
    G = int(suh.shape[0])
    if u.stride(1) != 1:
        u = u.contiguous()
    if xh is None:
        xh = torch.empty((G, M, int(w_down.K)), dtype=torch.float16, device=u.device)
    if M == 0:
        return xh
    _cuda_ext().exl3_relu2_rot_in(u, suh, xh, int(logical_width))
    return xh


def exl3_rows128(
    x: torch.Tensor | None,
    w,
    *,
    out: torch.Tensor | None = None,
    xh: torch.Tensor | None = None,
    f32: bool | None = None,
    v_cut: int = 0,
    mult: float = 1.0,
    softcap: float = 0.0,
    tile: tuple | None = None,
) -> torch.Tensor:
    """Single-launch SM121a EXL3 matmul for `M = 1..64` with BF16/FP32 predicated `v_cut`.

    Bitwise `M=1 == M=K` invariant whenever `(S, wk)` is fixed across row counts.
    Accepts `EXL3Rows128Group`, `tools.exl3_linear.EXL3Block`, or `Cascade3Exl3Weight`.
    """
    if xh is None:
        assert x is not None and x.dim() == 2 and x.shape[1] == int(w.K), (
            None if x is None else tuple(x.shape),
            int(w.K),
        )
        M = int(x.shape[0])
        dev = x.device
    else:
        M = int(xh.shape[1])
        dev = xh.device

    N = int(w.N)
    out_f32 = bool(getattr(w, "out_fp32", False)) if f32 is None else bool(f32)
    if v_cut > 0:
        eff_cut = int(v_cut)
    elif out is not None:
        eff_cut = int(out.shape[1])
    else:
        w_unpad = int(getattr(w, "out_unpadded", 0) or 0)
        eff_cut = w_unpad if 0 < w_unpad < N else N
    if not (0 < eff_cut <= N):
        raise ValueError(f"v_cut={eff_cut} out of range for N={N}")

    odt = torch.float32 if out_f32 else torch.bfloat16
    if out is None:
        out = torch.empty((M, eff_cut), dtype=odt, device=dev)
    else:
        assert out.dim() == 2 and out.shape == (M, eff_cut) and out.dtype == odt, (
            tuple(out.shape),
            out.dtype,
            (M, eff_cut),
            odt,
        )
    if M == 0:
        return out
    if xh is None:
        xh = rot_in(x, w)

    tcfg = tile if tile is not None else cascade3_tile(_tile_n(w), int(w.K), int(w.kb))
    S, wk, cfg = _resolve_tile(tcfg, M)
    b1, b2, b3 = _bounds3(w)
    _cuda_ext().exl3_r128_gemm(
        xh,
        _trellis(w),
        w.svh,
        out,
        int(w.kb),
        int(cfg),
        int(wk),
        int(S),
        int(b1),
        int(b2),
        int(b3),
        int(eff_cut),
        float(mult),
        float(softcap),
    )
    return out


@torch.no_grad()
def sweep_tiles(
    w,
    *,
    ms: tuple[int, ...] = (1, 8, 16, 32, 64),
    S_list: tuple[int, ...] = (1, 2, 4),
    wk_list: tuple[int, ...] = (4, 8),
    cfg_list: tuple[int, ...] = (0, 1, 2, 3, 4),
    v_cut: int = 0,
    f32: bool | None = None,
    warmup: int = 10,
    iters: int = 40,
    include_rot: bool = False,
    check_invariance: bool = True,
) -> dict:
    """Sweep `(S, wk, cfg)` on CUDA for weight `w` while keeping `(S, wk)` constant across `M=1..64`.

    Returns:
        `{"best": (S, wk, cfg16, cfg32, cfg64), "best_score_us": float, "by_swk": {...}}`.
    """
    dev = w.device
    if dev.type != "cuda":
        raise RuntimeError("sweep_tiles requires a CUDA weight")
    max_m = max(ms)
    K = int(w.K)
    kt = K // 16
    x_full = torch.randn((max_m, K), dtype=torch.bfloat16, device=dev)
    xh_by_m = {m: rot_in(x_full[:m], w) for m in ms}

    def _time_us(m: int, S: int, wk: int, cfg: int) -> float:
        out_f32 = bool(getattr(w, "out_fp32", False)) if f32 is None else bool(f32)
        eff_cut = int(v_cut) if v_cut > 0 else int(getattr(w, "out_unpadded", 0) or w.N)
        y = torch.empty((m, eff_cut), dtype=torch.float32 if out_f32 else torch.bfloat16, device=dev)
        xh = None if include_rot else xh_by_m[m]
        xm = x_full[:m] if include_rot else None
        for _ in range(warmup):
            exl3_rows128(xm, w, out=y, xh=xh, f32=f32, v_cut=eff_cut, tile=(S, wk, cfg))
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            exl3_rows128(xm, w, out=y, xh=xh, f32=f32, v_cut=eff_cut, tile=(S, wk, cfg))
        ev1.record()
        torch.cuda.synchronize(dev)
        return (ev0.elapsed_time(ev1) * 1000.0) / max(1, iters)

    by_swk: dict[tuple[int, int], dict] = {}
    best_tuple: tuple[int, int, int, int, int] | None = None
    best_score = float("inf")

    for S in S_list:
        for wk in wk_list:
            if not (1 <= S <= 8 and wk in (4, 8)):
                continue
            if kt < S * wk:
                continue
            per_m: dict[int, dict[int, float]] = {}
            for m in ms:
                per_m[m] = {}
                for cfg in cfg_list:
                    try:
                        per_m[m][cfg] = _time_us(m, S, wk, cfg)
                    except RuntimeError:
                        per_m[m][cfg] = float("inf")

            def _pick_bucket(pred) -> int:
                bm = [m for m in ms if pred(m)]
                if not bm:
                    bm = list(ms)
                return min(cfg_list, key=lambda c: sum(per_m[m][c] for m in bm))

            cfg16 = _pick_bucket(lambda m: m <= 16)
            cfg32 = _pick_bucket(lambda m: 16 < m <= 32)
            cfg64 = _pick_bucket(lambda m: m > 32)
            cand = (int(S), int(wk), int(cfg16), int(cfg32), int(cfg64))

            score = sum(
                per_m[m][cfg16 if m <= 16 else (cfg32 if m <= 32 else cfg64)]
                for m in ms
            ) / len(ms)

            invariant = True
            if check_invariance and max_m > 1 and score < float("inf"):
                y1 = exl3_rows128(x_full[:1], w, f32=f32, v_cut=v_cut, tile=cand)
                ym = exl3_rows128(x_full[:max_m], w, f32=f32, v_cut=v_cut, tile=cand)
                invariant = bool(torch.equal(y1[0], ym[0]))

            by_swk[(S, wk)] = {
                "tile": cand,
                "score_us": score,
                "invariant": invariant,
                "per_m_us": per_m,
            }
            if invariant and score < best_score:
                best_score = score
                best_tuple = cand

    return {
        "best": best_tuple,
        "best_score_us": best_score,
        "by_swk": by_swk,
    }


__all__ = [
    "CASCADE3_TILE_TABLE",
    "EXL3Rows128Group",
    "cascade3_tile",
    "exl3_rows128",
    "relu2_rot_in",
    "rot_in",
    "sweep_tiles",
]
