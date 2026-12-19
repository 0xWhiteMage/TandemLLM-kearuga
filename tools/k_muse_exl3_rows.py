"""SM121a Muse-owned EXL3 decode/verify kernels (`M=1..64`, 4-way `qkv_gate`, fused SwiGLU+rot_in, fused lm_head).

Strictly self-contained (`tools/k_muse_exl3_rows.py` + `tools/csrc/k_muse_exl3_rows/`) so shared
`tools/exl3_linear.py` and `tools/fn_kernels.py` stay frozen across all other model families.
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
    """Compile and cache `tools/csrc/k_muse_exl3_rows/rows.{cu,cpp}` for SM121a."""
    _ensure_toolchain_on_path()
    from engine import native_build as nb
    cu = nb.source(__file__, "rows.cu")
    cpp = nb.source(__file__, "rows.cpp")
    pdl = int(_gpu.profile().pdl())
    src = f"#define MUSE_EXL3_ST 3\n#define MUSE_EXL3_PDL {pdl}\n" + cu
    tag = nb.tag(cpp, src)
    return nb.load(
        f"muse_exl3_rows_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[src],
        functions=["muse_exl3_rot_in", "muse_exl3_swiglu_rot_in", "muse_exl3_gemm"],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("exl3_linear")],
        verbose=False,
    )


class MuseEXL3Group:
    """Muse-owned EXL3 weight group supporting up to 4 fused members (`qkv_gate`: `[4096, 256, 256, 4096]`).

    Mirrors `tools.exl3_linear.EXL3Block`'s interface so prefill slab kernels (`SG.slab_matmul`),
    CPU dequantization, and byte accounting work identically without touching `tools/exl3_linear.py`.
    """

    __slots__ = ("t", "suh", "svh", "kb", "N", "K", "sizes", "names", "bounds3", "out_fp32", "_bf16", "tile_n")

    def __init__(
        self,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        *,
        sizes: list[int],
        names: list[str] | None = None,
        out_fp32: bool = False,
    ):
        assert trellis.dtype == torch.int16 and trellis.dim() == 3, (trellis.dtype, trellis.shape)
        kb = X.kb_of(trellis.shape[2])
        assert trellis.shape[2] == X.tile_width(kb) and kb in X.KS + X.HALF_KS
        self.t = (
            trellis
            if (trellis.stride(2) == 1 and trellis.stride(1) == trellis.shape[2])
            else trellis.contiguous()
        )
        self.kb = kb
        self.K = trellis.shape[0] * 16
        self.N = trellis.shape[1] * 16
        assert self.K % 128 == 0 and self.N % 128 == 0, (self.K, self.N)
        suh = suh.to(torch.float16)
        self.suh = (suh if suh.dim() == 2 else suh.view(1, -1)).contiguous()
        self.svh = svh.to(torch.float16).contiguous().view(-1)
        self.sizes = list(sizes)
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
    def from_blocks(cls, blocks: list, names: list[str]) -> "MuseEXL3Group":
        assert 1 <= len(blocks) <= 4
        assert len({b.kb for b in blocks}) == 1 and len({b.K for b in blocks}) == 1
        t = torch.cat([b.t for b in blocks], dim=1)
        suh = torch.cat([b.suh for b in blocks], dim=0)
        svh = torch.cat([b.svh for b in blocks], dim=0)
        return cls(t, suh, svh, sizes=[b.N for b in blocks], names=names)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.N, self.K)

    @property
    def nbytes(self) -> int:
        return self.t.numel() * 2 + self.suh.numel() * 2 + self.svh.numel() * 2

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
        return out

    def bf16_cached(self) -> torch.Tensor:
        if self._bf16 is None:
            self._bf16 = self.dequant()
        return self._bf16


def is_muse_exl3_weight(w) -> bool:
    return isinstance(w, (X.EXL3Block, MuseEXL3Group))


def _bounds3(w) -> tuple[int, int, int]:
    if isinstance(w, MuseEXL3Group):
        return w.bounds3
    b1, b2 = w.bounds
    return (int(b1), int(b2), 1 << 30)


# Muse-specific tile table on GB10 (SM121a), silicon-swept on `muse-glimmer-1.5-30b`:
# `(S, wk)` fixes exact K-reduction order across ALL `M = 1..64` -> bitwise `M=1 == M=K` invariance!
# `(cfg16, cfg32, cfg64)` select row tiling for `M <= 16`, `17..32`, and `33..64` without changing order.
MUSE_TILE_TABLE: dict[tuple[int, int, int], tuple[int, int, int, int, int]] = {
    # (N, K, kb) -> (S, wk, cfg16, cfg32, cfg64)
    (39936, 6656, 3): (1, 8, 0, 4, 2),
    (39936, 6656, 4): (1, 8, 1, 4, 2),
    (6656, 19968, 3): (1, 8, 4, 1, 2),
    (6656, 19968, 4): (1, 8, 4, 1, 2),
    (8704, 6656, 3): (1, 8, 4, 1, 2),
    (8704, 6656, 4): (1, 8, 4, 1, 2),
    (6656, 4096, 3): (1, 8, 4, 1, 2),
    (6656, 4096, 4): (1, 8, 4, 1, 2),
    (6656, 4096, 5): (1, 8, 4, 1, 2),
    (202112, 6656, 3): (1, 8, 1, 2, 2),
    (202112, 6656, 4): (1, 8, 1, 2, 2),
    (202112, 6656, 5): (1, 8, 1, 2, 2),
    (202112, 6656, 6): (1, 8, 1, 2, 2),
}


def muse_tile(N: int, K: int, kb: int) -> tuple[int, int, int, int, int]:
    """Return `(S, wk, cfg16, cfg32, cfg64)` for `(N, K, kb)`. `(S, wk)` is constant across `M=1..64`."""
    hit = MUSE_TILE_TABLE.get((int(N), int(K), int(kb)))
    if hit is not None:
        return hit
    cbs = N // 128
    kt = K // 16
    S = 1
    while cbs * S < 32 and S < 8 and kt // (S * 2 * 8) >= 8:
        S *= 2
    wk = 8 if kt // (S * 8) >= 8 else 4
    return (S, wk, 0, 2, 2)


def _inline_ok(dev: torch.device) -> bool:
    return dev.type == "cuda" and bool(_gpu.profile(dev).inline("exl3_linear"))


def muse_rot_in(x: torch.Tensor, w, *, xh: torch.Tensor | None = None) -> torch.Tensor:
    """Rotate BF16 `[M, K]` input into FP16 `[G, M, K]` (`G = 1..4`) using `w.suh`."""
    M = int(x.shape[0])
    G = int(w.suh.shape[0])
    if x.stride(1) != 1 or x.stride(0) % 4 or x.data_ptr() % 8:
        x = x.contiguous()
        if x.data_ptr() % 8:
            x = x.clone()
    if xh is None:
        xh = torch.empty((G, M, w.K), dtype=torch.float16, device=x.device)
    _cuda_ext().muse_exl3_rot_in(x, w.suh, xh)
    return xh


def muse_swiglu_rot_in(gu: torch.Tensor, w_down, *, xh: torch.Tensor | None = None) -> torch.Tensor:
    """1-launch exact Muse SwiGLU (`bf16(fp32(g * sigmoid(g)) * u)`) fused with `down_proj` input rotation."""
    M = int(gu.shape[0])
    if gu.stride(1) != 1 or gu.stride(0) % 4 or gu.data_ptr() % 8:
        gu = gu.contiguous()
        if gu.data_ptr() % 8:
            gu = gu.clone()
    if xh is None:
        xh = torch.empty((1, M, w_down.K), dtype=torch.float16, device=gu.device)
    _cuda_ext().muse_exl3_swiglu_rot_in(gu, w_down.suh, xh)
    return xh


def muse_exl3_rows(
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
    """Single-launch SM121a EXL3 matmul for `M = 1..64` (bitwise `M=1 == M=K` invariant)."""
    if xh is None:
        assert x is not None and x.dim() == 2 and x.shape[1] == w.K
        M = int(x.shape[0])
        dev = x.device
    else:
        M = int(xh.shape[1])
        dev = xh.device
    out_f32 = bool(w.out_fp32) if f32 is None else bool(f32)
    eff_n = int(v_cut) if (out_f32 and v_cut > 0) else int(w.N)
    odt = torch.float32 if out_f32 else torch.bfloat16
    if out is None:
        out = torch.empty((M, eff_n), dtype=odt, device=dev)
    if M == 0:
        return out
    if xh is None:
        xh = muse_rot_in(x, w)
    tcfg = tile if tile is not None else muse_tile(w.tile_n, w.K, w.kb)
    if len(tcfg) == 5:
        S, wk, cfg16, cfg32, cfg64 = tcfg
        cfg = cfg16 if M <= 16 else (cfg32 if M <= 32 else cfg64)
    else:
        S, wk, cfg1, cfg2 = tcfg
        cfg = cfg1 if M <= 16 else cfg2
    b1, b2, b3 = _bounds3(w)
    _cuda_ext().muse_exl3_gemm(
        xh, w.t, w.svh, out,
        int(w.kb), int(cfg), int(wk), int(S),
        int(b1), int(b2), int(b3),
        int(v_cut if out_f32 else 0), float(mult), float(softcap),
    )
    return out
