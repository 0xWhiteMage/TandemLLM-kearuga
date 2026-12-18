"""EXL3 projections (ENG-496, R21; design D11): tools/fn_kernels.dense and dense_rows for rows, and
tools/exl3_linear.exl3_matmul past them, called unchanged. The global split table (fn_kernels.DENSE_SPLIT) stays the
global it is; making it a bound argument is its own step (R67).

The rule each family's `lin` applies is the format's parameters, handed in by the family's description:

    rows_max   rows up to which the row kernel runs (an M-row call past it takes exl3_matmul)
    kernel     the row kernel: "dense" or "dense_rows"
    rates      the bit widths the row kernel takes (None: every one)
    calls      rows a row-kernel call takes, the rest in further calls (None: one call)
    small      (kernel, lo, hi): that kernel for lo < M <= hi instead of `kernel`
    host       what a call off the device's kernels takes: "kernel" (the kernels' own host branch), "each"
               (on a CPU, exl3_matmul a row at a time), "dequant" (off a device or on rows not in bf16, the
               dequantised weight on F.linear: the reference's product)
    pad, cuts  the input padded to the weight's K; the output cut to cuts[id(w)] (a padded projection)
    chunk      the chunk regime's rule: "rows" (the rule above at the chunk's rows) or "method" (`w.matmul`)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props


class Exl3(Format):
    name = "exl3"

    def __init__(self, rows_max: int = 32, kernel: str = "dense", rates=None, calls: int | None = None,
                 small: tuple | None = None, host: str = "kernel", pad: bool = False, cuts: dict | None = None,
                 chunk: str = "rows"):
        if kernel not in ("dense", "dense_rows") or (small is not None and small[0] not in ("dense", "dense_rows")):
            raise ValueError(f"row kernel {kernel!r} / {small!r}: dense or dense_rows")
        if host not in ("kernel", "each", "dequant"):
            raise ValueError(f"host {host!r}: kernel, each or dequant")
        if chunk not in ("rows", "method", "slab_rot"):
            raise ValueError(f"chunk {chunk!r}: rows, method or slab_rot")
        self.rows_max, self.kernel, self.calls = int(rows_max), kernel, calls
        self.rates = None if rates is None else tuple(rates)
        self.small = None if small is None else (small[0], int(small[1]), int(small[2]))
        self.host, self.pad, self.cuts, self.chunk = host, bool(pad), cuts, chunk

    def handles(self, w) -> bool:
        from tools.exl3_linear import EXL3Block
        return isinstance(w, EXL3Block)

    def row_kernel(self, M: int, w) -> str | None:
        """The fn_kernels kernel an M-row call takes on a device; None: exl3_matmul."""
        if M > self.rows_max or (self.rates is not None and w.kb not in self.rates):
            return None
        if self.small is not None and self.small[1] < M <= self.small[2]:
            return self.small[0]
        return self.kernel

    # ------------------------------------------------------------------ the products
    def _padded(self, x2, w):
        if self.pad and x2.shape[-1] < w.K:
            x2 = F.pad(x2, (0, w.K - x2.shape[-1]))
        return x2

    def _cut(self, y, w):
        n = self.cuts.get(id(w)) if self.cuts else None
        return y if n is None else y[:, :n]

    def _dequant(self, x2, w, out, f32):
        # the reference's product: an input narrower than the weight's K padded, the dequantised weight in its dtype
        if x2.shape[-1] < w.K:
            x2 = F.pad(x2, (0, w.K - x2.shape[-1]))
        wd = w.bf16_cached()
        y = self._cut(F.linear(x2, wd if wd.dtype == x2.dtype else wd.to(x2.dtype)), w)
        if f32:
            y = y.float()
        return y if out is None else out.copy_(y)

    def _rows(self, w):
        from tools import exl3_linear as X
        from tools import fn_kernels as FK

        def run(x2, out=None, f32=False):
            M = x2.shape[0]
            if self.host == "dequant" and not (x2.is_cuda and x2.dtype == torch.bfloat16):
                return self._dequant(x2, w, out, f32)
            if self.host == "each" and not x2.is_cuda:
                y = torch.cat([X.exl3_matmul(x2[i:i + 1], w) for i in range(M)])
                if f32:
                    y = y.float()
                return y if out is None else out.copy_(y)
            x2 = self._padded(x2, w)
            if self.pad:
                x2 = x2.contiguous()
            k = self.row_kernel(M, w)
            if k is None:
                if self.chunk == "slab_rot" and M > X.CHUNK_UNTIL and x2.is_cuda:
                    from tools import exl3_slab_gemm as SG
                    from tools import gpu as _gpu

                    if SG.HAVE_TRITON and _gpu.profile(x2.device).inline("exl3_linear"):
                        return self._cut(SG.slab_matmul(x2, w, out=out), w)
                return self._cut(X.exl3_matmul(x2, w, out=out), w)
            kern = getattr(FK, k)
            if self.calls is None or M <= self.calls:
                return self._cut(kern(x2, w, out=out), w)
            if out is None:
                out = torch.empty(M, w.N, dtype=torch.float32 if w.out_fp32 else torch.bfloat16, device=x2.device)
            for a in range(0, M, self.calls):
                kern(x2[a:a + self.calls], w, out=out[a:a + self.calls])
            return self._cut(out, w)
        return run

    def _method(self, w):
        def run(x2, out=None, f32=False):
            y = w.matmul(x2)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)
        return run

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        R = self.rows_of(regime, rows)
        method = regime == "chunk" and self.chunk == "method"
        k = None if method else self.row_kernel(min(R, self.rows_max), w)
        covered = k is not None and R <= self.rows_max
        launches = ([f"fn_kernels.{k}"] if k else []) + ([] if covered else ["exl3_linear.exl3_matmul"])
        if self.small is not None and not method:
            launches.append(f"fn_kernels.{self.small[0]}")
        return Product(self._method(w) if method else self._rows(w), self._props(w, regime, R, covered),
                       launches=tuple(dict.fromkeys(launches)),
                       scalars={"format": self.name, "N": w.N, "K": w.K, "kb": w.kb, "rows_max": self.rows_max,
                                "kernel": self.kernel, "rates": self.rates, "calls": self.calls, "small": self.small,
                                "host": self.host, "pad": self.pad, "cut": self.cuts.get(id(w)) if self.cuts else None,
                                "chunk": self.chunk, "out_fp32": bool(w.out_fp32)})

    @staticmethod
    def _props(w, regime: str, R: int, covered: bool) -> Props:
        """Row kernels: block-invariant and R (a chunk on them is X). exl3_matmul: its skinny kernel (rows up to
        EXL3_CHUNK_UNTIL, an integer rate) is R, its slab (more rows, or a half-integer rate) is a library GEMM: G."""
        if covered:
            return Props(True, "R", regime == "chunk")
        from tools.exl3_linear import CHUNK_UNTIL
        skinny = R <= CHUNK_UNTIL and w.kb < 10
        return Props(skinny, "R" if skinny else "G", False)
