"""Muse-owned EXL3 `Format` (`M=1..64` single-launch `k_muse_exl3_rows` + prefill dispatch).

Strictly scoped to `engine/models/muse_glimmer/` so shared `engine/methods/formats/exl3.py`,
`tools/exl3_linear.py`, and `tools/fn_kernels.py` remain untouched across all other families.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props
from engine.settings import SETTINGS as _S
from tools import exl3_linear as X
from tools import k_muse_exl3_prefill as PFP8
from tools import k_muse_exl3_rows as KEX


class MuseExl3Format(Format):
    name = "muse_exl3"

    def __init__(self, rows_max: int = 64, cuts: dict[int, int] | None = None):
        self.rows_max = int(rows_max)
        self.cuts = cuts

    def handles(self, w) -> bool:
        return KEX.is_muse_exl3_weight(w)

    def _cut(self, y: torch.Tensor, w) -> torch.Tensor:
        n = self.cuts.get(id(w)) if self.cuts else None
        return y if n is None else y[:, :n]

    def _dequant(self, x2: torch.Tensor, w, out: torch.Tensor | None, f32: bool) -> torch.Tensor:
        wd = w.bf16_cached()
        y = self._cut(F.linear(x2, wd if wd.dtype == x2.dtype else wd.to(x2.dtype)), w)
        if f32 or w.out_fp32:
            y = y.float()
        return y if out is None else out.copy_(y)

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        R = self.rows_of(regime, rows)
        dev = torch.device(device) if device is not None else w.device
        inline_ok = KEX._inline_ok(dev)
        covered = inline_ok and R <= self.rows_max
        use_fp8_prefill = bool(
            inline_ok
            and not w.out_fp32
            and _S.get("MUSE_EXL3_FP8_PREFILL") != "0"
        )

        def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
            if not (x2.is_cuda and x2.dtype == torch.bfloat16 and inline_ok):
                return self._dequant(x2, w, out, bool(f32))
            M = int(x2.shape[0])
            if M <= self.rows_max:
                want_f32 = bool(f32 or w.out_fp32)
                v_cut = self.cuts.get(id(w), 0) if (self.cuts and want_f32) else 0
                if v_cut > 0:
                    return KEX.muse_exl3_rows(x2, w, out=out, f32=True, v_cut=v_cut)
                y = KEX.muse_exl3_rows(x2, w, out=None if (self.cuts and id(w) in self.cuts) else out, f32=want_f32)
                y = self._cut(y, w)
                return y if (out is None or y is out) else out.copy_(y)
            # Prefill path (`M > rows_max`): direct mul1 -> FP8 E4M3 (`196-200 TFLOPS`) or FP16 Triton slab_rot
            if use_fp8_prefill and not f32 and M >= 256:
                y = PFP8.exl3_prefill_fp8(x2, w, out=None if (self.cuts and id(w) in self.cuts) else out)
                y = self._cut(y, w)
                return y if (out is None or y is out) else out.copy_(y)
            from tools import exl3_slab_gemm as SG
            if SG.HAVE_TRITON:
                y = SG.slab_matmul(x2, w, out=None if (self.cuts and id(w) in self.cuts) else out)
                y = self._cut(y, w)
                return y if (out is None or y is out) else out.copy_(y)
            y = self._cut(X.exl3_matmul(x2, w, out=None if (self.cuts and id(w) in self.cuts) else out), w)
            return y if (out is None or y is out) else out.copy_(y)

        props = Props(True, "R", regime == "chunk") if covered else Props(False, "G", False)
        launches = ("muse_exl3_rows",) if covered else ("muse_exl3_prefill",)
        return Product(
            run,
            props,
            launches=launches,
            scalars={
                "format": self.name,
                "N": w.N,
                "K": w.K,
                "kb": w.kb,
                "rows_max": self.rows_max,
                "cut": self.cuts.get(id(w)) if self.cuts else None,
                "out_fp32": bool(w.out_fp32),
            },
        )
