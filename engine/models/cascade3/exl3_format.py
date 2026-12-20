"""Cascade-3 family-scoped EXL3 (`mul1`) and FP32 router formats.

Strictly scoped to `engine/models/cascade3/` so shared `engine/methods/formats/exl3.py`,
`tools/exl3_linear.py`, and `tools/fn_kernels.py` remain untouched across all other families.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register
from engine.settings import SETTINGS as _S
from tools import exl3_linear as X

MUL1 = X.MUL1


@dataclass
class Cascade3Exl3Weight:
    """EXL3 `mul1` weight container supporting padded output widths (`out_unpadded < out_features`)."""

    trellis: torch.Tensor                  # int16 [K // 16, N // 16, tile_width]
    suh: torch.Tensor                      # fp16 [K] or [G, K]
    svh: torch.Tensor                      # fp16 [N]
    mul1: int = MUL1
    in_features: int = 0
    out_features: int = 0
    out_unpadded: int = 0
    bits: float = 0.0
    out_fp32: bool = False
    sizes: list[int] | None = None
    names: list[str] | None = None
    _blk: X.EXL3Block | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if (int(self.mul1) & 0xFFFFFFFF) != MUL1:
            raise ValueError(f"Cascade3Exl3Weight requires mul1={MUL1:#x}, got {int(self.mul1):#x}")
        if self.trellis.dtype != torch.int16 or self.trellis.ndim != 3:
            raise ValueError(f"trellis must be 3D int16, got {self.trellis.dtype} {tuple(self.trellis.shape)}")
        k_pad = int(self.trellis.shape[0]) * 16
        n_pad = int(self.trellis.shape[1]) * 16
        if self.in_features == 0:
            self.in_features = k_pad
        if self.out_features == 0:
            self.out_features = n_pad
        if self.in_features != k_pad or self.out_features != n_pad:
            raise ValueError(
                f"trellis shape {tuple(self.trellis.shape)} implies ({n_pad}, {k_pad}), "
                f"got out_features={self.out_features}, in_features={self.in_features}"
            )
        if self.out_unpadded == 0:
            self.out_unpadded = self.out_features
        if not (0 < self.out_unpadded <= self.out_features):
            raise ValueError(f"out_unpadded={self.out_unpadded} out of range for out_features={self.out_features}")
        self.suh = self.suh.to(torch.float16)
        self.suh = (self.suh if self.suh.ndim == 2 else self.suh.view(1, -1)).contiguous()
        self.svh = self.svh.to(torch.float16).contiguous().view(-1)
        if self.suh.shape[1] != self.in_features or self.svh.numel() != self.out_features:
            raise ValueError(
                f"suh {tuple(self.suh.shape)} / svh {tuple(self.svh.shape)} mismatch ({self.out_features}, {self.in_features})"
            )
        kb = X.kb_of(int(self.trellis.shape[2]))
        if self.bits == 0.0:
            self.bits = float(X.rate(kb))

    @classmethod
    def group(cls, weights: list["Cascade3Exl3Weight"], names: list[str]) -> "Cascade3Exl3Weight":
        """Fuse 2..3 same-rate unpadded EXL3 projections sharing input width `K` into one launch."""
        if not (2 <= len(weights) <= 3):
            raise ValueError(f"EXL3 group requires 2..3 members, got {len(weights)}")
        if any(w.out_unpadded != w.out_features for w in weights):
            raise ValueError("Cannot fuse padded EXL3 weights into a single group")
        if len({w.kb for w in weights}) != 1 or len({w.in_features for w in weights}) != 1:
            raise ValueError("EXL3 group members must share kb and in_features")
        t = torch.cat([w.trellis for w in weights], dim=1).contiguous()
        suh = torch.cat([w.suh for w in weights], dim=0).contiguous()
        svh = torch.cat([w.svh for w in weights], dim=0).contiguous()
        sizes = [w.out_features for w in weights]
        return cls(
            trellis=t,
            suh=suh,
            svh=svh,
            mul1=MUL1,
            in_features=weights[0].in_features,
            out_features=sum(sizes),
            out_unpadded=sum(sizes),
            bits=weights[0].bits,
            out_fp32=weights[0].out_fp32,
            sizes=sizes,
            names=list(names),
        )

    @property
    def kb(self) -> int:
        return X.kb_of(int(self.trellis.shape[2]))

    @property
    def K(self) -> int:
        return self.in_features

    @property
    def N(self) -> int:
        return self.out_features

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_unpadded, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.trellis.device

    @property
    def nbytes(self) -> int:
        return int(self.trellis.numel() * 2 + self.suh.numel() * 2 + self.svh.numel() * 2)

    def numel(self) -> int:
        return self.nbytes

    def element_size(self) -> int:
        return 1

    def block(self) -> X.EXL3Block:
        if self._blk is None:
            self._blk = X.EXL3Block(
                self.trellis,
                self.suh,
                self.svh,
                sizes=self.sizes,
                names=self.names,
                out_fp32=self.out_fp32,
            )
        return self._blk

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        w_full = self.block().dequant()[: self.out_unpadded]
        return w_full if w_full.dtype == dtype else w_full.to(dtype)


class Cascade3Exl3Kernels:
    """SM121a EXL3 decode (`k_exl3_rows128`) + FP8 prefill (`k_exl3_relu2_fp8`) hook bundle."""

    def __init__(
        self,
        *,
        sm121_rows: bool = True,
        fp8_prefill: bool = True,
        dense_fp8_cache: bool = True,
        strip_m: int = 4096,
    ):
        self.sm121_rows = bool(sm121_rows)
        self.fp8_prefill = bool(fp8_prefill)
        self.dense_fp8_cache_on = bool(dense_fp8_cache)
        self.strip_m = int(strip_m)
        self._fp8_cache = None
        self._prefill = None

    @property
    def fp8_cache(self):
        if self._fp8_cache is None and self.fp8_prefill:
            from tools.k_exl3_relu2_fp8 import DenseFP8Cache

            self._fp8_cache = DenseFP8Cache(enabled=self.dense_fp8_cache_on)
        return self._fp8_cache

    @property
    def prefill_kernels(self):
        if self._prefill is None and self.fp8_prefill:
            from tools.k_exl3_relu2_fp8 import Cascade3Exl3PrefillKernels

            self._prefill = Cascade3Exl3PrefillKernels(cache=self.fp8_cache, strip_m=self.strip_m)
        return self._prefill

    def exl3_rows(
        self,
        x: torch.Tensor | None,
        w,
        *,
        out: torch.Tensor | None = None,
        xh: torch.Tensor | None = None,
        f32: bool | None = None,
        v_cut: int = 0,
    ) -> torch.Tensor:
        from tools.k_exl3_rows128 import exl3_rows128

        return exl3_rows128(x, w, out=out, xh=xh, f32=f32, v_cut=v_cut)

    def relu2_rot_in(self, u: torch.Tensor, w_down, *, logical_width: int = 0) -> torch.Tensor:
        from tools.k_exl3_rows128 import relu2_rot_in

        return relu2_rot_in(u, w_down, logical_width=logical_width)

    def fp32_rows(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from engine.models.cascade3.kernels import router_gemv_cuda

        return router_gemv_cuda(x, w, apply_sigmoid=False)

    def exl3_prefill_fp8(self, x: torch.Tensor, w, *, out: torch.Tensor | None = None) -> torch.Tensor:
        return self.prefill_kernels.exl3_prefill_fp8(x, w, out=out)

    def shared_relu2_prefill_fp8(
        self,
        x: torch.Tensor,
        w_up,
        w_down,
        *,
        logical_intermediate: int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.prefill_kernels.shared_relu2_prefill_fp8(
            x, w_up, w_down, logical_intermediate=logical_intermediate, out=out
        )


def make_exl3_kernels(
    *,
    sm121_rows: bool | None = None,
    fp8_prefill: bool | None = None,
    dense_fp8_cache: bool | None = None,
    strip_m: int = 4096,
) -> Cascade3Exl3Kernels:
    """Create a `Cascade3Exl3Kernels` bundle honoring `CASCADE3_*` knobs."""
    rows_on = (_S.get("CASCADE3_SM121_KERNELS") != "0") if sm121_rows is None else bool(sm121_rows)
    fp8_on = (_S.get("CASCADE3_FP8_PREFILL") != "0") if fp8_prefill is None else bool(fp8_prefill)
    cache_on = (_S.get("CASCADE3_DENSE_FP8_CACHE") != "0") if dense_fp8_cache is None else bool(dense_fp8_cache)
    return Cascade3Exl3Kernels(
        sm121_rows=rows_on,
        fp8_prefill=fp8_on,
        dense_fp8_cache=cache_on,
        strip_m=strip_m,
    )


class Cascade3Exl3Format(Format):
    """Cascade-3 EXL3 format with exact `out_unpadded` slicing and SM121a rows128 + FP8 prefill hooks."""

    name = "cascade3_exl3"

    def __init__(self, rows_max: int = 64, kernels=None):
        self.rows_max = int(rows_max)
        self.kernels = kernels
        self._auto_kernels: Cascade3Exl3Kernels | None = None

    def handles(self, w) -> bool:
        return isinstance(w, Cascade3Exl3Weight)

    def _resolve_kernels(self, dev: torch.device):
        if self.kernels is not None:
            return self.kernels
        if dev.type != "cuda":
            return None
        if self._auto_kernels is None:
            self._auto_kernels = make_exl3_kernels()
        return self._auto_kernels

    @staticmethod
    def _slice_out(y: torch.Tensor, w: Cascade3Exl3Weight) -> torch.Tensor:
        return y[:, : w.out_unpadded] if w.out_unpadded < y.shape[-1] else y

    @staticmethod
    def _pad_in(x2: torch.Tensor, w: Cascade3Exl3Weight) -> torch.Tensor:
        if x2.shape[-1] < w.in_features:
            return F.pad(x2, (0, w.in_features - x2.shape[-1])).contiguous()
        return x2

    def bind(self, w: Cascade3Exl3Weight, regime: str, device=None, rows: int | None = None) -> Product:
        R = self.rows_of(regime, rows)
        dev = torch.device(device) if device is not None else w.device
        blk = w.block()
        kern = self._resolve_kernels(dev)
        sm121_knob = _S.get("CASCADE3_SM121_KERNELS") != "0"
        fp8_knob = _S.get("CASCADE3_FP8_PREFILL") != "0"
        _ = _S.get("CASCADE3_DENSE_FP8_CACHE")

        kern_rows = (
            getattr(kern, "exl3_rows", None)
            if (kern is not None and getattr(kern, "sm121_rows", True) and sm121_knob)
            else None
        )
        kern_fp8 = (
            getattr(kern, "exl3_prefill_fp8", None)
            if (kern is not None and getattr(kern, "fp8_prefill", True) and fp8_knob)
            else None
        )
        is_cpu = dev.type != "cuda"
        use_sm121_rows = (not is_cpu) and (kern_rows is not None)
        use_fp8_prefill = (not is_cpu) and (kern_fp8 is not None) and (not w.out_fp32)
        rows_supports_vcut = isinstance(kern, Cascade3Exl3Kernels)

        def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
            M = int(x2.shape[0])
            want_f32 = bool(f32 or w.out_fp32)
            x_in = self._pad_in(x2, w)
            if not x_in.is_cuda:
                # Strictly row-invariant CPU reference (`M=1` == `M=K` bitwise) with explicit unpadded slice.
                if M == 0:
                    y = x_in.new_empty((0, w.out_unpadded), dtype=torch.float32 if want_f32 else x2.dtype)
                else:
                    row_ys = [self._slice_out(X.reference_matmul(x_in[i : i + 1], blk), w) for i in range(M)]
                    y = torch.cat(row_ys, dim=0)
                    if want_f32 and y.dtype != torch.float32:
                        y = y.float()
                    elif not want_f32 and y.dtype != x2.dtype:
                        y = y.to(x2.dtype)
                return y if out is None else out.copy_(y)

            padded_out = w.out_unpadded < w.out_features
            odt = torch.float32 if want_f32 else torch.bfloat16
            can_direct_out = (
                out is not None
                and out.dim() == 2
                and out.shape == (M, w.out_unpadded)
                and out.dtype == odt
                and out.stride(1) == 1
            )
            dst = None if (padded_out or (want_f32 and not blk.out_fp32)) else out

            if M <= self.rows_max:
                if use_sm121_rows and x_in.dtype == torch.bfloat16:
                    if rows_supports_vcut:
                        y = kern_rows(
                            x_in,
                            w,
                            out=out if can_direct_out else None,
                            f32=want_f32,
                            v_cut=w.out_unpadded,
                        )
                    else:
                        y = self._slice_out(kern_rows(x_in, w, out=dst, f32=want_f32), w)
                else:
                    from tools import fn_kernels as FK

                    if x_in.dtype == torch.bfloat16 and blk.kb in FK.DENSE_K:
                        if M <= 32:
                            fn = FK.dense if M == 1 else FK.dense_rows
                            y = fn(x_in, blk, out=dst)
                        else:
                            y = torch.empty(
                                (M, blk.N),
                                dtype=torch.float32 if blk.out_fp32 else torch.bfloat16,
                                device=x_in.device,
                            )
                            for a in range(0, M, 32):
                                FK.dense_rows(x_in[a : a + 32], blk, out=y[a : a + 32])
                    else:
                        y = X.exl3_matmul(x_in, blk, out=dst)
                    y = self._slice_out(y, w)
                    if want_f32 and y.dtype != torch.float32:
                        y = y.float()
                return y if (out is None or y is out) else out.copy_(y)

            # Chunk prefill (`M > rows_max`)
            if use_fp8_prefill and not want_f32 and x_in.dtype == torch.bfloat16:
                y = kern_fp8(x_in, w, out=out if can_direct_out else None)
                y = self._slice_out(y, w)
            else:
                from tools import exl3_slab_gemm as SG

                if SG.HAVE_TRITON and not want_f32 and x_in.dtype == torch.bfloat16:
                    y = self._slice_out(SG.slab_matmul(x_in, blk, out=dst), w)
                else:
                    y = self._slice_out(X.exl3_matmul(x_in, blk, out=dst), w)
                    if want_f32 and y.dtype != torch.float32:
                        y = y.float()
            return y if (out is None or y is out) else out.copy_(y)

        covered = is_cpu or R <= self.rows_max
        props = Props(True, "R", is_cpu) if covered else Props(False, "G", False)
        launches = (
            ("k_exl3_rows128",)
            if (covered and use_sm121_rows)
            else ("cascade3_exl3.rows",)
            if covered
            else ("k_exl3_relu2_fp8.dense",)
            if use_fp8_prefill
            else ("cascade3_exl3.prefill",)
        )
        return Product(
            run,
            props,
            launches=launches,
            scalars={
                "format": self.name,
                "N": w.out_features,
                "out_unpadded": w.out_unpadded,
                "K": w.in_features,
                "kb": w.kb,
                "bits": w.bits,
                "rows_max": self.rows_max,
                "out_fp32": w.out_fp32,
                "sm121_rows": use_sm121_rows,
                "fp8_prefill": use_fp8_prefill,
            },
        )


@register
class Cascade3SharedRelu2Op(Op):
    """Fused EXL3 non-gated ReLU^2 shared-expert op (`k_exl3_rows128` decode + `k_exl3_relu2_fp8` prefill).

    When both `up_proj` and `down_proj` are `Cascade3Exl3Weight` on CUDA:
      - `row`/`block` (`M <= rows_max`): `exl3_rows128(up)` -> `relu2_rot_in` -> `exl3_rows128(down, xh=...)`
        (eliminates the intermediate BF16 activation round-trip while staying 0-bit row-invariant).
      - `chunk` (`M > rows_max`, when `CASCADE3_FP8_PREFILL != "0"`): `exl3_shared_relu2_prefill_fp8`
        using the shared `DenseFP8Cache` (1-launch `relu2_bridge_fp8` eliminates `[M, I]` DRAM traffic).
    Falls back cleanly to `DenseMLP(..., activation="relu2")` on CPU or when the respective knob is `"0"`.
    """

    name = "cascade3.shared_relu2"

    def __init__(
        self,
        up_w: Cascade3Exl3Weight,
        down_w: Cascade3Exl3Weight,
        fmts,
        *,
        logical_intermediate: int | None = None,
        rows_max: int = 64,
        kernels=None,
        label: str = "",
    ):
        if not (isinstance(up_w, Cascade3Exl3Weight) and isinstance(down_w, Cascade3Exl3Weight)):
            raise TypeError("Cascade3SharedRelu2Op requires Cascade3Exl3Weight for both up_w and down_w")
        if up_w.out_features != down_w.in_features:
            raise ValueError(f"up out_features={up_w.out_features} != down in_features={down_w.in_features}")
        self.up_w = up_w
        self.down_w = down_w
        self.fmts = fmts
        self.logical_intermediate = (
            up_w.out_unpadded if logical_intermediate is None else int(logical_intermediate)
        )
        self.rows_max = int(rows_max)
        self.kernels = kernels
        self.label = label

    def weights(self) -> dict:
        return {"up.w": self.up_w, "down.w": self.down_w}

    def _fallback_mlp(self):
        from engine.methods.ops.linear import Linear
        from engine.methods.ops.mlp_dense import DenseMLP

        return DenseMLP(
            down=Linear(self.down_w, self.fmts, label=f"{self.label}.down" if self.label else "shared.down"),
            width=self.logical_intermediate,
            up=Linear(self.up_w, self.fmts, label=f"{self.label}.up" if self.label else "shared.up"),
            activation="relu2",
            label=self.label,
        )

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        dev = torch.device(device) if device is not None else self.up_w.device
        is_cuda = dev.type == "cuda"
        kern = self.kernels if self.kernels is not None else (make_exl3_kernels() if is_cuda else None)
        sm121_on = (
            is_cuda
            and (_S.get("CASCADE3_SM121_KERNELS") != "0")
            and kern is not None
            and getattr(kern, "sm121_rows", True)
            and hasattr(kern, "exl3_rows")
            and hasattr(kern, "relu2_rot_in")
        )
        fp8_on = (
            is_cuda
            and (_S.get("CASCADE3_FP8_PREFILL") != "0")
            and kern is not None
            and getattr(kern, "fp8_prefill", True)
            and hasattr(kern, "shared_relu2_prefill_fp8")
        )

        if regime != "chunk" and not sm121_on:
            return self._fallback_mlp().bind(regime, device, rows)
        if regime == "chunk" and not fp8_on:
            return self._fallback_mlp().bind(regime, device, rows)

        up_w, down_w = self.up_w, self.down_w
        li = self.logical_intermediate
        I_pad = up_w.out_features
        rows_max = self.rows_max
        fallback_s = self._fallback_mlp().bind(regime, device, rows)[0]
        fn_rows = getattr(kern, "exl3_rows", None)
        fn_r2_rot = getattr(kern, "relu2_rot_in", None)
        fn_shared_fp8 = getattr(kern, "shared_relu2_prefill_fp8", None)

        def _run_fused_rows(x: torch.Tensor) -> torch.Tensor:
            u = fn_rows(x, up_w, f32=False, v_cut=I_pad)
            xh = fn_r2_rot(u, down_w, logical_width=(li if li < I_pad else 0))
            return fn_rows(None, down_w, xh=xh, f32=False, v_cut=down_w.out_unpadded)

        if regime != "chunk":
            def run_rows(ctx, x: torch.Tensor) -> torch.Tensor:
                M = int(x.shape[0])
                if M == 0:
                    return x.new_empty((0, down_w.out_unpadded))
                if x.is_cuda and x.dtype == torch.bfloat16 and M <= rows_max:
                    return _run_fused_rows(x)
                return fallback_s(ctx, x)

            return [
                Step(
                    self.name,
                    f"{self.name}/{regime}",
                    run_rows,
                    Props(True, "R", False),
                    launches=("k_exl3_rows128.up", "k_exl3_rows128.relu2_rot_in", "k_exl3_rows128.down"),
                    scalars={"label": self.label, "width": li, "fused_rows": True},
                )
            ]

        def run_chunk(ctx, x: torch.Tensor) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                return x.new_empty((0, down_w.out_unpadded))
            if x.is_cuda and x.dtype == torch.bfloat16:
                if M <= rows_max and sm121_on:
                    return _run_fused_rows(x)
                if M > rows_max:
                    return fn_shared_fp8(x, up_w, down_w, logical_intermediate=li)
            return fallback_s(ctx, x)

        return [
            Step(
                self.name,
                f"{self.name}/chunk",
                run_chunk,
                Props(False, "G", False),
                launches=("k_exl3_relu2_fp8.shared_bridge",),
                scalars={"label": self.label, "width": li, "fused_fp8": True},
            )
        ]


class Cascade3FP32Format(Format):
    """Exact FP32 linear format for Cascade-3 router weights (`gate.weight` stored in FP32)."""

    name = "cascade3_fp32"

    def __init__(self, rows_max: int = 64, kernels=None):
        self.rows_max = int(rows_max)
        self.kernels = kernels

    def handles(self, w) -> bool:
        return torch.is_tensor(w) and w.dtype == torch.float32

    def bind(self, w: torch.Tensor, regime: str, device=None, rows: int | None = None) -> Product:
        R = self.rows_of(regime, rows)
        sm121_knob = _S.get("CASCADE3_SM121_KERNELS") != "0"
        kern_route = (
            getattr(self.kernels, "fp32_rows", None)
            if (self.kernels is not None and getattr(self.kernels, "sm121_rows", True) and sm121_knob)
            else None
        )
        is_row = regime != "chunk" and R <= self.rows_max

        def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
            M = int(x2.shape[0])
            if M == 0:
                y = x2.new_empty((0, w.shape[0]), dtype=torch.float32 if f32 else x2.dtype)
            elif is_row:
                if kern_route is not None and x2.is_cuda:
                    y = kern_route(x2, w)
                else:
                    # Strictly row-invariant FP32 GEMV across M=1..64.
                    y = torch.cat([F.linear(x2[i : i + 1].float(), w) for i in range(M)], dim=0)
            else:
                y = F.linear(x2.float(), w)
            if not f32 and y.dtype != x2.dtype:
                y = y.to(x2.dtype)
            return y if out is None else out.copy_(y)

        props = Props(True, "R", True) if is_row else Props(False, "G", False)
        return Product(
            run,
            props,
            launches=("cascade3_fp32.gemv" if (is_row and kern_route is not None) else ("cascade3_fp32.rows" if is_row else "cascade3_fp32.chunk"),),
            scalars={
                "format": self.name,
                "N": int(w.shape[0]),
                "K": int(w.shape[1]),
                "dtype": "float32",
                "fused_gemv": bool(is_row and kern_route is not None),
            },
        )
