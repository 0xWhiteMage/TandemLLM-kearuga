"""`norm.gated`: a recurrent mixer's output norm, gated (ENG-498, R24; design 3.3).

    NormGated(weight, eps, sigmoid=False, rows=None, chunk=None, chunk_ok=None)

y = bf16(bf16(w * bf16(norm(o))) * act(z)) over head rows, act silu (or sigmoid). Rows on tools/fn_kernels.gated_norm
(one program a head row: R), a chunk on tools/fn_prefill_kernels.gated_norm_rows where `gated_norm_ok` takes the
shapes, else the row kernel; a family's own kernels handed in replace them (`rows(o, z, w, eps, sigmoid)`,
`chunk(...)`). Off a device the torch reference (the shared kernels have no host branch).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


def _gated_row(o, z, w, eps, sigmoid):
    v = o.float()
    n = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    y = (w.float() * n.float()).to(torch.bfloat16)
    g = torch.sigmoid(z.float()) if sigmoid else F.silu(z.float())
    return (y.float() * g).to(torch.bfloat16)


def _gate_then_norm_row(o, z, w, eps, sigmoid, group_size: int | None):
    """Gate BEFORE grouped RMSNorm: rmsnorm_grouped(o * act(z), eps) * w."""
    of, zf = o.float(), z.float()
    g = torch.sigmoid(zf) if sigmoid else F.silu(zf)
    xg = of * g
    if group_size is not None:
        orig_shape = xg.shape
        flat = xg.reshape(orig_shape[0], -1, group_size)
        var = flat.pow(2).mean(-1, keepdim=True)
        normed = (flat * torch.rsqrt(var + eps)).reshape(orig_shape)
    else:
        var = xg.pow(2).mean(-1, keepdim=True)
        normed = xg * torch.rsqrt(var + eps)
    wf = w.float().reshape(1, *([1] * (normed.ndim - 2)), -1) if w.ndim == 1 and normed.ndim > 2 else w.float()
    if w.ndim == 1 and normed.ndim >= 2 and w.shape[0] == normed.shape[1] * (normed.shape[2] if normed.ndim == 3 else 1):
        normed = normed.reshape(normed.shape[0], -1) * w.float()
        return normed.reshape(o.shape).to(o.dtype)
    return (normed * wf).to(o.dtype)


def gated_reference(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, sigmoid: bool,
                    norm_before_gate: bool = True, group_size: int | None = None) -> torch.Tensor:
    """A row at a time (a CPU's vector math may round a value by where it sits in the vector)."""
    if not norm_before_gate:
        return torch.cat([_gate_then_norm_row(o[i:i + 1], z[i:i + 1], w, eps, sigmoid, group_size)
                          for i in range(o.shape[0])])
    return torch.cat([_gated_row(o[i:i + 1], z[i:i + 1], w, eps, sigmoid) for i in range(o.shape[0])])


@register
class NormGated(Op):
    name = "norm.gated"

    def __init__(self, weight, eps: float, sigmoid: bool = False, rows=None, chunk=None, label: str = "",
                 norm_before_gate: bool = True, group_size: int | None = None):
        self.weight, self.eps, self.sigmoid, self.rows, self.chunk, self.label = weight, eps, bool(sigmoid), rows, chunk, label
        self.norm_before_gate = bool(norm_before_gate)
        self.group_size = None if group_size is None else int(group_size)

    def weights(self) -> dict:
        return {"weight": self.weight}

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        w, eps, sg = self.weight, self.eps, self.sigmoid
        nbg, gs = self.norm_before_gate, self.group_size
        host = device is None or torch.device(device).type != "cuda"
        if regime == "chunk" and self.chunk is not None:
            fn, kind, props = (lambda o, z: self.chunk(o, z, w, eps, sg)), "chunk", Props(True, "R", False)
        elif self.rows is not None:
            fn, kind, props = (lambda o, z: self.rows(o, z, w, eps, sg)), "rows", Props(True, "R", True)
        elif not nbg:
            if not host:
                from tools.k_gdp import gate_then_grouped_rmsnorm

                fn = lambda o, z: gate_then_grouped_rmsnorm(o, z, w, eps, sg, gs)
                kind, props = "k_gdp.gate_then_grouped_rmsnorm", Props(True, "R", True)
            else:
                fn = lambda o, z: gated_reference(o, z, w, eps, sg, norm_before_gate=False, group_size=gs)
                kind, props = "gated_reference", Props(True, "R", True)
        elif host:
            fn, kind, props = (lambda o, z: gated_reference(o, z, w, eps, sg)), "gated_reference", Props(True, "R", True)
        elif regime == "chunk":
            from tools import fn_kernels as FK
            from tools import fn_prefill_kernels as PK

            def fn(o, z):
                return PK.gated_norm_rows(o, z, w, eps, sg) if PK.gated_norm_ok(o, z) else FK.gated_norm(o, z, w, eps, sg)
            kind, props = "fn_prefill_kernels.gated_norm_rows", Props(True, "R", False)
        else:
            from tools import fn_kernels as FK
            fn, kind, props = (lambda o, z: FK.gated_norm(o, z, w, eps, sg)), "fn_kernels.gated_norm", Props(True, "R", True)
        sc = {"label": self.label, "eps": eps, "sigmoid": sg}
        if not nbg:
            sc["norm_before_gate"] = False
        if gs is not None:
            sc["group_size"] = gs
        return [Step(self.name, f"{self.name}/{regime}", lambda ctx, o, z: fn(o, z), props, launches=(kind,),
                     scalars=sc)]

    def reference(self, ctx, o, z):
        return gated_reference(o, z, self.weight, self.eps, self.sigmoid,
                               norm_before_gate=self.norm_before_gate, group_size=self.group_size)
