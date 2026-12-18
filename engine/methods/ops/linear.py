"""`linear`: x @ w^T on the weight's format (ENG-496, R22; design 3.3).

    Linear(w, formats)                 one weight; the first of `formats` that holds it binds it (the family's order)
    Linear(None, formats, parts=[...]) the parts launched one after the other, their outputs side by side, where the
                                       loader could not fuse them (EXL3 members at different bit widths)

The step takes rows of any leading shape (x [..., K] -> [..., N]): the rows flattened (made contiguous where they
are not), each product on them, viewed back. Its properties are the weakest of its products'. `f32`: the products
asked for fp32 out (a router's scores)."""

from __future__ import annotations

import torch

from engine.methods.formats.base import pick
from engine.methods.ops.base import Op, Step, check_regime
from engine.methods.ops.registry import register


@register
class Linear(Op):
    name = "linear"

    def __init__(self, w=None, formats=(), parts=(), label: str = "", f32: bool = False):
        if (w is None) == (not parts):
            raise ValueError("a linear takes one weight or its parts")
        self.w, self.parts, self.formats, self.label, self.f32 = w, tuple(parts), tuple(formats), label, bool(f32)

    def weights(self) -> dict:
        if self.w is not None:
            return {self.label or "w": self.w}
        return {f"{self.label or 'w'}.{i}": p for i, p in enumerate(self.parts)}

    def products(self, regime: str, device=None, rows: int | None = None) -> list:
        return [pick(self.formats, w).bind(w, regime, device, rows) for w in ((self.w,) if self.w is not None
                                                                             else self.parts)]

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        prods = self.products(regime, device, rows)
        one = len(prods) == 1
        # Direct column-slice writes for multi-part EXL3 slab_rot prefill projections (avoids O(M*N) torch.cat copy).
        slice_spec = None
        if not one and regime == "chunk" and all(
            p.scalars.get("format") == "exl3"
            and p.scalars.get("chunk") == "slab_rot"
            and p.scalars.get("cut") is None
            and "N" in p.scalars
            for p in prods
        ):
            fp32_flags = {bool(p.scalars.get("out_fp32")) for p in prods}
            if len(fp32_flags) == 1:
                widths = [int(p.scalars["N"]) for p in prods]
                offs = []
                cur = 0
                for w_n in widths:
                    offs.append((cur, cur + w_n))
                    cur += w_n
                slice_spec = (cur, tuple(offs), self.f32 or next(iter(fp32_flags)))

        def run(ctx, x, out=None):
            lead = x.shape[:-1]
            x2 = x.reshape(-1, x.shape[-1])
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            if one:
                y = prods[0](x2, out, self.f32)
            elif slice_spec is not None and x2.is_cuda:
                total_n, offs, is_f32 = slice_spec
                if out is not None:
                    y = out.view(-1, total_n)
                else:
                    y = torch.empty((x2.shape[0], total_n), dtype=torch.float32 if is_f32 else x2.dtype, device=x2.device)
                for p, (a, b) in zip(prods, offs):
                    dst = y[:, a:b]
                    r = p(x2, dst, self.f32)
                    if r is not dst:
                        dst.copy_(r)
            else:
                y = torch.cat([p(x2, None, self.f32) for p in prods], -1)
                if out is not None:
                    out.copy_(y.view(*lead, y.shape[-1]))
                    return out
            return y.view(*lead, y.shape[-1])
        props = prods[0].props
        for p in prods[1:]:
            props = props.weakest(p.props)
        return [Step(self.name, f"{self.name}/{regime}", run, props,
                     launches=tuple(x for p in prods for x in p.launches),
                     scalars={"label": self.label, "f32": self.f32, "products": [p.scalars for p in prods]})]
