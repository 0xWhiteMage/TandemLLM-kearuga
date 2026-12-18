"""`embed.image_rows`: a request's image rows over their placeholders' embeddings, a pre-site op of site 0 (design
D57, R79; ENG-595 round 4 V5).

A prompt with images holds one placeholder token a merged patch; the rows the language model reads there are the
vision tower's. The tower stays its own module behind the sequence's image context (engine/vision.py `MMContext`,
engine/methods/mm_layout.py `LayoutMM`), which the serving glue puts on the state (`part.state.mm`; None or absent for
text). The op reads it; it computes no row itself:

    ImageRows(rope=None)

    the step, a prompt chunk: (ctx, h) -> h with each part's image rows written over its placeholders' rows
    (`mm.embeds(j)`, the image encoded when the first chunk that needs it runs), in the stream's dtype; the stream
    itself (the same tensor) when no part's chunk holds an image row and no rotary is staged
    a decode step or a block: the stream itself (rows after a prompt are text)

The context it reads: `n` (the prompt's rows), `spans` (engine/vision.py `Span`: start, n, image), `embeds(j)`,
`pos3` ([3, n] long on the host, every prompt row's (t, h, w) rotary coordinates) and `axes` (which coordinate each
rotary frequency reads).

`rope` (cos, sin [positions, F], inv fp32 [F]): the language model's 1-D rotary table and its frequencies, for a
model whose attention reads a row's rotary staged by the call (`attn.mla` rope="staged"). With it, a chunk whose
rows' rotary positions are not the staged "pos" (length + row + the state's delta: an image's rows, the text between
images) gets its rows' cos and sin staged in its columns, `part.d["rope_cos"]`, `part.d["rope_sin"]` [M, F]: a row
whose three coordinates are equal (every text row) the table's row at its position, as the 1-D rotary reads it; any
other row engine/vision.py's `mrope_cos_sin` of its coordinates and the context's axes, in the table's dtype. A chunk
whose rows' positions are the staged ones gets none, and its attention reads the table at "pos" as a text request's.

Every row is its own copy: block-invariant and R. A pre-site op on the plain stream (residual.add) makes the site's
input again from the rows it changed (the residual's `pre_step` with the site's norm).
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


def context_of(part):
    """The part's image context, or None (a text sequence)."""
    return getattr(part.state, "mm", None)


@register
class ImageRows(Op):
    name = "embed.image_rows"

    def __init__(self, rope=None):
        if rope is not None:
            cos, sin, inv = rope
            if cos.shape != sin.shape or cos.dim() != 2 or inv.dim() != 1 or cos.shape[1] != inv.numel():
                raise ValueError("rope: cos and sin [positions, F] and their frequencies inv [F]")
        self.rope = rope

    def _chunk(self, p, h, a: int, own: bool = False):
        """Part `p`'s rows of the chunk (h's rows a .., the part's own) with its image rows written in (into `h` when
        `own`, a copy the step made, else into a copy); stages its rotary rows where they are not "pos".
        -> (h, changed)."""
        mm = context_of(p)
        if mm is None:
            return h, False
        s0, M = int(p.start), int(p.M)
        e0 = s0 + M
        if e0 > mm.n:
            raise ValueError(f"a prompt chunk past the prompt ({e0} > {mm.n} rows) with images attached")
        hit = [s for s in mm.spans if s.start < e0 and s.start + s.n > s0]
        if hit:
            h = h if own else h.clone()
            for s in hit:
                x = mm.embeds(s.image)
                lo, hi = max(s.start, s0), min(s.start + s.n, e0)
                off = int(getattr(s, "offset", 0))
                patch = x[off + lo - s.start:off + hi - s.start].to(device=h.device, dtype=h.dtype)
                if h.dim() == 3:
                    patch = patch.unsqueeze(1)
                h[a + lo - s0:a + hi - s0] = patch
        if self.rope is not None:
            self._stage_rope(p, mm, s0, e0)
        return h, bool(hit)

    def _stage_rope(self, p, mm, s0: int, e0: int) -> None:
        pos3 = mm.pos3[:, s0:e0]
        staged = torch.arange(s0, e0, dtype=pos3.dtype) + int(getattr(p.state, "delta", 0))
        other = (pos3[1] != pos3[0]) | (pos3[2] != pos3[0])
        if not bool(other.any()) and torch.equal(pos3[0], staged):
            return
        cos_t, sin_t, inv = self.rope
        dev = cos_t.device
        at = pos3[0].to(dev)
        cos, sin = cos_t[at], sin_t[at]
        if bool(other.any()):
            from engine.vision import mrope_cos_sin
            rows = other.nonzero().view(-1)
            axes = torch.as_tensor(list(mm.axes), dtype=torch.long)
            if axes.numel() != inv.numel():
                raise ValueError(f"{axes.numel()} rotary axes for {inv.numel()} frequencies")
            F_ = inv.numel()
            c, s = mrope_cos_sin(pos3[:, rows], inv.to("cpu"), axes, dtype=cos_t.dtype)
            r = rows.to(dev)
            cos[r], sin[r] = c[:, :F_].to(dev), s[:, :F_].to(dev)
        p.d["rope_cos"], p.d["rope_sin"] = cos.contiguous(), sin.contiguous()

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        scalars = {"rope": None if self.rope is None else int(self.rope[2].numel())}
        if regime != "chunk":
            # a decode step's and a block's rows are text: the stream as it is, no launch
            return [Step(self.name, f"{self.name}/{regime}", lambda ctx, h: h, Props(True, "R", True),
                         scalars=scalars)]

        def run(ctx, h):
            if len(ctx.parts) == 1:
                return self._chunk(ctx.parts[0], h, 0)[0]
            out, changed = h, False
            for p in ctx.parts:
                out, hit = self._chunk(p, out, p.sl.start, own=changed)
                changed = changed or hit
            return out
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), launches=("copy",),
                     scalars=scalars)]

    def reference(self, ctx, h):
        """The arithmetic's definition: every part's image rows over its placeholders' (the same as the step)."""
        return self.bind("chunk")[0](ctx, h)
