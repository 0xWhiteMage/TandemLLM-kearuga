"""Verify the shared BF16 projection on aligned and unaligned inputs on a Spark."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from engine.methods.formats.bf16_rows import row_invariant_bf16  # noqa: E402


def test_block_and_chunk_bits():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7)
    for width in (64, 96, 256):
        w = torch.randn(128, width, dtype=torch.bfloat16, device=device, generator=generator)
        x = torch.randn(65, width, dtype=w.dtype, device=device, generator=generator)
        for limit in (32, 64):
            fmt = row_invariant_bf16(device, limit)
            for f32 in (False, True):
                row = fmt.bind(w, "row", rows=1)
                expected = torch.cat([row(r[None, :], f32=f32) for r in x[:limit]])
                for n in (0, 1, 7, limit):
                    block = fmt.bind(w, "block", rows=n)
                    out = torch.empty_like(expected[:n])
                    assert block(x[:n], out=out, f32=f32) is out
                    assert torch.equal(out, expected[:n]), (width, limit, n, f32)
                for regime, n in (("chunk", 7), ("block", limit + 1)):
                    result = fmt.bind(w, regime, rows=n)(x[:n], f32=f32)
                    ref = F.linear(x[:n], w)
                    assert torch.equal(result, ref.float() if f32 else ref), (width, limit, regime, f32)


if __name__ == "__main__":
    test_block_and_chunk_bits()
    print("ok")
