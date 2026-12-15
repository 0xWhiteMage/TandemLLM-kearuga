"""Contract tests for the short-block BF16 projection shared by model descriptions."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.methods.formats.bf16_rows import row_invariant_bf16  # noqa: E402
from engine.models.lightonocr import describe as light  # noqa: E402
from engine.models.paddleocr_vl import describe as paddle  # noqa: E402


def test_row_identity_and_output_storage():
    generator = torch.Generator().manual_seed(7)
    w = torch.randn(19, 96, dtype=torch.bfloat16, generator=generator)
    for family in (light, paddle):
        assert "engine/methods/formats/bf16_rows.py" in family.manifest().modules
        fmt = family.row_invariant_bf16(torch.device("cpu"), family.BLOCK_ROWS)
        for count in (0, 1, 7, family.BLOCK_ROWS):
            x = torch.randn(count, 96, dtype=w.dtype, generator=generator)
            product = fmt.bind(w, "block", rows=count)
            assert product.props.block_invariant
            for f32 in (False, True):
                dtype = torch.float32 if f32 else w.dtype
                out = torch.empty(count, w.shape[0], dtype=dtype)
                assert product(x, out, f32) is out
                y = product(x, f32=f32)
                assert y.dtype == dtype and y.shape == out.shape and torch.equal(y, out)
                for i in range(count):
                    ref = F.linear(x[i:i + 1].float(), w.float()).to(dtype)
                    assert torch.equal(y[i:i + 1], ref)


def test_device_dispatch_and_block_limits():
    # Exercise the actual selector without loading an extension or allocating a GPU tensor.
    from tools import k_nvfp4_moe, k_sm121_mma

    fmt = row_invariant_bf16(torch.device("cuda"), 64)
    out = torch.empty(64, 16, dtype=torch.bfloat16)
    with patch.object(k_sm121_mma, "is_sm12x_cuda") as capable, \
            patch.object(k_sm121_mma, "bf16_linear_mma_rows_cuda", return_value=out) as mma, \
            patch.object(k_nvfp4_moe, "_load_sm121a_ext") as native:
        for width, supported, use_mma in ((64, True, True), (96, True, False), (64, False, False)):
            capable.return_value = supported
            mma.reset_mock()
            native.reset_mock()
            w = torch.zeros(16, width, dtype=out.dtype)
            x = SimpleNamespace(is_cuda=True, dtype=w.dtype, shape=(64, width), device=torch.device("cuda"))
            fmt.bind(w, "block", rows=64)(x, out)
            assert mma.called == use_mma
            assert native.return_value.bf16_linear_rows_cuda.called == (not use_mma)
        for limit in (32, 64):
            fmt = row_invariant_bf16(torch.device("cuda"), limit)
            for regime, count in (("chunk", 1), ("block", limit + 1)):
                prod = fmt.bind(w, regime, rows=count)
                assert not prod.props.block_invariant
                rows = torch.ones(count, 64, dtype=w.dtype)
                with patch.object(k_nvfp4_moe, "bf16_linear_rows_cuda", side_effect=AssertionError):
                    assert torch.equal(prod(rows), F.linear(rows, w))


def test_hip_uses_the_portable_projection():
    with patch.object(torch.version, "hip", "test", create=True):
        fmt = row_invariant_bf16(torch.device("cuda"), 32)
    assert fmt.rows is row_invariant_bf16(torch.device("cpu"), 32).rows


def test_invalid_row_limit():
    for limit in (0, 65):
        try:
            row_invariant_bf16(torch.device("cpu"), limit)
        except ValueError:
            continue
        raise AssertionError(f"unverified BF16 block width {limit} accepted")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
