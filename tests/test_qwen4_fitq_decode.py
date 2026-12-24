"""Host-side tests for the FITQ 1.0 codec and lookup table decoder."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from engine.models.qwen4_moe import fitq_loader as F

_FIX = Path(__file__).parent / "fixtures" / "fitq_golden_vectors.json"
_GOLDEN = json.loads(_FIX.read_text(encoding="utf-8"))


def test_decode_rings_matches_fitq_spec_vectors():
    for code, g in _GOLDEN.items():
        words = torch.tensor(g["words"], dtype=torch.int64)
        q = F.decode_rings(words, 256, code)
        assert q.shape == (2, 256), code
        assert q[0, :32].tolist() == g["q_head"], code
        assert int(q.long().sum()) == g["q_sum"], code


def _hadamard_matrix(b: int) -> torch.Tensor:
    h = torch.tensor([[1.0]])
    while h.shape[0] < b:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(b)


def test_fwht_matches_block_hadamard_and_unrotate_roundtrips():
    torch.manual_seed(7)
    for block in (2, 4, 8, 16):
        x = torch.randn(3, 32)
        got = F._fwht(x, block)
        h = _hadamard_matrix(block)
        want = torch.cat([x[:, i:i + block] @ h.t() for i in range(0, 32, block)], dim=1)
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), block

    w = torch.randn(8, 16)
    sig_in = torch.where(torch.rand(16) > 0.5, -1.0, 1.0)
    sig_out = torch.where(torch.rand(8) > 0.5, -1.0, 1.0)

    def forward(x):
        y = x * sig_in
        y = F._fwht(y, 4)
        y = y * sig_out[:, None]
        return F._fwht(y.t(), 2).t()

    w_rot = forward(w)
    got = F.unrotate(w_rot, sig_in.unsqueeze(0).unsqueeze(0), 4, sig_out.unsqueeze(0), 2)
    assert torch.allclose(got[0], w, atol=2e-5, rtol=2e-5)


def test_int8row_table_decodes_codes_and_scales():
    codes = torch.arange(24, dtype=torch.uint8).reshape(4, 6)
    scales = torch.tensor([0.5, 1.0, 2.0, 0.25], dtype=torch.float16)
    table = F.FitqInt8RowTable(codes, scales)
    out = table.fetch_device(torch.tensor([[0, 2], [3, 1]], dtype=torch.long), torch.float32)
    assert out.shape == (2, 12)
    want = torch.empty(2, 12)
    for r, ids in enumerate(((0, 2), (3, 1))):
        for j, row in enumerate(ids):
            want[r, j * 6:(j + 1) * 6] = (codes[row].float() - 128.0) * scales[row].float()
    assert torch.allclose(out, want)
