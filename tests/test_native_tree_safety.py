"""CPU memory-safety checks for the native lattice walk (no engine or GPU)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from engine import native_tree


def _module():
    try:
        return native_tree.module()
    except Exception as exc:  # a host without the optional C++ toolchain uses the Python path
        pytest.skip(f"native tree extension unavailable: {exc}")


def test_native_walk_and_lattice_reject_malformed_tensors():
    mod = _module()
    L, k = 2, 2
    blob = torch.tensor([0, 0, 0, 10, 11, 12, 13], dtype=torch.int64)
    logp = torch.zeros(L, k, k, dtype=torch.float32)
    assert list(mod.walk(blob, L, k)) == [10, 12]
    assert mod.lattice(blob, logp, L, k, 1, [10], 4)[0]

    with pytest.raises(RuntimeError, match="wrong length"):
        mod.walk(blob[:-1], L, k)
    with pytest.raises(RuntimeError, match="initial index"):
        mod.walk(torch.tensor([2, 0, 0, 10, 11, 12, 13]), L, k)
    with pytest.raises(RuntimeError, match="int64"):
        mod.walk(blob.to(torch.int32), L, k)
    with pytest.raises(RuntimeError, match="predecessor index"):
        mod.walk(torch.tensor([0, 2, 0, 10, 11, 12, 13]), L, k)
    with pytest.raises(RuntimeError, match=r"\[L, k, k\]"):
        mod.lattice(blob, torch.zeros(2, 2, 3), L, k, 1, [10], 4)
    with pytest.raises(RuntimeError, match="positive"):
        mod.walk(blob, 0, k)
    with pytest.raises(RuntimeError, match="non-negative"):
        mod.lattice(blob, logp, L, k, 1, [10], -1)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
