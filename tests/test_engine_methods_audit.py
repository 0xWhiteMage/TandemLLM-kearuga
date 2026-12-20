"""Regression tests for the engine-methods audit findings (CPU only)."""
from __future__ import annotations

import builtins
import collections
import json
import os
import queue
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
from safetensors.torch import save_file

from engine.decision.batcher import Batcher, _Job
from engine.decision.fake import FakeModel
from engine.decision.registry import Registry
from engine.drafters import dflash2
from engine.drafters.dspark import DSparkDrafter
from engine.drafters.lilicorr import LiLiCorrModel
from engine.generative.slot import Slot
from engine.methods.formats.mxfp8 import dequant_mxfp8_block32, quantize_weight_to_mxfp8
from engine.methods.mtp_drafter import MTPTreeDrafter
from engine.methods.stage_store import MAGIC, _HDR, SideStore


def test_dflash2_weight_cache_uses_the_snapshot_key(tmp_path, monkeypatch):
    monkeypatch.setattr(dflash2, "_WEIGHTS", {})
    save_file({"a.weight": torch.ones(1), "b.weight": torch.zeros(1)},
              str(tmp_path / "model.safetensors"))
    first = dflash2.load_weights(str(tmp_path), "cpu", torch.float32)
    second = dflash2.load_weights(str(tmp_path), "cpu", torch.float32)
    assert first is second
    assert set(dflash2._WEIGHTS) == {(str(tmp_path), "cpu", torch.float32)}


def test_slot_failed_gate_acquire_does_not_release():
    class Gate:
        def __init__(self):
            self.releases = 0

        def acquire(self, timeout=None):
            return False

        def release(self):
            self.releases += 1

    class Model:
        name = "fake"

        def role(self):
            return "fake"

    gate = Gate()
    slot = Slot(Model(), role="fake", gate=gate, log=lambda _: None)
    slot.state = "loaded"
    assert slot.run([], max_new=1, budget_ms=1, held=False, wait_s=0) == {"why": "idle_wait"}
    assert gate.releases == 0


class _RowsModel:
    name = "rows"

    def predict_rows(self, rows):
        return [{"row": row} for row in rows], [1] * len(rows), "eager"


class _RecordingGate:
    def __init__(self):
        self.timeouts = []
        self.releases = 0

    def acquire(self, timeout=None):
        self.timeouts.append(timeout)
        return True

    def release(self):
        self.releases += 1


def _bare_batcher(gate):
    b = Batcher.__new__(Batcher)
    b.model = _RowsModel()
    b.gate = gate
    b.collate = "call"
    b.max_batch = 64
    b.clock = lambda: 100.0
    b.deadline_missed = 0
    b.errors = 0
    b.on_error = None
    b.forwards = 0
    b.rows_total = 0
    b.last_path = None
    b.forward_ms = collections.deque(maxlen=200)
    b.batch_rows = collections.deque(maxlen=200)
    b._depth_lock = threading.Lock()
    return b


def test_batcher_mixed_deadlines_keep_the_finite_timeout():
    gate = _RecordingGate()
    b = _bare_batcher(gate)
    jobs = [_Job([1], None, 100.0), _Job([2], 100.05, 100.0)]
    b._run(jobs)
    assert len(gate.timeouts) == 1
    assert gate.timeouts[0] == pytest.approx(0.05)
    assert all(j.future.done() and not j.future.exception() for j in jobs)


def test_batcher_stop_does_not_return_while_worker_is_alive():
    class EarlyThread:
        def __init__(self):
            self.join_timeouts = []

        def join(self, timeout=None):
            self.join_timeouts.append(timeout)

        def is_alive(self):
            return True

    b = Batcher.__new__(Batcher)
    b.q = queue.Queue()
    b.thread = EarlyThread()
    b.model = types.SimpleNamespace(name="slow")
    with pytest.raises(RuntimeError, match="did not stop"):
        b.stop()
    assert b.thread.join_timeouts == [None]


class _SlowWarm(FakeModel):
    def __init__(self):
        super().__init__("slow-warm")
        self.started = threading.Event()
        self.release = threading.Event()

    def warm_question(self):
        self.started.set()
        self.release.wait(5)
        return super().warm_question()


def test_registry_refuses_unload_while_warming():
    model = _SlowWarm()
    reg = Registry([model], gate=threading.Lock(), log=lambda _: None)
    try:
        reg.load(model.name)
        assert model.started.wait(2)
        assert reg.state[model.name] == "warming"
        assert reg.unload(model.name) is False
        assert reg.state[model.name] == "warming"
    finally:
        model.release.set()
    for _ in range(100):
        if reg.state[model.name] == "loaded":
            break
        time.sleep(0.02)
    assert reg.state[model.name] == "loaded"
    assert model.loaded
    assert reg.unload(model.name)


def test_dspark_reduced_head_gathers_markov_bias():
    d = DSparkDrafter.__new__(DSparkDrafter)
    d.head = torch.tensor([[1.0], [0.0]])
    d.head_index = torch.tensor([1, 3])
    d.markov = True
    d.cfg = types.SimpleNamespace(markov_rank=1, enable_confidence_head=False)
    d.eng = types.SimpleNamespace(device="cpu")
    d.last_conf = None

    class Module:
        def markov_latent(self, prev):
            return prev.float().unsqueeze(-1)

        def markov_bias(self, latent):
            return torch.tensor([[0.0, 0.0, 0.0, 10.0],
                                 [0.0, 0.0, 0.0, 10.0]])

    # The reduced logits are [1, 0]; the gathered bias is [0, 10], so both
    # rows select reduced row 1, whose full-vocabulary id is 3.
    assert d._tokens_from(Module(), torch.zeros(2, 1), anchor=0) == [3, 3]


def test_mxfp8_ue8m0_sentinel_scales_are_decoded():
    for byte in (0, 255):
        weight = torch.ones(32, 32, dtype=torch.float32)
        scale = torch.full((32, 1), byte, dtype=torch.uint8)
        qweight, exponents = quantize_weight_to_mxfp8(weight, scale)
        dequant = dequant_mxfp8_block32(qweight, exponents)
        assert torch.isfinite(dequant).all()
        if byte == 0:
            reference, _ = quantize_weight_to_mxfp8(weight, torch.full((32, 1), 2.0**-127))
            assert torch.equal(qweight, reference)
        else:
            assert torch.count_nonzero(qweight.float()) == 0
            assert torch.equal(dequant, torch.zeros_like(dequant))


def test_lilicorr_topk_one_has_no_phantom_sibling():
    ids = torch.tensor([[7], [8]])
    start = torch.tensor([3.0])
    pairs = torch.tensor([[[4.0]]])
    out = LiLiCorrModel.walk(ids, start, pairs)
    assert out.shape == (2, 4)
    assert out[:, 0].tolist() == [7.0, 8.0]
    assert out[:, 1].tolist() == [1.0, 1.0]
    assert out[:, 2].tolist() == [7.0, 8.0]
    assert out[:, 3].tolist() == [0.0, 0.0]
    multi = LiLiCorrModel.walk_multi(ids.unsqueeze(0), start.unsqueeze(0), pairs.unsqueeze(0))
    assert multi.shape == (1, 2, 4)
    assert multi[0, :, 3].tolist() == [0.0, 0.0]


def test_mtp_propose_and_append_reject_cache_overflow():
    from engine.drafters.mtp import MTPDrafter, _MTPCache
    cfg = types.SimpleNamespace(num_key_value_heads=1, head_dim=1)
    cache = _MTPCache(cfg, 2, "cpu")
    k = torch.zeros(1, 1, 2, 1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cache holds"):
        cache.append(k, k, 1)

    d = MTPDrafter.__new__(MTPDrafter)
    d.eng = types.SimpleNamespace(device="cpu")
    d.w = None
    d.cfg = None
    d.h_last = torch.zeros(1, 1)
    d.depth = 2
    d.cache = cache
    d.stats = {"calls": 0, "proposed": 0}
    with pytest.raises(ValueError, match="cache holds"):
        d.propose([4, 5], 2)
    assert cache.length == 0


class _StageState:
    def __init__(self):
        self.sec = torch.tensor([3.0, 4.0])
        self.rows = torch.arange(8, dtype=torch.float32).reshape(4, 2)

    def sections(self):
        return {"sec": self.sec}

    def views(self):
        return [("rows", self.rows, 0)]


def _stage_file(tmp_path):
    state = _StageState()
    store = SideStore(state, 1 << 20, root=str(tmp_path), name="segments")
    key = b"key"
    store.snapshot(key, 2, keep=True)
    return store, key, state


def test_stage_store_load_roundtrips_without_unbounded_reads(tmp_path, monkeypatch):
    store, key, state = _stage_file(tmp_path)
    real_open = builtins.open

    class GuardedOpen:
        def __init__(self, *args, **kwargs):
            self.f = real_open(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.f.close()

        def read(self, n=-1):
            assert n >= 0, "unbounded segment read"
            return self.f.read(n)

        def __getattr__(self, name):
            return getattr(self.f, name)

    monkeypatch.setattr(builtins, "open", GuardedOpen)
    restored = SideStore(state, 1 << 20, root=str(tmp_path), name="segments")
    entry = restored._load(key)
    assert entry is not None
    assert entry.sections[0].tolist() == state.sec.tolist()
    assert entry.rows[0].tolist() == state.rows[:2].tolist()


def test_stage_store_rejects_a_corrupt_header_length(tmp_path):
    store, key, _ = _stage_file(tmp_path)
    path = store._path(key)
    with open(path, "rb") as f:
        raw = bytearray(f.read())
    raw[8:12] = (0xFFFFFFFF).to_bytes(4, "little")
    with open(path, "wb") as f:
        f.write(raw)
    restored = SideStore(_StageState(), 1 << 20, root=str(tmp_path), name="segments")
    assert restored._load(key) is None
    assert restored.stats["files_bad"] == 1
    assert not os.path.exists(path)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
