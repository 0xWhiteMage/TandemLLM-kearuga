"""Cross-process headroom, lease cleanup and deployment snapshots."""

import asyncio
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import capabilities, slots
from server.resource_claims import Ledger, shortfall


def test_same_pool_and_release(tmp_path):
    path = str(tmp_path / "claims.db")
    with patch.dict(os.environ, TANDEM_CLAIM_DB=path, TANDEM_CLAIM_MODE="enforce"):
        admission = slots.Admission(20, meminfo=lambda: {"MemAvailable": 100})
    ocr = Ledger(path, "ocr", "enforce")
    assert ocr.change("load", "loading", 50, 30)
    assert not admission.reserve(1, 40)[0]
    assert admission.reserve(1, 30, kv=10, rows=8)[0]
    assert not admission.forwards(1, 9, ws=24)[0]
    admission.prefilled(1)
    assert not ocr.change("second", "loading", 25, 5)
    admission.release(1)
    admission.release(1)
    assert admission.claims.report()["finished"] == 1
    assert ocr.change("second", "loading", 25, 5)
    for k in ("second", "load"):
        ocr.change(k, "released")
    assert ocr.report()["active"] == 0


def test_shadow_and_discrete_domains(tmp_path):
    file = tmp_path / "claims.db"
    a, b = Ledger(file, "text"), Ledger(file, "ocr")
    assert a.change(1, "prefill", 99, 0)
    assert b.change(2, "loading", 99, 0)
    assert b.report()["conflicts"] == 1
    other = Ledger(file, "text", "enforce", "device:1")
    assert other.change(3, "prefill", 10, 0)
    peak = {"weights": ("device", 32), "staging": ("host", 10), "swap": ("nvme", 100)}
    assert shortfall({"unified": 40, "nvme": 128}, peak, unified=True) == {"unified": 2}
    assert shortfall({"host": 100, "device": 8, "nvme": 128}, peak) == {"device": 24}
    est = dict(parts=[{"id": "weights", "gb": 16}], fits=True, notes=[])
    capabilities.check_device(est, dict(pool="device", total_bytes=8 << 30))
    assert not est["fits"] and "8.00 GiB" in est["notes"][0]


def test_cancelled_loader_returns_its_claim(tmp_path):
    from test_ocr_gateway import _build_test_pool

    async def run():
        pool, _, _, _ = _build_test_pool(str(tmp_path))
        pool.claims = Ledger(tmp_path / "db", "ocr", "enforce")
        entered = asyncio.Event()
        async def stall(worker):
            entered.set()
            await asyncio.Event().wait()
        pool._wait_healthy = stall
        job = asyncio.create_task(pool.acquire("m-fast"))
        await asyncio.wait_for(entered.wait(), 3)
        job.cancel()
        try:
            await job
        except asyncio.CancelledError:
            pass
        assert not pool._loading and not pool._reserved_ports
        assert pool.claims.report()["active"] == 0 and pool.claims.report()["finished"] == 1
    asyncio.run(run())


def test_effective_deployment_and_stale_generation():
    state = dict(engine=object(), started=1, device="cpu", max_len=1024, pool=SimpleNamespace(
        slots=[SimpleNamespace(busy=True), SimpleNamespace(busy=False)]))
    profile = {"format": "bf16", "name": "a", "weights": "private"}
    doc = capabilities.snapshot(state, profile, 1024, now=2)
    assert doc["limits"]["slots"] == 2 and doc["capacity"]["idle_slots"] == 1
    assert not doc["features"]["vision"] and "private" not in repr(doc)
    assert capabilities.snapshot(state, profile, 2048)["generation"] == doc["generation"]
    state.update(vision=object(), started=3)
    assert capabilities.snapshot(state, profile, 2048)["generation"] != doc["generation"]
    state["draining"] = True
    assert not capabilities.snapshot(state, profile, None)["ready"]


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
