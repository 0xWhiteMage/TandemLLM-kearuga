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


def test_release_retries_after_database_contention(tmp_path):
    import sqlite3
    path = tmp_path / "ledger"
    owner = Ledger(path, "text", "enforce")
    peer = Ledger(path, "ocr", "enforce")
    assert owner.change("lane", "admit", 100, 0)
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        assert owner.change("lane", "released")
        assert owner.change("lane", "released")
        assert owner.report()["pending_releases"] == 1
    assert owner.change("lane", "admit", 2, 0)
    assert owner.report()["pending_releases"] == 0
    assert owner.report()["finished"] == 1
    assert peer.change("load", "loading", 15, 2)


def test_process_exit_reaps_abandoned_claim(tmp_path):
    import subprocess
    import sys
    path = tmp_path / "ledger"
    owner = Ledger(path, "text", "enforce")
    script = ("from server.resource_claims import Ledger; import sys; "
              "ledger = Ledger(sys.argv[1], 'ocr', 'enforce'); "
              "assert ledger.change('load', 'loading', 100, 0); print('ready', flush=True); input()")
    with subprocess.Popen([sys.executable, "-c", script, str(path)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "ready"
            assert not owner.change(1, "admit", 50, 20)
        finally:
            child.terminate()
            child.wait(timeout=5)
    assert owner.change(1, "admit", 50, 20)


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
        follower = asyncio.create_task(pool.acquire("m-fast"))
        await asyncio.sleep(0)
        job.cancel()
        try:
            await job
        except asyncio.CancelledError:
            pass
        from fastapi import HTTPException
        try:
            await asyncio.wait_for(follower, 3)
        except HTTPException as error:
            assert error.status_code == 503
        else:
            raise AssertionError("a cancelled startup returned a worker")
        assert not pool._loading and not pool._reserved_ports
        assert pool.claims.report()["active"] == 0 and pool.claims.report()["finished"] == 1
    asyncio.run(run())


def test_disconnect_releases_one_worker_lease_before_idle_eviction(tmp_path):
    import json
    from server import ocr_gateway as gateway
    from test_ocr_gateway import _build_test_pool

    async def run(stage):
        clock = [1000.0]
        pool, _, _, _ = _build_test_pool(str(tmp_path), clock_state=clock)
        pool.claims = Ledger(tmp_path / "disconnect", "ocr", "enforce")
        app = gateway.build_app(pool)
        blocked = asyncio.Event()
        body = json.dumps(dict(model="fast", messages=[], stream=True)).encode()
        scope = dict(type="http", asgi=dict(version="3.0", spec_version="2.4"),
                     path="/v1/chat/completions", method="POST", headers=[],
                     query_string=b"", http_version="1.1")
        delivered = False

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return dict(type="http.request", body=body, more_body=False)
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == stage and not message.get("more_body"):
                blocked.set()
                await asyncio.Event().wait()

        try:
            with patch.object(pool, "release", wraps=pool.release) as release:
                job = asyncio.create_task(app(scope, receive, send))
                await asyncio.wait_for(blocked.wait(), 8)
                clock[0] += 3601
                assert not await pool.reap_idle_once()
                assert pool._workers["m-fast"].inflight == 1
                job.cancel()
                try:
                    await job
                except asyncio.CancelledError:
                    pass
                release.assert_awaited_once()
                assert pool._workers["m-fast"].inflight == 0
                assert pool.claims.report()["active"] == 0
                assert pool.claims.report()["finished"] == 1
                assert not await pool.reap_idle_once()
                clock[0] += 3601
                assert await pool.reap_idle_once() == ["m-fast"]
        finally:
            await pool.shutdown()

    for stage in ("http.response.start", "http.response.body"):
        asyncio.run(run(stage))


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
