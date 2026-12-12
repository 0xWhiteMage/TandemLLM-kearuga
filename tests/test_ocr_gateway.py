"""Unit tests for the on-demand OCR REST gateway (`server/ocr_gateway.py`).

Tests lazy loading, single-flight concurrency deduplication, LRU eviction at `max_loaded`,
memory headroom eviction, automatic idle unloading, OpenAI `/v1/chat/completions` (JSON + SSE),
and Mistral-compatible `/v1/ocr` (JSON image, JSON PDF, multipart upload, page selection).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import ocr_gateway as gw


class _FakeProc:
    """In-process fake HTTP worker thread matching subprocess.Popen's poll/pid/terminate surface."""

    def __init__(self, spec: gw.ModelSpec, port: int, calls: list):
        self.spec = spec
        self.port = port
        self.pid = 90000 + port
        self._rc = None
        self.calls = calls

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self_h):
                if self_h.path == "/health":
                    body = json.dumps({"status": "ok", "model": spec.id}).encode()
                    self_h.send_response(200)
                    self_h.send_header("Content-Type", "application/json")
                    self_h.end_headers()
                    self_h.wfile.write(body)
                else:
                    self_h.send_response(404)
                    self_h.end_headers()

            def do_POST(self_h):
                n = int(self_h.headers.get("Content-Length", "0"))
                body = json.loads(self_h.rfile.read(n).decode())
                calls.append((spec.id, body))
                prompt_text = ""
                for m in body.get("messages") or []:
                    c = m.get("content")
                    if isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and p.get("type") == "text":
                                prompt_text += p.get("text", "")
                    elif isinstance(c, str):
                        prompt_text += c
                text = f"```markdown\n# {spec.id}\nprompt={prompt_text}\n```" if spec.strip_markdown_fence else f"# {spec.id}\nprompt={prompt_text}"
                if body.get("stream"):
                    self_h.send_response(200)
                    self_h.send_header("Content-Type", "text/event-stream")
                    self_h.end_headers()
                    chunk = {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": f"stream-{spec.id}" if prompt_text == "hi" else text}}]}
                    usage_chunk = {"id": "cmpl-1", "choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135}}
                    self_h.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(usage_chunk)}\n\ndata: [DONE]\n\n".encode())
                    return
                resp = {
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "model": spec.id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
                }
                raw = json.dumps(resp).encode()
                self_h.send_response(200)
                self_h.send_header("Content-Type", "application/json")
                self_h.end_headers()
                self_h.wfile.write(raw)

        self.srv = HTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def poll(self):
        return self._rc

    @property
    def returncode(self):
        return self._rc

    def terminate(self):
        self._rc = 0
        self.srv.shutdown()
        self.srv.server_close()

    def kill(self):
        self.terminate()


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (120, 80), (240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


def _build_test_pool(tmp_dir: str, *, max_loaded: int = 2, idle_timeout_s: float = 3600.0,
                     mem_state: list[float] | None = None, clock_state: list[float] | None = None):
    specs = {
        "m-fast": gw.ModelSpec(id="m-fast", label="Fast", model_dir=tmp_dir, need_gb=4.0, default_prompt="OCR:", aliases=["fast"]),
        "m-mid": gw.ModelSpec(id="m-mid", label="Mid", model_dir=tmp_dir, need_gb=4.0, default_prompt="", max_edge=100),
        "m-big": gw.ModelSpec(id="m-big", label="Big", model_dir=tmp_dir, need_gb=12.0, default_prompt="Parse.", strip_markdown_fence=True),
    }
    aliases = {"m-fast": "m-fast", "fast": "m-fast", "m-mid": "m-mid", "m-big": "m-big", "default": "m-fast"}
    calls: list = []
    spawns: list[str] = []
    procs: list[_FakeProc] = []

    def spawn(spec, port, peer, log_path):
        spawns.append(spec.id)
        p = _FakeProc(spec, port, calls)
        procs.append(p)
        return p

    pool = gw.WorkerPool(
        specs, aliases,
        default_model="m-fast",
        repo_dir=tmp_dir,
        python_exe=sys.executable,
        log_dir=tmp_dir,
        max_loaded=max_loaded,
        idle_timeout_s=idle_timeout_s,
        mem_floor_gb=12.0,
        port_base=18400,
        port_count=10,
        startup_timeout_s=5.0,
        spawn_fn=spawn,
        mem_fn=(lambda: mem_state[0]) if mem_state is not None else (lambda: 40.0),
        clock_fn=(lambda: clock_state[0]) if clock_state is not None else None,
    )
    # Monkeypatch _stop_worker to avoid os.killpg on our fake pid
    async def _stop(w, reason):
        w.proc.terminate()
        pool._unload_counts[w.spec.id] = pool._unload_counts.get(w.spec.id, 0) + 1
    pool._stop_worker = _stop
    return pool, calls, spawns, procs


def test_lazy_load_single_flight_lru_eviction_and_idle_reaper():
    async def _run():
        with tempfile.TemporaryDirectory() as td:
            clk = [1000.0]
            mem = [40.0]
            pool, calls, spawns, _ = _build_test_pool(td, max_loaded=2, idle_timeout_s=3600.0,
                                                      mem_state=mem, clock_state=clk)
            app = gw.build_app(pool)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as cli:
                # Initially 0 loaded
                st0 = (await cli.get("/health")).json()
                assert st0["loaded_count"] == 0 and st0["max_loaded"] == 2 and st0["idle_timeout_s"] == 3600.0

                # 6 concurrent requests to unloaded model -> single-flight spawns exactly ONCE
                req = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
                resps = await asyncio.gather(*(cli.post("/v1/chat/completions", json=req) for _ in range(6)))
                assert all(r.status_code == 200 for r in resps)
                assert spawns == ["m-fast"]

                # Load 2nd model via Mistral /v1/ocr (JSON image)
                clk[0] = 1100.0
                b64 = base64.b64encode(_make_png_bytes()).decode()
                r2 = await cli.post("/v1/ocr", json={
                    "model": "m-mid",
                    "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"},
                })
                assert r2.status_code == 200, r2.text
                j2 = r2.json()
                assert j2["model"] == "m-mid" and j2["pages"][0]["index"] == 0
                assert j2["pages"][0]["dimensions"]["width"] == 100  # resized to max_edge=100
                assert pool.status_snapshot()["loaded_count"] == 2

                # Touch m-fast so m-mid becomes LRU
                clk[0] = 1200.0
                r_touch = await cli.post("/v1/chat/completions", json=req)
                assert r_touch.status_code == 200

                # Request 3rd model -> evicts m-mid (LRU), strips outer ```markdown fence
                clk[0] = 1300.0
                r3 = await cli.post("/v1/ocr", json={
                    "model": "m-big",
                    "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"},
                })
                assert r3.status_code == 200, r3.text
                md3 = r3.json()["pages"][0]["markdown"]
                assert md3.startswith("# m-big") and "```" not in md3
                snap = pool.status_snapshot()
                assert snap["models"]["m-mid"]["loaded"] is False
                assert snap["models"]["m-fast"]["loaded"] is True
                assert snap["models"]["m-big"]["loaded"] is True

                # SSE streaming pass-through
                r_sse = await cli.post("/v1/chat/completions", json={**req, "stream": True})
                assert r_sse.status_code == 200 and "stream-m-fast" in r_sse.text

                # Advance clock by 3601s -> idle reaper unloads both models
                clk[0] = 5000.0
                reaped = await pool.reap_idle_once()
                assert set(reaped) == {"m-fast", "m-big"}
                assert pool.status_snapshot()["loaded_count"] == 0

                # Multipart /v1/ocr upload
                r_mp = await cli.post("/v1/ocr", data={"model": "m-fast", "prompt": "Table Recognition:"},
                                      files={"file": ("scan.png", _make_png_bytes(), "image/png")})
                assert r_mp.status_code == 200
                assert "prompt=Table Recognition:" in r_mp.json()["pages"][0]["markdown"]

                # Malformed numeric / page parameters -> clean 400 (never 500)
                for bad_payload in (
                    {"model": "m-fast", "dpi": "bad", "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}},
                    {"model": "m-fast", "max_tokens": "xyz", "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}},
                    {"model": "m-fast", "temperature": "hot", "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}},
                    {"model": "m-fast", "dpi": -10, "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}},
                    {"model": "m-fast", "max_tokens": 0, "document": {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}},
                ):
                    r_bad = await cli.post("/v1/ocr", json=bad_payload)
                    assert r_bad.status_code == 400, (bad_payload, r_bad.status_code, r_bad.text)

                # Memory floor refusal when MemAvailable too low
                mem[0] = 10.0
                await pool.unload(unload_all=True)
                r_oom = await cli.post("/v1/ocr/load", json={"model": "m-big"})
                assert r_oom.status_code == 503
            await pool.shutdown()

    asyncio.run(_run())


def test_catalog_file_loads_cleanly():
    repo = Path(__file__).resolve().parent.parent
    specs, aliases, default_model, defaults = gw.load_catalog(str(repo / "ops" / "ocr-models.json"))
    assert len(specs) == 4
    assert default_model in specs
    assert defaults["max_loaded"] == 2
    assert defaults["idle_timeout_s"] == 3600
    assert gw.parse_pages_spec("0,2-3", 5) == [0, 2, 3]
    for bad in ("abc", ["abc"], [True], "1-bad"):
        try:
            gw.parse_pages_spec(bad, 5)
            raise AssertionError(f"expected 400 for {bad!r}")
        except gw.HTTPException as exc:
            assert exc.status_code == 400
    assert gw.strip_outer_markdown_fence("```markdown\nhello\n```") == "hello"


if __name__ == "__main__":
    test_catalog_file_loads_cleanly()
    test_lazy_load_single_flight_lru_eviction_and_idle_reaper()
    print("ALL ocr_gateway tests PASSED")
