"""CPU-only bounds for streamed measurement responses."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.measure import client  # noqa: E402


class _Response(io.BytesIO):
    def __init__(self, body: bytes, delay: float = 0.0):
        super().__init__(body)
        self.headers = {"X-Tandem": "raw"}
        self.delay = delay

    def readline(self, *args):
        if self.delay:
            time.sleep(self.delay)
        return super().readline(*args)


def _events(n: int) -> bytes:
    return b"".join(
        b"data: " + json.dumps({"id": "stream", "choices": [{"text": chr(97 + i)}]}).encode() + b"\n"
        for i in range(n)
    ) + b"data: [DONE]\n"


def _stream(body: bytes, delay: float = 0.0, **kwargs) -> dict:
    original = client.urllib.request.urlopen
    client.urllib.request.urlopen = lambda *a, **kw: _Response(body, delay)
    try:
        return client.ReportClient("http://127.0.0.1:1", "TandemLLM").stream_rec("prompt", 20, **kwargs)
    finally:
        client.urllib.request.urlopen = original


def test_normal_stream_still_records_events():
    rec = _stream(_events(2))
    assert rec["error"] is None, rec
    assert rec["text"] == "ab"
    assert len(rec["events"]) == 2


def test_stream_event_and_byte_caps_are_enforced():
    rec = _stream(_events(4), max_events=2)
    assert "event cap" in rec["error"]
    assert len(rec["events"]) == 2
    rec = _stream(_events(2), max_bytes=20)
    assert "byte cap" in rec["error"]


def test_stream_total_deadline_is_enforced():
    rec = _stream(_events(1), delay=0.02, timeout=0.001)
    assert "total deadline" in rec["error"], rec
    rec = _stream(_events(1), timeout=0)
    assert "deadline" in rec["error"]


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
