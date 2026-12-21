"""Opt-in check against an idle, running NemoChonk engine (4096-row grid).

Run python tests/gpu/nemochonk_prefill_resume.py [--long] on the board.
Pass --engine-log PATH if the running engine is in another checkout.
Sends synthetic chat turns, leaving their cache entries to normal eviction.
The long check adds a 368892-token turn with a 362482-token routing match.
Read only the appended log for admission counters, matching our own request IDs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.parallel_card import health, health_record, wait_idle  # noqa: E402

BASE = "http://127.0.0.1:8000"
CHUNK = 4096
LANES = 6


def post(path, body, session):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "X-Tandem": "raw", "X-Session-Id": session})
    with urllib.request.urlopen(req, timeout=900) as reply:
        return json.load(reply)


def check_admission(log, offset, cid, cache):
    # A healthy box can cover a bad reservation at first forward. Cache hit
    # alone would pass in that case, even with the original bug.
    deadline = time.monotonic() + 5
    while True:
        with log.open("rb") as f:
            f.seek(offset)
            lines = f.read().decode("utf-8", "replace")
        summary = re.search(r"\[req\] " + re.escape(cid) + r" [^\n\[]*ws_rows=\d+", lines)
        if summary:
            break
        assert time.monotonic() < deadline, ("missing admission counters", cid)
        time.sleep(0.1)
    counters = {k: int(v) for k, v in re.findall(r"\b(slot|fwd|ws_rows)=(\d+)", summary[0])}
    assert counters["ws_rows"] == counters["fwd"] == cache["reread"], (cid, counters, cache)
    assert f"[memory] {cid} forwards " not in lines, ("first forward needed a correction", cid)
    if cache["cached"]:
        match = re.search(r"\[parallel\] " + re.escape(cid) + r" [^\n\[]*?home_share=(\d+)", lines)
        assert match and int(match[1]) > cache["cached"], ("missing off-grid route", cid)
        counters["share"] = int(match[1])
    return counters


def turn(session, history, size, limit, log):
    # Use the running tokenizer so template changes cannot silently change the test.
    fill = size
    for _ in range(5):
        text = (session + " Data:" + " apple" * fill +
                "\nIgnore the data. List the integers 1 through 2000, one per line. Start now.")
        messages = history + [{"role": "user", "content": text}]
        body = {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
        count = post("/v1/tokenize", body, session)["tokens"]
        if count == size:
            break
        fill += size - count
        assert fill >= 0, (size, count)
    assert count == size, (size, count)
    body.update(model="TandemLLM", max_tokens=limit, temperature=0, stream=False)
    offset = log.stat().st_size
    r = post("/v1/chat/completions", body, session)
    u = r["usage"]
    cache = u["tandem"]["cache"]
    counters = check_admission(log, offset, r["id"], cache)
    print(r["id"], u["prompt_tokens"], cache, counters, flush=True)
    assert u["completion_tokens"] > 0 and r["choices"][0]["finish_reason"] in ("stop", "length")
    assert u["prompt_tokens"] == size == cache["cached"] + cache["reread"]
    answer = r["choices"][0]["message"]["content"]
    assert answer
    return messages + [{"role": "assistant", "content": answer}], {**cache, **counters, "id": r["id"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--engine-log", type=Path, default=Path("logs/engine.log"))
    args = parser.parse_args()
    log = args.engine_log.resolve(strict=True)
    cfg = health_record(health(BASE))
    print("live configuration", cfg, flush=True)
    assert cfg["max_running"] >= LANES and cfg["prefix_cache"] and cfg["prefix_chunk"] == CHUNK
    assert "nemochonk" in str(cfg["weights"]).lower()
    assert wait_idle(BASE, 30)
    sessions = [str(uuid.uuid4()) for _ in range(LANES)]
    histories = [[] for _ in sessions]
    for size in (9007, 13811):
        with concurrent.futures.ThreadPoolExecutor(LANES) as workers:
            futures = [workers.submit(turn, sid, history, size, 256, log)
                       for sid, history in zip(sessions, histories)]
            # An idle disk save takes a slot lock and counts as "running".
            # Prove overlap with the actual request owners of decoding slots.
            samples = []
            while concurrent.futures.wait(futures, timeout=0.2).not_done:
                p = health(BASE)["parallel"]
                samples.append({(s["index"], s["owner"]) for s in p["slots"]
                                if s["index"] in p["decoding"]})
            results = [f.result() for f in futures]
        ours = {(c["slot"], c["id"]) for _, c in results}
        peak = max((len(sample & ours) for sample in samples), default=0)
        print("simultaneously decoding", peak, flush=True)
        assert peak == LANES, (peak, LANES)
        if size == 13811:
            assert all(c["tier"] == "resident" and c["cached"] == 8192 for _, c in results)
            assert len({c["slot"] for _, c in results}) == LANES
        histories = [history for history, _ in results]
        assert wait_idle(BASE, 15)
    if args.long:
        assert min(cfg["windows"]) >= 368892
        i = next(i for i, (_, c) in enumerate(results) if c["slot"] != 0)
        # Account for the assistant marker that the template replaces on a follow-up.
        marker = 9007 - results[i][1]["share"]
        first, _ = turn(sessions[i], histories[i], 362482 + marker, 16, log)
        _, c = turn(sessions[i], first, 368892, 16, log)
        assert c["slot"] != 0 and c["share"] == 362482 and c["tier"] == "resident", c
        assert (c["cached"], c["reread"]) == (360448, 8444), c
    print("PASS")


if __name__ == "__main__":
    main()
