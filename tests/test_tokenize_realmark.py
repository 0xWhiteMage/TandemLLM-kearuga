"""RealMark v19 & OpenAI/vLLM `/tokenize` compatibility, render flags, and served model provenance (SRV-999).

Covers:
  1  POST /tokenize omits integer `tokens`, returns `count` + `parts` + optional `ids`, so RealMark's
     eager `body.get("count", len(body.get("tokens") or []))` evaluates without TypeError
  2  POST /v1/tokenize keeps `tokens` and adds `count`, matching `/tokenize` counts and ids
  3  `add_generation_prompt=false` and `continue_final_message=true/false` are honored cleanly in
     `build_prompt`, `/tokenize`, and `/v1/tokenize`; invalid or conflicting flags return HTTP 400
  4  `/v1/models` exposes top-level `max_model_len`, and `--served-model` defaults to active profile /
     checkpoint name (never a stale hardcoded model name)

Run: python tests/test_tokenize_realmark.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def _post(port: int, path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _get(port: int, path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=15) as r:
        return r.status, json.loads(r.read())


def _start_fake(extra_args=(), env_extra=None):
    env = dict(os.environ)
    env.pop("QSE_PROFILE_NAME", None)
    env.pop("QSE_WEIGHTS", None)
    env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(
        [sys.executable, "-u", os.path.join(ROOT, "server", "app.py"),
         "--fake-engine", "--host", "127.0.0.1", "--port", "0",
         "--usage-ledger", "off", "--conductor", "raw", "--conductor-config", "off",
         "--disk-cache", "off", *extra_args],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    port = None
    lines = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        if "listening on http://127.0.0.1:" in line:
            port = int(line.split("http://127.0.0.1:", 1)[1].split()[0])
            break
    if port is None:
        proc.kill()
        raise AssertionError("fake server did not start:\n" + "".join(lines))
    return proc, port


def test_default_served_model_derives_from_profile_or_path():
    from server import app

    old_prof = os.environ.pop("QSE_PROFILE_NAME", None)
    old_w = os.environ.pop("QSE_WEIGHTS", None)
    try:
        assert app._default_served_model(None, {"name": "nemochonk-exl3-h2-mxfp4"}) == "nemochonk-exl3-h2-mxfp4"
        os.environ["QSE_PROFILE_NAME"] = "nemochonk-exl3-hybrid-3.14"
        assert app._default_served_model(None, None) == "nemochonk-exl3-hybrid-3.14"
        os.environ.pop("QSE_PROFILE_NAME", None)
        assert app._default_served_model("/models/my-custom-ckpt", None) == "my-custom-ckpt"
        assert app._default_served_model(None, None) == "tandem-engine"
        assert app.parser().parse_args([]).served_model is None
    finally:
        if old_prof is not None:
            os.environ["QSE_PROFILE_NAME"] = old_prof
        if old_w is not None:
            os.environ["QSE_WEIGHTS"] = old_w


def test_build_prompt_honors_render_flags_independently():
    import torch
    from server import app
    from server.fake_engine import FakeTokenizer

    old = dict(app.STATE)
    try:
        tok = FakeTokenizer()
        app.STATE["tok"] = tok
        app.STATE["device"] = torch.device("cpu")
        app.STATE["segments"] = None
        app.STATE["reasoning_effort"] = None
        app.STATE["spec"] = None

        user = [{"role": "user", "content": "hello"}]
        n_gen = app.build_prompt({"messages": user, "add_generation_prompt": True}, count=True)
        n_nogen = app.build_prompt({"messages": user, "add_generation_prompt": False}, count=True)
        assert n_nogen < n_gen, (n_nogen, n_gen)

        # Explicit add_generation_prompt=False on trailing assistant does not force continue_final_message=True
        pair = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "part"}]
        assert app.continues_final({"messages": pair}) is True
        assert app.continues_final({"messages": pair, "add_generation_prompt": False}) is False
        assert app.continues_final({"messages": pair, "add_generation_prompt": False,
                                    "continue_final_message": True}) is True
    finally:
        app.STATE.clear()
        app.STATE.update(old)


def test_fake_server_tokenize_routes_and_models_metadata():
    proc, port = _start_fake(env_extra={"QSE_PROFILE_NAME": "nemochonk-exl3-h2-mxfp4"})
    try:
        st, models = _get(port, "/v1/models")
        assert st == 200 and models["data"], models
        entry = models["data"][0]
        assert entry["id"] == "nemochonk-exl3-h2-mxfp4", entry
        assert isinstance(entry.get("max_model_len"), int) and entry["max_model_len"] > 0, entry
        assert entry["max_model_len"] == entry["tandem"]["context_length"], entry

        ok_reply = [{"role": "user", "content": "Reply with exactly OK and nothing else."}]
        st_root, root_body = _post(port, "/tokenize", {
            "model": entry["id"], "messages": ok_reply, "add_generation_prompt": True,
        })
        assert st_root == 200, root_body
        assert "tokens" not in root_body, root_body
        assert isinstance(root_body.get("count"), int) and root_body["count"] > 0, root_body
        # Exact RealMark v19 count lookup expression (ripal.py:3982, 4146)
        assert root_body.get("count", len(root_body.get("tokens") or [])) == root_body["count"]

        st_v1, v1_body = _post(port, "/v1/tokenize", {
            "model": entry["id"], "messages": ok_reply, "add_generation_prompt": True, "ids": True,
        })
        assert st_v1 == 200, v1_body
        assert v1_body["tokens"] == v1_body["count"] == root_body["count"], (v1_body, root_body)
        assert len(v1_body["ids"]) == v1_body["count"]

        # add_generation_prompt=False strictly reduces token count vs True
        st_ng, ng_body = _post(port, "/tokenize", {
            "model": entry["id"], "messages": ok_reply, "add_generation_prompt": False,
        })
        assert st_ng == 200 and ng_body["count"] < root_body["count"], (ng_body, root_body)

        # Invalid/conflicting flags -> 400 on both endpoints
        for ep in ("/tokenize", "/v1/tokenize"):
            for bad in (
                {"messages": ok_reply, "add_generation_prompt": "true"},
                {"messages": ok_reply, "continue_final_message": 0},
                {"messages": ok_reply, "add_generation_prompt": True, "continue_final_message": True},
            ):
                code, err = _post(port, ep, bad)
                assert code == 400 and err.get("error", {}).get("type") == "invalid_request_error", (ep, bad, code, err)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
