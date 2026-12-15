"""Portable execution, eager plans and device isolation."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.methods.execution import bind
from engine.methods.passes.graphs import GraphCache
from tools import device_check


def test_cpu_never_captures():
    import torch
    with patch.object(torch.cuda, "is_available", side_effect=AssertionError):
        host = bind("cpu")
        assert host.event() is None and not host.can_capture
        assert host.empty((2,), torch.float32).device.type == "cpu"
        cache = GraphCache(backend=host)
        seen = []
        cache.run(1, lambda: seen.append(1))
        assert seen == [1] and not cache.graphs
        host.sync()
        host.trim()


def test_server_warms_the_selected_device_within_the_lane_window():
    from types import SimpleNamespace
    from server import app

    calls = []

    def generate(prompt, size, stops):
        calls.append((prompt.device.type, prompt.tolist(), size))
        return iter(())

    def tokenize(*args, **kwargs):
        return SimpleNamespace(input_ids=[5, 6])

    with patch.object(app, "WARM_PREFILL_TOKENS", 20), patch.object(app, "STATE", dict(device="cpu", max_len=7)):
        app._warm_prefill(generate, tokenize)
        app.STATE["max_len"] = 2
        app._warm_prefill(generate, tokenize)
    assert calls == [("cpu", [5, 6, 5, 6, 5], 2)]


def test_joint_prefill_hook_precedence_and_opt_in():
    from types import SimpleNamespace
    from server.app import _joint_prefill_hooks

    class Shared:
        def _prefill_joint_ok(self, rows, start):
            return True

        @staticmethod
        def _prefill_joint(items):
            return "shared"

    class Adapter(Shared):
        def prefill_joint_ok(self, rows, start):
            return False

        @staticmethod
        def prefill_joint(items):
            return "adapter"

    lane = Shared()
    assert _joint_prefill_hooks(lane) is None
    lane.fn = SimpleNamespace(_joint_prefill=True)
    ok, run, prep = _joint_prefill_hooks(lane)
    assert ok(1, 0) and run([]) == "shared" and prep is None
    custom = Adapter()
    custom.fn = lane.fn
    ok, run, prep = _joint_prefill_hooks(custom)
    assert not ok(1, 0) and run([]) == "adapter" and prep is None


def test_failed_reread_restores_optional_position_delta():
    from types import SimpleNamespace
    from server import app

    image = SimpleNamespace(n=2, delta=7)
    for position in ({}, {"pos_delta": 0}, {"pos_delta": 3}):
        lane = SimpleNamespace(kv=SimpleNamespace(length=3), mm=None, **position)

        def fail(eng, *args, **kwargs):
            assert eng.mm is image
            assert getattr(eng, "pos_delta", None) == (7 if position else None)
            raise RuntimeError("interrupted")

        state = dict(engine=lane, drafter=None, resident=SimpleNamespace(reread_end=fail))
        with patch.object(app, "STATE", state), patch.object(app, "_reread_gate", return_value=(None, False)):
            try:
                app._close_read([5, 6, 7], None, 2, [], [], mm=image)
            except RuntimeError as err:
                assert str(err) == "interrupted"
            else:
                raise AssertionError("reread did not run")
        assert lane.mm is None and getattr(lane, "pos_delta", None) == position.get("pos_delta")
        assert ("pos_delta" in vars(lane)) == bool(position)


def test_explicit_accelerator_is_not_substituted():
    assert not bind("cuda:1", capture=False).can_capture
    try:
        device_check.conformance(device_check.scaffold({}), "meta")
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("an unsupported device ran")


def test_fixture_commands(tmp_path):
    p = tmp_path / "config.json"
    p.write_text('{"hidden_size": 24}')
    def invoke(verb, *extra):
        return json.loads(subprocess.check_output([sys.executable, str(ROOT / "tools/family_check.py"),
                                                  verb, str(p), *extra]))
    spec = invoke("scaffold")
    assert spec["tensors"]["head"] == [128, 24]
    p.write_text(json.dumps(spec))
    for options in [(), ("--recurrent",)]:
        plans = invoke("explain", *options)["plans"]
        assert set(plans) == {"row", "block", "chunk"} and plans["block"]["steps"]
    result = invoke("validate")
    assert set(result["models"]) == {"dense", "recurrent"}
    assert result["status"] == "Reference"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
