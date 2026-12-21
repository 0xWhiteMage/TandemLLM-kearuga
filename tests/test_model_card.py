"""The model card in /v1/models (SRV-347, server/model_card.py) and POST /v1/tokenize's counts
(server/tokenize_api.py). CPU only, no tokenizer: the counts take a stand-in render.

Run: python -m pytest -q tests/test_model_card.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import model_card, tokenize_api  # noqa: E402

CAPS = {"low": 1024, "medium": 8192, "high": 16384, "xhigh": 0}


def _facts(**kw):
    f = {"pack": "exl3-4.5", "max_len": 262144, "max_output": 32768, "vision": True,
         "effort_caps": CAPS, "label": "TandemLLM", "loaded": True}
    f.update(kw)
    return f


def test_the_27b_card_matches_its_card_file_and_the_loader():
    c = model_card.card(_facts())
    assert c["backend"] == "engine" and c["model"] == "qwen3.8-27b" and c["pack"] == "exl3-4.5"
    assert c["label"] == "Qwen3.8-27B" and c["context_length"] == 262144
    assert c["max_output"] == 32768 and c["loaded"] is True
    caps = c["capabilities"]
    assert caps["thinking"] and caps["tools"] and caps["vision"] and caps["structured"]
    assert caps["effort_levels"] == ["off", "low", "medium", "high", "xhigh"]
    assert c["effort_budgets"] == CAPS
    # what the process serves wins: a shorter window, no vision tower loaded
    c = model_card.card(_facts(max_len=65536, vision=False, pack="nvfp4"))
    assert c["context_length"] == 65536 and c["capabilities"]["vision"] is False
    assert c["model"] == "qwen3.8-27b"
    # SRV-676: the image cap a client keeps its images under, only with the tower loaded
    assert c["max_images"] is None
    assert model_card.card(_facts(max_images=12))["max_images"] == 12


def test_a_new_architecture_fills_its_card_with_no_server_edit():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "toy-arch"))
    with open(os.path.join(d, "toy-arch", "card.json"), "w") as fh:
        json.dump({"label": "Toy 1B", "packs": ["toy-*"], "context_limit": 8192,
                   "capabilities": {"thinking": False, "tools": False, "vision": False,
                                    "structured": True}}, fh)
    c = model_card.card(_facts(pack="toy-q4", max_len=32768, max_output=None), d)
    assert c["model"] == "toy-arch" and c["label"] == "Toy 1B" and c["context_length"] == 8192
    caps = c["capabilities"]
    assert caps["thinking"] is False and caps["effort_levels"] == [] and caps["structured"]
    assert caps["tools"] is False and c["effort_budgets"] == {}


def test_a_model_with_no_card_gets_the_loader_and_safe_defaults():
    c = model_card.card(_facts(pack="flashnext-3.05", max_len=40960), tempfile.mkdtemp())
    assert c["model"] is None and c["label"] == "TandemLLM" and c["context_length"] == 40960
    assert c["capabilities"] == {"thinking": False, "tools": True, "vision": False,
                                 "structured": False, "parallel_tool_calls": False,
                                 "effort_levels": []}


def test_the_flashnext_card_covers_its_packs():
    """rc-0.8.0 live: without a card.json the served Flash-Next pack got the safe defaults (no thinking,
    no vision), and the Chat tab sent an attached image as a file the model could only open with bash.
    Its card: thinking with the effort levels, tools, structured output, and images once the tower is
    loaded (VIS-97); the window the pack's `max_len`."""
    for pack in ("flashnext-2.05", "flashnext-3.05", "flashnext-4.05"):
        c = model_card.card(_facts(pack=pack, max_len=40960))
        assert c["model"] == "qwen3.8-flash-next" and c["label"] == "Qwen3.8-Flash-Next", c
        caps = c["capabilities"]
        assert caps["thinking"] and caps["tools"] and caps["vision"] and caps["structured"], caps
        assert caps["effort_levels"] == ["off", "low", "medium", "high", "xhigh"]
        assert c["context_length"] == 40960
    assert model_card.card(_facts(pack="flashnext-3.05", vision=False))["capabilities"]["vision"] is False
    assert model_card.card(_facts(pack="exl3-4.5"))["model"] == "qwen3.8-27b"
    return "the Flash-Next packs get their card; images only with the tower loaded"


def test_the_super_vl_card_reads_images_with_the_tower_loaded():
    """ENG-365 / VIS-205: Super VL's packs say vision once the RADIO tower is loaded (`--vision off`, or a
    checkpoint without it: no), so the Chat tab sends a chat's images and tool screenshots to it."""
    for pack in ("nemotron-super-vl-exl3-4.0", "nemotron-super-vl-exl3-2.0", "nemotron-super-vl-nvfp4"):
        c = model_card.card(_facts(pack=pack))
        assert c["model"] == "nemotron-3.5-super-vl-120b-a12b" and c["capabilities"]["vision"] is True, c
        assert model_card.card(_facts(pack=pack, vision=False))["capabilities"]["vision"] is False
    assert model_card.card(_facts(pack="nemotron-bolt-exl3-2.0"))["capabilities"]["vision"] is False
    return "the three Super VL packs: vision with the tower; Bolt: none"


def test_the_hy4_flash_card_reads_images_with_the_tower_loaded():
    """Hy4-flash's EXL3 packs carry the 27-layer `model.vit.*` tower; `/v1/models` reports `vision: true`
    when `--vision on` loaded the tower and `false` when `--vision off` skipped it."""
    for pack in ("hy4-3.56", "hy4-3.08"):
        c = model_card.card(_facts(pack=pack))
        assert c["model"] == "hy4-flash" and c["capabilities"]["vision"] is True, c
        assert model_card.card(_facts(pack=pack, vision=False))["capabilities"]["vision"] is False
    return "both Hy4-flash packs: vision with the tower, false without"


def test_the_inkling2_mini_card_reads_images_with_the_tower_loaded():
    """Inkling-2-Mini checkpoints bundle the 23-layer ViT; `/v1/models` reports `vision: true`
    when `--vision on` loaded the tower and `false` when `--vision off` skipped it."""
    for pack in ("inkling2-mini-derisked-nvfp4", "inkling2-mini-nvfp4"):
        c = model_card.card(_facts(pack=pack))
        assert c["model"] == "inkling-2-mini" and c["label"] == "Inkling-2-Mini", c
        assert c["capabilities"]["vision"] is True and c["capabilities"]["tools"] is True, c
        assert c["capabilities"]["parallel_tool_calls"] is True and c["capabilities"]["structured"] is True, c
        assert model_card.card(_facts(pack=pack, vision=False))["capabilities"]["vision"] is False
    return "both Inkling-2-Mini packs: vision with the tower, false without"


def test_the_minicpm5_card_covers_its_packs():
    """MiniCPM5-15B-A2.5B is text-only with thinking, XML-attribute tools, parallel tool calls,
    and structured outputs across its NVFP4, MXFP8, and BF16 profiles."""
    for pack in ("minicpm5-15b-a2.5b-nvfp4", "minicpm5-15b-a2.5b-mxfp8", "minicpm5-15b-a2.5b-bf16"):
        c = model_card.card(_facts(pack=pack))
        assert c["model"] == "minicpm5-15b-a2.5b" and c["label"] == "MiniCPM5-15B-A2.5B", c
        caps = c["capabilities"]
        assert caps["thinking"] is True and caps["tools"] is True and caps["vision"] is False, caps
        assert caps["parallel_tool_calls"] is True and caps["structured"] is True, caps
    return "all three MiniCPM5-15B-A2.5B packs: thinking, tools, structured, text-only"


def test_the_qwen4_card_reads_images_with_the_tower_loaded():
    """Qwen4-35B-A3B bundles the 27-layer `model.visual.*` tower; `/v1/models` reports `vision: true`
    when `--vision on` loaded the tower and `false` when `--vision off` skipped it."""
    for pack in ("qwen4-35b-a3b-nvfp4",):
        c = model_card.card(_facts(pack=pack))
        assert c["model"] == "qwen4-35b-a3b" and c["label"] == "Qwen4-35B-A3B", c
        caps = c["capabilities"]
        assert caps["thinking"] is True and caps["tools"] is True and caps["vision"] is True, caps
        assert caps["parallel_tool_calls"] is True and caps["structured"] is True, caps
        assert model_card.card(_facts(pack=pack, vision=False))["capabilities"]["vision"] is False
    return "Qwen4-35B-A3B pack: thinking, tools, structured, vision with tower"


def test_the_hc_cascade_qwen4_card_reads_images_with_the_tower_loaded():
    """HC-Cascade v4.0 Qwen4-35B-A3B runs on top of the unmodified Qwen4-35B-A3B base weights and
    keeps the 27-layer ViT, thinking, XML tools, parallel tool calls, and structured outputs."""
    for pack in ("hc-cascade-v40-qwen4-35b-a3b-nvfp4",):
        c = model_card.card(_facts(pack=pack))
        assert c["model"] == "hc-cascade-qwen4-35b-a3b" and c["label"] == "HC-Cascade v4.0 Qwen4-35B-A3B", c
        caps = c["capabilities"]
        assert caps["thinking"] is True and caps["tools"] is True and caps["vision"] is True, caps
        assert caps["parallel_tool_calls"] is True and caps["structured"] is True, caps
        assert model_card.card(_facts(pack=pack, vision=False))["capabilities"]["vision"] is False
    return "HC-Cascade v4.0 Qwen4-35B-A3B pack: thinking, tools, structured, vision with tower"


def test_every_weight_profile_has_its_card():
    """OPS-224: the Flint profiles served without a card.json, so `/v1/models` said no thinking and
    the identity note named the default model. Every weight profile (ops/profiles/<name>.env) is
    covered by one card's `packs`."""
    import glob
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    names = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "ops", "profiles", "*.env"))
             if not os.path.basename(p).startswith("_")]
    missing = [n for n in names if model_card.find(n) is None]
    assert names and not missing, missing
    c = model_card.card(_facts(pack="flint-exl3-4.0", max_len=262144))
    assert c["label"] == "Flint" and c["capabilities"]["thinking"] and c["capabilities"]["tools"], c
    return f"{len(names)} profiles, each with its card"


def test_a_card_states_its_familys_engine_alone_effort():
    """ENG-468: a card's `effort_default` is the level its family's spec declares as its own default
    (`ReasoningSpec.effort.default`, engine/models/<family>/arch.py), the one a request with no effort gets
    where no client, no conductor plan and no --think-budget decided; a family that declares one has a card
    that says so, and a card without the key has a family without one (the server's --reasoning-effort
    word, no cap). The card's file states it for its readers; the served card (`card()`) does not carry
    it."""
    import glob

    import yaml

    from engine.models import REGISTRY
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seen = {}
    for path in sorted(glob.glob(os.path.join(root, "models", "*", "card.json"))):
        with open(os.path.join(os.path.dirname(path), "model.yaml")) as fh:
            family = yaml.safe_load(fh)["engine"]
        with open(path) as fh:
            stated = json.load(fh).get("effort_default")
        want = REGISTRY[family].spec.reasoning.effort.default
        assert stated == want, (path, family, stated, want)
        if want:
            seen[family] = stated
        assert "effort_default" not in model_card.card(_facts(pack=json.load(open(path))["packs"][0]))
    assert seen == {f: e.spec.reasoning.effort.default for f, e in REGISTRY.items()
                    if e.spec.reasoning.effort.default}, seen
    return f"stated by {sorted(seen)}: {sorted(set(seen.values()))}"


def test_annotate_leaves_proxy_models_their_own_card():
    entries = [{"id": "TandemLLM", "object": "model"},
               {"id": "openai/gpt", "tandem": {"backend": "openai", "context_length": 128000}}]
    out = model_card.annotate(entries, _facts())
    assert out[0]["tandem"]["backend"] == "engine"
    assert out[0]["max_model_len"] == 262144
    assert out[1]["tandem"] == {"backend": "openai", "context_length": 128000}
    assert "max_model_len" not in out[1]
    assert "tandem" not in entries[0]              # the input is not changed


def _render(body):
    """A stand-in template: 3 tokens a message plus its words, 5 per tool plus its name's
    length, 2 for the generation prompt (omitted when add_generation_prompt is False)."""
    n = 0 if body.get("add_generation_prompt") is False else 2
    for m in body["messages"]:
        n += 3 + len(str(m.get("content") or "").split())
    for t in body.get("tools") or []:
        n += 5 + len(t["function"]["name"])
    return n


def test_tokenize_parts_add_up_and_count_tools_as_rendered():
    tools = [{"type": "function", "function": {"name": n}} for n in ("bash", "read", "edit")]
    body = {"messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": "one two three"}], "tools": tools}
    out = tokenize_api.count(body, _render, lambda t: len(t.split()))
    assert out["tokens"] == out["count"] == _render(body)
    assert out["parts"]["tools"] == sum(5 + len(t["function"]["name"]) for t in tools)
    assert out["parts"]["system"] == 3 + 2
    assert sum(out["parts"].values()) == out["tokens"]
    t = tokenize_api.count({"text": "a b c d"}, _render, lambda t: len(t.split()))
    assert t == {"tokens": 4, "count": 4, "parts": {"system": 0, "tools": 0, "messages": 4}}
    try:
        tokenize_api.count({"messages": []}, _render, len)
        raise AssertionError("an empty list must be refused")
    except ValueError:
        pass


def test_tokenize_root_compat_and_render_flags():
    """SRV-999: root /tokenize (`include_tokens=False`) omits integer `tokens` so clients evaluating
    `body.get('count', len(body.get('tokens') or []))` never call `len(int)`; boolean render flags
    are validated and forwarded cleanly."""
    seen = []

    def rec_render(b):
        seen.append(dict(b))
        return _render(b)

    msg = [{"role": "user", "content": "one two"}]
    root_out = tokenize_api.count({"messages": msg, "add_generation_prompt": True},
                                  rec_render, len, include_tokens=False)
    assert "tokens" not in root_out and root_out["count"] == 7, root_out
    # Exact RealMark v19 expression (eager default evaluation) must never raise TypeError
    assert root_out.get("count", len(root_out.get("tokens") or [])) == 7
    assert seen[-1]["add_generation_prompt"] is True

    no_gen = tokenize_api.count({"messages": msg, "add_generation_prompt": False},
                                rec_render, len, include_tokens=False)
    assert no_gen["count"] == 5 and seen[-1]["add_generation_prompt"] is False

    cont = tokenize_api.count({"messages": [{"role": "user", "content": "hi"},
                                            {"role": "assistant", "content": "par"}],
                               "continue_final_message": True, "add_generation_prompt": False},
                              rec_render, len, include_tokens=False)
    assert cont["count"] == 8 and seen[-1]["continue_final_message"] is True

    for bad in (
        {"messages": msg, "add_generation_prompt": "yes"},
        {"messages": msg, "continue_final_message": 1},
        {"messages": msg, "add_generation_prompt": True, "continue_final_message": True},
    ):
        try:
            tokenize_api.count(bad, rec_render, len)
            raise AssertionError(f"must reject invalid flags: {bad}")
        except ValueError:
            pass


def test_tokenize_gives_the_ids_when_asked():
    """SPD-249: `"ids": true` gives the chat prompt's ids (the render with the request's tools) and a text's ids as
    /v1/completions reads it; without it no ids; a server that serves no ids refuses the ask."""
    seen = []

    def ids_fn(b):
        seen.append(b)
        return list(range(_render(b)))
    body = {"messages": [{"role": "user", "content": "one two"}], "ids": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": [{"type": "function", "function": {"name": "bash"}}]}
    out = tokenize_api.count(body, _render, len, ids_fn, lambda t: [ord(c) for c in t])
    assert out["ids"] == list(range(out["tokens"])) and seen[-1]["tools"] and "ids" not in seen[-1], seen
    assert seen[-1]["chat_template_kwargs"] == {"enable_thinking": False}
    t = tokenize_api.count({"text": "abc", "ids": True}, _render, len, ids_fn, lambda t: [ord(c) for c in t])
    assert t["ids"] == [97, 98, 99] and t["tokens"] == 3, t
    assert "ids" not in tokenize_api.count({"text": "abc"}, _render, len, ids_fn, lambda t: [1])
    try:
        tokenize_api.count({"text": "abc", "ids": True}, _render, len)
        raise AssertionError("no ids function: refused")
    except ValueError:
        pass


def test_tokenize_is_rate_limited():
    who = "test-rate"
    assert all(tokenize_api.allowed(who, now=100.0) for _ in range(tokenize_api.RATE_PER_MIN))
    assert not tokenize_api.allowed(who, now=100.5)
    assert tokenize_api.allowed(who, now=161.0)


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name:64s} ok")
            passed += 1
    print(f"{passed} passed")
