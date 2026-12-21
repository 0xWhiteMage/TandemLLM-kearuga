"""NemoChonk anchor-grid configuration (SPD-381) and thinking-off pair switch (RND-64) unit tests.

CPU-only, no weights required. Run: python tests/test_nemochonk_grid_and_think.py
"""

from __future__ import annotations

import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def test_anchor_grid_validation_and_window_scaling():
    from engine.models.nemochonk import describe as D
    from engine.methods.serving import build

    old = os.environ.pop("QWEN38_NEMOCHONK_ANCHOR_GRID", None)
    try:
        assert D._anchor_grid() == 4096
        assert D._prefill_window(4096) == 4
        assert D._prefill_window(1024) == 16
        assert D._prefill_window(512) == 32
        assert D._window_min_chunk() >= 193
        assert D._window_min_chunk() > int(os.environ.get("QWEN38_EXL3_CHUNK_UNTIL", "128"))

        for g, want_w in (("4096", 4), ("1024", 16), ("512", 32)):
            os.environ["QWEN38_NEMOCHONK_ANCHOR_GRID"] = g
            got = D._anchor_grid()
            assert got == int(g)
            assert D._prefill_window(got) == want_w
            fam = dataclasses.replace(D.FAMILY, caps=dataclasses.replace(D.CAPS, anchor_grid=got),
                                      prefill_window=want_w)
            rt_ok = type("RT", (), {"model": type("M", (), {"chunk_rows": got})()})()
            build.check_caps(fam, rt_ok)
            rt_bad = type("RT", (), {"model": type("M", (), {"chunk_rows": got + 1})()})()
            try:
                build.check_caps(fam, rt_bad)
                raise AssertionError("check_caps must reject mismatched anchor_grid vs chunk_rows")
            except ValueError:
                pass

        for bad in ("0", "-1", "256", "2048", "8192", "abc"):
            os.environ["QWEN38_NEMOCHONK_ANCHOR_GRID"] = bad
            try:
                D._anchor_grid()
                raise AssertionError(f"invalid anchor grid must be refused: {bad!r}")
            except ValueError:
                pass
    finally:
        if old is not None:
            os.environ["QWEN38_NEMOCHONK_ANCHOR_GRID"] = old
        else:
            os.environ.pop("QWEN38_NEMOCHONK_ANCHOR_GRID", None)
    return "grids 4096/1024/512 validated, prefill windows scaled to 16k, strict check_caps enforced"


def test_off_think_pair_knob_controls_synthetic_suffix():
    from engine.models.nemochonk.tokenizer import NemoChonkTokenizer

    class _FakeTek:
        n_words = 100
        bos_id = 1
        eos_id = 2
        pad_id = 2
        unk_id = 0
        _all_special_tokens = [
            {"rank": 1, "token_str": "<s>"},
            {"rank": 2, "token_str": "</s>"},
            {"rank": 9, "token_str": "[TOOL_CALLS]"},
            {"rank": 10, "token_str": "[IMG]"},
            {"rank": 12, "token_str": "[IMG_BREAK]"},
            {"rank": 13, "token_str": "[IMG_END]"},
            {"rank": 32, "token_str": "[ARGS]"},
            {"rank": 33, "token_str": "[CALL_ID]"},
            {"rank": 34, "token_str": "[THINK]"},
            {"rank": 35, "token_str": "[/THINK]"},
        ]

        def decode(self, ids, special_token_policy="ignore"):
            return " ".join(str(x) for x in ids)

    class _FakeMtok:
        def __init__(self):
            self.instruct_tokenizer = type("I", (), {"tokenizer": _FakeTek(), "image_encoder": None})()

        def encode_chat_completion(self, req):
            return type("E", (), {"tokens": [1, 50, 51, 52]})()

    tok = NemoChonkTokenizer.__new__(NemoChonkTokenizer)
    tok._mtok = _FakeMtok()
    tok._tek = tok._mtok.instruct_tokenizer.tokenizer
    tok.vocab_size = 100
    tok.bos_token_id = 1
    tok.eos_token_id = 2
    tok.think_open_id = 34
    tok.think_close_id = 35
    tok.image_token_id = 10
    tok.image_end_id = 13
    tok._to_mistral_request = lambda messages, tools=None, reasoning_effort=None: (
        type("R", (), {"messages": []})(), False, False
    )

    old = os.environ.pop("QWEN38_NEMOCHONK_OFF_THINK_PAIR", None)
    try:
        u = [{"role": "user", "content": "hi"}]
        t_on = tok.apply_chat_template(u, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert t_on == [1, 50, 51, 52, 34, 35], t_on

        os.environ["QWEN38_NEMOCHONK_OFF_THINK_PAIR"] = "0"
        t_off = tok.apply_chat_template(u, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert t_off == [1, 50, 51, 52], t_off

        os.environ["QWEN38_NEMOCHONK_OFF_THINK_PAIR"] = "1"
        t_on2 = tok.apply_chat_template(u, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert t_on2 == [1, 50, 51, 52, 34, 35], t_on2
    finally:
        if old is not None:
            os.environ["QWEN38_NEMOCHONK_OFF_THINK_PAIR"] = old
        else:
            os.environ.pop("QWEN38_NEMOCHONK_OFF_THINK_PAIR", None)
    return "NEMOCHONK_OFF_THINK_PAIR=1 appends [34, 35]; =0 omits synthetic pair"


def test_nemochonk_template_marks_and_side_home():
    from engine.models.nemochonk.tokenizer import NemoChonkTokenizer
    from server import app as A
    from server.endalign import EndAlign

    tok = NemoChonkTokenizer.__new__(NemoChonkTokenizer)
    tok.eos_token_id = 2
    tok.inst_open_id = 3
    tok.inst_close_id = 4

    assert tok.template_marks() == (3, [], 4)
    assert tok.assistant_end_id() == 2
    assert A._marks_of(tok) == (3, [], 4)

    class _BadSame:
        def template_marks(self):
            return (3, [], 3)

    assert A._marks_of(_BadSame()) is None

    old_marks = A._CONV_MARKS
    try:
        A._CONV_MARKS = A._marks_of(tok)
        # System prompt (100 tokens) + first user turn [INST] ... [/INST] + assistant + long shared history
        head = [1, 17] + [50] * 98 + [18]
        first_user = [3, 60, 61, 62, 4]
        history = [70, 71, 2] + [80] * 10_000
        branch_a = head + first_user + history + [90] * 8_192
        branch_b = head + first_user + history + [91] * 8_192

        assert A._first_user(branch_a) == len(head)
        conv = A._conv_start(branch_a)
        assert conv == len(head) + len(first_user)

        # Simulate side slot 3 holding branch_a (18,300 rows) while branch_b shares 10,108 (> conv, < valid - 4096)
        class _Res:
            valid = len(branch_a)

            def common(self, ids):
                n = min(len(branch_a), len(ids))
                for i in range(n):
                    if branch_a[i] != ids[i]:
                        return i
                return n

        class _Slot:
            index = 3
            max_len = 131072
            busy = False
            values = {"resident": _Res(), "slot_view": branch_a}

        class _Pool:
            def side(self):
                return [_Slot()]

        got = A._side_home(_Pool(), branch_b, len(branch_b) + 80, 4096, conv)
        assert got is not None and got[0] == 3 and got[1] == len(head) + len(first_user) + len(history), got

        # EndAlign binds marks=(3, [], 4) and assistant_end=2 without conflating [/INST] with assistant end
        al = EndAlign(lambda i: {2: b"</s>", 3: b"[INST]", 4: b"[/INST]"}.get(i, b"x"))
        A._configure_end_align(al, tok)
        assert al.marks == (3, [], 4)
        assert al.assistant_end == 2
    finally:
        A._CONV_MARKS = old_marks
    return "NemoChonk template_marks=(3,[],4), assistant_end_id=2, and side-slot branch affinity verified"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
