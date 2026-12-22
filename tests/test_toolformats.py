"""ENG-407 (ENG-E17): every tool-call form behind one interface, the contract each must keep.

For every registered `ToolFormat` (server/api/toolformats) and every family's `ServeSpec.tool_format`:

  1  the family's form is registered; the default is the XML form
  2  a call rendered in the form parses back to the same name and arguments: whole (`rewrite` +
     `parse_tool_calls`) and streamed through the ToolCallBuffer in pieces of 1 to N characters, with
     the form's stream rewriter in front when it has one; a typed argument comes back typed
  3  the forced-call constraint accepts the form's forced rendering, and a call of another form is not
     accepted where the two differ
  4  C4's line shows the offered tool and argument and no placeholder; a broken block's reason names none
  5  the argument loop guard reads the open call's name
  6  ENG-581: the XML and arg-key forms join calls and a document (the request's or SET_CONSTRAINT's), the
     Pythonic form answers 400

CPU. Run: python tests/test_toolformats.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from engine import grammar as G  # noqa: E402
from engine.models import REGISTRY  # noqa: E402
from server.api import toolformats  # noqa: E402
from server.api.toolcall import ToolCallBuffer, diagnose, parse_tool_calls  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"},
                                     "n": {"type": "integer"}}, "required": ["path", "content"]}}}]
TYPES = {"write_file": {"n": frozenset({"integer"})}}
ARGS = {"path": "/tmp/a b.txt", "content": "line one\nline two", "n": 3}


def _formats():
    toolformats.get(None)
    return dict(toolformats.FORMATS)


def test_every_family_form_is_registered():
    fmts = _formats()
    assert toolformats.get(None).name == toolformats.DEFAULT and toolformats.DEFAULT in fmts
    for name, a in REGISTRY.items():
        assert a.spec.tool_format in fmts, (name, a.spec.tool_format)
    try:
        toolformats.get("no-such-form")
    except KeyError:
        pass
    else:
        raise AssertionError("an unknown form must fail")
    return f"{len(fmts)} forms: {sorted(fmts)}"


def _stream(fmt, text: str, size: int) -> list:
    b = ToolCallBuffer(names=["write_file"], types=TYPES, fmt=fmt)
    rw = fmt.stream_rewriter()
    content = ""
    for i in range(0, len(text), size):
        piece = text[i:i + size]
        content += "".join(b.feed(rw.feed(piece) if rw is not None else piece))
        b.drain_deltas()
    if rw is not None:
        content += "".join(b.feed(rw.finish(eos=True)))
    left, _ = b.finish(eos=True)
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in b.calls], content + left


def test_a_rendered_call_reads_back_in_every_form():
    for name, fmt in _formats().items():
        text = "Writing it." + fmt.render("write_file", ARGS)
        content, calls = parse_tool_calls(fmt.rewrite(text, eos=True), eos=True, types=TYPES)
        got = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]
        assert got == [("write_file", ARGS)] and content == "Writing it.", (name, got, content)
        for size in (1, 2, 3, 7, len(text)):
            calls, content = _stream(fmt, text, size)
            assert calls == [("write_file", ARGS)] and content == "Writing it.", (name, size, calls, content)
    return f"{len(_formats())} forms, whole and streamed"


def test_the_forced_constraint_takes_the_forms_own_rendering():
    fmts = _formats()
    for name, fmt in fmts.items():
        pat, typed = fmt.forced_regex(TOOLS, ["write_file"], many=False, grammar=G)
        assert typed == {"write_file": {"n"}}, (name, typed)
        d = G.compile_regex(pat)
        own = fmt.forced_render("write_file", ARGS)
        assert d.accept[d.walk(0, own.encode())], (name, own)
        for other in fmts.values():
            alt = other.forced_render("write_file", ARGS)
            if alt != own:
                assert not d.accept[d.walk(0, alt.encode())], (name, other.name)
        assert set(fmt.markers) <= set(G.CALL_MARKERS) or name != toolformats.DEFAULT


def test_the_notes_show_a_real_tool_and_no_placeholder():
    for name, fmt in _formats().items():
        line = fmt.example("write_file", "path")
        assert "write_file" in line and "path" in line, (name, line)
        for t in (line, fmt.example("write_file"), diagnose("<function>\nx", name), diagnose("hello", name),
                  diagnose("write_file<arg_key>x</arg_key>oops", name)):
            assert "NAME" not in t and "KEY" not in t, (name, t)


def test_the_block_reader_base_takes_nothing():
    r = toolformats.BlockReader()
    r.reset()
    r.stream(None, 0)
    assert r.takes("anything") is False and r.parse("x", None) is None


def test_the_loop_guard_reads_the_open_calls_name():
    for name, fmt in _formats().items():
        text = fmt.forced_render("write_file", ARGS)
        opener = "<tool_call>" if "<tool_call>" in text else (fmt.markers[0] if fmt.markers else "")
        opened = text.split(opener, 1)[1][:40] if opener and opener in text else ""
        assert fmt.open_call_name(opened) == "write_file", (name, opened)
        assert fmt.open_call_name("") is None


# ENG-472: the forced calls and their vocabulary as every form had them before a family could name a call wrapper
# (recorded on 7f2a41f5): a family without one (`ServeSpec.call_wrapper` empty) keeps them byte for byte. ENG-581
# re-records the arg-key form's on purpose (on 7ebed84e): its fourth body, the calls-or-document union, was the 400
# and is now its own calls beside the document; the XML and Pythonic forms' stand
FORCED_BODIES = (
    {"tools": TOOLS, "tool_choice": "required"},
    {"tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": True},
    {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "write_file"}}},
    {"tools": TOOLS, "tool_choice": "auto", "response_format": {"type": "json_object"}},
)
# Updated for PR #194 + follow-up: bounded JSON WS (`{0,12}`) and bounded-space STRING_CHAR_BOUNDED
# in `engine/grammar.py` change the document/JSON-parameter regexes of forms that emit JSON.
FORCED_PIN = {"pythonic": "2ab9f22930de2d8ea1480e14d0c2c69b6227b639ced102615f5b55ad5ffd246d",
              "argkey": "25b260e4f88a6d05b78c34c4002e12823abc1014138b82245ea23205010235e6",
              "atem_xml": "6af6138f8623b43ada50717ff94f8af3b2edb0092a909b76084500ee8cecbed0",
              "bracket_args": "fbce58a1a9a7577b3738a02f7cf090911b6a0e6585e973682acc22d4a851ed47",
              "channel_json": "f7665f7a6ee643beafa06aefbbcc07143b25ff4788918f478e17a2292b3f2928",
              "xml_attr": "1d2772f63b28974e55eefa19d102580b081175d147000c3b59050ddef3ca84f8",
              "xml_exact": "c9d475aebb0b6cbbecb7bb0e34f64b86d07294aa18ee429823807d4e35934894",
              "xml": "a45791ef2e5cc71e38cc87720bb5227f9966391ec499c5726864158dba8cd85b"}
VOCAB_PIN = "1abad335ae476cd8e04a1350a38ee01f3f0af384d48ec4856a5bbbe9d46f6429"


class _TagTok:
    """A byte-level tokenizer (ids 0-255 the bytes, as GPT-2's pieces) with every form's tags as added ids from 256,
    text in the answer: what Vocab.from_tokenizer reads of a served tokenizer."""

    TAGS = ("<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
            "<|tool_call_start|>", "<|tool_call_end|>")
    unk_token_id = None
    all_special_ids = [264]

    def __init__(self):
        from server.logprobs import _DECODER
        self.enc = {b: c for c, b in _DECODER.items()}
        self.added_tokens_decoder = {256 + k: t for k, t in enumerate(self.TAGS)}

    def __len__(self):
        return 265

    def convert_ids_to_tokens(self, ids):
        return [self.enc[i] if i < 256 else self.added_tokens_decoder.get(i, "<eos>") for i in ids]

    def convert_tokens_to_ids(self, t):
        return 256 + self.TAGS.index(t) if t in self.TAGS else None

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.added_tokens_decoder[i] if i in self.added_tokens_decoder else
                       ("" if i == 264 else bytes([i]).decode("latin-1")) for i in ids)


def _forced_digest(fmt) -> str:
    import hashlib
    from server import compat
    rows = []
    for body in FORCED_BODIES:
        try:
            a = compat.answer_constraint(dict(body, messages=[]), True, fmt=fmt)
            rows.append(None if a is None else [a.pattern, a.kind, sorted((k, sorted(v)) for k, v in (a.types or {}).items()),
                                                a.calls, a.parts, list(a.markers)])
        except compat.Refusal as exc:
            rows.append(["refused", exc.param])
    act = compat.act_constraint({"kind": "choice", "value": ["write_file"], "scope": "tool_args", "strict": False},
                                dict(FORCED_BODIES[0], messages=[]), True, 265, fmt=fmt)
    rows.append([act.answer.pattern, list(act.answer.markers), act.same_as])
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _vocab_digest() -> str:
    import hashlib
    tok = _TagTok()
    out = []
    for fmt in _formats().values():
        for markers in ((), G.CALL_MARKERS, tuple(fmt.markers)):
            v = G.Vocab.from_tokenizer(tok, 266, markers=markers)
            out.append([b.hex() if b else None for b in v.bytes])
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


def test_a_form_without_a_wrapper_keeps_its_forced_calls():
    """ENG-472: every form's forced calls (required, parallel, named; the calls-or-document union; the extension's
    tool_args act) and the vocabulary their markers build are the bytes recorded before a family could name the tags
    its model writes around a turn's calls; every family but the one that names them names none."""
    got = {name: _forced_digest(fmt) for name, fmt in _formats().items()}
    assert got == FORCED_PIN, got
    assert _vocab_digest() == VOCAB_PIN, _vocab_digest()
    named = {n for n, a in REGISTRY.items() if getattr(a.spec, "call_wrapper", ())}
    assert named <= {"hy_v4_flash"}, named
    return f"{len(got)} forms x {len(FORCED_BODIES) + 1} constraints, one vocabulary per form's markers; wrappers: {sorted(named)}"


def test_a_form_with_its_own_calls_joins_a_document():
    """ENG-581: the XML and arg-key forms join calls and a document under auto (`joins_documents`), the Pythonic
    form keeps the 400; the extension's SET_CONSTRAINT regex beside tools joins the same way on the arg-key form,
    with the family's wrapper around the calls and the form's tags and the wrapper as markers."""
    from server import compat
    from server.api.toolformats import argkey
    fmts = _formats()
    assert {n for n, f in fmts.items() if f.joins_documents} == {"xml", "xml_exact", "argkey", "atem_xml", "bracket_args", "channel_json", "xml_attr"}, fmts
    body = {"messages": [], "tools": TOOLS, "response_format": {"type": "json_object"}}
    try:
        compat.answer_constraint(body, True, fmt="pythonic")
        raise AssertionError("the Pythonic form cannot join a document")
    except compat.Refusal as exc:
        assert exc.param == "tools" and "not served in this model's tool-call format" in str(exc), str(exc)
    wrapper = ("<tool_calls>", "</tool_calls>")
    for wrap in ((), wrapper):
        act = compat.act_constraint({"kind": "regex", "value": "[a-z]{1,8}", "scope": None, "strict": False},
                                    {"messages": [], "tools": TOOLS}, True, 265, fmt="argkey", wrapper=wrap)
        a = act.answer
        assert a.kind == "response_format" and a.calls and a.parts is not None, a
        assert a.markers == argkey.MARKERS + wrap and act.same_as == {"structured_outputs": {"regex": "[a-z]{1,8}"}}
        d = G.compile_regex(a.pattern)
        for text, ok in (("abc", True), (fmts["argkey"].forced_render("write_file", {"path": "a", "content": "b"}), True),
                         ("<tool_calls><tool_call>write_file<arg_key>path</arg_key><arg_value>a</arg_value><arg_key>"
                          "content</arg_key><arg_value>b</arg_value></tool_call></tool_calls>", bool(wrap)),
                         ("<tool_call>\n<function=write_file>\n</function>\n</tool_call>", False), ("", False)):
            assert bool(d.accept[d.walk(d.start, text.encode())]) == ok, (wrap, text)
    return "xml and argkey join, pythonic refuses; the act's regex joins the arg-key calls, with and without the wrapper"


def test_a_schema_the_calls_cannot_read_is_a_400():
    """ENG-581's review: a function whose `parameters.properties` is not an object, or whose `required` is null, a
    number, a bool or a list holding objects, stopped every form's `forced_regex` with a TypeError (a 500) under
    `tool_choice` required, a named function and auto beside a document; so did a parameter's value schema that
    schema_regex cannot read (a nested `properties` list, `required` null, `minItems` a word). Now each is the 400
    on `tools`. What was
    served still is: an empty list for no properties, a `required` string, list of numbers or object. Only the
    functions the calls may name are read."""
    from server import compat
    fmts = _formats()
    ok = {"type": "function", "function": {"name": "ok", "parameters": {"type": "object", "properties": {}}}}
    bad = {"props a list": {"properties": ["a"]}, "props a string": {"properties": "a"},
           "required null": {"properties": {"a": {"type": "string"}}, "required": None},
           "required a number": {"properties": {"a": {"type": "string"}}, "required": 1},
           "required a bool": {"properties": {"a": {"type": "string"}}, "required": True},
           "required objects": {"properties": {"a": {"type": "string"}}, "required": [{"a": 1}]},
           # a parameter's own value schema, read by schema_regex: a TypeError or a ValueError there was a 500 too
           "nested props a list": {"properties": {"u": {"type": "object", "properties": [1]}}},
           "nested props of strings": {"properties": {"u": {"type": "object", "properties": ["x"]}}, "required": ["u"]},
           "nested required null": {"properties": {"u": {"type": "object", "properties": {"x": {"type": "string"}},
                                                         "required": None}}},
           "nested minItems a word": {"properties": {"u": {"type": "array", "minItems": "x"}}}}
    served = [{"properties": []}, {"properties": {"a": {"type": "string"}}, "required": "a"},
              {"properties": {"a": {"type": "string"}}, "required": [1]},
              {"properties": {"a": {"type": "string"}}, "required": {"a": 1}},
              {"properties": {"u": {"type": "object", "properties": []}}}]
    bodies = {"required": {"tool_choice": "required"},
              "named": {"tool_choice": {"type": "function", "function": {"name": "f"}}},
              "auto + document": {"response_format": {"type": "json_object"}}}
    seen = 0
    for name, fmt in fmts.items():
        for label, params in bad.items():
            tools = [{"type": "function", "function": {"name": "f", "parameters": dict(params, type="object")}}, ok]
            for mode, extra in bodies.items():
                if mode == "auto + document" and not fmt.joins_documents:
                    continue                                   # the form's own 400 comes first
                try:
                    compat.answer_constraint(dict(extra, messages=[], tools=tools), True, fmt=fmt)
                except compat.Refusal as exc:
                    assert exc.param == "tools" and "function 'f'" in str(exc), (name, label, mode, str(exc))
                    seen += 1
                else:
                    raise AssertionError(f"{name} {label} {mode}: served")
            # a named call to the readable function does not read the other one
            a = compat.answer_constraint({"messages": [], "tools": tools, "tool_choice": {
                "type": "function", "function": {"name": "ok"}}}, True, fmt=fmt)
            assert a is not None and a.kind == "tool_choice", (name, label)
        for params in served:
            tools = [{"type": "function", "function": {"name": "f", "parameters": dict(params, type="object")}}]
            for mode, extra in bodies.items():
                if mode != "auto + document" or fmt.joins_documents:
                    got = compat.answer_constraint(dict(extra, messages=[], tools=tools), True, fmt=fmt)
                    assert got is not None, (name, params)
        # two functions of one name: the constraint reads the last (each form's `by_name`), so an unreadable first
        # copy is served, as it was before ENG-581, and an unreadable last copy is the 400
        good = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
        for label, params in bad.items():
            copies = [{"type": "function", "function": {"name": "f", "parameters": dict(params, type="object")}},
                      {"type": "function", "function": {"name": "f", "parameters": good}}]
            for mode, extra in bodies.items():
                if mode == "auto + document" and not fmt.joins_documents:
                    continue
                got = compat.answer_constraint(dict(extra, messages=[], tools=copies), True, fmt=fmt)
                assert got is not None, (name, label, mode)
                try:
                    compat.answer_constraint(dict(extra, messages=[], tools=copies[::-1]), True, fmt=fmt)
                except compat.Refusal as exc:
                    assert exc.param == "tools" and "function 'f'" in str(exc), (name, label, mode, str(exc))
                else:
                    raise AssertionError(f"{name} {label} {mode}: the unreadable last copy was served")
    return (f"{seen} 400s on tools over {len(fmts)} forms; a named call reads its own function only; "
            f"{len(served)} odd shapes served as before; of two copies of a name, the last is read")


def test_large_tool_call_streaming_advances_close_scan_monotonically():
    """`ToolCallBuffer.feed` scans for `</tool_call>` from `_close_scan` (`O(1)` per token on multi-KB tool calls),
    advances `_close_scan` monotonically while the block is open, handles split `</tool_call>` tags across every
    offset and multiple calls in one chunk, and resets `_close_scan` on close, `cut()`, `drop_open()`, `flush()` and
    `finish()`."""
    from server.api.toolcall import CLOSE
    big_body = "\n".join(f"line {i}: x < y && a[{i}] = '<tag>{i}</tag>';" for i in range(400))
    big_args = {"path": "/tmp/big_module.js", "content": big_body, "n": 42}

    def run_stream(fmt, text: str, size: int):
        b = ToolCallBuffer(names=["write_file"], types=TYPES, fmt=fmt)
        rw = fmt.stream_rewriter()
        content, arg_stream, scans = "", {}, []
        prev_scan = 0
        for i in range(0, len(text), size):
            piece = text[i:i + size]
            was_open = b._open
            content += "".join(b.feed(rw.feed(piece) if rw is not None else piece))
            for d in b.drain_deltas():
                idx = d["index"]
                fn = d["function"]
                if "name" in fn:
                    arg_stream[idx] = [fn["name"], fn.get("arguments", "")]
                else:
                    arg_stream[idx][1] += fn.get("arguments", "")
            if b._open:
                want_scan = max(0, len(b._buf) - len(CLOSE) + 1)
                assert b._close_scan == want_scan, (fmt.name, size, i, b._close_scan, want_scan)
                if was_open:
                    assert b._close_scan >= prev_scan, (fmt.name, size, i, prev_scan, b._close_scan)
                prev_scan = b._close_scan
                scans.append(b._close_scan)
            else:
                assert b._close_scan == 0, (fmt.name, size, i, b._close_scan)
                prev_scan = 0
        if rw is not None:
            content += "".join(b.feed(rw.finish(eos=True)))
        left, tail_deltas = b.finish(eos=True)
        for d in tail_deltas:
            arg_stream[d["index"]] = [d["function"]["name"], d["function"]["arguments"]]
        assert b._close_scan == 0
        calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in b.calls]
        streamed = [(v[0], json.loads(v[1])) for _, v in sorted(arg_stream.items())]
        return calls, streamed, content + left, scans

    fmts = _formats()
    xml_fmt = fmts["xml"]
    xml_text = "Updating file.\n" + xml_fmt.render("write_file", big_args) + "\nAll done."
    ref_calls, ref_streamed, ref_content, _ = run_stream(xml_fmt, xml_text, len(xml_text))
    assert ref_calls == [("write_file", big_args)] == ref_streamed
    assert ref_content == "Updating file.\n\nAll done."
    for size in (5, 37, 128):
        calls, streamed, content, scans = run_stream(xml_fmt, xml_text, size)
        assert calls == ref_calls and streamed == ref_streamed and content == ref_content, size
        assert len(scans) > 50 and scans[-1] > 10_000 and scans == sorted(scans), (size, scans[:5], scans[-5:])

    # Every split point across `</tool_call>` (after a near-miss `</tool_call` inside the value)
    tricky_args = {"path": "/tmp/t.txt", "content": "prefix </tool_call not closed yet\n" + "z" * 200, "n": 1}
    tricky = "Start:" + xml_fmt.render("write_file", tricky_args) + ":End"
    close_at = tricky.rfind(CLOSE)
    for k in range(1, len(CLOSE)):
        b = ToolCallBuffer(names=["write_file"], types=TYPES, fmt="xml")
        parts = [tricky[:80], tricky[80:close_at + k], tricky[close_at + k:]]
        out = "".join("".join(b.feed(p)) for p in parts)
        b.drain_deltas()
        left, _ = b.finish(eos=True)
        got = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in b.calls]
        assert got == [("write_file", tricky_args)] and out + left == "Start::End" and b._close_scan == 0, k

    # Two calls in a single chunk, plus resets on cut(), drop_open() and flush()
    two = (xml_fmt.render("write_file", {"path": "a", "content": "1", "n": 1}) + " mid "
           + xml_fmt.render("write_file", {"path": "b", "content": "2", "n": 2}))
    b2 = ToolCallBuffer(names=["write_file"], types=TYPES, fmt="xml")
    mid = "".join(b2.feed(two))
    left2, _ = b2.finish(eos=True)
    assert [json.loads(c["function"]["arguments"])["path"] for c in b2.calls] == ["a", "b"]
    assert mid + left2 == " mid " and b2._close_scan == 0

    open_half = xml_fmt.render("write_file", big_args)[:-len(CLOSE)]
    for action in ("cut", "drop_open", "flush", "finish_hold", "finish_live"):
        b3 = ToolCallBuffer(names=["write_file"], types=TYPES, fmt="xml", hold=(action == "finish_hold"))
        b3.feed(open_half[:500])
        b3.feed(open_half[500:2500])
        assert b3._open and b3._close_scan > 2000
        if action == "cut":
            b3.cut()
        elif action == "drop_open":
            assert b3.drop_open()
        elif action == "flush":
            b3.flush()
        else:
            b3.finish(eos=False)
        assert not b3._open and b3._close_scan == 0, action
    return f"multi-KB tool call streamed with monotonic _close_scan ({len(big_body)} chars), all {len(CLOSE) - 1} splits & resets exact"


def test_xml_orphan_arg_tail_guard():
    """XML `<parameter=...>` values ending with stray `<arg>`/`<arg_key>`/`<arg_value>` are
    rejected as truncated/corrupt calls across `parse_tool_calls`, `answer_items`, `diagnose`,
    `repair`, and `ToolCallBuffer` (live, buffered, and held), while mid-text `<arg>` stays valid."""
    from server.api.toolcall import answer_items, repair

    corrupt_cases = [
        ("write", "content",
         "Updating.\n<tool_call>\n<function=write>\n<parameter=filePath>\n/tmp/app.js\n</parameter>\n"
         "<parameter=content>\nfor (let i = <arg>\n</parameter>\n</function>\n</tool_call>"),
        ("write", "content",
         "<tool_call>\n<function=write>\n<parameter=filePath>\n/tmp/app.js\n</parameter>\n"
         "<parameter=content>\nfor (let i = <arg>   \n  </parameter>\n</function>\n</tool_call>"),
        ("shell", "command",
         "<tool_call>\n<function=shell>\n<parameter=command>\nls -la <arg_key>\n</parameter>\n"
         "</function>\n</tool_call>"),
        ("shell", "command",
         "<tool_call>\n<function=shell>\n<parameter=command>\npytest <arg_value> \n</parameter>\n"
         "</function>\n</tool_call>"),
        ("write", "content",
         "<tool_call>\n<function=write>\n<parameter=filePath>\n/tmp/app.js\n</parameter>\n"
         "<parameter=content>\nfor (let i = <arg>\n</function>\n</tool_call>"),
    ]
    for tool_name, param_name, text in corrupt_cases:
        content, calls = parse_tool_calls(text, names=["write", "shell"], eos=True)
        assert calls == [] and content == text, (tool_name, calls, content)
        items = answer_items(text, names=["write", "shell"], eos=True)
        assert len(items) == 1 and "bad" in items[0] and items[0]["closed"] is True, items
        inner = items[0]["bad"]
        assert "stray boundary tag" in diagnose(inner) or "has no </parameter>" in diagnose(inner), diagnose(inner)
        assert repair(inner) is None, (tool_name, repair(inner))

        # Unclosed block at EOS (tier 2) must also reject
        unclosed = text.replace("</tool_call>", "")
        u_content, u_calls = parse_tool_calls(unclosed, names=["write", "shell"], eos=True)
        assert u_calls == [] and u_content == unclosed, (tool_name, u_calls)

        for size in (1, 3, 7, len(text)):
            # 1) hold=True: held as bad, zero deltas, zero calls
            bh = ToolCallBuffer(names=["write", "shell"], hold=True)
            for i in range(0, len(text), size):
                bh.feed(text[i:i + size])
            _, d_h = bh.finish(eos=True)
            assert bh.calls == [] and d_h == [] and bh.drain_deltas() == []
            held = bh.take_held()
            assert len(held) == 1 and "bad" in held[0], (size, held)

            # 2) live=False: zero deltas, zero calls, content fallback equals parse_tool_calls
            bn = ToolCallBuffer(names=["write", "shell"], live=False)
            out_n = ""
            deltas_n = []
            for i in range(0, len(text), size):
                out_n += "".join(bn.feed(text[i:i + size]))
                deltas_n.extend(bn.drain_deltas())
            left_n, tail_n = bn.finish(eos=True)
            assert bn.calls == [] and deltas_n == [] and tail_n == []
            assert out_n + left_n == text, (size, out_n + left_n)
            assert not bn.cut_live and bn.discarded == 0

            # 3) live=True (default): zero parsed calls, telemetry records cut_live + discarded == 1,
            # and no streamed delta completes valid JSON
            bl = ToolCallBuffer(names=["write", "shell"], live=True)
            assembled = {}
            for i in range(0, len(text), size):
                bl.feed(text[i:i + size])
                for d in bl.drain_deltas():
                    assembled[d["index"]] = assembled.get(d["index"], "") + d["function"].get("arguments", "")
            _, tail_l = bl.finish(eos=True)
            for d in tail_l:
                assembled[d["index"]] = assembled.get(d["index"], "") + d["function"].get("arguments", "")
            assert bl.calls == [], (size, bl.calls)
            assert bl.cut_live is True and bl.discarded == 1, (size, bl.cut_live, bl.discarded)
            for idx, arg_s in assembled.items():
                try:
                    json.loads(arg_s)
                    raise AssertionError(f"live stream closed corrupt call into valid JSON (size={size}): {arg_s!r}")
                except ValueError:
                    pass

        # Unclosed block at EOS with live=True must also record cut_live=True and discarded==1 (no double-count)
        blu = ToolCallBuffer(names=["write", "shell"], live=True)
        for i in range(0, len(unclosed), 5):
            blu.feed(unclosed[i:i + 5])
            blu.drain_deltas()
        blu.finish(eos=True)
        assert blu.calls == [] and blu.cut_live is True and blu.discarded == 1, (blu.cut_live, blu.discarded)

    # Legitimate mid-text or closed `<arg>...</arg>` values still parse identically in both paths
    ok_cases = [
        ("shell", {"command": "echo 'Usage: cmd <arg> value'"},
         "<tool_call>\n<function=shell>\n<parameter=command>\necho 'Usage: cmd <arg> value'\n"
         "</parameter>\n</function>\n</tool_call>"),
        ("write", {"filePath": "/tmp/doc.xml", "content": "<arg>hello</arg>"},
         "<tool_call>\n<function=write>\n<parameter=filePath>\n/tmp/doc.xml\n</parameter>\n"
         "<parameter=content>\n<arg>hello</arg>\n</parameter>\n</function>\n</tool_call>"),
    ]
    for name, want_args, text in ok_cases:
        content, calls = parse_tool_calls(text, names=["write", "shell"], eos=True)
        assert content == "" and len(calls) == 1
        assert calls[0]["function"]["name"] == name
        assert json.loads(calls[0]["function"]["arguments"]) == want_args
        for size in (1, 5, len(text)):
            b = ToolCallBuffer(names=["write", "shell"])
            out = ""
            for i in range(0, len(text), size):
                out += "".join(b.feed(text[i:i + size]))
                b.drain_deltas()
            left, _ = b.finish(eos=True)
            assert out + left == "" and len(b.calls) == 1
            assert json.loads(b.calls[0]["function"]["arguments"]) == want_args
    return f"{len(corrupt_cases)} corrupt <arg>-tail cases rejected across all modes; {len(ok_cases)} valid cases preserved"


def _drain_bracket_args(text: str, size: int, *, names=None, types=None, schemas=None,
                        eos: bool = True, live: bool = True, hold: bool = False):
    fmt = toolformats.get("bracket_args")
    rw = fmt.stream_rewriter()
    buf = ToolCallBuffer(names=names, types=types, schemas=schemas, live=live, hold=hold, fmt=fmt)
    content = ""
    deltas = []
    for i in range(0, len(text), size):
        content += "".join(buf.feed(rw.feed(text[i:i + size])))
        deltas.extend(buf.drain_deltas())
    content += "".join(buf.feed(rw.finish(eos=eos)))
    deltas.extend(buf.drain_deltas())
    left, tail = buf.finish(eos=eos)
    deltas.extend(tail)
    return buf, content, left, deltas


def _assemble_deltas(deltas: list[dict]) -> list[tuple[str, str]]:
    by_idx: dict[int, list[str]] = {}
    for d in deltas:
        idx = d["index"]
        fn = d["function"]
        if "name" in fn:
            by_idx[idx] = [fn["name"], fn.get("arguments", "")]
        else:
            by_idx[idx][1] += fn.get("arguments", "")
    assert list(sorted(by_idx)) == list(range(len(by_idx))), by_idx
    return [(v[0], v[1]) for _, v in sorted(by_idx.items())]


def test_bracket_args_live_streaming_truncation_hides_raw_markup():
    """Issue #186: a `bracket_args` call cut by `max_tokens` (`eos=False`) streams live and suppresses
    raw `[TOOL_CALLS]` markup from assistant `content`; `hold=True` captures `cut_block`, and
    `live=False` restores literal `[TOOL_CALLS]` without leaking `<tool_call>`."""
    prose = "I've read all four artifacts. Now I'll patch the regression suite."
    cut_call = (
        '[TOOL_CALLS]patch_artifact[ARGS]{"path": "tests/test_regression.py", '
        '"old_text": "def test_a():\\n    pass", "new_text": "def test_a():\\n    assert True\\n# cut'
    )
    text = prose + cut_call
    for size in (1, 5, 37, len(text)):
        # 1) live=True (default streaming): clean prose only, partial tool_calls delta, cut_live=True
        buf, content, left, deltas = _drain_bracket_args(text, size, names=["patch_artifact"], eos=False, live=True)
        assert content == prose and left == "", (size, content, left)
        assert "[TOOL_CALLS]" not in (content + left) and "<tool_call>" not in (content + left)
        assert buf.calls == [] and buf.cut_live is True and buf.discarded == 1, (size, buf.cut_live, buf.discarded)
        streamed = _assemble_deltas(deltas)
        assert len(streamed) == 1 and streamed[0][0] == "patch_artifact", (size, streamed)
        assert streamed[0][1].startswith('{"path": "tests/test_regression.py"'), (size, streamed)

        # 2) hold=True: prose emitted, cut call captured in cut_block, raw_block restores [TOOL_CALLS]
        bh, ch, lh, dh = _drain_bracket_args(text, size, names=["patch_artifact"], eos=False, hold=True)
        assert ch == prose and lh == "" and dh == [] and bh.calls == [], (size, ch, lh, dh)
        assert bh.cut_block is not None and bh.cut_block.startswith("patch_artifact[ARGS]{")
        assert bh._raw_block(bh.cut_block, False) == cut_call

        # 3) live=False (stop-strings mode): zero deltas, literal [TOOL_CALLS] restored, no <tool_call>
        bn, cn, ln, dn = _drain_bracket_args(text, size, names=["patch_artifact"], eos=False, live=False)
        assert dn == [] and bn.calls == [] and not bn.cut_live and bn.discarded == 0
        assert cn + ln == text and "<tool_call>" not in (cn + ln), (size, cn + ln)

    # [CALL_ID] header and whitespace after [ARGS] are preserved verbatim on live=False / hold=True fallback
    with_id = 'Note.[TOOL_CALLS]patch_artifact[CALL_ID]call_abc123[ARGS]  \n {"path": "a.py", "new_text": "cut'
    bn2, cn2, ln2, dn2 = _drain_bracket_args(with_id, 7, names=["patch_artifact"], eos=False, live=False)
    assert dn2 == [] and cn2 + ln2 == with_id, cn2 + ln2
    bh2, ch2, lh2, dh2 = _drain_bracket_args(with_id, 7, names=["patch_artifact"], eos=False, hold=True)
    assert ch2 == "Note." and lh2 == "" and dh2 == [] and bh2._raw_block(bh2.cut_block, False) == with_id[5:]

    # Consecutive repeat-name call where call #2 is cut by max_tokens (live=True): call #1 stays, no raw markup leaked
    rep_cut = 'Intro.[TOOL_CALLS]read_file[ARGS]{"path": "SPEC.md"}[TOOL_CALLS]read_file[ARGS]{"path": "b.py'
    for size in (1, 7, len(rep_cut)):
        br, cr, lr, dr = _drain_bracket_args(rep_cut, size, names=["read_file"], eos=False, live=True)
        assert cr == "Intro." and lr == "" and "[TOOL_CALLS]" not in (cr + lr), (size, cr, lr)
        assert len(br.calls) == 1 and json.loads(br.calls[0]["function"]["arguments"]) == {"path": "SPEC.md"}
        assert br.cut_live is True and br.discarded == 1, (size, br.cut_live, br.discarded)

    # Literal prose <tool_call>...</tool_call> must never hang, corrupt prose to [TOOL_CALLS], or swallow a later call
    prose_only = "Use <tool_call>example</tool_call> in XML docs."
    for size in (1, 5, len(prose_only)):
        bp, cp, lp, dp = _drain_bracket_args(prose_only, size, names=["read_file"], eos=True, live=True)
        assert cp + lp == prose_only and bp.calls == [] and dp == [] and not bp.cut_live, (size, cp + lp, dp)

    prose_then_call = 'Use <tool_call>example</tool_call> in XML.\n[TOOL_CALLS]read_file[ARGS]{"path": "README.md"}'
    for size in (1, 5, len(prose_then_call)):
        bpc, cpc, lpc, dpc = _drain_bracket_args(prose_then_call, size, names=["read_file"], eos=True, live=True)
        assert cpc + lpc == "Use <tool_call>example</tool_call> in XML.\n", (size, cpc + lpc)
        assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in bpc.calls] == [
            ("read_file", {"path": "README.md"})
        ], (size, bpc.calls)

    prose_unclosed = "Example: <tool_call>incomplete\nmore prose"
    bpu, cpu, lpu, dpu = _drain_bracket_args(prose_unclosed, 5, names=["read_file"], eos=False, live=True)
    assert cpu + lpu == prose_unclosed and bpu.calls == [] and dpu == [], (cpu + lpu, dpu)

    # Prose mentioning [TOOL_CALLS] before a real call must preserve prose and still parse the real call
    prose_marker_call = 'Use [TOOL_CALLS] to call tools.\n[TOOL_CALLS]ping[ARGS]{}'
    for size in (1, 5, len(prose_marker_call)):
        for live in (True, False):
            bm, cm, lm, _ = _drain_bracket_args(prose_marker_call, size, names=["ping"], eos=True, live=live)
            assert cm + lm == "Use [TOOL_CALLS] to call tools.\n", (size, live, cm + lm)
            assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in bm.calls] == [("ping", {})]

    # Invalid headers and literal prose `<tool_call>...[ARGS] not json</tool_call>` must stay verbatim
    for verbatim in (
        '[TOOL_CALLS]line1\nline2[ARGS]{"a": 1}',
        '[TOOL_CALLS]{bad}[ARGS]{"a": 1}',
        '[TOOL_CALLS]<bad>[ARGS]{"a": 1}',
        '[TOOL_CALLS]fn<tool_call>[ARGS]{"a": 1}',
        'Doc: <tool_call>hello [ARGS] not json</tool_call>',
    ):
        for size in (1, 5, len(verbatim)):
            for live in (True, False):
                bv, cv, lv, dv = _drain_bracket_args(verbatim, size, names=["ping"], eos=True, live=live)
                assert cv + lv == verbatim and bv.calls == [] and dv == [], (verbatim, size, live, cv + lv)

    # Unclosed bracket_args call ending at EOS must not emit a spurious "{}" delta via _close_function
    eos_cut = '[TOOL_CALLS]write_file[ARGS]{"path": "a.py"'
    for size in (1, 7, len(eos_cut)):
        be, ce, le, de = _drain_bracket_args(eos_cut, size, names=["write_file"], eos=True, live=True)
        assert ce + le == "" and be.calls == [] and be.cut_live is True and be.discarded == 1
        assert _assemble_deltas(de) == [("write_file", '{"path": "a.py"')], (size, de)
    return "truncated, repeat-cut, prose-<tool_call>, and EOS-cut bracket_args cases verified"


def test_bracket_args_live_streaming_parallel_embedded_tags_and_repairs():
    """Verify `bracket_args` live streaming across parallel same-name calls, embedded `</tool_call>`
    and `[TOOL_CALLS]` strings, `[CALL_ID]` headers, empty `{}`, schema key repairs, typed coercion,
    call-1-complete + call-2-cut, and ArgLoopGuard open-text inspection."""
    fmt = toolformats.get("bracket_args")

    # 1) 4 parallel same-name calls back-to-back (repeat-name calls delivered cleanly at finish sweep)
    parallel = (
        "Reading files."
        '[TOOL_CALLS]read_artifact[ARGS]{"path": "SPEC.md"}'
        '[TOOL_CALLS]read_artifact[ARGS]{"path": "pkg/scheduler.py"}'
        '[TOOL_CALLS]read_artifact[ARGS]{"path": "tests/test_regression.py"}'
        '[TOOL_CALLS]read_artifact[ARGS]{"path": "pkg/__init__.py"}'
    )
    want_paths = ["SPEC.md", "pkg/scheduler.py", "tests/test_regression.py", "pkg/__init__.py"]
    for size in (1, 3, 19, len(parallel)):
        buf, content, left, deltas = _drain_bracket_args(parallel, size, names=["read_artifact"], eos=True)
        assert content + left == "Reading files.", (size, content + left)
        assert [json.loads(c["function"]["arguments"])["path"] for c in buf.calls] == want_paths, (size, buf.calls)
        streamed = _assemble_deltas(deltas)
        assert [(n, json.loads(a)["path"]) for n, a in streamed] == [("read_artifact", p) for p in want_paths]

    # 2) Embedded </tool_call> and [TOOL_CALLS], [CALL_ID], empty {}, nested objects/arrays,
    #    schema key repair (`file_path` -> `path`), and quoted-scalar typed conversion (`"7"` -> `7`)
    schemas = {"write_file": TOOLS[0]["function"]["parameters"], "ping": {"type": "object", "properties": {}}}
    tricky_args = {
        "file_path": "/tmp/x.py",
        "content": 'a = "</tool_call>"\nb = "[TOOL_CALLS]fake[ARGS]{}"\nc = {"k": [1, 2, "}]"]}',
        "n": "7",
    }
    tricky = (
        "Start."
        + f"[TOOL_CALLS]write_file[CALL_ID]id_001[ARGS]{json.dumps(tricky_args)}"
        + "[TOOL_CALLS]ping[ARGS]{}"
        + "End."
    )
    want_write = {"path": "/tmp/x.py", "content": tricky_args["content"], "n": 7}
    # Batch rewrite + parse_tool_calls parity even when args contain literal </tool_call> and <tool_call>
    batch_txt = f'[TOOL_CALLS]write_file[ARGS]{json.dumps({"path": "/tmp/x.py", "content": "</tool_call> and <tool_call>", "n": 7})}'
    bc, bcalls = parse_tool_calls(fmt.rewrite(batch_txt, eos=True), names=["write_file"], eos=True, types=TYPES)
    assert bc == "" and [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in bcalls] == [
        ("write_file", {"path": "/tmp/x.py", "content": "</tool_call> and <tool_call>", "n": 7})
    ], (bc, bcalls)
    for size in (1, 4, 23, len(tricky)):
        buf, content, left, deltas = _drain_bracket_args(
            tricky, size, names=["write_file", "ping"], types=TYPES, schemas=schemas, eos=True,
        )
        assert content + left == "Start.End.", (size, content + left)
        assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in buf.calls] == [
            ("write_file", want_write),
            ("ping", {}),
        ], (size, buf.calls)
        streamed = _assemble_deltas(deltas)
        assert [(n, json.loads(a)) for n, a in streamed] == [("write_file", want_write), ("ping", {})]
        assert any(r["from"] == "file_path" and r["to"] == "path" for r in buf.repairs), buf.repairs

    # 3) Complete call #1 followed by truncated call #2: call #1 stays intact, call #2 suppresses raw markup
    mixed = (
        'Step 1.[TOOL_CALLS]read_artifact[ARGS]{"path": "SPEC.md"}'
        '[TOOL_CALLS]patch_artifact[ARGS]{"path": "tests/test_regression.py", "new_text": "partial'
    )
    buf_m, cm, lm, dm = _drain_bracket_args(mixed, 11, names=["read_artifact", "patch_artifact"], eos=False)
    assert cm + lm == "Step 1." and buf_m.cut_live is True and buf_m.discarded == 1
    assert len(buf_m.calls) == 1 and buf_m.calls[0]["function"]["name"] == "read_artifact"
    streamed_m = _assemble_deltas(dm)
    assert [n for n, _ in streamed_m] == ["read_artifact", "patch_artifact"]
    assert json.loads(streamed_m[0][1]) == {"path": "SPEC.md"}

    # 4) ArgLoopGuard open_text + drop_open across BracketArgsStream and ToolCallBuffer
    rw = fmt.stream_rewriter()
    b_loop = ToolCallBuffer(names=["patch_artifact"], fmt=fmt)
    b_loop.feed(rw.feed('[TOOL_CALLS]patch_artifact[ARGS]{"path": "a.py", "new_text": "repeat'))
    assert b_loop.open_text() is not None
    assert fmt.open_call_name(b_loop.open_text()) == "patch_artifact"
    assert b_loop.drop_open() is True and rw.drop_open() is True
    assert b_loop.open_text() is None and rw.open_text() is None
    assert rw.finish(eos=False) == ""
    return "parallel calls, embedded tags, schema/type repairs, mixed cut, and argloop drop verified"


def test_bracket_args_malformed_json_does_not_close_corrupt_call():
    """Malformed `bracket_args` JSON bodies never emit valid closed tool calls, never leak
    `<tool_call>` under `live=False`, and produce placeholder-free diagnostics."""
    bad_cases = [
        '[TOOL_CALLS]write_file[ARGS]{"path": "a.py", }',
        '[TOOL_CALLS]write_file[ARGS]{"path": [1}}',
        '[TOOL_CALLS]write_file[ARGS]{"path": ]}',
        '[TOOL_CALLS]write_file[ARGS]{"path": }',
        '[TOOL_CALLS]write_file[ARGS]{"path": "unterminated',
        '[TOOL_CALLS]write_file[ARGS][1, 2]',
        '[TOOL_CALLS][ARGS]{"path": "a.py"}',
    ]
    for text in bad_cases:
        for size in (1, 3, len(text)):
            bl, _, _, dl = _drain_bracket_args(text, size, names=["write_file"], eos=True, live=True)
            assert bl.calls == [], (text, size, bl.calls)
            for _, arg_s in _assemble_deltas(dl):
                try:
                    json.loads(arg_s)
                    raise AssertionError(f"corrupt bracket_args closed into valid JSON: {text!r} -> {arg_s!r}")
                except ValueError:
                    pass

            bn, cn, ln, dn = _drain_bracket_args(text, size, names=["write_file"], eos=True, live=False)
            assert bn.calls == [] and dn == []
            assert cn + ln == text and "<tool_call>" not in (cn + ln), (text, size, cn + ln)

    # Non-JSON bodies opening with `{` stay literal on EOS (`malformed-kept-literal` contract)
    for lit in (
        "Broken [TOOL_CALLS]write_file[ARGS]{not json",
        "Broken [TOOL_CALLS]write_file[ARGS]{not json}",
    ):
        for size in (1, 5, len(lit)):
            bl, cl, ll, dl = _drain_bracket_args(lit, size, names=["write_file"], eos=True, live=True)
            assert cl + ll == lit and bl.calls == [] and dl == [] and not bl.cut_live, (lit, size, cl + ll, dl)

    # Opening `{` cut by max_tokens (`eos=False`) still suppresses raw markup under live=True
    for size in (1, 5, 40):
        bc, cc, lc, dc = _drain_bracket_args("Note.[TOOL_CALLS]write_file[ARGS]{", size, names=["write_file"], eos=False, live=True)
        assert cc + lc == "Note." and bc.calls == [] and dc == [] and bc.cut_live is True and bc.discarded == 1

    for inner in ('write_file[ARGS]{bad', '[ARGS]{}', 'write_file[ARGS][1, 2]', 'write_file[ARGS]   '):
        msg = diagnose(inner, "bracket_args")
        assert msg and "NAME" not in msg and "KEY" not in msg, (inner, msg)
    assert "no tool name" in diagnose("[ARGS]{}", "bracket_args")
    return f"{len(bad_cases)} malformed bracket_args cases rejected cleanly across live and non-live modes"


def test_bracket_args_realmark_tools_stream_before_close():
    """SRV-1000: RealMark tool calls (`search_records`, `read_file`, `submit_result`, `get_record`,
    `report_word`, `report_record`) emit incremental `tool_calls` deltas before the closing `}`,
    avoiding single-burst buffering, and enforce `parallel_tool_calls=False` (`max_calls=1`)."""
    fmt = toolformats.get("bracket_args")
    cases = [
        ("search_records", {"query": "record-a1b2c3d4e5f60708", "limit": 5}),
        ("read_file", {"path": "docs/notes/chapter_04.txt", "offset": 120, "limit": 40}),
        ("get_record", {"id": "record-9f8e7d6c5b4a3210"}),
        ("submit_result", {"answer": "elppa ananab yrrehc etad", "verified": True}),
        ("report_word", {"word": "amber"}),
        ("report_record", {"id": "record-0123456789abcdef", "revision": 417}),
    ]
    for name, args in cases:
        raw = fmt.render(name, args)
        for step in (1, 2, 5):
            rw = fmt.stream_rewriter()
            buf = ToolCallBuffer(names=[name], max_calls=1, fmt=fmt, live=True)
            pre_close_deltas = []
            all_deltas = []
            # Feed everything except the final `}` first and confirm live deltas already emitted
            prefix, tail = raw[:-1], raw[-1:]
            for i in range(0, len(prefix), step):
                buf.feed(rw.feed(prefix[i:i + step]))
                ds = buf.drain_deltas()
                pre_close_deltas.extend(ds)
                all_deltas.extend(ds)
            assert len(pre_close_deltas) >= 3, (name, step, pre_close_deltas)
            buf.feed(rw.feed(tail))
            all_deltas.extend(buf.drain_deltas())
            buf.feed(rw.finish(eos=True))
            all_deltas.extend(buf.drain_deltas())
            left, _ = buf.finish(eos=True)
            assert left == "" and len(buf.calls) == 1, (name, step, left, buf.calls)
            assert buf.calls[0]["function"]["name"] == name
            assert json.loads(buf.calls[0]["function"]["arguments"]) == args
            assembled = _assemble_deltas(all_deltas)
            assert len(assembled) == 1 and assembled[0][0] == name and json.loads(assembled[0][1]) == args

    # parallel_tool_calls=False (`max_calls=1`): second call is dropped, first streams cleanly
    two = fmt.render("get_record", {"id": "r1"}) + fmt.render("read_file", {"path": "a.txt"})
    rw = fmt.stream_rewriter()
    buf = ToolCallBuffer(names=["get_record", "read_file"], max_calls=1, fmt=fmt, live=True)
    content_parts = []
    for i in range(0, len(two), 3):
        content_parts.extend(buf.feed(rw.feed(two[i:i + 3])))
        buf.drain_deltas()
    content_parts.extend(buf.feed(rw.finish(eos=True)))
    buf.drain_deltas()
    left, _ = buf.finish(eos=True)
    content = "".join(content_parts)
    assert content == "" and left == "" and len(buf.calls) == 1 and buf.dropped == 1
    assert buf.calls[0]["function"]["name"] == "get_record"
    return f"{len(cases)} RealMark tools stream live before close; max_calls=1 enforced"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
