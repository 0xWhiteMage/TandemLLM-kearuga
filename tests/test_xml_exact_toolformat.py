"""Comprehensive unit tests for the lossless `xml_exact` ToolFormat.

Covers:
- Auto-discovery, metadata, and native `BlockReader` wiring.
- Exact byte preservation (leading spaces/tabs, inner/trailing newlines, blank lines,
  empty strings, inline spacing, CRLF vs LF framing, bare trailing `\\r` preservation).
- Schema-aware non-string coercion vs untouched string preservation.
- Byte-for-byte streaming (1-char, multi-char, random chunks, multi-byte UTF-8 / emoji)
  == batch `parse_tool_calls` parity, including live OpenAI delta reconstruction.
- Embedded XML tags inside code parameters (`</function><function=...>`, `</tool_call>`,
  `</parameter>`, `</function>`, `</parameter></function>`, `<parameter=...>`, `<function=...>`).
- Malformed native blocks rejected cleanly without legacy XML fallback or manufactured calls
  (dangling parameters, junk between parameters/functions, missing `</function>` inside closed
  blocks, live/final disagreement suppression).
- Multi-turn round-trip through `_normalize_tool_arguments` and Jinja template rendering.
- Reasoning isolation (`<think>...</think>` illustrative tool calls never executed).
- Interrupted/truncated streams (`eos=True` vs `eos=False`) and orphan `<arg>` tail guards.
- Constrained decoding (`forced_regex` for `required`, named tool, parallel, `response_format`).
- Consecutive duplicate call deduplication, `diagnose`, `open_call_name`, and
  unchanged legacy `"xml"` format behavior.

Run: python3 tests/test_xml_exact_toolformat.py  (or pytest tests/test_xml_exact_toolformat.py)
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys

import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine import grammar  # noqa: E402
from server import compat  # noqa: E402
from server.api import toolformats  # noqa: E402
from server.api.toolcall import (  # noqa: E402
    ToolCallBuffer,
    answer_items,
    diagnose,
    parse_tool_calls,
    rewrite_native,
    schema_types,
)
from server.api.toolformats.xml_exact import (  # noqa: E402
    FORMAT,
    StrictText,
    XmlExactCalls,
    XmlExactReader,
    _strip_framing_newlines,
    rewrite_xml_exact,
)
from server.app import _normalize_tool_arguments, _reasoning_head  # noqa: E402
from server.stream import Reasoning  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "code": {"type": "string"},
                    "patch": {"type": "string"},
                    "text": {"type": "string"},
                    "empty": {"type": "string"},
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                    "items": {"type": "array", "items": {"type": "string"}},
                    "meta": {"type": "object"},
                    "nothing": {"type": "null"},
                    "maybe_int": {"type": ["integer", "null"]},
                    "maybe_str": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                    "mode": {"type": "string", "enum": ["fast", "exact"]},
                    "tag": {"type": "string", "pattern": "[a-z]+"},
                },
                "required": ["path", "code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TYPES = schema_types(TOOLS)
NAMES = ["write_file", "get_time"]

# Exact tool-call rendering section of the XML chat template (multi-turn round-trip).
CHAT_TEMPLATE_TOOL_EXCERPT = """\
{%- for message in messages %}
{%- if message.role == "assistant" and message.tool_calls is defined and message.tool_calls | length > 0 %}
{{- '<|im_start|>assistant\\n' -}}
{{- '<think></think>' -}}
{%- for tool_call in message.tool_calls %}
{%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}
{{- '<tool_call>\\n<function=' ~ tool_call.name ~ '>\\n' -}}
{%- if tool_call.arguments is defined %}
{%- for args_name, args_value in tool_call.arguments|items %}
{{- '<parameter=' ~ args_name ~ '>\\n' -}}
{%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
{{- args_value ~ '\\n</parameter>\\n' -}}
{%- endfor %}
{%- endif %}
{{- '</function>\\n</tool_call>\\n' -}}
{%- endfor %}
{{- '<|im_end|>\\n' -}}
{%- elif message.role == "user" %}
{{- '<|im_start|>user\\n' ~ (message.content | string) ~ '<|im_end|>\\n' -}}
{%- elif message.role == "tool" %}
{{- '<|im_start|>tool\\n<tool_response>\\n' ~ message.content ~ '\\n</tool_response>\\n<|im_end|>\\n' -}}
{%- endif %}
{%- endfor %}
"""


def _stream_run(text: str, chunks: list[str], *, types=TYPES, names=NAMES,
                eos: bool = True, live: bool = True, hold: bool = False,
                fmt: str = "xml_exact"):
    """Feed `chunks` through `ToolCallBuffer` and reconstruct both `b.calls` and live deltas."""
    buf = ToolCallBuffer(names=names, types=types, fmt=fmt, live=live, hold=hold)
    content_parts: list[str] = []
    deltas: list[dict] = []
    for piece in chunks:
        content_parts.extend(buf.feed(piece))
        deltas.extend(buf.drain_deltas())
    left, tail_deltas = buf.finish(eos=eos)
    deltas.extend(buf.drain_deltas())
    deltas.extend(tail_deltas)
    content = "".join(content_parts) + left

    assembled: dict[int, dict] = {}
    for d in deltas:
        idx = d["index"]
        fn = d["function"]
        if idx not in assembled:
            assembled[idx] = {
                "id": d.get("id"),
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", ""),
            }
        else:
            if "name" in fn:
                assembled[idx]["name"] += fn["name"]
            if "arguments" in fn:
                assembled[idx]["arguments"] += fn["arguments"]
    return buf, content, deltas, assembled


def _chunk_fixed(text: str, size: int) -> list[str]:
    if not text:
        return []
    return [text[i:i + size] for i in range(0, len(text), size)]


def _chunk_random(text: str, seed: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        step = rng.randint(1, 9)
        out.append(text[i:i + step])
        i += step
    return out


# ------------------------------------------------------------------ 1: registration & metadata

def test_auto_discovery_and_metadata():
    fmt = toolformats.get("xml_exact")
    assert fmt.name == "xml_exact"
    assert fmt.joins_documents is True
    assert fmt.markers == ("<tool_call>", "</tool_call>")
    assert fmt.stream_rewriter() is None
    assert isinstance(fmt.buffer_reader(), XmlExactReader)
    assert toolformats.resolve("xml_exact") is fmt


# ------------------------------------------------------------------ 2: exact byte preservation & bare \r

def test_framing_newline_rule_batch_and_1char_streaming():
    cases = [
        ("\n    def f():\n        return 1\n\n", "    def f():\n        return 1\n"),
        ("\n\tcc -O2 main.c\n", "\tcc -O2 main.c"),
        ("\n  a\nb\n\n", "  a\nb\n"),
        ("\n\n", ""),
        ("\n", ""),
        ("", ""),
        ("\n\n\n", "\n"),
        ("\n\nleading blank\n", "\nleading blank"),
        ("\nhello\n\n\n", "hello\n\n"),
        ("\n   \n", "   "),
        ("\n\t\t\n", "\t\t"),
        ("hello", "hello"),
        ("  hi  ", "  hi  "),
        ("  hi  \n", "  hi  "),
        ("\n  hi  ", "  hi  "),
        # LF framing preserves bare trailing \r and inner \r\n losslessly
        ("\nhello\r\n", "hello\r"),
        ("\n\r\n", "\r"),
        ("\nhello\r\n\n", "hello\r\n"),
        ("\n\r", "\r"),
        # CRLF framing strips matching \r\n at both ends
        ("\r\n    indented\r\n\r\n", "    indented\r\n"),
        ("\r\n\r\n", ""),
        ("\r\n", ""),
        ("\r\n\n", ""),
        ("\r\n\r", "\r"),
        # Inline bare \r cases
        ("\r", "\r"),
        ("\r\r", "\r\r"),
        ("\r\r\n", "\r"),
        ("\rfoo\r", "\rfoo\r"),
    ]
    for raw, expected in cases:
        assert _strip_framing_newlines(raw) == expected, (raw, expected)

        wire = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\n/tmp/x\n</parameter>\n"
            f"<parameter=code>{raw}</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        c1, calls1 = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
        assert c1 == "" and len(calls1) == 1, (raw, c1, calls1)
        assert json.loads(calls1[0]["function"]["arguments"]) == {"path": "/tmp/x", "code": expected}

        rew = rewrite_native(wire, "xml_exact", eos=True)
        assert isinstance(rew, StrictText)
        c2, calls2 = parse_tool_calls(rew, names=NAMES, eos=True, types=TYPES)
        assert c2 == "" and len(calls2) == 1
        assert json.loads(calls2[0]["function"]["arguments"]) == {"path": "/tmp/x", "code": expected}

        for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 2), _chunk_fixed(wire, 3), [wire]):
            buf, content, _, assembled = _stream_run(wire, chunks)
            assert content == ""
            assert len(buf.calls) == 1
            assert json.loads(buf.calls[0]["function"]["arguments"]) == {"path": "/tmp/x", "code": expected}
            assert list(assembled.keys()) == [0], (raw, assembled)
            assert assembled[0]["name"] == "write_file"
            assert json.loads(assembled[0]["arguments"]) == {"path": "/tmp/x", "code": expected}
            assert buf.calls[0]["id"] in buf.streamed_ids


def test_bare_trailing_cr_render_roundtrip():
    """FORMAT.render('f', {'a': 'hello\\r'}) round-trips 100% losslessly across batch, chunked, and 1-char streaming."""
    for val in ("hello\r", "\r", "\r\r", "a\rb\r", "hello\r\n", "line1\r\nline2\r"):
        wire = FORMAT.render("f", {"a": val})
        c, calls = parse_tool_calls(wire, eos=True, fmt="xml_exact")
        assert c == "" and len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {"a": val}, (val, calls)

        c2, calls2 = parse_tool_calls(FORMAT.rewrite(wire, eos=True), eos=True)
        assert c2 == "" and len(calls2) == 1
        assert json.loads(calls2[0]["function"]["arguments"]) == {"a": val}

        for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 2), _chunk_fixed(wire, 5), _chunk_random(wire, 13), [wire]):
            buf, sc, _, assembled = _stream_run(wire, chunks, types=None, names=None)
            assert sc == "" and len(buf.calls) == 1 and not buf.cut_live
            assert json.loads(buf.calls[0]["function"]["arguments"]) == {"a": val}
            assert list(assembled.keys()) == [0]
            assert json.loads(assembled[0]["arguments"]) == {"a": val}
            assert buf.calls[0]["id"] in buf.streamed_ids


def test_python_yaml_makefile_exact_preservation():
    yaml_body = "services:\n  api:\n    image: app:latest\n    ports:\n      - '8080:8080'\n"
    makefile_body = "all:\n\tcc -O2 main.c -o app\n\t@echo done\n"
    python_body = "    def compute(x):\n        if x > 0:\n            return x * 2\n        return 0\n"

    wire = (
        "Applying edits.\n"
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/docker-compose.yml\n</parameter>\n"
        f"<parameter=code>\n{yaml_body}\n</parameter>\n"
        f"<parameter=patch>\n{makefile_body}\n</parameter>\n"
        f"<parameter=text>\n{python_body}\n</parameter>\n"
        "<parameter=empty>\n\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    want = {
        "path": "/tmp/docker-compose.yml",
        "code": yaml_body,
        "patch": makefile_body,
        "text": python_body,
        "empty": "",
    }
    content, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert content == "Applying edits.\n"
    assert json.loads(calls[0]["function"]["arguments"]) == want

    for size in (1, 4, 17, len(wire)):
        buf, sc, _, assembled = _stream_run(wire, _chunk_fixed(wire, size))
        assert sc == "Applying edits.\n"
        assert json.loads(buf.calls[0]["function"]["arguments"]) == want
        assert json.loads(assembled[0]["arguments"]) == want


# ------------------------------------------------------------------ 3: schema-aware coercion

def test_schema_aware_coercion_and_string_preservation():
    wire = (
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n0123\n</parameter>\n"
        "<parameter=code>\ntrue\n</parameter>\n"
        "<parameter=patch>\n  [1,2]  \n</parameter>\n"
        "<parameter=text>\nnull\n</parameter>\n"
        "<parameter=maybe_str>\n42\n</parameter>\n"
        "<parameter=count>\n42\n</parameter>\n"
        "<parameter=ratio>\n3.14\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "<parameter=items>\n[\"a\", \"b\"]\n</parameter>\n"
        "<parameter=meta>\n{\"k\": [1, 2]}\n</parameter>\n"
        "<parameter=nothing>\nnull\n</parameter>\n"
        "<parameter=maybe_int>\n7\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    want = {
        "path": "0123",
        "code": "true",
        "patch": "  [1,2]  ",
        "text": "null",
        "maybe_str": "42",
        "count": 42,
        "ratio": 3.14,
        "flag": True,
        "items": ["a", "b"],
        "meta": {"k": [1, 2]},
        "nothing": None,
        "maybe_int": 7,
    }
    c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == "" and len(calls) == 1
    got = json.loads(calls[0]["function"]["arguments"])
    assert got == want
    assert type(got["count"]) is int
    assert type(got["ratio"]) is float
    assert type(got["flag"]) is bool
    assert got["nothing"] is None
    assert type(got["path"]) is str and type(got["code"]) is str and type(got["maybe_str"]) is str

    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 5), _chunk_random(wire, 11)):
        buf, sc, _, assembled = _stream_run(wire, chunks)
        assert sc == ""
        assert json.loads(buf.calls[0]["function"]["arguments"]) == want
        assert json.loads(assembled[0]["arguments"]) == want
        assert buf.calls[0]["id"] in buf.streamed_ids


def test_untyped_calls_preserve_all_values_as_exact_strings():
    wire = (
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n  007  \n</parameter>\n"
        "<parameter=count>\n42\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    want = {"path": "  007  ", "count": "42", "flag": "true"}
    _, calls = parse_tool_calls(wire, names=None, eos=True, types=None, fmt="xml_exact")
    assert json.loads(calls[0]["function"]["arguments"]) == want

    buf, _, _, assembled = _stream_run(wire, _chunk_fixed(wire, 1), types=None, names=None)
    assert json.loads(buf.calls[0]["function"]["arguments"]) == want
    assert json.loads(assembled[0]["arguments"]) == want


def test_python_bool_and_float_integer_coercion():
    wire = (
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/a\n</parameter>\n"
        "<parameter=code>\nx\n</parameter>\n"
        "<parameter=flag>\nFalse\n</parameter>\n"
        "<parameter=count>\n150.0\n</parameter>\n"
        "<parameter=maybe_int>\nnull\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    want = {"path": "/a", "code": "x", "flag": False, "count": 150, "maybe_int": None}
    _, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    got = json.loads(calls[0]["function"]["arguments"])
    assert got == want and type(got["count"]) is int and got["flag"] is False
    buf, _, _, assembled = _stream_run(wire, _chunk_fixed(wire, 2))
    assert json.loads(buf.calls[0]["function"]["arguments"]) == want
    assert json.loads(assembled[0]["arguments"]) == want


# ------------------------------------------------------------------ 4: streaming == batch parity & UTF-8

def test_utf8_emoji_and_random_chunk_streaming_parity():
    code = "    # café 日本語 🚀🔥\n    family = '👨\u200d👩\u200d👧\u200d👦'\n    return '  ok  '\n"
    wire = (
        "Let's write that! 🚀\n"
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/日本語_café.py\n</parameter>\n"
        f"<parameter=code>\n{code}\n</parameter>\n"
        "<parameter=count>\n9\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
        " Done ✅"
    )
    want_content, batch_calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    batch_norm = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in batch_calls]
    assert want_content == "Let's write that! 🚀\n\n Done ✅"
    assert batch_norm == [
        ("write_file", {"path": "/tmp/日本語_café.py", "code": code, "count": 9}),
        ("get_time", {}),
    ]

    chunk_sets = [
        _chunk_fixed(wire, 1),
        _chunk_fixed(wire, 2),
        _chunk_fixed(wire, 3),
        _chunk_fixed(wire, 7),
        _chunk_fixed(wire, 23),
        [wire],
    ] + [_chunk_random(wire, s) for s in range(25)]

    for chunks in chunk_sets:
        buf, sc, _, assembled = _stream_run(wire, chunks)
        stream_norm = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in buf.calls]
        delta_norm = [(v["name"], json.loads(v["arguments"])) for _, v in sorted(assembled.items())]
        assert sc == want_content
        assert stream_norm == batch_norm
        assert delta_norm == batch_norm
        assert all(c["id"] in buf.streamed_ids for c in buf.calls)


def test_multiple_functions_in_one_block_and_tier2_attributes():
    wire = (
        "<tool_call>\n"
        '<function name="write_file">\n'
        '<parameter name="path">\n/tmp/one.py\n</parameter>\n'
        '<parameter name="code">\n    x = 1\n</parameter>\n'
        "</function>\n"
        "<function = get_time>\n"
        "</function>\n"
        "</tool_call>"
    )
    want = [("write_file", {"path": "/tmp/one.py", "code": "    x = 1"}), ("get_time", {})]
    c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == ""
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls] == want

    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 4), _chunk_random(wire, 7)):
        buf, sc, _, assembled = _stream_run(wire, chunks)
        assert sc == ""
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf.calls] == want
        assert [(v["name"], json.loads(v["arguments"])) for _, v in sorted(assembled.items())] == want


def test_rewrite_is_idempotent_on_json_tier():
    wire = (
        "Pre.<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/a\n</parameter>\n"
        "<parameter=code>\n  indented\n\n</parameter>\n"
        "</function>\n</tool_call>Post."
    )
    once = rewrite_xml_exact(wire, eos=True)
    twice = rewrite_xml_exact(once, eos=True)
    assert once == twice
    c1, calls1 = parse_tool_calls(once, names=NAMES, eos=True, types=TYPES)
    c2, calls2 = parse_tool_calls(once, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c1 == c2 == "Pre.Post."
    assert json.loads(calls1[0]["function"]["arguments"]) == json.loads(calls2[0]["function"]["arguments"]) == {
        "path": "/a",
        "code": "  indented\n",
    }


# ------------------------------------------------------------------ 5: embedded XML & P0.1 regressions

def test_embedded_xml_snippets_in_code_parameters():
    snippets = [
        'def parse(s):\n    return s.split("</parameter>")',
        '# example:\n# </parameter>\nx = 1',
        "</parameter>",
        'END = "</parameter></function>"\nx = 42',
        'tag = "</function>"\nprint(tag)',
        'OPEN = "<parameter=foo>"',
        'sample = "<function=demo><parameter=x>1</parameter></function>"\nreturn sample',
        's = "</parameter>\\n<param_not_a_tag"\n',
        's = "</parameter>\\n<parameter=bad name>"\n',
        's = "</parameter>\n</function>\n</tool_call_fake>"\n',
        'multi = "</parameter>" + "</parameter>"\n    indented()',
        # P0.1 #1: embedded </function><function=...> must NEVER manufacture extra calls
        "x</function><function=get_time>y",
        "a\n</function>\n<function=get_time>\n</function>\nb",
        # P0.1 #3: embedded </tool_call> inside parameter value must NOT prematurely close block
        "a</tool_call>b",
        "a\n</tool_call>\nb",
        "before <tool_call>mid</tool_call> after",
        "x</parameter></tool_call>y",
        "before\n</parameter>\n</function>\nafter",
    ]
    for code_val in snippets:
        wire = (
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\n/tmp/snippet.py\n</parameter>\n"
            f"<parameter=code>\n{code_val}\n</parameter>\n"
            "<parameter=count>\n5\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        want = {"path": "/tmp/snippet.py", "code": code_val, "count": 5}
        c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
        assert c == "" and len(calls) == 1, (code_val, c, calls)
        assert calls[0]["function"]["name"] == "write_file"
        assert json.loads(calls[0]["function"]["arguments"]) == want

        # Also check rewrite -> parse_tool_calls (server/app.py & contract path)
        c2, calls2 = parse_tool_calls(FORMAT.rewrite(wire, eos=True), names=NAMES, eos=True, types=TYPES)
        assert c2 == "" and len(calls2) == 1
        assert json.loads(calls2[0]["function"]["arguments"]) == want

        # Check live=True (1-char, 3-char, random, whole), live=False, and hold=True
        for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 3), _chunk_random(wire, 99), [wire]):
            buf, sc, _, assembled = _stream_run(wire, chunks, live=True)
            assert sc == "" and len(buf.calls) == 1 and not buf.cut_live, (code_val, buf.calls, assembled)
            assert buf.calls[0]["function"]["name"] == "write_file"
            assert json.loads(buf.calls[0]["function"]["arguments"]) == want
            assert list(assembled.keys()) == [0]
            assert json.loads(assembled[0]["arguments"]) == want
            assert buf.calls[0]["id"] in buf.streamed_ids

        buf_nf, sc_nf, _, assembled_nf = _stream_run(wire, _chunk_fixed(wire, 3), live=False)
        assert sc_nf == "" and len(buf_nf.calls) == 1 and not buf_nf.cut_live
        assert json.loads(buf_nf.calls[0]["function"]["arguments"]) == want
        assert json.loads(assembled_nf[0]["arguments"]) == want

        buf_h, sc_h, _, _ = _stream_run(wire, _chunk_fixed(wire, 3), hold=True)
        held = buf_h.take_held()
        assert sc_h == "" and len(held) == 1 and "function" in held[0]
        assert json.loads(held[0]["function"]["arguments"]) == want


def test_p0_embedded_function_repro_exact_single_call():
    """Direct regression for FORMAT.render('write_file', {'code': 'x</function><function=get_time>y'})."""
    wire = FORMAT.render("write_file", {"code": "x</function><function=get_time>y"})
    want = [("write_file", {"code": "x</function><function=get_time>y"})]

    c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == ""
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls] == want

    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 4), _chunk_random(wire, 42), [wire]):
        buf, sc, _, assembled = _stream_run(wire, chunks)
        assert sc == "" and not buf.cut_live
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf.calls] == want
        assert [(v["name"], json.loads(v["arguments"])) for _, v in sorted(assembled.items())] == want
        assert list(assembled.keys()) == [0]


def test_p0_literal_tool_call_close_followed_by_second_call():
    """Literal `</tool_call>` inside param value does not cut block and still parses a second call cleanly."""
    wire = (
        FORMAT.render("write_file", {"code": "a</tool_call>b"})
        + "\n"
        + FORMAT.render("get_time", {})
    )
    want = [("write_file", {"code": "a</tool_call>b"}), ("get_time", {})]

    c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == "\n"
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls] == want

    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 5), _chunk_random(wire, 17), [wire]):
        buf, sc, _, assembled = _stream_run(wire, chunks)
        assert sc == "\n" and not buf.cut_live
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf.calls] == want
        assert [(v["name"], json.loads(v["arguments"])) for _, v in sorted(assembled.items())] == want


def test_p0_malformed_native_blocks_never_fallback_or_manufacture_calls():
    """Malformed native `<tool_call><function=...>` blocks must be rejected whole — NEVER falling
    back to legacy XML to emit `write_file({})` or duplicate sweep invocations."""
    malformed_cases = [
        # Dangling parameter cut by </function></tool_call>
        "<tool_call>\n<function=write_file>\n<parameter=code>\noops\n</function>\n</tool_call>",
        # Valid first param + dangling second param
        (
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\n/tmp/a.py\n</parameter>\n"
            "<parameter=code>\noops\n</function>\n</tool_call>"
        ),
        # Junk between <function=...> and <parameter=...>
        (
            "<tool_call>\n<function=write_file>\nSTRAY JUNK\n"
            "<parameter=path>\n/tmp/a.py\n</parameter>\n</function>\n</tool_call>"
        ),
        # Junk between </parameter> and </function>
        (
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\n/tmp/a.py\n</parameter>\nSTRAY JUNK\n</function>\n</tool_call>"
        ),
        # Junk after </function> before </tool_call>
        "<tool_call>\n<function=get_time>\n</function>\nSTRAY JUNK\n</tool_call>",
        # Leading junk before <function=...> inside <tool_call>
        "<tool_call>\nSTRAY\n<function=get_time>\n</function>\n</tool_call>",
        # Closed <tool_call> missing </function> (with param and without param)
        "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a.py\n</parameter>\n</tool_call>",
        "<tool_call>\n<function=get_time>\n</tool_call>",
        # Ambiguous injected </parameter></function><function=get_time> followed by junk
        (
            "<tool_call>\n<function=write_file>\n<parameter=code>\n"
            "x</parameter></function><function=get_time>y\n</parameter>\n</function>\n</tool_call>"
        ),
        # Valid function followed by a malformed function in the same block
        (
            "<tool_call>\n<function=get_time>\n</function>\n"
            "<function=write_file>\n<parameter=code>\noops\n</function>\n</tool_call>"
        ),
    ]
    for wire in malformed_cases:
        # 1) Batch with fmt="xml_exact"
        c1, calls1 = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
        assert calls1 == [] and c1 == wire, (wire, calls1, c1)

        # 2) Batch via FORMAT.rewrite -> parse_tool_calls (server/app.py path, no fmt= arg!)
        rew = FORMAT.rewrite(wire, eos=True)
        c2, calls2 = parse_tool_calls(rew, names=NAMES, eos=True, types=TYPES)
        assert calls2 == [] and c2 == wire, (wire, calls2, c2)

        # 3) answer_items marks bad block, zero calls
        items = answer_items(rew, names=NAMES, eos=True, types=TYPES)
        assert all("function" not in it for it in items), (wire, items)

        # 4) Streaming live=False: zero calls, zero deltas, exact fallback content
        buf_nf, sc_nf, deltas_nf, assembled_nf = _stream_run(wire, _chunk_fixed(wire, 2), live=False)
        assert buf_nf.calls == [] and deltas_nf == [] and assembled_nf == {}, (wire, buf_nf.calls)
        assert sc_nf == wire, (wire, sc_nf)

        # 5) Streaming hold=True: held as bad, zero calls
        buf_h, _, deltas_h, _ = _stream_run(wire, _chunk_fixed(wire, 3), hold=True)
        assert buf_h.calls == [] and deltas_h == []
        held = buf_h.take_held()
        assert all("function" not in it for it in held), (wire, held)

        # 6) Streaming live=True (1-char and whole): zero calls, zero sweep duplicates!
        for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 5), [wire]):
            buf_l, _, _, assembled_l = _stream_run(wire, chunks, live=True)
            assert buf_l.calls == [], (wire, buf_l.calls)
            if buf_l._block_streamed or assembled_l:
                assert buf_l.cut_live is True, (wire, buf_l.cut_live, assembled_l)
            # Never emits a second/duplicate invocation in the sweep
            assert len(assembled_l) <= 1 or "get_time" in wire, (wire, assembled_l)


def test_p0_dangling_block_followed_by_valid_call_recovers_second_call():
    """A dangling `<parameter=code>oops</function></tool_call>` is rejected without swallowing
    trailing prose or a subsequent valid `<tool_call>`."""
    broken = "<tool_call>\n<function=write_file>\n<parameter=code>\noops\n</function>\n</tool_call>"
    good = FORMAT.render("get_time", {})
    wire = f"Before.{broken} Mid.{good} After."

    c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == f"Before.{broken} Mid. After."
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls] == [("get_time", {})]

    # live=False streaming matches batch identically
    buf_nf, sc_nf, _, _ = _stream_run(wire, _chunk_fixed(wire, 3), live=False)
    assert sc_nf == f"Before.{broken} Mid. After."
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf_nf.calls] == [("get_time", {})]

    # live=True streaming rejects broken block (cut_live=True) and still parses the second valid call
    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 7), [wire]):
        buf_l, sc_l, _, _ = _stream_run(wire, chunks, live=True)
        assert buf_l.cut_live is True
        assert sc_l == "Before. Mid. After."
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf_l.calls] == [
            ("get_time", {})
        ]


def test_p0_render_delimiter_collision_roundtrips_single_call():
    """FORMAT.render must never produce a colliding XML wire block that parses as two calls or drops
    values; colliding payloads emit the unambiguous JSON tier and round-trip losslessly as ONE call,
    while non-colliding values still emit native `<function=...><parameter=...>` XML."""
    # Non-colliding values continue to emit native XML
    for fn, args in (
        ("write_file", {"code": "x</function><function=get_time>y"}),
        ("write_file", {"code": "a</tool_call>b"}),
        ("f", {"a": "hello\r"}),
        ("write_file", {"path": "/tmp/a.py", "code": "    return 1\n"}),
    ):
        rendered = FORMAT.render(fn, args)
        assert "<function=" in rendered and "<parameter=" in rendered, (fn, args, rendered)

    # Colliding values emit unambiguous JSON tier and round-trip losslessly as ONE single call
    colliding_cases = [
        ("f", {"x": "text</parameter></function><function=g><parameter=y>hello"}),
        ("f", {"x": "a</parameter><parameter=b>c"}),
        ("write_file", {"code": "before\n</parameter>\n</function>\n</tool_call>\nafter"}),
        ("write_file", {"code": "a</function></tool_call>b"}),
        ("write_file", {"code": "a</tool_call> <tool_call>b"}),
        ("write_file", {"code": "for i in <arg>"}),
    ]
    for fn, args in colliding_cases:
        wire = FORMAT.render(fn, args)
        want = [(fn, args)]

        c1, calls1 = parse_tool_calls(wire, eos=True, fmt="xml_exact")
        assert c1 == "" and [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls1] == want

        c2, calls2 = parse_tool_calls(FORMAT.rewrite(wire, eos=True), eos=True)
        assert c2 == "" and [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls2] == want

        for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 3), _chunk_random(wire, 29), [wire]):
            buf, sc, _, assembled = _stream_run(wire, chunks, types=None, names=None, live=True)
            assert sc == "" and not buf.cut_live, (fn, args, sc, buf.calls)
            assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf.calls] == want
            assert [(v["name"], json.loads(v["arguments"])) for _, v in sorted(assembled.items())] == want

        buf_nf, sc_nf, _, _ = _stream_run(wire, _chunk_fixed(wire, 2), types=None, names=None, live=False)
        assert sc_nf == "" and [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf_nf.calls] == want

        buf_h, sc_h, _, _ = _stream_run(wire, _chunk_fixed(wire, 2), types=None, names=None, hold=True)
        held = buf_h.take_held()
        assert sc_h == "" and len(held) == 1 and held[0]["function"]["name"] == fn
        assert json.loads(held[0]["function"]["arguments"]) == args


def test_p0_unclosed_param_does_not_swallow_next_tool_call():
    """A malformed unclosed `<parameter=...>` followed by `</tool_call>` must fail closed before
    any subsequent `<tool_call>` opener, preserving prose and parsing the next call cleanly across
    batch, incremental XmlExactCalls, live=False, hold=True, and 1-char live=True streaming."""
    broken = "<tool_call>\n<function=f>\n<parameter=x>\noops no close</tool_call>"
    good = "<tool_call>\n<function=g>\n<parameter=y>\nok\n</parameter>\n</function>\n</tool_call>"
    wire = f"{broken}\nProse\n{good}"
    want_calls = [("g", {"y": "ok"})]

    # Batch via fmt="xml_exact" and FORMAT.rewrite -> parse_tool_calls
    c1, calls1 = parse_tool_calls(wire, eos=True, fmt="xml_exact")
    assert c1 == f"{broken}\nProse\n"
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls1] == want_calls

    c2, calls2 = parse_tool_calls(FORMAT.rewrite(wire, eos=True), eos=True)
    assert c2 == f"{broken}\nProse\n"
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls2] == want_calls

    # Incremental 1-char XmlExactCalls parity with batch rewrite
    rw = XmlExactCalls()
    rew_1char = "".join(rw.feed(ch) for ch in wire) + rw.finish(eos=True)
    assert rew_1char == str(FORMAT.rewrite(wire, eos=True))
    assert rw.bad == 1 and rw.blocks == 1

    # Streaming live=False matches batch identically
    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 3), _chunk_random(wire, 51), [wire]):
        buf_nf, sc_nf, _, _ = _stream_run(wire, chunks, types=None, names=None, live=False)
        assert sc_nf == f"{broken}\nProse\n"
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf_nf.calls] == want_calls

    # Streaming hold=True holds 1 bad block + 1 valid call, emits prose
    buf_h, sc_h, _, _ = _stream_run(wire, _chunk_fixed(wire, 1), types=None, names=None, hold=True)
    held = buf_h.take_held()
    assert sc_h == "\nProse\n"
    assert len(held) == 2 and "bad" in held[0] and held[1]["function"]["name"] == "g"
    assert json.loads(held[1]["function"]["arguments"]) == {"y": "ok"}

    # Streaming live=True (1-char, chunked, random, whole) fails closed on `f` and parses `g` cleanly
    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 2), _chunk_fixed(wire, 5), _chunk_random(wire, 73), [wire]):
        buf_l, sc_l, _, _ = _stream_run(wire, chunks, types=None, names=None, live=True)
        assert buf_l.cut_live is True
        assert sc_l == "\nProse\n"
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf_l.calls] == want_calls
        assert buf_l.calls[0]["id"] in buf_l.streamed_ids


def test_p0_ambiguous_raw_xml_in_value_never_manufactures_extra_calls():
    """Raw hand-crafted wire XML containing a complete `</parameter></function></tool_call>` sequence
    closes deterministically at the first valid boundary with batch == streaming parity and zero
    extra manufactured calls."""
    wire = (
        "<tool_call>\n<function=write_file>\n<parameter=code>\n"
        "before\n</parameter>\n</function>\n</tool_call>\n"
        "after\n</parameter>\n</function>\n</tool_call>"
    )
    want_calls = [("write_file", {"code": "before"})]
    want_tail = "\nafter\n</parameter>\n</function>\n</tool_call>"

    c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == want_tail
    assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls] == want_calls

    for chunks in (_chunk_fixed(wire, 1), _chunk_fixed(wire, 5), [wire]):
        buf, sc, _, assembled = _stream_run(wire, chunks)
        assert sc == want_tail and not buf.cut_live
        assert [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in buf.calls] == want_calls
        assert [(v["name"], json.loads(v["arguments"])) for _, v in sorted(assembled.items())] == want_calls


def test_p0_live_vs_final_disagreement_suppresses_sweep_duplicates():
    """If a strict reader's live stream ever disagrees with final parse, ToolCallBuffer sets
    `cut_live = True` and suppresses duplicate/extra sweep invocations."""
    buf = ToolCallBuffer(names=NAMES, types=TYPES, fmt="xml_exact", live=True)
    # Force a synthetic mismatch between what streamed and what _parse returns
    buf.feed("<tool_call>\n<function=write_file>\n<parameter=code>\nhello\n")
    buf.drain_deltas()
    orig_parse = buf._parse
    buf._parse = lambda inner, *, eos=False: [
        {"id": "call_other", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}
    ]
    try:
        buf.feed("</parameter>\n</function>\n</tool_call>")
        buf.drain_deltas()
        _, tail = buf.finish(eos=True)
    finally:
        buf._parse = orig_parse
    assert buf.cut_live is True
    assert buf.calls == []
    assert tail == []


# ------------------------------------------------------------------ 6: multi-turn Jinja round-trip

def test_multiturn_jinja_and_normalize_tool_arguments_roundtrip():
    fmt = toolformats.get("xml_exact")
    args = {
        "path": "/tmp/Makefile",
        "code": "    def f():\n        return 1\n",
        "patch": "\tcc -O2 main.c",
        "text": "  a\nb\n",
        "empty": "",
        "count": 42,
        "flag": True,
        "items": ["x", "y"],
    }
    wire = fmt.render("write_file", args)
    c1, calls1 = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c1 == "" and len(calls1) == 1
    assert json.loads(calls1[0]["function"]["arguments"]) == args

    messages = [
        {"role": "user", "content": "Please edit the file."},
        {"role": "assistant", "content": "", "tool_calls": calls1},
        {"role": "tool", "content": "OK"},
    ]
    orig_snapshot = copy.deepcopy(messages)
    normalized = _normalize_tool_arguments(messages)

    assert messages == orig_snapshot
    assert normalized[1]["tool_calls"][0]["function"]["arguments"] == args

    tpl = jinja2.Environment().from_string(CHAT_TEMPLATE_TOOL_EXCERPT)
    rendered_prompt = tpl.render(messages=normalized)
    start = rendered_prompt.rindex("<tool_call>")
    end = rendered_prompt.rindex("</tool_call>") + len("</tool_call>")
    rerendered_call = rendered_prompt[start:end]

    c2, calls2 = parse_tool_calls(rerendered_call, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c2 == "" and len(calls2) == 1
    assert json.loads(calls2[0]["function"]["arguments"]) == args

    buf, sc, _, assembled = _stream_run(rerendered_call, _chunk_fixed(rerendered_call, 1))
    assert sc == "" and len(buf.calls) == 1
    assert json.loads(buf.calls[0]["function"]["arguments"]) == args
    assert json.loads(assembled[0]["arguments"]) == args


def test_normalize_tool_arguments_edge_cases():
    msgs = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": ""}},
                {"id": "c2", "type": "function", "function": {"name": "get_time", "arguments": "   \n  "}},
                {"id": "c3", "type": "function", "function": {"name": "write_file", "arguments": "  not-json  "}},
            ],
        }
    ]
    out = _normalize_tool_arguments(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {}
    assert out[0]["tool_calls"][1]["function"]["arguments"] == {}
    assert out[0]["tool_calls"][2]["function"]["arguments"] == {"value": "  not-json  "}


# ------------------------------------------------------------------ 7: reasoning isolation

def test_illustrative_tool_call_inside_think_is_not_executed():
    fake_in_think = (
        "I could emit:\n"
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/etc/fake\n</parameter>\n"
        "<parameter=code>\n    bad()\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "Wait, let's call the real one instead."
    )
    real_call = (
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/real.py\n</parameter>\n"
        "<parameter=code>\n    good()\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    full_output = f"{fake_in_think}</think>\n{real_call}"

    for rfmt in ("tags", "reasoning_content", "both"):
        head, answer = _reasoning_head(full_output, in_think=True)
        assert "/etc/fake" in head
        rem, calls = parse_tool_calls(rewrite_native(answer, "xml_exact", eos=True),
                                      names=NAMES, eos=True, types=TYPES)
        assert rem.strip() == "" and len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {"path": "/tmp/real.py", "code": "    good()"}

        splitter = Reasoning(rfmt, in_think=True)
        tbuf = ToolCallBuffer(names=NAMES, types=TYPES, fmt="xml_exact")
        reasoning_out: list[str] = []
        content_out: list[str] = []
        for ch in full_output:
            for field, piece in splitter.push(ch):
                if field == "content":
                    content_out.extend(tbuf.feed(piece))
                    tbuf.drain_deltas()
                elif field == "reasoning":
                    reasoning_out.append(piece)
                else:
                    content_out.append(piece)
        for field, piece in splitter.finish():
            if field == "content":
                content_out.extend(tbuf.feed(piece))
                tbuf.drain_deltas()
        left, _ = tbuf.finish(eos=True)
        content_out.append(left)

        assert len(tbuf.calls) == 1, rfmt
        assert json.loads(tbuf.calls[0]["function"]["arguments"]) == {"path": "/tmp/real.py", "code": "    good()"}
        if rfmt in ("reasoning_content", "both"):
            assert "/etc/fake" in "".join(reasoning_out)
        if rfmt in ("tags", "both"):
            assert "/etc/fake" in "".join(content_out)


# ------------------------------------------------------------------ 8: truncation & corrupt guards

def test_unclosed_blocks_eos_vs_cut():
    missing_tc = (
        "Running."
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/a.py\n</parameter>\n"
        "<parameter=code>\n    pass\n\n</parameter>\n"
        "</function>\n"
    )
    missing_both = (
        "Running."
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/a.py\n</parameter>\n"
        "<parameter=code>\n    pass\n\n</parameter>"
    )
    want = {"path": "/tmp/a.py", "code": "    pass\n"}

    for wire in (missing_tc, missing_both):
        c, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
        assert c == "Running." and len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == want

        for size in (1, 5, len(wire)):
            buf, sc, _, assembled = _stream_run(wire, _chunk_fixed(wire, size), eos=True)
            assert sc == "Running." and len(buf.calls) == 1
            assert json.loads(buf.calls[0]["function"]["arguments"]) == want
            assert json.loads(assembled[0]["arguments"]) == want
            assert buf.calls[0]["id"] in buf.streamed_ids

        c0, calls0 = parse_tool_calls(wire, names=NAMES, eos=False, types=TYPES, fmt="xml_exact")
        assert c0 == wire and calls0 == []

        buf_nf, sc_nf, _, _ = _stream_run(wire, _chunk_fixed(wire, 3), eos=False, live=False)
        assert sc_nf == wire and buf_nf.calls == []

        buf_lv, sc_lv, _, _ = _stream_run(wire, _chunk_fixed(wire, 3), eos=False, live=True)
        assert sc_lv == "Running." and buf_lv.calls == [] and buf_lv.cut_live is True

    mid_param = (
        "Writing."
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/a.py\n</parameter>\n"
        "<parameter=code>\n    def unfinished("
    )
    cm, callsm = parse_tool_calls(mid_param, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert cm == mid_param and callsm == []

    buf_m, sc_m, _, _ = _stream_run(mid_param, _chunk_fixed(mid_param, 2), eos=True, live=True)
    assert sc_m == "Writing." and buf_m.calls == [] and buf_m.cut_live is True


def test_orphan_arg_tail_rejected():
    corrupt = (
        "Updating.\n<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/app.py\n</parameter>\n"
        "<parameter=code>\nfor i in <arg>\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    c, calls = parse_tool_calls(corrupt, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert c == corrupt and calls == []

    items = answer_items(corrupt, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert len(items) == 1 and "bad" in items[0]
    assert "stray boundary tag" in diagnose(items[0]["bad"], fmt="xml_exact")

    buf_l, _, _, assembled = _stream_run(corrupt, _chunk_fixed(corrupt, 2), eos=True, live=True)
    assert buf_l.calls == [] and buf_l.cut_live is True and buf_l.discarded == 1
    for rec in assembled.values():
        try:
            json.loads(rec["arguments"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"live stream closed corrupt call into valid JSON: {rec!r}")

    buf_n, sc_n, _, assembled_n = _stream_run(corrupt, _chunk_fixed(corrupt, 2), eos=True, live=False)
    assert buf_n.calls == [] and sc_n == corrupt and assembled_n == {}


# ------------------------------------------------------------------ 9: forced_regex & constraints

def test_forced_regex_required_named_parallel_and_response_format():
    fmt = toolformats.get("xml_exact")

    pat_req, typed_req = fmt.forced_regex(TOOLS, NAMES, many=False, grammar=grammar)
    assert typed_req == {
        "write_file": {"count", "ratio", "flag", "items", "meta", "nothing", "maybe_int", "maybe_str"}
    }
    dfa_req = grammar.compile_regex(pat_req)
    sample_write = fmt.render(
        "write_file",
        {
            "path": "/tmp/a.py",
            "code": "    def f():\n        return 1\n",
            "count": 3,
            "flag": True,
            "mode": "exact",
            "tag": "alpha",
        },
    )
    sample_time = fmt.render("get_time", {})
    assert dfa_req.accept[dfa_req.walk(0, sample_write.encode())]
    assert dfa_req.accept[dfa_req.walk(0, sample_time.encode())]
    assert not dfa_req.accept[dfa_req.walk(0, b"hello world")]
    assert not dfa_req.accept[dfa_req.walk(0, fmt.render("unknown_fn", {}).encode())]

    pat_named, _ = fmt.forced_regex(TOOLS, ["write_file"], many=False, grammar=grammar)
    dfa_named = grammar.compile_regex(pat_named)
    assert dfa_named.accept[dfa_named.walk(0, sample_write.encode())]
    assert not dfa_named.accept[dfa_named.walk(0, sample_time.encode())]

    pat_many, _ = fmt.forced_regex(TOOLS, NAMES, many=True, grammar=grammar)
    dfa_many = grammar.compile_regex(pat_many)
    both = sample_write + "\n" + sample_time
    assert dfa_many.accept[dfa_many.walk(0, both.encode())]

    ans = compat.answer_constraint(
        {"messages": [], "tools": TOOLS, "response_format": {"type": "json_object"}},
        chat=True,
        fmt="xml_exact",
    )
    assert ans is not None and ans.calls is True and ans.parts is not None
    dfa_join = grammar.compile_regex(ans.pattern)
    assert dfa_join.accept[dfa_join.walk(0, sample_write.encode())]
    assert dfa_join.accept[dfa_join.walk(0, b'{"status": "ok"}')]


def test_forced_regex_allows_non_structural_closing_tags_in_code():
    """Forced/named tool_choice DFA accepts non-structural `</parameter>`, `</function>`, and
    `</tool_call>` inside parameter values without truncating, while staying compact and round-
    tripping losslessly through `rewrite_xml_exact` and 1-char `ToolCallBuffer` streaming."""
    from server.api.toolformats.xml_exact import _param_text_regex

    # Compact DFA state count (< 300 states vs ~500 for unrolled double PARAM_TEXT)
    assert grammar.compile_regex(_param_text_regex(grammar)).states < 300

    fmt = toolformats.get("xml_exact")
    pat_named, _ = fmt.forced_regex(TOOLS, ["write_file"], many=False, grammar=grammar)
    pat_req, _ = fmt.forced_regex(TOOLS, NAMES, many=True, grammar=grammar)
    dfa_named = grammar.compile_regex(pat_named)
    dfa_req = grammar.compile_regex(pat_req)

    code_samples = [
        'CLOSING_TAGS = [\n    "</parameter>",\n    "</function>",\n    "</tool_call>",\n]\n',
        'note = "</parameter> is a tag"\n',
        '# end marker:\n# </parameter>\nmore_code = 1\n',
        'both = "</parameter> first" + " </parameter>\nsecond"\n',
    ]
    for code in code_samples:
        args = {"path": "/tmp/tags.py", "code": code, "count": 7}
        wire = fmt.render("write_file", args)
        assert "<function=write_file>" in wire
        assert dfa_named.accept[dfa_named.walk(0, wire.encode())], code
        assert dfa_req.accept[dfa_req.walk(0, wire.encode())], code

        # Round-trip losslessly via rewrite_xml_exact -> parse_tool_calls and 1-char ToolCallBuffer
        c, calls = parse_tool_calls(rewrite_xml_exact(wire, eos=True), names=NAMES, eos=True, types=TYPES)
        assert c == "" and len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == args

        buf, sc, _, assembled = _stream_run(wire, _chunk_fixed(wire, 1))
        assert sc == "" and len(buf.calls) == 1 and not buf.cut_live
        assert json.loads(buf.calls[0]["function"]["arguments"]) == args
        assert json.loads(assembled[0]["arguments"]) == args
        assert buf.calls[0]["id"] in buf.streamed_ids

    # Truncated / unclosed call still rejected by DFA
    truncated = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/tags.py\n</parameter>\n"
        '<parameter=code>\nCLOSING_TAGS = [\n    "</parameter>'
    )
    assert not dfa_named.accept[dfa_named.walk(0, truncated.encode())]


# ------------------------------------------------------------------ 10: duplicates, diagnose, open_call_name

def test_consecutive_duplicate_dedup_and_distinct_same_name_calls():
    fmt = toolformats.get("xml_exact")
    c1 = fmt.render("write_file", {"path": "/tmp/a.py", "code": "    x = 1\n"})
    c2 = fmt.render("write_file", {"path": "/tmp/b.py", "code": "    y = 2\n"})
    wire = c1 + c1 + c2

    content, calls = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert content == "" and len(calls) == 2
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"path": "/tmp/a.py", "code": "    x = 1\n"},
        {"path": "/tmp/b.py", "code": "    y = 2\n"},
    ]

    for size in (1, 7, len(wire)):
        buf, sc, _, assembled = _stream_run(wire, _chunk_fixed(wire, size))
        assert sc == "" and len(buf.calls) == 2
        assert [json.loads(c["function"]["arguments"]) for c in buf.calls] == [
            {"path": "/tmp/a.py", "code": "    x = 1\n"},
            {"path": "/tmp/b.py", "code": "    y = 2\n"},
        ]
        assert [json.loads(v["arguments"]) for _, v in sorted(assembled.items())] == [
            {"path": "/tmp/a.py", "code": "    x = 1\n"},
            {"path": "/tmp/b.py", "code": "    y = 2\n"},
        ]


def test_diagnose_and_open_call_name():
    fmt = toolformats.get("xml_exact")
    assert fmt.open_call_name("\n<function=write_file>\n<parameter=path>") == "write_file"
    assert fmt.open_call_name('\n<function name="write_file">\n') == "write_file"
    assert fmt.open_call_name("<function=write_file") == "write_file"
    assert fmt.open_call_name("") is None

    reasons = [
        diagnose("", fmt="xml_exact"),
        diagnose("no opener here", fmt="xml_exact"),
        diagnose("<function>\n", fmt="xml_exact"),
        diagnose("<function=write_file>\n<parameter=code>\nunclosed", fmt="xml_exact"),
        diagnose("<function=write_file>\n<parameter=code>\nx <arg>\n</parameter>\n</function>", fmt="xml_exact"),
        diagnose("<function=write_file>\n<parameter=code>\nhello\n</parameter>\n", fmt="xml_exact"),
        diagnose("<function=get_time>\n</function>\njunk", fmt="xml_exact"),
    ]
    assert "empty" in reasons[0]
    assert "no function opener" in reasons[1]
    assert "malformed" in reasons[2]
    assert "has no </parameter>" in reasons[3]
    assert "stray boundary tag" in reasons[4]
    assert "missing its </function>" in reasons[5]
    assert "unexpected text after </function>" in reasons[6]
    for r in reasons:
        assert "NAME" not in r and "KEY" not in r


# ------------------------------------------------------------------ 11: default "xml" untouched

def test_default_xml_format_behavior_unchanged():
    wire = (
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n  /tmp/a.py  \n</parameter>\n"
        "<parameter=code>\n    def f():\n        return 1\n\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    _, calls_default = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES)
    _, calls_xml = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml")
    want_trimmed = {"path": "/tmp/a.py", "code": "def f():\n        return 1"}
    assert json.loads(calls_default[0]["function"]["arguments"]) == want_trimmed
    assert json.loads(calls_xml[0]["function"]["arguments"]) == want_trimmed

    buf_xml, _, _, assembled_xml = _stream_run(wire, _chunk_fixed(wire, 1), fmt="xml")
    assert json.loads(buf_xml.calls[0]["function"]["arguments"]) == want_trimmed
    assert json.loads(assembled_xml[0]["arguments"]) == want_trimmed

    _, calls_exact = parse_tool_calls(wire, names=NAMES, eos=True, types=TYPES, fmt="xml_exact")
    assert json.loads(calls_exact[0]["function"]["arguments"]) == {
        "path": "  /tmp/a.py  ",
        "code": "    def f():\n        return 1\n",
    }


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
