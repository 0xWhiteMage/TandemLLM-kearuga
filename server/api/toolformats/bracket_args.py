"""Model-neutral bracket-tagged JSON-args tool-call format (`bracket_args`).

Models in this format emit one or more calls as:

    [TOOL_CALLS]{fn}[ARGS]{json_object}
    [TOOL_CALLS]{fn}[CALL_ID]{id}[ARGS]{json_object}

Multiple calls appear back-to-back before end-of-turn (`</s>`), with no separate closing tag between calls.
Rewrites complete blocks into `server/api/toolcall.py`'s `<tool_call>[{"name": ..., "arguments": {...}}]</tool_call>`
JSON tier in both batch (`rewrite`) and streaming (`stream_rewriter`) paths, preserving malformed or incomplete blocks
as literal text.
"""

from __future__ import annotations

import json
import re

from server.api.toolcall import CLOSE, OPEN
from server.api.toolformats import ToolFormat, register

CALL_OPEN = "[TOOL_CALLS]"
CALL_ID_TAG = "[CALL_ID]"
ARGS_TAG = "[ARGS]"
MARKERS = (CALL_OPEN, CALL_ID_TAG, ARGS_TAG)


def _pending_prefix_len(buf: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


def _parse_header(hdr: str) -> str | None:
    """Extract function name from `{fn}` or `{fn}[CALL_ID]{id}`."""
    i = hdr.find(CALL_ID_TAG)
    name = (hdr[:i] if i >= 0 else hdr).strip()
    return name or None


def _bracket_args_block(name: str, body: str) -> str | None:
    raw = body.strip()
    if not name or not raw:
        return None
    try:
        args = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(args, dict):
        return None
    return OPEN + json.dumps([{"name": name, "arguments": args}], ensure_ascii=False) + CLOSE


class BracketArgsCalls:
    """Incremental rewriter for `[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}` sequences.

    Closes each call as soon as its top-level JSON object balances (`depth == 0` outside JSON strings),
    so literal `[TOOL_CALLS]` inside file-write arguments never splits a call, trailing text after a
    completed call never breaks `json.loads`, and completed calls stream out without waiting for EOS.
    Falls back to `[TOOL_CALLS]` / `finish()` delimiters if the body does not start with `{`.
    """

    def __init__(self):
        self._buf = ""
        self._state = "idle"      # "idle" | "header" | "body"
        self._name = ""
        self._scan = 0
        self._json_mode: str | None = None  # None (leading ws) | "obj" | "raw"
        self._depth = 0
        self._in_str = False
        self._esc = False
        self.blocks = 0
        self.bad = 0

    def _reset_body(self) -> None:
        self._name = ""
        self._scan = 0
        self._json_mode = None
        self._depth = 0
        self._in_str = False
        self._esc = False

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while True:
            if self._state == "idle":
                i = self._buf.find(CALL_OPEN)
                if i < 0:
                    k = len(self._buf) - _pending_prefix_len(self._buf, CALL_OPEN)
                    if k > 0:
                        out.append(self._buf[:k])
                        self._buf = self._buf[k:]
                    return "".join(out)
                if i > 0:
                    out.append(self._buf[:i])
                self._buf = self._buf[i + len(CALL_OPEN):]
                self._state = "header"
                continue

            if self._state == "header":
                idx = self._buf.find(ARGS_TAG)
                if idx < 0:
                    return "".join(out)
                name = _parse_header(self._buf[:idx])
                if not name:
                    out.append(CALL_OPEN + self._buf[:idx + len(ARGS_TAG)])
                    self._buf = self._buf[idx + len(ARGS_TAG):]
                    self._state = "idle"
                    self.bad += 1
                    continue
                self._reset_body()
                self._name = name
                self._buf = self._buf[idx + len(ARGS_TAG):]
                self._state = "body"
                continue

            # self._state == "body": track balanced top-level JSON object when body starts with `{`
            if self._json_mode is None:
                n = len(self._buf)
                while self._scan < n and self._buf[self._scan].isspace():
                    self._scan += 1
                if self._scan >= n:
                    return "".join(out)
                if self._buf[self._scan] == "{":
                    self._json_mode = "obj"
                    self._depth = 1
                    self._in_str = False
                    self._esc = False
                    self._scan += 1
                else:
                    self._json_mode = "raw"

            if self._json_mode == "obj":
                buf = self._buf
                n = len(buf)
                i = self._scan
                in_str = self._in_str
                esc = self._esc
                depth = self._depth
                closed_at = -1
                while i < n:
                    ch = buf[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                closed_at = i + 1
                                break
                    i += 1
                if closed_at < 0:
                    self._scan = i
                    self._in_str = in_str
                    self._esc = esc
                    self._depth = depth
                    return "".join(out)
                out.append(self._close(self._name, buf[:closed_at]))
                self._buf = buf[closed_at:]
                self._reset_body()
                self._state = "idle"
                continue

            # Raw fallback (body didn't start with `{`): close at next `[TOOL_CALLS]` or `finish()`
            nxt = self._buf.find(CALL_OPEN, self._scan)
            if nxt < 0:
                self._scan = max(0, len(self._buf) - (len(CALL_OPEN) - 1))
                return "".join(out)
            out.append(self._close(self._name, self._buf[:nxt]))
            self._buf = self._buf[nxt + len(CALL_OPEN):]
            self._reset_body()
            self._state = "header"

    def _close(self, name: str, body: str) -> str:
        got = _bracket_args_block(name, body)
        if got is None:
            self.bad += 1
            return CALL_OPEN + name + ARGS_TAG + body
        self.blocks += 1
        return got

    def open_len(self) -> int | None:
        if self._state == "body":
            return len(self._name) + len(ARGS_TAG) + len(self._buf)
        return None

    def open_text(self) -> str | None:
        if self._state == "body":
            return self._name + ARGS_TAG + self._buf
        return None

    def drop_open(self) -> bool:
        if self._state != "body":
            return False
        self._buf = ""
        self._reset_body()
        self._state = "idle"
        return True

    def cut(self) -> None:
        self._buf = ""
        self._reset_body()
        self._state = "idle"

    def finish(self, eos: bool = False) -> str:
        buf, state, name = self._buf, self._state, self._name
        self._buf = ""
        self._reset_body()
        self._state = "idle"
        if state == "idle":
            return buf
        if state == "header":
            return CALL_OPEN + buf
        if eos:
            return self._close(name, buf)
        got = _bracket_args_block(name, buf)
        if got is not None:
            self.blocks += 1
            return got
        self.bad += 1
        return CALL_OPEN + name + ARGS_TAG + buf


def rewrite_bracket_args(text: str, eos: bool = False) -> str:
    p = BracketArgsCalls()
    return p.feed(text) + p.finish(eos=eos)


class BracketArgsFormat(ToolFormat):
    name = "bracket_args"
    markers = MARKERS
    joins_documents = True

    def rewrite(self, text: str, eos: bool = False) -> str:
        return rewrite_bracket_args(text, eos=eos)

    def stream_rewriter(self):
        return BracketArgsCalls()

    def render(self, name: str, args: dict) -> str:
        payload = json.dumps(args, ensure_ascii=False)
        return f"{CALL_OPEN}{name}{ARGS_TAG}{payload}"

    def forced_render(self, name: str, args: dict) -> str:
        return self.render(name, args)

    def example(self, name: str, key: str | None = None) -> str:
        arg = f'{{"{key}": ...}}' if key else "{...}"
        return f"{CALL_OPEN}{name}{ARGS_TAG}{arg}"

    def open_call_name(self, open_text: str) -> str | None:
        if not open_text:
            return None
        m = re.match(r"\s*([^\s\[]+)", open_text)
        return m.group(1) if m else None

    def forced_regex(self, tools: list[dict], allowed: list[str], many: bool, grammar):
        ws = grammar._S
        by_name = {}
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                by_name[fn["name"]] = fn.get("parameters") or {}
        calls, typed = [], {}
        open_rx = grammar.literal(CALL_OPEN)
        args_rx_tag = grammar.literal(ARGS_TAG)
        for name in allowed:
            schema = by_name.get(name, {})
            props = schema.get("properties") if isinstance(schema, dict) else None
            if isinstance(props, dict):
                for k, ps in props.items():
                    if not isinstance(ps, dict):
                        continue
                    t = ps.get("type")
                    if "enum" in ps and all(isinstance(v, str) for v in ps["enum"]):
                        continue
                    if t == "string" or not (t or "enum" in ps or "anyOf" in ps or "oneOf" in ps or "const" in ps):
                        continue
                    typed.setdefault(name, set()).add(k)
            args_rx = grammar.schema_regex(schema) if isinstance(schema, dict) and props else r"\{[^}]*\}"
            calls.append(f"{open_rx}{grammar.literal(name)}{args_rx_tag}{args_rx}")
        one = "(?:" + "|".join(calls) + ")"
        return (f"{ws}(?:{one}{ws})+" if many else f"{ws}{one}{ws}"), typed


FORMAT = register(BracketArgsFormat())
