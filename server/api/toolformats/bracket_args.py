"""Model-neutral bracket-tagged JSON-args tool-call format (`bracket_args`).

Models in this format emit one or more calls as:

    [TOOL_CALLS]{fn}[ARGS]{json_object}
    [TOOL_CALLS]{fn}[CALL_ID]{id}[ARGS]{json_object}

Multiple calls appear back-to-back before end-of-turn (`</s>`), with no separate closing tag between calls.
Rewrites complete blocks into `server/api/toolcall.py`'s `<tool_call>[{"name": ..., "arguments": {...}}]</tool_call>`
JSON tier on the batch (`rewrite`) path, and streams `{fn}[ARGS]{json}` blocks live through `ToolCallBuffer` via
`BracketArgsStream` + `BracketArgsReader` so `max_tokens` cuts never dump raw `[TOOL_CALLS]` markup as content.
"""

from __future__ import annotations

import json
import re

from server.api import callrepair
from server.api.toolcall import CLOSE, OPEN, _call, _kinds_of, _typed, convert
from server.api.toolformats import BlockReader, ToolFormat, register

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


def _valid_header(hdr: str) -> str | None:
    if OPEN in hdr or CLOSE in hdr or CALL_OPEN in hdr or "\n" in hdr or "\r" in hdr:
        return None
    stripped = hdr.lstrip()
    if not stripped or stripped[0] in "<{[":
        return None
    return _parse_header(hdr)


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
    payload = (
        json.dumps([{"name": name, "arguments": args}], ensure_ascii=False)
        .replace(CLOSE, r"\u003c/tool_call>")
        .replace(OPEN, r"\u003ctool_call>")
    )
    return OPEN + payload + CLOSE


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
                    s = self._buf.lstrip()
                    if ("\n" in self._buf or "\r" in self._buf or OPEN in self._buf
                            or CLOSE in self._buf or CALL_OPEN in self._buf
                            or (s and s[0] in "<{[")):
                        out.append(CALL_OPEN)
                        self._state = "idle"
                        continue
                    return "".join(out)
                name = _valid_header(self._buf[:idx])
                if not name:
                    out.append(CALL_OPEN)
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


class BracketArgsStream:
    """Streaming framer for `[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}` into `ToolCallBuffer`.

    Once `[TOOL_CALLS]{fn}[ARGS]{` opens a JSON-object call, frames it immediately as
    `<tool_call>{fn}[ARGS]{...}</tool_call>` so `BracketArgsReader` can stream arguments live
    through `ToolCallBuffer` and `ToolCallBuffer.finish(eos=False)` handles `max_tokens` cuts
    via `_cut_live()` / `cut_block` without dumping raw `[TOOL_CALLS]` markup as assistant content.
    Malformed bodies that do not open with `{` stay outside `<tool_call>` as raw fallback text.
    """

    def __init__(self):
        self._buf = ""
        self._state = "idle"      # "idle" | "header" | "body_lead" | "body_obj" | "body_raw"
        self._raw_header = ""
        self._name = ""
        self._scan = 0
        self._depth = 0
        self._in_str = False
        self._esc = False
        self.blocks = 0
        self.bad = 0

    def _reset_body(self) -> None:
        self._raw_header = ""
        self._name = ""
        self._scan = 0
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
                    s = self._buf.lstrip()
                    if ("\n" in self._buf or "\r" in self._buf or OPEN in self._buf
                            or CLOSE in self._buf or CALL_OPEN in self._buf
                            or (s and s[0] in "<{[")):
                        out.append(CALL_OPEN)
                        self._state = "idle"
                        continue
                    return "".join(out)
                raw_hdr = self._buf[:idx]
                name = _valid_header(raw_hdr)
                if not name:
                    out.append(CALL_OPEN)
                    self._state = "idle"
                    self.bad += 1
                    continue
                self._reset_body()
                self._raw_header = raw_hdr
                self._name = name
                self._buf = self._buf[idx + len(ARGS_TAG):]
                self._state = "body_lead"
                continue

            if self._state == "body_lead":
                n = len(self._buf)
                while self._scan < n and self._buf[self._scan].isspace():
                    self._scan += 1
                if self._scan >= n:
                    return "".join(out)
                if self._buf[self._scan] == "{":
                    out.append(OPEN + self._raw_header + ARGS_TAG + self._buf[:self._scan + 1])
                    self._buf = self._buf[self._scan + 1:]
                    self._scan = 0
                    self._depth = 1
                    self._in_str = False
                    self._esc = False
                    self._state = "body_obj"
                    continue
                self._scan = 0
                self._state = "body_raw"
                continue

            if self._state == "body_obj":
                buf = self._buf
                n = len(buf)
                i = 0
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
                self._in_str = in_str
                self._esc = esc
                self._depth = depth
                if closed_at < 0:
                    if buf:
                        out.append(buf)
                        self._buf = ""
                    return "".join(out)
                out.append(buf[:closed_at] + CLOSE)
                self._buf = buf[closed_at:]
                self._reset_body()
                self._state = "idle"
                self.blocks += 1
                continue

            # Raw fallback (body did not start with `{`): close at next `[TOOL_CALLS]` or `finish()`
            nxt = self._buf.find(CALL_OPEN, self._scan)
            if nxt < 0:
                self._scan = max(0, len(self._buf) - (len(CALL_OPEN) - 1))
                return "".join(out)
            got = _bracket_args_block(self._name, self._buf[:nxt])
            if got is None:
                self.bad += 1
                out.append(CALL_OPEN + self._raw_header + ARGS_TAG + self._buf[:nxt])
            else:
                self.blocks += 1
                out.append(got)
            self._buf = self._buf[nxt + len(CALL_OPEN):]
            self._reset_body()
            self._state = "header"

    def open_len(self) -> int | None:
        if self._state in ("body_lead", "body_raw"):
            return len(self._name) + len(ARGS_TAG) + len(self._buf)
        return None

    def open_text(self) -> str | None:
        if self._state in ("body_lead", "body_raw"):
            return self._name + ARGS_TAG + self._buf
        return None

    def drop_open(self) -> bool:
        if self._state not in ("body_lead", "body_obj", "body_raw"):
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
        buf, state, raw_hdr, name = self._buf, self._state, self._raw_header, self._name
        self._buf = ""
        self._reset_body()
        self._state = "idle"
        if state == "idle":
            return buf
        if state == "header":
            return CALL_OPEN + buf
        if state == "body_lead":
            self.bad += 1
            return CALL_OPEN + raw_hdr + ARGS_TAG + buf
        if state == "body_obj":
            # `<tool_call>{name}[ARGS]{...` is already open inside ToolCallBuffer; let
            # ToolCallBuffer.finish(eos=eos) handle live cut / hold / raw fallback cleanly.
            return buf
        got = _bracket_args_block(name, buf)
        if got is not None:
            self.blocks += 1
            return got
        self.bad += 1
        return CALL_OPEN + raw_hdr + ARGS_TAG + buf


class BracketArgsReader(BlockReader):
    """Streaming `BlockReader` for `{name}[ARGS]{json}` blocks inside `ToolCallBuffer`.

    Streams JSON arguments incrementally as OpenAI `tool_calls` deltas (with depth-1 key
    renaming via `callrepair.rename_key` and optional quoted-scalar typed coercion) while
    tracking JSON string/brace depth in `find_close` so embedded `</tool_call>` strings never
    terminate a call early.
    """

    suppress_unstreamed_cut = True

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._header_done = False
        self._name: str | None = None
        self._obj_start = -1
        self._fc_scan = 0
        self._fc_depth = 0
        self._fc_in_str = False
        self._fc_esc = False
        self._fc_done = False
        self._jstate = "expect_first_key_or_end"
        self._jstack: list[str] = []
        self._jin_str = False
        self._jesc = False
        self._key_buf = ""
        self._key_esc = False
        self._val_buf = ""
        self._val_esc = False
        self._cur_kinds = None

    def takes(self, head: str) -> bool:
        return head[0] not in "<{["

    def owns_block(self, inner: str) -> bool:
        idx = inner.find(ARGS_TAG)
        if idx <= 0:
            return False
        return (
            _valid_header(inner[:idx]) is not None
            and inner[idx + len(ARGS_TAG):].lstrip().startswith("{")
        )

    def raw_block(self, inner: str, closed: bool) -> str:
        return CALL_OPEN + inner

    def find_close(self, buf) -> int:
        raw = buf._buf
        if self._obj_start < 0:
            n = len(raw)
            p = 0
            while p < n and raw[p].isspace():
                p += 1
            if p >= n:
                return -1
            if raw[p] in "<{[":
                return raw.find(CLOSE, buf._close_scan)
            c = raw.find(CLOSE, buf._close_scan)
            idx = raw.find(ARGS_TAG, p)
            if idx < 0:
                if c >= 0:
                    return c
                if "\n" in raw[p:] or "\r" in raw[p:] or OPEN in raw[p:]:
                    return raw.find(CLOSE, buf._close_scan)
                return -1
            if (c >= 0 and c < idx) or _valid_header(raw[p:idx]) is None:
                return raw.find(CLOSE, buf._close_scan)
            k = idx + len(ARGS_TAG)
            while k < n and raw[k].isspace():
                k += 1
            if k >= n:
                return -1
            if raw[k] != "{":
                return raw.find(CLOSE, buf._close_scan)
            self._obj_start = k
            self._fc_scan = k + 1
            self._fc_depth = 1
            self._fc_in_str = False
            self._fc_esc = False
            self._fc_done = False
        if not self._fc_done:
            i = self._fc_scan
            n = len(raw)
            in_str = self._fc_in_str
            esc = self._fc_esc
            depth = self._fc_depth
            while i < n:
                ch = raw[i]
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
                            i += 1
                            self._fc_done = True
                            break
                i += 1
            self._fc_scan = i
            self._fc_in_str = in_str
            self._fc_esc = esc
            self._fc_depth = depth
        if not self._fc_done:
            return -1
        return raw.find(CLOSE, self._fc_scan)

    def parse(self, inner: str, types: dict | None) -> list[dict] | None:
        if inner.lstrip()[:1] in ("<", "{", "["):
            return None
        idx = inner.find(ARGS_TAG)
        if idx < 0:
            return None
        name = _valid_header(inner[:idx])
        body = inner[idx + len(ARGS_TAG):].strip()
        if not name or not body:
            return None
        try:
            args = json.loads(body)
        except ValueError:
            return None
        if not isinstance(args, dict):
            return None
        return [_call(name, _typed(name, args, types))]

    def end_block(self, buf) -> None:
        if not buf._hold and not buf._done_params and buf._stream_name is not None:
            self._corrupt(buf)

    def _corrupt(self, buf) -> None:
        buf._hold = True
        if buf._block_streamed and not buf._corrupt_live:
            buf._corrupt_live = True
            buf.cut_live = True
            buf.discarded += 1

    def stream(self, buf, limit: int) -> None:
        if buf._hold or buf._done_params:
            return
        raw = buf._buf
        if not self._header_done:
            rel = raw.find(ARGS_TAG, buf._pos, limit)
            if rel < 0:
                seg = raw[buf._pos:limit]
                if "\n" in seg or "\r" in seg or OPEN in seg or CLOSE in seg:
                    buf._done_params = True
                return
            name = _valid_header(raw[buf._pos:rel])
            if not name:
                buf._done_params = True
                return
            k = rel + len(ARGS_TAG)
            while k < limit and raw[k].isspace():
                k += 1
            if k >= limit:
                return
            if raw[k] != "{":
                buf._done_params = True
                return
            m = k + 1
            while m < limit and raw[m].isspace():
                m += 1
            if m >= limit:
                return
            if raw[m] not in ('"', "}"):
                buf._done_params = True
                return
            if not buf._start_function(name):
                return
            self._header_done = True
            self._name = name
            buf._pos = k + 1
            buf._delta_args("{")
            self._jstate = "expect_first_key_or_end"
            self._jstack = []

        while buf._pos < limit and not buf._hold and not buf._done_params:
            st = self._jstate
            if st in ("expect_first_key_or_end", "expect_key"):
                ch = raw[buf._pos]
                if ch.isspace():
                    buf._delta_args(ch)
                    buf._pos += 1
                    continue
                if ch == "}" and st == "expect_first_key_or_end":
                    buf._delta_args("}")
                    buf._pos += 1
                    buf._end_function()
                    buf._done_params = True
                    self._jstate = "done"
                    return
                if ch == '"':
                    self._key_buf = '"'
                    self._key_esc = False
                    buf._pos += 1
                    self._jstate = "in_key"
                    continue
                self._corrupt(buf)
                return

            if st == "in_key":
                start = buf._pos
                i = start
                esc = self._key_esc
                closed = -1
                while i < limit:
                    ch = raw[i]
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        closed = i + 1
                        break
                    i += 1
                self._key_esc = esc
                if closed < 0:
                    self._key_buf += raw[start:limit]
                    buf._pos = limit
                    return
                self._key_buf += raw[start:closed]
                buf._pos = closed
                try:
                    key = json.loads(self._key_buf)
                except ValueError:
                    self._corrupt(buf)
                    return
                self._key_buf = ""
                if buf.schemas:
                    to = callrepair.rename_key(key, buf.schemas.get(self._name), buf._used)
                    if to is not None:
                        buf.repairs.append({"kind": "argument", "tool": self._name, "from": key, "to": to})
                        key = to
                buf._used.add(key)
                self._cur_kinds = _kinds_of(buf.types, self._name).get(key)
                buf._delta_args(json.dumps(key, ensure_ascii=False))
                self._jstate = "after_key"
                continue

            if st == "after_key":
                ch = raw[buf._pos]
                if ch.isspace():
                    buf._delta_args(ch)
                    buf._pos += 1
                    continue
                if ch == ":":
                    buf._delta_args(":")
                    buf._pos += 1
                    self._jstate = "expect_val"
                    continue
                self._corrupt(buf)
                return

            if st == "expect_val":
                ch = raw[buf._pos]
                if ch.isspace():
                    buf._delta_args(ch)
                    buf._pos += 1
                    continue
                if ch in (",", "}", "]"):
                    self._corrupt(buf)
                    return
                if ch == '"' and self._cur_kinds is not None:
                    self._val_buf = '"'
                    self._val_esc = False
                    buf._pos += 1
                    self._jstate = "in_typed_str"
                    continue
                self._jin_str = False
                self._jesc = False
                self._jstack = []
                self._jstate = "in_val"
                continue

            if st == "in_typed_str":
                start = buf._pos
                i = start
                esc = self._val_esc
                closed = -1
                while i < limit:
                    ch = raw[i]
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        closed = i + 1
                        break
                    i += 1
                self._val_esc = esc
                if closed < 0:
                    self._val_buf += raw[start:limit]
                    buf._pos = limit
                    return
                self._val_buf += raw[start:closed]
                buf._pos = closed
                try:
                    raw_s = json.loads(self._val_buf)
                except ValueError:
                    self._corrupt(buf)
                    return
                self._val_buf = ""
                buf._delta_args(json.dumps(convert(raw_s, self._cur_kinds), ensure_ascii=False))
                self._cur_kinds = None
                self._jstate = "after_val"
                continue

            if st == "in_val":
                start = buf._pos
                i = start
                in_str = self._jin_str
                esc = self._jesc
                stack = self._jstack
                ended = None
                corrupt = False
                while i < limit:
                    ch = raw[i]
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
                            stack.append("}")
                        elif ch == "[":
                            stack.append("]")
                        elif ch in ("}", "]"):
                            if not stack:
                                if ch == "}":
                                    ended = "}"
                                    break
                                corrupt = True
                                break
                            if stack[-1] != ch:
                                corrupt = True
                                break
                            stack.pop()
                        elif ch == "," and not stack:
                            ended = ","
                            break
                    i += 1
                self._jin_str = in_str
                self._jesc = esc
                if corrupt:
                    self._corrupt(buf)
                    return
                if ended is None:
                    if i > start:
                        buf._delta_args(raw[start:i])
                        buf._pos = i
                    return
                if i > start:
                    buf._delta_args(raw[start:i])
                if ended == ",":
                    buf._delta_args(",")
                    buf._pos = i + 1
                    self._cur_kinds = None
                    self._jstate = "expect_key"
                    continue
                buf._delta_args("}")
                buf._pos = i + 1
                buf._end_function()
                buf._done_params = True
                self._jstate = "done"
                return

            if st == "after_val":
                ch = raw[buf._pos]
                if ch.isspace():
                    buf._delta_args(ch)
                    buf._pos += 1
                    continue
                if ch == ",":
                    buf._delta_args(",")
                    buf._pos += 1
                    self._jstate = "expect_key"
                    continue
                if ch == "}":
                    buf._delta_args("}")
                    buf._pos += 1
                    buf._end_function()
                    buf._done_params = True
                    self._jstate = "done"
                    return
                self._corrupt(buf)
                return


class BracketArgsFormat(ToolFormat):
    name = "bracket_args"
    markers = MARKERS
    joins_documents = True

    def rewrite(self, text: str, eos: bool = False) -> str:
        return rewrite_bracket_args(text, eos=eos)

    def stream_rewriter(self):
        return BracketArgsStream()

    def buffer_reader(self) -> BlockReader:
        return BracketArgsReader()

    def diagnose(self, inner: str) -> str | None:
        if ARGS_TAG not in inner:
            return None
        idx = inner.find(ARGS_TAG)
        name = _parse_header(inner[:idx])
        if not name:
            return "the tool call has no tool name before [ARGS]"
        body = inner[idx + len(ARGS_TAG):].strip()
        if not body:
            return "the tool call arguments after [ARGS] are empty"
        try:
            obj = json.loads(body)
        except ValueError as exc:
            return f"the JSON after [ARGS] does not parse ({exc})"
        if not isinstance(obj, dict):
            return "the JSON after [ARGS] must be an object"
        return None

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
