"""Lossless XML tool-call format (`xml_exact`).

Parses and streams the parameter-XML wire format:

    <tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>

Key invariants:
- Byte-preserving framing rule: strips AT MOST ONE leading framing newline and AT MOST ONE
  trailing framing newline, matching framing style: LF-framed (`\\n...`) strips only trailing
  `\\n` so values ending in bare `\\r` round-trip losslessly; CRLF-framed (`\\r\\n...`) and
  inline values strip trailing `\\r\\n` or `\\n`. Never trims spaces, tabs, or extra newlines.
- Unified strict structural grammar shared across batch (`rewrite`) and incremental streaming
  (`XmlExactReader`):
  - Only `<function=...>` blocks (separated by whitespace) are valid at block level.
  - Inside `<function=NAME>`, only whitespace, `<parameter=KEY>` entries, and `</function>` are
    valid (unclosed `</function>` is permitted only at EOS after complete parameters).
  - Inside `<parameter=KEY>`, only a structural `</parameter>` closes the parameter (followed by
    whitespace and `<parameter=...>`, or `</function>` followed by whitespace and `<function=...>`
    / block end, or EOS when unclosed). Embedded `</function>`, `<function=...>`, `</parameter>`,
    and `</tool_call>` inside parameter values never split or manufacture calls.
  - Any malformed native block is rejected whole and never falls back to the lossy legacy XML
    parser.
- Schema-aware non-string coercion: string and untyped values stay exact raw strings; non-string
  schema types (`integer`, `number`, `boolean`, `array`, `object`, `null`) convert through
  `server/api/toolcall.py`'s `convert`/`_typed` contract.
"""

from __future__ import annotations

import json
import re

from server.api.toolcall import (
    _FUNC_OPEN,
    _ORPHAN_ARG_TAIL,
    _PARAM_OPEN,
    _WS,
    CLOSE,
    FUNC_CLOSE,
    OPEN,
    PARAM_CLOSE,
    _add,
    _call,
    _is_prefix_of,
    _open_tag,
    _tag_name,
    _typed,
)
from server.api.toolformats import BlockReader, ToolFormat, register

#: Markers that constrained decoding allows the model to emit as its own token ids.
MARKERS = (OPEN, CLOSE)

# A dangling open parameter cut off directly by `</function>\s*` right before `</tool_call>`.
_DANGLING_FUNC_CLOSE_TAIL = re.compile(re.escape(FUNC_CLOSE) + r"\s*\Z")


class StrictText(str):
    """Rewritten text whose unrewritten `<tool_call>` blocks must NOT fall back to legacy XML.

    Behaves as an ordinary `str` for all comparisons, slicing, and JSON serialization, while
    signalling `server/api/toolcall.py` (`parse_tool_calls`, `answer_items`) that any remaining
    non-JSON `<tool_call>` block is malformed native XML and must stay literal content.
    """

    _no_xml_fallback = True


def _strip_framing_newlines(raw: str) -> str:
    """Strip at most ONE leading framing newline and at most ONE trailing framing newline.

    LF-framed (`\\n...`) strips only trailing `\\n` so a value ending in bare `\\r` (rendered as
    `\\n...\\r\\n`) preserves the `\\r`. CRLF-framed (`\\r\\n...`) and inline values strip
    trailing `\\r\\n` or `\\n`. Never strips spaces, tabs, or extra newlines.
    """
    lf_only = False
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
        lf_only = True
    if lf_only:
        if raw.endswith("\n"):
            raw = raw[:-1]
    elif raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in _WS:
        pos += 1
    return pos


def _is_structural_param_close(inner: str, after_pc: int, *, eos: bool) -> bool:
    """True when `</parameter>` is followed by whitespace and a valid structural XML boundary.

    Valid boundaries inside a `<tool_call>` block's `inner` text:
    - `<parameter=KEY>` (next parameter in the same function)
    - `</function>` followed by whitespace and either end-of-block or `<function=NAME>`
    - End-of-block when `eos=True` (unclosed function/block recovered at EOS)
    """
    n = len(inner)
    q = _skip_ws(inner, after_pc)
    if eos and q == n:
        return True
    pm = _PARAM_OPEN.match(inner, q)
    if pm is not None and _tag_name(pm):
        return True
    if inner.startswith(FUNC_CLOSE, q):
        r = _skip_ws(inner, q + len(FUNC_CLOSE))
        if r == n:
            return True
        fm = _FUNC_OPEN.match(inner, r)
        if fm is not None and _tag_name(fm):
            return True
    return False


def _find_structural_param_close(inner: str, start: int, *, eos: bool) -> int:
    """Find the first structural `</parameter>` at or after `start` in `inner`, or -1."""
    pos = start
    while True:
        vc = inner.find(PARAM_CLOSE, pos)
        if vc < 0:
            return -1
        if _is_structural_param_close(inner, vc + len(PARAM_CLOSE), eos=eos):
            return vc
        pos = vc + 1


def _scan_block(inner: str, *, eos: bool = False) -> tuple[str, list[tuple[str, dict]] | None]:
    """Validate and parse one `<tool_call>` block under the strict unified `xml_exact` grammar.

    Returns `(status, functions)`:
    - `("ok", [(name, params), ...])`: complete, strictly valid native XML block.
    - `("non_native", None)`: empty, JSON-tier (`{`/`[`), or does not begin with `<function`.
    - `("in_param", None)`: valid native prefix currently inside an open `<parameter=...>` value
      (used by `_find_close_in` to skip literal `</tool_call>` embedded inside a parameter value).
    - `("malformed", None)`: native `<function...>` block violating the strict structural grammar.
    """
    n = len(inner)
    pos = _skip_ws(inner, 0)
    if pos == n or inner[pos] in "{[":
        return "non_native", None
    if not inner.startswith("<function", pos):
        return "non_native", None

    out: list[tuple[str, dict]] = []
    while True:
        m = _FUNC_OPEN.match(inner, pos)
        if m is None:
            return "malformed", None
        name = _tag_name(m)
        if not name:
            return "malformed", None
        params: dict[str, str] = {}
        p = m.end()
        while True:
            p = _skip_ws(inner, p)
            if p == n:
                if eos:
                    out.append((name, params))
                    return "ok", out
                return "malformed", None
            if inner.startswith(FUNC_CLOSE, p):
                p = _skip_ws(inner, p + len(FUNC_CLOSE))
                out.append((name, params))
                if p == n:
                    return "ok", out
                fm = _FUNC_OPEN.match(inner, p)
                if fm is not None and _tag_name(fm):
                    pos = p
                    break
                return "malformed", None
            pm = _PARAM_OPEN.match(inner, p)
            if pm is None:
                return "malformed", None
            key = _tag_name(pm)
            if not key:
                return "malformed", None
            val_start = pm.end()
            vc = _find_structural_param_close(inner, val_start, eos=eos)
            if vc < 0:
                if _DANGLING_FUNC_CLOSE_TAIL.search(inner[val_start:n]):
                    return "malformed", None
                return "in_param", None
            raw = inner[val_start:vc]
            if _ORPHAN_ARG_TAIL.search(raw):
                return "malformed", None
            params[key] = _strip_framing_newlines(raw)
            p = vc + len(PARAM_CLOSE)


def _crosses_new_block(buf: str, close_pos: int) -> str:
    """Classify text after an in-parameter `</tool_call>` at `close_pos`:
    - `"cross"`: a new `<tool_call>` opener appears before any `</parameter>` (fail closed).
    - `"resolved"`: a `</parameter>` appears before any `<tool_call>` (embedded closer safe).
    - `"pending"`: neither has arrived yet (wait while streaming).
    """
    after_start = close_pos + len(CLOSE)
    idx_open = buf.find(OPEN, after_start)
    idx_pc = buf.find(PARAM_CLOSE, after_start)
    if idx_open >= 0 and (idx_pc < 0 or idx_open < idx_pc):
        return "cross"
    if idx_pc >= 0:
        return "resolved"
    return "pending"


def _find_close_in(buf: str, scan_from: int = 0, pending_close: int = -1) -> tuple[int, int]:
    """Return `(close_idx, pending_close)` for the open `<tool_call>` buffer `buf`.

    Skips literal `</tool_call>` occurrences embedded inside an open `<parameter=...>` value
    unless terminated by a dangling `</function>\\s*</tool_call>` tail or followed by a new
    `<tool_call>` opener before any `</parameter>` (failing closed so a broken block never
    swallows a subsequent `<tool_call>`).
    """
    if pending_close >= 0:
        verdict = _crosses_new_block(buf, pending_close)
        if verdict == "cross":
            return pending_close, -1
        if verdict == "resolved":
            pending_close = -1
    pos = scan_from
    while True:
        j = buf.find(CLOSE, pos)
        if j < 0:
            return -1, pending_close
        status, _ = _scan_block(buf[:j], eos=False)
        if status != "in_param":
            return j, -1
        verdict = _crosses_new_block(buf, j)
        if verdict == "cross":
            return j, -1
        if verdict == "pending" and pending_close < 0:
            pending_close = j
        pos = j + len(CLOSE)


def _functions_exact(inner: str, *, eos: bool = False) -> list[tuple[str, dict]]:
    """`(name, parameters)` of every function in a strictly valid `xml_exact` block, or `[]`."""
    status, fns = _scan_block(inner, eos=eos)
    return fns if status == "ok" and fns else []


def xml_exact_calls(inner: str, *, eos: bool = False) -> list[dict] | None:
    """Parse one `<tool_call>` block's inner XML into `[{"name", "arguments"}, ...]`, or None."""
    fns = _functions_exact(inner, eos=eos)
    if not fns:
        return None
    return [{"name": name, "arguments": params} for name, params in fns]


def xml_exact_block(inner: str, *, eos: bool = False) -> str | None:
    """Rewrite one XML `<tool_call>` block into `toolcall.py`'s lossless JSON tier, or None.

    Escapes literal `<tool_call>` and `</tool_call>` inside the serialized JSON (`\\u003c...`)
    so downstream `_BLOCK` matching never splits a rewritten block on embedded tags.
    """
    calls = xml_exact_calls(inner, eos=eos)
    if calls is None:
        return None
    payload = json.dumps(calls, ensure_ascii=False)
    if OPEN in payload:
        payload = payload.replace(OPEN, r"\u003ctool_call>")
    if CLOSE in payload:
        payload = payload.replace(CLOSE, r"\u003c/tool_call>")
    return OPEN + payload + CLOSE


class XmlExactCalls:
    """Batch/incremental rewriter turning `<tool_call><function=...>...</tool_call>` blocks into
    `toolcall.py`'s lossless JSON tier. Leaves JSON-tier and malformed blocks untouched."""

    def __init__(self):
        self._buf = ""
        self._open = False
        self._close_scan = 0
        self._pending_close = -1
        self.blocks = 0
        self.bad = 0

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while True:
            if not self._open:
                i = self._buf.find(OPEN)
                if i < 0:
                    k = len(self._buf)
                    for n in range(min(len(OPEN) - 1, len(self._buf)), 0, -1):
                        if OPEN.startswith(self._buf[-n:]):
                            k = len(self._buf) - n
                            break
                    if k:
                        out.append(self._buf[:k])
                        self._buf = self._buf[k:]
                    return "".join(out)
                if i:
                    out.append(self._buf[:i])
                self._buf = self._buf[i + len(OPEN):]
                self._open = True
                self._close_scan = 0
                self._pending_close = -1
            j, self._pending_close = _find_close_in(self._buf, self._close_scan, self._pending_close)
            if j < 0:
                self._close_scan = max(0, len(self._buf) - (len(CLOSE) - 1))
                return "".join(out)
            out.append(self._close(self._buf[:j], closed=True))
            self._buf = self._buf[j + len(CLOSE):]
            self._open = False
            self._close_scan = 0
            self._pending_close = -1

    def _close(self, inner: str, closed: bool) -> str:
        got = xml_exact_block(inner, eos=not closed)
        if got is None:
            self.bad += 1
            return OPEN + inner + (CLOSE if closed else "")
        self.blocks += 1
        return got

    def finish(self, eos: bool = False) -> str:
        buf, self._buf = self._buf, ""
        self._close_scan = 0
        self._pending_close = -1
        if not self._open:
            return buf
        self._open = False
        if eos:
            return self._close(buf, closed=False)
        self.bad += 1
        return OPEN + buf


def rewrite_xml_exact(text: str, eos: bool = False) -> StrictText:
    """Rewrite all lossless XML `<tool_call>` blocks in `text` into JSON-tier blocks."""
    p = XmlExactCalls()
    return StrictText(p.feed(text) + p.finish(eos=eos))


def _mark_corrupt(buf) -> None:
    buf._hold = True
    if buf._block_streamed and not buf._corrupt_live:
        buf._corrupt_live = True
        buf.cut_live = True
        buf.discarded += 1


class XmlExactReader(BlockReader):
    """Streaming `BlockReader` for lossless XML `<tool_call>` blocks inside `ToolCallBuffer`.

    Enforces the exact same strict structural grammar as `_scan_block`:
    - Streams string arguments live with framing-style newline preservation (bare trailing `\\r`
      intact under LF framing) and holds typed non-string arguments until their parameter closes.
    - Owns all non-JSON `<tool_call>` blocks (`owns_block`) so malformed native blocks never fall
      back to legacy XML parsing.
    - Enables `strict_stream = True` so any disagreement between live deltas and final parse sets
      `cut_live = True` and suppresses duplicate/extra sweep invocations.
    """

    strict_stream = True

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._state = "scan"      # "scan" | "in_param" | "after_pc" | "after_fc"
        self._lead = "start"      # "start" | "cr" | "body"
        self._lf_only = False     # True when parameter opened with LF (`\n`), preserving bare `\r`
        self._pending_nl = ""     # "", "\r", "\n", "\r\n"
        self._hold_raw = ""       # buffered "</parameter>..." while checking structural lookahead
        self._pc_buf_pos = 0      # buf._pos where candidate "</parameter>" started
        self._limit = 0           # latest stream limit inside buf._buf
        self._pending_close = -1  # earliest skipped in-parameter `</tool_call>` awaiting resolution

    def takes(self, head: str) -> bool:
        # Take XML blocks (`<function...`); let JSON blocks (`{`, `[`) use the shared JSON tier.
        return head.startswith("<")

    def owns_block(self, inner: str) -> bool:
        """Own every non-JSON `<tool_call>` block so malformed native XML never falls back."""
        return inner.lstrip()[:1] not in ("{", "[")

    def find_close(self, buf) -> int:
        """Locate the structural `</tool_call>` boundary, skipping embedded `</tool_call>` in values
        but failing closed if a new `<tool_call>` opener arrives before any `</parameter>`."""
        j, self._pending_close = _find_close_in(buf._buf, buf._close_scan, self._pending_close)
        return j

    def parse(self, inner: str, types: dict | None, *, eos: bool = False) -> list[dict] | None:
        if inner.lstrip()[:1] in ("{", "["):
            return None
        fns = _functions_exact(inner, eos=eos)
        if not fns:
            return None
        calls: list[dict] = []
        for name, params in fns:
            _add(calls, _call(name, _typed(name, params, types)))
        return calls or None

    def parse_eos(self, inner: str, types: dict | None) -> list[dict] | None:
        return self.parse(inner, types, eos=True)

    def _feed_param_text(self, buf, text: str) -> None:
        """Stream parameter body text with framing-style newline stripping matching
        `_strip_framing_newlines` byte for byte across arbitrary chunk boundaries."""
        if not text:
            return
        if self._lead == "start":
            if text.startswith("\r\n"):
                self._lead = "body"
                self._lf_only = False
                text = text[2:]
            elif text == "\r":
                self._lead = "cr"
                return
            elif text.startswith("\n"):
                self._lead = "body"
                self._lf_only = True
                text = text[1:]
            else:
                self._lead = "body"
                self._lf_only = False
        elif self._lead == "cr":
            self._lead = "body"
            self._lf_only = False
            if text.startswith("\n"):
                text = text[1:]
            else:
                text = "\r" + text
        if not text:
            return
        s = self._pending_nl + text
        if self._lf_only:
            if s.endswith("\n"):
                emit, self._pending_nl = s[:-1], "\n"
            else:
                emit, self._pending_nl = s, ""
        elif s.endswith("\r\n"):
            emit, self._pending_nl = s[:-2], "\r\n"
        elif s.endswith("\n"):
            emit, self._pending_nl = s[:-1], "\n"
        elif s.endswith("\r"):
            emit, self._pending_nl = s[:-1], "\r"
        else:
            emit, self._pending_nl = s, ""
        if emit:
            buf._value(emit)

    def _finish_param_text(self, buf) -> None:
        """Finalize parameter body on structural `</parameter>`: emit bare `\\r` if held, drop
        at most one matching trailing framing newline."""
        if self._lead == "cr" or (not self._lf_only and self._pending_nl == "\r"):
            buf._value("\r")
        self._lead = "start"
        self._lf_only = False
        self._pending_nl = ""

    def _close_current_param(self, buf, *, close_func: bool = False) -> bool:
        """Validate and close the currently open parameter (and optionally its function).
        Returns False if the parameter tail is corrupt (`_ORPHAN_ARG_TAIL`)."""
        if _ORPHAN_ARG_TAIL.search(buf._buf[buf._param_start:self._pc_buf_pos]):
            _mark_corrupt(buf)
            return False
        self._finish_param_text(buf)
        buf._close_param(exact=True)
        self._hold_raw = ""
        self._state = "scan"
        if close_func:
            buf._close_function()
        return True

    def end_block(self, buf) -> None:
        """Block EOF (`</tool_call>` or `eos=True`): commit pending structural closer when valid."""
        if buf._hold or buf._done_params:
            return
        eos = bool(getattr(buf, "_block_eos", False))
        if buf._buf[buf._pos:self._limit].strip():
            if buf._block_streamed:
                _mark_corrupt(buf)
            return
        if self._state == "after_fc":
            self._close_current_param(buf, close_func=True)
            return
        if eos and self._state == "after_pc":
            self._close_current_param(buf, close_func=True)
            return
        if not eos and buf._stream_name is not None:
            # Closed `</tool_call>` while a function or parameter is still open without `</function>`.
            _mark_corrupt(buf)

    def stream(self, buf, limit: int) -> None:
        buf._exact = True
        self._limit = limit
        while True:
            if buf._hold or buf._done_params:
                return
            rest = buf._buf[buf._pos:limit]

            if self._state == "scan":
                if buf._stream_name is None:
                    stripped = rest.lstrip(_WS)
                    lead = len(rest) - len(stripped)
                    if not stripped:
                        buf._pos += lead
                        return
                    if _is_prefix_of(stripped, CLOSE):
                        return
                    tag = _open_tag(stripped, _FUNC_OPEN, "<function")
                    if tag is None:
                        if buf._block_streamed:
                            _mark_corrupt(buf)
                        else:
                            buf._done_params = True
                        return
                    name, k = tag
                    if not k:
                        return
                    buf._pos += lead + k
                    if not name:
                        if buf._block_streamed:
                            _mark_corrupt(buf)
                        else:
                            buf._done_params = True
                        return
                    if not buf._start_function(name):
                        return
                    continue

                stripped = rest.lstrip(_WS)
                lead = len(rest) - len(stripped)
                if not stripped:
                    buf._pos += lead
                    return
                tag = _open_tag(stripped, _PARAM_OPEN, "<parameter")
                if tag is not None:
                    if not tag[1]:
                        return
                    key, k = tag
                    if not key:
                        _mark_corrupt(buf)
                        return
                    buf._pos += lead + k
                    buf._param_start = buf._pos
                    self._lead = "start"
                    self._lf_only = False
                    self._pending_nl = ""
                    self._hold_raw = ""
                    self._state = "in_param"
                    buf._open_param(key)
                    continue
                if _is_prefix_of(stripped, FUNC_CLOSE):
                    return
                if stripped.startswith(FUNC_CLOSE):
                    buf._pos += lead + len(FUNC_CLOSE)
                    buf._close_function()
                    continue
                # Strict grammar inside `<function>`: anything other than `<parameter=...>` or
                # `</function>` is malformed native XML.
                _mark_corrupt(buf)
                return

            if self._state == "in_param":
                lt = rest.find("<")
                if lt < 0:
                    buf._pos += len(rest)
                    self._feed_param_text(buf, rest)
                    return
                tail = rest[lt:]
                if _is_prefix_of(tail, PARAM_CLOSE):
                    buf._pos += lt
                    self._feed_param_text(buf, rest[:lt])
                    return
                if tail.startswith(PARAM_CLOSE):
                    self._feed_param_text(buf, rest[:lt])
                    self._pc_buf_pos = buf._pos + lt
                    buf._pos += lt + len(PARAM_CLOSE)
                    self._hold_raw = PARAM_CLOSE
                    self._state = "after_pc"
                    continue
                buf._pos += lt + 1
                self._feed_param_text(buf, rest[:lt + 1])
                continue

            if self._state == "after_pc":
                stripped = rest.lstrip(_WS)
                lead = len(rest) - len(stripped)
                if lead:
                    self._hold_raw += rest[:lead]
                    buf._pos += lead
                if not stripped:
                    return
                ptag = _open_tag(stripped, _PARAM_OPEN, "<parameter")
                if ptag is not None:
                    if not ptag[1]:
                        return
                    if ptag[0]:
                        if not self._close_current_param(buf, close_func=False):
                            return
                        continue
                if _is_prefix_of(stripped, FUNC_CLOSE):
                    return
                if stripped.startswith(FUNC_CLOSE):
                    self._hold_raw += FUNC_CLOSE
                    buf._pos += len(FUNC_CLOSE)
                    self._state = "after_fc"
                    continue
                # Not a structural boundary: literal `</parameter>` inside parameter body.
                held = self._hold_raw
                self._hold_raw = ""
                self._state = "in_param"
                self._feed_param_text(buf, held)
                continue

            # self._state == "after_fc": verify `</function>` is followed by `<function...>` or `</tool_call>`.
            stripped = rest.lstrip(_WS)
            lead = len(rest) - len(stripped)
            if lead:
                self._hold_raw += rest[:lead]
                buf._pos += lead
            if not stripped:
                return
            if _is_prefix_of(stripped, CLOSE):
                return
            ftag = _open_tag(stripped, _FUNC_OPEN, "<function")
            if ftag is not None:
                if not ftag[1]:
                    return
                if ftag[0]:
                    if not self._close_current_param(buf, close_func=True):
                        return
                    continue
            # Not a structural `</function>`: literal `</parameter>...</function>` inside value.
            held = self._hold_raw
            self._hold_raw = ""
            self._state = "in_param"
            self._feed_param_text(buf, held)


def _value_regex(schema: dict, val_text: str, grammar) -> tuple[str, bool, bool]:
    """Return `(regex, is_json, is_unconstrained_text)` for a parameter schema."""
    t = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(schema, dict) and "enum" in schema and all(isinstance(v, str) for v in schema["enum"]):
        return "(?:" + "|".join(grammar.literal(v) for v in schema["enum"]) + ")", False, False
    if t == "string" or not isinstance(schema, dict) or not (
        t or "enum" in schema or "anyOf" in schema or "oneOf" in schema or "const" in schema
    ):
        if isinstance(schema, dict) and t == "string" and "pattern" in schema:
            return f"(?:{schema['pattern']})", False, False
        return val_text, False, True
    return grammar.schema_regex(schema), True, False


def _param_text_regex(grammar) -> str:
    """Compact DFA-friendly regex for string parameter values that permits non-structural
    `</parameter>` occurrences (followed by optional whitespace and a non-`<` character, e.g.
    `"</parameter>"`, `</parameter> is a tag`, or `</parameter>\\nmore code`).

    Equivalent to `PARAM_TEXT (?:</parameter>[ \\t\\r\\n]*[^ \\t\\r\\n<] PARAM_TEXT)*` with ~half
    the DFA states (~261 vs 500), keeping multi-tool forced constraints well inside `max_states`.
    """
    word = PARAM_CLOSE
    lit = [grammar.literal(c) for c in word]
    cls = [grammar.literal(c) if c not in "]\\^-" else "\\" + c for c in word]
    n = len(word)
    partial = lit[n - 2]
    for k in range(n - 3, 0, -1):
        partial = f"{lit[k]}(?:{partial})?"
    p = f"{lit[0]}(?:{partial})?"
    breaking = f"[^{cls[0]}{cls[n - 1]}]"
    for k in range(n - 2, 0, -1):
        breaking = f"(?:[^{cls[0]}{cls[k]}]|{lit[k]}{breaking})"
    q = f"{lit[0]}{breaking}"
    return rf"(?:[^{cls[0]}]|(?:{p})*(?:{q}|{grammar.literal(word)}[ \t\r\n]*[^ \t\r\n<]))*(?:{p})*"


def forced_regex(tools: list[dict], allowed: list[str], many: bool = True, *,
                 grammar) -> tuple[str, dict[str, set[str]]]:
    """Constrained-decoding regex for `tool_choice` required/named in lossless XML form."""
    val_text = _param_text_regex(grammar)
    ws = grammar._S
    nl = r"(?:\r?\n)?"
    by_name = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            by_name[fn["name"]] = fn.get("parameters") or {}
    calls, typed = [], {}
    for name in allowed:
        params = by_name.get(name, {})
        props = params.get("properties") if isinstance(params, dict) else None
        if not props:
            body = rf"(?:{ws}<parameter=[^>\n]+>{val_text}</parameter>)*"
        else:
            required = set(params.get("required", []))
            members = []
            for k in props:
                value, is_json, free_text = _value_regex(props[k], val_text, grammar)
                if is_json:
                    typed.setdefault(name, set()).add(k)
                    m = rf"{ws}<parameter={grammar.literal(k)}>{ws}{value}{ws}</parameter>"
                elif free_text:
                    m = rf"{ws}<parameter={grammar.literal(k)}>{value}</parameter>"
                else:
                    m = rf"{ws}<parameter={grammar.literal(k)}>{nl}{value}{nl}</parameter>"
                members.append(m if k in required else f"(?:{m})?")
            body = "".join(members)
        calls.append(rf"<tool_call>{ws}<function={grammar.literal(name)}>{body}{ws}</function>{ws}</tool_call>")
    one = "(?:" + "|".join(calls) + ")"
    return (f"{ws}(?:{one}{ws})+" if many else f"{ws}{one}{ws}"), typed


def _diagnose_xml_exact(inner: str) -> str | None:
    s = (inner or "").strip()
    if not s:
        return "the tool call block is empty"
    if s[0] in "{[":
        return None
    n = len(inner)
    pos = _skip_ws(inner, 0)
    m = _FUNC_OPEN.match(inner, pos)
    if m is None:
        if "<function" in inner:
            return "the function opener is malformed"
        return "the block has no function opener"
    if not _tag_name(m):
        return "the function opener has no tool name"
    p = m.end()
    while True:
        p = _skip_ws(inner, p)
        if p == n:
            return "the function is missing its </function> closer"
        if inner.startswith(FUNC_CLOSE, p):
            p = _skip_ws(inner, p + len(FUNC_CLOSE))
            if p == n:
                return None
            fm = _FUNC_OPEN.match(inner, p)
            if fm is not None and _tag_name(fm):
                p = fm.end()
                continue
            return "unexpected text after </function>"
        pm = _PARAM_OPEN.match(inner, p)
        if pm is None:
            return "unexpected text between parameters"
        key = _tag_name(pm)
        if not key:
            return "a parameter opener has no parameter name"
        vc = _find_structural_param_close(inner, pm.end(), eos=False)
        if vc < 0:
            vc_eof = _find_structural_param_close(inner, pm.end(), eos=True)
            if vc_eof >= 0:
                if _ORPHAN_ARG_TAIL.search(inner[pm.end():vc_eof]):
                    return f"parameter '{key}' ends with a stray boundary tag"
                p = vc_eof + len(PARAM_CLOSE)
                continue
            return f"parameter '{key}' has no </parameter>"
        if _ORPHAN_ARG_TAIL.search(inner[pm.end():vc]):
            return f"parameter '{key}' ends with a stray boundary tag"
        p = vc + len(PARAM_CLOSE)


class XmlExactFormat(ToolFormat):
    name = "xml_exact"
    markers = MARKERS
    joins_documents = True

    def rewrite(self, text: str, eos: bool = False) -> StrictText:
        return rewrite_xml_exact(text, eos=eos)

    def buffer_reader(self) -> BlockReader:
        return XmlExactReader()

    def render(self, name: str, args: dict) -> str:
        raw_map = {
            k: (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            for k, v in args.items()
        }
        params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in raw_map.items())
        inner = f"\n<function={name}>\n{params}</function>\n"
        close_idx, _ = _find_close_in(inner + CLOSE, 0)
        if close_idx == len(inner) and xml_exact_calls(inner, eos=False) == [
            {"name": name, "arguments": raw_map}
        ]:
            return f"{OPEN}{inner}{CLOSE}"
        # Parameter value collides with raw XML structural delimiters: emit unambiguous JSON tier
        # with escaped tool_call tags so rendering always round-trips losslessly as a single call.
        payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        if OPEN in payload:
            payload = payload.replace(OPEN, r"\u003ctool_call>")
        if CLOSE in payload:
            payload = payload.replace(CLOSE, r"\u003c/tool_call>")
        return OPEN + payload + CLOSE

    def forced_render(self, name: str, args: dict) -> str:
        return self.render(name, args)

    def diagnose(self, inner: str) -> str | None:
        return _diagnose_xml_exact(inner)

    def forced_regex(self, tools: list[dict], allowed: list[str], many: bool, grammar):
        return forced_regex(tools, allowed, many=many, grammar=grammar)

    def open_call_name(self, open_text: str) -> str | None:
        if not open_text:
            return None
        m = _FUNC_OPEN.search(open_text)
        if m:
            return _tag_name(m) or None
        return super().open_call_name(open_text)


FORMAT = register(XmlExactFormat())
