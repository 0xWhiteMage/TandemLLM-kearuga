"""Model-neutral ATEM XML tool-call format (`atem_xml`).

Models using ATEM emit tool invocations wrapped in `<atem:function_calls>`:

    <atem:function_calls>
    <atem:invoke name="write_file">
    <atem:parameter name="path">/tmp/a.py</atem:parameter>
    <atem:parameter name="content">line 1
    line 2</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

Key invariants:
- XML entity unescaping (`&amp;`, `&quot;`, `&#39;`, `&lt;`, `&gt;`) applies to attribute names (`name="..."`)
  only, never to parameter bodies.
- Parameter values preserve exact raw whitespace (no stripping) and stay raw strings at rewrite time;
  `server/api/toolcall.py` (`_typed`) applies schema-guided coercion for non-string parameter types so
  string fields like `"00123"`, `"true"`, or `"null"` are never corrupted.
- When channel frames (`to=<recipient><|message|>...<|eom|>/<|eot|>`) are present in the text stream,
  only tool recipients (anything other than `self`, `commentary`, `user`) are eligible for ATEM parsing;
  literal `<atem:...>` blocks inside `self`, `commentary`, or `user` channels remain literal text.
- Exposes `open_len()` / `open_text()` / `drop_open()` / `cut()` incrementally while a call is open so
  the argument loop guard stays active mid-call.
"""

from __future__ import annotations

import html
import json
import re

from server.api.toolcall import CLOSE, OPEN
from server.api.toolformats import ToolFormat, register

FC_OPEN = "<atem:function_calls>"
FC_CLOSE = "</atem:function_calls>"
INVOKE_PREFIX = "<atem:invoke"
INVOKE_CLOSE = "</atem:invoke>"
PARAM_PREFIX = "<atem:parameter"
PARAM_CLOSE = "</atem:parameter>"

MARKERS = (FC_OPEN, FC_CLOSE, INVOKE_PREFIX, INVOKE_CLOSE, PARAM_PREFIX, PARAM_CLOSE)

# Optional Muse recipient-channel markers for strict channel isolation when frames are present.
_CH_START = "<|start|>"
_CH_MSG = "<|message|>"
_CH_EOM = "<|eom|>"
_CH_EOT = "<|eot|>"
_NON_TOOL_RECIPIENTS = frozenset(("self", "commentary", "user"))
_RECIPIENT_RE = re.compile(r"to=([^\s<]+)")

_INVOKE_OPEN_RE = re.compile(r'<atem:invoke\b[^>]*?\bname\s*=\s*"([^"]+)"[^>]*?>')
_PARAM_OPEN_RE = re.compile(r'<atem:parameter\b[^>]*?\bname\s*=\s*"([^"]+)"[^>]*?>')


def _esc_attr(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _unesc_attr(value: str) -> str:
    return html.unescape(value)


def _pending_prefix_len(buf: str, needles: tuple[str, ...]) -> int:
    max_n = max(len(t) for t in needles) - 1
    for n in range(min(max_n, len(buf)), 0, -1):
        tail = buf[-n:]
        if any(t.startswith(tail) for t in needles):
            return n
    return 0


def atem_xml_calls(body: str) -> list[dict] | None:
    """Parse one or more `<atem:invoke name="...">...</atem:invoke>` elements inside an ATEM block.

    Preserves exact parameter body text (including leading/trailing whitespace and newlines) and unescapes
    XML entities on attribute values (`name="..."`) only. Returns None if malformed or empty.
    """
    calls: list[dict] = []
    pos = 0
    n = len(body)
    while pos < n:
        while pos < n and body[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _INVOKE_OPEN_RE.match(body, pos)
        if not m:
            return None
        fn = _unesc_attr(m.group(1)).strip()
        if not fn:
            return None
        inv_start = m.end()
        inv_end = body.find(INVOKE_CLOSE, inv_start)
        if inv_end < 0:
            return None
        inner = body[inv_start:inv_end]
        params: dict[str, str] = {}
        p = 0
        m_len = len(inner)
        while p < m_len:
            while p < m_len and inner[p].isspace():
                p += 1
            if p >= m_len:
                break
            pm = _PARAM_OPEN_RE.match(inner, p)
            if not pm:
                return None
            key = _unesc_attr(pm.group(1))
            val_start = pm.end()
            val_end = inner.find(PARAM_CLOSE, val_start)
            if val_end < 0:
                return None
            params[key] = inner[val_start:val_end]
            p = val_end + len(PARAM_CLOSE)
        calls.append({"name": fn, "arguments": params})
        pos = inv_end + len(INVOKE_CLOSE)
    return calls or None


def atem_xml_block(body: str) -> str | None:
    calls = atem_xml_calls(body)
    if calls is None:
        return None
    return OPEN + json.dumps(calls, ensure_ascii=False) + CLOSE


def _could_start_to_header(text: str) -> bool:
    s = text.lstrip()
    if not s:
        return True
    if not (s.startswith("to=") or "to=".startswith(s[:3])):
        return False
    if _CH_MSG in s:
        return True
    rec, angle, marker = s[3:].partition("<")
    if any(c.isspace() for c in rec):
        return False
    return not angle or _CH_MSG.startswith("<" + marker)


class AtemXmlCalls:
    """Incremental rewriter for `<atem:function_calls>...</atem:function_calls>` blocks.

    Supports both bare ATEM blocks (when no recipient framing is present) and channel-framed streams
    (`to=<recipient><|message|>...<|eom|>/<|eot|>`), strictly ignoring `<atem:...>` inside `self`,
    `commentary`, and `user` channels.
    """

    def __init__(self):
        self._buf = ""
        self._state = "idle"          # "idle" | "ch_header" | "ch_ignore" | "body"
        self._at_start = True
        self._ch_open = ""
        self._close_scan = 0
        self.blocks = 0
        self.bad = 0

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if self._state == "idle":
                if self._at_start and _could_start_to_header(self._buf):
                    idx = self._buf.find(_CH_MSG)
                    if idx < 0:
                        return "".join(out)
                    header = self._buf[:idx]
                    m = _RECIPIENT_RE.search(header)
                    rec = m.group(1) if m else "user"
                    self._at_start = False
                    if rec in _NON_TOOL_RECIPIENTS:
                        out.append(self._buf[:idx + len(_CH_MSG)])
                        self._buf = self._buf[idx + len(_CH_MSG):]
                        self._state = "ch_ignore"
                        continue
                    # Tool recipient: strip header frame? No, leave outside text verbatim for caller
                    # unless caller strips channel markers; stay in idle to match `<atem:function_calls>`.
                    out.append(self._buf[:idx + len(_CH_MSG)])
                    self._buf = self._buf[idx + len(_CH_MSG):]
                    continue

                self._at_start = False
                i_fc = self._buf.find(FC_OPEN)
                i_st = self._buf.find(_CH_START)
                if i_fc < 0 and i_st < 0:
                    hold = _pending_prefix_len(self._buf, (FC_OPEN, _CH_START))
                    k = len(self._buf) - hold
                    if k > 0:
                        out.append(self._buf[:k])
                        self._buf = self._buf[k:]
                    return "".join(out)

                if i_st >= 0 and (i_fc < 0 or i_st < i_fc):
                    if i_st > 0:
                        out.append(self._buf[:i_st])
                    self._buf = self._buf[i_st:]
                    self._state = "ch_header"
                    continue

                if i_fc > 0:
                    out.append(self._buf[:i_fc])
                self._buf = self._buf[i_fc + len(FC_OPEN):]
                self._close_scan = 0
                self._state = "body"
                continue

            if self._state == "ch_header":
                idx = self._buf.find(_CH_MSG)
                if idx < 0:
                    # Wait for `<|message|>` unless another terminator arrives first.
                    eom = self._buf.find(_CH_EOM, len(_CH_START))
                    eot = self._buf.find(_CH_EOT, len(_CH_START))
                    ends = [x for x in (eom, eot) if x >= 0]
                    if ends:
                        cut = min(ends)
                        out.append(self._buf[:cut])
                        self._buf = self._buf[cut:]
                        self._state = "idle"
                        continue
                    return "".join(out)
                header = self._buf[:idx]
                m = _RECIPIENT_RE.search(header)
                rec = m.group(1) if m else "user"
                out.append(self._buf[:idx + len(_CH_MSG)])
                self._buf = self._buf[idx + len(_CH_MSG):]
                self._state = "ch_ignore" if rec in _NON_TOOL_RECIPIENTS else "idle"
                continue

            if self._state == "ch_ignore":
                eom = self._buf.find(_CH_EOM)
                eot = self._buf.find(_CH_EOT)
                st = self._buf.find(_CH_START)
                hits = [(x, len(tok)) for x, tok in ((eom, _CH_EOM), (eot, _CH_EOT), (st, _CH_START)) if x >= 0]
                if not hits:
                    hold = _pending_prefix_len(self._buf, (_CH_EOM, _CH_EOT, _CH_START))
                    k = len(self._buf) - hold
                    if k > 0:
                        out.append(self._buf[:k])
                        self._buf = self._buf[k:]
                    return "".join(out)
                pos, tok_len = min(hits, key=lambda x: x[0])
                if pos == st:
                    if pos > 0:
                        out.append(self._buf[:pos])
                    self._buf = self._buf[pos:]
                    self._state = "ch_header"
                else:
                    out.append(self._buf[:pos + tok_len])
                    self._buf = self._buf[pos + tok_len:]
                    self._state = "idle"
                continue

            # self._state == "body"
            j = self._buf.find(FC_CLOSE, self._close_scan)
            if j < 0:
                # If a channel end (`<|eom|>` / `<|eot|>`) arrives before `</atem:function_calls>`,
                # close out cleanly so subsequent messages are not swallowed.
                eom = self._buf.find(_CH_EOM, self._close_scan)
                eot = self._buf.find(_CH_EOT, self._close_scan)
                ends = [x for x in (eom, eot) if x >= 0]
                if ends:
                    cut = min(ends)
                    out.append(self._close(self._buf[:cut], closed=False))
                    self._buf = self._buf[cut:]
                    self._close_scan = 0
                    self._state = "idle"
                    continue
                hold_len = max(len(FC_CLOSE), len(_CH_EOM), len(_CH_EOT)) - 1
                self._close_scan = max(0, len(self._buf) - hold_len)
                return "".join(out)
            out.append(self._close(self._buf[:j], closed=True))
            self._buf = self._buf[j + len(FC_CLOSE):]
            self._close_scan = 0
            self._state = "idle"
        return "".join(out)

    def open_len(self) -> int | None:
        if self._state == "body":
            return len(FC_OPEN) + len(self._buf)
        return None

    def open_text(self) -> str | None:
        if self._state == "body":
            return FC_OPEN + self._buf
        return None

    def drop_open(self) -> bool:
        if self._state != "body":
            return False
        self._buf, self._close_scan, self._state = "", 0, "idle"
        return True

    def cut(self) -> None:
        self._buf, self._close_scan, self._state, self._at_start = "", 0, "idle", False

    def _close(self, body: str, closed: bool) -> str:
        got = atem_xml_block(body)
        if got is None:
            self.bad += 1
            return FC_OPEN + body + (FC_CLOSE if closed else "")
        self.blocks += 1
        return got

    def finish(self, eos: bool = False) -> str:
        buf, state = self._buf, self._state
        self._buf, self._close_scan, self._state, self._at_start = "", 0, "idle", False
        if state in ("idle", "ch_header", "ch_ignore"):
            return buf
        if eos:
            return self._close(buf, closed=False)
        self.bad += 1
        return FC_OPEN + buf


def rewrite_atem_xml(text: str, eos: bool = False) -> str:
    p = AtemXmlCalls()
    return p.feed(text) + p.finish(eos=eos)


def _render_param(k: str, v) -> str:
    if isinstance(v, bool):
        val = "true" if v else "false"
    elif v is None:
        val = "null"
    elif isinstance(v, str):
        val = v
    else:
        val = json.dumps(v, ensure_ascii=False)
    return f'<atem:parameter name="{_esc_attr(k)}">{val}</atem:parameter>\n'


def _value_regex(schema: dict, text: str, grammar) -> tuple[str, bool]:
    t = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(schema, dict) and "enum" in schema and all(isinstance(v, str) for v in schema["enum"]):
        return "(?:" + "|".join(grammar.literal(v) for v in schema["enum"]) + ")", False
    if t == "string" or not isinstance(schema, dict) or not (
        t or "enum" in schema or "anyOf" in schema or "oneOf" in schema or "const" in schema
    ):
        if isinstance(schema, dict) and t == "string" and "pattern" in schema:
            return f"(?:{schema['pattern']})", False
        return text, False
    return grammar.schema_regex(schema), True


def forced_regex(tools: list[dict], allowed: list[str], many: bool = True, *,
                 grammar) -> tuple[str, dict[str, set[str]]]:
    """Constrained-decoding regex for `tool_choice` required/named in ATEM XML form."""
    val_text = grammar.avoiding(PARAM_CLOSE)
    ws = grammar._S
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
            body = rf'(?:{ws}<atem:parameter name="[^"<>]+">{val_text}</atem:parameter>)*'
        else:
            required = set(params.get("required", []))
            members = []
            for k in props:
                value, is_json = _value_regex(props[k], val_text, grammar)
                if is_json:
                    typed.setdefault(name, set()).add(k)
                m = rf'{ws}<atem:parameter name="{grammar.literal(_esc_attr(k))}">{value}</atem:parameter>'
                members.append(m if k in required else f"(?:{m})?")
            body = "".join(members)
        inv = rf'<atem:invoke name="{grammar.literal(_esc_attr(name))}">{body}{ws}</atem:invoke>'
        calls.append(rf"{grammar.literal(FC_OPEN)}{ws}{inv}{ws}{grammar.literal(FC_CLOSE)}")
    one = "(?:" + "|".join(calls) + ")"
    return (f"{ws}(?:{one}{ws})+" if many else f"{ws}{one}{ws}"), typed


class AtemXmlFormat(ToolFormat):
    name = "atem_xml"
    markers = MARKERS
    joins_documents = True

    def rewrite(self, text: str, eos: bool = False) -> str:
        return rewrite_atem_xml(text, eos=eos)

    def stream_rewriter(self):
        return AtemXmlCalls()

    def render(self, name: str, args: dict) -> str:
        params = "".join(_render_param(k, v) for k, v in args.items())
        return f'{FC_OPEN}\n<atem:invoke name="{_esc_attr(name)}">\n{params}{INVOKE_CLOSE}\n{FC_CLOSE}'

    def forced_render(self, name: str, args: dict) -> str:
        return self.render(name, args)

    def diagnose(self, inner: str) -> str | None:
        raw = inner or ""
        m = _INVOKE_OPEN_RE.search(raw)
        if not m:
            return 'the block has no <atem:invoke name="..."> opener'
        if INVOKE_CLOSE not in raw[m.end():]:
            return "the block is missing its </atem:invoke> closer"
        if atem_xml_calls(raw) is None:
            return 'a parameter is missing its <atem:parameter name="..."> opener or </atem:parameter> closer'
        return None

    def example(self, name: str, key: str | None = None) -> str:
        arg = f'\n<atem:parameter name="{_esc_attr(key)}">...</atem:parameter>' if key else ""
        return f'{FC_OPEN}\n<atem:invoke name="{_esc_attr(name)}">{arg}\n{INVOKE_CLOSE}\n{FC_CLOSE}'

    def forced_regex(self, tools: list[dict], allowed: list[str], many: bool, grammar):
        return forced_regex(tools, allowed, many=many, grammar=grammar)

    def open_call_name(self, open_text: str) -> str | None:
        if not open_text:
            return None
        m = _INVOKE_OPEN_RE.search(open_text)
        if m:
            return _unesc_attr(m.group(1)).strip() or None
        return super().open_call_name(open_text)


FORMAT = register(AtemXmlFormat())
