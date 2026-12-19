"""Muse Glimmer 1.5 tokenizer adapter and recipient-channel streaming automaton.

Muse Glimmer 1.5 emits multi-channel assistant turns framed by special control tokens:
  `<|start|>` (200022), `<|message|>` (200023), `<|eom|>` (200007, non-stop),
  `<|eot|>` (200008, stop), `<|end_of_text|>` (200001, stop).

Generation prompt ends with `<|start|>assistant`; the model then writes one or more messages:
  ` to=self<|message|>...<|eom|>`                 -> private reasoning (`<think>...</think>`)
  `<|start|>assistant to=commentary<|message|>...<|eom|>` -> user-visible intermediate prose (NEVER tool calls)
  `<|start|>assistant to=<tool><|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>`
  `<|start|>assistant to=user<|message|>...<|eot|>`       -> final user answer (NEVER tool calls)

This adapter:
1. Runs an exact incremental token-level recipient automaton (`MuseGlimmerDetokenizer`) that never
   assumes `to=self` is one token, never corrupts literal `<think>` in user prompts, and never allows
   `<atem:...>` inside `self`, `commentary`, or `user` channels to be misinterpreted as tool calls.
2. Normalizes OpenAI chat histories before calling `chat_template.jinja`:
   - deserializes string `tool_call.function.arguments` into a `dict` (validating mapping type);
   - resolves missing `role="tool"` `name` from matching prior `tool_call_id` (or `"tool"` fallback);
   - clamps unsupported effort words (`off`/`none` -> `low`) and supports `response_format` forwarding.
3. Works with both HuggingFace `AutoTokenizer` and lightweight `tokenizers.Tokenizer` + `jinja2`
   (for CPU test environments without `transformers`).
"""

from __future__ import annotations

import json
import os
import re

from server.stream import CLOSE_THINK, OPEN_THINK, REPLACEMENT

START_TAG = "<|start|>"
MESSAGE_TAG = "<|message|>"
EOM_TAG = "<|eom|>"
EOT_TAG = "<|eot|>"
BOS_TAG = "<|begin_of_text|>"
EOS_TEXT_TAG = "<|end_of_text|>"
PATCH_TAG = "<|patch|>"
VIDEO_TAG = "<|video|>"

SELF_OPEN = " to=self<|message|>"
USER_OPEN = " to=user<|message|>"
EMPTY_SELF_PREFIX = " to=self<|message|><|eom|><|start|>assistant"
FORCED_CLOSE_USER = "<|eom|><|start|>assistant to=user<|message|>"

_RECIPIENT_RE = re.compile(r"to=([^\s<]+)")
_VALID_EFFORTS = frozenset(("low", "medium", "high", "xhigh"))
_NON_TOOL_RECIPIENTS = frozenset(("self", "commentary", "user"))


def _stable_utf8(text: str) -> str:
    i = len(text)
    while i and text[i - 1] == REPLACEMENT:
        i -= 1
    return text[:i]


def forced_close_for(tool_name: str | None = None) -> str:
    """State-aware forced closure when a `ThinkBudget` expires inside `to=self`."""
    if tool_name:
        clean = str(tool_name).replace("\r", " ").replace("\n", " ").strip()
        if clean:
            return f"{EOM_TAG}{START_TAG}assistant to={clean}{MESSAGE_TAG}"
    return FORCED_CLOSE_USER


class MuseGlimmerDetokenizer:
    """Stateful token-level recipient-channel automaton implementing `server/stream.py`'s `Detokenizer`.

    Tracks states over exact token IDs:
      - `header_start`: right after generation prompt `<|start|>assistant` (expects ` to=<rec><|message|>`)
      - `idle`: after `<|eom|>` / `<|eot|>` (expects `<|start|>`)
      - `header`: inside `<|start|>...<|message|>`
      - `self`: reasoning body -> wrapped in `<think>...</think>`
      - `commentary` / `user`: prose body (non-tool channel)
      - `tool`: tool-call body (ATEM-eligible)

    When `frame_non_tool=True`, `commentary` and `user` channels preserve their explicit channel markers
    only for `AtemXmlCalls` isolation; by default (`frame_non_tool=False`), `push()` emits clean text +
    `<think>...</think>` while `push_segments()` returns exact `(channel, text)` tuples with zero sentinel
    leakage.
    """

    def __init__(
        self,
        tok,
        special_ids: dict[str, int | None],
        skip_special_tokens: bool = True,
        in_think: bool = False,
        expect_initial_header: bool = True,
    ):
        self._tok = tok
        self._skip = bool(skip_special_tokens)
        self._id_start = special_ids.get("start")
        self._id_msg = special_ids.get("message")
        self._id_eom = special_ids.get("eom")
        self._id_eot = special_ids.get("eot")
        self._id_eos = special_ids.get("eos")
        self._idx = 0
        self._init_state = "self" if in_think else ("header_start" if expect_initial_header else "idle")
        self._state = self._init_state
        self._header_ids: list[int] = []
        self._utf8_ids: list[int] = []
        self._utf8_sent = 0
        self._recipient: str | None = "self" if in_think else None
        self._seen_any_content = False

    @property
    def active_channel(self) -> str | None:
        return self._recipient if self._state in ("self", "commentary", "user", "tool") else None

    def _raw_decode(self, ids: list[int], skip_special: bool | None = None) -> str:
        if not ids:
            return ""
        sk = self._skip if skip_special is None else skip_special
        return self._tok.decode(ids, skip_special_tokens=sk)

    def _drain_utf8(self, flush: bool = False) -> str:
        if not self._utf8_ids:
            return ""
        raw = self._raw_decode(self._utf8_ids, skip_special=self._skip)
        if flush:
            piece = raw[self._utf8_sent:]
            self._utf8_ids.clear()
            self._utf8_sent = 0
            return piece
        stable = _stable_utf8(raw)
        piece = stable[self._utf8_sent:]
        if len(stable) == len(raw):
            self._utf8_ids.clear()
            self._utf8_sent = 0
        else:
            self._utf8_sent = len(stable)
        return piece

    def _resolve_header(self) -> tuple[str, str]:
        """Parse accumulated header tokens into `(state, recipient)`."""
        text = self._raw_decode(self._header_ids, skip_special=False)
        self._header_ids.clear()
        m = _RECIPIENT_RE.search(text)
        rec = m.group(1) if m else "user"
        self._recipient = rec
        if rec == "self":
            return "self", rec
        if rec == "commentary":
            return "commentary", rec
        if rec == "user":
            return "user", rec
        return "tool", rec

    def push_segments(self, ids: list[int], *, flush: bool = False) -> list[tuple[str, str]]:
        """Advance on `ids` and return exact `(channel, text)` segments (`self` | `commentary` | `user` | `tool`)."""
        segs: list[tuple[str, str]] = []

        def emit(ch: str, txt: str) -> None:
            if not txt:
                return
            if segs and segs[-1][0] == ch:
                segs[-1] = (ch, segs[-1][1] + txt)
            else:
                segs.append((ch, txt))

        if len(ids) < self._idx:
            self._idx = 0
            self._state = self._init_state
            self._header_ids.clear()
            self._utf8_ids.clear()
            self._utf8_sent = 0
            self._recipient = "self" if self._init_state == "self" else None

        for raw_t in ids[self._idx:]:
            t = int(raw_t)
            st = self._state

            if st in ("header_start", "header"):
                if t == self._id_msg:
                    new_st, _ = self._resolve_header()
                    self._state = new_st
                    continue
                if t == self._id_start:
                    self._header_ids.clear()
                    self._state = "header"
                    continue
                if t in (self._id_eom, self._id_eot, self._id_eos):
                    self._header_ids.clear()
                    self._recipient = None
                    self._state = "idle"
                    continue
                self._header_ids.append(t)
                # Detect unframed output at stream start (no `to=` prefix possible).
                # Under constrained `tool_choice="required"` / named function / calls-or-document,
                # grammar forces raw `<atem:function_calls>` from token 0 without a `to=` header;
                # route that unframed `<atem:` stream to `"tool"`, while keeping explicitly framed
                # `to=user<|message|>` / `to=commentary<|message|>` strictly isolated as `"plain"`.
                if st == "header_start":
                    htxt = self._raw_decode(self._header_ids, skip_special=False)
                    s = htxt.lstrip()
                    if s and not (s.startswith("to=") or "to=".startswith(s[:3])):
                        if s.startswith("<atem:"):
                            self._utf8_ids.extend(self._header_ids)
                            self._header_ids.clear()
                            self._recipient = "tool"
                            self._state = "tool"
                        elif not "<atem:".startswith(s):
                            # Unframed prose or JSON document: fall back cleanly to `user` channel.
                            self._utf8_ids.extend(self._header_ids)
                            self._header_ids.clear()
                            self._recipient = "user"
                            self._state = "user"
                continue

            if st == "idle":
                if t == self._id_start:
                    emit("user", self._drain_utf8(flush=True))
                    self._header_ids.clear()
                    self._state = "header"
                    continue
                if t in (self._id_eom, self._id_eot, self._id_eos):
                    emit("user", self._drain_utf8(flush=True))
                    continue
                if t == self._id_msg:
                    # Bare `<|message|>` without `<|start|>`: parse buffered tokens as header if they match `to=`.
                    self._header_ids.extend(self._utf8_ids)
                    self._utf8_ids.clear()
                    self._utf8_sent = 0
                    new_st, _ = self._resolve_header()
                    self._state = new_st
                    continue
                self._utf8_ids.append(t)
                continue

            # Active body states: "self", "commentary", "user", "tool"
            if t in (self._id_eom, self._id_eot, self._id_eos):
                emit(st, self._drain_utf8(flush=True))
                segs.append((f"end:{st}", ""))
                self._recipient = None
                self._state = "idle"
                continue
            if t == self._id_start:
                emit(st, self._drain_utf8(flush=True))
                segs.append((f"end:{st}", ""))
                self._recipient = None
                self._header_ids.clear()
                self._state = "header"
                continue
            self._utf8_ids.append(t)

        self._idx = len(ids)
        if self._state in ("self", "commentary", "user", "tool"):
            tail = self._drain_utf8(flush=flush)
            if tail:
                emit(self._state, tail)
        elif flush:
            if self._state == "header_start" and self._header_ids:
                # Truncated unframed output before `<|message|>`: emit as user prose rather than losing text
                # unless it was clearly a truncated channel header `to=...`.
                htxt = self._raw_decode(self._header_ids, skip_special=self._skip)
                self._header_ids.clear()
                if htxt and not htxt.lstrip().startswith("to="):
                    emit("user", htxt)
                self._state = "idle"
            elif self._state == "idle" and self._utf8_ids:
                emit("user", self._drain_utf8(flush=True))
        return segs

    def push(self, ids: list[int]) -> str:
        """Incremental string output compatible with `server/stream.py`'s `Detokenizer`."""
        return self._format_segments(self.push_segments(ids, flush=False))

    def flush(self, ids: list[int]) -> str:
        return self._format_segments(self.push_segments(ids, flush=True))

    def push_channels(self, ids: list[int]) -> list[tuple[str, str]]:
        """Return channel-isolated `(kind, text)` chunks (`think` | `plain` | `tool`) for `server/app.py`.

        `plain` carries `commentary` and `user` text so literal `<atem:...>` outside a tool recipient
        never reaches the tool-call parser; `think` carries `<think>...</think>` reasoning segments.
        """
        return self._to_channels(self.push_segments(ids, flush=False))

    def flush_channels(self, ids: list[int]) -> list[tuple[str, str]]:
        return self._to_channels(self.push_segments(ids, flush=True))

    def _to_channels(self, segs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []

        def add(kind: str, txt: str) -> None:
            if not txt:
                return
            if out and out[-1][0] == kind:
                out[-1] = (kind, out[-1][1] + txt)
            else:
                out.append((kind, txt))

        for ch, txt in segs:
            if ch == "self":
                if not getattr(self, "_think_open_emitted", False):
                    add("think", OPEN_THINK)
                    self._think_open_emitted = True
                add("think", txt)
            elif ch == "end:self":
                if getattr(self, "_think_open_emitted", False):
                    add("think", CLOSE_THINK)
                    self._think_open_emitted = False
            elif ch in ("commentary", "user"):
                add("plain", txt)
            elif ch == "tool":
                add("tool", txt)
        return out

    def _format_segments(self, segs: list[tuple[str, str]]) -> str:
        return "".join(txt for _, txt in self._to_channels(segs))


class MuseThinkBudget:
    """Multi-`self` recipient-channel `ThinkBudget` for Muse Glimmer 1.5.

    Counts tokens cumulatively across ALL `to=self` blocks in a single turn (e.g. `self -> commentary ->
    tool -> self -> user`) without requiring edits to `engine/spec.py` (preserving `GOLDEN_V2`).
    """

    def __init__(
        self,
        tokenizer: "MuseGlimmerTokenizer",
        budget: int = 0,
        phrase: str | None = None,
        arms: dict | None = None,
        watch=(),
        tool_name: str | None = None,
    ):
        from engine.spec import ThinkBudget
        self._tok = tokenizer
        self._ids = dict(tokenizer._channel_ids)
        self.budget = int(budget or 0)
        self.arms_cfg = arms or None
        self._watch0 = ThinkBudget._counts(watch)
        self.watch = self._watch0
        self.open_id: int | None = None
        self.end_id: int | None = self._ids.get("eom")
        self.open_text: tuple[int, ...] = ()
        self.end_text: tuple[int, ...] = ()
        close_phrase = phrase or forced_close_for(tool_name)
        enc = tokenizer(close_phrase, add_special_tokens=False)
        raw_ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
        self.close_ids = [int(t) for t in (raw_ids.view(-1).tolist() if hasattr(raw_ids, "view") else raw_ids)]
        self.n = 0
        self.inside = False
        self.done = False
        self.reason: str | None = None
        self.t_closed: float | None = None
        self.t_forced: float | None = None
        self._arms = None
        self._ch_state = "header_start"
        self._hdr: list[int] = []

    def rewatch(self, counts) -> None:
        from engine.spec import ThinkBudget
        self.watch = ThinkBudget._counts(self._watch0 + tuple(counts))

    def start(self, prompt_ids: list[int]) -> "MuseThinkBudget":
        from engine.spec import StallArms
        self.n, self.inside, self.done = 0, False, False
        self.reason = None
        self.t_closed = self.t_forced = None
        self._arms = StallArms(self.arms_cfg) if self.arms_cfg else None
        self._hdr = []
        tail_txt = self._tok._tok.decode([int(t) for t in prompt_ids[-8:]], skip_special_tokens=False)
        if tail_txt.endswith(SELF_OPEN):
            self._ch_state = "self"
            self.inside = True
        elif tail_txt.endswith(START_TAG + "assistant"):
            self._ch_state = "header_start"
            self.inside = False
        else:
            self._ch_state = "idle"
            self.inside = False
        return self

    def _step_state(self, t: int, st: str, hdr: list[int]) -> tuple[str, str]:
        id_start = self._ids.get("start")
        id_msg = self._ids.get("message")
        id_eom = self._ids.get("eom")
        id_eot = self._ids.get("eot")
        id_eos = self._ids.get("eos")
        if st in ("header_start", "header"):
            if t == id_msg:
                htxt = self._tok._tok.decode(hdr, skip_special_tokens=False)
                hdr.clear()
                m = _RECIPIENT_RE.search(htxt)
                rec = m.group(1) if m else "user"
                return ("self", "open") if rec == "self" else ("other", "out")
            if t == id_start:
                hdr.clear()
                return "header", "out"
            if t in (id_eom, id_eot, id_eos):
                hdr.clear()
                return "idle", "out"
            hdr.append(t)
            if st == "header_start":
                htxt = self._tok._tok.decode(hdr, skip_special_tokens=False).lstrip()
                if htxt and not (htxt.startswith("to=") or "to=".startswith(htxt[:3])):
                    hdr.clear()
                    return "other", "out"
            return st, "out"
        if st == "self":
            if t in (id_eom, id_eot, id_eos):
                return "idle", "close"
            if t == id_start:
                hdr.clear()
                return "header", "close"
            return "self", "in"
        # "idle" or "other"
        if t == id_start:
            hdr.clear()
            return "header", "out"
        if t in (id_eom, id_eot, id_eos):
            return "idle", "out"
        return st, "out"

    def observe(self, ids) -> None:
        import time
        for raw_t in ids:
            if self.done:
                return
            self._ch_state, move = self._step_state(int(raw_t), self._ch_state, self._hdr)
            if move == "open":
                self.inside = True
            elif move == "close":
                self.inside = False
                self.t_closed = time.perf_counter()
            elif move == "in":
                self.n += 1
                if self._arms is not None and self.reason is None:
                    self.reason = self._arms.feed(int(raw_t), self.n)

    def _ahead(self) -> tuple[int, ...]:
        caps = ((self.budget,) if self.budget else ()) + self.watch
        return tuple(c for c in caps if c > self.n)

    @property
    def room(self) -> int | None:
        if self.done or not self.inside:
            return None
        ahead = self._ahead()
        return min(ahead) - self.n if ahead else None

    def cut(self, ids) -> int | None:
        if self.done or not ids:
            return None
        ahead = self._ahead()
        arms = self._arms if self._arms is not None and self.reason is None else None
        if not ahead and arms is None:
            return None
        first = min(ahead) if ahead else None
        st, hdr, n = self._ch_state, list(self._hdr), self.n
        snap = arms.snapshot() if arms is not None else None
        try:
            for i, raw_t in enumerate(ids):
                t = int(raw_t)
                st, move = self._step_state(t, st, hdr)
                if move == "in":
                    n += 1
                    if first is not None and n >= first:
                        return i + 1
                    if arms is not None and arms.feed(t, n) is not None:
                        return i + 1
            return None
        finally:
            if snap is not None:
                arms.restore(snap)

    def closes_in(self, ids) -> bool:
        if not self.inside or self.done:
            return False
        st, hdr = self._ch_state, list(self._hdr)
        for raw_t in ids:
            st, move = self._step_state(int(raw_t), st, hdr)
            if move == "close":
                return True
        return False

    @property
    def share(self) -> float | None:
        return self._arms.share if self._arms is not None else None

    @property
    def hit(self) -> bool:
        if self.done or not self.inside:
            return False
        return bool(self.budget) and self.n >= self.budget


class _LiteTokenizerBackend:
    """Minimal HF-compatible backend over `tokenizers.Tokenizer` + `jinja2` for environments without `transformers`."""

    def __init__(self, path: str):
        from jinja2 import BaseLoader, Environment
        from tokenizers import Tokenizer as HFTokenizer

        self._rt = HFTokenizer.from_file(os.path.join(path, "tokenizer.json"))
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            tcfg = json.load(f)
        tpl_path = os.path.join(path, "chat_template.jinja")
        with open(tpl_path, encoding="utf-8") as f:
            tpl_src = f.read()
        # Strip HuggingFace `{% generation %}` / `{% endgeneration %}` assistant-mask markers for plain Jinja2.
        tpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_src)

        def _raise_exc(msg: str):
            raise ValueError(msg)

        env = Environment(loader=BaseLoader(), autoescape=False)
        env.globals["raise_exception"] = _raise_exc
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        self._tpl = env.from_string(tpl_src)

        self.bos_token = tcfg.get("bos_token") or BOS_TAG
        self.eos_token = tcfg.get("eos_token") or EOS_TEXT_TAG
        self.unk_token_id = None
        self.bos_token_id = self._rt.token_to_id(self.bos_token)
        self.eos_token_id = self._rt.token_to_id(self.eos_token)
        self.pad_token_id = self.eos_token_id
        self.added_tokens_decoder = {}
        self.all_special_tokens = []
        self.all_special_ids = []
        for sid, info in (tcfg.get("added_tokens_decoder") or {}).items():
            iid = int(sid)
            content = info.get("content", "")
            self.added_tokens_decoder[iid] = content
            if info.get("special"):
                self.all_special_tokens.append(content)
                self.all_special_ids.append(iid)

    def __len__(self) -> int:
        return int(self._rt.get_vocab_size())

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._rt.token_to_id(tokens)
        return [self._rt.token_to_id(t) for t in tokens]

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self._rt.id_to_token(ids)
        return [self._rt.id_to_token(int(i)) for i in ids]

    def encode(self, text: str, add_special_tokens: bool = True, **kw) -> list[int]:
        ids = list(self._rt.encode(text, add_special_tokens=False).ids)
        if add_special_tokens and self.bos_token_id is not None and (not ids or ids[0] != self.bos_token_id):
            ids = [int(self.bos_token_id)] + ids
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None, **kw):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            import torch
            val = torch.tensor([ids], dtype=torch.long)
        else:
            val = ids

        class _Enc(dict):
            @property
            def input_ids(self):
                return self["input_ids"]

        return _Enc(input_ids=val)

    def decode(self, ids, skip_special_tokens: bool = False, **kw) -> str:
        if isinstance(ids, int):
            seq = [ids]
        elif hasattr(ids, "tolist"):
            raw = ids.tolist()
            seq = [int(raw)] if isinstance(raw, int) else [int(x) for x in raw]
        else:
            seq = [int(x) for x in ids]
        return self._rt.decode(seq, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, tokenize: bool = False, return_tensors: str | None = None,
                            return_dict: bool = False, **kw):
        rendered = self._tpl.render(
            messages=messages,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **kw,
        )
        if not tokenize and not return_tensors and not return_dict:
            return rendered
        ids = self.encode(rendered, add_special_tokens=False)
        if return_tensors == "pt":
            import torch
            t = torch.tensor([ids], dtype=torch.long)
            if return_dict:
                return {"input_ids": t}
            return t
        if return_dict:
            return {"input_ids": ids}
        return ids


class MuseGlimmerTokenizer:
    """HF-compatible Muse Glimmer 1.5 tokenizer adapter preserving recipient-channel & ATEM contracts."""

    def __init__(self, tok):
        self._tok = tok
        self._channel_ids = self._resolve_channel_ids(tok)
        self._has_channel_ids = all(
            self._channel_ids[k] is not None for k in ("start", "message", "eom", "eot")
        )

    @staticmethod
    def _resolve_channel_ids(tok) -> dict[str, int | None]:
        fn = getattr(tok, "convert_tokens_to_ids", None)
        unk = getattr(tok, "unk_token_id", None)
        if not callable(fn):
            return {"bos": None, "eos": None, "eom": None, "eot": None, "start": None, "message": None, "patch": None}

        def one(tag: str) -> int | None:
            try:
                tid = fn(tag)
            except Exception:
                return None
            if not isinstance(tid, int) or tid < 0 or (unk is not None and tid == unk):
                return None
            return tid

        return {
            "bos": one(BOS_TAG),
            "eos": one(EOS_TEXT_TAG),
            "eom": one(EOM_TAG),
            "eot": one(EOT_TAG),
            "start": one(START_TAG),
            "message": one(MESSAGE_TAG),
            "patch": one(PATCH_TAG),
        }

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __len__(self) -> int:
        return len(self._tok)

    def template_marks(self):
        """User-turn marks `(start_id, user_role_ids, eot_id)` for server `_marks_of`."""
        s = self._channel_ids.get("start")
        e = self._channel_ids.get("eot")
        if s is None or e is None:
            return None
        role_ids = list(self._tok.encode("user" + MESSAGE_TAG, add_special_tokens=False))
        return (int(s), role_ids, int(e))

    def assistant_end_id(self) -> int | None:
        eot = self._channel_ids.get("eot")
        return int(eot) if eot is not None else None

    def make_detokenizer(self, skip_special_tokens: bool = True, in_think: bool = False) -> MuseGlimmerDetokenizer:
        return MuseGlimmerDetokenizer(
            self._tok,
            self._channel_ids,
            skip_special_tokens=skip_special_tokens,
            in_think=in_think,
        )

    def make_think_budget(
        self,
        budget: int = 0,
        phrase: str | None = None,
        arms: dict | None = None,
        watch=(),
        tool_name: str | None = None,
    ) -> MuseThinkBudget:
        return MuseThinkBudget(self, budget=budget, phrase=phrase, arms=arms, watch=watch, tool_name=tool_name)

    def count_reasoning_tokens(self, ids, prompt_ids=()) -> int:
        """Count generated tokens inside `to=self` channels (including multi-`self` turns)."""
        if not ids:
            return 0
        tb = MuseThinkBudget(self, budget=0)
        if prompt_ids:
            tb.start([int(t) for t in prompt_ids])
        tb.observe(ids)
        return int(tb.n)

    @staticmethod
    def _normalize_messages(messages):
        """Normalize OpenAI messages for Muse Glimmer 1.5's `chat_template.jinja`.

        - Ensures every `assistant.tool_calls[*].function.arguments` is a JSON `dict` (mapping).
        - Ensures every `role == 'tool'` message carries a resolvable `name` (falling back to prior
          matching `tool_call_id` or `'tool'`).
        """
        if not isinstance(messages, (list, tuple)):
            return messages
        call_id_to_name: dict[str, str] = {}
        out = []
        for msg in messages:
            if not isinstance(msg, dict):
                out.append(msg)
                continue
            role = msg.get("role")
            if role == "assistant" and isinstance(msg.get("tool_calls"), list):
                new_tcs = []
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, dict):
                        new_tcs.append(tc)
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        new_tcs.append(tc)
                        continue
                    name = str(fn.get("name") or "").strip()
                    if tc.get("id") and name:
                        call_id_to_name[str(tc["id"])] = name
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        raw = args.strip()
                        try:
                            parsed = json.loads(raw) if raw else {}
                        except ValueError:
                            parsed = {"_raw": args}
                        if not isinstance(parsed, dict):
                            parsed = {"value": parsed}
                        new_tcs.append({**tc, "function": {**fn, "arguments": parsed}})
                    elif not isinstance(args, dict):
                        new_tcs.append({**tc, "function": {**fn, "arguments": {} if args is None else {"value": args}}})
                    else:
                        new_tcs.append(tc)
                out.append({**msg, "tool_calls": new_tcs})
            elif role == "tool":
                if msg.get("name"):
                    out.append(msg)
                else:
                    tcid = str(msg.get("tool_call_id") or "")
                    resolved = call_id_to_name.get(tcid) or tcid or "tool"
                    out.append({**msg, "name": resolved})
            else:
                out.append(msg)
        return out

    @staticmethod
    def _map_exact_control_tag(text: str) -> str:
        """Map exact shared control sentinels (NEVER arbitrary prompt text!) to native Muse tokens."""
        if text == OPEN_THINK + CLOSE_THINK:
            return EMPTY_SELF_PREFIX
        if text == OPEN_THINK:
            return SELF_OPEN
        if text == CLOSE_THINK:
            return EOM_TAG
        return text

    def __call__(self, *args, **kwargs):
        if args and isinstance(args[0], str):
            args = (self._map_exact_control_tag(args[0]),) + args[1:]
        elif "text" in kwargs and isinstance(kwargs["text"], str):
            kwargs = {**kwargs, "text": self._map_exact_control_tag(kwargs["text"])}
        return self._tok(*args, **kwargs)

    def encode(self, text: str, *args, **kwargs):
        if isinstance(text, str):
            text = self._map_exact_control_tag(text)
        return self._tok.encode(text, *args, **kwargs)

    def apply_chat_template(self, messages, *args, **kwargs):
        kw = dict(kwargs)
        eff = kw.get("reasoning_effort")
        if kw.get("enable_thinking") is False or eff in ("off", "none"):
            kw["reasoning_effort"] = "low"
        elif eff is not None and eff not in _VALID_EFFORTS:
            kw["reasoning_effort"] = "low" if eff == "minimal" else ("xhigh" if eff == "max" else "xhigh")
        kw.pop("enable_thinking", None)
        # Validate optional response_format mapping before forwarding to Jinja.
        rf = kw.get("response_format")
        if rf is not None and not isinstance(rf, dict):
            kw.pop("response_format", None)
        return self._tok.apply_chat_template(self._normalize_messages(messages), *args, **kw)

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
        if self._has_channel_ids and skip_special_tokens and not kwargs:
            if isinstance(ids, int):
                seq = [ids]
            elif hasattr(ids, "tolist"):
                raw = ids.tolist()
                seq = [int(raw)] if isinstance(raw, int) else [int(x) for x in raw]
            else:
                seq = [int(x) for x in ids]
            det = self.make_detokenizer(skip_special_tokens=True)
            return det.flush(seq)
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens, **kwargs)

    def batch_decode(self, sequences, skip_special_tokens: bool = False, **kwargs) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]


def load_tokenizer(path: str) -> MuseGlimmerTokenizer:
    try:
        from transformers import AutoTokenizer
        return MuseGlimmerTokenizer(AutoTokenizer.from_pretrained(path))
    except ModuleNotFoundError:
        return MuseGlimmerTokenizer(_LiteTokenizerBackend(path))
