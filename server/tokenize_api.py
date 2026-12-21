"""`POST /v1/tokenize`: exact token counts with the model's own chat template (SRV-347).

    {"model"?, "messages"?, "tools"?, "text"?, "ids"?}  ->  {"tokens": n, "parts": {"system", "tools",
                                                             "messages"}, "ids"?: [...]}

The Context panel splits a chat's context by part; chatd counts what it adds itself (the system
prompt, the tool schemas, attachments) here, so the split adds up to what the engine reads. The
count is the prompt a real request with the same messages and tools would get, rendered the same
way (server/app.py `build_prompt(body, count=True)`: the host tokenizer, nothing on the GPU), so
`tokens` equals that request's `prompt_tokens`. The parts are differences of renders: `tools` is
the prompt with the tools less the prompt without, `system` the system messages over an empty user
turn less the empty turn alone, `messages` the rest. `text` counts a bare string, as
`/v1/completions` tokenizes its `prompt`.

`"ids": true` also returns the token ids (SPD-249): the chat prompt's, or the text's as
`/v1/completions` reads it. A client that sends a rendered chat prompt to `/v1/completions` proves
with them that the engine reads the same ids as the chat endpoint would (tools/parallel_card.py).

Open like `/v1/models` (it reads nothing but what it is sent), and rate-limited like the library:
240 a minute from one address.
"""

from __future__ import annotations

import collections
import threading
import time

RATE_PER_MIN = 240
MAX_MESSAGES = 4096
_hits: dict = collections.defaultdict(collections.deque)
_lock = threading.Lock()


def allowed(who: str, now: float | None = None) -> bool:
    now = time.monotonic() if now is None else now
    with _lock:
        q = _hits[who]
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= RATE_PER_MIN:
            return False
        q.append(now)
        return True


def count(body: dict, count_fn, encode_text, ids_fn=None, text_ids=None, *,
          include_tokens: bool = True) -> dict:
    """`count_fn(body) -> int`: the prompt length of a chat body; `encode_text(str) -> int`. With `"ids": true`
    in the body, `ids_fn(body) -> list` (a chat body's prompt ids) and `text_ids(str) -> list` give the ids too.
    `include_tokens=True` (`/v1/tokenize`) returns both `tokens` and `count`; `include_tokens=False` (root
    `/tokenize`, vLLM/RealMark compatibility) omits integer `tokens` so clients evaluating
    `body.get("count", len(body.get("tokens") or []))` never call `len()` on an int."""
    want = body.get("ids") is True
    if want and (ids_fn is None or text_ids is None):
        raise ValueError("ids are not served here")
    for flag in ("add_generation_prompt", "continue_final_message"):
        if flag in body and not isinstance(body[flag], bool):
            raise ValueError(f"{flag} must be a boolean")
    if body.get("add_generation_prompt") is True and body.get("continue_final_message") is True:
        raise ValueError("add_generation_prompt and continue_final_message cannot both be true")
    if isinstance(body.get("text"), str) and "messages" not in body:
        if want:
            ids = [int(t) for t in text_ids(body["text"])]
            n = len(ids)
            out = {"count": n, "parts": {"system": 0, "tools": 0, "messages": n}, "ids": ids}
            if include_tokens:
                out = {"tokens": n, **out}
            return out
        n = int(encode_text(body["text"]))
        out = {"count": n, "parts": {"system": 0, "tools": 0, "messages": n}}
        if include_tokens:
            out = {"tokens": n, **out}
        return out
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError("messages must be a non-empty list (or send `text`)")
    tools = body.get("tools") or None
    base = {k: body[k] for k in ("chat_template_kwargs", "add_generation_prompt", "continue_final_message")
            if k in body}
    total = int(count_fn({**base, "messages": messages, **({"tools": tools} if tools else {})}))
    bare = int(count_fn({**base, "messages": messages})) if tools else total
    system = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system",
                                                                                 "developer")]
    sys_n = 0
    if system:
        empty = [{"role": "user", "content": ""}]
        sys_base = {k: base[k] for k in ("chat_template_kwargs",) if k in base}
        sys_n = max(0, int(count_fn({**sys_base, "messages": system + empty}))
                    - int(count_fn({**sys_base, "messages": empty})))
    tools_n = max(0, total - bare)
    out = {"count": total,
           "parts": {"system": sys_n, "tools": tools_n,
                     "messages": max(0, total - tools_n - sys_n)}}
    if include_tokens:
        out = {"tokens": total, **out}
    if want:
        out["ids"] = [int(t) for t in ids_fn({**base, "messages": messages, **({"tools": tools} if tools else {})})]
    return out


def handle(handler, body, count_fn, encode_text, ids_fn=None, text_ids=None, *,
           include_tokens: bool = True) -> None:
    who = handler.headers.get("X-Real-IP") or (handler.client_address or ("",))[0]
    if not allowed(who):
        return handler._json(429, {"error": {"type": "rate_limited",
                                             "message": f"at most {RATE_PER_MIN} a minute"}},
                             extra_headers=(("Retry-After", "60"),))
    if not isinstance(body, dict):
        return handler._json(400, {"error": {"type": "invalid_request_error",
                                             "message": "the body must be a JSON object"}})
    try:
        out = count(body, count_fn, encode_text, ids_fn, text_ids, include_tokens=include_tokens)
    except Exception as exc:                                       # noqa: BLE001
        # a body the template cannot render (a jinja error, a bad role) is the client's
        return handler._json(400, {"error": {"type": "invalid_request_error",
                                             "message": f"{type(exc).__name__}: "
                                                        f"{str(exc)[:300]}"}})
    return handler._json(200, out)
