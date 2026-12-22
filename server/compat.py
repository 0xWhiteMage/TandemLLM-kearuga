"""The OpenAI request surface, one disposition per field, and the checks that go with it.

Silently ignoring a field a caller depends on is the worst answer a server can give: the client
cannot tell an ignored `n` or `logit_bias` from a model that happened to answer that way. So every
OpenAI field has exactly one of three dispositions here, and `tests/test_compat.py` pins the table,
so a field cannot be added -- or quietly dropped -- without the test saying so:

  * HONOURED -- the field works;
  * NEUTRAL  -- accepted, and by its own definition it does not change the output (`store`, a
    latency hint such as `prediction`, a label such as `metadata`); docs/server.md says so;
  * REFUSED  -- a 400 naming the field (for the values the engine cannot serve).

Fields that are not OpenAI's (the engine's own -- `top_k`, `min_p`, `repetition_penalty`,
`chat_template_kwargs`, ... -- and whatever else a client adds) are not refused: clients send
extensions for other servers, and a 400 for those would break them without helping anyone.

`tool_choice` lives here too: auto / none / required / a named function, checked against
the request's `tools`; since, required and a named function are also a constraint on the
answer (`tool_constraint`).
"""

from __future__ import annotations

from typing import NamedTuple

HONOURED, NEUTRAL, REFUSED = "honoured", "neutral", "refused"

CHAT_FIELDS = {
    "messages": HONOURED, "model": HONOURED, "stream": HONOURED, "stream_options": HONOURED,
    "max_tokens": HONOURED, "max_completion_tokens": HONOURED, "stop": HONOURED,
    "temperature": HONOURED, "top_p": HONOURED, "seed": HONOURED,
    "presence_penalty": HONOURED, "frequency_penalty": HONOURED, "logit_bias": HONOURED,
    "logprobs": HONOURED, "top_logprobs": HONOURED, "n": HONOURED,
    "tools": HONOURED, "tool_choice": HONOURED, "parallel_tool_calls": HONOURED,
    "reasoning_effort": HONOURED, "response_format": HONOURED,
    # a conversation label for the state cache (server/app.py::conversation_id); no identity
    "user": NEUTRAL, "metadata": NEUTRAL,
    "store": NEUTRAL, "service_tier": NEUTRAL, "prompt_cache_key": NEUTRAL,
    "safety_identifier": NEUTRAL,
    # Predicted outputs change latency, never the text: honouring it is a speed question
    "prediction": NEUTRAL,
    # text is the only modality; `["text"]` is accepted, anything else refused
    "modalities": HONOURED,
    "audio": REFUSED, "functions": REFUSED, "function_call": REFUSED,
    "web_search_options": REFUSED, "verbosity": REFUSED,
}

COMPLETION_FIELDS = {
    "prompt": HONOURED, "model": HONOURED, "stream": HONOURED, "stream_options": HONOURED,
    "max_tokens": HONOURED, "stop": HONOURED, "temperature": HONOURED, "top_p": HONOURED,
    "seed": HONOURED, "presence_penalty": HONOURED, "frequency_penalty": HONOURED,
    "logit_bias": HONOURED, "logprobs": HONOURED, "n": HONOURED,
    "user": NEUTRAL,
    # `best_of: 1` and `echo: false` are the defaults and accepted; anything else is refused
    "best_of": HONOURED, "echo": HONOURED, "suffix": REFUSED,
}

MAX_N = 16
MAX_TOP_LOGPROBS = 20
MAX_COMPLETION_LOGPROBS = 5


# A request the engine will not serve as asked: a 400 that names the field. The thinking read
# raises it too (server/api/refusal.py, ENG-413).
from server.api.refusal import Refusal  # noqa: E402,F401


def _int(body: dict, name: str, lo: int, hi: int, default: int) -> int:
    v = body.get(name)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise Refusal(name, f"{name} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


#: the roles a chat message may have; `developer` (OpenAI's newer name) is read as `system`
ROLES = ("system", "developer", "user", "assistant", "tool")


def _is_tool_response(content) -> bool:
    t = content.strip() if isinstance(content, str) else ""
    return t.startswith("<tool_response>") and t.endswith("</tool_response>")


def messages(body: dict, system_first: bool = True) -> list:
    """SRV-167 (UT1, 2026-10-06): the message list as the chat template can render it, or a 400
    that names it. Empty or missing messages, an unknown role, a list without a user message (only
    a system prompt) and a system message after the first used to reach the template, which
    raised, and the client got `500 internal_error` with the exception's text (and retried, as
    OpenAI clients do on a 5xx). Returns the list with `developer` read as `system` and a leading
    run of system messages joined into one (the template renders one system message, first).
    `system_first` False (the family's PromptSpec: a template that renders them where they stand):
    system and developer messages keep their place and role."""
    msgs = body.get("messages")
    if msgs is None:
        raise Refusal("messages", "messages is required")
    if not isinstance(msgs, list) or not msgs:
        raise Refusal("messages", "messages must be a non-empty list of messages")
    out: list = []
    user = False
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise Refusal(f"messages[{i}]", f"messages[{i}] must be an object with a role")
        role = m.get("role")
        if role not in ROLES:
            raise Refusal(f"messages[{i}].role",
                          f"messages[{i}].role must be one of {', '.join(ROLES)}, got {role!r}")
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise Refusal(f"messages[{i}].content",
                          f"messages[{i}].content must be a string or a list of parts")
        if content is None and role not in ("assistant",):
            raise Refusal(f"messages[{i}].content", f"messages[{i}].content is required")
        if role in ("system", "developer") and system_first:
            if any(o.get("role") != "system" for o in out):
                raise Refusal(f"messages[{i}]",
                              f"messages[{i}]: a {role} message must come before the "
                              f"conversation (this model reads one system prompt, first)")
            if out:                        # system + developer: one system prompt, in order
                prev = out[-1]
                out[-1] = dict(prev, content=_join(prev.get("content"), content))
                continue
            m = dict(m, role="system") if role == "developer" else m
        elif role == "user" and not _is_tool_response(content):
            user = True
        out.append(m)
    if not user:
        raise Refusal("messages", "messages must contain a user message (a system prompt alone, "
                                  "or only tool results, has nothing to answer)")
    return out


def _join(a, b):
    """Two system prompts' contents as one: text joined by a blank line; parts concatenated."""
    if isinstance(a, str) and isinstance(b, str):
        return f"{a}\n\n{b}" if a and b else a or b
    parts = lambda c: c if isinstance(c, list) else [{"type": "text", "text": c or ""}]  # noqa: E731
    return parts(a) + parts(b)


def max_tokens(body: dict) -> None:
    """SRV-167: `max_tokens` and `max_completion_tokens` are positive integers (null: the server's
    default). A negative value used to be served as a one-token answer."""
    for name in ("max_tokens", "max_completion_tokens"):
        v = body.get(name)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise Refusal(name, f"{name} must be a positive integer, got {v!r}")


def prompt(body: dict) -> None:
    """SRV-167, the completion endpoint: `prompt` is a non-empty string (or a list whose first
    item is one, which is the item served)."""
    p = body.get("prompt")
    if isinstance(p, list) and p:
        p = p[0]
    if not isinstance(p, str) or not p:
        raise Refusal("prompt", "prompt must be a non-empty string")


def request_shape(body: dict, chat: bool, system_first: bool = True) -> None:
    """The request's own shape, before anything reads it: the messages (rewritten in place:
    `developer` as `system`, the leading system prompts as one, unless the family's template takes
    them where they stand: `system_first`) or the prompt, and the output limit. A Refusal names the
    field."""
    if not isinstance(body, dict):
        raise Refusal("body", "the request body must be a JSON object")
    if chat:
        body["messages"] = messages(body, system_first=system_first)
    else:
        prompt(body)
    max_tokens(body)


def check(body: dict, chat: bool, structured: bool = False) -> None:
    """Refuse what the engine cannot serve, naming the field. Everything else passes.
    `structured`: the server compiles constraints, so the JSON response formats work."""
    table = CHAT_FIELDS if chat else COMPLETION_FIELDS
    for name, disp in table.items():
        if disp == REFUSED and body.get(name) is not None:
            hint = {"functions": "; use tools", "function_call": "; use tool_choice"}.get(name, "")
            raise Refusal(name, f"{name} is not supported by this engine{hint}")
    n = _int(body, "n", 1, MAX_N, 1)
    if n > 1 and body.get("stream"):
        raise Refusal("n", "n > 1 is served for non-streamed requests only")
    rf = body.get("response_format")
    if rf is not None:
        kind = rf.get("type") if isinstance(rf, dict) else None
        ok = ("text", "json_object", "json_schema") if structured else ("text",)
        if kind not in ok:
            raise Refusal("response_format", f"response_format type {kind!r} is not supported "
                                             f"({', '.join(ok)})")
    if chat:
        mods = body.get("modalities")
        if mods is not None and list(mods) != ["text"]:
            raise Refusal("modalities", "text is the only modality this engine serves")
        lp = body.get("logprobs")
        if lp is not None and not isinstance(lp, bool):
            raise Refusal("logprobs", "logprobs must be true or false")
        _int(body, "top_logprobs", 0, MAX_TOP_LOGPROBS, 0)
        if body.get("top_logprobs") and not lp:
            raise Refusal("top_logprobs", "top_logprobs needs logprobs: true")
        ptc = body.get("parallel_tool_calls")
        if ptc is not None and not isinstance(ptc, bool):
            raise Refusal("parallel_tool_calls", "parallel_tool_calls must be true or false")
        tools_shape(body)
        tool_choice(body)
    else:
        _int(body, "logprobs", 0, MAX_COMPLETION_LOGPROBS, 0)
        if body.get("echo"):
            raise Refusal("echo", "echo is not supported by this engine")
        if _int(body, "best_of", 1, MAX_N, 1) not in (1, n):
            raise Refusal("best_of", "best_of must equal n: the engine returns every choice")


def json_answer(body: dict) -> bool:
    """SRV-169: the request asks for a JSON answer (`response_format` json_object or
    json_schema), the one shape whose content a client parses whole."""
    rf = body.get("response_format")
    return isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")


def client_formats(spec: str | None = None) -> dict:
    """`QWEN38_CLIENT_REASONING` (`kind=format,...`) as {client kind: format}; an unknown format
    is left out (the server starts, and that client keeps the server's format)."""
    if spec is None:
        from engine.settings import SETTINGS as _S
        spec = _S.get("CLIENT_REASONING")
    out = {}
    for part in (spec or "").split(","):
        kind, _, fmt = part.partition("=")
        if kind.strip() and fmt.strip() in ("tags", "reasoning_content", "both"):
            out[kind.strip()] = fmt.strip()
    return out


def answer_format(body: dict, fmt: str, json_constrained: bool, client_kind: str | None = None,
                  per_client: dict | None = None) -> str:
    """SRV-169 (UT1, 2026-10-06): where the reasoning goes for this request. A JSON answer's
    content is parsed whole (`json.loads(message.content)`, the SDKs' structured-output helpers),
    and with the `tags` default it opened with `<think>...</think>`; so a constrained JSON answer
    whose client did not name a `reasoning_format` gets `reasoning_content` (the thinking in its
    own field, the content the JSON alone). A client's own `reasoning_format` always wins.

    SRV-193 (FX2's live check, 2026-10-06): a client kind can get its own format when it names
    none and the server's is `tags` (`per_client`, `QWEN38_CLIENT_REASONING`, `*` for every other
    kind; default since SRV-245 every kind -> `reasoning_content`). Open WebUI 0.11.3 folds `<think>` blocks after the fact: the piece
    that carries `</think>` reaches its live view raw, as the text of a new message item, and stays
    there until the round's stream ends (15 of 70 page scans of a long agent chat showed a literal
    `</think>`). Its `reasoning_content` path has no tag to show."""
    if json_constrained and not body.get("reasoning_format") and fmt in ("tags", "both"):
        return "reasoning_content"
    if not body.get("reasoning_format") and fmt == "tags" and client_kind:
        per = client_formats() if per_client is None else per_client
        return per.get(client_kind, per.get("*", fmt))
    return fmt


#: SRV-245: the client kinds that are plain API callers (server/ledger.py `client_of`): no
#: reasoning display of their own, so a state line in `content` becomes part of their answer
PLAIN_CLIENTS = ("openai-sdk", "curl", "other")


def top_logprobs(body: dict, chat: bool) -> int | None:
    """None when the request did not ask for log-probabilities, else how many alternatives."""
    if chat:
        return int(body.get("top_logprobs") or 0) if body.get("logprobs") else None
    lp = body.get("logprobs")
    return None if lp is None else int(lp)


def tools_shape(body: dict) -> None:
    """`tools` is a list of tool objects: `{"type": "function", "function": {"name": ...,
    "parameters": {...}}}`, or the flat `{"name": ..., "parameters": {...}}` the chat template also
    reads. Anything else used to reach the template and come back as an error frame with a
    traceback in the log (NP1's night pass, 2026-10-04: a fixture file's whole document sent as
    `tools`); now it is a 400 that names the field and the item."""
    tools = body.get("tools")
    if tools is None:
        return
    if not isinstance(tools, list):
        raise Refusal("tools", f"tools must be a list of tool objects, got {type(tools).__name__}")
    for i, t in enumerate(tools):
        if not isinstance(t, dict):
            raise Refusal("tools", f"tools[{i}] must be an object, got {type(t).__name__}")
        fn = t.get("function", t) if "function" in t else t
        where = f"tools[{i}].function" if "function" in t else f"tools[{i}]"
        if not isinstance(fn, dict):
            raise Refusal("tools", f"{where} must be an object, got {type(fn).__name__}")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise Refusal("tools", f"{where}.name must be a non-empty string")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise Refusal("tools", f"{where}.parameters must be a JSON Schema object, "
                                   f"got {type(params).__name__}")


def tool_names(body: dict) -> list[str]:
    out = []
    for t in body.get("tools") or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            out.append(fn["name"])
    return out


def tool_choice(body: dict) -> tuple[str, str | None]:
    """`(mode, name)`: auto / none / required / named, validated against the request's tools."""
    tc = body.get("tool_choice")
    if tc is None or tc == "auto":
        return "auto", None
    if tc == "none":
        return "none", None
    names = tool_names(body)
    if tc == "required":
        if not names:
            raise Refusal("tool_choice", "tool_choice required needs tools")
        return "required", None
    if isinstance(tc, dict) and tc.get("type") == "function" and isinstance(tc.get("function"),
                                                                              dict):
        name = tc["function"].get("name")
        if not isinstance(name, str) or name not in names:
            raise Refusal("tool_choice", f"tool_choice names {name!r}, which is not in tools")
        return "named", name
    raise Refusal("tool_choice", "tool_choice must be auto, none, required or "
                                 '{"type": "function", "function": {"name": ...}}')


def directive(mode: str, name: str | None) -> str | None:
    """The prompt-level enforcement: the sentence the system turn ends with, or None."""
    if mode == "required":
        return "You must call at least one of the functions above in this reply."
    if mode == "named":
        return f"You must call the function {name} in this reply."
    return None


def logit_bias(body: dict, vocab: int) -> dict[int, float] | None:
    """`{token id: bias}` from OpenAI's `{"id": value}`, ids in the vocabulary, values in
    [-100, 100]; None when absent or empty."""
    raw = body.get("logit_bias")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise Refusal("logit_bias", "logit_bias must map token ids to numbers")
    out: dict[int, float] = {}
    for k, v in raw.items():
        try:
            tid = int(k)
        except (TypeError, ValueError):
            raise Refusal("logit_bias", f"logit_bias key {k!r} is not a token id") from None
        if not 0 <= tid < vocab:
            raise Refusal("logit_bias", f"logit_bias token id {tid} is outside the vocabulary")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not -100 <= v <= 100:
            raise Refusal("logit_bias", f"logit_bias value for {tid} must be in [-100, 100]")
        if v:
            out[tid] = float(v)
    return out or None


def structured_pattern(body: dict, *, edges: bool | None = None) -> str | None:
    """The regex a request constrains its answer to, or None.

    `response_format` `json_object` (any object, nested three deep) or `json_schema`; or the
    engine's own `structured_outputs` field: `{"regex": ...}`, `{"choice": [...]}`,
    `{"json": <schema>}`. One constraint a request. The document alone: with tools offered,
    `answer_constraint` joins it with the calls (SRV-619).
    """
    from engine import grammar
    rf = body.get("response_format")
    kind = rf.get("type") if isinstance(rf, dict) else None
    so = body.get("structured_outputs")
    # A JSON document served alone carries no whitespace at its edges: a model can park there
    # otherwise, and the padded value still parses (`grammar.schema_pattern`). When joined with a
    # call branch, the edges stay so `calls_or_document` has an open first token (SRV-619).
    if edges is None:
        edges = bool(body.get("tools")) and body.get("tool_choice") != "none"
    if so is not None and kind in ("json_object", "json_schema"):
        raise Refusal("structured_outputs", "one constraint a request: response_format or "
                                            "structured_outputs")
    try:
        if kind == "json_object":
            pattern = grammar.json_object_regex(3, edges=edges)
        elif kind == "json_schema":
            js = rf.get("json_schema")
            schema = js.get("schema") if isinstance(js, dict) else None
            if not isinstance(schema, dict):
                raise Refusal("response_format", "json_schema needs json_schema.schema")
            pattern = grammar.schema_pattern(schema, edges=edges)
        elif so is not None:
            if not isinstance(so, dict) or len(so) != 1:
                raise Refusal("structured_outputs", 'structured_outputs is one of {"regex": ...}, '
                                                    '{"choice": [...]}, {"json": <schema>}')
            (k, v), = so.items()
            if k == "regex" and isinstance(v, str):
                pattern = v
            elif k == "choice" and isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                pattern = "(?:" + "|".join(grammar.literal(x) for x in v) + ")"
            elif k == "json" and isinstance(v, dict):
                pattern = grammar.schema_pattern(v, edges=edges)
            else:
                raise Refusal("structured_outputs", f"structured_outputs.{k} is not supported")
        else:
            return None
    except grammar.GrammarError as exc:
        raise Refusal("structured_outputs" if so is not None else "response_format", str(exc))
    return pattern


def constraint_field(body: dict) -> str:
    """The field a request's constraint came in, for the 400 that names it."""
    return "structured_outputs" if body.get("structured_outputs") is not None else "response_format"


def tool_constraint(body: dict, fmt=None, allowed: list | None = None,
                    wrapper: tuple = ()) -> tuple[str, dict] | None:
    """`tool_choice` required or a named function, enforced -- the answer (after the
    reasoning) as tool calls only, in the model's own format: an allowed function (the named one,
    or any tool for required), the schema's parameters with the required ones present, and typed
    values. One call, unless the request says `parallel_tool_calls: true`: a model forced to call
    when it meant to answer in words otherwise opens call after call (37 in the run).
    Returns (regex, the parameters written as JSON literals per function), or None for auto and
    none. `fmt`: the model's own form (a `ToolFormat` or its name, server/api/toolformats; the default
    form for None), whose constraint this is (SRV-689). `allowed`: the functions the calls may name
    in place of the request's `tool_choice` (engine-ext-v1 3.2, SET_CONSTRAINT scope tool_args).
    `wrapper`: the family's call wrapper (`ServeSpec.call_wrapper`, ENG-472), around the calls."""
    from engine import grammar
    if allowed is None:
        mode, name = tool_choice(body)
        if mode not in ("required", "named") or not body.get("tools"):
            return None
        allowed = [name] if mode == "named" else tool_names(body)
    else:
        mode = "SET_CONSTRAINT tool_args"
    try:
        from server.api import toolformats
        _call_schemas(body["tools"], allowed, grammar)
        pat, typed = _forced_regex(toolformats.resolve(fmt), body["tools"], allowed,
                                   body.get("parallel_tool_calls") is True, grammar)
    except grammar.GrammarError as exc:
        raise Refusal("tools", f"tool_choice {mode}: {exc}")
    return in_wrapper(pat, wrapper, grammar), typed


def _call_schemas(tools: list, allowed: list, grammar) -> None:
    """The schemas a call constraint reads (each form's `forced_regex`), where they stopped it with a TypeError, a
    500 (ENG-581): a function's `parameters.properties` that is not an object, or, beside it, a `required` that is
    no collection of names (null, a number, a list holding objects). Now a GrammarError, the caller's 400 on
    `tools`; every shape that was served (a `required` string or list of numbers among them) still is. Only the
    functions the calls may name are read, as there, and of two functions of one name the last, as there."""
    by_name = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            by_name[fn["name"]] = fn.get("parameters") or {}
    for name in allowed:
        params = by_name.get(name) if isinstance(name, str) else None
        if not isinstance(params, dict):
            continue
        props = params.get("properties")
        if not props:
            continue
        if not isinstance(props, dict):
            raise grammar.GrammarError(f"function {name!r}: parameters.properties must be an object, "
                                       f"got {type(props).__name__}")
        try:
            set(params.get("required", []))             # what forced_regex makes of it
        except TypeError:
            raise grammar.GrammarError(f"function {name!r}: parameters.required must be a list of "
                                       f"parameter names") from None


#: what a form's `forced_regex` raised on a parameter's value schema that schema_regex cannot read (a nested
#: `properties` list, a nested `required` null, `minItems` a word), below the level `_call_schemas` checks
_UNREADABLE = (TypeError, AttributeError, KeyError, IndexError, ValueError)


def _forced_regex(form, tools: list, allowed: list, many: bool, grammar) -> tuple[str, dict]:
    """`form.forced_regex`, with a schema it cannot read as a GrammarError that names the function, the caller's 400
    on `tools` where it was a 500 (ENG-581). Only that failure is read again, one function at a time."""
    try:
        return form.forced_regex(tools, allowed, many=many, grammar=grammar)
    except grammar.GrammarError:
        raise
    except _UNREADABLE as exc:
        for name in allowed:
            try:
                form.forced_regex(tools, [name], many=False, grammar=grammar)
            except grammar.GrammarError:
                raise
            except _UNREADABLE as one:
                raise grammar.GrammarError(f"function {name!r}: a parameter's schema cannot be read "
                                           f"({type(one).__name__}: {one})") from None
        raise grammar.GrammarError(f"a tool's parameters cannot be read ({type(exc).__name__}: {exc})") from None


def in_wrapper(pattern: str, wrapper: tuple, grammar) -> str:
    """ENG-472: the calls with the tags the family's model writes around a turn's calls (`ServeSpec.call_wrapper`,
    an opener and a closer its tokenizer leaves out of the text): each may come, so the language without them is
    the pattern's own; no wrapper, the pattern as it is."""
    if not wrapper:
        return pattern
    opener, closer = wrapper
    ws = grammar._S
    return rf"(?:{ws}{grammar.literal(opener)})?{pattern}(?:{grammar.literal(closer)}{ws})?"


def forced_markers(form, wrapper: tuple = ()) -> tuple:
    """The tags a forced constraint lets the model write as its own ids: its form's (SRV-689) and the family's call
    wrapper (ENG-472)."""
    return tuple(form.markers) + tuple(wrapper)


class Answer(NamedTuple):
    """The answer's constraint: its regex, the field it came from (`rec.constrained`), the
    parameters written as JSON literals per function, and whether a tool-call branch sits beside
    a document (`parts`, the two apart: the model picks the branch, `engine/grammar.Grammar`), and
    `markers`: the tags the vocabulary lets the model write as its own ids (a calls branch's call
    markers, SRV-619; a forced form's own tags, SRV-689)."""
    pattern: str
    kind: str                       # "response_format" | "tool_choice"
    types: dict | None
    calls: bool
    parts: tuple[str, str] | None = None
    markers: tuple = ()


def answer_constraint(body: dict, chat: bool = True, xml_calls: bool | None = None,
                      fmt=None, wrapper: tuple = (), opens_reasoning: bool = False) -> Answer | None:
    """The constraint on the answer (after the reasoning), or None.

    `tool_choice` required or named: the calls (`tool_constraint`), a document asked for beside
    them checked and left out (the turn calls). No tools, or `tool_choice` none: the document
    (`structured_pattern`). SRV-619: tools under auto with a document: either, as one
    automaton -- the calls in the model's own form (ENG-581: the form's `forced_regex`, the one
    `required` uses, inside the family's call wrapper; any offered function, more than one unless
    `parallel_tool_calls` is false) or the document alone, the branch the model's own first answer
    token picks (a call's start: the calls; anything else: the document), so an agent loop that asks for its
    final answer as JSON keeps its tools. `xml_calls`: None reads the form's `joins_documents`;
    false (a form without a call constraint of its own, Pythonic): the 400. `fmt`: the model's own form (a
    `ToolFormat` or its name, server/api/toolformats), whose calls and markers both paths take.
    `wrapper`: the family's call wrapper (`ServeSpec.call_wrapper`, ENG-472) around the calls.
    `opens_reasoning`: the model may open its own reasoning block with its first answer token
    (`ReasoningSpec.opens_itself` with thinking not off: Flint). That `<think>` id is in neither
    language, so a row whose argmax it is picks the document and masks every call: the joined
    request is the 400 (ENG-581). The calls alone and the document alone are unchanged.
    """
    from engine import grammar
    from server.api import toolformats
    form = toolformats.resolve(fmt)
    join_calls = bool(chat and body.get("tools") and body.get("tool_choice") != "none")
    doc = structured_pattern(body, edges=join_calls)
    forced = tool_constraint(body, form, wrapper=wrapper) if chat else None
    if forced is not None:
        return Answer(forced[0], "tool_choice", forced[1] or None, bool(form.markers),
                      markers=forced_markers(form, wrapper))
    if doc is None:
        return None
    if not chat or not body.get("tools") or tool_choice(body)[0] == "none":
        return Answer(doc, "response_format", None, False)
    if not (form.joins_documents if xml_calls is None else xml_calls):
        raise Refusal("tools", "structured outputs with tools are not served in this model's "
                               "tool-call format; send tool_choice none or no tools")
    if opens_reasoning:
        raise Refusal("tools", "structured outputs with tools need thinking off on this model, which "
                               "opens its own reasoning block; turn thinking off, or send tool_choice "
                               "none or no tools")
    # the flat `{"name": ..., "parameters": ...}` form read as a function tool
    fns = [t if "function" in t else {"type": "function", "function": t} for t in body["tools"]]
    names = [t["function"]["name"] for t in fns]
    try:
        _call_schemas(fns, names, grammar)
        calls, typed = _forced_regex(form, fns, names, body.get("parallel_tool_calls") is not False, grammar)
        calls = in_wrapper(calls, wrapper, grammar)
    except grammar.GrammarError as exc:
        raise Refusal("tools", f"structured outputs with tools: {exc}")
    # the XML form has no tags of its own (`form.markers` empty): its call markers, as before ENG-581
    markers = (tuple(form.markers) or grammar.CALL_MARKERS) + tuple(wrapper)
    return Answer(grammar.calls_or_document(calls, doc), "response_format", typed or None, True,
                  (calls, doc), markers=markers)



# ------------------------------------------------------- engine-ext-v1 3.2: the SET_CONSTRAINT act

#: the field a refusal of the extension's constraint names (a strict act's 400)
ACT_PARAM = "SET_CONSTRAINT"
#: the act's limits (ENG-458). SP4 asks with the engine's turn taken, so the act's constraint is
#: compiled there, where a client's is compiled before the queue; the automaton's own bound
#: (engine/grammar.py, 20,000 states) holds as well. `bias_ids` is OpenAI's own limit.
ACT_LIMITS = {"regex_chars": 8192, "choices": 256, "choice_chars": 1024, "schema_bytes": 65536,
              "bias_ids": 300}


class ActRefused(Refusal):
    """A SET_CONSTRAINT act the engine does not carry out, and why. `counted`: the constraint is
    wrong in itself (an error of the extension's at_request); false when it gave way to the
    request's own constraint or to the engine's switch."""

    def __init__(self, message: str, counted: bool = True):
        super().__init__(ACT_PARAM, message)
        self.counted = counted


class ActConstraint(NamedTuple):
    """A SET_CONSTRAINT the engine carries out: the answer's constraint (`answer`, and `grammar`
    once compiled) or the logit bias (`bias`, None when every value is 0), and `same_as`: the
    request fields that ask the engine for the same constraint."""
    kind: str
    scope: str | None
    answer: Answer | None
    grammar: object
    bias: dict | None
    same_as: dict


def act_constraint(c: dict, body: dict, chat: bool, vocab: int, fmt=None, structured: bool = True,
                   own: str | None = None, taken=(), compile=None, wrapper: tuple = (),
                   opens_reasoning: bool = False) -> ActConstraint:
    """SET_CONSTRAINT (`c`: kind, value, scope, strict, the act's shape checked by server/ext.py)
    through the request path's own functions, as if the request had sent `same_as`: a regex, a
    choice list or a JSON schema is `structured_outputs` (`answer_constraint`, the calls beside it
    under tools offered, SRV-619), scope `tool_args` the forced calls of `tool_choice` to the
    functions named (`tool_constraint`), a logit bias `logit_bias`. `own`: the field of the
    request's own constraint (response_format, structured_outputs, tool_choice), which wins; a
    logit_bias of the request's own wins over the act's. `taken`: the families ("grammar",
    "bias") an earlier act of this request set. `compile(answer)` builds the grammar (a
    GrammarError is a refusal). `wrapper`: the family's call wrapper around forced calls (ENG-472).
    `opens_reasoning`: `answer_constraint`'s (ENG-581): beside tools under auto the act is refused.
    Raises ActRefused."""
    from engine import grammar
    kind, value, scope = c.get("kind"), c.get("value"), c.get("scope")
    family = "bias" if kind == "logit_bias" else "grammar"
    if family in taken:
        raise ActRefused(f"one {'logit bias' if family == 'bias' else 'grammar'} a request: an "
                         f"earlier SET_CONSTRAINT set it")
    lim = ACT_LIMITS
    if kind == "logit_bias":
        if scope is not None:
            raise ActRefused("logit_bias takes no scope: it acts on every token, as the "
                             "request's logit_bias does")
        if not isinstance(value, dict):
            raise ActRefused("logit_bias maps token ids to numbers")
        if len(value) > lim["bias_ids"]:
            raise ActRefused(f"logit_bias names {len(value)} token ids; the limit is "
                             f"{lim['bias_ids']}")
        if logit_bias(body, vocab) is not None:
            raise ActRefused("the request has its own logit_bias, which wins", counted=False)
        try:
            bias = logit_bias({"logit_bias": value}, vocab)
        except Refusal as exc:
            raise ActRefused(str(exc)) from None
        return ActConstraint(kind, None, None, None, bias, {"logit_bias": value})
    if not structured:
        raise ActRefused("structured outputs are off on this engine (--no-structured-outputs)",
                         counted=False)
    if own is not None:
        raise ActRefused(f"the request has its own constraint ({own}), which wins", counted=False)
    from server.api import toolformats
    form = toolformats.resolve(fmt)
    try:
        if scope == "tool_args":
            if kind != "choice":
                raise ActRefused("scope tool_args takes kind choice: the functions the answer "
                                 "calls")
            if not chat or not body.get("tools"):
                raise ActRefused("scope tool_args needs a chat request that offers tools")
            if tool_choice(body)[0] == "none":
                raise ActRefused("the request's tool_choice is none, which wins", counted=False)
            offered = tool_names(body)
            if not isinstance(value, list) or not value or not all(
                    isinstance(x, str) and x in offered for x in value):
                raise ActRefused(f"scope tool_args takes a list of the offered functions "
                                 f"({', '.join(offered)})")
            names = list(dict.fromkeys(value))
            forced = tool_constraint(body, form, allowed=names, wrapper=wrapper)
            answer = Answer(forced[0], "tool_choice", forced[1] or None, bool(form.markers),
                            markers=forced_markers(form, wrapper))
            same = ({"tool_choice": {"type": "function", "function": {"name": names[0]}}}
                    if len(names) == 1 else {"tool_choice": "required"}
                    if set(names) == set(offered) else {})
        else:
            if kind == "regex":
                if not isinstance(value, str):
                    raise ActRefused("regex is a string")
                if len(value) > lim["regex_chars"]:
                    raise ActRefused(f"the regex has {len(value)} characters; the limit is "
                                     f"{lim['regex_chars']}")
                so = {"regex": value}
            elif kind == "choice":
                if not isinstance(value, list) or not value or not all(isinstance(x, str)
                                                                       for x in value):
                    raise ActRefused("choice is a non-empty list of strings")
                if len(value) > lim["choices"] or max(map(len, value)) > lim["choice_chars"]:
                    raise ActRefused(f"choice holds at most {lim['choices']} strings of at most "
                                     f"{lim['choice_chars']} characters")
                so = {"choice": value}
            elif kind == "json_schema":
                if not isinstance(value, dict):
                    raise ActRefused("json_schema is a JSON schema (an object)")
                import json
                size = len(json.dumps(value).encode())
                if size > lim["schema_bytes"]:
                    raise ActRefused(f"the schema is {size} bytes as JSON; the limit is "
                                     f"{lim['schema_bytes']}")
                so = {"json": value}
            else:
                raise ActRefused(f"kind {kind!r} is not one of regex, choice, json_schema, "
                                 f"logit_bias")
            same = {"structured_outputs": so}
            answer = answer_constraint(dict(body, **same), chat, fmt=form, wrapper=wrapper,
                                       opens_reasoning=opens_reasoning)
        gram = compile(answer) if compile is not None else None
    except ActRefused:
        raise
    except Refusal as exc:
        raise ActRefused(str(exc)) from None
    except grammar.GrammarError as exc:
        raise ActRefused(str(exc)) from None
    return ActConstraint(kind, scope or "answer", answer, gram, None, same)
