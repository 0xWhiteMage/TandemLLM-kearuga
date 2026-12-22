"""Structured outputs, on a CPU: the automaton, the masks, and the loop under a constraint.

  * the regex engine accepts exactly what Python's `re.fullmatch` accepts, over random strings;
  * a code point range becomes UTF-8 byte sequences that cover it exactly (brute force);
  * a JSON schema compiles to a language that holds its valid instances -- compact or indented --
    and none of the invalid ones;
  * a state's token mask is exactly the brute-force walk of every token's bytes;
  * in the served loop a constrained greedy request decodes to the same tokens with no drafter, a
    chain and a tree (drafting the unconstrained continuation, so the mask is where drafts die),
    and every answer that ends is in the language;
  * reasoning is not constrained; the closing tag starts the constraint;
  * through the handler: json_schema, json_object, a choice list and a regex give answers in their
    languages on both transports; a bad schema and a constraint the vocabulary cannot write are
    400s that say so; `--no-structured-outputs` refuses as before;
  * SRV-619, SRV-620: a document with tools under auto is the calls or the document alone (the
    language, the call markers' own ids, the handler on both transports); tool_choice none is the
    document, required the calls; the model's own first answer token picks the branch (the
    product automaton's sides, the row's argmax, exact under speculation);
  * ENG-581: the same in the arg-key form (Flint with thinking off; Hy4-flash with its `<tool_calls>`
    wrapper): its own calls beside the document, the sides, the pick with the form's tags and the
    wrapper as the model's ids, exact under speculation, the handler on both transports; Pythonic
    keeps the 400, and so does Flint with thinking on (its own `<think>` opener is in neither
    branch); whitespace first stays open only beside a JSON document; a tool schema the calls
    cannot read is a 400, not a 500.

Run: python tests/test_grammar.py
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import sys

for _k in ("NORM", "GDN", "HEAD", "ATTN", "GDNBLOCK", "GDNTREE", "GDNPRE"):
    os.environ.setdefault(f"QWEN38_FUSED_{_k}", "0")
os.environ.setdefault("QWEN38_TREE_CHAIN_DELEGATE", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import grammar as G  # noqa: E402
from server import app  # noqa: E402
from engine.models.adapter import ServeSpec  # noqa: E402
import test_compat as C  # noqa: E402

PATTERNS = [
    r"a|bc", r"(ab)*c?", r"[0-9]{2,4}", r"x[a-c]+y|z{0,2}", r"(?:ab|a)(?:bc|c)", r"[^ab]\d",
    r"\w+\s\w*", r"(a|b){3}", r"[a-e]{1,}q{2,}", r"\.[\]\\]", r"(?:[a-z]\d)?[A-Z]",
]


def _match(p, s):
    d = G.compile_regex(p)
    return bool(d.accept[d.walk(d.start, s.encode())])


def test_the_regex_engine_agrees_with_python():
    rng = random.Random(3)
    alphabet = "abcxyzqAZ019 .]\\\t"
    n = 0
    for p in PATTERNS:
        d = G.compile_regex(p)
        py = re.compile(p)
        for _ in range(400):
            s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 6)))
            want = py.fullmatch(s) is not None
            got = bool(d.accept[d.walk(d.start, s.encode())])
            assert got == want, (p, s, got, want)
            n += 1
    for bad in ("(a", "a{3,2}", "a*?", "(?=a)", "\\q", "[a", "^a"):
        try:
            G.compile_regex(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except G.GrammarError:
            pass
    return f"{len(PATTERNS)} patterns x 400 random strings == re.fullmatch; 7 bad patterns refused"


def test_utf8_ranges_cover_exactly():
    rng = random.Random(5)
    for _ in range(60):
        a = rng.choice([0, 0x7F, 0x80, 0x7FF, 0x800, 0xFFFF, 0x10000, rng.randint(0, 0x10FFFF)])
        b = min(0x10FFFF, a + rng.choice([0, 1, 63, 64, 2047, 70000]))
        seqs = G.utf8_sequences(a, b)
        for cp in list(range(max(0, a - 3), a + 4)) + list(range(b - 3, b + 4)) + \
                [rng.randint(a, b) for _ in range(50)]:
            if cp < 0 or cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
                continue
            enc = chr(cp).encode()
            hit = any(len(s) == len(enc) and all(x <= y <= z for (x, z), y in zip(s, enc))
                      for s in seqs)
            assert hit == (a <= cp <= b), (hex(a), hex(b), hex(cp))
    d = G.compile_regex("[^a]")
    for ch in ("é", "🤦", "中", "\x7f"):
        assert d.accept[d.walk(0, ch.encode())], ch
    half = "🤦".encode()[:2]
    assert d.walk(0, half) != d.dead and not d.accept[d.walk(0, half)], "half a character is a live prefix"
    return "60 random ranges, boundaries and samples; half a 4-byte character is live, not accepting"


SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "age": {"type": "integer"},
    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    "city": {"enum": ["Berlin", "Paris"]}, "ok": {"type": "boolean"},
    "score": {"type": "number"}, "extra": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/p"}]}},
    "required": ["name", "age"], "$defs": {"p": {"type": "object", "properties": {
        "x": {"type": "integer"}}, "required": ["x"]}}}


def test_a_schema_holds_its_instances_and_nothing_else():
    d = G.compile_regex(G.WS + G.schema_regex(SCHEMA) + G.WS)
    good = [{"name": "Ann", "age": 31}, {"name": "Ann", "age": -2, "city": "Paris"},
            {"name": "a\"b\\u00e9", "age": 0, "tags": ["x", "y"], "ok": True, "score": 1.5e-3,
             "extra": {"x": 4}},
            {"name": "Ünïcødé 🙂", "age": 7, "extra": None}]
    bad = [{"age": 31}, {"name": "Ann"}, {"name": "Ann", "age": 1.5},
           {"name": "Ann", "age": 1, "city": "Rome"}, {"name": "Ann", "age": 1, "tags": ["a"] * 4},
           {"name": "Ann", "age": 1, "unknown": 1}, {"age": 1, "name": "Ann"},
           {"name": "Ann", "age": 1, "extra": {"y": 1}}]
    for inst in good:
        for text in (json.dumps(inst), json.dumps(inst, indent=2), json.dumps(inst, ensure_ascii=False)):
            assert d.accept[d.walk(0, text.encode())], text
    for inst in bad:
        assert not d.accept[d.walk(0, json.dumps(inst).encode())], inst
    for bad_schema in ({"type": "object", "properties": {"a": {"$ref": "#/$defs/a"}},
                        "$defs": {"a": {"$ref": "#/$defs/a"}}}, {"type": "tuple"}, [1]):
        try:
            G.schema_regex(bad_schema)
            raise AssertionError(f"{bad_schema} must be refused")
        except G.GrammarError:
            pass
    obj = G.compile_regex(G.json_object_regex(3))
    for text in ('{}', '{"a": [1, {"b": null}], "c": "d"}', ' {"a":1} '):
        assert obj.accept[obj.walk(0, text.encode())], text
    for text in ('[]', '"x"', '{"a": 1', '{"a": [[[[1]]]]}'):
        assert not obj.accept[obj.walk(0, text.encode())], text
    return (f"{len(good)} instances x 3 spellings in, {len(bad)} out; a $ref cycle and an unknown "
            f"type refused; json_object: {obj.states} states")


def _toy_vocab():
    rng = random.Random(9)
    toks = [bytes([b]) for b in range(32, 127)] + [None]          # the last one: special
    for _ in range(300):
        toks.append("".join(rng.choice('{}":, abc123') for _ in range(rng.randint(2, 5))).encode())
    toks += ["é".encode(), "é".encode()[:1], "é".encode()[1:]]
    return G.Vocab(toks, len(toks) + 3), toks


def test_a_mask_is_the_brute_force_walk():
    v, toks = _toy_vocab()
    d = G.compile_regex(r'\{"a": ?[0-9]+(, ?"b": ?"[a-cé]*")?\}')
    for state in range(d.states):
        m = v.mask(d, state)
        for i, b in enumerate(toks):
            want = b is not None and d.walk(state, b) != d.dead
            assert m[i] == want, (state, i, b)
        assert not m[len(toks):].any(), "ids past the tokenizer are never allowed"
    return f"{d.states} states x {len(toks)} tokens, split UTF-8 tokens included"


# ------------------------------------------------------------------ the loop under a constraint

class TreeOracle(C.TreeOracle):
    pass


def _grammar(pattern):
    return G.Grammar(pattern, G.Vocab.from_tokenizer(C.Tok(), 97))


def _run(pattern, drafter=None, tree=False, n=40, in_think=False, prompt=None, bias=None):
    C.serve(drafter, tree=tree)
    cons = G.Constraint(_grammar(pattern), {C.EOS}, "cpu", think_end=90, in_think=in_think)
    pen = cons
    if bias:
        from engine.penalty import PenaltySpec, PenaltyState
        pen = G.LogitChain([PenaltyState(PenaltySpec(bias=bias), 97, "cpu"), cons])
    return list(app.generate_stream(torch.tensor(prompt or C.PROMPT), n, {C.EOS}, pen=pen))


LANG = r'\{"k": "[a-z]{2,6}", "n": [0-9]{1,3}\}'


def test_a_constrained_request_is_exact_under_speculation():
    free = C._run(n=40)
    ref = _run(LANG)
    text = C.Tok().decode(ref)
    assert re.fullmatch(LANG, text) and ref[-1] == C.EOS, (text, ref[-3:])
    runs, took = {}, {}
    for label, dr, tree in (("chain, free drafts", C.Oracle(free), False),
                            ("chain, constrained drafts", C.Oracle(ref), False),
                            ("tree, free drafts", C.TreeOracle(free), True),
                            ("tree, constrained drafts", C.TreeOracle(ref), True)):
        runs[label] = _run(LANG, dr, tree)
        took[label] = C._accepted()
    bad = {k: v for k, v in runs.items() if v != ref}
    assert not bad, f"differs from the drafter-less constrained run {ref}: {bad}"
    assert took["chain, constrained drafts"] and took["tree, constrained drafts"], took
    return f"{text!r}: 4 speculative runs == no drafter; drafts accepted {took}"


def test_reasoning_is_not_constrained():
    # a prompt that ends inside the reasoning block: nothing is masked until the closing token
    # (id 90 here) -- a forced close is exactly that token -- and then the language starts
    cons = G.Constraint(_grammar(LANG), {C.EOS}, "cpu", think_end=90, in_think=True)
    cons.seed([1, 2])
    row = torch.zeros(97)
    cons.apply_single(row)
    assert torch.isfinite(row).all(), "inside the reasoning every token is allowed"
    lg = torch.zeros(3, 97)
    cons.apply_chain(lg, [5, 90])
    assert torch.isfinite(lg[:2]).all() and not torch.isfinite(lg[2]).all()
    assert torch.isfinite(lg[2][(ord("{") - 32) % 96]), "after the close, the answer opens with {"
    cons.commit([5, 90])
    assert not cons.thinking
    return "rows before the close are free, the row after it is the language's first state"


def test_the_impossible_state_fails_loudly():
    g = _grammar("é")                         # no token of the toy vocabulary writes 0xC3
    try:
        g.mask(g.dfa.start, frozenset({C.EOS}), "cpu")
        raise AssertionError("an empty mask must raise")
    except G.GrammarError as exc:
        assert "no legal token" in str(exc)
    return "a state no token can leave raises GrammarError"


def _ask(stream=False, **extra):
    C.serve()
    body = dict({"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 60,
                 "stream": stream}, **extra)
    head, raw = C.Req("/v1/chat/completions", body).response()
    if head.startswith("HTTP/1.1 200") and stream:
        ev = C._events(raw)
        text = "".join(c["delta"].get("content") or "" for e in ev for c in e["choices"])
        finish = [c["finish_reason"] for e in ev for c in e["choices"] if c["finish_reason"]]
        err = [e.get("error") for e in ev if e.get("error")]
        return head, text, finish[-1] if finish else None, err
    if head.startswith("HTTP/1.1 200"):
        c = json.loads(raw)["choices"][0]
        return head, c["message"]["content"], c["finish_reason"], []
    return head, raw, None, []


def test_the_handler_serves_every_constraint_form():
    schema = {"type": "object", "properties": {"k": {"type": "string", "maxLength": 4},
                                               "n": {"type": "integer"}}, "required": ["k", "n"]}
    forms = {
        "json_schema": ({"response_format": {"type": "json_schema",
                                             "json_schema": {"name": "s", "schema": schema}}},
                        lambda t: set(json.loads(t)) >= {"k", "n"}),
        "json_object": ({"response_format": {"type": "json_object"}},
                        lambda t: isinstance(json.loads(t), dict)),
        "choice": ({"structured_outputs": {"choice": ["red", "green", "blue"]}},
                   lambda t: t in ("red", "green", "blue")),
        "regex": ({"structured_outputs": {"regex": r"[0-9]{3}-[a-z]{2}"}},
                  lambda t: re.fullmatch(r"[0-9]{3}-[a-z]{2}", t)),
    }
    seen = {}
    for label, (extra, ok) in forms.items():
        for stream in (False, True):
            head, text, finish, err = _ask(stream, **extra)
            assert head.startswith("HTTP/1.1 200"), (label, head, text[:200])
            if finish == "stop":
                assert ok(text), (label, stream, text)
            else:
                assert finish == "length", (label, finish)
            seen[f"{label}/{'stream' if stream else 'json'}"] = finish
    return f"8 answers in their languages ({sorted(set(seen.values()))})"


def test_the_handler_refuses_what_it_cannot_serve():
    tools = [{"type": "function", "function": {"name": "f"}}]
    cases = [({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "x"}}}},
              "response_format"),
             ({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "x"}}},
               "tools": tools}, "response_format"),
             ({"structured_outputs": {"regex": "(a"}}, "structured_outputs"),
             ({"structured_outputs": {"grammar": "root ::= x"}}, "structured_outputs"),
             ({"structured_outputs": {"choice": ["a"]}, "response_format": {"type": "json_object"}},
              "structured_outputs")]
    for extra, param in cases:
        head, raw, _, _ = _ask(**extra)
        assert head.startswith("HTTP/1.1 400") and json.loads(raw)["error"]["param"] == param, \
            (extra, head, raw[:200])
    head, raw, _, _ = _ask(response_format={"type": "json_object"}, tools=tools, tool_choice="none")
    assert head.startswith("HTTP/1.1 200"), "tool_choice none takes the tools out of the request"
    # SRV-619, ENG-581: a form without a call constraint of its own (Pythonic) keeps the 400 with tools
    C.serve()
    app.STATE["spec"] = ServeSpec(tool_format="pythonic")
    head, raw = C.Req("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                              "response_format": {"type": "json_object"},
                                              "tools": tools}).response()
    assert head.startswith("HTTP/1.1 400") and json.loads(raw)["error"]["param"] == "tools", raw
    assert "not served in this model's tool-call format" in json.loads(raw)["error"]["message"], raw
    # a constraint the vocabulary cannot write: non-streamed, a 400 that names it; streamed, the
    # stream closes with finish_reason error and the reason
    head, raw, _, _ = _ask(structured_outputs={"regex": "é+"})
    assert head.startswith("HTTP/1.1 400") and "no legal token" in raw, (head, raw[:300])
    head, text, finish, err = _ask(True, structured_outputs={"regex": "é+"})
    assert finish == "error" and err and "no legal token" in err[0]["message"], (finish, err)
    C.serve()
    app.STATE["structured_outputs"] = False
    head, raw = C.Req("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                              "response_format": {"type": "json_object"}}).response()
    assert head.startswith("HTTP/1.1 400"), "--no-structured-outputs refuses as rc5 did"
    return f"{len(cases)} refusals by name; the impossible constraint on both transports; the flag off"


def test_the_handler_refuses_a_schema_the_calls_cannot_read():
    # ENG-581's review: `parameters.properties` a list passes compat.check, and every form's calls constraint
    # stopped on it with a TypeError: a 500 `internal_error`. Now the 400 on `tools`, on both transports; the
    # request without a constraint is served as before
    # A parameter's own value schema that schema_regex cannot read (a nested `properties` list) was a TypeError deep
    # in the build, a 500 on both forms; the arg-key form beside a document had answered the form's 400 before
    # ENG-581. Now the same 400 on `tools`, naming the function
    flat = [{"type": "function", "function": {"name": "f", "parameters": {"properties": ["a"]}}}]
    nested = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "u": {"type": "object", "properties": [1]}}}}}]
    seen = []
    for tools, says in ((flat, "parameters.properties must be an object"), (nested, "function 'f'")):
        for fmt in ("xml", "argkey"):
            for extra in ({"response_format": {"type": "json_object"}}, {"tool_choice": "required"}):
                for stream in (False, True):
                    C.serve()
                    app.STATE["spec"] = ServeSpec(tool_format=fmt)
                    head, raw = C.Req("/v1/chat/completions", dict({"messages": [{"role": "user", "content": "x"}],
                                                                   "tools": tools, "max_tokens": 4,
                                                                   "stream": stream}, **extra)).response()
                    assert head.startswith("HTTP/1.1 400"), (fmt, extra, stream, head, raw[:200])
                    err = json.loads(raw)["error"]
                    assert err["param"] == "tools" and says in err["message"], err
                    seen.append(fmt)
            C.serve()
            app.STATE["spec"] = ServeSpec(tool_format=fmt)
            head, raw = C.Req("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                                      "tools": tools, "max_tokens": 4}).response()
            assert head.startswith("HTTP/1.1 200"), (fmt, head, raw[:200])
    return (f"{len(seen)} 400s on tools (a top-level and a nested schema; xml, argkey; auto beside a document, "
            f"required; both transports); else 200")


def test_an_unconstrained_request_never_builds_a_vocabulary():
    C.serve()
    C.chat()
    assert "grammar_vocab" not in app.STATE, "a plain request must not pay for the constraint"
    return "no vocabulary, no grammar, the same processors"


def test_the_mask_cache_is_bounded_and_forgets_dropped_grammars():
    v, _ = _toy_vocab()
    old = G.MASK_CACHE
    G.MASK_CACHE = 5
    try:
        G._MASKS.clear()
        g = G.Grammar(r"[a-c]{8}", v)
        first = g.mask(0, frozenset(), "cpu")
        for s in range(1, 8):
            g.mask(s, frozenset(), "cpu")
        assert len(G._MASKS) == 5 and not g.cached(0, "cpu"), "the least recently used goes first"
        assert torch.equal(g.mask(0, frozenset(), "cpu"), first), "and comes back the same"
        G._GRAMMARS.clear()
        for i in range(3):
            G.grammar_for(f"x{i}", v, keep=2).mask(0, frozenset(), "cpu")
        live = {x.serial for x in G._GRAMMARS.values()}
        assert {k[0] for k in G._MASKS} - {g.serial} <= live, "a dropped grammar leaves no masks"
    finally:
        G.MASK_CACHE = old
        G._MASKS.clear()
        G._GRAMMARS.clear()
    return "5 masks kept of 8, LRU order; a grammar dropped from the cache takes its masks along"


def test_a_new_grammar_never_reads_a_freed_grammars_masks():
    """The masks were keyed by `id(grammar)`, and CPython hands a freed object's id to the next
    one: a grammar built after another was freed read its masks (a mask for a 97-token
    vocabulary on a 99-token one: `test_the_handler_forces_the_call` and two more failed in
    most runs on 0.12.2). Built and dropped in a loop, the ids repeat; the keys must not."""
    import gc
    G._MASKS.clear()
    G._GRAMMARS.clear()
    try:
        v, _ = _toy_vocab()
        seen_ids, serials = set(), set()
        reused = False
        for i in range(50):
            g = G.Grammar(r"[a-c]{4}" if i % 2 else r"[ab]{3}", v)
            reused |= id(g) in seen_ids
            seen_ids.add(id(g))
            assert g.serial not in serials
            serials.add(g.serial)
            want = g.vocab.mask(g.dfa, g.dfa.start)
            got = g.mask(g.dfa.start, frozenset(), "cpu").numpy()
            assert (got == want).all(), f"grammar {i} read another grammar's mask"
            del g
            gc.collect()
        return f"50 grammars, ids reused: {reused}, every mask its own"
    finally:
        G._MASKS.clear()
        G._GRAMMARS.clear()


def test_the_same_pattern_on_another_vocabulary_drops_the_old_masks():
    G._MASKS.clear()
    G._GRAMMARS.clear()
    try:
        v1, _ = _toy_vocab()
        v2, _ = _toy_vocab()
        g1 = G.grammar_for(r"[a-c]{4}", v1)
        g1.mask(g1.dfa.start, frozenset(), "cpu")
        g2 = G.grammar_for(r"[a-c]{4}", v2)
        assert g2 is not g1 and g2.vocab is v2
        assert not any(k[0] == g1.serial for k in G._MASKS), "the replaced grammar's masks left"
    finally:
        G._MASKS.clear()
        G._GRAMMARS.clear()


# ------------------------------------------------------------------ tool_choice as a mask

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
             "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
         {"type": "function", "function": {"name": "set", "parameters": {
             "type": "object", "properties": {"n": {"type": "integer"}, "mode": {"enum": ["a", "b"]},
                                              "tags": {"type": "array", "items": {"type": "string"}}},
             "required": ["n"]}}},
         {"type": "function", "function": {"name": "now"}}]


def test_the_closer_free_text_is_exactly_the_strings_without_it():
    d = G.compile_regex(G.avoiding("</parameter>"))
    rng = random.Random(1)
    for _ in range(20000):
        s = "".join(rng.choice("</parameter>xyz\n") for _ in range(rng.randint(0, 30)))
        if rng.random() < 0.2:
            cut = rng.randint(0, len(s))
            s = s[:cut] + rng.choice(["</parameter>", "</paramete", "<</parameter",
                                      "</param</parameter>"]) + s[cut:]
        assert bool(d.accept[d.walk(0, s.encode())]) == ("</parameter>" not in s), s
    return "20,000 random strings: accepted exactly when `</parameter>` is absent"


def test_the_tool_call_language():
    pat, typed = G.tool_call_regex(TOOLS, ["read_file", "set", "now"])
    assert typed == {"set": {"n", "tags"}}
    d = G.compile_regex(pat)
    ok = ["<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n"
          "</function>\n</tool_call>",
          "\n<tool_call>\n<function=set>\n<parameter=n>\n3\n</parameter>\n<parameter=mode>\nb\n"
          "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n"
          "</tool_call>",
          '<tool_call><function=set><parameter=n>-2</parameter><parameter=tags>["x", "y"]'
          "</parameter></function></tool_call>",
          "<tool_call>\n<function=read_file>\n<parameter=path>\na </par b\n</parameter>\n"
          "</function>\n</tool_call>"]
    bad = ["I will read it.<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n"
           "</parameter>\n</function>\n</tool_call>",
           "<tool_call>\n<function=write_file>\n</function>\n</tool_call>",
           "<tool_call>\n<function=set>\n<parameter=mode>\na\n</parameter>\n</function>\n"
           "</tool_call>",
           "<tool_call>\n<function=set>\n<parameter=n>\nthree\n</parameter>\n</function>\n"
           "</tool_call>",
           "<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n"
           "<parameter=mode>\na\n</parameter>\n</function>\n</tool_call>",
           "<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n</function>\n"
           "</tool_call> and then some text", ""]
    for t in ok:
        assert d.accept[d.walk(0, t.encode())], t
    for t in bad:
        assert not d.accept[d.walk(0, t.encode())], t
    one = G.compile_regex(G.tool_call_regex(TOOLS, ["now"], many=False)[0])
    two = "<tool_call><function=now></function></tool_call>"
    assert one.accept[one.walk(0, two.encode())] and not one.accept[one.walk(0, (two * 2).encode())]
    assert one.accept[one.walk(0, (two + "\n" * 8).encode())]
    assert one.walk(0, (two + "\n" * 9).encode()) == one.dead, "trailing whitespace is bounded"
    return (f"{len(ok)} calls in; prose first, an unknown function, a missing required parameter, "
            f"a mistyped integer, an undeclared parameter, trailing text and nothing at all out; "
            f"many=False: one call")


def test_the_tool_call_language_in_the_argkey_form():
    """SRV-689: tool_choice's calls in Flint's arg-key form, the values exactly as written; the
    form's tags may be the model's own ids, and the calls parse back to the arguments."""
    from server.api.toolcall import ToolCallBuffer
    from server.api.toolformats import argkey
    from server.api.toolformats.argkey import argkey_calls
    pat, typed = argkey.forced_regex(TOOLS, ["read_file", "set", "now"], grammar=G)
    assert typed == {"set": {"n", "tags"}}
    d = G.compile_regex(pat)
    ok = ["<tool_call>read_file<arg_key>path</arg_key><arg_value> /etc/hosts\n</arg_value></tool_call>",
          "<tool_call>set<arg_key>n</arg_key><arg_value>3</arg_value><arg_key>mode</arg_key>"
          "<arg_value>b</arg_value></tool_call>\n<tool_call>now</tool_call>",
          '<tool_call>set\n<arg_key>n</arg_key>\n<arg_value>-2</arg_value>\n<arg_key>tags</arg_key>'
          '<arg_value>["x", "y"]</arg_value>\n</tool_call>',
          "<tool_call>read_file<arg_key>path</arg_key><arg_value>a </arg b</arg_value></tool_call>"]
    bad = ["I will.<tool_call>read_file<arg_key>path</arg_key><arg_value>/x</arg_value></tool_call>",
           "<tool_call>write_file</tool_call>",
           "<tool_call>set<arg_key>mode</arg_key><arg_value>a</arg_value></tool_call>",
           "<tool_call>set<arg_key>n</arg_key><arg_value>three</arg_value></tool_call>",
           "<tool_call>read_file<arg_key>path</arg_key><arg_value>/x</arg_value><arg_key>mode"
           "</arg_key><arg_value>a</arg_value></tool_call>",
           "<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n</function>\n"
           "</tool_call>", ""]
    for t in ok:
        assert d.accept[d.walk(0, t.encode())], t
    for t in bad:
        assert not d.accept[d.walk(0, t.encode())], t
    b = ToolCallBuffer(types={"set": {"n": frozenset({"integer"})}}, fmt="argkey")
    b.feed(ok[0] + ok[1])
    b.finish(eos=True)
    got = [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in b.calls]
    assert got == [("read_file", {"path": " /etc/hosts\n"}), ("set", {"n": 3, "mode": "b"}),
                   ("now", {})], got
    assert argkey_calls("now") == [{"name": "now", "arguments": {}}]
    assert set(argkey.MARKERS) >= {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_value>"}
    return f"{len(ok)} calls in, {len(bad)} out (the XML form among them); values exact"


# an enum only: the random model, free to add digits to an integer, never stops writing one
PICK = [{"type": "function", "function": {"name": "pick", "parameters": {
            "type": "object", "properties": {"color": {"enum": ["red", "green"]}},
            "required": ["color"]}}},
        {"type": "function", "function": {"name": "stop", "parameters": {
            "type": "object", "properties": {}}}}]


def test_the_tool_constraint_is_exact_under_speculation():
    # the random model, left a choice of whitespace between the tags, takes a space forever; a bias
    # against the space (id 0) walks it through the call -- and chains a bias before the mask
    pat, _ = G.tool_call_regex(PICK, ["pick"], many=False)
    free = C._run(n=120)
    ref = _run(pat, n=120, bias={0: -50.0})
    text = C.Tok().decode(ref)
    assert ref[-1] == C.EOS and re.fullmatch(r"[ \t\n\r]*<tool_call>.*</tool_call>[ \t\n\r]*",
                                             text), text
    runs = {label: _run(pat, dr, tree, n=120, bias={0: -50.0})
            for label, dr, tree in (("chain, free drafts", C.Oracle(free), False),
                                    ("chain, constrained drafts", C.Oracle(ref), False),
                                    ("tree, free drafts", C.TreeOracle(free), True),
                                    ("tree, constrained drafts", C.TreeOracle(ref), True))}
    bad = {k: v for k, v in runs.items() if v != ref}
    assert not bad, f"differs from the drafter-less run: {bad}"
    return f"{text!r}: no drafter, chain and tree agree"


def test_the_handler_forces_the_call():
    from server.api.toolcall import parse_tool_calls  # noqa: F401 -- the path under test
    seen = {}
    for label, extra, allowed in (("required", {"tool_choice": "required"}, {"pick", "stop"}),
                                  ("named", {"tool_choice": {"type": "function",
                                                             "function": {"name": "pick"}}},
                                   {"pick"}),
                                  ("many", {"tool_choice": "required", "parallel_tool_calls": True},
                                   {"pick", "stop"})):
        for stream in (False, True):
            C.serve()
            body = dict({"messages": [{"role": "user", "content": "hello there"}],
                         "max_tokens": 120, "stream": stream, "tools": PICK,
                         "logit_bias": {"0": -50}}, **extra)
            head, raw = C.Req("/v1/chat/completions", body).response()
            assert head.startswith("HTTP/1.1 200"), (label, head, raw[:200])
            if stream:
                ev = C._events(raw)
                names = [d["function"]["name"] for e in ev for c in e["choices"]
                         for d in (c["delta"].get("tool_calls") or []) if d.get("function", {}).get("name")]
                finish = [c["finish_reason"] for e in ev for c in e["choices"] if c["finish_reason"]][-1]
                args = None
            else:
                c = json.loads(raw)["choices"][0]
                names = [t["function"]["name"] for t in c["message"].get("tool_calls") or []]
                finish = c["finish_reason"]
                args = [json.loads(t["function"]["arguments"]) for t in c["message"].get("tool_calls") or []]
            assert finish == "tool_calls", (label, stream, finish, raw[-300:])
            if finish == "tool_calls":
                assert names and set(names) <= allowed, (label, names)
                if label != "many":
                    assert len(names) == 1, ("one call unless parallel_tool_calls is true", names)
                for a in args or []:
                    if "color" in a:
                        assert a["color"] in ("red", "green"), a
            seen[f"{label}/{'stream' if stream else 'json'}"] = (finish, names)
    return f"{seen}"


# ------------------------------------------------------------------ SRV-619: calls or the document

SIG = {"type": "object", "properties": {"signal": {"enum": ["buy", "hold"]},
                                        "ok": {"type": "boolean"}},
       "required": ["signal", "ok"], "additionalProperties": False}
MARK = [{"type": "function", "function": {"name": "pick", "parameters": {
            "type": "object", "properties": {"color": {"enum": ["red", "green"]}},
            "required": ["color"]}}},
        {"type": "function", "function": {"name": "mark", "parameters": {
            "type": "object", "properties": {"level": {"enum": ["lo", "hi"]}},
            "required": ["level"]}}}]
JS = {"type": "json_schema", "json_schema": {"name": "sig", "strict": True, "schema": SIG}}


def _union(tools=TOOLS, rf=JS, **extra):
    a = C.compat.answer_constraint(dict({"messages": [], "tools": tools, "response_format": rf},
                                        **extra))
    return a, G.compile_regex(a.pattern)


def _in(d, text):
    return bool(d.accept[d.walk(d.start, text.encode())])


def test_the_calls_or_the_document_language():
    a, d = _union()
    assert a.kind == "response_format" and a.calls and a.types == {"set": {"n", "tags"}}, a
    call = ("<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n"
            "</function>\n</tool_call>")
    now = "<tool_call>\n<function=now>\n</function>\n</tool_call>"
    doc = '{"signal": "buy", "ok": true}'
    ok = [call, "\n\n" + call + "\n" + now, doc, "\n\n" + doc + "\n",
          '{\n  "signal": "hold",\n  "ok": false\n}']
    bad = ["```json\n" + doc + "\n```", "Here it is: " + doc, call + "\n" + doc, doc + "\n" + call,
           '{"signal": "sell", "ok": true}', '{"signal": "buy", "ok": true, "x": 1}',
           '{"ok": true, "signal": "buy"}', "I will call it.\n" + call, ""]
    for t in ok:
        assert _in(d, t), t
    for t in bad:
        assert not _in(d, t), t
    # one copy of the call language for many calls: the automaton is about the two parts' sum
    parts = (G.compile_regex(G.tool_call_regex(TOOLS, ["read_file", "set", "now"], many=False)[0])
             .states + G.compile_regex(G.WS + G.schema_regex(SIG) + G.WS).states)
    assert d.states <= parts + 16, (d.states, parts)
    _, one = _union(parallel_tool_calls=False)
    assert _in(one, call) and _in(one, doc) and not _in(one, call + "\n" + now)
    jo, dj = _union(rf={"type": "json_object"})
    assert jo.calls and _in(dj, call) and _in(dj, '{"any": [1, {"x": null}]}')
    assert not _in(dj, "[1, 2]") and not _in(dj, "```json\n{}\n```")
    return (f"{len(ok)} in (a call, two, the document compact and indented), {len(bad)} out "
            f"(fences, prose, a call and the document, enum, extra key, order, empty); "
            f"parallel false: one call; json_object: the same with any object")


def test_tool_choice_decides_the_branches():
    none, dn = _union(tool_choice="none")
    assert not none.calls and none.types is None and _in(dn, '{"signal": "buy", "ok": true}')
    assert not _in(dn, "<tool_call>\n<function=now>\n</function>\n</tool_call>")
    for tc in ("required", {"type": "function", "function": {"name": "now"}}):
        req, dr = _union(tool_choice=tc)
        assert req.kind == "tool_choice" and not req.calls
        assert _in(dr, "<tool_call>\n<function=now>\n</function>\n</tool_call>")
        assert not _in(dr, '{"signal": "buy", "ok": true}'), tc
    # the document is still checked: a bad schema is the 400 that names response_format
    try:
        _union(rf={"type": "json_schema", "json_schema": {"schema": {"type": "x"}}},
               tool_choice="required")
        raise AssertionError("a bad schema beside required must be refused")
    except C.compat.Refusal as exc:
        assert exc.param == "response_format", exc.param
    # the flat tool form is a function too; structured_outputs joins the calls the same way
    flat, df = _union(tools=[{"name": "now"}])
    assert flat.calls and _in(df, "<tool_call><function=now></function></tool_call>")
    so = C.compat.answer_constraint({"messages": [], "tools": TOOLS,
                                     "structured_outputs": {"choice": ["yes", "no"]}})
    ds = G.compile_regex(so.pattern)
    assert so.calls and _in(ds, "yes") and _in(ds, "<tool_call><function=now></function></tool_call>")
    # the completions endpoint has no tools: the document alone
    comp = C.compat.answer_constraint({"prompt": "x", "tools": TOOLS, "response_format": JS},
                                      chat=False)
    assert not comp.calls
    try:
        C.compat.answer_constraint({"messages": [], "tools": TOOLS, "response_format": JS},
                                   xml_calls=False)
        raise AssertionError("pythonic calls cannot be a branch")
    except C.compat.Refusal as exc:
        assert exc.param == "tools"
    return ("none: the document; required and named: the calls; a bad schema beside them a 400; "
            "flat tools, structured_outputs, completions, pythonic")


class MarkerTok(C.Tok):
    """The toy tokenizer with `<tool_call>` and `</tool_call>` as added ids 97 and 98, text in the
    answer as in Qwen's tokenizer."""

    added_tokens_decoder = {97: "<tool_call>", 98: "</tool_call>"}

    def __len__(self):
        return 99

    def convert_tokens_to_ids(self, text):
        return {"<tool_call>": 97, "</tool_call>": 98}.get(text, -1)

    def decode(self, seq, skip_special_tokens=True):
        return "".join(self.added_tokens_decoder[int(t)] if int(t) in self.added_tokens_decoder
                       else super(MarkerTok, self).decode([t], skip_special_tokens) for t in seq)


def test_the_call_markers_keep_their_own_ids():
    tok = MarkerTok()
    plain = G.Vocab.from_tokenizer(tok, 99)
    calls = G.Vocab.from_tokenizer(tok, 99, markers=G.CALL_MARKERS)
    assert plain.bytes[97] is None and plain.bytes[98] is None
    assert calls.bytes[97] == b"<tool_call>" and calls.bytes[98] == b"</tool_call>"
    assert calls.bytes[C.EOS] is None, "the end token stays special"
    a, _ = _union(tools=MARK)
    g = G.Grammar(a.pattern, calls)
    start = g.mask(g.dfa.start, frozenset({C.EOS}), "cpu")
    assert start[97] and not start[98] and start[(ord("{") - 32) % 96], "the call or the document"
    assert not G.Grammar(a.pattern, plain).mask(g.dfa.start, frozenset({C.EOS}), "cpu")[97]
    # a whole call written with the marker ids walks to an accepting state
    body = "<function=mark><parameter=level>hi</parameter></function>"
    ids = [97] + [(ord(c) - 32) % 96 for c in body] + [98]
    cons = G.Constraint(g, {C.EOS}, "cpu")
    cons.commit(ids)
    assert g.dfa.accept[cons.state], "the markers' bytes are the language's"
    return "plain vocabulary: the markers masked (as before); the calls vocabulary: their own ids"


BRANCHES: list = []


def _answer(stream, spec=None, state=None, **extra):
    C.serve()
    if spec is not None:
        app.STATE["spec"] = spec                 # the family's ServeSpec (serve() clears STATE)
    app.STATE.update(state or {})
    body = dict({"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 120,
                 "stream": stream}, **extra)
    real = getattr(G.Grammar, "branch", None)

    def branch(self, *a, **k):
        BRANCHES.append(real(self, *a, **k))
        return BRANCHES[-1]

    BRANCHES.clear()
    if real is not None:
        G.Grammar.branch = branch
    try:
        head, raw = C.Req("/v1/chat/completions", body).response()
    finally:
        if real is not None:
            G.Grammar.branch = real
    assert head.startswith("HTTP/1.1 200"), (head, raw[:300])
    if stream:
        ev = C._events(raw)
        content = "".join(c["delta"].get("content") or "" for e in ev for c in e["choices"])
        names = [d["function"]["name"] for e in ev for c in e["choices"]
                 for d in (c["delta"].get("tool_calls") or []) if d.get("function", {}).get("name")]
        finish = [c["finish_reason"] for e in ev for c in e["choices"] if c["finish_reason"]][-1]
        return content, names, finish
    c = json.loads(raw)["choices"][0]
    return (c["message"]["content"] or "",
            [t["function"]["name"] for t in c["message"].get("tool_calls") or []],
            c["finish_reason"])


def _valid(text):
    v = json.loads(text)
    assert text == text.strip() and set(v) == {"signal", "ok"} and v["signal"] in ("buy", "hold") \
        and isinstance(v["ok"], bool), text
    return v


def test_the_handler_answers_tools_and_a_schema():
    # the random model: biased to `{` it writes the document, to `<` a call; the space is biased
    # out (the toy vocabulary has no other whitespace); json_object: `{` first, then `}` (its
    # strings are free text, where the random model never stops)
    to_doc, to_call = {"0": -50, "91": 50}, {"0": -50, "28": 50}
    to_obj = {"0": -50, "91": 30, "93": 60}
    seen = {}
    for stream in (False, True):
        for rf, bias in ((JS, to_doc), ({"type": "json_object"}, to_obj)):
            content, names, finish = _answer(stream, tools=MARK, response_format=rf,
                                             logit_bias=bias)
            assert finish == "stop" and names == [], (rf, stream, finish, names, content)
            if rf is JS:
                _valid(content)
            else:
                assert isinstance(json.loads(content), dict) and content == content.strip()
            seen[f"{rf['type']}/{'stream' if stream else 'json'}"] = "document"
        content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                         logit_bias=to_call, parallel_tool_calls=False)
        assert finish == "tool_calls" and len(names) == 1 and names[0] in ("pick", "mark"), \
            (stream, finish, names, content)
        assert "{" not in content and "<tool_call>" not in content, content
        # tool_choice none: the document, whatever the bias; required: the calls
        content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                         logit_bias=to_call, tool_choice="none")
        assert finish == "stop" and names == [], (finish, names)
        _valid(content)
        content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                         logit_bias=to_doc, tool_choice="required")
        assert finish == "tool_calls" and len(names) == 1, (finish, names, content)
        seen[f"call/{'stream' if stream else 'json'}"] = "tool_calls"
    return f"{seen}; tool_choice none: the document, required: the call"


# ------------------------------------------------------------------ SRV-619: the model picks the branch

BACKTICK, LT, LBRACE, RBRACE, H = 64, 28, 91, 93, 40          # "`", "<", "{", "}", "H"


def test_the_product_knows_its_branches():
    a, _ = _union(tools=MARK)
    g = G.Grammar(a.pattern, G.Vocab.from_tokenizer(C.Tok(), 97), a.parts)
    d, side = g.dfa, g.side
    assert side[d.start] == G.BOTH and g.open(d.start)
    for text, want in (("  ", G.BOTH), ("<tool", G.FIRST), ("{", G.SECOND), (' {"sig', G.SECOND),
                       ("```", G.NEITHER), ("Here", G.NEITHER)):
        assert side[d.walk(d.start, text.encode())] == want, text
    # the same language as the union regex: the product changes how the mask is chosen, not what
    # it allows
    ref = G.compile_regex(a.pattern)
    rng = random.Random(7)
    pieces = ["<tool_call>", "<function=pick>", "<function=mark>", "<parameter=color>",
              "<parameter=level>", "red", "hi", "</parameter>", "</function>", "</tool_call>",
              "{", "}", '"signal"', '"buy"', ":", ",", '"ok"', "true", " ", "\n", "x"]
    for _ in range(3000):
        t = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 14)))
        assert _in(ref, t) == bool(d.accept[d.walk(d.start, t.encode())]), t
    assert g.branch([(ord(c) - 32) % 96 for c in '{"signal": "buy", "ok": true}']) == "document"
    assert g.branch([(ord(c) - 32) % 96 for c in "<tool_call><function=mark>"]) == "calls"
    assert g.branch([0, 0]) == "open" and G.Grammar("x", g.vocab).branch([1]) is None
    return f"{d.states} states; sides at the start, a call, the document; 3,000 strings == the union"


def test_the_row_argmax_picks_the_branch():
    # the live case: the model's own first token is a fence (or prose); among what the union
    # leaves, the call marker outranks `{`. The document wins; the marker only as the argmax
    tok = MarkerTok()
    v = G.Vocab.from_tokenizer(tok, 99, markers=G.CALL_MARKERS)
    a, _ = _union(tools=MARK)
    g = G.Grammar(a.pattern, v, a.parts)
    eos = frozenset({C.EOS})
    for top, second, want in ((BACKTICK, 97, "document"), (H, 97, "document"),
                              (C.EOS, 97, "document"), (97, LBRACE, "calls"),
                              (LT, LBRACE, "calls"), (0, 97, "all")):
        row = torch.zeros(99)
        row[second], row[top] = 5.0, 9.0
        assert g.pick(g.dfa.start, top) == want, (top, want)
        cons = G.Constraint(g, eos, "cpu")
        cons.apply_single(row)
        pick = int(row.argmax())
        if want == "document":
            assert pick != 97 and not torch.isfinite(row[97]) and torch.isfinite(row[LBRACE]), top
        elif want == "calls":
            assert pick == top and not torch.isfinite(row[LBRACE]), top
        else:
            assert pick == 0 and torch.isfinite(row[97]) and torch.isfinite(row[LBRACE])
    # committed, the side is fixed: after `{` no call; after the marker no document
    cons = G.Constraint(g, eos, "cpu")
    cons.commit([LBRACE])
    row = torch.zeros(99)
    row[97] = 9.0
    cons.apply_single(row)
    assert not torch.isfinite(row[97]), "after `{` the marker is not legal"
    # a plain grammar ignores the row (tool_choice none / required as before)
    plain = G.Grammar(G.WS + G.schema_regex(SIG) + G.WS, v)
    row = torch.zeros(99)
    row[97] = 9.0
    G.Constraint(plain, eos, "cpu").apply_single(row)
    assert not torch.isfinite(row[97]) and torch.isfinite(row[LBRACE])
    return "fence, prose, the end token -> the document; the marker or `<` -> the calls; ws open"


def test_a_picked_branch_is_exact_under_speculation():
    # the row-dependent mask is a function of the prefix and the target's row: drafts change no
    # token. The random model biased to a fence first: the document
    a, _ = _union(tools=MARK)
    bias = {0: -50.0, BACKTICK: 50.0, LT: 20.0}

    def run(dr=None, tree=False):
        C.serve(dr, tree=tree)
        from engine.penalty import PenaltySpec, PenaltyState
        g = G.Grammar(a.pattern, G.Vocab.from_tokenizer(C.Tok(), 97), a.parts)
        pen = G.LogitChain([PenaltyState(PenaltySpec(bias=bias), 97, "cpu"),
                            G.Constraint(g, {C.EOS}, "cpu")])
        return list(app.generate_stream(torch.tensor(C.PROMPT), 60, {C.EOS}, pen=pen))

    ref = run()
    text = C.Tok().decode(ref)
    assert ref[-1] == C.EOS and _valid(text), text
    free = C._run(n=60)
    bad = {}
    for label, dr, tree in (("chain, free drafts", C.Oracle(free), False),
                            ("chain, constrained drafts", C.Oracle(ref), False),
                            ("tree, free drafts", C.TreeOracle(free), True),
                            ("tree, constrained drafts", C.TreeOracle(ref), True)):
        got = run(dr, tree)
        if got != ref:
            bad[label] = got
    assert not bad, f"differs from the drafter-less run: {bad}"
    return f"{text!r}: no drafter, chain and tree agree"


def test_the_handler_lets_the_model_pick():
    # the model's first token a fence or prose, `<` ranked above `{`: before, the union took the
    # call; now the document. `<` first: the call
    seen = {}
    for stream in (False, True):
        tag = "stream" if stream else "json"
        for label, bias in (("fence", {"0": -50, str(BACKTICK): 50, str(LT): 30}),
                            ("prose", {"0": -50, str(H): 50, str(LT): 30})):
            content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                             logit_bias=bias)
            assert finish == "stop" and names == [], (label, stream, finish, names, content)
            _valid(content)
            assert BRANCHES == ["document"], BRANCHES
            seen[f"{label}/{tag}"] = "document"
        content, names, finish = _answer(stream, tools=MARK, response_format={"type": "json_object"},
                                         logit_bias={"0": -50, str(BACKTICK): 50, str(LT): 30,
                                                     str(RBRACE): 40})
        assert finish == "stop" and names == [] and json.loads(content) == {}, (content, names)
        assert BRANCHES == ["document"]
        content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(LT): 50, str(LBRACE): 30},
                                         parallel_tool_calls=False)
        assert finish == "tool_calls" and len(names) == 1 and BRANCHES == ["calls"], \
            (finish, names, BRANCHES)
        # tool_choice none and required: one language, no branch to pick
        content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(LT): 50}, tool_choice="none")
        assert finish == "stop" and names == [] and BRANCHES == [], (finish, BRANCHES)
        _valid(content)
        content, names, finish = _answer(stream, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(BACKTICK): 50},
                                         tool_choice="required")
        assert finish == "tool_calls" and len(names) == 1 and BRANCHES == [], (finish, names)
        seen[f"call/{tag}"] = "calls"
    return f"{seen}; json_object: the document; none and required: unchanged"


# ------------------------------------------------------------------ ENG-581: the arg-key form's calls beside a document

#: Hy4-flash's call wrapper (engine/models/hy4_flash, `ServeSpec.call_wrapper`); Flint names none
WRAP = ("<tool_calls>", "</tool_calls>")
AK_CALL = "<tool_call>read_file<arg_key>path</arg_key><arg_value>/etc/hosts</arg_value></tool_call>"
AK_NOW = "<tool_call>now</tool_call>"
DOC = '{"signal": "buy", "ok": true}'


def _argkey_union(tools=TOOLS, rf=JS, wrapper=WRAP, **extra):
    body = dict({"messages": [], "tools": tools}, **extra)
    if rf is not None:
        body["response_format"] = rf
    a = C.compat.answer_constraint(body, fmt="argkey", wrapper=wrapper)
    return a, G.compile_regex(a.pattern)


def test_the_calls_or_the_document_in_the_argkey_form():
    from server.api.toolformats import argkey
    names = ["read_file", "set", "now"]
    _, typed = argkey.forced_regex(TOOLS, names, grammar=G)
    xml = "<tool_call>\n<function=now>\n</function>\n</tool_call>"
    wrapped = WRAP[0] + AK_CALL + "\n" + AK_NOW + WRAP[1]
    for wrapper in ((), WRAP):
        a, d = _argkey_union(wrapper=wrapper)
        assert a.kind == "response_format" and a.calls and a.parts is not None, a
        assert a.types == typed == {"set": {"n", "tags"}} and a.markers == argkey.MARKERS + wrapper, a
        ok = [AK_CALL, "\n\n" + AK_CALL + "\n" + AK_NOW, DOC, "\n\n" + DOC + "\n",
              '{\n  "signal": "hold",\n  "ok": false\n}']
        bad = [AK_CALL + "\n" + DOC, DOC + "\n" + AK_CALL, "```json\n" + DOC + "\n```", "Here it is: " + DOC, xml,
               WRAP[1], WRAP[0] + WRAP[1], ""]
        (ok if wrapper else bad).append(wrapped)
        for t in ok:
            assert _in(d, t), (wrapper, t)
        for t in bad:
            assert not _in(d, t), (wrapper, t)
        # one copy of the call language for many calls, as for the XML form
        one = C.compat.in_wrapper(argkey.forced_regex(TOOLS, names, many=False, grammar=G)[0], wrapper, G)
        parts = G.compile_regex(one).states + G.compile_regex(G.WS + G.schema_regex(SIG) + G.WS).states
        assert d.states <= parts + 16, (wrapper, d.states, parts)
        _, d1 = _argkey_union(wrapper=wrapper, parallel_tool_calls=False)
        assert _in(d1, AK_CALL) and _in(d1, DOC) and not _in(d1, AK_CALL + "\n" + AK_NOW)
        jo, dj = _argkey_union(wrapper=wrapper, rf={"type": "json_object"})
        assert jo.calls and _in(dj, AK_CALL) and _in(dj, '{"any": [1, {"x": null}]}')
        assert not _in(dj, "[1, 2]") and not _in(dj, "```json\n{}\n```")
        so, ds = _argkey_union(wrapper=wrapper, rf=None, structured_outputs={"choice": ["yes", "no"]})
        assert so.calls and _in(ds, "yes") and _in(ds, AK_NOW) and not _in(ds, "yes" + AK_NOW)
        flat, df = _argkey_union(tools=[{"name": "now"}], wrapper=wrapper)
        assert flat.calls and _in(df, AK_NOW) and _in(df, DOC) and not _in(df, xml)
    return (f"no wrapper and Hy4-flash's: {len(ok)} in (a call, two, the document compact and indented, the "
            f"wrapped turn), {len(bad)} out (a call and the document, fences, prose, an XML-form call, a closer "
            f"alone, empty); parallel false, json_object, choice, flat tools")


def test_the_argkey_product_knows_its_branches():
    pieces = [WRAP[0], WRAP[1], "<tool_call>", "</tool_call>", "pick", "mark", "<arg_key>", "</arg_key>",
              "<arg_value>", "</arg_value>", "color", "level", "red", "hi", "{", "}", '"signal"', '"buy"', ":",
              ",", '"ok"', "true", " ", "\n", "x"]
    ids = (lambda text: [(ord(c) - 32) % 96 for c in text])
    for wrapper in ((), WRAP):
        a, ref = _argkey_union(tools=MARK, wrapper=wrapper)
        g = G.Grammar(a.pattern, G.Vocab.from_tokenizer(C.Tok(), 97), a.parts)
        d, side = g.dfa, g.side
        assert side[d.start] == G.BOTH and g.open(d.start)
        for text, want in (("  ", G.BOTH), ("<", G.FIRST), ("<tool_call>", G.FIRST),
                           (WRAP[0], G.FIRST if wrapper else G.NEITHER), ("{", G.SECOND), (' {"sig', G.SECOND),
                           ("```", G.NEITHER), ("Here", G.NEITHER)):
            assert side[d.walk(d.start, text.encode())] == want, (wrapper, text)
        rng = random.Random(11)
        for _ in range(3000):
            t = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 14)))
            assert _in(ref, t) == bool(d.accept[d.walk(d.start, t.encode())]), (wrapper, t)
        assert g.branch(ids(DOC)) == "document" and g.branch(ids("<tool_call>mark")) == "calls"
    # a document that can open with `<`: open until the two part, as on the XML form
    a, _ = _argkey_union(tools=MARK, rf=None, structured_outputs={"regex": "<b>[a-z]+</b>"})
    g = G.Grammar(a.pattern, G.Vocab.from_tokenizer(C.Tok(), 97), a.parts)
    for text, want in (("<", G.BOTH), ("<b", G.SECOND), ("<tool", G.FIRST)):
        assert g.side[g.dfa.walk(g.dfa.start, text.encode())] == want, text
    return (f"{d.states} states with the wrapper; the wrapper's opener a call only with it; 3,000 strings == the "
            f"union; a regex document opening with `<` stays open until `<b` or `<tool`")


#: the arg-key form's tags (argkey.MARKERS)
AK_TAGS = ("<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")


class ArgKeyTok(C.Tok):
    """The toy tokenizer with the arg-key form's tags as added ids 97-102, text in the answer, and Hy4-flash's
    wrapper as 103 and 104, which the text leaves out (`silent_tags`, engine/models/hy4_flash/tokenizer.py)."""

    added_tokens_decoder = {97 + k: t for k, t in enumerate(AK_TAGS + WRAP)}
    silent_tags = {WRAP[0]: 103, WRAP[1]: 104}

    def __len__(self):
        return 105

    def convert_tokens_to_ids(self, text):
        return next((i for i, t in self.added_tokens_decoder.items() if t == text), -1)

    def decode(self, seq, skip_special_tokens=True):
        return "".join("" if int(t) in (103, 104) else self.added_tokens_decoder[int(t)]
                       if int(t) in self.added_tokens_decoder
                       else super(ArgKeyTok, self).decode([t], skip_special_tokens) for t in seq)


def test_the_row_argmax_picks_the_argkey_branch():
    # Hy4-flash's first call token is the wrapper's silent opener: with its bytes in the vocabulary it is a call;
    # `<tool_call>` the same; a fence, prose and the end token the document; whitespace leaves it open
    tok = ArgKeyTok()
    a, _ = _argkey_union(tools=MARK)
    v = G.Vocab.from_tokenizer(tok, 105, markers=a.markers)
    assert v.bytes[103] == WRAP[0].encode() and v.bytes[97] == b"<tool_call>" and v.bytes[C.EOS] is None
    g = G.Grammar(a.pattern, v, a.parts)
    eos = frozenset({C.EOS})
    tags = list(range(97, 105))
    for top, second, want in ((103, LBRACE, "calls"), (97, LBRACE, "calls"), (LT, LBRACE, "calls"),
                              (BACKTICK, 103, "document"), (H, 97, "document"), (C.EOS, 103, "document"),
                              (LBRACE, 103, "document"), (0, 103, "all")):
        row = torch.zeros(105)
        row[second], row[top] = 5.0, 9.0
        assert g.pick(g.dfa.start, top) == want, (top, want)
        cons = G.Constraint(g, eos, "cpu")
        cons.apply_single(row)
        if want == "document":
            assert not torch.isfinite(row[tags]).any() and torch.isfinite(row[LBRACE]), top
        elif want == "calls":
            assert int(row.argmax()) == top and not torch.isfinite(row[LBRACE]), top
        else:
            assert int(row.argmax()) == 0 and torch.isfinite(row[[97, 103, LBRACE]]).all()
    # committed, the side is fixed: after `{` no tag; after the opener `<tool_call>` and no document
    cons = G.Constraint(g, eos, "cpu")
    cons.commit([LBRACE])
    row = torch.zeros(105)
    row[tags] = 9.0
    cons.apply_single(row)
    assert not torch.isfinite(row[tags]).any(), "after `{` no tag is legal"
    cons = G.Constraint(g, eos, "cpu")
    cons.commit([103])
    m = g.mask(cons.state, eos, "cpu")
    assert bool(m[97]) and not bool(m[LBRACE]) and not bool(m[C.EOS])
    # the wrapped call as the model writes it walks to an accepting state on the calls side, its text without
    # the wrapper
    seq = ([103, 97] + [(ord(c) - 32) % 96 for c in "mark"] + [99] + [(ord(c) - 32) % 96 for c in "level"]
           + [100, 101] + [(ord(c) - 32) % 96 for c in "hi"] + [102, 98, 104])
    cons = G.Constraint(g, eos, "cpu")
    cons.commit(seq)
    assert g.dfa.accept[cons.state] and g.branch(seq) == "calls", seq
    assert tok.decode(seq) == "<tool_call>mark<arg_key>level</arg_key><arg_value>hi</arg_value></tool_call>"
    return "the wrapper's opener, <tool_call> or `<` -> the calls; fence, prose, the end, `{` -> the document"


def test_a_picked_argkey_branch_is_exact_under_speculation():
    # as test_a_picked_branch_is_exact_under_speculation, on Hy4-flash's union (the toy vocabulary spells the tags
    # out): biased to a fence first the document, to `<` one call (parallel_tool_calls false, so the bias does not
    # open call after call), which takes about 110 tokens
    from engine.penalty import PenaltySpec, PenaltyState
    took = {}
    for label, bias, n, extra, want in (("document", {0: -50.0, BACKTICK: 50.0, LT: 20.0}, 60, {}, "document"),
                                        ("calls", {0: -50.0, LT: 50.0, LBRACE: 30.0}, 140,
                                         {"parallel_tool_calls": False}, "calls")):
        a, _ = _argkey_union(tools=MARK, **extra)

        def run(dr=None, tree=False):
            C.serve(dr, tree=tree)
            g = G.Grammar(a.pattern, G.Vocab.from_tokenizer(C.Tok(), 97), a.parts)
            pen = G.LogitChain([PenaltyState(PenaltySpec(bias=bias), 97, "cpu"),
                                G.Constraint(g, {C.EOS}, "cpu")])
            return list(app.generate_stream(torch.tensor(C.PROMPT), n, {C.EOS}, pen=pen)), g

        ref, g = run()
        text = C.Tok().decode(ref)
        assert ref[-1] == C.EOS and g.branch(ref) == want, (label, text)
        if want == "document":
            _valid(text)
        else:
            from server.api.toolcall import ToolCallBuffer
            b = ToolCallBuffer(fmt="argkey")
            b.feed(text.replace(WRAP[0], "").replace(WRAP[1], ""))
            b.finish(eos=True)
            assert len(b.calls) == 1 and b.calls[0]["function"]["name"] in ("pick", "mark"), (text, b.calls)
        free = C._run(n=n)
        bad = {}
        for arm, dr, tree in (("chain, free drafts", C.Oracle(free), False),
                              ("chain, constrained drafts", C.Oracle(ref), False),
                              ("tree, free drafts", C.TreeOracle(free), True),
                              ("tree, constrained drafts", C.TreeOracle(ref), True)):
            got, _ = run(dr, tree)
            took[f"{label}/{arm}"] = C._accepted()
            if got != ref:
                bad[arm] = got
        assert not bad, f"{label}: differs from the drafter-less run: {bad}"
        assert took[f"{label}/chain, constrained drafts"] and took[f"{label}/tree, constrained drafts"], took
    return f"the document and one call: no drafter, chain and tree agree; drafts accepted {took}"


def test_the_handler_serves_the_argkey_form():
    # STATE["spec"] in the bare arg-key form (no wrapper and no reasoning of its own; Flint's own spec is
    # test_a_model_that_opens_its_own_reasoning_needs_thinking_off's, and Hy4-flash's wrapper the toy tokenizer
    # cannot leave out of the text): the document or a call, read by the form's reader, on both transports
    spec = ServeSpec(tool_format="argkey")
    seen = {}
    for stream in (False, True):
        tag = "stream" if stream else "json"
        content, names, finish = _answer(stream, spec, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(BACKTICK): 50, str(LT): 30})
        assert finish == "stop" and names == [] and BRANCHES == ["document"], (stream, finish, names, BRANCHES)
        _valid(content)
        content, names, finish = _answer(stream, spec, tools=MARK, response_format={"type": "json_object"},
                                         logit_bias={"0": -50, str(BACKTICK): 50, str(LT): 30,
                                                     str(RBRACE): 40})
        assert finish == "stop" and names == [] and json.loads(content) == {} and BRANCHES == ["document"]
        content, names, finish = _answer(stream, spec, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(LT): 50, str(LBRACE): 30},
                                         parallel_tool_calls=False)
        assert finish == "tool_calls" and len(names) == 1 and names[0] in ("pick", "mark"), (finish, names, content)
        assert BRANCHES == ["calls"] and "<tool_call>" not in content and "{" not in content, (BRANCHES, content)
        seen[f"calls/{tag}"] = names
        # tool_choice none and required: one language, no branch to pick
        content, names, finish = _answer(stream, spec, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(LT): 50}, tool_choice="none")
        assert finish == "stop" and names == [] and BRANCHES == [], (finish, BRANCHES)
        _valid(content)
        content, names, finish = _answer(stream, spec, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(BACKTICK): 50}, tool_choice="required")
        assert finish == "tool_calls" and len(names) == 1 and BRANCHES == [], (finish, names, BRANCHES)
    return f"the document (schema, json_object) and one call {seen}; none and required: no branch"


def test_whitespace_stays_open_only_beside_a_json_document():
    # ENG-581's review, docs/server.md's branch rule: a JSON document may open with whitespace (`WS`), so whitespace
    # first leaves the branch open; a choice or a regex that cannot open with it does not, and the calls may (`_S`),
    # so whitespace first is the calls' and the document is then out. The same on the XML form (SRV-619) and the
    # arg-key form with Hy4-flash's wrapper; a regex that opens with whitespace stays open
    vocab = G.Vocab.from_tokenizer(C.Tok(), 97)
    docs = (("json_schema", {"response_format": JS}, G.BOTH), ("json_object", {"response_format": {
        "type": "json_object"}}, G.BOTH), ("choice", {"structured_outputs": {"choice": ["yes", "no"]}}, G.FIRST),
        ("regex", {"structured_outputs": {"regex": "[a-z]+"}}, G.FIRST),
        ("regex opening with whitespace", {"structured_outputs": {"regex": "\\s*[a-z]+"}}, G.BOTH))
    seen = 0
    for fmt, wrapper in (("xml", ()), ("argkey", WRAP)):
        for label, extra, want in docs:
            a = C.compat.answer_constraint(dict({"messages": [], "tools": MARK}, **extra), fmt=fmt, wrapper=wrapper)
            g = G.Grammar(a.pattern, vocab, a.parts)
            d = g.dfa
            for ws in ("\n", " ", "\n\n"):
                assert g.side[d.walk(d.start, ws.encode())] == want, (fmt, label, ws)
                seen += 1
            if want == G.FIRST:
                after = d.walk(d.start, b"\n")
                assert d.walk(after, b"yes" if label == "choice" else b"abc") == d.dead, (fmt, label)
                assert g.pick(d.start, 0) == "calls", (fmt, label)          # the toy's id 0 is a space
    return (f"{seen} walks: whitespace open beside json_schema, json_object and a regex that takes it; "
            f"the calls' beside a choice or a regex")


def test_a_document_served_alone_has_no_whitespace_at_its_edges():
    # The other half of `test_whitespace_stays_open_only_beside_a_json_document`: with no tools the
    # document is served alone, and a whitespace allowance at its edge is somewhere the model sits.
    # NemoChonk wrote its whole `max_tokens` into it, before and inside the answer (`"\n\n\n\r{..."`),
    # and the padded value still parses, so a client's `json.loads` cannot tell -- only the shape of
    # the answer shows it. No `WS` at the start state; still the empty object and an indented one in.
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
              "required": ["name", "age"]}
    js = {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": schema}}
    vocab = G.Vocab.from_tokenizer(C.Tok(), 97)
    seen = 0
    for label, extra, body in (
            ("json_schema", {"response_format": js}, b'{"name":"Elena","age":3}'),
            ("json_object", {"response_format": {"type": "json_object"}}, b'{"a":1}'),
            ("structured_outputs json", {"structured_outputs": {"json": schema}}, b'{"name":"E","age":3}')):
        a = C.compat.answer_constraint({"messages": [], **extra}, fmt="xml")
        g = G.Grammar(a.pattern, vocab, a.parts)
        d = g.dfa
        assert d.accept[d.walk(d.start, body)], (label, "its own body is accepted")
        assert d.walk(d.start, body + b" ") == d.dead, (label, "no trailing whitespace")
        for ws in (b" ", b"\n", b"\n\n\n\r", b" " * 40):
            assert d.walk(d.start, ws) == d.dead, (label, ws, "no whitespace at the edge")
            seen += 1
        # tools with tool_choice="none" or non-chat completions still serve the document alone
        for mode_label, req, is_chat in (
                ("tool_choice none", {"messages": [], "tools": MARK, "tool_choice": "none", **extra}, True),
                ("non-chat", {"prompt": "", "tools": MARK, **extra}, False)):
            alone = C.compat.answer_constraint(req, chat=is_chat, fmt="xml")
            ga = G.Grammar(alone.pattern, vocab, alone.parts)
            assert ga.dfa.walk(ga.dfa.start, b" ") == ga.dfa.dead, (label, mode_label, "no edge ws")
            assert ga.dfa.accept[ga.dfa.walk(ga.dfa.start, body)], (label, mode_label, "body accepted")
        # the same document with tools offered keeps the edge open (SRV-619's branch)
        b = C.compat.answer_constraint(dict({"messages": [], "tools": MARK}, **extra), fmt="xml", wrapper=())
        gb = G.Grammar(b.pattern, vocab, b.parts)
        assert gb.dfa.walk(gb.dfa.start, b"\n") != gb.dfa.dead, (label, "open beside the calls")
    # a value's own body reads leading, inner, and trailing spaces, rejects raw control bytes (RFC 8259),
    # and refuses space walls past WS_PAD
    a = C.compat.answer_constraint({"messages": [], "response_format": js}, fmt="xml")
    g = G.Grammar(a.pattern, vocab, a.parts)
    d = g.dfa
    for good in (
            b'{"name":"New   York","age":3}',
            b'{"name":" hello ","age":3}',
            b'{"name":"    def f():\\n        pass","age":3}',
            b'{"name":"","age":3}',
            b'{"name":"   ","age":3}'):
        assert d.accept[d.walk(d.start, good)], ("valid JSON string accepted", good)
    for bad in (
            b'{"name":"hello\nworld","age":3}',
            b'{"name":"hello\tworld","age":3}',
            b'{"name":"hello\rworld","age":3}',
            b'{"name":"' + b" " * (G.WS_PAD + 1) + b'x","age":3}',
            b'{"name":"x' + b" " * (G.WS_PAD + 1) + b'y","age":3}',
            b'{"name":"x' + b" " * (G.WS_PAD + 1) + b'","age":3}',
            b'{"name":"' + b" " * 400):
        assert d.walk(d.start, bad) == d.dead, ("illegal string refused", bad)
    # bounded whitespace keeps json_object_regex(3) compact (well under max_states=20000)
    obj_states = G.compile_regex(G.json_object_regex(3)).states
    assert obj_states <= 6000, f"json_object_regex(3) bloated to {obj_states} states"
    return (f"{seen} walks: no whitespace at the edge of a document served alone, still open beside the "
            f"calls, RFC 8259 strings and bounded spaces verified (json_object: {obj_states} states)")


def test_the_wrapper_spelled_out_stays_in_the_content():
    # ENG-581's review, a known limit (CHANGELOG): the call wrapper written out byte by byte is in the calls'
    # language, forced (ENG-472, as at 7ebed84e) and beside a document, and both readers leave its bytes in the
    # content beside the calls. The model writes the wrapper as its own token, which the text leaves out
    from server.api.toolcall import ToolCallBuffer, parse_tool_calls
    from server.api import toolformats
    text = "<tool_calls>" + AK_CALL + "</tool_calls>"
    fmt = toolformats.resolve("argkey")
    seen = []
    for label, extra in (("required", {"tool_choice": "required"}), ("beside a document", {"response_format": JS})):
        a = C.compat.answer_constraint(dict({"messages": [], "tools": TOOLS}, **extra), fmt="argkey", wrapper=WRAP)
        if a.parts is None:
            d = G.compile_regex(a.pattern)
            assert d.accept[d.walk(d.start, text.encode())], label
        else:
            d, side = G.product_dfa(*(G.compile_regex(p) for p in a.parts))
            end = d.walk(d.start, text.encode())
            assert d.accept[end] and side[end] == G.FIRST, label
        content, calls = parse_tool_calls(fmt.rewrite(text, eos=True), names=["read_file"], eos=True, types=a.types)
        b = ToolCallBuffer(names=["read_file"], fmt="argkey", types=a.types)
        out = "".join("".join(b.feed(text[i:i + 3])) for i in range(0, len(text), 3))
        tail, _ = b.finish(eos=True)
        for got, n in ((content, len(calls)), (out + tail, len(b.calls))):
            assert n == 1 and got == "<tool_calls></tool_calls>", (label, got, n)
        seen.append(label)
    return f"{seen}: one call, the spelled-out wrapper left in the content (the known limit)"


#: Flint's tokenizer in the toy's ids: its `<think>` and `</think>` and the arg-key tags are added ids 97-104, text in
#: the answer (tokenizer_config.json: all `special: false`), so a vocabulary gives `<think>` no bytes
FLINT_ADDED = ("<think>", "</think>") + AK_TAGS


class FlintTok(C.Tok):
    added_tokens_decoder = {97 + k: t for k, t in enumerate(FLINT_ADDED)}

    def __len__(self):
        return 105

    def convert_tokens_to_ids(self, text):
        return next((i for i, t in self.added_tokens_decoder.items() if t == text), -1)

    def decode(self, seq, skip_special_tokens=True):
        return "".join(self.added_tokens_decoder[int(t)] if int(t) in self.added_tokens_decoder
                       else super(FlintTok, self).decode([t], skip_special_tokens) for t in seq)


def test_the_think_opener_is_in_neither_branch():
    # why a model that opens its own reasoning keeps the 400 with thinking on (ENG-581's review): Flint's template
    # opens no block, so the constraint starts at the model's first token, and its `<think>` id has no bytes. A
    # row whose argmax it is picks the document, and every call token is masked, though the model would call next.
    # This pins the grammar the gate stands on; a grammar that lets the opener through lifts it
    from engine.models import REGISTRY
    from server import compat
    assert REGISTRY["flint"].spec.reasoning.opens_itself and REGISTRY["flint"].spec.tool_format == "argkey"
    assert not any(a.spec.reasoning.opens_itself for n, a in REGISTRY.items()
                   if n not in ("flint", "inkling2", "muse_glimmer", "nemochonk")), \
        "Hy4-flash and the XML families keep the joined constraint with thinking on"
    tok = FlintTok()
    think, call = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("<tool_call>")
    a, _ = _argkey_union(tools=MARK, wrapper=())
    v = G.Vocab.from_tokenizer(tok, 105, markers=a.markers)
    g = G.Grammar(a.pattern, v, a.parts)
    assert v.bytes[think] is None and v.bytes[call] == b"<tool_call>"
    assert g.pick(g.dfa.start, think) == "document" and g.pick(g.dfa.start, call) == "calls"
    cons = G.Constraint(g, frozenset({C.EOS}), "cpu", think_end=tok.convert_tokens_to_ids("</think>"),
                        in_think=False)
    row = torch.zeros(105)
    row[think], row[call], row[LBRACE] = 9.0, 8.0, 1.0
    cons.apply_single(row)
    assert not torch.isfinite(row[[think, call]]).any() and int(row.argmax()) == LBRACE
    # the request path: the joined automaton is the 400 under opens_reasoning; the calls alone, the document alone and
    # tool_choice none are built as before
    body = {"messages": [], "tools": MARK, "response_format": JS}
    try:
        compat.answer_constraint(body, fmt="argkey", opens_reasoning=True)
        raise AssertionError("served")
    except compat.Refusal as exc:
        assert exc.param == "tools" and "thinking off" in str(exc), str(exc)
    for extra, kind in (({"tool_choice": "required"}, "tool_choice"), ({"tool_choice": "none"}, "response_format"),
                        ({"tools": None}, "response_format")):
        got = compat.answer_constraint(dict(body, **extra), fmt="argkey", opens_reasoning=True)
        assert got.kind == kind and got.parts is None, (extra, got)
    return "Flint's <think> has no bytes: pick -> document, <tool_call> masked; opens_reasoning: the union a 400"


def test_a_model_that_opens_its_own_reasoning_needs_thinking_off():
    # Flint's own spec (REGISTRY: argkey, opens_itself) through the handler: tools beside a document under auto is
    # the 400 that says thinking off while thinking is on; with the client's thinking off, or the server's
    # (--reasoning-effort none), the joined constraint serves the calls or the document; required, none and the
    # document alone are served with thinking on as before
    from engine.models import REGISTRY
    spec = REGISTRY["flint"].spec
    for stream in (False, True):
        C.serve()
        app.STATE["spec"] = spec
        head, raw = C.Req("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": MARK,
                                                  "response_format": JS, "stream": stream}).response()
        assert head.startswith("HTTP/1.1 400"), (stream, head, raw[:200])
        err = json.loads(raw)["error"]
        assert err["param"] == "tools" and "thinking off" in err["message"], err
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    seen = {}
    for stream in (False, True):
        tag = "stream" if stream else "json"
        for how, extra, state in (("client", off, None), ("server", {}, {"thinking_default": "off"})):
            content, names, finish = _answer(stream, spec, state, tools=MARK, response_format=JS,
                                             logit_bias={"0": -50, str(BACKTICK): 50, str(LT): 30}, **extra)
            assert finish == "stop" and names == [] and BRANCHES == ["document"], (how, stream, finish, BRANCHES)
            _valid(content)
            content, names, finish = _answer(stream, spec, state, tools=MARK, response_format=JS,
                                             logit_bias={"0": -50, str(LT): 50, str(LBRACE): 30},
                                             parallel_tool_calls=False, **extra)
            assert finish == "tool_calls" and len(names) == 1 and BRANCHES == ["calls"], (how, stream, finish, names)
            seen[f"{how}/{tag}"] = names
        content, names, finish = _answer(stream, spec, tools=MARK, response_format=JS,
                                         logit_bias={"0": -50, str(BACKTICK): 50}, tool_choice="required")
        assert finish == "tool_calls" and len(names) == 1 and BRANCHES == [], (finish, names, BRANCHES)
        for extra in ({"tools": MARK, "tool_choice": "none"}, {}):
            content, names, finish = _answer(stream, spec, response_format=JS,
                                             logit_bias={"0": -50, str(BACKTICK): 50, str(LT): 30}, **extra)
            assert finish == "stop" and names == [] and BRANCHES == [], (extra, finish, BRANCHES)
            _valid(content)
    return (f"thinking on: 400 on both transports; off (client, server): the document or a call {seen}; "
            f"required, none, alone: served")


def test_ban_in_think_masks_eos_and_call_opener_until_close():
    # While `<think>` is open under a constraint with `ban_in_think`, EOS and single-token
    # opening call markers are masked to -inf while `think_end` stays allowed; once `think_end`
    # is emitted the full grammar activates on the very next row (single, chain, and tree).
    call_open = 55
    cons = G.Constraint(_grammar(LANG), {C.EOS}, "cpu", think_end=90, in_think=True,
                        ban_in_think=(C.EOS, call_open, 90))
    cons.seed([1, 2])
    assert 90 not in cons.ban_in_think, "think_end must never be banned"
    row = torch.zeros(97)
    cons.apply_single(row)
    assert not torch.isfinite(row[C.EOS]) and not torch.isfinite(row[call_open])
    assert torch.isfinite(row[90]) and torch.isfinite(row[5])
    # Chain crossing `think_end`: rows before close ban EOS/call_open, row after starts LANG (`{`)
    lg = torch.zeros(3, 97)
    cons.apply_chain(lg, [5, 90])
    for r in (0, 1):
        assert not torch.isfinite(lg[r, C.EOS]) and not torch.isfinite(lg[r, call_open])
        assert torch.isfinite(lg[r, 90]) and torch.isfinite(lg[r, 5])
    assert not torch.isfinite(lg[2]).all()
    assert torch.isfinite(lg[2, (ord("{") - 32) % 96])
    # Tree branching across `think_end`: node 0 (anchor) and child 1 (tok=5) stay in think,
    # while child 2 (tok=90 = think_end) enters LANG and requires `{`.
    tree = type("T", (), {"parents": [-1, 0, 0], "tokens": [1, 5, 90]})()
    tlg = torch.zeros(3, 97)
    cons.apply_tree(tlg, tree)
    assert not torch.isfinite(tlg[0, C.EOS]) and not torch.isfinite(tlg[1, call_open])
    assert torch.isfinite(tlg[1, 90]) and torch.isfinite(tlg[2, (ord("{") - 32) % 96])
    assert not torch.isfinite(tlg[2, 5])
    cons.commit([5, 90])
    assert not cons.thinking

    # Server helper collects EOS + opening call markers (skipping closers and think_end)
    from server import app as srv_app
    from server import compat

    class _StubTok:
        unk_token_id = 0
        _m = {"<tool_call>": 81, "</tool_call>": 82, "</think>": 90, "<|end_message|>": 91}

        def convert_tokens_to_ids(self, s):
            return self._m.get(s)

        def encode(self, s, add_special_tokens=False):
            return [self._m[s]] if s in self._m else [1, 2]

    ac_req = compat.Answer(LANG, "tool_choice", None, False, markers=())
    assert srv_app._ban_in_think_ids(_StubTok(), {C.EOS}, ac_req, 90) == (81, C.EOS)
    ac_doc = compat.Answer(LANG, "response_format", None, False, markers=())
    assert srv_app._ban_in_think_ids(_StubTok(), {C.EOS}, ac_doc, 90) == (C.EOS,)
    ac_chan = compat.Answer(LANG, "tool_choice", None, True,
                            markers=("<tool_call>", "</tool_call>", "<|end_message|>"))
    assert srv_app._ban_in_think_ids(_StubTok(), {C.EOS}, ac_chan, 90) == (81, C.EOS)
    return "ban_in_think masks EOS + call openers in single/chain/tree and activates DFA on </think>"


def test_in_think_ban_standalone_and_rollback_safety():
    eos2 = 91
    ban = G.InThinkBan((C.EOS, eos2, 90, -1, 999), think_end=90, in_think=True)
    assert ban.ban_ids == tuple(sorted((C.EOS, eos2, 999))) and 90 not in ban.ban_ids
    # Multi-turn prompt containing a prior `</think>` must still start inside thinking.
    ban.seed([1, 90, 2])
    assert ban.thinking
    row = torch.zeros(97)
    ban.apply_single(row)
    assert not torch.isfinite(row[C.EOS]) and not torch.isfinite(row[eos2])
    assert torch.isfinite(row[90]) and torch.isfinite(row[5])

    # Chain crossing `think_end`: rows 0..1 masked, rows 2..3 (after `</think>`) allow EOS.
    lg = torch.zeros(4, 97)
    ban.apply_chain(lg, [5, 90, 7])
    for r in (0, 1):
        assert not torch.isfinite(lg[r, C.EOS]) and not torch.isfinite(lg[r, eos2])
        assert torch.isfinite(lg[r, 90]) and torch.isfinite(lg[r, 5])
    for r in (2, 3):
        assert torch.isfinite(lg[r, C.EOS]) and torch.isfinite(lg[r, eos2])
    # Rollback safety: draft evaluation never mutates committed state.
    assert ban.thinking

    # Tree branching across `think_end`: nodes 0 (anchor), 1 (tok=5), 4 (child of 1) stay masked;
    # node 2 (tok=90 = think_end) and node 3 (child of 2) allow EOS immediately.
    tree = type("T", (), {"parents": [-1, 0, 0, 2, 1], "tokens": [1, 5, 90, 8, 8]})()
    tlg = torch.zeros(5, 97)
    ban.apply_tree(tlg, tree)
    for r in (0, 1, 4):
        assert not torch.isfinite(tlg[r, C.EOS]) and not torch.isfinite(tlg[r, eos2])
        assert torch.isfinite(tlg[r, 90])
    for r in (2, 3):
        assert torch.isfinite(tlg[r, C.EOS]) and torch.isfinite(tlg[r, eos2])
    assert ban.thinking

    # Partial accept without `</think>` keeps EOS banned.
    ban.commit([5])
    assert ban.thinking
    row2 = torch.zeros(97)
    ban.apply_single(row2)
    assert not torch.isfinite(row2[C.EOS])

    # Committing `</think>` immediately unblocks EOS across single/chain/tree.
    ban.commit([90])
    assert not ban.thinking
    row3 = torch.zeros(97)
    ban.apply_single(row3)
    assert torch.isfinite(row3[C.EOS]) and torch.isfinite(row3[eos2])
    lg2 = torch.zeros(3, 97)
    ban.apply_chain(lg2, [5, 6])
    assert torch.isfinite(lg2[:, C.EOS]).all()
    tlg2 = torch.zeros(5, 97)
    ban.apply_tree(tlg2, tree)
    assert torch.isfinite(tlg2[:, C.EOS]).all()

    # Re-seeding resets state for another generation.
    ban.seed([1, 2])
    assert ban.thinking
    return "standalone single/chain/tree, rollback safety, multi-turn seed, immediate unblock after </think>"


def test_in_think_ban_logit_chain_and_unconditional_handler_attach():
    from engine.penalty import PenaltySpec, PenaltyState
    from server import app as srv_app

    # Chained after PenaltyState: even a +50 bias on EOS stays -inf until `</think>` is committed.
    ps = PenaltyState(PenaltySpec(bias={C.EOS: 50.0, 5: 3.0}), 97, "cpu")
    ban = G.InThinkBan((C.EOS,), think_end=90, in_think=True)
    chain = G.LogitChain([ps, ban])
    chain.seed([1, 2])
    chain.mask = False
    assert ps.mask is False and ban.mask is False
    row = torch.zeros(97)
    chain.apply_single(row)
    assert not torch.isfinite(row[C.EOS]) and row[5].item() == 3.0 and row[90].item() == 0.0
    chain.commit([90])
    row2 = torch.zeros(97)
    chain.apply_single(row2)
    assert row2[C.EOS].item() == 50.0 and row2[5].item() == 3.0

    # Handler attaches InThinkBan unconditionally when gram is None and prompt opens `<think>`,
    # chains it with PenaltyState when penalties exist, and omits it when thinking is off.
    class _ThinkTok:
        unk_token_id = 0
        eos_token_id = C.EOS
        _sp = {"<think>": 89, "</think>": 90, "<|im_end|>": C.EOS}

        def convert_tokens_to_ids(self, s):
            return self._sp.get(s, -1)

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            return type("R", (), {"input_ids": torch.tensor([ids]) if return_tensors else ids})()

        def encode(self, text, add_special_tokens=False):
            out, i = [], 0
            while i < len(text):
                hit = next((k for k in self._sp if text.startswith(k, i)), None)
                if hit is not None:
                    out.append(self._sp[hit])
                    i += len(hit)
                else:
                    out.append(1 + (ord(text[i]) % 80))
                    i += 1
            return out

        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None,
                                return_dict=False, tools=None, enable_thinking=True, **kw):
            tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            text = "user:" + str(messages[-1]["content"]) + "\nassistant:" + tail
            return {"input_ids": torch.tensor([self.encode(text)])}

        def decode(self, seq, skip_special_tokens=True):
            inv = {v: k for k, v in self._sp.items()}
            parts = []
            for t in seq:
                t = int(t)
                if t in inv:
                    if not (skip_special_tokens and t == C.EOS):
                        parts.append(inv[t])
                else:
                    parts.append("a")
            return "".join(parts)

    class _Eng:
        cfg = type("C", (), {"vocab_size": 97})()

    srv_app.STATE.clear()
    srv_app.STATE.update(
        engine=_Eng(), drafter=None, k=1, tree=False, sampled_tree=False,
        relax=srv_app.Relax(1.0, 1), verbose=False, state_store=None, prefix_cache=False,
        prefix_chunk=0, session_cache=False, tok=_ThinkTok(), device="cpu",
        max_len=4096, default_max_tokens=128, pen_spec=PenaltySpec(), model="t",
        cfg_eos=C.EOS, think_budget=0, think_stall=False, reasoning_format="tags",
        request_timeout=0.0, max_queue=8, queue_timeout=5.0, pattern_stop=None,
        response_cache=None, suffix_store=None, reasoning_effort="low",
    )
    seen = []
    real_gen = srv_app.generate_stream

    def _spy(prompt, *a, **kw):
        seen.append(kw.get("pen"))
        return iter([90, 5, C.EOS])

    import io
    import json

    class _Req(srv_app.Handler):
        def __init__(self, body):
            raw = json.dumps(body).encode()
            self.rfile, self.wfile = io.BytesIO(raw), io.BytesIO()
            self.headers = {"Content-Length": str(len(raw))}
            self.path, self.command, self.request_version = "/v1/chat/completions", "POST", "HTTP/1.1"
            self.requestline, self.client_address = "POST /v1/chat/completions", ("127.0.0.1", 0)
            self.close_connection = True

    srv_app.generate_stream = _spy
    try:
        # 1) Plain unconstrained request with thinking on -> standalone InThinkBan
        _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}).do_POST()
        assert len(seen) == 1 and isinstance(seen[-1], G.InThinkBan), seen
        assert seen[-1].think_end == 90 and seen[-1].ban_ids == (C.EOS,) and seen[-1].in_think

        # 2) Same with logit_bias -> LogitChain([PenaltyState, InThinkBan])
        _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
              "logit_bias": {"5": 1.5}}).do_POST()
        assert isinstance(seen[-1], G.LogitChain) and len(seen[-1].procs) == 2, seen[-1]
        assert isinstance(seen[-1].procs[0], PenaltyState) and isinstance(seen[-1].procs[1], G.InThinkBan)

        # 3) Thinking off -> no InThinkBan attached
        _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
              "chat_template_kwargs": {"enable_thinking": False}}).do_POST()
        assert seen[-1] is None, seen[-1]
    finally:
        srv_app.generate_stream = real_gen
    return "LogitChain + handler unconditional attachment (plain, chained with bias, off when not thinking)"


def test_grammar_byte_pieces_and_explicit_markers():
    """SRV-1000: tokenizers exposing `grammar_byte_pieces()` and `grammar_markers()` supply exact
    raw bytes (never mis-mapped through GPT-2 `_DECODER`) and authorize explicit tool markers only
    at the intersection with `markers`, while keeping BOS/EOS/UNK/[THINK]/[IMG] masked."""
    from server import app as srv_app, compat
    from server.api import toolformats

    class _RawByteTok:
        bos_token_id = 1
        eos_token_id = 2
        unk_token_id = 0
        all_special_ids = [0, 1, 2, 9, 10, 32, 33, 34, 35]

        def __init__(self, extra_bad_markers=None):
            # 100..227 hold raw single bytes 0x20..0x7E plus multi-byte UTF-8 "é" at 228 and "word" at 229
            self._specials = {
                0: "<unk>", 1: "<s>", 2: "</s>", 9: "[TOOL_CALLS]", 10: "[IMG]",
                32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]",
            }
            self._pieces: list[bytes | None] = [None] * 240
            for c in range(0x20, 0x7F):
                self._pieces[100 + (c - 0x20)] = bytes([c])
            self._pieces[228] = "é".encode("utf-8")
            self._pieces[229] = b"report_word"
            self._pieces[230] = b"amber"
            self._pieces[231] = b" word"
            self._extra_bad = dict(extra_bad_markers or {})

        def __len__(self):
            return 240

        def grammar_byte_pieces(self):
            return list(self._pieces)

        def grammar_markers(self):
            out = {"[TOOL_CALLS]": 9, "[ARGS]": 32}
            out.update(self._extra_bad)
            return out

        def convert_tokens_to_ids(self, m):
            for k, v in self._specials.items():
                if v == m:
                    return k
            return self.unk_token_id

        def decode(self, ids, skip_special_tokens=True):
            out = []
            for i in ids:
                if i in (9, 32, 33):
                    out.append(self._specials[i])
                elif i in self._specials:
                    if not skip_special_tokens:
                        out.append(self._specials[i])
                elif 0 <= i < len(self._pieces) and self._pieces[i]:
                    out.append(self._pieces[i].decode("utf-8", errors="replace"))
            return "".join(out)

    tok = _RawByteTok()
    fmt = toolformats.get("bracket_args")
    tools = [{"type": "function", "function": {
        "name": "report_word",
        "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
    }}]
    ac = compat.answer_constraint(
        {"messages": [], "tools": tools,
         "tool_choice": {"type": "function", "function": {"name": "report_word"}}},
        True, fmt=fmt,
    )
    assert ac is not None and ac.markers == fmt.markers, ac

    # Without markers: native tool markers stay masked
    v_plain = G.Vocab.from_tokenizer(tok, 240, markers=())
    assert v_plain.bytes[9] is None and v_plain.bytes[32] is None
    assert v_plain.bytes[100] == b" " and v_plain.bytes[228] == "é".encode("utf-8")
    assert v_plain.bytes[231] == b" word"
    for sid in (0, 1, 2, 10, 33, 34, 35):
        assert v_plain.bytes[sid] is None, sid

    # With bracket_args markers: native IDs 9 and 32 are enabled, all other specials remain masked
    v_tools = G.Vocab.from_tokenizer(tok, 240, markers=ac.markers)
    assert v_tools.bytes[9] == b"[TOOL_CALLS]" and v_tools.bytes[32] == b"[ARGS]"
    for sid in (0, 1, 2, 10, 33, 34, 35):
        assert v_tools.bytes[sid] is None, sid

    # Forced tool_choice DFA accepts native IDs [9, 229, 32, '{"word":"amber"}'] cleanly
    g = G.Grammar(ac.pattern, v_tools, ac.parts)
    m0 = g.mask(g.dfa.start, {2}, "cpu")
    assert bool(m0[9]) and not bool(m0[32]) and not bool(m0[34]) and not bool(m0[10]) and not bool(m0[2])
    def _ascii_id(ch: str) -> int:
        return 100 + (ord(ch) - 0x20)
    seq = [9, 229, 32] + [_ascii_id(c) for c in '{"word":"'] + [230] + [_ascii_id(c) for c in '"}']
    cons = G.Constraint(g, {2}, "cpu")
    cons.commit(seq)
    assert g.dfa.accept[cons.state], "native bracket_args sequence must reach accepting DFA state"
    assert tok.decode(seq, skip_special_tokens=True) == '[TOOL_CALLS]report_word[ARGS]{"word":"amber"}'

    # Hostile/buggy adapter markers (EOS, BOS, UNK, out-of-range, non-roundtripping) are rejected
    bad_tok = _RawByteTok(extra_bad_markers={
        "</s>": 2, "<s>": 1, "<unk>": 0, "[IMG]": 10, "[THINK]": 34, "[OOB]": 999,
    })
    v_bad = G.Vocab.from_tokenizer(bad_tok, 240, markers=("</s>", "<s>", "<unk>", "[IMG]", "[THINK]", "[OOB]"))
    for sid in (0, 1, 2, 10, 34):
        assert v_bad.bytes[sid] is None, sid

    # _grammar_vocab caches by (id(tok), size, markers) and purges stale tokenizer entries
    old_state = dict(srv_app.STATE)
    try:
        class _Eng:
            cfg = type("C", (), {"vocab_size": 240})()
        srv_app.STATE.clear()
        srv_app.STATE.update(tok=tok, engine=_Eng())
        a1 = srv_app._grammar_vocab(ac.markers)
        a2 = srv_app._grammar_vocab(ac.markers)
        assert a1 is a2 and len(srv_app.STATE["grammar_vocabs"]) == 1
        tok2 = _RawByteTok()
        srv_app.STATE["tok"] = tok2
        b1 = srv_app._grammar_vocab(ac.markers)
        assert b1 is not a1 and len(srv_app.STATE["grammar_vocabs"]) == 1
    finally:
        srv_app.STATE.clear()
        srv_app.STATE.update(old_state)
    return "exact raw bytes, native [TOOL_CALLS]/[ARGS] forced DFA, special-id guards, and vocab cache swap"


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"  {name:58s} ok   {fn() or ''}")
            passed += 1
    print(f"{passed} passed")
