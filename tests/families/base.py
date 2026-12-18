"""What a family hands the suite (ENG-492, R77): a `Driver` over its engine's own verbs, and the registry.

A driver maps the script's verbs onto the family's engine as its tests already drive it on a CPU:

    lane()                       a new sequence over the same weights (a state; for the 27B an engine)
    prefill(lane, tokens)        the prompt: the last row's logits [vocab] fp32
    decode(lane, token)          one decode step: its logits [vocab]; the lane is one row longer
    verify(lane, tokens, parents)  a block in DFS pre-order at the lane's length: every row's logits
                                 [M, vocab]; nothing is kept until `commit`
    commit(lane, path)           keep a root path of the last block
    block(lane, tokens)          a chain block (default: `verify` of a chain)
    rollback(lane, keep)         keep the first `keep` rows of the last chain block (default: a commit)
    joint(items)                 [(lane, tokens, parents)] in the family's one pass over several lanes
                                 -> each lane's logits; None where the family has no such pass on a CPU
    state(lane)                  the cache state's sections (whole) and views (to the length), by the
                                 family's own names (its serving module's cache state class)
    length(lane)                 rows the lane holds

A family module (`families/<name>.py`) has `NEEDS` (what its kernels need on a CPU: "torch", "triton"
for the Triton interpreter, "host" for tests/fn_host.py's stand-ins) and `build(perturb=False) -> Driver`.
`perturb` moves one stored weight the row pass reads by one ulp (`one_ulp`): the script must see it.
"""

from __future__ import annotations

import importlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
ROOT = os.path.dirname(TESTS)
for _p in (TESTS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: every family with a tiny model on a CPU, and what its kernels need there
FAMILIES = {
    "qwen3_5": "torch",          # the 27B, engine/model.py (the refactor gate's model)
    "flashnext": "host",         # Flash-Next on its small pack with the host stand-ins
    "lfm2_moe": "triton",
    "flint": "triton",
    "nemotron_h": "triton",
    "hy4_flash": "torch",
    "lightonocr": "torch",
    "paddleocr_vl": "torch",
    "qwen3_5_moe": "host",       # Ornith on a small pack with Flash-Next's host stand-ins and its attention's reference
    "qline": "host",             # the made-up family of the Qwen line, library ops only (R71a)
    "lingsante": "host",         # LingSante's description on its host kernel group (ENG-599)
    "nemochonk": "torch",        # NemoChonk hybrid GDP-3 + DSA Sparse MQA + Shortcut Latent MoE
}
#: families with no tree before them to compare with (P1's job runs the served families only): the made-up family,
#: and newly added families until a tree before it holds its tiny model
MADE_UP = {"qline", "lingsante", "nemochonk"}


def cpu_env(needs: str) -> dict:
    """The environment a family's process takes on a CPU: the Triton interpreter for Triton kernels."""
    return {"TRITON_INTERPRET": "1"} if needs == "triton" else {}


def family(name: str):
    """The family's module (`families/<name>.py`)."""
    if name not in FAMILIES:
        raise KeyError(f"no family {name!r}; known: {sorted(FAMILIES)}")
    return importlib.import_module(f"families.{name}")


def chain(n: int) -> list[int]:
    return list(range(-1, n - 1))


_BITS = None


def one_ulp(t) -> None:
    """Element 0 of `t` one unit in the last place up, in place (its bit pattern plus one)."""
    import torch
    global _BITS
    if _BITS is None:
        _BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32,
                 torch.float64: torch.int64}
    if not t.is_contiguous():
        raise ValueError("one_ulp needs a contiguous tensor (a view of the stored weight)")
    t.view(-1)[:1].view(_BITS[t.dtype]).add_(1)


def layout(sections: dict, views: list, length: int) -> dict:
    """The cache state as named tensors: each section whole ("s.<name>"), each view's rows below the
    length on its token axis ("v.<name>")."""
    out = {f"s.{k}": v for k, v in sections.items()}
    for name, t, ax in views:
        out[f"v.{name}"] = t.narrow(ax, 0, length)
    return out


class Driver:
    family = ""
    #: how the script's two lanes ran: "joint" (the family's one pass) or "lone" (each verify alone)
    joint_kind = "lone"

    def lane(self):
        raise NotImplementedError

    def prefill(self, lane, tokens: list[int]):
        raise NotImplementedError

    def decode(self, lane, token: int):
        raise NotImplementedError

    def verify(self, lane, tokens: list[int], parents: list[int]):
        raise NotImplementedError

    def commit(self, lane, path: list[int]) -> None:
        raise NotImplementedError

    def block(self, lane, tokens: list[int]):
        return self.verify(lane, tokens, chain(len(tokens)))

    def rollback(self, lane, keep: int) -> None:
        self.commit(lane, list(range(keep)))

    def joint(self, items: list):
        return None

    def state(self, lane) -> dict:
        raise NotImplementedError

    def length(self, lane) -> int:
        raise NotImplementedError


class BoardDriver(Driver):
    """The engine shape LFM2.5, Flint and NemotronH share: `prefill`, `stage` + `step` (the caller moves
    the length), `verify` (the logits in the row buffers of its width), `commit`, `verify_multi` (each
    state's row buffers). The cache state is the family's serving class over the state."""

    joint_kind = "joint"

    def __init__(self, family: str, eng, cache_state, cap: int):
        self.family, self.eng, self.cache_state, self.cap = family, eng, cache_state, cap

    def lane(self):
        return self.eng.new_state(self.cap)

    def prefill(self, st, tokens):
        import torch
        return self.eng.prefill(torch.tensor(tokens), st)[-1].float().clone()

    def decode(self, st, token):
        self.eng.stage(int(token), st)
        lg = self.eng.step(st)[0].clone()
        st.length += 1
        return lg

    def verify(self, st, tokens, parents):
        M = len(tokens)
        self.eng.verify(list(tokens), list(parents), st)
        return self.eng._rb[M]["logits"][:M].clone()

    def commit(self, st, path):
        self.eng.commit(st, list(path))

    def joint(self, items):
        rbs = self.eng.verify_multi([(list(t), list(p), st) for st, t, p in items])
        return [rb["logits"][:len(t)].clone() for rb, (_, t, _) in zip(rbs, items)]

    def state(self, st):
        cs = self.cache_state(types.SimpleNamespace(st=st))
        return layout(cs.sections(), cs.views(), st.length)

    def length(self, st):
        return st.length
