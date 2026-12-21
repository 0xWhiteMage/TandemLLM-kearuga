"""Flash-Next's tiny model: its engine on the small pack in the served layout with the kernels' host stand-ins
(tests/fn_host.py `kernels`, `whole`), driven through its serving object as tests/test_fn_split_state.py drives
it (the decode and verify graphs on the stand-in's capture and replay). A lane is a serving object over the
same engine. The engine's own joint pass (`verify_multi`) needs the CUDA build: each lane verifies alone here.
The cache state is `FlashNextCacheState`'s."""

from __future__ import annotations

from families.base import Driver, layout, one_ulp

NEEDS = "host"
CAP = 256
#: a bfloat16 weight the row pass reads at layer 0 (propagates to every layer, state, and logit)
PERTURB = "layers.0.linear_attn.norm.weight"


class _Patch:
    """The part of a monkeypatch tests/fn_host.py `kernels` uses; never undone (the process is the family's)."""

    def setattr(self, target, name, value, raising=True):
        if raising and not hasattr(target, name):
            raise AttributeError(name)
        setattr(target, name, value)


class FlashNextDriver(Driver):
    family = "flashnext"
    joint_kind = "lone"

    def __init__(self, eng):
        self.eng = eng

    def lane(self):
        from engine.models.flashnext.serving import FlashNextServing
        return FlashNextServing(self.eng, CAP)

    def prefill(self, srv, tokens):
        import torch
        return srv.forward(torch.tensor(tokens), 0).reshape(-1).float().clone()

    def decode(self, srv, token):
        import torch
        return srv.forward(torch.tensor([int(token)]), srv.kv.length).reshape(-1).float().clone()

    def verify(self, srv, tokens, parents):
        import torch
        return srv.forward_tree(torch.tensor(tokens), list(parents), srv.kv.length).float().clone()

    def commit(self, srv, path):
        srv.commit_tree(list(path))

    def block(self, srv, tokens):
        import torch
        return srv.forward_block(torch.tensor(tokens), srv.kv.length).float().clone()

    def rollback(self, srv, keep):
        srv.rollback_to(int(keep))

    def state(self, srv):
        cs = srv.cache_state()
        return layout(cs.sections(), cs.views(), srv.kv.length)

    def length(self, srv):
        return srv.kv.length


_PATCHED: list = []


def build(perturb: bool = False) -> Driver:
    import fn_host
    if not _PATCHED:                    # once a process: a second call would wrap the wrapped passes again
        _PATCHED.append(fn_host.kernels(_Patch()))
    eng, _ = fn_host.whole(max_len=CAP)
    if perturb:
        if PERTURB not in eng.W:
            raise KeyError(f"{PERTURB} is not among the loaded weights")
        one_ulp(eng.W[PERTURB])
    return FlashNextDriver(eng)
