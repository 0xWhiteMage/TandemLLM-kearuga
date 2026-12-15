"""Small dense and recurrent descriptions that exercise the shared runtime without a checkpoint."""

from __future__ import annotations

import hashlib

DEFAULT = {"hidden_size": 32, "vocab_size": 128, "intermediate_size": 48, "seed": 17}


def scaffold(config):
    """Keep the fixture small even when reading metadata from a large checkpoint."""
    dims = dict(DEFAULT)
    for k in dims:
        n = config.get(k, dims[k])
        if type(n) is not int or not 1 <= n <= 2**31 - 1:
            raise ValueError(f"{k} must be a positive integer")
        dims[k] = min(n, 256) if k != "seed" else n
    h, v, w = (dims[k] for k in ("hidden_size", "vocab_size", "intermediate_size"))
    if v < 16:
        raise ValueError("the example needs at least 16 vocabulary entries")
    return dict(config=dims, tensors={"embed": [v, h], "gate_up": [2*w, h], "down": [h, w],
                                      "norm": [h], "head": [v, h]})


def _norm(h, delta, w, eps):
    import torch
    if delta is not None:
        h = h + delta
    return h, h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * w


class _ThreeTap:
    """Two previous inputs, indexed by parent or by negative history offsets."""

    @staticmethod
    def window_src(parents, taps):
        return [[parents[p] if p >= 0 else -1, p if p >= 0 else -2] for p in parents]

    @staticmethod
    def conv_rows(bcx, state, wc, src, rec, y=None, write=False):
        import torch
        b, c, x = bcx.chunk(3, -1)
        bx = b * x
        rec[:len(bx)].copy_(bx)
        previous = torch.cat((state, bx))[torch.where(src < 0, -1 - src, src + 2).long()]
        z = c * (previous[:, 0] * wc[:, 0] + previous[:, 1] * wc[:, 1] + bx * wc[:, 2])
        if write:
            state.copy_(torch.cat((state, bx))[-2:])
        return z if y is None else y.copy_(z)


def runtime(spec, backend, recurrent=False):
    import torch
    from engine.methods.formats.bf16_rows import row_invariant_bf16
    from engine.methods.ops.embed import Embed
    from engine.methods.ops.head import Head
    from engine.methods.ops.linear import Linear
    from engine.methods.ops.mix_conv import MixConv
    from engine.methods.ops.mlp_dense import DenseMLP
    from engine.methods.ops.pick import Pick
    from engine.methods.ops.residual_add import ResidualAdd
    from engine.methods.passes.plan import Model, Site
    from engine.methods.passes.runtime import Runtime

    if scaffold(spec["config"]) != spec:
        raise ValueError("fixture shapes do not match its configuration")
    shape = spec["tensors"]
    v, h = shape["embed"]
    g = torch.Generator().manual_seed(spec["config"]["seed"])

    def weight(size):
        return backend.transfer(torch.randn(size, generator=g, dtype=torch.float32) / h**0.5)

    # FP32 reference. No device-specific kernel or checkpoint loader is required.
    formats = [row_invariant_bf16(backend.device, 32)]
    norm = backend.transfer(torch.ones(h))
    sites = []
    if recurrent:
        conv = MixConv(0, Linear(weight((3*h, h)), formats), Linear(weight((h, h)), formats),
                       weight((h, 3)), h, 3, _ThreeTap(), dtype=torch.float32)
        sites.append(Site(conv, close={"next_norm": norm}))
    mlp = DenseMLP(Linear(weight(shape["down"]), formats), shape["down"][1],
                   gate_up=Linear(weight(shape["gate_up"]), formats))
    sites.append(Site(mlp, close={"next_norm": norm}))
    model = Model(Embed(weight(shape["embed"])), ResidualAdd(_norm, 1e-5), sites,
                  Head(weight(shape["head"]), formats), Pick(), v, h, dtype=torch.float32,
                  begin={"norm": norm}, block_rows=8, chunk_rows=16)
    return Runtime(model, backend, max_len=64)


def exercise(rt):
    import torch
    from engine.methods.passes.graphs import GraphCache
    state = rt.new_state()
    values = [rt.prompt(state, [1, 3, 5, 7], chunk=2).clone()]
    saved = {k: v.clone() for k, v in state.sections().items()}
    gc = GraphCache(backend=rt.backend)
    # Conformance uses the eager path on every vendor, including CUDA.
    def decode(st):
        out = rt.decode(9, st, graphs=gc)["logits"].clone()
        st.length += 1
        return out
    y = decode(state)
    restored = rt.new_state()
    restored.length = 4
    for k, v in restored.sections().items():
        v.copy_(saved[k])
    if not torch.equal(y, decode(restored)):
        raise ValueError("state restore changed decode output")
    values.append(y)
    fresh = rt.new_state()
    if not torch.equal(rt.prompt(fresh, [1, 3, 5, 7], chunk=2), values[0]):
        raise ValueError("a restarted lane retained previous state")
    if any(v.device.type != rt.device.type for v in values + list(saved.values())):
        raise ValueError("operation left the selected device")
    return [v.cpu() for v in values]


def select(name):
    import torch
    from engine.methods.execution import bind
    if name == "rocm" and not getattr(torch.version, "hip", None):
        raise ValueError("ROCm requires a HIP build of PyTorch")
    backend = bind("cuda" if name == "rocm" else name, capture=False)
    if name == "cuda" and backend.name != "cuda":
        raise ValueError("CUDA requires an NVIDIA build of PyTorch")
    if backend.api is not None and not backend.api.is_available():
        raise ValueError(f"{name} unavailable")
    if backend.device.type == "mps":
        import os
        if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise ValueError("disable MPS CPU fallback before conformance")
    return backend


def conformance(spec, name):
    import torch
    from engine.methods.execution import bind
    backend = select(name)
    result = {"runtime": backend.topology(), "torch": torch.__version__, "models": {},
              "status": "Reference" if backend.name == "cpu" else "Experimental"}
    if backend.streams:
        result["accelerator"] = backend.api.get_device_name(backend.device)
        result["runtime_version"] = torch.version.hip or torch.version.cuda
    with backend.context():
        event = backend.event()
        if event is not None:
            event.synchronize()
        for recurrent in (False, True):
            rt = runtime(spec, backend, recurrent)
            outputs = exercise(rt)
            expected = exercise(runtime(spec, bind("cpu"), recurrent))
            for actual, ref in zip(outputs, expected):
                torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-5)
                if not torch.equal(actual.argmax(-1), ref.argmax(-1)):
                    raise ValueError("greedy token mismatch")
            backend.sync()
            plans = {k: rt.plan(k).digest() for k in ("row", "block", "chunk")}
            result["models"]["recurrent" if recurrent else "dense"] = dict(
                plans=plans, precision="float32", device=str(rt.device),
                outputs=[hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for v in outputs])
    return result
