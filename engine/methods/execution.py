"""Device operations for a serving plan. Hardware profiles supply tuning data separately."""

from __future__ import annotations

from contextlib import nullcontext

import torch


class Execution:
    """Bound to a torch device. An eager backend needs neither streams nor graph support."""

    def __init__(self, device, *, capture=True):
        self.device = torch.device(device)
        kind = self.device.type
        if kind not in ("cpu", "cuda", "mps", "xpu"):
            raise ValueError(f"unsupported runtime device {self.device}")
        self.name = "rocm" if kind == "cuda" and getattr(torch.version, "hip", None) else kind
        self.api = getattr(torch, kind) if kind != "cpu" else None
        self.streams = kind in ("cuda", "xpu")
        self.can_capture = bool(capture and self.name == "cuda" and hasattr(self.api, "CUDAGraph"))
        self.pinned = kind == "cuda"

    def context(self):
        if self.streams and self.device.index is not None:
            return self.api.device(self.device)
        return nullcontext()

    def empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def transfer(self, tensor, *, non_blocking=False):
        return tensor.to(self.device, non_blocking=non_blocking)

    def event(self):
        if self.streams:
            with self.context():
                ev = self.api.Event(enable_timing=True)
                ev.record()
                return ev
        return None

    def sync(self, *, stream=False):
        if self.api is not None:
            with self.context():
                if stream and self.streams:
                    self.api.current_stream().synchronize()
                else:
                    self.api.synchronize()

    def trim(self):
        if self.api is not None and self.api.is_available():
            with self.context():
                self.api.empty_cache()

    def capture(self, fn, warmups, graph_set):
        from engine import capture_lock
        if not self.can_capture:
            raise RuntimeError(f"capture unavailable on {self.name}")
        with self.context():
            api = self.api
            current = api.current_stream()
            stream = api.Stream()
            stream.wait_stream(current)
            with api.stream(stream):
                for _ in range(warmups):
                    fn()
            current.wait_stream(stream)
            graph = api.CUDAGraph()
            kw = {} if graph_set is None else dict(stream=graph_set.stream(), pool=graph_set.pool())
            with capture_lock.LOCK, api.graph(graph, **kw):
                fn()
            api.synchronize()
            return graph

    def topology(self):
        """Query only at planning or inspection time. Free bytes are a point-in-time sample."""
        unified = self.name == "mps"
        free = total = None
        ordinal = self.device.index
        if self.streams:
            with self.context():
                ordinal = self.api.current_device()
                if self.name == "cuda":
                    from tools import gpu
                    unified = gpu.profile(self.device).unified_memory
                if hasattr(self.api, "mem_get_info"):
                    free, total = self.api.mem_get_info()
        return dict(backend=self.name, ordinal=ordinal, capture=self.can_capture,
                    pool="host" if self.name == "cpu" else "unified" if unified else "device",
                    free_bytes=free, total_bytes=total)


def bind(device=None, *, capture=True):
    """Choose one backend before building a model. An explicit device is never substituted."""
    if isinstance(device, Execution):
        return device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return Execution(device, capture=capture)
