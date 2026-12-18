"""Shared grouped-expert dispatch (`ExpertBank.bind`) across MXFP4, MXFP8, NVFP4, EXL3, and plain BF16 banks.

Separates expert storage format (`MXFP4MoEBank`, `MXFP8MoEBank`, `NVFP4MoEBank`, `PlainMoEBank`, EXL3 banks)
and activation semantics (`swiglu`, `relu2`, `clamped_relu2`) from model families so any declarative family
can run native weights or quantized overlays through the same `mlp.experts` / `mlp.moe` ops without bespoke
per-family MoE engines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from engine.methods.ops.base import Props, check_regime

ACTIVATIONS = ("swiglu", "relu2", "clamped_relu2")


def apply_expert_activation(
    h: torch.Tensor,
    activation: str,
    *,
    gated: bool,
    clamp_scale: float | None = None,
) -> torch.Tensor:
    """Reference activation applied inside an expert FFN (FP32 transcendental, rounded back to `h.dtype`)."""
    if activation == "swiglu":
        if not gated:
            raise ValueError("swiglu requires a gated w13 projection")
        I = h.shape[-1] // 2
        return F.silu(h[..., :I]) * h[..., I:]
    if gated:
        raise ValueError(f"{activation!r} expects a non-gated single w1 projection")
    if activation == "relu2":
        r = F.relu(h.float())
        return (r * r).to(h.dtype)
    if activation == "clamped_relu2":
        if clamp_scale is None or clamp_scale <= 0:
            raise ValueError(f"clamped_relu2 requires clamp_scale > 0, got {clamp_scale!r}")
        if h.is_cuda and h.dtype == torch.bfloat16:
            from tools.k_wide_residual import HAVE_TRITON, clamped_relu2_cuda

            if HAVE_TRITON:
                return clamped_relu2_cuda(h, float(clamp_scale))
        xf = h.float()
        clamped = (float(clamp_scale) * torch.tanh(xf * (1.0 / float(clamp_scale)))).to(h.dtype)
        return torch.relu(clamped).square()
    raise ValueError(f"unsupported expert activation {activation!r}; expected one of {ACTIVATIONS}")


@dataclass
class PlainMoEBank:
    """Plain floating-point (BF16/FP16/FP32) 3D expert bank for CPU/reference tests and unquantized models."""

    w1: torch.Tensor  # [E, N1, H]
    w2: torch.Tensor  # [E, H_out, I]
    E: int
    gated: bool = False
    activation: str = "clamped_relu2"
    clamp_scale: float | None = 16.0

    @property
    def nbytes(self) -> int:
        return int(self.w1.numel()) * int(self.w1.element_size()) + int(self.w2.numel()) * int(self.w2.element_size())

    def dequant_expert(self, ex: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w1[ex].to(dtype), self.w2[ex].to(dtype)


class ExpertProduct:
    """Bound grouped expert product: `ep(x [M, H], expert_ids [M, S]) -> yd [M*S, H_out] fp32`."""

    def __init__(self, fn: Callable, props: Props, launches: tuple = (), scalars: dict | None = None):
        self.fn, self.props, self.launches, self.scalars = fn, props, tuple(launches), dict(scalars or {})

    def __call__(self, x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        return self.fn(x, expert_ids)


def _reference_expert_rows(
    x: torch.Tensor,
    ids: torch.Tensor,
    bank,
    *,
    gated: bool,
    activation: str,
    clamp_scale: float | None,
) -> torch.Tensor:
    """Exact row-invariant reference (`M=1` == `M=K` bitwise) over any bank exposing `dequant_expert(ex, dtype)`."""
    M, S = ids.shape
    H_out = int(getattr(bank, "out_size", bank.w2.shape[1]))
    yd = torch.empty((M * S, H_out), dtype=torch.float32, device=x.device)
    if M == 0 or S == 0:
        return yd
    dt = x.dtype
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    ids_cpu = ids.detach().cpu().tolist()
    for m in range(M):
        xm = x[m : m + 1]
        for s in range(S):
            ex = int(ids_cpu[m][s])
            if ex < 0 or ex >= bank.E:
                yd[m * S + s].zero_()
                continue
            pair = cache.get(ex)
            if pair is None:
                w1, w2 = bank.dequant_expert(ex, dtype=dt)
                pair = (w1, w2)
                cache[ex] = pair
            w1, w2 = pair
            h = F.linear(xm, w1)
            a = apply_expert_activation(h, activation, gated=gated, clamp_scale=clamp_scale)
            yd[m * S + s] = F.linear(a, w2).float().squeeze(0)
    return yd


def _reference_expert_chunk(
    x: torch.Tensor,
    ids: torch.Tensor,
    bank,
    *,
    gated: bool,
    activation: str,
    clamp_scale: float | None,
) -> torch.Tensor:
    """Grouped reference for prompt chunks: each hit expert dequantized once over its assigned rows."""
    T, S = ids.shape
    H_out = int(getattr(bank, "out_size", bank.w2.shape[1]))
    yd = torch.zeros((T * S, H_out), dtype=torch.float32, device=x.device)
    if T == 0 or S == 0:
        return yd
    flat = ids.reshape(-1).long()
    safe = torch.where((flat >= 0) & (flat < bank.E), flat, torch.full_like(flat, bank.E))
    order = torch.argsort(safe, stable=True)
    counts = torch.bincount(safe, minlength=bank.E + 1).tolist()
    dt = x.dtype
    o = 0
    for ex in range(bank.E):
        cnt = counts[ex]
        if not cnt:
            continue
        pairs = order[o : o + cnt]
        o += cnt
        w1, w2 = bank.dequant_expert(ex, dtype=dt)
        xm = x.index_select(0, pairs // S)
        h = F.linear(xm, w1)
        a = apply_expert_activation(h, activation, gated=gated, clamp_scale=clamp_scale)
        yd[pairs] = F.linear(a, w2).float()
    return yd


def bind_expert_bank(
    bank,
    regime: str,
    device=None,
    rows: int | None = None,
    *,
    activation: str | None = None,
    clamp_scale: float | None = None,
) -> ExpertProduct:
    """Bind a shared expert bank for `regime` (`row` / `block` / `chunk`) and `device`."""
    check_regime(regime)
    from engine.methods.formats.mxfp4 import MXFP4MoEBank
    from tools.exl3_relu2 import Relu2Bank

    act = activation if activation is not None else getattr(bank, "activation", "swiglu")
    cs = clamp_scale if clamp_scale is not None else getattr(bank, "clamp_scale", None)
    gated = bool(getattr(bank, "gated", act == "swiglu"))
    is_cuda = device is not None and torch.device(device).type == "cuda"

    if isinstance(bank, Relu2Bank):
        if regime == "chunk":
            from tools import exl3_relu2 as _ER
            cut_inv = (not is_cuda) or (_ER.CHUNK_CUT <= 0)
            return ExpertProduct(
                lambda x, ids: bank.moe_relu2_chunk(x, ids),
                Props(True, "R", not is_cuda) if cut_inv else Props(False, "G", False),
                launches=("exl3_relu2.moe_relu2_chunk",),
                scalars={"bank": "Relu2Bank", "activation": bank.activation, "clamp_scale": bank.clamp_scale, "gated": False},
            )
        return ExpertProduct(
            lambda x, ids: bank.moe_relu2(x, ids),
            Props(True, "R", False),
            launches=("exl3_relu2.moe_relu2",),
            scalars={"bank": "Relu2Bank", "activation": bank.activation, "clamp_scale": bank.clamp_scale, "gated": False},
        )

    if isinstance(bank, MXFP4MoEBank):
        if is_cuda:
            from tools.k_mxfp4_moe import mxfp4_moe_chunk, mxfp4_moe_rows

            aligned_sm121 = (
                (not gated)
                and ((int(bank.w1.shape[2]) * 2) % 64) == 0
                and (bank.intermediate_size % 64) == 0
            )
            if regime == "chunk":
                return ExpertProduct(
                    lambda x, ids: mxfp4_moe_chunk(x, ids, bank, activation=act, clamp_scale=cs),
                    Props(True, "R", True) if aligned_sm121 else Props(False, "G", False),
                    launches=("k_mxfp4_moe.mxfp4_moe_chunk",),
                    scalars={"bank": "MXFP4MoEBank", "activation": act, "clamp_scale": cs, "gated": gated},
                )
            return ExpertProduct(
                lambda x, ids: mxfp4_moe_rows(x, ids, bank, activation=act, clamp_scale=cs),
                Props(True, "R", True) if aligned_sm121 else Props(True, "R", False),
                launches=("k_mxfp4_moe.mxfp4_moe_rows",),
                scalars={"bank": "MXFP4MoEBank", "activation": act, "clamp_scale": cs, "gated": gated},
            )
        if regime == "chunk":
            return ExpertProduct(
                lambda x, ids: _reference_expert_chunk(x, ids, bank, gated=gated, activation=act, clamp_scale=cs),
                Props(False, "G", False),
                launches=("expert_bank.reference_chunk",),
                scalars={"bank": "MXFP4MoEBank", "activation": act, "clamp_scale": cs, "gated": gated},
            )
        return ExpertProduct(
            lambda x, ids: _reference_expert_rows(x, ids, bank, gated=gated, activation=act, clamp_scale=cs),
            Props(True, "R", False),
            launches=("expert_bank.reference_rows",),
            scalars={"bank": "MXFP4MoEBank", "activation": act, "clamp_scale": cs, "gated": gated},
        )

    if isinstance(bank, PlainMoEBank):
        if regime == "chunk":
            return ExpertProduct(
                lambda x, ids: _reference_expert_chunk(x, ids, bank, gated=gated, activation=act, clamp_scale=cs),
                Props(False, "G", False),
                launches=("expert_bank.plain_chunk",),
                scalars={"bank": "PlainMoEBank", "activation": act, "clamp_scale": cs, "gated": gated},
            )
        return ExpertProduct(
            lambda x, ids: _reference_expert_rows(x, ids, bank, gated=gated, activation=act, clamp_scale=cs),
            Props(True, "R", False),
            launches=("expert_bank.plain_rows",),
            scalars={"bank": "PlainMoEBank", "activation": act, "clamp_scale": cs, "gated": gated},
        )

    raise TypeError(f"bind_expert_bank: unsupported expert bank type {type(bank).__name__}")


__all__ = [
    "ACTIVATIONS",
    "ExpertProduct",
    "PlainMoEBank",
    "apply_expert_activation",
    "bind_expert_bank",
]
