"""`residual.wide`: multi-stream static-logit wide residuals with optional pre-mixer shortcut carry.

State carried between sites is `(R, saved_shortcut)` where:
  - `R` has shape `[M, S, H]` (e.g., `S = 3` residual streams in BF16).
  - `saved_shortcut` is `None`, or `[M, H]` pre-mixer normed shortcut captured before a mixer site so
    a following dual-input sublayer (such as shortcut MoE) reads `[M, 2, H] = stack(x_short, x_ffn)`.

Exact reference math (matching wide-residual streams with independent sigmoid readers & retention):
  - Read:      `r = sum_s bf16(sigmoid(read_logit[s])) * R[:, s, :]` -> `rmsnorm(bf16(r), norm_w, eps)`
  - Write:     `w_s = 2 * sigmoid(write_logit[s])`
               `a_s = 1 - max_forget * sigmoid(-retention_logit[s])`
               `R'_s = bf16(a_s * R_s + w_s * u)`

All seam steps operate independently per token row (`Props(True, "R", True)`), enabling joint multi-lane
execution (`seam == "once"`) with zero changes to `passes/plan.py`.
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import Props, Residual, Step, check_regime
from engine.methods.ops.registry import register


def wide_read_rmsnorm_reference(
    R: torch.Tensor,
    read_logit: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact per-row wide-residual read + RMSNorm matching reference rounding boundaries."""
    M, S, H = R.shape
    dt = norm_w.dtype
    rl = read_logit.float()
    factors = (1.0 / (1.0 + torch.exp(-rl))).to(R.dtype).float()  # [S]
    mix = torch.zeros((M, H), dtype=torch.float32, device=R.device)
    for s in range(S):
        mix = mix + factors[s] * R[:, s, :].float()
    x = mix.to(dt).float()
    var = (x * x).sum(dim=-1, keepdim=True) / float(H)
    return (x * torch.rsqrt(var + eps) * norm_w.float()).to(dt)


def wide_write_reference(
    R: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    """Exact per-row wide-residual write + retention across `S` streams."""
    S = R.shape[1]
    u = update.float()
    wl = write_logit.float()
    retl = retention_logit.float()
    w = torch.sigmoid(wl) * 2.0
    a = 1.0 - max_forget * torch.sigmoid(-retl)
    out = torch.empty_like(R)
    for s in range(S):
        out[:, s, :] = (R[:, s, :].float() * a[s] + u * w[s]).to(R.dtype)
    return out


def _use_cuda_wide(R: torch.Tensor) -> bool:
    return R.is_cuda and R.dtype == torch.bfloat16


@register
class ResidualWide(Residual):
    name = "residual.wide"

    def __init__(self, streams: int = 3, eps: float = 1e-5, max_forget: float = 0.1):
        self.S = int(streams)
        self.eps = float(eps)
        self.max_forget = float(max_forget)

    def _sc(self, **kw) -> dict:
        return {"streams": self.S, "eps": self.eps, "max_forget": self.max_forget, **kw}

    def begin_step(self, regime: str, device=None) -> Step:
        check_regime(regime)
        S = self.S

        def run(ctx, e: torch.Tensor):
            # Replicate initial embedding across all S residual streams: [M, S, H]
            return (e.unsqueeze(1).expand(-1, S, -1).contiguous(), None, None)

        return Step(
            self.name,
            f"{self.name}.begin/{regime}",
            run,
            Props(True, "R", True),
            launches=("wide_expand",),
            scalars=self._sc(),
        )

    def open_step(
        self,
        regime: str,
        device=None,
        read_logit=None,
        norm=None,
        save_shortcut: tuple | None = None,
        take_shortcut: bool = False,
        fused_prev: bool = False,
    ) -> Step:
        check_regime(regime)
        if read_logit is None or norm is None:
            raise ValueError("residual.wide open_step requires read_logit and norm")
        eps = self.eps
        is_cuda = device is not None and torch.device(device).type == "cuda"
        sc_logit, sc_norm = save_shortcut if save_shortcut is not None else (None, None)

        def run(ctx, s):
            R, saved, pre_x = s if len(s) == 3 else (s[0], s[1], None)
            if pre_x is not None:
                if take_shortcut:
                    if saved is None:
                        raise RuntimeError("residual.wide take_shortcut=True with no saved shortcut")
                    return (saved, pre_x), None, (R, None, None)
                return pre_x, None, (R, saved, None)
            if _use_cuda_wide(R):
                from tools.k_wide_residual import wide_read_rmsnorm

                if sc_logit is not None:
                    x, x_short = wide_read_rmsnorm(R, read_logit, norm, eps, sc_logit, sc_norm)
                    return x, None, (R, x_short, None)
                x = wide_read_rmsnorm(R, read_logit, norm, eps)
            else:
                x = wide_read_rmsnorm_reference(R, read_logit, norm, eps)
                if sc_logit is not None:
                    x_short = wide_read_rmsnorm_reference(R, sc_logit, sc_norm, eps)
                    return x, None, (R, x_short, None)
            if take_shortcut:
                if saved is None:
                    raise RuntimeError("residual.wide take_shortcut=True with no saved shortcut")
                return (saved, x), None, (R, None, None)
            return x, None, (R, saved, None)

        launches = () if fused_prev else (("k_wide_residual.read_rmsnorm",) if is_cuda else ("wide_read_rmsnorm_ref",))
        return Step(
            self.name,
            f"{self.name}.open/{regime}",
            run,
            Props(True, "R", True),
            launches=launches,
            scalars=self._sc(
                width=int(norm.shape[-1]),
                save_shortcut=sc_logit is not None,
                take_shortcut=bool(take_shortcut),
                fused_prev=bool(fused_prev),
            ),
        )

    def close_step(
        self,
        regime: str,
        device=None,
        write_logit=None,
        retention_logit=None,
        absorb=None,
        next_read: tuple | None = None,
    ) -> Step:
        check_regime(regime)
        if absorb is not None:
            raise ValueError("residual.wide does not support absorb")
        if write_logit is None or retention_logit is None:
            raise ValueError("residual.wide close_step requires write_logit and retention_logit")
        max_forget = self.max_forget
        eps = self.eps
        is_cuda = device is not None and torch.device(device).type == "cuda"
        if next_read is not None:
            n_rl, n_norm, n_sc = next_read
            n_sc_rl, n_sc_norm = n_sc if n_sc is not None else (None, None)
        else:
            n_rl = n_norm = n_sc_rl = n_sc_norm = None

        def run(ctx, s, y, carry):
            R, saved = s[0], s[1]
            if n_rl is not None:
                if _use_cuda_wide(R):
                    from tools.k_wide_residual import wide_write_and_read_rmsnorm

                    if n_sc_rl is not None:
                        R_new, x_next, x_short = wide_write_and_read_rmsnorm(
                            R, y, write_logit, retention_logit, max_forget, n_rl, n_norm, eps, n_sc_rl, n_sc_norm
                        )
                        return (R_new, x_short, x_next)
                    R_new, x_next = wide_write_and_read_rmsnorm(
                        R, y, write_logit, retention_logit, max_forget, n_rl, n_norm, eps
                    )
                    return (R_new, saved, x_next)
                R_new = wide_write_reference(R, y, write_logit, retention_logit, max_forget)
                x_next = wide_read_rmsnorm_reference(R_new, n_rl, n_norm, eps)
                if n_sc_rl is not None:
                    x_short = wide_read_rmsnorm_reference(R_new, n_sc_rl, n_sc_norm, eps)
                    return (R_new, x_short, x_next)
                return (R_new, saved, x_next)
            if _use_cuda_wide(R):
                from tools.k_wide_residual import wide_write

                R_new = wide_write(R, y, write_logit, retention_logit, max_forget)
            else:
                R_new = wide_write_reference(R, y, write_logit, retention_logit, max_forget)
            return (R_new, saved, None)

        if n_rl is not None:
            launches = ("k_wide_residual.write_and_read_rmsnorm",) if is_cuda else ("wide_write_read_ref",)
        else:
            launches = ("k_wide_residual.write",) if is_cuda else ("wide_write_ref",)
        return Step(
            self.name,
            f"{self.name}.close/{regime}",
            run,
            Props(True, "R", True),
            launches=launches,
            scalars=self._sc(fused_next=n_rl is not None, fused_next_sc=n_sc_rl is not None),
        )

    def pre_step(self, regime: str, device=None, step=None) -> Step:
        check_regime(regime)

        def run(ctx, s):
            R, saved = s[0], s[1]
            # Pre-site op (e.g., ImageRows) modifies token rows before wide residual splits or across streams
            R_new = step(ctx, R)
            return (R_new, saved) if len(s) == 2 else (R_new, saved, None)

        return Step(
            self.name,
            f"{self.name}.pre/{regime}",
            run,
            step.props,
            launches=step.launches,
            subs=(step,),
        )

    def end_step(self, regime: str, device=None, read_logit=None, norm=None, fused_prev: bool = False) -> Step:
        check_regime(regime)
        if read_logit is None or norm is None:
            raise ValueError("residual.wide end_step requires read_logit and norm")
        eps = self.eps
        is_cuda = device is not None and torch.device(device).type == "cuda"

        def run(ctx, s):
            if len(s) == 3 and s[2] is not None:
                return s[2]
            R = s[0]
            if _use_cuda_wide(R):
                from tools.k_wide_residual import wide_read_rmsnorm

                return wide_read_rmsnorm(R, read_logit, norm, eps)
            return wide_read_rmsnorm_reference(R, read_logit, norm, eps)

        launches = () if fused_prev else (("k_wide_residual.read_rmsnorm",) if is_cuda else ("wide_read_rmsnorm_ref",))
        return Step(
            self.name,
            f"{self.name}.end/{regime}",
            run,
            Props(True, "R", True),
            launches=launches,
            scalars=self._sc(width=int(norm.shape[-1]), fused_prev=bool(fused_prev)),
        )

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("a residual binds its open and close at each site")


__all__ = ["ResidualWide", "wide_read_rmsnorm_reference", "wide_write_reference"]
