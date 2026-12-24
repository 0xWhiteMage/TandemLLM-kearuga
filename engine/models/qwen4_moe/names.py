"""Qwen4-MoE checkpoint loader & tensor canonicalizer.

Supports streaming per-layer loading across:
  - Official BF16 (`Qwen/Qwen4-35B-A3B`): 3D `[E, 2I, H]` / `[E, H, I]` experts + BF16 sharded PLE
  - Official Block-128x128 FP8 (`Qwen/Qwen4-35B-A3B-FP8`): per-expert `F8_E4M3` + `weight_scale_inv` + FP8 PLE
  - ModelOpt NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`): per-expert block-16 NVFP4 + FP8 PLE + BF16 dense/MTP
  - Mixed ModelOpt NVFP4 + MXFP8 (`local-inference-lab/Qwen4-35B-A3B-NVFP4`): MXFP8 GDN/QSA + NVFP4 experts
  - On-the-fly (`QWEN4_EXPERTS_FMT=nvfp4|mxfp8`, `QWEN4_HC_INT8=1`) quantization for BF16/FP8 checkpoints
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import torch

from engine.methods.formats.mxfp8 import MXFP8MoEBank, MXFP8Weight
from engine.methods.formats.nvfp4 import NVFP4MoEBank, dequant_nvfp4_block16
from engine.models.qwen4_moe.config import Qwen4MoeConfig, load_qwen4_moe_config
from engine.models.qwen4_moe.ple import InMemoryNGramTable, NGramHash, ShardedSafetensorsNGramTable
from engine.settings import SETTINGS as _S

_PLE_SHARD_RE = re.compile(r"^layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")


def canonical(key: str) -> str | None:
    """Canonicalize Hugging Face Qwen4-MoE tensor names (`model.language_model.*` -> `*`, keep `mtp.*` & `lm_head.*`)."""
    if key.startswith(("model.visual.", "visual.", "vision_tower.", "audio.", "model.audio.")):
        return None
    if key.startswith("model.language_model."):
        return key[len("model.language_model."):]
    if key.startswith("model."):
        return key[len("model."):]
    return key


@dataclass
class Int8Rows:
    """Group-wise symmetric int8 row weight for `tools/fn_kernels.{gemv, mix_up, gemv_mix, mix_up_a}`."""

    q: torch.Tensor   # [N, K] int8
    s: torch.Tensor   # [N, K // G] fp32 (or [N] per-row)
    G: int = 64

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.q.shape[0]), int(self.q.shape[1]))

    @property
    def device(self):
        return self.q.device

    @property
    def dtype(self):
        return self.q.dtype

    def numel(self) -> int:
        return int(self.q.numel())

    def element_size(self) -> int:
        return 1

    def dequant(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        N, K = self.q.shape
        if self.s.ndim == 1 or self.s.shape[1] == 1:
            return (self.q.float() * self.s.reshape(N, 1).float()).to(dtype)
        ng = self.s.shape[1]
        g = K // ng
        return (self.q.float().view(N, ng, g) * self.s.float().unsqueeze(-1)).reshape(N, K).to(dtype)


def quant_int8_rows(w: torch.Tensor, group_size: int = 64) -> Int8Rows:
    """Symmetric group-wise int8 quantization compatible with `fn_kernels` (`G=64` or `128`)."""
    N, K = w.shape
    g = group_size if (K % group_size == 0) else K
    ng = K // g
    wf = w.float().view(N, ng, g)
    sc = (wf.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).contiguous()
    q = torch.round(wf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(N, K).contiguous()
    return Int8Rows(q=q, s=sc.reshape(N) if ng == 1 else sc, G=g)


@dataclass
class PlainExperts:
    """3D BF16/FP32 routed expert bank: `w13 [E, 2I, H]` (gate first, then up), `w2 [E, H, I]`."""

    w13: torch.Tensor
    w2: torch.Tensor
    E: int
    clamp: tuple[float, float] | None = None
    interleaved: bool = False


@dataclass
class NVFP4LinearWeight:
    """Block-16 NVFP4 2D linear weight (`[N, K//2]` uint8 + `[N, K//16]` e4m3fn + `[N]` fp32 row scale)."""

    w_q: torch.Tensor
    w_sf: torch.Tensor
    w_rs: torch.Tensor
    _fi_nv4: object = field(default=None, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.w_q.shape[0]), int(self.w_q.shape[1]) * 2)

    @property
    def N(self) -> int:
        return int(self.w_q.shape[0])

    @property
    def K(self) -> int:
        return int(self.w_q.shape[1]) * 2

    @property
    def device(self):
        return self.w_q.device

    @property
    def dtype(self):
        return self.w_q.dtype

    def numel(self) -> int:
        return int(self.w_q.numel())

    def element_size(self) -> int:
        return 1

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequant_nvfp4_block16(
            self.w_q, self.w_sf.view(torch.float8_e4m3fn), self.w_rs[:, None], out_dtype=dtype
        )


@dataclass
class LoadedQwen4Moe:
    W: dict
    experts: dict
    ple_tables: dict[int, object] = field(default_factory=dict)
    ple_hashes: dict[int, NGramHash] = field(default_factory=dict)
    mtp: dict = field(default_factory=dict)
    mtp_experts: dict = field(default_factory=dict)
    has_vision: bool = False
    idx: object = None
    notes: str = "bf16"

    def resident_files(self) -> list[str]:
        files: list[str] = []
        for tbl in self.ple_tables.values():
            rf = getattr(tbl, "resident_files", None)
            if callable(rf):
                files.extend(rf())
        return files


# ------------------------------------------------------------------ Weight helpers
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _encode_e2m1_packed(x: torch.Tensor) -> torch.Tensor:
    N, ng, _ = x.shape
    flat = x.reshape(N, ng * 16)
    sign = (flat < 0).to(torch.uint8) << 3
    ax = flat.abs()
    grid = _E2M1_POS.to(device=x.device)
    mids = 0.5 * (grid[:-1] + grid[1:])
    mag = torch.bucketize(ax, mids).to(torch.uint8)
    nib = (sign | mag).view(N, (ng * 16) // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _quant_mxfp8_block32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % 32 == 0, f"MXFP8 requires K % 32 == 0, got {K}"
    wf = w.float().view(*orig_shape[:-1], K // 32, 32)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(min=-127.0, max=127.0).to(torch.int32)
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    q = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(*orig_shape).contiguous()
    u8_exp = (exp + 127).to(torch.uint8).contiguous()
    return q, u8_exp


def _quant_nvfp4_expert_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E, N, K = w.shape
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got {K}"
    qs, sfs, s2s = [], [], []
    step = 32
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        ec = e1 - e0
        wf = w[e0:e1].float().view(ec, N, K // 16, 16)
        amax = wf.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)
        s2 = amax / (448.0 * 6.0)
        gmax = wf.abs().amax(dim=-1).clamp(min=1e-12)
        ms = (gmax / (6.0 * s2[:, None, None])).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
        eff = ms.float() * s2[:, None, None]
        scaled = (wf / eff.unsqueeze(-1)).clamp(-6.0, 6.0).reshape(ec * N, K // 16, 16)
        q_chunk = _encode_e2m1_packed(scaled).view(ec, N, K // 2)
        qs.append(q_chunk)
        sfs.append(ms)
        s2s.append(s2)
    return torch.cat(qs, dim=0).contiguous(), torch.cat(sfs, dim=0).contiguous(), torch.cat(s2s, dim=0).contiguous()


def _dequant_fp8_block128(w: torch.Tensor, scale_inv: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize block-128x128 FP8 (`Qwen/Qwen4-35B-A3B-FP8`) tensor `[N, K]`."""
    N, K = w.shape
    bn, bk = scale_inv.shape
    bh = (N + bn - 1) // bn
    bw = (K + bk - 1) // bk
    sc = scale_inv.float().repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[:N, :K]
    return (w.float() * sc).to(out_dtype).contiguous()


def _pop_nvfp4_linear(W: dict, base: str) -> NVFP4LinearWeight | None:
    if f"{base}.weight_packed" in W:
        q = W.pop(f"{base}.weight_packed").view(torch.uint8).contiguous()
        sf = W.pop(f"{base}.weight_scale").view(torch.uint8).contiguous()
        gs = W.pop(f"{base}.weight_global_scale").float().reshape(-1)
        W.pop(f"{base}.input_global_scale", None)
        outer = 1.0 / gs.clamp(min=1e-12)
        N = int(q.shape[0])
        rs = outer.expand(N).contiguous() if outer.numel() == 1 else outer.contiguous()
        return NVFP4LinearWeight(w_q=q, w_sf=sf, w_rs=rs)
    if f"{base}.weight_scale_2" in W and f"{base}.weight" in W and W[f"{base}.weight"].dtype == torch.uint8:
        q = W.pop(f"{base}.weight").view(torch.uint8).contiguous()
        sf = W.pop(f"{base}.weight_scale").view(torch.uint8).contiguous()
        s2 = W.pop(f"{base}.weight_scale_2").float().reshape(-1)
        W.pop(f"{base}.input_scale", None)
        N = int(q.shape[0])
        rs = s2.expand(N).contiguous() if s2.numel() == 1 else s2.contiguous()
        return NVFP4LinearWeight(w_q=q, w_sf=sf, w_rs=rs)
    return None


def _pop_mxfp8_linear(W: dict, base: str) -> MXFP8Weight | None:
    wk, sk = f"{base}.weight", f"{base}.weight_scale"
    if wk in W and sk in W and f"{base}.weight_scale_2" not in W:
        w = W[wk]
        sc = W[sk]
        if torch.is_tensor(w) and w.dtype == torch.float8_e4m3fn and sc.dtype == torch.uint8:
            W.pop(wk)
            W.pop(sk)
            W.pop(f"{base}.input_scale", None)
            W.pop(f"{base}.k_scale", None)
            W.pop(f"{base}.v_scale", None)
            return MXFP8Weight(weight=w.contiguous(), scale_inv=sc.contiguous())
    return None


def _pop_linear(W: dict, base: str):
    """Pop NVFP4, MXFP8, block-128 FP8, or plain tensor weight at `base`."""
    nv = _pop_nvfp4_linear(W, base)
    if nv is not None:
        return nv
    mx = _pop_mxfp8_linear(W, base)
    if mx is not None:
        return mx
    W.pop(f"{base}.k_scale", None)
    W.pop(f"{base}.v_scale", None)
    W.pop(f"{base}.input_scale", None)
    wk = f"{base}.weight"
    if wk not in W:
        return None
    w = W.pop(wk)
    sk_inv = f"{base}.weight_scale_inv"
    if sk_inv in W:
        return _dequant_fp8_block128(w, W.pop(sk_inv), torch.bfloat16)
    return w


def _cat_linears(*items):
    """Row-concatenate plain tensors, `MXFP8Weight`s, or `NVFP4LinearWeight`s (dequantizing on mixed types)."""
    if all(torch.is_tensor(x) for x in items):
        return torch.cat(items, dim=0).contiguous()
    if all(isinstance(x, MXFP8Weight) for x in items):
        row_wise = all(x.scale_inv.shape[0] == x.weight.shape[0] for x in items)
        blk_aligned = all((x.weight.shape[0] % 32) == 0 and x.scale_inv.shape[0] == x.weight.shape[0] // 32 for x in items)
        if row_wise or blk_aligned:
            return MXFP8Weight(
                weight=torch.cat([x.weight for x in items], dim=0).contiguous(),
                scale_inv=torch.cat([x.scale_inv for x in items], dim=0).contiguous(),
            )
    if all(isinstance(x, NVFP4LinearWeight) for x in items):
        return NVFP4LinearWeight(
            w_q=torch.cat([x.w_q for x in items], dim=0).contiguous(),
            w_sf=torch.cat([x.w_sf for x in items], dim=0).contiguous(),
            w_rs=torch.cat([x.w_rs for x in items], dim=0).contiguous(),
        )
    parts = [x if torch.is_tensor(x) else x.dequant(torch.bfloat16) for x in items]
    return torch.cat(parts, dim=0).contiguous()


def _pack_hc(W: dict, prefix: str, has_inject: bool, cuda: bool, hc_int8: bool, keep_fp32: bool) -> None:
    """Pack one hyper-connection mixer (`down` [+ `block_inject`] -> `down_inject`, plus `up`)."""
    nk = f"{prefix}hc_norm.weight"
    if nk in W and torch.is_tensor(W[nk]):
        W[nk] = (W[nk].float() if keep_fp32 else W[nk].to(torch.bfloat16)).contiguous()
    dn = W.pop(f"{prefix}input_mix_weight_down.weight")
    up = W.pop(f"{prefix}input_mix_weight_up.weight")
    if has_inject:
        inj = W.pop(f"{prefix}block_inject_weight.weight")
        di = torch.cat((dn, inj), dim=0).contiguous()
    else:
        di = dn.contiguous()
    if keep_fp32:
        W[f"{prefix}down_inject.weight"] = di.float().contiguous()
        W[f"{prefix}input_mix_weight_up.weight"] = up.float().contiguous()
        return
    if cuda and hc_int8 and (di.shape[1] % 64) == 0 and (up.shape[1] % 16) == 0:
        g_up = 64 if (up.shape[1] % 64) == 0 else 16
        W[f"{prefix}down_inject.weight"] = quant_int8_rows(di, 64)
        W[f"{prefix}input_mix_weight_up.weight"] = quant_int8_rows(up, g_up)
    elif cuda:
        from engine.models.qwen4_moe import kernels as KQ
        if KQ.is_sm12x_cuda(di.device):
            # Keep native BF16 on SM121a for Tensor-Core `hc_open_mma` and zero-cast chunk prefill.
            W[f"{prefix}down_inject.weight"] = di.to(torch.bfloat16).contiguous()
            W[f"{prefix}input_mix_weight_up.weight"] = up.to(torch.bfloat16).contiguous()
        else:
            # `tools/fn_kernels.{gemv, mix_up}` require fp16 (half) or Int8Rows on non-SM121a CUDA.
            W[f"{prefix}down_inject.weight"] = di.to(torch.float16).contiguous()
            W[f"{prefix}input_mix_weight_up.weight"] = up.to(torch.float16).contiguous()
    else:
        W[f"{prefix}down_inject.weight"] = di.to(torch.bfloat16).contiguous()
        W[f"{prefix}input_mix_weight_up.weight"] = up.to(torch.bfloat16).contiguous()


def _pack_nvfp4_experts(W: dict, prefix: str, E: int) -> NVFP4MoEBank | None:
    p = f"{prefix}mlp.experts."
    is_ct = f"{p}0.gate_proj.weight_packed" in W
    is_mo = (not is_ct) and (f"{p}0.gate_proj.weight_scale_2" in W)
    if not (is_ct or is_mo):
        return None
    w13_q_list, w13_sf_list, w13_s2_list = [], [], []
    w2_q_list, w2_sf_list, w2_s2_list = [], [], []
    for e in range(E):
        ep = f"{p}{e}."
        g = _pop_nvfp4_linear(W, ep + "gate_proj")
        u = _pop_nvfp4_linear(W, ep + "up_proj")
        d = _pop_nvfp4_linear(W, ep + "down_proj")
        assert g is not None and u is not None and d is not None, f"incomplete NVFP4 expert {ep}"
        sg = g.w_rs[0].float()
        su = u.w_rs[0].float()
        s13 = torch.maximum(sg, su).clamp(min=1e-12)
        g_sf = g.w_sf.view(torch.float8_e4m3fn)
        u_sf = u.w_sf.view(torch.float8_e4m3fn)
        if not torch.equal(sg, s13):
            g_sf = (g_sf.float() * (sg / s13)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        if not torch.equal(su, s13):
            u_sf = (u_sf.float() * (su / s13)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        I_ex = g.w_q.shape[0]
        w13_q = torch.stack((g.w_q, u.w_q), dim=1).reshape(2 * I_ex, g.w_q.shape[1])
        w13_sf = torch.stack((g_sf, u_sf), dim=1).reshape(2 * I_ex, g_sf.shape[1])
        w13_q_list.append(w13_q)
        w13_sf_list.append(w13_sf)
        w13_s2_list.append(s13)
        w2_q_list.append(d.w_q)
        w2_sf_list.append(d.w_sf.view(torch.float8_e4m3fn))
        w2_s2_list.append(d.w_rs[0].float())
    return NVFP4MoEBank(
        w13=torch.stack(w13_q_list, dim=0).contiguous(),
        w13_scale=torch.stack(w13_sf_list, dim=0).contiguous(),
        w13_scale_2=torch.stack(w13_s2_list, dim=0).contiguous(),
        w2=torch.stack(w2_q_list, dim=0).contiguous(),
        w2_scale=torch.stack(w2_sf_list, dim=0).contiguous(),
        w2_scale_2=torch.stack(w2_s2_list, dim=0).contiguous(),
        E=E,
        clamp=None,
        interleaved=True,
    )


def _pack_experts(cfg: Qwen4MoeConfig, W: dict, prefix: str, experts_fmt: str, cuda: bool, kinds: set[str]):
    E = cfg.num_experts
    nv_bank = _pack_nvfp4_experts(W, prefix, E)
    if nv_bank is not None:
        kinds.add("nvfp4")
        return nv_bank

    p = f"{prefix}mlp.experts."
    # Check 3D stacked official BF16 format (`experts.gate_up_proj` + `experts.down_proj`)
    if f"{p}gate_up_proj" in W and f"{p}down_proj" in W:
        w13_plain = W.pop(f"{p}gate_up_proj").contiguous()
        w2_plain = W.pop(f"{p}down_proj").contiguous()
    elif f"{p}0.gate_proj.weight" in W:
        # Per-expert BF16 or block-128x128 FP8 (`weight_scale_inv`)
        is_fp8 = f"{p}0.gate_proj.weight_scale_inv" in W
        w13_list, w2_list = [], []
        for e in range(E):
            ep = f"{p}{e}."
            if is_fp8:
                g = _dequant_fp8_block128(W.pop(ep + "gate_proj.weight"), W.pop(ep + "gate_proj.weight_scale_inv"), torch.bfloat16)
                u = _dequant_fp8_block128(W.pop(ep + "up_proj.weight"), W.pop(ep + "up_proj.weight_scale_inv"), torch.bfloat16)
                d = _dequant_fp8_block128(W.pop(ep + "down_proj.weight"), W.pop(ep + "down_proj.weight_scale_inv"), torch.bfloat16)
            else:
                g = W.pop(ep + "gate_proj.weight")
                u = W.pop(ep + "up_proj.weight")
                d = W.pop(ep + "down_proj.weight")
            w13_list.append(torch.cat((g, u), dim=0))
            w2_list.append(d)
        w13_plain = torch.stack(w13_list, dim=0).contiguous()
        w2_plain = torch.stack(w2_list, dim=0).contiguous()
        del w13_list, w2_list
        if is_fp8 and experts_fmt == "auto" and cuda and (cfg.hidden_size % 32) == 0 and (cfg.moe_intermediate_size % 32) == 0:
            experts_fmt = "mxfp8"
    else:
        raise KeyError(f"missing routed experts under {p}")

    if experts_fmt == "nvfp4":
        I_ex = w13_plain.shape[1] // 2
        g_part, u_part = w13_plain[:, :I_ex, :], w13_plain[:, I_ex:, :]
        w13_inter = torch.stack((g_part, u_part), dim=2).reshape(E, 2 * I_ex, w13_plain.shape[2])
        del w13_plain, g_part, u_part
        w13_q, w13_sf, w13_s2 = _quant_nvfp4_expert_tensor(w13_inter)
        w2_q, w2_sf, w2_s2 = _quant_nvfp4_expert_tensor(w2_plain)
        del w13_inter, w2_plain
        kinds.add("nvfp4-otf")
        return NVFP4MoEBank(
            w13=w13_q, w13_scale=w13_sf, w13_scale_2=w13_s2,
            w2=w2_q, w2_scale=w2_sf, w2_scale_2=w2_s2,
            E=E, clamp=None, interleaved=True,
        )
    if experts_fmt == "mxfp8":
        w13_q, w13_sf = _quant_mxfp8_block32(w13_plain)
        w2_q, w2_sf = _quant_mxfp8_block32(w2_plain)
        del w13_plain, w2_plain
        kinds.add("mxfp8-otf")
        return MXFP8MoEBank(w13=w13_q, w13_scale=w13_sf, w2=w2_q, w2_scale=w2_sf, E=E, clamp=None, interleaved=False)

    kinds.add(str(w13_plain.dtype).replace("torch.", ""))
    return PlainExperts(w13=w13_plain, w2=w2_plain, E=E, clamp=None, interleaved=False)


def _pack_layer(
    cfg: Qwen4MoeConfig,
    W: dict,
    experts: dict,
    kinds: set[str],
    prefix: str,
    li: int,
    is_full: bool,
    experts_fmt: str,
    cuda: bool,
    hc_int8: bool,
    keep_fp32: bool,
) -> None:
    """Pack one decoder layer (main trunk or MTP) into canonical fused weights."""
    _pack_hc(W, f"{prefix}attn_hyper_connection.", True, cuda, hc_int8, keep_fp32)
    _pack_hc(W, f"{prefix}mlp_hyper_connection.", True, cuda, hc_int8, keep_fp32)

    if is_full:
        sa = f"{prefix}self_attn."
        qw = _pop_linear(W, sa + "q_proj")
        kw = _pop_linear(W, sa + "k_proj")
        vw = _pop_linear(W, sa + "v_proj")
        assert qw is not None and kw is not None and vw is not None, f"missing QKV weights at {sa}"
        W[sa + "qkv.weight"] = _cat_linears(qw, kw, vw)
        if isinstance(W[sa + "qkv.weight"], MXFP8Weight):
            kinds.add("mxfp8-attn")
        ow = _pop_linear(W, sa + "o_proj")
        if ow is not None:
            W[sa + "o_proj.weight"] = ow
        iqk = _pop_linear(W, sa + "indexer.index_qk_proj")
        if iqk is not None:
            W[sa + "indexer.index_qk_proj.weight"] = iqk
    else:
        la = f"{prefix}linear_attn."
        qkv = _pop_linear(W, la + "in_proj_qkv")
        zw = _pop_linear(W, la + "in_proj_z")
        assert qkv is not None and zw is not None, f"missing GDN qkv/z at {la}"
        W[la + "qkvz.weight"] = _cat_linears(qkv, zw)
        if isinstance(W[la + "qkvz.weight"], MXFP8Weight):
            kinds.add("mxfp8-gdn")
        aw = _pop_linear(W, la + "in_proj_a")
        bw = _pop_linear(W, la + "in_proj_b")
        assert aw is not None and bw is not None, f"missing GDN a/b at {la}"
        W[la + "ab.weight"] = _cat_linears(aw, bw)
        ow = _pop_linear(W, la + "out_proj")
        if ow is not None:
            W[la + "out_proj.weight"] = ow

    # Shared expert fusion
    se = f"{prefix}mlp.shared_expert."
    sg = _pop_linear(W, se + "gate_proj")
    su = _pop_linear(W, se + "up_proj")
    if sg is not None and su is not None:
        W[se + "gate_up.weight"] = _cat_linears(sg, su)
    sd = _pop_linear(W, se + "down_proj")
    if sd is not None:
        W[se + "down_proj.weight"] = sd

    # Normalize norm/conv/GDN-parameter dtypes for CUDA kernels (fn_hc_norm/fn_gated_norm/fn_attn_prep/seq_gdn_pre).
    if not keep_fp32:
        for nk in (
            f"{prefix}self_attn.q_norm.weight",
            f"{prefix}self_attn.k_norm.weight",
            f"{prefix}self_attn.indexer.q_layernorm.weight",
            f"{prefix}self_attn.indexer.k_layernorm.weight",
            f"{prefix}linear_attn.norm.weight",
            f"{prefix}linear_attn.conv1d.weight",
            f"{prefix}ple.norm_key.weight",
            f"{prefix}ple.norm_query.weight",
            f"{prefix}ple.norm_conv.weight",
            f"{prefix}ple.conv1d.weight",
        ):
            if nk in W and torch.is_tensor(W[nk]) and W[nk].dtype != torch.bfloat16:
                W[nk] = W[nk].to(torch.bfloat16).contiguous()
    for fk in (f"{prefix}linear_attn.A_log", f"{prefix}linear_attn.dt_bias"):
        if fk in W and torch.is_tensor(W[fk]) and W[fk].dtype != torch.float32:
            W[fk] = W[fk].float().contiguous()

    # Routed experts
    experts[li] = _pack_experts(cfg, W, prefix, experts_fmt, cuda, kinds)


def host_loaded(
    cfg: Qwen4MoeConfig,
    tensors: dict,
    dtype: torch.dtype | None = None,
    experts_fmt: str = "auto",
    hc_int8: bool = False,
) -> LoadedQwen4Moe:
    """Wrap raw state_dict tensors (HF or canonical keys) into `LoadedQwen4Moe` (used in CPU tests)."""
    W: dict = {}
    mtp_raw: dict = {}
    ple_shards: dict[int, dict[int, torch.Tensor]] = {}
    ple_scales: dict[int, torch.Tensor] = {}
    ple_stored: dict[int, dict[str, torch.Tensor]] = {}
    ple_dense: dict[int, torch.Tensor] = {}

    for k, v in tensors.items():
        ck = canonical(k)
        if ck is None:
            continue
        m_sh = _PLE_SHARD_RE.match(ck)
        if m_sh:
            li, sidx = int(m_sh.group(1)), int(m_sh.group(2))
            ple_shards.setdefault(li, {})[sidx] = v
            continue
        if ck.endswith(".ple.ple_embedding.ngram_embedding.weight"):
            li = int(ck.split(".")[1])
            ple_dense[li] = v
            continue
        if ck.endswith(".ple.ple_embedding.ngram_embedding.weight_scale"):
            li = int(ck.split(".")[1])
            ple_scales[li] = v
            continue
        for buf_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            if ck.endswith(f".ple.ple_embedding.{buf_name}"):
                li = int(ck.split(".")[1])
                ple_stored.setdefault(li, {})[buf_name] = v
                break
        else:
            val = v
            if (
                dtype is not None
                and torch.is_tensor(v)
                and torch.is_floating_point(v)
                and v.dtype not in (torch.float8_e4m3fn, torch.float8_e8m0fnu)
                and not ck.endswith(("A_log", "dt_bias", "weight_scale", "weight_scale_2",
                                     "weight_scale_inv", "weight_global_scale", "input_scale"))
            ):
                val = v.to(dtype)
            if ck.startswith("mtp."):
                mtp_raw[ck[len("mtp."):]] = val
            else:
                W[ck] = val

    any_t = next((t for t in W.values() if torch.is_tensor(t)), None)
    cuda = any_t is not None and any_t.is_cuda
    keep_fp32 = (dtype == torch.float32) or (
        dtype is None and "embed_tokens.weight" in W and W["embed_tokens.weight"].dtype == torch.float32
    )

    experts: dict[int, object] = {}
    kinds: set[str] = set()
    for li in range(cfg.num_hidden_layers):
        _pack_layer(cfg, W, experts, kinds, f"layers.{li}.", li, cfg.is_full(li), experts_fmt, cuda, hc_int8, keep_fp32)
    _pack_hc(W, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)

    lm_nv = _pop_nvfp4_linear(W, "lm_head")
    if lm_nv is not None:
        W["lm_head.weight"] = lm_nv

    # Build PLE hashes + in-memory tables
    ple_tables: dict[int, object] = {}
    ple_hashes: dict[int, NGramHash] = {}
    for li in cfg.ple_zero_layers:
        pidx = cfg.ple_index(li)
        ple_hashes[li] = NGramHash.from_config(cfg, ple_index=pidx, stored=ple_stored.get(li))
        if li in ple_dense:
            ple_tables[li] = InMemoryNGramTable(ple_dense[li], ple_scales.get(li))
        elif li in ple_shards:
            ordered = [ple_shards[li][s] for s in sorted(ple_shards[li])]
            ple_tables[li] = InMemoryNGramTable(torch.cat(ordered, dim=0), ple_scales.get(li))
        else:
            raise KeyError(f"missing PLE embedding table for layer {li}")

    # Optional MTP layer
    mtp_experts: dict[int, object] = {}
    if mtp_raw and "layers.0.mlp.gate.weight" in mtp_raw:
        mtp_kinds: set[str] = set()
        _pack_layer(cfg, mtp_raw, mtp_experts, mtp_kinds, "layers.0.", 0, True, experts_fmt, cuda, hc_int8, keep_fp32)
        _pack_hc(mtp_raw, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)

    return LoadedQwen4Moe(
        W=W,
        experts=experts,
        ple_tables=ple_tables,
        ple_hashes=ple_hashes,
        mtp=mtp_raw,
        mtp_experts=mtp_experts,
        notes="+".join(sorted(kinds)) or "bf16",
    )


def load(path: str, device: str = "cpu", log=print) -> tuple[Qwen4MoeConfig, LoadedQwen4Moe, dict]:
    """Stream-load a Qwen4-MoE checkpoint onto `device`, keeping sharded PLE tables off GPU."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    cfg = load_qwen4_moe_config(path)
    snap = cfg.path
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    experts_fmt = (_S.get("QWEN4_EXPERTS_FMT", "auto") or "auto").strip().lower()
    hc_int8 = (_S.get("QWEN4_HC_INT8", "0") or "0").strip() == "1"

    fitq_path = os.path.join(snap, "model.fitq")
    if os.path.isfile(fitq_path):
        from engine.models.qwen4_moe.fitq_loader import load_fitq
        return load_fitq(cfg, snap, device, log=log, t0=t0, experts_fmt=experts_fmt, hc_int8=hc_int8)

    ip = os.path.join(snap, "model.safetensors.index.json")
    if not os.path.isfile(ip):
        single = os.path.join(snap, "model.safetensors")
        raw: dict = {}
        with safe_open(single, framework="pt", device=str(dev)) as f:
            for k in f.keys():
                if canonical(k) is not None:
                    raw[k] = f.get_tensor(k)
        loaded = host_loaded(cfg, raw, experts_fmt=experts_fmt, hc_int8=hc_int8)
        raw.clear()
        dt = time.perf_counter() - t0
        if log:
            log(f"[load] Qwen4-MoE ({loaded.notes}): 1 shard in {dt:.2f}s")
        return cfg, loaded, {"total_s": round(dt, 3), "notes": loaded.notes}

    with open(ip, encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    layer_keys: dict[int, list[tuple[str, str]]] = {i: [] for i in range(cfg.num_hidden_layers)}
    other_keys: list[tuple[str, str]] = []
    mtp_keys: list[tuple[str, str]] = []
    ple_shard_files: dict[int, dict[int, tuple[str, str]]] = {}
    ple_scale_keys: dict[int, tuple[str, str]] = {}
    ple_stored_keys: dict[int, dict[str, tuple[str, str]]] = {}
    ple_dense_keys: dict[int, tuple[str, str]] = {}
    has_vision = False

    for k, sh in wm.items():
        if k.startswith(("model.visual.", "visual.")):
            has_vision = True
            continue
        ck = canonical(k)
        if ck is None:
            continue
        m_sh = _PLE_SHARD_RE.match(ck)
        if m_sh:
            li, sidx = int(m_sh.group(1)), int(m_sh.group(2))
            ple_shard_files.setdefault(li, {})[sidx] = (os.path.join(snap, sh), k)
            continue
        if ck.endswith(".ple.ple_embedding.ngram_embedding.weight"):
            li = int(ck.split(".")[1])
            ple_dense_keys[li] = (os.path.join(snap, sh), k)
            continue
        if ck.endswith(".ple.ple_embedding.ngram_embedding.weight_scale"):
            li = int(ck.split(".")[1])
            ple_scale_keys[li] = (os.path.join(snap, sh), k)
            continue
        matched_buf = False
        for buf_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            if ck.endswith(f".ple.ple_embedding.{buf_name}"):
                li = int(ck.split(".")[1])
                ple_stored_keys.setdefault(li, {})[buf_name] = (os.path.join(snap, sh), k)
                matched_buf = True
                break
        if matched_buf:
            continue
        if ck.startswith("mtp."):
            mtp_keys.append((k, sh))
        elif ck.startswith("layers."):
            li = int(ck.split(".", 2)[1])
            if 0 <= li < cfg.num_hidden_layers:
                layer_keys[li].append((k, sh))
        else:
            other_keys.append((k, sh))

    # Open safetensors handles only for shards needed by GPU weights (PLE-only shards stay closed for device read).
    needed_shards = sorted({sh for _, sh in other_keys + mtp_keys} | {sh for lst in layer_keys.values() for _, sh in lst})
    handles = {sh: safe_open(os.path.join(snap, sh), framework="pt", device=str(dev)) for sh in needed_shards}
    try:
        W: dict = {}
        experts: dict[int, object] = {}
        kinds: set[str] = set()
        for k, sh in other_keys:
            W[canonical(k)] = handles[sh].get_tensor(k)
        keep_fp32 = "embed_tokens.weight" in W and W["embed_tokens.weight"].dtype == torch.float32
        for li in range(cfg.num_hidden_layers):
            for k, sh in layer_keys[li]:
                W[canonical(k)] = handles[sh].get_tensor(k)
            _pack_layer(cfg, W, experts, kinds, f"layers.{li}.", li, cfg.is_full(li), experts_fmt, cuda, hc_int8, keep_fp32)
        _pack_hc(W, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)
        lm_nv = _pop_nvfp4_linear(W, "lm_head")
        if lm_nv is not None:
            W["lm_head.weight"] = lm_nv

        mtp_raw: dict = {}
        mtp_experts: dict[int, object] = {}
        if mtp_keys:
            for k, sh in mtp_keys:
                mtp_raw[canonical(k)[len("mtp."):]] = handles[sh].get_tensor(k)
            if "layers.0.mlp.gate.weight" in mtp_raw:
                mtp_kinds: set[str] = set()
                _pack_layer(cfg, mtp_raw, mtp_experts, mtp_kinds, "layers.0.", 0, True, experts_fmt, cuda, hc_int8, keep_fp32)
                _pack_hc(mtp_raw, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)
    finally:
        handles.clear()

    # Build PLE tables: prefer direct device-resident FP8 on large-memory GPUs (e.g. 121.6 GiB GB10)
    # so PLE hashing + lookup stays 100% CUDA-graph-capturable with zero host sync; fall back to
    # mmap (`warm`) or pread+CLOCK (`cold`) sharded tables for BF16 PLE or smaller GPUs.
    ple_mode = (_S.get("QWEN4_PLE_MODE", "auto") or "auto").strip().lower()
    ple_tables: dict[int, object] = {}
    ple_hashes: dict[int, NGramHash] = {}
    for li in cfg.ple_zero_layers:
        pidx = cfg.ple_index(li)
        stored: dict[str, torch.Tensor] = {}
        for buf_name, (fpath, orig_k) in ple_stored_keys.get(li, {}).items():
            with safe_open(fpath, framework="pt", device="cpu") as f:
                stored[buf_name] = f.get_tensor(orig_k)
        ple_hashes[li] = NGramHash.from_config(cfg, ple_index=pidx, stored=stored)
        scale_val: float | None = None
        if li in ple_scale_keys:
            sfpath, skey = ple_scale_keys[li]
            with safe_open(sfpath, framework="pt", device="cpu") as f:
                scale_val = float(f.get_tensor(skey).float().item())
        if li in ple_shard_files:
            ordered_shards = [ple_shard_files[li][s] for s in sorted(ple_shard_files[li])]
        elif li in ple_dense_keys:
            ordered_shards = [ple_dense_keys[li]]
        else:
            raise KeyError(f"missing PLE embedding table for layer {li}")

        # Inspect shard metadata via lightweight ShardedSafetensorsNGramTable header parse to decide placement.
        probe_tbl = ShardedSafetensorsNGramTable(ordered_shards, weight_scale=scale_val, mode="cold", cache_gb=0.01)
        table_bytes = int(probe_tbl.total_rows * probe_tbl.row_bytes)
        use_device = False
        if cuda and ple_mode == "device":
            use_device = True
        elif cuda and ple_mode == "auto":
            try:
                total_vram = int(torch.cuda.get_device_properties(dev).total_memory)
                use_device = (total_vram >= 80 * (1 << 30)) and (table_bytes <= 24 * (1 << 30))
            except Exception:  # noqa: BLE001
                use_device = False
        if use_device:
            st_dt = {
                "fp8": torch.float8_e4m3fn,
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
            }[probe_tbl.kind]
            total_rows, row_dim = probe_tbl.total_rows, probe_tbl.row_dim
            starts = list(probe_tbl._shard_starts)
            probe_tbl.close()
            buf = torch.empty((total_rows, row_dim), dtype=st_dt, device=dev)
            by_file: dict[str, list[tuple[int, str]]] = {}
            for s_idx, (fpath, tkey) in enumerate(ordered_shards):
                by_file.setdefault(fpath, []).append((s_idx, tkey))
            for fpath, entries in by_file.items():
                with safe_open(fpath, framework="pt", device=str(dev)) as sf:
                    for s_idx, tkey in entries:
                        t = sf.get_tensor(tkey)
                        r0 = starts[s_idx]
                        buf[r0:r0 + t.shape[0]].copy_(t)
                        del t
            ple_tables[li] = InMemoryNGramTable(buf, weight_scale=scale_val)
            kinds.add(f"ple-dev-{st_dt.__str__().replace('torch.', '')}")
        else:
            probe_tbl.close()
            eff_mode = ple_mode if ple_mode in ("warm", "cold") else "warm"
            ple_tables[li] = ShardedSafetensorsNGramTable(ordered_shards, weight_scale=scale_val, mode=eff_mode)
            kinds.add(f"ple-{ple_tables[li].kind}-{eff_mode}")

    notes = "+".join(sorted(kinds)) or "bf16"
    loaded = LoadedQwen4Moe(
        W=W,
        experts=experts,
        ple_tables=ple_tables,
        ple_hashes=ple_hashes,
        mtp=mtp_raw,
        mtp_experts=mtp_experts,
        has_vision=has_vision,
        notes=notes,
    )
    dt = time.perf_counter() - t0
    if log:
        log(f"[load] Qwen4-MoE ({notes}): {len(set(wm.values()))} shards in {dt:.2f}s")
    return cfg, loaded, {"total_s": round(dt, 3), "notes": notes}
