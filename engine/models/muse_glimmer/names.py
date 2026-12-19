"""Muse Glimmer 1.5 checkpoint loader, exact ModelOpt NVFP4/MXFP8 containers, and EXL3 support.

Preserves original packed ModelOpt NVFP4 tensors (`uint8` E2M1 codes, `float8_e4m3fn` block-16 microscales,
FP32 `weight_scale_2 = amax / 2688.0`, and optional calibrated FP32 `input_scale = amax / 2688.0`) with ZERO
dequantize-and-requantize shortcuts. Also supports plain BF16 checkpoints, EXL3 `mul1` packs (with
`lm_head` output cut from padded 128-aligned width back to `vocab_size = 202048`), and the 5-layer DFlash-2
assistant checkpoint through the same dtype-preserving reader.
"""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors import safe_open

from engine.config import resolve_snapshot
from engine.models.muse_glimmer.config import (
    MuseAssistantConfig,
    MuseGlimmerConfig,
    load_muse_assistant_config,
    load_muse_glimmer_config,
)
from engine.settings import SETTINGS as _S

# Exact E2M1 FP4 decode lookup table (16 codes: 0..7 positive, 8..15 negative).
_E2M1_VALS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_POS_THRESH = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_POS_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_MAX = 6.0 * 448.0  # 2688.0


def _e2m1_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(_E2M1_VALS, dtype=torch.float32, device=device)


def dequant_nvfp4_modelopt(
    w_q: torch.Tensor,
    w_sf: torch.Tensor,
    w_s2: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact dequantization of ModelOpt block-16 NVFP4 weights.

    `w_q`: `[N, K//2]` uint8 (low nibble = even col, high nibble = odd col).
    `w_sf`: `[N, K//16]` float8_e4m3fn (or uint8 view of e4m3fn).
    `w_s2`: scalar `[]`, `[1]`, or per-row `[N]` FP32 multiplicative outer scale (`amax / 2688.0`).
    """
    N, half_k = w_q.shape
    K = half_k * 2
    if K % 16 != 0:
        raise ValueError(f"NVFP4 K={K} must be divisible by 16")
    lut = _e2m1_lut(w_q.device)
    lo = lut[(w_q & 0x0F).long()]
    hi = lut[((w_q >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).view(N, K // 16, 16)
    sf = w_sf.view(torch.float8_e4m3fn).to(torch.float32)
    s2 = w_s2.to(device=w_q.device, dtype=torch.float32)
    if s2.ndim == 0 or s2.numel() == 1:
        s2 = s2.reshape(1, 1, 1)
    elif s2.ndim == 1 and s2.shape[0] == N:
        s2 = s2.view(N, 1, 1)
    else:
        raise ValueError(f"Unexpected weight_scale_2 shape {tuple(s2.shape)} for N={N}")
    out = (vals * (sf.unsqueeze(-1) * s2)).view(N, K)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def _quantize_e2m1_rtne(x: torch.Tensor) -> torch.Tensor:
    """Exact IEEE round-to-nearest-even quantization into FP4 E2M1 magnitudes in `[-6, 6]`.

    Ties at exact midpoints `{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}` round to the even mantissa bit
    (codes 0=0.0, 2=1.0, 4=2.0, 6=4.0 are even; codes 1=0.5, 3=1.5, 5=3.0, 7=6.0 are odd).
    """
    sign = torch.signbit(x)
    ax = x.abs().clamp(max=6.0)
    # Boundaries with RTNE tie-breaking:
    #   [0, 0.25] -> 0.0 (even, <= 0.25)
    #   (0.25, 0.75) -> 0.5 (odd, strict < 0.75)
    #   [0.75, 1.25] -> 1.0 (even, <= 1.25)
    #   (1.25, 1.75) -> 1.5 (odd, strict < 1.75)
    #   [1.75, 2.5] -> 2.0 (even, <= 2.5)
    #   (2.5, 3.5) -> 3.0 (odd, strict < 3.5)
    #   [3.5, 5.0] -> 4.0 (even, <= 5.0)
    #   (5.0, 6.0] -> 6.0 (odd)
    q = torch.where(
        ax <= 0.25, torch.zeros_like(ax),
        torch.where(
            ax < 0.75, torch.full_like(ax, 0.5),
            torch.where(
                ax <= 1.25, torch.full_like(ax, 1.0),
                torch.where(
                    ax < 1.75, torch.full_like(ax, 1.5),
                    torch.where(
                        ax <= 2.5, torch.full_like(ax, 2.0),
                        torch.where(
                            ax < 3.5, torch.full_like(ax, 3.0),
                            torch.where(
                                ax <= 5.0, torch.full_like(ax, 4.0),
                                torch.full_like(ax, 6.0),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    return torch.where(sign, -q, q)


def quant_dequant_nvfp4_activations(
    x: torch.Tensor,
    input_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Exact CPU/reference ModelOpt block-16 NVFP4 activation quantization & dequantization.

    - Static mode (`input_scale is not None`): `global_scale = 1 / input_scale` (where `input_scale = amax / 2688`).
    - Dynamic mode (`input_scale is None`): per-row `global_scale = 2688 / max(|row|)` (row-invariant across M).
    In both modes, each 16-element block computes `block_scale = clamp(block_amax / 6.0 * global_scale, 0, 448)`
    quantized to `float8_e4m3fn`, scales elements by `global_scale / block_scale_fp8`, RTNE-quantizes to E2M1,
    and reconstructs `q_e2m1 * block_scale_fp8 / global_scale` in FP32. Zero blocks stay exact zero.
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    if K % 16 != 0:
        raise ValueError(f"NVFP4 activation K={K} must be divisible by 16")
    xf = x.reshape(-1, K).to(torch.float32)
    M = xf.shape[0]
    if M == 0:
        return xf.view(orig_shape)
    if input_scale is not None:
        s_in = float(input_scale.item()) if torch.is_tensor(input_scale) else float(input_scale)
        if s_in <= 0.0:
            raise ValueError(f"Invalid non-positive NVFP4 input_scale={s_in}")
        gs = torch.full((M, 1, 1), 1.0 / s_in, dtype=torch.float32, device=xf.device)
        inv_gs = torch.full((M, 1, 1), s_in, dtype=torch.float32, device=xf.device)
    else:
        row_amax = xf.abs().amax(dim=-1, keepdim=True)  # [M, 1]
        safe_amax = row_amax.clamp(min=1e-12)
        gs = torch.where(row_amax > 0, _NVFP4_MAX / safe_amax, torch.ones_like(safe_amax)).view(M, 1, 1)
        inv_gs = torch.where(row_amax > 0, safe_amax / _NVFP4_MAX, torch.zeros_like(safe_amax)).view(M, 1, 1)

    xb = xf.view(M, K // 16, 16)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)  # [M, K//16, 1]
    # Exact FP8 E4M3 microscale (clamped to E4M3 finite max 448.0).
    sf_fp8 = (b_amax * (gs / 6.0)).clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
    sf_f32 = sf_fp8.to(torch.float32)
    nz = sf_f32 > 0.0
    safe_sf = torch.where(nz, sf_f32, torch.ones_like(sf_f32))
    scaled = torch.where(nz, xb * (gs / safe_sf), torch.zeros_like(xb))
    q_e2m1 = _quantize_e2m1_rtne(scaled)
    recon = torch.where(nz, q_e2m1 * (sf_f32 * inv_gs), torch.zeros_like(xb))
    return recon.view(orig_shape)


def dequant_mxfp8_block32(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact MXFP8 block-32 dequantization (`float8_e4m3fn` + `uint8` E8M0 exponent scales)."""
    N, K = w_fp8.shape
    if K % 32 != 0:
        raise ValueError(f"MXFP8 K={K} must be divisible by 32")
    su = w_scale.to(device=w_fp8.device, dtype=torch.int32)
    sc = torch.where(
        su == 255,
        torch.zeros_like(su, dtype=torch.float32),
        torch.where(
            su == 0,
            torch.full_like(su, 5.877471754111438e-39, dtype=torch.float32),
            (su << 23).view(torch.float32),
        ),
    )
    wf = w_fp8.view(torch.float8_e4m3fn).to(torch.float32).view(N, K // 32, 32)
    out = (wf * sc.unsqueeze(-1)).view(N, K)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


@dataclass
class MuseNVFP4Weight:
    """Exact ModelOpt NVFP4 weight container preserving all original codes and scales.

    `product`:
      - `"w4a16"`: attention projections, `embed_tokens`, `lm_head`, DFlash-2 assistant, vision `fc1`.
      - `"static_w4a4"`: target MLP (`gate_up`, `down`) using checkpoint-calibrated `input_scale`.
      - `"dynamic_w4a4"`: dynamic per-row FP4 activation comparison mode.
    """

    w_q: torch.Tensor            # [N, K//2] uint8
    w_sf: torch.Tensor           # [N, K//16] uint8 (bit-view of float8_e4m3fn)
    w_s2: torch.Tensor           # scalar [] or per-row [N] float32 (amax / 2688.0)
    input_scale: torch.Tensor | None = None  # scalar [] float32 (amax / 2688.0) for static_w4a4
    product: str = "w4a16"       # "w4a16" | "static_w4a4" | "dynamic_w4a4"
    out_fp32: bool = False
    _fi_cache: object = field(default=None, repr=False)
    _s2_float: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._s2_float is None and self.w_s2.numel() == 1:
            self._s2_float = float(self.w_s2.detach().cpu().item())

    @property
    def s2_float(self) -> float:
        if self._s2_float is None:
            self._s2_float = float(self.w_s2.detach().cpu().item())
        return self._s2_float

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
    def device(self) -> torch.device:
        return self.w_q.device

    @property
    def dtype(self) -> torch.dtype:
        return self.w_q.dtype

    def numel(self) -> int:
        return int(self.w_q.numel())

    def element_size(self) -> int:
        return 1

    def row_scales(self) -> torch.Tensor:
        s2 = self.w_s2.to(device=self.w_q.device, dtype=torch.float32)
        if s2.ndim == 0 or s2.numel() == 1:
            return s2.reshape(1).expand(self.N).contiguous()
        return s2.reshape(self.N).contiguous()

    def dequant(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequant_nvfp4_modelopt(self.w_q, self.w_sf, self.w_s2, out_dtype=dtype)

    def lookup_rows(self, ids: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Exact NVFP4 embedding row lookup without materializing the full `[V, H]` table."""
        flat = ids.reshape(-1).long()
        wq = self.w_q.index_select(0, flat)
        wsf = self.w_sf.index_select(0, flat)
        s2 = self.w_s2 if (self.w_s2.ndim == 0 or self.w_s2.numel() == 1) else self.w_s2.index_select(0, flat)
        rows = dequant_nvfp4_modelopt(wq, wsf, s2, out_dtype=out_dtype)
        return rows.view(*ids.shape, self.K)

    def matmul_ref(self, x: torch.Tensor, *, mode: str | None = None, f32: bool | None = None) -> torch.Tensor:
        """Exact row-invariant reference matmul honoring `static_w4a4`, `dynamic_w4a4`, or `w4a16`."""
        eff_mode = mode or self.product
        out_f32 = self.out_fp32 if f32 is None else bool(f32)
        if eff_mode == "static_w4a4":
            if self.input_scale is None:
                raise ValueError("static_w4a4 requested on a weight without calibrated input_scale")
            xa = quant_dequant_nvfp4_activations(x, self.input_scale)
            wf = self.dequant(torch.float32)
            rows = [F.linear(xa[i:i + 1], wf) for i in range(xa.shape[0])]
            y = torch.cat(rows, dim=0) if rows else torch.empty((0, self.N), dtype=torch.float32, device=x.device)
        elif eff_mode == "dynamic_w4a4":
            xa = quant_dequant_nvfp4_activations(x, None)
            wf = self.dequant(torch.float32)
            rows = [F.linear(xa[i:i + 1], wf) for i in range(xa.shape[0])]
            y = torch.cat(rows, dim=0) if rows else torch.empty((0, self.N), dtype=torch.float32, device=x.device)
        elif eff_mode == "w4a16":
            xf = x.to(torch.float32)
            wf = self.dequant(torch.float32)
            rows = [F.linear(xf[i:i + 1], wf) for i in range(xf.shape[0])]
            y = torch.cat(rows, dim=0) if rows else torch.empty((0, self.N), dtype=torch.float32, device=x.device)
        else:
            raise ValueError(f"Unknown NVFP4 product mode {eff_mode!r}")
        return y if out_f32 else y.to(x.dtype)


@dataclass
class MuseMXFP8Weight:
    """Block-32 MXFP8 weight container used by Muse Glimmer 1.5 NVFP4 vision layers."""

    w_fp8: torch.Tensor   # [N, K] float8_e4m3fn
    w_scale: torch.Tensor # [N, K//32] uint8 E8M0
    bias: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.w_fp8.shape[0]), int(self.w_fp8.shape[1]))

    def dequant(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequant_mxfp8_block32(self.w_fp8, self.w_scale, out_dtype=dtype)


@dataclass
class LoadedMuseGlimmer:
    W: dict
    cuts: dict[int, int] = field(default_factory=dict)
    notes: str = "bf16"
    has_vision: bool = False
    vision_path: str | None = None


@dataclass
class LoadedMuseAssistant:
    cfg: MuseAssistantConfig
    W: dict
    notes: str = "bf16"


def _resolve_weight_map(path: str) -> tuple[str, dict[str, str]]:
    """Return `(snapshot_dir, {tensor_key: shard_relpath})` for single-file or sharded safetensors."""
    snap = resolve_snapshot(path)
    idx_path = os.path.join(snap, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            return snap, dict(json.load(f)["weight_map"])
    single = os.path.join(snap, "model.safetensors")
    if os.path.isfile(single):
        with safe_open(single, framework="pt", device="cpu") as sf:
            return snap, {k: "model.safetensors" for k in sf.keys()}
    shards = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {snap}")
    wmap: dict[str, str] = {}
    for sh in shards:
        rel = os.path.basename(sh)
        with safe_open(sh, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                wmap[k] = rel
    return snap, wmap


def _canonical_text_key(key: str) -> str | None:
    if key.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
        return None
    if key.startswith("model.language_model."):
        return key[len("model.language_model."):]
    if key.startswith("model."):
        return key[len("model."):]
    return key


def _pop_nvfp4_weight(
    W: dict,
    base: str,
    *,
    product: str = "w4a16",
    out_fp32: bool = False,
) -> MuseNVFP4Weight | None:
    """Pop ModelOpt NVFP4 tensors for `base` without modifying raw codes or scales."""
    w_key = f"{base}.weight"
    s2_key = f"{base}.weight_scale_2"
    if s2_key not in W or w_key not in W or W[w_key].dtype != torch.uint8:
        return None
    q = W.pop(w_key).view(torch.uint8).contiguous()
    sf = W.pop(f"{base}.weight_scale").view(torch.uint8).contiguous()
    s2 = W.pop(s2_key).to(torch.float32).reshape(()).contiguous()
    in_sc = W.pop(f"{base}.input_scale", None)
    if in_sc is not None:
        in_sc = in_sc.to(torch.float32).reshape(()).contiguous()
    # Guard against accidental static_w4a4 when input_scale is absent.
    eff_product = product if (product != "static_w4a4" or in_sc is not None) else "w4a16"
    return MuseNVFP4Weight(
        w_q=q,
        w_sf=sf,
        w_s2=s2,
        input_scale=in_sc,
        product=eff_product,
        out_fp32=out_fp32,
    )


def _scales_equal(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return bool(torch.equal(a.reshape(()).cpu(), b.reshape(()).cpu()))


def _concat_nvfp4_checked(weights: list[MuseNVFP4Weight], *, require_same_s2: bool = True) -> MuseNVFP4Weight | None:
    """Concatenate NVFP4 projections along output dim N iff input_scale (and optionally s2) match."""
    first = weights[0]
    for w in weights[1:]:
        if w.product != first.product:
            return None
        if not _scales_equal(first.input_scale, w.input_scale):
            return None
        if require_same_s2 and not _scales_equal(first.w_s2, w.w_s2):
            return None
    w_q = torch.cat([w.w_q for w in weights], dim=0).contiguous()
    w_sf = torch.cat([w.w_sf for w in weights], dim=0).contiguous()
    if all(_scales_equal(first.w_s2, w.w_s2) for w in weights[1:]):
        w_s2 = first.w_s2.clone()
    else:
        w_s2 = torch.cat([w.row_scales() for w in weights], dim=0).contiguous()
    return MuseNVFP4Weight(
        w_q=w_q,
        w_sf=w_sf,
        w_s2=w_s2,
        input_scale=None if first.input_scale is None else first.input_scale.clone(),
        product=first.product,
        out_fp32=first.out_fp32,
    )


def _try_load_exl3_block(exl3_handles: dict, keys_by_file: dict, base: str, *, out_fp32: bool = False):
    """Read an EXL3 `mul1` projection block if present across opened EXL3 shard handles."""
    tkey = f"{base}.trellis"
    for fname, keys in keys_by_file.items():
        if tkey in keys:
            from tools.exl3_linear import read_block
            return read_block(exl3_handles[fname], base, out_fp32=out_fp32)
    return None


def _pack_layer_weights(
    cfg: MuseGlimmerConfig,
    W: dict,
    li: int,
    mlp_mode: str,
    exl3_handles: dict | None = None,
    exl3_keys: dict | None = None,
) -> None:
    """Canonicalize layer `li` norms, attention projections, and MLP projections in place."""
    lp = f"layers.{li}."
    sa = lp + "self_attn."
    ml = lp + "mlp."

    # 1. Precompute centered (1.0 + w_f32) in FP32 once at load for all 4 per-layer norms.
    for nname in ("input_layernorm", "post_attention_layernorm",
                  "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        nk = lp + nname + ".weight"
        W[nk] = (1.0 + W[nk].to(torch.float32)).contiguous()

    # 2. Check optional EXL3 overlay/standalone projections for this layer.
    if exl3_handles and exl3_keys:
        for sub, short in (
            (f"model.language_model.{sa}q_proj", sa + "q_proj"),
            (f"model.language_model.{sa}k_proj", sa + "k_proj"),
            (f"model.language_model.{sa}v_proj", sa + "v_proj"),
            (f"model.language_model.{sa}gate_proj", sa + "gate_proj"),
            (f"model.language_model.{sa}o_proj", sa + "o_proj"),
            (f"model.language_model.{ml}gate_proj", ml + "gate_proj"),
            (f"model.language_model.{ml}up_proj", ml + "up_proj"),
            (f"model.language_model.{ml}down_proj", ml + "down_proj"),
        ):
            blk = _try_load_exl3_block(exl3_handles, exl3_keys, sub) or _try_load_exl3_block(exl3_handles, exl3_keys, short)
            if blk is not None:
                W[short + ".exl3"] = blk

    # 3. Attention projections: q_proj, k_proj, v_proj, gate_proj, o_proj (strict W4A16 for NVFP4; 4-way qkv_gate for EXL3).
    if sa + "q_proj.exl3" in W:
        from tools import k_muse_exl3_rows as KEX
        from tools.exl3_linear import EXL3Block
        q_e = W.pop(sa + "q_proj.exl3")
        k_e = W.pop(sa + "k_proj.exl3")
        v_e = W.pop(sa + "v_proj.exl3")
        g_e = W.pop(sa + "gate_proj.exl3")
        if q_e.kb == k_e.kb == v_e.kb == g_e.kb:
            W[sa + "qkv_gate"] = KEX.MuseEXL3Group.from_blocks(
                [q_e, k_e, v_e, g_e], ["q_proj", "k_proj", "v_proj", "gate_proj"]
            )
        elif q_e.kb == k_e.kb == v_e.kb:
            qkv_e = EXL3Block.group([q_e, k_e, v_e], ["q_proj", "k_proj", "v_proj"])
            W[sa + "qkv_gate"] = [qkv_e, g_e]
        else:
            W[sa + "qkv_gate"] = [q_e, k_e, v_e, g_e]
        W[sa + "o_proj"] = W.pop(sa + "o_proj.exl3")
    else:
        q_nv = _pop_nvfp4_weight(W, sa + "q_proj", product="w4a16")
        if q_nv is not None:
            k_nv = _pop_nvfp4_weight(W, sa + "k_proj", product="w4a16")
            v_nv = _pop_nvfp4_weight(W, sa + "v_proj", product="w4a16")
            g_nv = _pop_nvfp4_weight(W, sa + "gate_proj", product="w4a16")
            o_nv = _pop_nvfp4_weight(W, sa + "o_proj", product="w4a16")
            assert k_nv is not None and v_nv is not None and g_nv is not None and o_nv is not None
            fused = _concat_nvfp4_checked([q_nv, k_nv, v_nv, g_nv], require_same_s2=True)
            W[sa + "qkv_gate"] = fused if fused is not None else [q_nv, k_nv, v_nv, g_nv]
            W[sa + "o_proj"] = o_nv
        else:
            qw = W.pop(sa + "q_proj.weight")
            kw = W.pop(sa + "k_proj.weight")
            vw = W.pop(sa + "v_proj.weight")
            gw = W.pop(sa + "gate_proj.weight")
            W[sa + "qkv_gate"] = torch.cat((qw, kw, vw, gw), dim=0).contiguous()
            W[sa + "o_proj"] = W.pop(sa + "o_proj.weight").contiguous()

    # 4. MLP projections: gate_proj, up_proj, down_proj (static_w4a4 / dynamic_w4a4 / w4a16 for NVFP4; fused gate_up for EXL3).
    if ml + "gate_proj.exl3" in W:
        from tools.exl3_linear import EXL3Block
        mg_e = W.pop(ml + "gate_proj.exl3")
        mu_e = W.pop(ml + "up_proj.exl3")
        W[ml + "gate_up"] = (
            EXL3Block.group([mg_e, mu_e], ["gate_proj", "up_proj"])
            if mg_e.kb == mu_e.kb else [mg_e, mu_e]
        )
        W[ml + "down_proj"] = W.pop(ml + "down_proj.exl3")
    else:
        g_nv = _pop_nvfp4_weight(W, ml + "gate_proj", product=mlp_mode)
        if g_nv is not None:
            u_nv = _pop_nvfp4_weight(W, ml + "up_proj", product=mlp_mode)
            d_nv = _pop_nvfp4_weight(W, ml + "down_proj", product=mlp_mode)
            assert u_nv is not None and d_nv is not None
            fused = _concat_nvfp4_checked([g_nv, u_nv], require_same_s2=True)
            W[ml + "gate_up"] = fused if fused is not None else [g_nv, u_nv]
            W[ml + "down_proj"] = d_nv
        else:
            gw = W.pop(ml + "gate_proj.weight")
            uw = W.pop(ml + "up_proj.weight")
            W[ml + "gate_up"] = torch.cat((gw, uw), dim=0).contiguous()
            W[ml + "down_proj"] = W.pop(ml + "down_proj.weight").contiguous()


def load_muse_glimmer_weights(
    cfg: MuseGlimmerConfig,
    device: str = "cuda",
    *,
    mlp_mode: str | None = None,
    exl3_path: str | None = None,
) -> LoadedMuseGlimmer:
    """Load Muse Glimmer 1.5 target text weights (NVFP4, BF16, or EXL3 `mul1`) onto `device`."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    mode = (mlp_mode or _S.get("MUSE_MLP_MODE") or "static_w4a4").strip()
    if mode not in ("static_w4a4", "dynamic_w4a4", "w4a16"):
        raise ValueError(f"MUSE_MLP_MODE must be static_w4a4, dynamic_w4a4, or w4a16, got {mode!r}")

    snap, wmap = _resolve_weight_map(cfg.path)
    has_vision = any(k.startswith("model.vision_tower.") for k in wmap)
    is_standalone_exl3 = any(k.endswith(".trellis") for k in wmap)

    W: dict = {}
    cuts: dict[int, int] = {}
    exl3_handles: dict = {}
    exl3_keys: dict = {}

    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        if k.endswith((".trellis", ".suh", ".svh", ".su", ".sv", ".mul1", ".mcg")):
            continue
        ck = _canonical_text_key(k)
        if ck is not None:
            by_shard.setdefault(sh, []).append(k)

    for sh, keys in sorted(by_shard.items()):
        with safe_open(os.path.join(snap, sh), framework="pt", device=str(dev)) as sf:
            for k in keys:
                ck = _canonical_text_key(k)
                if ck is not None:
                    W[ck] = sf.get_tensor(k)

    # Open EXL3 safetensors handles (either standalone checkpoint or MUSE_EXL3 overlay).
    exl3_dir = exl3_path or (_S.get("MUSE_EXL3") or "").strip() or (snap if is_standalone_exl3 else "")
    opened_files: list = []
    try:
        if exl3_dir:
            esnap, emap = _resolve_weight_map(exl3_dir)
            for sh in sorted(set(emap.values())):
                full = os.path.join(esnap, sh)
                sf = safe_open(full, framework="pt", device=str(dev))
                opened_files.append(sf)
                exl3_handles[sh] = sf
                exl3_keys[sh] = set(sf.keys())

        # Final norm: UNCENTERED FP32 weight (never +1!).
        W["norm.weight"] = W["norm.weight"].to(torch.float32).contiguous()

        # Embeddings: W4A16 NVFP4 (row lookup) or plain BF16.
        emb_nv = _pop_nvfp4_weight(W, "embed_tokens", product="w4a16")
        if emb_nv is not None:
            W["embed_tokens"] = emb_nv
        else:
            W["embed_tokens"] = W.pop("embed_tokens.weight").contiguous()

        # LM head: EXL3 (with cut if padded > vocab_size), W4A16 NVFP4 (true FP32), or plain BF16.
        head_exl3 = (
            _try_load_exl3_block(exl3_handles, exl3_keys, "lm_head", out_fp32=True)
            if exl3_handles else None
        )
        if head_exl3 is not None:
            W["lm_head"] = head_exl3
            W.pop("lm_head.weight", None)
            W.pop("lm_head.weight_scale", None)
            W.pop("lm_head.weight_scale_2", None)
            if head_exl3.N > cfg.vocab_size:
                cuts[id(head_exl3)] = cfg.vocab_size
        else:
            head_nv = _pop_nvfp4_weight(W, "lm_head", product="w4a16", out_fp32=True)
            if head_nv is not None:
                W["lm_head"] = head_nv
            else:
                W["lm_head"] = W.pop("lm_head.weight").contiguous()

        for li in range(cfg.num_hidden_layers):
            _pack_layer_weights(cfg, W, li, mode, exl3_handles or None, exl3_keys or None)
    finally:
        for sf in opened_files:
            del sf

    # Pre-build FlashInfer swizzled NVFP4 scale tables once at load (never during CUDA graph capture).
    if dev.type == "cuda":
        from tools import k_muse_glimmer as KMG
        for v in W.values():
            if isinstance(v, MuseNVFP4Weight):
                KMG.warmup_nvfp4_weight(v)
            elif isinstance(v, list):
                for p in v:
                    if isinstance(p, MuseNVFP4Weight):
                        KMG.warmup_nvfp4_weight(p)

    kind = "exl3" if exl3_dir else ("nvfp4-" + mode if isinstance(W["lm_head"], MuseNVFP4Weight) else "bf16")
    dt_s = time.perf_counter() - t0
    return LoadedMuseGlimmer(
        W=W,
        cuts=cuts,
        notes=f"{kind} ({dt_s:.2f}s)",
        has_vision=has_vision,
        vision_path=snap if has_vision else None,
    )


def load_muse_assistant_weights(
    path: str,
    device: str = "cuda",
) -> LoadedMuseAssistant:
    """Dtype-preserving loader for Muse Glimmer 1.5 DFlash-2 assistant (NVFP4 W4A16 or BF16).

    Never casts FP8 microscales or FP32 outer scales to BF16.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    acfg = load_muse_assistant_config(path)
    snap, wmap = _resolve_weight_map(path)

    raw: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)
    for sh, keys in sorted(by_shard.items()):
        with safe_open(os.path.join(snap, sh), framework="pt", device=str(dev)) as sf:
            for k in keys:
                ck = k[len("model."):] if k.startswith("model.") else k
                raw[ck] = sf.get_tensor(k)

    W: dict = {}
    # fc projection (`[H, 5*H]`)
    fc_nv = _pop_nvfp4_weight(raw, "fc", product="w4a16")
    W["fc"] = fc_nv if fc_nv is not None else raw.pop("fc.weight").contiguous()
    W["hidden_norm.weight"] = raw.pop("hidden_norm.weight").contiguous()
    if "norm.weight" in raw:
        W["norm.weight"] = raw.pop("norm.weight").contiguous()

    # Candidate selector (always BF16)
    W["candidate_selector.hidden_projection.weight"] = raw.pop("candidate_selector.hidden_projection.weight").contiguous()
    W["candidate_selector.predecessor_codebook"] = raw.pop("candidate_selector.predecessor_codebook").contiguous()
    W["candidate_selector.successor_codebook"] = raw.pop("candidate_selector.successor_codebook").contiguous()

    for li in range(acfg.num_hidden_layers):
        lp = f"layers.{li}."
        sa = lp + "self_attn."
        ml = lp + "mlp."
        W[lp + "input_layernorm.weight"] = raw.pop(lp + "input_layernorm.weight").contiguous()
        W[lp + "post_attention_layernorm.weight"] = raw.pop(lp + "post_attention_layernorm.weight").contiguous()
        W[sa + "q_norm.weight"] = raw.pop(sa + "q_norm.weight").contiguous()
        W[sa + "k_norm.weight"] = raw.pop(sa + "k_norm.weight").contiguous()

        # Dynamic convolutions (always BF16)
        for cname in ("attention_conv", "mlp_conv"):
            W[lp + f"{cname}.base_kernel"] = raw.pop(lp + f"{cname}.base_kernel").contiguous()
            W[lp + f"{cname}.kernel_projection.weight"] = raw.pop(lp + f"{cname}.kernel_projection.weight").contiguous()

        # Assistant attention & MLP projections (strict W4A16 for NVFP4, BF16 otherwise)
        q_nv = _pop_nvfp4_weight(raw, sa + "q_proj", product="w4a16")
        if q_nv is not None:
            k_nv = _pop_nvfp4_weight(raw, sa + "k_proj", product="w4a16")
            v_nv = _pop_nvfp4_weight(raw, sa + "v_proj", product="w4a16")
            o_nv = _pop_nvfp4_weight(raw, sa + "o_proj", product="w4a16")
            assert k_nv is not None and v_nv is not None and o_nv is not None
            fused_kv = _concat_nvfp4_checked([k_nv, v_nv], require_same_s2=True)
            W[sa + "q_proj"] = q_nv
            W[sa + "kv_proj"] = fused_kv if fused_kv is not None else [k_nv, v_nv]
            W[sa + "o_proj"] = o_nv
        else:
            W[sa + "q_proj"] = raw.pop(sa + "q_proj.weight").contiguous()
            kw = raw.pop(sa + "k_proj.weight")
            vw = raw.pop(sa + "v_proj.weight")
            W[sa + "kv_proj"] = torch.cat((kw, vw), dim=0).contiguous()
            W[sa + "o_proj"] = raw.pop(sa + "o_proj.weight").contiguous()

        g_nv = _pop_nvfp4_weight(raw, ml + "gate_proj", product="w4a16")
        if g_nv is not None:
            u_nv = _pop_nvfp4_weight(raw, ml + "up_proj", product="w4a16")
            d_nv = _pop_nvfp4_weight(raw, ml + "down_proj", product="w4a16")
            assert u_nv is not None and d_nv is not None
            fused_gu = _concat_nvfp4_checked([g_nv, u_nv], require_same_s2=True)
            W[ml + "gate_up"] = fused_gu if fused_gu is not None else [g_nv, u_nv]
            W[ml + "down_proj"] = d_nv
        else:
            gw = raw.pop(ml + "gate_proj.weight")
            uw = raw.pop(ml + "up_proj.weight")
            W[ml + "gate_up"] = torch.cat((gw, uw), dim=0).contiguous()
            W[ml + "down_proj"] = raw.pop(ml + "down_proj.weight").contiguous()

    if raw:
        raise ValueError(f"Unconsumed assistant tensors: {sorted(raw)[:10]}")

    kind = "nvfp4-w4a16" if isinstance(W["fc"], MuseNVFP4Weight) else "bf16"
    return LoadedMuseAssistant(cfg=acfg, W=W, notes=f"{kind} ({time.perf_counter() - t0:.2f}s)")


def load_muse_draft_head_exl3(path: str, device: str = "cuda", *, out_fp32: bool = False):
    """Load an optional standalone EXL3 `lm_head` file or checkpoint dir for DFlash-2 drafting (`MUSE_DRAFT_HEAD_EXL3`)."""
    from tools.exl3_linear import read_block

    p = os.path.expanduser(path)
    if os.path.isfile(p):
        with safe_open(p, framework="pt", device=str(device)) as sf:
            keys = set(sf.keys())
            for base in ("lm_head", "model.language_model.lm_head", "model.lm_head"):
                if f"{base}.trellis" in keys:
                    return read_block(sf, base, out_fp32=out_fp32)
        raise KeyError(f"No EXL3 lm_head.trellis tensor found in {p}")
    snap, wmap = _resolve_weight_map(p)
    for base in ("lm_head", "model.language_model.lm_head", "model.lm_head"):
        tkey = f"{base}.trellis"
        if tkey in wmap:
            with safe_open(os.path.join(snap, wmap[tkey]), framework="pt", device=str(device)) as sf:
                return read_block(sf, base, out_fp32=out_fp32)
    raise KeyError(f"No EXL3 lm_head.trellis tensor found in {snap}")
