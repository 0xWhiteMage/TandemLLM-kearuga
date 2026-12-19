"""Muse Glimmer 1.5 ViT-G/14 perception encoder (`use_ij_pos_encoding=True`), pixel shuffle, and adapter.

Exact Muse Glimmer 1.5 pipeline (verified against SGLang PR #59492 and HF checkpoint tensors):
  1. Preprocess: RGB -> Lanczos `smart_resize` (`28 px` factor, `<= 4096` tokens, edge-case clamping for
     `<28 px` or extreme aspect ratios) -> `* (1/255)` -> `(x - 0.5) / 0.5` -> duplicate `temporal_patch_size=2`
     -> patches `[h*w, 1176]` (`(t, c, p, p)` order) with `grid_thw = (1, h, w)`.
  2. Patch embedder: bias-free linear `1176 -> 1536` + **1.5 `ij` bilinear `32x32` position table**
     (zero-padded out-of-bounds corners; `use_ij_pos_encoding=True` keeps `(h, w)` order, fixing 1.0's swap).
  3. `ln_pre` -> window permutation (`448 px` = `32x14` windows) -> FP32 axial 2D RoPE `(w, h) + 1` ->
     50 biased ViT layers (`16H x 96D`, exact GELU, memory-bounded blocked non-causal SDPA so 16,384 patches
     never materialize an 8 GiB score matrix) -> inverse permute -> `ln_post`.
  4. Channel-first `pixel_shuffle` (`[N, 4, D] -> [N, D, 4] -> [N, 4*D]`) ->
     `gelu(fc1(x)) -> gelu(fc2(x)) -> vision_projection(x) -> weightless FP32 pow perception_emb_norm`.
  5. Precision modes (`MUSE_VISION_MODE`):
     - `reference_fp32` (default): TF32 disabled via exception-safe guard; dequantizes packed MXFP8/NVFP4
       weights per layer in FP32 so peak memory never holds +7.2 GiB resident.
     - `packed_bf16`: runs native BF16 activations with per-layer dequantized BF16 weights (separately
       qualified on Spark against `reference_fp32`).
  6. TandemEngine `context(ids, images, cache=..., on_encode=...)`: expands each `<|patch|>` (id `200092`)
     placeholder into `h_out * w_out` visual token rows (`Span` slices for `ImageRows`, 1D text positions).
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from engine.models.muse_glimmer.config import MuseGlimmerConfig, MuseVisionConfig
from engine.models.muse_glimmer.names import (
    MuseMXFP8Weight,
    MuseNVFP4Weight,
    _resolve_weight_map,
    dequant_mxfp8_block32,
    dequant_nvfp4_modelopt,
)
from engine.settings import SETTINGS as _S
from engine.vision import EmbedCache, Span, key_id


@contextlib.contextmanager
def _strict_fp32_guard():
    """Exception-safe IEEE FP32 context with TF32 disabled on CUDA."""
    if not torch.cuda.is_available():
        yield
        return
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def weightless_rms_norm_pow(x: torch.Tensor, eps: float = 1e-5, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Exact Muse Glimmer weightless RMSNorm using `torch.pow(mean_sq + eps, -0.5)` in FP32."""
    dt = x.dtype if out_dtype is None else out_dtype
    xf = x.to(torch.float32)
    inv = torch.pow(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps), -0.5)
    return (xf * inv).to(dt)


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 28,
    max_tokens: int = 4096,
) -> tuple[int, int]:
    """Muse Glimmer Lanczos smart resize aligned to `factor = patch_size * merge_size` (`28 px`).

    Handles `<28 px` inputs and extreme aspect ratios without producing zero dimensions or exceeding
    `max_tokens` merged tokens (`(h // factor) * (w // factor) <= max_tokens`).
    """
    h = max(1, int(height))
    w = max(1, int(width))
    # Ensure minimum 1 merged token per axis before aspect-ratio scaling.
    if h < factor or w < factor:
        scale = max(factor / h, factor / w)
        h = max(factor, int(round(h * scale)))
        w = max(factor, int(round(w * scale)))

    h_bar = max(factor, int(round(h / factor)) * factor)
    w_bar = max(factor, int(round(w / factor)) * factor)
    max_pixels = int(max_tokens) * factor * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, int(math.floor(h / beta / factor)) * factor)
        w_bar = max(factor, int(math.floor(w / beta / factor)) * factor)
        # Guard extreme aspect ratio where clamping one axis to `factor` still exceeds `max_tokens`.
        while (h_bar // factor) * (w_bar // factor) > max_tokens:
            if h_bar >= w_bar and h_bar > factor:
                h_bar -= factor
            elif w_bar > factor:
                w_bar -= factor
            else:
                break
    return h_bar, w_bar


def preprocess_image(image, cfg: MuseVisionConfig) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Preprocess PIL Image -> `(pixel_values [h*w, patch_dim] float32, grid_thw (1, h, w))`."""
    from PIL import Image

    img = image.convert("RGB") if image.mode != "RGB" else image
    w0, h0 = img.size
    factor = cfg.patch_size * cfg.merge_size
    new_h, new_w = smart_resize(h0, w0, factor=factor, max_tokens=cfg.max_image_tokens)
    if (new_w, new_h) != (w0, h0):
        resample = Image.Resampling(cfg.resample) if hasattr(Image, "Resampling") else Image.LANCZOS
        img = img.resize((new_w, new_h), resample=resample)

    arr = np.asarray(img, dtype=np.float32) * float(cfg.rescale_factor)
    mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg.image_std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    # HWC -> CHW, then duplicate across temporal_patch_size=2 -> [T, C, H, W]
    chw = np.transpose(arr, (2, 0, 1))
    tchw = np.repeat(chw[None, ...], cfg.patch_temporal, axis=0)
    p = cfg.patch_size
    gh, gw = new_h // p, new_w // p
    # [T, C, gh, p, gw, p] -> [gh, gw, T, C, p, p] -> [gh*gw, T*C*p*p]
    patches = tchw.reshape(cfg.patch_temporal, 3, gh, p, gw, p)
    patches = np.transpose(patches, (2, 4, 0, 1, 3, 5)).reshape(gh * gw, cfg.patch_dim)
    return torch.from_numpy(np.ascontiguousarray(patches)), (1, gh, gw)


def bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    *,
    use_ij_pos_encoding: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Muse Glimmer bilinear resampling indices & weights (`indexing='ij'` for 1.5+)."""
    side = int(num_grid_per_side)
    device = grid_thw.device
    index_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]

    for t_raw, h_raw, w_raw in grid_thw.tolist():
        if use_ij_pos_encoding:
            t, h, w = int(t_raw), int(h_raw), int(w_raw)
        else:
            t, h, w = int(t_raw), int(w_raw), int(h_raw)

        h_grid = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_fv = (h_floor >= 0) & (h_floor <= side - 1)
        h_cv = (h_ceil >= 0) & (h_ceil <= side - 1)
        w_fv = (w_floor >= 0) & (w_floor <= side - 1)
        w_cv = (w_ceil >= 0) & (w_ceil <= side - 1)

        h_fl = h_floor.clamp(0, side - 1)
        h_cl = h_ceil.clamp(0, side - 1)
        w_fl = w_floor.clamp(0, side - 1)
        w_cl = w_ceil.clamp(0, side - 1)

        hf_off = h_fl * side
        hc_off = h_cl * side
        c_idx = [
            (hf_off[:, None] + w_fl[None, :]).flatten(),
            (hf_off[:, None] + w_cl[None, :]).flatten(),
            (hc_off[:, None] + w_fl[None, :]).flatten(),
            (hc_off[:, None] + w_cl[None, :]).flatten(),
        ]
        c_wt = [
            ((1.0 - h_frac)[:, None] * (1.0 - w_frac)[None, :] * (h_fv[:, None] & w_fv[None, :])).flatten(),
            ((1.0 - h_frac)[:, None] * w_frac[None, :] * (h_fv[:, None] & w_cv[None, :])).flatten(),
            (h_frac[:, None] * (1.0 - w_frac)[None, :] * (h_cv[:, None] & w_fv[None, :])).flatten(),
            (h_frac[:, None] * w_frac[None, :] * (h_cv[:, None] & w_cv[None, :])).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(c_idx[corner].repeat(t))
            weight_parts[corner].append(c_wt[corner].repeat(t))

    indices = torch.stack([torch.cat(p) for p in index_parts], dim=0)
    weights = torch.stack([torch.cat(p) for p in weight_parts], dim=0)
    return indices, weights


def vision_window_index(
    grid_thw: torch.Tensor,
    window_size: int,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute patch window permutation and cumulative window sequence lengths (`spatial_merge_size=1`)."""
    vit_win = window_size // patch_size
    win_indices: list[torch.Tensor] = []
    cu_seqlens = [0]
    offset = 0
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        idx = torch.arange(t * h * w, dtype=torch.long).view(t, h, w)
        pad_h = (vit_win - h % vit_win) % vit_win
        pad_w = (vit_win - w % vit_win) % vit_win
        num_wh = (h + pad_h) // vit_win
        num_ww = (w + pad_w) // vit_win
        padded = F.pad(idx, (0, pad_w, 0, pad_h), value=-100)
        padded = padded.view(t, num_wh, vit_win, num_ww, vit_win).permute(0, 1, 3, 2, 4).reshape(t * num_wh * num_ww, vit_win * vit_win)
        valid = padded != -100
        lens = valid.sum(dim=-1).tolist()
        win_indices.append(padded[valid] + offset)
        for ln in lens:
            if ln > 0:
                cu_seqlens.append(cu_seqlens[-1] + int(ln))
        offset += t * h * w
    return torch.cat(win_indices, dim=0), torch.tensor(cu_seqlens, dtype=torch.long)


def vision_position_ids(grid_thw: torch.Tensor) -> torch.Tensor:
    """Return `(total_patches, 2)` laid out as `(w + 1, h + 1)` matching Muse Glimmer axial 2D RoPE."""
    parts = []
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        h_pos = torch.arange(h, dtype=torch.long).unsqueeze(1).expand(h, w).reshape(-1)
        w_pos = torch.arange(w, dtype=torch.long).unsqueeze(0).expand(h, w).reshape(-1)
        hw = torch.stack((w_pos + 1, h_pos + 1), dim=-1)
        if t > 1:
            hw = hw.repeat(t, 1)
        parts.append(hw)
    return torch.cat(parts, dim=0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_vision_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [S, H, D]; cos, sin: [S, D//2] -> concat [cos, cos] for NeoX half-rotation
    c = torch.cat((cos, cos), dim=-1).unsqueeze(1)
    s = torch.cat((sin, sin), dim=-1).unsqueeze(1)
    qf = q.float()
    kf = k.float()
    return (qf * c + _rotate_half(qf) * s).to(q.dtype), (kf * c + _rotate_half(kf) * s).to(k.dtype)


def _blocked_sdpa_segment(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, q_block: int = 512) -> torch.Tensor:
    """Memory-bounded exact non-causal attention for `[S, H, D]` without materializing `[H, S, S]`."""
    S, H, D = q.shape
    qt = q.transpose(0, 1).unsqueeze(0)  # [1, H, S, D]
    kt = k.transpose(0, 1).unsqueeze(0)
    vt = v.transpose(0, 1).unsqueeze(0)
    if S <= q_block or q.is_cuda:
        if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            return F.scaled_dot_product_attention(qt, kt, vt, is_causal=False, scale=scale).squeeze(0).transpose(0, 1)
    # Tiled FP32-safe exact online softmax over q_block chunks (bounds memory to O(H * q_block * S)).
    out = torch.empty((1, H, S, D), dtype=q.dtype, device=q.device)
    for q0 in range(0, S, q_block):
        q1 = min(S, q0 + q_block)
        chunk = F.scaled_dot_product_attention(qt[:, :, q0:q1, :], kt, vt, is_causal=False, scale=scale)
        out[:, :, q0:q1, :] = chunk
    return out.squeeze(0).transpose(0, 1)


def pixel_shuffle(hidden_states: torch.Tensor, grid_thw: torch.Tensor, merge_size: int = 2) -> torch.Tensor:
    """Channel-first Muse Glimmer pixel shuffle: `[N, 4, D] -> [N, D, 4] -> [N, 4*D]`."""
    factor = int(merge_size)
    dim = int(hidden_states.shape[-1])
    outputs = []
    offset = 0
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        n = t * h * w
        chunk = hidden_states[offset:offset + n]
        offset += n
        num_out = (h // factor) * (w // factor)
        perm = torch.arange(h * w, device=hidden_states.device)
        perm = perm.view(h // factor, factor, w // factor, factor).permute(0, 2, 1, 3).reshape(-1)
        if t > 1:
            perm = (perm.unsqueeze(0) + (torch.arange(t, device=hidden_states.device) * h * w).view(t, 1)).reshape(-1)
        merged = chunk[perm].view(t * num_out, factor * factor, dim)
        merged = merged.permute(0, 2, 1).contiguous().view(t * num_out, dim * factor * factor)
        outputs.append(merged)
    return torch.cat(outputs, dim=0)


def _linear_op(x: torch.Tensor, w, bias: torch.Tensor | None, compute_dtype: torch.dtype) -> torch.Tensor:
    if isinstance(w, MuseNVFP4Weight):
        wm = w.dequant(compute_dtype)
    elif isinstance(w, MuseMXFP8Weight):
        wm = w.dequant(compute_dtype)
    else:
        wm = w if w.dtype == compute_dtype else w.to(compute_dtype)
    bm = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))
    return F.linear(x if x.dtype == compute_dtype else x.to(compute_dtype), wm, bm)


def _pop_vision_linear(raw: dict, base: str):
    """Pop NVFP4, MXFP8, or plain BF16/FP32 linear weight + optional bias for a vision sublayer."""
    bias = raw.pop(f"{base}.bias", None)
    if f"{base}.weight_scale_2" in raw and raw[f"{base}.weight"].dtype == torch.uint8:
        w = MuseNVFP4Weight(
            w_q=raw.pop(f"{base}.weight").view(torch.uint8).contiguous(),
            w_sf=raw.pop(f"{base}.weight_scale").view(torch.uint8).contiguous(),
            w_s2=raw.pop(f"{base}.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
            input_scale=raw.pop(f"{base}.input_scale", None),
            product="w4a16",
        )
        return w, bias
    scale_key = f"{base}.weight_scale_inv" if f"{base}.weight_scale_inv" in raw else f"{base}.weight_scale"
    if scale_key in raw and raw[f"{base}.weight"].dtype == torch.float8_e4m3fn:
        w = MuseMXFP8Weight(
            w_fp8=raw.pop(f"{base}.weight").contiguous(),
            w_scale=raw.pop(scale_key).view(torch.uint8).contiguous(),
            bias=bias,
        )
        return w, bias
    return raw.pop(f"{base}.weight").contiguous(), bias


@dataclass
class _VisionLayer:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    q_w: object
    q_b: torch.Tensor | None
    k_w: object
    k_b: torch.Tensor | None
    v_w: object
    v_b: torch.Tensor | None
    o_w: object
    o_b: torch.Tensor | None
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    fc1_w: object
    fc1_b: torch.Tensor | None
    fc2_w: object
    fc2_b: torch.Tensor | None


class MuseGlimmerVisionTower:
    """Muse Glimmer 1.5 ViT-G/14 + pixel_shuffle + VisionAdapter + VisionProjection + perception_emb_norm."""

    def __init__(self, cfg: MuseVisionConfig, raw: dict, *, rms_norm_eps: float = 1e-5,
                 device: str = "cuda", mode: str | None = None):
        self.cfg = cfg
        self.rms_norm_eps = float(rms_norm_eps)
        self.device = torch.device(device)
        self.mode = (mode or _S.get("MUSE_VISION_MODE") or "reference_fp32").strip()
        if self.mode not in ("reference_fp32", "packed_bf16"):
            raise ValueError(f"MUSE_VISION_MODE must be reference_fp32 or packed_bf16, got {self.mode!r}")
        self.dtype = torch.float32 if self.mode == "reference_fp32" else torch.bfloat16
        self.stats: dict = {"images": 0, "patches": 0, "ms": 0.0, "mode": self.mode}
        self.side_images = True
        self._nbytes = int(sum(v.numel() * v.element_size() for v in raw.values() if torch.is_tensor(v)))
        self.t: dict[str, int] = {k: int(v.numel() * v.element_size()) for k, v in raw.items() if torch.is_tensor(v)}

        self.patch_w, _ = _pop_vision_linear(raw, "model.vision_tower.patch_embedder.patch_embedding")
        self.pos_table = raw.pop("model.vision_tower.patch_embedder.position_embedding_table.weight").contiguous()
        self.ln_pre_w = raw.pop("model.vision_tower.ln_pre.weight").contiguous()
        self.ln_pre_b = raw.pop("model.vision_tower.ln_pre.bias").contiguous()
        self.ln_post_w = raw.pop("model.vision_tower.ln_post.weight").contiguous()
        self.ln_post_b = raw.pop("model.vision_tower.ln_post.bias").contiguous()

        self.layers: list[_VisionLayer] = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.vision_tower.layers.{i}"
            qw, qb = _pop_vision_linear(raw, f"{p}.attn.q_proj")
            kw, kb = _pop_vision_linear(raw, f"{p}.attn.k_proj")
            vw, vb = _pop_vision_linear(raw, f"{p}.attn.v_proj")
            ow, ob = _pop_vision_linear(raw, f"{p}.attn.proj")
            f1w, f1b = _pop_vision_linear(raw, f"{p}.mlp.fc1")
            f2w, f2b = _pop_vision_linear(raw, f"{p}.mlp.fc2")
            self.layers.append(_VisionLayer(
                norm1_w=raw.pop(f"{p}.norm1.weight").contiguous(),
                norm1_b=raw.pop(f"{p}.norm1.bias").contiguous(),
                q_w=qw, q_b=qb, k_w=kw, k_b=kb, v_w=vw, v_b=vb, o_w=ow, o_b=ob,
                norm2_w=raw.pop(f"{p}.norm2.weight").contiguous(),
                norm2_b=raw.pop(f"{p}.norm2.bias").contiguous(),
                fc1_w=f1w, fc1_b=f1b, fc2_w=f2w, fc2_b=f2b,
            ))

        self.adapter_fc1_w, self.adapter_fc1_b = _pop_vision_linear(raw, "model.vision_adapter.fc1")
        self.adapter_fc2_w, self.adapter_fc2_b = _pop_vision_linear(raw, "model.vision_adapter.fc2")
        self.proj_w, self.proj_b = _pop_vision_linear(raw, "model.vision_projection")
        if raw:
            raise ValueError(f"Unconsumed vision tensors: {sorted(raw)[:10]}")

        spatial_dim = cfg.head_dim // 2
        self.inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=self.device) / spatial_dim)
        )
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def activation_bytes(self, n_patches: int) -> int:
        c = self.cfg
        bpe = 4 if self.mode == "reference_fp32" else 2
        per = bpe * (6 * c.hidden_size + 3 * c.intermediate_size) + 4 * c.patch_dim
        return int(n_patches) * per

    @torch.inference_mode()
    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        t0 = time.perf_counter()
        grid_t = torch.tensor([list(grid)], dtype=torch.long)
        with self._lock:
            out = self.encode_patches(pixel_values, grid_t)
        self.stats["images"] += 1
        self.stats["patches"] += int(pixel_values.shape[0])
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out

    @classmethod
    def from_checkpoint(cls, path: str, cfg: MuseGlimmerConfig, device: str = "cuda",
                        mode: str | None = None) -> "MuseGlimmerVisionTower":
        if cfg.vision is None:
            raise ValueError("MuseGlimmerConfig has no vision_config")
        snap, wmap = _resolve_weight_map(path)
        dev = torch.device(device)
        raw: dict[str, torch.Tensor] = {}
        by_shard: dict[str, list[str]] = {}
        for k, sh in wmap.items():
            if k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
                by_shard.setdefault(sh, []).append(k)
        for sh, keys in sorted(by_shard.items()):
            with safe_open(os.path.join(snap, sh), framework="pt", device=str(dev)) as sf:
                for k in keys:
                    raw[k] = sf.get_tensor(k)
        return cls(cfg.vision, raw, rms_norm_eps=cfg.rms_norm_eps, device=device, mode=mode)

    @torch.inference_mode()
    def encode_patches(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Encode `[N_patches, patch_dim]` + `grid_thw [B, 3]` -> `[N_merged, out_hidden_size]`."""
        cfg = self.cfg
        cdtype = torch.float32 if self.mode == "reference_fp32" else torch.bfloat16
        ctx = _strict_fp32_guard() if self.mode == "reference_fp32" else contextlib.nullcontext()
        with ctx:
            x = pixel_values.to(device=self.device, dtype=cdtype)
            h = _linear_op(x, self.patch_w, None, cdtype)

            idx, wts = bilinear_pos_embed_lookup(
                grid_thw.to(self.device), cfg.pos_emb_height, use_ij_pos_encoding=cfg.use_ij_pos_encoding
            )
            pos = (self.pos_table.to(torch.float32)[idx] * wts.to(torch.float32)[:, :, None]).sum(dim=0)
            h = h + pos.to(cdtype)

            h = F.layer_norm(h, (cfg.hidden_size,), self.ln_pre_w.to(cdtype), self.ln_pre_b.to(cdtype), cfg.layer_norm_eps)

            win_idx, cu_win = vision_window_index(grid_thw.cpu(), cfg.window_size, cfg.patch_size)
            win_idx = win_idx.to(self.device)
            cu_win_list = cu_win.tolist()
            cu_full = [0]
            for t, gh, gw in grid_thw.tolist():
                cu_full.append(cu_full[-1] + int(t) * int(gh) * int(gw))

            pos_ids = vision_position_ids(grid_thw.cpu()).to(self.device)[win_idx]
            freqs = pos_ids.float()[:, :, None] * self.inv_freq[None, None, :]
            freq = torch.cat((freqs[:, 0], freqs[:, 1]), dim=-1)
            cos, sin = freq.cos(), freq.sin()

            h = h[win_idx]
            scale = cfg.head_dim ** -0.5
            H_attn, D_attn = cfg.num_attention_heads, cfg.head_dim

            for li, layer in enumerate(self.layers):
                xn = F.layer_norm(h, (cfg.hidden_size,), layer.norm1_w.to(cdtype), layer.norm1_b.to(cdtype), cfg.layer_norm_eps)
                q = _linear_op(xn, layer.q_w, layer.q_b, cdtype).view(-1, H_attn, D_attn)
                k = _linear_op(xn, layer.k_w, layer.k_b, cdtype).view(-1, H_attn, D_attn)
                v = _linear_op(xn, layer.v_w, layer.v_b, cdtype).view(-1, H_attn, D_attn)
                q, k = _apply_vision_rope(q, k, cos, sin)

                segs = cu_win_list if cfg.layer_types[li] == "window_attention" else cu_full
                attn_out = torch.empty_like(q)
                for s0, s1 in zip(segs[:-1], segs[1:]):
                    if s1 > s0:
                        attn_out[s0:s1] = _blocked_sdpa_segment(q[s0:s1], k[s0:s1], v[s0:s1], scale=scale)
                attn_out = _linear_op(attn_out.reshape(-1, cfg.hidden_size), layer.o_w, layer.o_b, cdtype)
                h = h + attn_out

                xn2 = F.layer_norm(h, (cfg.hidden_size,), layer.norm2_w.to(cdtype), layer.norm2_b.to(cdtype), cfg.layer_norm_eps)
                m = F.gelu(_linear_op(xn2, layer.fc1_w, layer.fc1_b, cdtype), approximate="none")
                m = _linear_op(m, layer.fc2_w, layer.fc2_b, cdtype)
                h = h + m

            inv_perm = torch.argsort(win_idx)
            h = h[inv_perm]
            h = F.layer_norm(h, (cfg.hidden_size,), self.ln_post_w.to(cdtype), self.ln_post_b.to(cdtype), cfg.layer_norm_eps)
            h = pixel_shuffle(h, grid_thw.cpu(), merge_size=cfg.merge_size)

            h = F.gelu(_linear_op(h, self.adapter_fc1_w, self.adapter_fc1_b, cdtype), approximate="none")
            h = F.gelu(_linear_op(h, self.adapter_fc2_w, self.adapter_fc2_b, cdtype), approximate="none")
            h = _linear_op(h, self.proj_w, self.proj_b, cdtype)
            return weightless_rms_norm_pow(h, eps=self.rms_norm_eps, out_dtype=out_dtype)

    def encode_image(self, image, *, out_dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, tuple[int, int, int]]:
        patches, grid = preprocess_image(image, self.cfg)
        grid_t = torch.tensor([grid], dtype=torch.long)
        with self._lock:
            emb = self.encode_patches(patches, grid_t, out_dtype=out_dtype)
        return emb, grid

    def context(self, ids: list[int], images: list, cache: EmbedCache | None = None, on_encode=None):
        """Expand `<|patch|>` placeholders in `ids` and return `(full_ids, mm_ctx)` for `ImageRows` (1D pos).

        Never invokes the GPU tower here so host-side `_mm_rows` and `_mm_key_ids` remain O(1) and lock-free.
        """
        from engine.vision import Image as _EngineImage, digest_of

        cfg = self.cfg
        pid = cfg.image_token_id
        full: list[int] = []
        k_ids: list[int] = []
        spans: list[Span] = []
        norm_imgs: list = []
        img_idx = 0
        for tok_id in ids:
            if int(tok_id) != pid:
                full.append(int(tok_id))
                k_ids.append(int(tok_id))
                continue
            if img_idx >= len(images):
                raise ValueError("More <|patch|> placeholders than images supplied")
            im = images[img_idx]
            if hasattr(im, "pixel_values") and hasattr(im, "grid"):
                patches, grid = im.pixel_values, tuple(int(x) for x in im.grid)
                dig = getattr(im, "digest", None) or digest_of(patches, grid)
                src = getattr(im, "source", "")
                norm_im = _EngineImage(pixel_values=patches, grid=grid, digest=dig, source=src)
            else:
                patches, grid = preprocess_image(im, cfg)
                dig = digest_of(patches, grid)
                norm_im = _EngineImage(pixel_values=patches, grid=grid, digest=dig, source="")
            _, gh, gw = grid
            n_tok = (gh // cfg.merge_size) * (gw // cfg.merge_size)
            start = len(full)
            norm_imgs.append(norm_im)
            spans.append(Span(start=start, n=n_tok, image=img_idx, offset=0))
            full.extend([pid] * n_tok)
            k_ids.extend([key_id(dig)] * n_tok)
            img_idx += 1
        if img_idx != len(images):
            raise ValueError(f"Expected {len(images)} <|patch|> placeholders, found {img_idx}")

        tower = self

        class _MuseMMContext:
            def __init__(self, _n: int, _spans: list[Span], _imgs: list, _key_ids: list[int]):
                self.n = int(_n)
                self.spans = _spans
                self.images = _imgs
                self.tower = tower
                self.merge = tower.cfg.spatial_merge_size
                self.key_ids = _key_ids
                self.delta = 0
                self.pos_delta = 0
                self.axes = ()
                self.pos3 = torch.arange(self.n, dtype=torch.long).view(1, -1).expand(3, -1).contiguous()
                self.cache = cache
                self.on_encode = on_encode
                self._cache = cache
                self._on_encode = on_encode
                self._emb: dict[int, torch.Tensor] = {}
                self.encoded = 0

            @property
            def image_tokens(self) -> int:
                return sum(s.n for s in self.spans)

            def release(self) -> None:
                self._emb.clear()

            def embeds(self, j: int) -> torch.Tensor:
                j = int(j)
                x = self._emb.get(j)
                if x is not None:
                    return x
                im = self.images[j]
                x = self._cache.get(im.digest) if self._cache is not None else None
                if x is None:
                    if self._on_encode is not None:
                        self._on_encode(j + 1, len(self.images))
                    try:
                        x = tower.encode(im.pixel_values, im.grid)
                    finally:
                        if self._on_encode is not None:
                            self._on_encode(None, None)
                    self.encoded += 1
                    if self._cache is not None:
                        self._cache.put(im.digest, x)
                self._emb[j] = x
                return x

            def splice(self, h: torch.Tensor, start: int, n_rows: int) -> torch.Tensor:
                end = start + n_rows
                for sp in self.spans:
                    ov0 = max(start, sp.start)
                    ov1 = min(end, sp.start + sp.n)
                    if ov1 > ov0:
                        src0 = sp.offset + (ov0 - sp.start)
                        src1 = sp.offset + (ov1 - sp.start)
                        h[ov0 - start:ov1 - start].copy_(self.embeds(sp.image)[src0:src1].to(h.device, h.dtype))
                return h

        return full, _MuseMMContext(len(full), spans, norm_imgs, k_ids)

    def preprocessor(self, max_pixels: int = 0):
        from engine.vision import Image as _EngineImage, digest_of

        cfg = self.cfg
        max_toks = cfg.max_image_tokens
        if max_pixels and int(max_pixels) > 0:
            factor = cfg.patch_size * cfg.merge_size
            max_toks = max(1, min(max_toks, int(max_pixels) // (factor * factor)))
        use_cfg = MuseVisionConfig(**{**cfg.__dict__, "max_image_tokens": max_toks}) if max_toks != cfg.max_image_tokens else cfg

        class _Preproc:
            def __init__(self):
                self.proc = self
                self.backend = "pil_lanczos"
                self.merge = use_cfg.merge_size

            def __call__(self, image, source: str = ""):
                patches, grid = preprocess_image(image, use_cfg)
                return _EngineImage(
                    pixel_values=patches,
                    grid=grid,
                    digest=digest_of(patches, grid),
                    source=source,
                )

        return _Preproc()

    def warm(self) -> None:
        m = self.cfg.merge_size * 2
        n_p = m * m
        self.encode(
            torch.zeros((n_p, self.cfg.patch_dim), dtype=torch.float32),
            (1, m, m),
        )


def serve_hooks(path: str, cfg: MuseGlimmerConfig, device: str):
    """Server `ctx.vision` hooks returning `(tower_of, config_of)` for `build.Family.vision`."""
    if cfg.vision is None:
        return None, lambda _p: None
    vcfg = cfg.vision

    class _VSpec:
        depth = vcfg.num_hidden_layers
        image_token_id = vcfg.image_token_id
        patch_size = vcfg.patch_size
        spatial_merge_size = vcfg.merge_size

    def config_of(_snap: str):
        return _VSpec()

    def tower_of(_vc):
        return MuseGlimmerVisionTower.from_checkpoint(path, cfg, device=str(device))

    return tower_of, config_of
