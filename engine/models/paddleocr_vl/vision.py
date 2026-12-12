"""PaddleOCR-VL-1.8 vision tower (27-layer SigLIP/NaViT ViT + `mlp_AR` 2x2 projector),
image preprocessor (`smart_resize`, raster patch layout), and 3D contiguous M-RoPE layout.

Exact upstream parity with `PaddlePaddle/PaddleOCR-VL-1.8`:
  - `image_processing_paddleocr_vl.py`: `smart_resize(factor=28, min_pixels=112896, max_pixels=1003520)`,
    PIL bicubic resize, rescale 1/255, normalize mean=0.5/std=0.5, `temporal_patch_size=1`,
    raster patch layout `[grid_h * grid_w, 3, 14, 14]`.
  - `modeling_paddleocr_vl.py`: `PaddleOCRVisionModel` (Conv2d 14x14 + 27x27 bilinear pos_emb +
    2D SigLIP RoPE at theta=10,000 + 27 pre-LN blocks with `gelu_pytorch_tanh` + `post_layernorm`)
    followed by `Projector` (`mlp_AR`: `pre_norm` eps=1e-5, 2x2 spatial merge `(t, h//2, 2, w//2, 2, d)`
    -> `(t*h//2*w//2, 4*d)`, `linear_1`, exact GELU, `linear_2`).
  - `get_rope_index` & `apply_multimodal_rotary_pos_emb`: 3D M-RoPE with contiguous axes
    `[0]*16 + [1]*24 + [2]*24` over `mrope_section = [16, 24, 24]`.
  - Runs in FP32 with TF32 disabled for matmul and cuDNN by default (`PADDLEOCR_VL_VISION_FP32=1`),
    thread-safe across concurrent side-slot vision encodes (`side_images = True`).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import types
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from engine.settings import SETTINGS as _S
from engine.vision import EmbedCache, Image, Span, digest_of, expand

#: Upstream `preprocessor_config.json` defaults for `PaddlePaddle/PaddleOCR-VL-1.8`.
PROCESSING = {
    "patch_size": 14,
    "temporal_patch_size": 1,
    "merge_size": 2,
    "min_pixels": 112896,      # 28 * 28 * 144
    "max_pixels": 1003520,     # 28 * 28 * 1280
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 1.0 / 255.0,
}

_UNUSED_VISUAL_PREFIXES = (
    "visual.vision_model.head.",
    "model.visual.vision_model.head.",
    "visual.vision_model.embeddings.packing_position_embedding.",
    "model.visual.vision_model.embeddings.packing_position_embedding.",
)


class _Fp32VisionGuard:
    """Thread-safe refcounted guard disabling TF32 on cuBLAS and cuDNN during FP32 vision encoding."""

    _lk = threading.Lock()
    _inside = 0
    _saved = None

    def __enter__(self):
        cls = type(self)
        with cls._lk:
            if cls._inside == 0:
                prec = torch.get_float32_matmul_precision()
                cudnn = torch.backends.cudnn.allow_tf32
                if prec != "highest":
                    torch.set_float32_matmul_precision("highest")
                if cudnn:
                    torch.backends.cudnn.allow_tf32 = False
                cls._saved = (prec, cudnn)
            cls._inside += 1
        return self

    def __exit__(self, *exc):
        cls = type(self)
        with cls._lk:
            cls._inside -= 1
            if cls._inside == 0 and cls._saved is not None:
                prec, cudnn = cls._saved
                cls._saved = None
                if cudnn:
                    torch.backends.cudnn.allow_tf32 = True
                if prec != "highest":
                    torch.set_float32_matmul_precision(prec)
        return False


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 112896,
    max_pixels: int = 1003520,
) -> tuple[int, int]:
    """Upstream `image_processing_paddleocr_vl.smart_resize` exact dimension rule."""
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive, got {height}x{width}")
    if height < factor:
        width = round((width * factor) / height)
        height = factor
    if width < factor:
        height = round((height * factor) / width)
        width = factor
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


@dataclass
class PaddleOCRVisionConfig:
    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    in_channels: int
    image_size: int
    out_hidden_size: int
    layer_norm_eps: float = 1e-6
    projector_norm_eps: float = 1e-5
    hidden_act: str = "gelu_pytorch_tanh"
    rope_theta: float = 10000.0
    image_token_id: int = 100295
    video_token_id: int = 101307
    vision_start_token_id: int = 101305
    vision_end_token_id: int = 101306

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def num_position_embeddings(self) -> int:
        return (self.image_size // self.patch_size) ** 2


def vision_config_from(cfg_or_raw) -> PaddleOCRVisionConfig | None:
    """Build `PaddleOCRVisionConfig` from a `PaddleOCRVLConfig` or raw config dict."""
    if isinstance(cfg_or_raw, dict):
        v = cfg_or_raw.get("vision_config")
        if not v:
            return None
        out_h = int(cfg_or_raw["hidden_size"])
        img_id = int(cfg_or_raw.get("image_token_id", 100295))
        vid_id = int(cfg_or_raw.get("video_token_id", 101307))
        vs_id = int(cfg_or_raw.get("vision_start_token_id", 101305))
        ve_id = int(cfg_or_raw.get("vision_end_token_id", 101306))
    else:
        v = getattr(cfg_or_raw, "vision_config", None)
        if not v:
            return None
        out_h = int(cfg_or_raw.hidden_size)
        img_id = int(getattr(cfg_or_raw, "image_token_id", 100295))
        vid_id = int(getattr(cfg_or_raw, "video_token_id", 101307))
        vs_id = int(getattr(cfg_or_raw, "vision_start_token_id", 101305))
        ve_id = int(getattr(cfg_or_raw, "vision_end_token_id", 101306))

    return PaddleOCRVisionConfig(
        depth=int(v["num_hidden_layers"]),
        hidden_size=int(v["hidden_size"]),
        num_heads=int(v["num_attention_heads"]),
        intermediate_size=int(v["intermediate_size"]),
        patch_size=int(v.get("patch_size", 14)),
        spatial_merge_size=int(v.get("spatial_merge_size", 2)),
        temporal_patch_size=1,
        in_channels=int(v.get("num_channels", 3)),
        image_size=int(v.get("image_size", 384)),
        out_hidden_size=out_h,
        layer_norm_eps=float(v.get("layer_norm_eps", 1e-6)),
        projector_norm_eps=1e-5,
        hidden_act=str(v.get("hidden_act", "gelu_pytorch_tanh")),
        rope_theta=10000.0,
        image_token_id=img_id,
        video_token_id=vid_id,
        vision_start_token_id=vs_id,
        vision_end_token_id=ve_id,
    )


def load_processing_config(snapshot: str) -> dict:
    """Read `preprocessor_config.json` from `snapshot` when present, falling back to `PROCESSING`."""
    p = dict(PROCESSING)
    fp = os.path.join(snapshot, "preprocessor_config.json")
    if os.path.isfile(fp):
        with open(fp, encoding="utf-8") as f:
            raw = json.load(f)
        for k in ("patch_size", "temporal_patch_size", "merge_size", "min_pixels", "max_pixels",
                  "image_mean", "image_std", "rescale_factor"):
            if k in raw and raw[k] is not None:
                p[k] = raw[k]
    return p


class PaddleOCRVLPreprocessor:
    """PIL-based preprocessor matching `PaddleOCRVLImageProcessor` bit-for-bit (raster patch layout)."""

    backend = "pil"

    def __init__(self, max_pixels: int = 0, dtype: torch.dtype | None = None, processing: dict | None = None):
        p = dict(PROCESSING if processing is None else processing)
        cap = int(p["max_pixels"])
        if max_pixels and int(max_pixels) > 0:
            cap = int(max_pixels)
        lo = min(int(p["min_pixels"]), cap)
        self.processing = {**p, "max_pixels": cap, "min_pixels": lo}
        self.patch_size = int(p["patch_size"])
        self.merge = int(p["merge_size"])
        self.temporal_patch_size = int(p.get("temporal_patch_size", 1))
        if self.temporal_patch_size != 1:
            raise ValueError(f"PaddleOCR-VL image processor requires temporal_patch_size=1, got {self.temporal_patch_size}")
        self.min_pixels = lo
        self.max_pixels = cap
        self.rescale_factor = float(p.get("rescale_factor", 1.0 / 255.0))
        self.mean = np.asarray(p["image_mean"], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(p["image_std"], dtype=np.float32).reshape(1, 1, 3)
        self.dtype = dtype
        self.proc = self

    def __call__(self, pil, source: str = "") -> Image:
        from PIL import Image as PILImage

        rgb = pil.convert("RGB")
        w, h = rgb.size
        factor = self.patch_size * self.merge
        rh, rw = smart_resize(h, w, factor=factor, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        if (rw, rh) != (w, h):
            rgb = rgb.resize((rw, rh), resample=PILImage.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) * np.float32(self.rescale_factor)
        arr = (arr - self.mean) / self.std
        # HWC -> CHW -> [1, 1, C, gh, P, gw, P] -> [1, gh, gw, C, 1, P, P] -> [gh*gw, C, P, P]
        chw = arr.transpose(2, 0, 1)
        P = self.patch_size
        gh, gw = rh // P, rw // P
        patches = chw.reshape(1, 1, 3, gh, P, gw, P).transpose(0, 3, 5, 2, 1, 4, 6)
        flat = np.ascontiguousarray(patches.reshape(gh * gw, 3, P, P))
        pv = torch.from_numpy(flat)
        if self.dtype is not None and pv.dtype != self.dtype:
            pv = pv.to(self.dtype)
        pv = pv.contiguous()
        grid = (1, gh, gw)
        return Image(pixel_values=pv, grid=grid, digest=digest_of(pv, grid), source=source)


# ------------------------------------------------------------------ 3D Contiguous M-RoPE Layout
def rope_positions(
    n: int,
    spans: list[Span],
    grids: list[tuple[int, int, int]],
    merge: int,
) -> tuple[torch.Tensor, int]:
    """Compute `(pos3 [3, n], delta)` matching `PaddleOCRVLForConditionalGeneration.get_rope_index`."""
    parts: list[torch.Tensor] = []
    cur = 0
    row = 0
    for s in spans:
        if s.start < row:
            raise ValueError(f"image span at row {s.start} overlaps earlier rows (up to {row})")
        if s.start > row:
            L = s.start - row
            parts.append(torch.arange(L, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
            cur += L
        t, h, w = grids[s.image]
        lt, lh, lw = int(t), int(h) // merge, int(w) // merge
        if lt * lh * lw != s.n:
            raise ValueError(f"span of {s.n} rows for a {lt}x{lh}x{lw} merged grid")
        # Images have second_per_grid_t = 0 in upstream get_rope_index -> t_index is all 0 + cur.
        pt = torch.zeros(lt * lh * lw, dtype=torch.long) + cur
        ph = torch.arange(lh, dtype=torch.long).view(1, -1, 1).expand(lt, -1, lw).flatten() + cur
        pw = torch.arange(lw, dtype=torch.long).view(1, 1, -1).expand(lt, lh, -1).flatten() + cur
        block = torch.stack((pt, ph, pw), dim=0)
        parts.append(block)
        cur = int(block.max().item()) + 1
        row = s.start + s.n
    if n > row:
        parts.append(torch.arange(n - row, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
    pos = torch.cat(parts, dim=1) if parts else torch.zeros(3, 0, dtype=torch.long)
    if pos.shape[1] != n:
        raise ValueError(f"spans past the prompt's {n} rows (got {pos.shape[1]})")
    delta = int(pos.max().item()) + 1 - n if n else 0
    return pos.long(), delta


def rope_axes(rotary_dim: int, section: list[int]) -> list[int]:
    """Contiguous M-RoPE axis map `[0]*t + [1]*h + [2]*w` matching `apply_multimodal_rotary_pos_emb`."""
    nf = int(rotary_dim) // 2
    if len(section) != 3:
        raise ValueError(f"mrope_section must have 3 elements, got {section}")
    t, h, w = (int(x) for x in section)
    if t + h + w != nf:
        raise ValueError(f"mrope_section {section} sums to {t + h + w}, expected {nf}")
    return [0] * t + [1] * h + [2] * w


# ------------------------------------------------------------------ Vision Tower
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    if q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                          SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
                                                  is_causal=False, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
                                          is_causal=False, scale=scale)


def _canonical_vision_key(key: str) -> str | None:
    """Map checkpoint vision & `mlp_AR` keys into compact internal names, dropping unused head/packing."""
    if key.startswith(_UNUSED_VISUAL_PREFIXES):
        return None
    for pre in ("model.visual.vision_model.", "visual.vision_model."):
        if key.startswith(pre):
            return "v." + key[len(pre):]
    for pre in ("model.mlp_AR.", "mlp_AR."):
        if key.startswith(pre):
            return "p." + key[len(pre):]
    return None


class PaddleOCRVisionTower:
    """27-layer SigLIP/NaViT Vision Encoder + `mlp_AR` 2x2 Spatial Projector.

    Implements the server's vision-tower protocol (`preprocessor`, `warm`, `context`, `encode`,
    `activation_bytes`, `side_images=True`) with thread-safe FP32/no-TF32 execution by default.
    """

    side_images = True

    def __init__(
        self,
        cfg: PaddleOCRVisionConfig,
        tensors: dict[str, torch.Tensor],
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        out_dtype: torch.dtype | None = None,
        text_rope=None,
        processing: dict | None = None,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.out_dtype = out_dtype if out_dtype is not None else (
            torch.bfloat16 if self.device.type == "cuda" else dtype
        )
        self.t = {k: v.to(device=self.device, dtype=dtype).contiguous() for k, v in tensors.items()}
        missing = [k for k in self._required() if k not in self.t]
        if missing:
            raise RuntimeError(f"PaddleOCR-VL vision tower missing {len(missing)} tensor(s), e.g. {missing[:4]}")

        dim = cfg.head_dim // 2
        # Computed on CPU in fp32 then moved to device (avoids device-specific pow() 1-ULP drift).
        self.inv_freq = (
            1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        ).to(self.device)
        self.pos_side = int(round(self.t["v.embeddings.position_embedding.weight"].shape[0] ** 0.5))
        self.text_rope = text_rope
        self.processing = dict(PROCESSING if processing is None else processing)
        self.stats = {"images": 0, "patches": 0, "ms": 0.0}

    def _required(self) -> list[str]:
        out = [
            "v.embeddings.patch_embedding.weight",
            "v.embeddings.patch_embedding.bias",
            "v.embeddings.position_embedding.weight",
            "v.post_layernorm.weight",
            "v.post_layernorm.bias",
            "p.pre_norm.weight",
            "p.pre_norm.bias",
            "p.linear_1.weight",
            "p.linear_1.bias",
            "p.linear_2.weight",
            "p.linear_2.bias",
        ]
        for i in range(self.cfg.depth):
            p = f"v.encoder.layers.{i}"
            out.extend([
                f"{p}.layer_norm1.weight", f"{p}.layer_norm1.bias",
                f"{p}.layer_norm2.weight", f"{p}.layer_norm2.bias",
                f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.q_proj.bias",
                f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.k_proj.bias",
                f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.v_proj.bias",
                f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.out_proj.bias",
                f"{p}.mlp.fc1.weight", f"{p}.mlp.fc1.bias",
                f"{p}.mlp.fc2.weight", f"{p}.mlp.fc2.bias",
            ])
        return out

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.t.values())

    def activation_bytes(self, n_patches: int) -> int:
        """Upper-bound peak activation bytes for one image of `n_patches` patches."""
        c = self.cfg
        elem = 4 if self.dtype == torch.float32 else 2
        d, i = c.hidden_size, c.intermediate_size
        per = elem * (6 * d + 2 * i) + 8 * d + 4 * c.patch_dim
        return int(n_patches) * per

    def _interpolate_pos(self, h: int, w: int) -> torch.Tensor:
        w_pos = self.t["v.embeddings.position_embedding.weight"]
        d = w_pos.shape[-1]
        s = self.pos_side
        grid = w_pos.reshape(1, s, s, d).permute(0, 3, 1, 2)
        interp = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)
        return interp.permute(0, 2, 3, 1).reshape(h * w, d)

    def _rope_2d(self, t: int, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = t * h * w
        pids_flat = torch.arange(n, device=self.device) % (h * w)
        hids = pids_flat // w
        wids = pids_flat % w
        pids = torch.stack((hids, wids), dim=-1)
        max_grid = max(h, w)
        seq = torch.arange(max_grid, device=self.device, dtype=torch.float32)
        freqs = torch.outer(seq, self.inv_freq)
        rope = freqs[pids].flatten(1).repeat(1, 2)
        return rope.cos(), rope.sin()

    def _attn(self, x: torch.Tensor, p: str, cos: torch.Tensor, sin: torch.Tensor, seglen: int) -> torch.Tensor:
        c = self.cfg
        n = x.shape[0]
        q = F.linear(x, self.t[f"{p}.self_attn.q_proj.weight"], self.t[f"{p}.self_attn.q_proj.bias"])
        k = F.linear(x, self.t[f"{p}.self_attn.k_proj.weight"], self.t[f"{p}.self_attn.k_proj.bias"])
        v = F.linear(x, self.t[f"{p}.self_attn.v_proj.weight"], self.t[f"{p}.self_attn.v_proj.bias"])
        q = q.view(n, c.num_heads, c.head_dim)
        k = k.view(n, c.num_heads, c.head_dim)
        v = v.view(n, c.num_heads, c.head_dim)

        # 2D RoPE in fp32 (matching modeling_paddleocr_vl.apply_rotary_pos_emb_vision)
        qf, kf = q.float(), k.float()
        cf, sf = cos.unsqueeze(-2), sin.unsqueeze(-2)
        q = (qf * cf + _rotate_half(qf) * sf).to(x.dtype)
        k = (kf * cf + _rotate_half(kf) * sf).to(x.dtype)

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        scale = c.head_dim ** -0.5
        if seglen == n:
            o = _sdpa(q, k, v, scale).transpose(1, 2).reshape(n, -1).contiguous()
        else:
            outs = [
                _sdpa(qs, ks, vs, scale).transpose(1, 2).contiguous()
                for qs, ks, vs in zip(q.split(seglen, dim=2), k.split(seglen, dim=2), v.split(seglen, dim=2))
            ]
            o = torch.cat(outs, dim=1).reshape(n, -1).contiguous()
        return F.linear(o, self.t[f"{p}.self_attn.out_proj.weight"], self.t[f"{p}.self_attn.out_proj.bias"])

    def _mlp(self, x: torch.Tensor, p: str) -> torch.Tensor:
        h = F.linear(x, self.t[f"{p}.mlp.fc1.weight"], self.t[f"{p}.mlp.fc1.bias"])
        if self.cfg.hidden_act == "gelu_pytorch_tanh":
            h = F.gelu(h, approximate="tanh")
        elif self.cfg.hidden_act in ("gelu", "gelu_new_exact"):
            h = F.gelu(h)
        elif self.cfg.hidden_act == "silu":
            h = F.silu(h)
        else:
            raise NotImplementedError(f"unsupported vision hidden_act {self.cfg.hidden_act!r}")
        return F.linear(h, self.t[f"{p}.mlp.fc2.weight"], self.t[f"{p}.mlp.fc2.bias"])

    def _encode_impl(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        c = self.cfg
        t, h, w = (int(g) for g in grid)
        n = t * h * w
        if pixel_values.shape[0] != n:
            raise ValueError(f"{pixel_values.shape[0]} patches for a {t}x{h}x{w} grid")
        m = c.spatial_merge_size
        if h % m != 0 or w % m != 0:
            raise ValueError(f"grid {t}x{h}x{w} is not divisible by spatial_merge_size={m}")

        pv = pixel_values.to(device=self.device, dtype=self.dtype)
        if pv.ndim == 2:
            pv = pv.view(n, c.in_channels, c.patch_size, c.patch_size)
        elif pv.ndim == 5:
            pv = pv.reshape(n, c.in_channels, c.patch_size, c.patch_size)

        x = F.conv2d(
            pv,
            self.t["v.embeddings.patch_embedding.weight"],
            self.t["v.embeddings.patch_embedding.bias"],
            stride=c.patch_size,
        ).flatten(1)
        pos = self._interpolate_pos(h, w)
        if t > 1:
            pos = pos.repeat(t, 1)
        x = x + pos.to(x.dtype)

        cos, sin = self._rope_2d(t, h, w)
        eps = c.layer_norm_eps
        seglen = h * w
        for i in range(c.depth):
            p = f"v.encoder.layers.{i}"
            y = F.layer_norm(x, (c.hidden_size,), self.t[f"{p}.layer_norm1.weight"],
                             self.t[f"{p}.layer_norm1.bias"], eps)
            x = x + self._attn(y, p, cos, sin, seglen)
            y = F.layer_norm(x, (c.hidden_size,), self.t[f"{p}.layer_norm2.weight"],
                             self.t[f"{p}.layer_norm2.bias"], eps)
            x = x + self._mlp(y, p)

        x = F.layer_norm(x, (c.hidden_size,), self.t["v.post_layernorm.weight"],
                         self.t["v.post_layernorm.bias"], eps)

        # mlp_AR Projector: pre_norm (eps=1e-5) -> 2x2 raster-to-block merge -> linear_1 -> exact GELU -> linear_2
        x = F.layer_norm(x, (c.hidden_size,), self.t["p.pre_norm.weight"],
                         self.t["p.pre_norm.bias"], c.projector_norm_eps)
        x = (
            x.reshape(t, h // m, m, w // m, m, c.hidden_size)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(t * (h // m) * (w // m), m * m * c.hidden_size)
        )
        x = F.linear(x, self.t["p.linear_1.weight"], self.t["p.linear_1.bias"])
        x = F.gelu(x)
        x = F.linear(x, self.t["p.linear_2.weight"], self.t["p.linear_2.bias"])
        return x.to(self.out_dtype)

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        t0 = time.perf_counter()
        if self.dtype == torch.float32:
            with _Fp32VisionGuard():
                out = self._encode_impl(pixel_values, grid)
        else:
            out = self._encode_impl(pixel_values, grid)
        self.stats["images"] += 1
        self.stats["patches"] += int(pixel_values.shape[0])
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out

    # --- server/app.py `_load_vision` & `_vision_context` hooks ---
    def preprocessor(self, max_pixels: int = 0) -> PaddleOCRVLPreprocessor:
        return PaddleOCRVLPreprocessor(max_pixels=max_pixels, dtype=self.dtype, processing=self.processing)

    def warm(self) -> None:
        m = self.cfg.spatial_merge_size * 2
        self.encode(torch.zeros((m * m, self.cfg.in_channels, self.cfg.patch_size, self.cfg.patch_size),
                                dtype=self.dtype), (1, m, m))

    def context(self, ids: list[int], images: list[Image], cache: EmbedCache | None = None, on_encode=None):
        from engine.methods.mm_layout import LayoutMM

        if self.text_rope is None:
            raise ValueError("vision tower has no text_rope: load it via load_tower")
        full, spans = expand(list(ids), images, self.cfg.image_token_id, self.cfg.spatial_merge_size)
        return full, LayoutMM(
            full, spans, images, self, self.text_rope,
            positions=rope_positions, axes=rope_axes,
            cache=cache, on_encode=on_encode,
        )


def tower_tensors_from_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract and canonicalize `visual.*` + `mlp_AR.*` tensors from a Hugging Face state dict."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        ck = _canonical_vision_key(k)
        if ck is not None:
            out[ck] = v
    return out


def load_tower(
    snapshot: str,
    cfg,
    device: str = "cuda",
    dtype: torch.dtype | None = None,
) -> PaddleOCRVisionTower | None:
    """Load `PaddleOCRVisionTower` from `snapshot`'s safetensors checkpoint."""
    from safetensors import safe_open

    vcfg = vision_config_from(cfg)
    if vcfg is None or not os.path.isdir(snapshot):
        return None
    if dtype is None:
        use_fp32 = (_S.get("PADDLEOCR_VL_VISION_FP32", "1").strip() != "0")
        dtype = torch.float32 if use_fp32 else torch.bfloat16

    idx = os.path.join(snapshot, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        files = sorted({v for k, v in wm.items() if _canonical_vision_key(k) is not None})
    else:
        files = sorted(n for n in os.listdir(snapshot) if n.endswith(".safetensors"))

    tensors: dict[str, torch.Tensor] = {}
    for fname in files:
        with safe_open(os.path.join(snapshot, fname), framework="pt", device="cpu") as f:
            for key in f.keys():
                ck = _canonical_vision_key(key)
                if ck is not None:
                    tensors[ck] = f.get_tensor(key)
    if not tensors:
        return None

    rotary_dim = int(cfg["head_dim"] if isinstance(cfg, dict) else cfg.rotary_dim)
    sec = list(cfg["rope_scaling"]["mrope_section"] if isinstance(cfg, dict) else cfg.mrope_section)
    rope_axes(rotary_dim, sec)
    text_rope = types.SimpleNamespace(rotary_dim=rotary_dim, mrope_section=sec)
    processing = load_processing_config(snapshot)
    return PaddleOCRVisionTower(
        vcfg, tensors, device=device, dtype=dtype,
        out_dtype=torch.bfloat16 if torch.device(device).type == "cuda" else dtype,
        text_rope=text_rope, processing=processing,
    )


def serve_hooks(path: str, cfg, device: str):
    """Server `ctx.vision` hooks returning `(tower_of, config_of)` for `build.Family.vision`."""
    if getattr(cfg, "vision_config", None) is None:
        return None, lambda p: None

    def config_of(snap: str):
        return vision_config_from(cfg)

    def tower_of(vcfg):
        return load_tower(cfg.path, cfg, device=str(device))

    return tower_of, config_of
