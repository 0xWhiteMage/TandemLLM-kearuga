"""LightOnOCR-3-1B vision tower (24-layer Pixtral ViT + 2x2 patch-merger MLP) and multimodal hooks.

Implements exact parity with HuggingFace `LightOnOcrForConditionalGeneration` / `PixtralVisionModel`:
  - Preprocessor: `PixtralImageProcessor` (`longest_edge=1540`, `patch_size=14`, CLIP mean/std,
    bicubic resize rounding up to a multiple of `patch_size=14`). Patches are packed as
    `[h * w, 3, 14, 14]` so `img.pixel_values.shape[0]` equals `n_patches` for server admission
    checks (`server/images.py`) and unpacked losslessly to `[1, 3, h*14, w*14]` for `patch_conv`.
  - Vision encoder (`model.vision_encoder.*`):
      * `patch_conv`: Conv2d(3, 1024, kernel=14, stride=14, bias=False)
      * `ln_pre`: RMSNorm (`eps=1e-5`)
      * 2D Pixtral RoPE (`theta=10000`, even freqs for height, odd freqs for width)
      * 24 layers: RMSNorm (`eps=1e-5`) + 16-head bidirectional attention (`head_dim=64`, no bias) +
        RMSNorm (`eps=1e-5`) + SwiGLU FFN (`1024 -> 4096 -> 1024`, no bias)
  - Multimodal projector (`model.vision_projection.*`):
      * `norm`: RMSNorm (`eps=text.rms_norm_eps=1e-6`)
      * `patch_merger`: channel-first `F.unfold(kernel_size=2, stride=2)` (truncating odd trailing
        patch row/col, matching `LightOnOcrProcessor`'s `(h // 2) * (w // 2)` token count) +
        `merging_layer` (`4096 -> 1024`, no bias)
      * `linear_1` (`1024 -> 1024`, no bias) -> exact `F.gelu` -> `linear_2` (`1024 -> 1024`, no bias)
  - Language model uses standard 1D RoPE (`pos_delta = 0`), so `MMContext.rows` only splices image
    embeddings into placeholder rows (`image_token_id = 151655`).
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from engine.models.lightonocr.config import LightOnOCRConfig, LightOnOCRVisionConfig, load_lightonocr_config
from engine.settings import SETTINGS as _S
from engine.vision import EmbedCache, KEY_BASE, Span, key_id

PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)
VISION_ENC_PREFIXES = ("model.vision_encoder.", "vision_encoder.")
VISION_PROJ_PREFIXES = ("model.vision_projection.", "vision_projection.")


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact Pixtral / LightOnOCR RMSNorm (fp32 variance, cast to input dtype, multiply weight)."""
    dt = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(var + eps)).to(dt)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _sdpa_noncausal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Bidirectional attention over one image; on CUDA force fused backends to avoid O(S^2) matrix."""
    if q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if q.dtype == torch.float32:
            backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
        else:
            backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]
        with sdpa_kernel(backends):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
                                                  is_causal=False, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
                                          is_causal=False, scale=scale)


class _Fp32VisionGuard:
    """Temporarily run CUDA vision matmuls/convs in strict IEEE FP32 (TF32 disabled)."""

    def __init__(self, enabled: bool, is_cuda: bool):
        self.active = bool(enabled and is_cuda)
        self._mm_tf32 = None
        self._cd_tf32 = None
        self._prec = None

    def __enter__(self):
        if self.active:
            self._mm_tf32 = torch.backends.cuda.matmul.allow_tf32
            self._cd_tf32 = torch.backends.cudnn.allow_tf32
            self._prec = torch.get_float32_matmul_precision()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        return self

    def __exit__(self, *exc):
        if self.active:
            torch.backends.cuda.matmul.allow_tf32 = self._mm_tf32
            torch.backends.cudnn.allow_tf32 = self._cd_tf32
            torch.set_float32_matmul_precision(self._prec)


def pixtral_resize_size(height: int, width: int, longest_edge: int = 1540,
                        patch_size: int = 14) -> tuple[int, int]:
    """Match `processing_lighton_ocr.get_resize_output_image_size`."""
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image size {height}x{width}")
    ratio = max(height / longest_edge, width / longest_edge)
    if ratio > 1.0:
        height = int(math.floor(height / ratio))
        width = int(math.floor(width / ratio))
    nh = (height - 1) // patch_size + 1
    nw = (width - 1) // patch_size + 1
    return nh * patch_size, nw * patch_size


def image_tokens(grid: tuple[int, int, int], merge: int = 2) -> int:
    """Merged image token count matching `LightOnOcrProcessor` and `F.unfold(stride=merge)`."""
    t, h, w = grid
    return int(t) * (int(h) // int(merge)) * (int(w) // int(merge))


def pack_chw_to_patches(chw: torch.Tensor, patch_size: int) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Losslessly repack `[1, C, H, W]` (or `[C, H, W]`) to `[h*w, C, P, P]` so `shape[0] == n_patches`."""
    if chw.dim() == 4:
        assert chw.shape[0] == 1, chw.shape
        chw = chw[0]
    c, H, W = chw.shape
    if H % patch_size or W % patch_size:
        raise ValueError(f"image {H}x{W} is not divisible by patch_size={patch_size}")
    h, w = H // patch_size, W // patch_size
    patches = chw.view(c, h, patch_size, w, patch_size).permute(1, 3, 0, 2, 4).reshape(h * w, c, patch_size, patch_size)
    return patches.contiguous(), (1, h, w)


def unpack_patches_to_chw(patches: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
    """Inverse of `pack_chw_to_patches`: `[h*w, C, P, P]` -> `[1, C, h*P, w*P]`."""
    t, h, w = (int(x) for x in grid)
    assert t == 1, grid
    _, c, p, q = patches.shape
    return patches.view(h, w, c, p, q).permute(2, 0, 3, 1, 4).reshape(1, c, h * p, w * q).contiguous()


def digest_of(pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> bytes:
    """Content digest over preprocessed patches and grid (never URL)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(tuple(int(g) for g in grid)).encode())
    h.update(str(pixel_values.dtype).encode())
    x = pixel_values.detach().to("cpu").contiguous()
    if x.dtype == torch.bfloat16:
        x = x.view(torch.int16)
    h.update(x.numpy().tobytes())
    return h.digest()


@dataclass
class LightOnOCRImage:
    """Preprocessed image for LightOnOCR-3-1B."""

    pixel_values: torch.Tensor          # [h*w, 3, P, P] on CPU
    grid: tuple[int, int, int]          # (1, h_patches, w_patches)
    digest: bytes
    source: str = ""

    def tokens(self, merge: int = 2) -> int:
        return image_tokens(self.grid, merge)


class LightOnOCRPreprocessor:
    """Matches upstream `PixtralImageProcessor` / `LightOnOcrProcessor`."""

    def __init__(self, snapshot: str | None = None, *, patch_size: int = 14, merge: int = 2,
                 longest_edge: int = 1540, dtype: torch.dtype | None = torch.float32,
                 backend: str = "torchvision"):
        self.patch_size = int(patch_size)
        self.merge = int(merge)
        self.longest_edge = int(longest_edge)
        self.dtype = dtype
        self.backend = backend
        self.proc = None
        self._size_override = None
        if snapshot is not None:
            from transformers import AutoImageProcessor

            try:
                self.proc = AutoImageProcessor.from_pretrained(snapshot, backend=backend)
            except TypeError:
                self.proc = AutoImageProcessor.from_pretrained(snapshot)
            sz = getattr(self.proc, "size", None) or {}
            if isinstance(sz, dict) and sz.get("longest_edge"):
                proc_edge = int(sz["longest_edge"])
                if longest_edge and longest_edge != proc_edge:
                    self._size_override = {"longest_edge": int(longest_edge)}
                else:
                    self.longest_edge = proc_edge

    def __call__(self, pil, source: str = "") -> LightOnOCRImage:
        rgb = pil.convert("RGB")
        if self.proc is not None:
            kw = {"size": self._size_override} if self._size_override is not None else {}
            out = self.proc(images=[rgb], return_tensors="pt", **kw)
            pv_chw = out["pixel_values"]
        else:
            from PIL import Image as PILImage

            w0, h0 = rgb.size
            nh, nw = pixtral_resize_size(h0, w0, self.longest_edge, self.patch_size)
            if (h0, w0) != (nh, nw):
                rgb = rgb.resize((nw, nh), resample=PILImage.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
            mean = np.asarray(PIXTRAL_MEAN, dtype=np.float32)
            std = np.asarray(PIXTRAL_STD, dtype=np.float32)
            arr = (arr - mean) / std
            pv_chw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

        if self.dtype is not None:
            pv_chw = pv_chw.to(self.dtype)
        patches, grid = pack_chw_to_patches(pv_chw, self.patch_size)
        return LightOnOCRImage(pixel_values=patches, grid=grid, digest=digest_of(patches, grid), source=source)


def pixtral_rope_cos_sin(h: int, w: int, head_dim: int, theta: float,
                         device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `PixtralRotaryEmbedding` 2D frequencies for an `h x w` patch grid: `[h*w, head_dim]`."""
    freqs = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    hi = torch.arange(int(h), dtype=torch.float32, device=device)
    wi = torch.arange(int(w), dtype=torch.float32, device=device)
    fh = torch.outer(hi, freqs[::2])          # [h, head_dim // 4]
    fw = torch.outer(wi, freqs[1::2])         # [w, head_dim // 4]
    grid_f = torch.cat(
        (fh[:, None, :].expand(h, w, -1), fw[None, :, :].expand(h, w, -1)),
        dim=-1,
    ).reshape(h * w, head_dim // 2)
    emb = torch.cat((grid_f, grid_f), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class LightOnOCRVisionTower:
    """24-layer Pixtral ViT + LightOnOCR 2x2 patch-merger MLP projector."""

    def __init__(self, cfg: LightOnOCRVisionConfig, tensors: dict[str, torch.Tensor], *,
                 device: str | torch.device = "cuda", out_dtype: torch.dtype = torch.bfloat16,
                 fp32: bool | None = None):
        self.cfg = cfg
        self.device = torch.device(device)
        self.out_dtype = out_dtype
        self.fp32 = (_S.get("LIGHTONOCR_VISION_FP32", "1") != "0") if fp32 is None else bool(fp32)
        self.work_dtype = torch.float32 if self.fp32 else out_dtype
        self.t = {k: v.to(device=self.device, dtype=self.work_dtype).contiguous() for k, v in tensors.items()}
        missing = [k for k in self._required() if k not in self.t]
        if missing:
            raise RuntimeError(f"LightOnOCR vision tower missing {len(missing)} tensors, e.g. {missing[:4]}")
        self.stats = {"images": 0, "patches": 0, "ms": 0.0, "fp32": self.fp32}
        self.side_images = True
        self.snapshot: str | None = None
        self.model_cfg: LightOnOCRConfig | None = None

    def _required(self) -> list[str]:
        out = [
            "enc.patch_conv.weight",
            "enc.ln_pre.weight",
            "proj.norm.weight",
            "proj.patch_merger.merging_layer.weight",
            "proj.linear_1.weight",
            "proj.linear_2.weight",
        ]
        for i in range(self.cfg.num_hidden_layers):
            p = f"enc.transformer.layers.{i}"
            out += [
                f"{p}.attention_norm.weight",
                f"{p}.attention.q_proj.weight",
                f"{p}.attention.k_proj.weight",
                f"{p}.attention.v_proj.weight",
                f"{p}.attention.o_proj.weight",
                f"{p}.ffn_norm.weight",
                f"{p}.feed_forward.gate_proj.weight",
                f"{p}.feed_forward.up_proj.weight",
                f"{p}.feed_forward.down_proj.weight",
            ]
        return out

    @classmethod
    def from_checkpoint(cls, snapshot: str, cfg: LightOnOCRConfig | None = None, *,
                        device: str | torch.device = "cuda", out_dtype: torch.dtype = torch.bfloat16,
                        fp32: bool | None = None) -> "LightOnOCRVisionTower":
        from safetensors import safe_open

        full_cfg = cfg or load_lightonocr_config(snapshot)
        if full_cfg.vision is None:
            raise RuntimeError(f"{snapshot}: missing vision_config")
        files = sorted(f for f in os.listdir(snapshot) if f.endswith(".safetensors"))
        tensors: dict[str, torch.Tensor] = {}
        for fname in files:
            with safe_open(os.path.join(snapshot, fname), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    mapped = None
                    for pre in VISION_ENC_PREFIXES:
                        if key.startswith(pre):
                            mapped = "enc." + key[len(pre):]
                            break
                    if mapped is None:
                        for pre in VISION_PROJ_PREFIXES:
                            if key.startswith(pre):
                                mapped = "proj." + key[len(pre):]
                                break
                    if mapped is not None:
                        tensors[mapped] = sf.get_tensor(key)
        tower = cls(full_cfg.vision, tensors, device=device, out_dtype=out_dtype, fp32=fp32)
        tower.snapshot = snapshot
        tower.model_cfg = full_cfg
        return tower

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.t.values())

    def activation_bytes(self, n_patches: int) -> int:
        """Conservative peak activation memory inside Pixtral ViT for `n_patches`."""
        c = self.cfg
        bpe = 4 if self.fp32 else 2
        per = bpe * (6 * c.hidden_size + 3 * c.intermediate_size) + 4 * c.num_channels * c.patch_size * c.patch_size
        return int(n_patches) * per

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        """Encode one image (`[h*w, 3, P, P]` or `[1, 3, H, W]`) -> `[(h//2)*(w//2), out_hidden_size]`."""
        t0 = time.perf_counter()
        c = self.cfg
        t_g, h, w = (int(g) for g in grid)
        if t_g != 1:
            raise ValueError(f"LightOnOCR expects temporal grid t=1, got {grid}")
        n = h * w
        if pixel_values.dim() == 4 and pixel_values.shape[0] == n and pixel_values.shape[1] == c.num_channels:
            chw = unpack_patches_to_chw(pixel_values, grid)
        elif pixel_values.dim() == 4 and pixel_values.shape[0] == 1 and pixel_values.shape[1] == c.num_channels:
            chw = pixel_values
        else:
            raise ValueError(f"unexpected pixel_values shape {tuple(pixel_values.shape)} for grid {grid}")

        with _Fp32VisionGuard(self.fp32, self.device.type == "cuda"):
            x_img = chw.to(device=self.device, dtype=self.work_dtype)
            # 1. Patch convolution -> [1, h*w, D]
            pe = F.conv2d(x_img, self.t["enc.patch_conv.weight"], stride=c.patch_size)
            pe = pe[..., :h, :w]
            x = pe.flatten(2).transpose(1, 2).contiguous()          # [1, S, D]
            x = _rms_norm(x, self.t["enc.ln_pre.weight"], 1e-5)

            # 2. 2D Pixtral RoPE
            cos, sin = pixtral_rope_cos_sin(h, w, c.head_dim, c.rope_theta, self.device, self.work_dtype)
            cos_u = cos.unsqueeze(0).unsqueeze(0)                   # [1, 1, S, head_dim]
            sin_u = sin.unsqueeze(0).unsqueeze(0)
            scale = c.head_dim ** -0.5

            # 3. 24 Pixtral transformer layers
            for i in range(c.num_hidden_layers):
                p = f"enc.transformer.layers.{i}"
                y = _rms_norm(x, self.t[f"{p}.attention_norm.weight"], 1e-5)
                q = F.linear(y, self.t[f"{p}.attention.q_proj.weight"])
                k = F.linear(y, self.t[f"{p}.attention.k_proj.weight"])
                v = F.linear(y, self.t[f"{p}.attention.v_proj.weight"])
                q = q.view(1, n, c.num_attention_heads, c.head_dim).transpose(1, 2)
                k = k.view(1, n, c.num_attention_heads, c.head_dim).transpose(1, 2)
                v = v.view(1, n, c.num_attention_heads, c.head_dim).transpose(1, 2)
                q = (q * cos_u) + (_rotate_half(q) * sin_u)
                k = (k * cos_u) + (_rotate_half(k) * sin_u)
                o = _sdpa_noncausal(q, k, v, scale)
                o = o.transpose(1, 2).reshape(1, n, c.hidden_size).contiguous()
                x = x + F.linear(o, self.t[f"{p}.attention.o_proj.weight"])

                y = _rms_norm(x, self.t[f"{p}.ffn_norm.weight"], 1e-5)
                g = F.silu(F.linear(y, self.t[f"{p}.feed_forward.gate_proj.weight"]))
                u = F.linear(y, self.t[f"{p}.feed_forward.up_proj.weight"])
                x = x + F.linear(g * u, self.t[f"{p}.feed_forward.down_proj.weight"])

            # 4. LightOnOCR multimodal projector: RMSNorm(text_eps) -> channel-first 2x2 unfold -> MLP(GELU)
            feat = _rms_norm(x.squeeze(0), self.t["proj.norm.weight"], c.projector_norm_eps)  # [S, D]
            m = c.spatial_merge_size
            grid_2d = feat.view(h, w, c.hidden_size).permute(2, 0, 1).unsqueeze(0).contiguous()
            merged = F.unfold(grid_2d, kernel_size=m, stride=m)                                # [1, D*m*m, (h//m)*(w//m)]
            merged = merged.view(c.hidden_size * m * m, -1).t().contiguous()
            merged = F.linear(merged, self.t["proj.patch_merger.merging_layer.weight"])
            out = F.linear(merged, self.t["proj.linear_1.weight"])
            out = F.gelu(out)
            out = F.linear(out, self.t["proj.linear_2.weight"])
            out = out.to(self.out_dtype).contiguous()

        self.stats["images"] += 1
        self.stats["patches"] += n
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out

    # --- server/app.py `_load_vision` & `_vision_context` hooks ---
    def preprocessor(self, max_pixels: int = 0) -> LightOnOCRPreprocessor:
        longest_edge = self.cfg.image_size
        if max_pixels and max_pixels > 0:
            longest_edge = min(longest_edge, int(math.isqrt(int(max_pixels))))
        return LightOnOCRPreprocessor(
            self.snapshot,
            patch_size=self.cfg.patch_size,
            merge=self.cfg.spatial_merge_size,
            longest_edge=longest_edge,
            dtype=torch.float32 if self.fp32 else self.out_dtype,
        )

    def warm(self) -> None:
        m = self.cfg.spatial_merge_size * 2
        self.encode(
            torch.zeros((m * m, self.cfg.num_channels, self.cfg.patch_size, self.cfg.patch_size),
                        dtype=self.work_dtype),
            (1, m, m),
        )

    def context(self, ids: list[int], images: list[LightOnOCRImage],
                cache: EmbedCache | None = None, on_encode=None):
        img_tok = self.model_cfg.image_token_id if self.model_cfg is not None else 151655
        full, spans = expand(list(ids), images, img_tok, self.cfg.spatial_merge_size)
        return full, MMContext(full, spans, images, self, self.model_cfg, cache=cache, on_encode=on_encode)


def expand(ids: list[int], images: list[LightOnOCRImage], image_token_id: int,
           merge: int = 2) -> tuple[list[int], list[Span]]:
    """Expand each `<|image_pad|>` placeholder into `(h // merge) * (w // merge)` tokens."""
    pads = [i for i, tok in enumerate(ids) if tok == image_token_id]
    if len(pads) != len(images):
        raise ValueError(f"the prompt has {len(pads)} image placeholders for {len(images)} images")
    out: list[int] = []
    spans: list[Span] = []
    prev = 0
    for j, (idx, img) in enumerate(zip(pads, images)):
        out.extend(ids[prev:idx])
        n = img.tokens(merge)
        spans.append(Span(len(out), n, j))
        out.extend([image_token_id] * n)
        prev = idx + 1
    out.extend(ids[prev:])
    return out, spans


class MMContext:
    """One request's images for LightOnOCR-3-1B (1D RoPE, `delta = 0`, content-addressed `key_ids`)."""

    def __init__(self, ids: list[int], spans: list[Span], images: list[LightOnOCRImage],
                 tower: LightOnOCRVisionTower, eng_cfg, *, cache: EmbedCache | None = None,
                 on_encode=None):
        self.n = len(ids)
        self.spans = spans
        self.images = images
        self.tower = tower
        self.merge = tower.cfg.spatial_merge_size
        self.delta = 0
        self.cache = cache
        self.on_encode = on_encode
        self._emb: dict[int, torch.Tensor] = {}
        self.encoded = 0
        self.key_ids = list(ids)
        for s in spans:
            kid = key_id(images[s.image].digest)
            self.key_ids[s.start:s.start + s.n] = [kid] * s.n

    @property
    def image_tokens(self) -> int:
        return sum(s.n for s in self.spans)

    def release(self) -> None:
        self._emb.clear()

    def embeds(self, j: int) -> torch.Tensor:
        x = self._emb.get(j)
        if x is not None:
            return x
        img = self.images[j]
        x = self.cache.get(img.digest) if self.cache is not None else None
        if x is None:
            if self.on_encode is not None:
                self.on_encode(j + 1, len(self.images))
            try:
                x = self.tower.encode(img.pixel_values, img.grid)
            finally:
                if self.on_encode is not None:
                    self.on_encode(None, None)
            self.encoded += 1
            if self.cache is not None:
                self.cache.put(img.digest, x)
        self._emb[j] = x
        return x

    def rows(self, eng, h: torch.Tensor, start: int, T: int):
        """Return `(h, positions, None)` for prompt rows `[start, start + T)`."""
        end = start + T
        if end > self.n:
            raise ValueError(f"forward past the prompt ({end} > {self.n}) with images attached")
        positions = torch.arange(start, end, dtype=torch.long, device=h.device)
        hit = [s for s in self.spans if s.start < end and s.start + s.n > start]
        if not hit:
            return h, positions, None
        h = h.clone()
        for s in hit:
            x = self.embeds(s.image)
            a, b = max(s.start, start), min(s.start + s.n, end)
            h[0, a - start:b - start] = x[a - s.start:b - s.start].to(h.dtype)
        return h, positions, None


def serve_hooks(path: str, cfg: LightOnOCRConfig, device: str):
    """Server `ctx.vision` hooks returning `(tower_of, config_of)` for `build.Family.vision`."""
    if getattr(cfg, "vision", None) is None:
        return None, lambda p: None

    def config_of(snap: str):
        return cfg.vision

    def tower_of(vcfg):
        return LightOnOCRVisionTower.from_checkpoint(cfg.path, cfg, device=str(device))

    return tower_of, config_of
