"""NemoChonk 30-layer Pixtral Vision Tower + 2x2 patch-merger + GELU-tanh adapter and multimodal hooks.

Matches upstream Mistral 5 Pixtral vision encoder (`params.json::vision_encoder`):
  - Preprocessor: exact `mistral_common` `ImageEncoder` (or CLIP mean/std bicubic resize fallback),
    producing `[h*w, 3, 14, 14]` packed patches (`shape[0] == n_patches` for server admission) and
    `grid = (1, h, w)`.
  - Vision encoder (`vision_encoder.*`):
      * `patch_conv`: Conv2d(3, 2048, kernel=14, stride=14, bias=False)
      * `ln_pre`: RMSNorm (`eps=1e-5`)
      * 2D Pixtral RoPE (`theta=10000.0`, even freqs for height, odd freqs for width)
      * 30 SwiGLU ViT layers (`hidden=2048, intermediate=6144, heads=16, head_dim=128`):
        `wq/wk/wv/wo` bidirectional attention + `w1` (gate), `w3` (up), `w2` (down)
      * Runs in strict IEEE FP32 with TF32 disabled (`NEMOCHONK_VISION_FP32=1`, default) and uses
        memory-bounded blocked attention so `1540x1540` (`12,100` patches) never OOMs on unified RAM.
  - Multimodal projector:
      * `pre_mm_projector_norm`: RMSNorm (`eps=text.rms_norm_eps=1e-5`)
      * `patch_merger`: channel-first `F.unfold(kernel_size=2, stride=2)` + `merging_layer` (`8192 -> 2048`)
      * `vision_language_adapter`: `w_in` (`2048 -> 3072`) -> `F.gelu(..., approximate="tanh")` -> `w_out` (`3072 -> 3072`)
  - Exact Mistral v15 prompt expansion:
      Each `[IMG]` (id 10) placeholder expands to
      `([IMG] * ncols + [IMG_BREAK]) * (nrows - 1) + [IMG] * ncols + [IMG_END]`
      with one `Span(start, ncols, image=j, offset=r * ncols)` per patch row, leaving `[IMG_BREAK]`
      and `[IMG_END]` as real text token rows.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from engine.models.nemochonk.config import NemoChonkConfig, load_nemochonk_config
from engine.models.nemochonk.names import _resolve_weight_map
from engine.settings import SETTINGS as _S
from engine.vision import EmbedCache, Span, key_id

PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class NemoChonkVisionConfig:
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    head_dim: int = 128
    num_channels: int = 3
    patch_size: int = 14
    spatial_merge_size: int = 2
    image_size: int = 1540
    rope_theta: float = 10000.0
    add_pre_mm_projector_layer_norm: bool = True
    projector_gelu_tanh_approximate: bool = True
    projector_norm_eps: float = 1e-5
    out_hidden_size: int = 3072

    @property
    def depth(self) -> int:
        return self.num_hidden_layers

    @classmethod
    def from_model_config(cls, cfg: NemoChonkConfig) -> "NemoChonkVisionConfig | None":
        v = cfg.vision_encoder
        if not v:
            return None
        hs = int(v.get("hidden_size", 2048))
        nh = int(v.get("num_attention_heads", 16))
        return cls(
            image_token_id=int(v.get("image_token_id", 10)),
            image_break_token_id=int(v.get("image_break_token_id", 12)),
            image_end_token_id=int(v.get("image_end_token_id", 13)),
            hidden_size=hs,
            intermediate_size=int(v.get("intermediate_size", 6144)),
            num_hidden_layers=int(v.get("num_hidden_layers", 30)),
            num_attention_heads=nh,
            head_dim=int(v.get("head_dim", hs // nh)),
            num_channels=int(v.get("num_channels", 3)),
            patch_size=int(v.get("patch_size", 14)),
            spatial_merge_size=int(v.get("spatial_merge_size", 2)),
            image_size=int(v.get("max_image_size", v.get("image_size", 1540))),
            rope_theta=float(v.get("rope_theta", 10000.0)),
            add_pre_mm_projector_layer_norm=bool(v.get("add_pre_mm_projector_layer_norm", True)),
            projector_gelu_tanh_approximate=bool(v.get("projector_gelu_tanh_approximate", True)),
            projector_norm_eps=float(cfg.rms_norm_eps),
            out_hidden_size=int(cfg.hidden_size),
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(var + eps)).to(dt)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _blocked_sdpa_noncausal(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, q_block: int = 512
) -> torch.Tensor:
    """Memory-bounded exact bidirectional attention (`[1, H, S, D]`): uses fused SDPA when available,
    falling back to `q_block`-tiled math so `1540x1540` (`S=12,100`) uses ~12 MiB instead of 8.73 GiB."""
    S = q.shape[2]
    if q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if q.dtype == torch.float32:
            # Try memory-efficient fused FP32 backend first; fall back to tiled exact math if unsupported
            try:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
            except RuntimeError:
                pass
        else:
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
            except RuntimeError:
                pass

    if S <= q_block:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)

    out = torch.empty_like(q)
    kt = k.transpose(-2, -1)
    for qs in range(0, S, q_block):
        qe = min(S, qs + q_block)
        scores = torch.matmul(q[:, :, qs:qe, :], kt) * scale
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        out[:, :, qs:qe, :] = torch.matmul(probs, v)
    return out


class _Fp32VisionGuard:
    """Run CUDA vision convolutions/matmuls in strict IEEE FP32 (TF32 disabled)."""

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
                        patch_size: int = 14, merge: int = 2) -> tuple[int, int]:
    """Resize keeping aspect ratio within `longest_edge` and rounding up to `patch_size * merge`."""
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image size {height}x{width}")
    ratio = max(height / longest_edge, width / longest_edge)
    if ratio > 1.0:
        height = int(math.floor(height / ratio))
        width = int(math.floor(width / ratio))
    step = patch_size * merge
    nh = max(1, (height + step - 1) // step) * step
    nw = max(1, (width + step - 1) // step) * step
    return nh, nw


def pack_chw_to_patches(chw: torch.Tensor, patch_size: int) -> tuple[torch.Tensor, tuple[int, int, int]]:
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
    t, h, w = (int(x) for x in grid)
    assert t == 1, grid
    _, c, p, q = patches.shape
    return patches.view(h, w, c, p, q).permute(2, 0, 3, 1, 4).reshape(1, c, h * p, w * q).contiguous()


def digest_of(pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(tuple(int(g) for g in grid)).encode())
    h.update(str(pixel_values.dtype).encode())
    x = pixel_values.detach().to("cpu").contiguous()
    if x.dtype == torch.bfloat16:
        x = x.view(torch.int16)
    h.update(x.numpy().tobytes())
    return h.digest()


def pixtral_rope_cos_sin(h: int, w: int, head_dim: int, theta: float,
                         device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Native Mistral Pixtral 2D complex RoPE frequencies (`[h*w, head_dim//2]` for interleaved `(re, im)` pairs)."""
    freqs = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    hi = torch.arange(int(h), dtype=torch.float32, device=device)
    wi = torch.arange(int(w), dtype=torch.float32, device=device)
    fh = torch.outer(hi, freqs[::2])
    fw = torch.outer(wi, freqs[1::2])
    grid_f = torch.cat(
        (fh[:, None, :].expand(h, w, -1), fw[None, :, :].expand(h, w, -1)),
        dim=-1,
    ).reshape(h * w, head_dim // 2)
    return grid_f.cos().to(dtype), grid_f.sin().to(dtype)


def _apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply native Mistral complex-pair 2D RoPE on `[..., D]` with `cos, sin [..., D//2]`."""
    xr = x[..., 0::2]
    xi = x[..., 1::2]
    return torch.stack((xr * cos - xi * sin, xr * sin + xi * cos), dim=-1).flatten(-2)


@dataclass
class NemoChonkImage:
    pixel_values: torch.Tensor          # [h*w, 3, 14, 14] on CPU
    grid: tuple[int, int, int]          # (1, h_patches, w_patches)
    digest: bytes
    source: str = ""

    def tokens(self, merge: int = 2) -> int:
        _, h, w = self.grid
        return (int(h) // int(merge)) * (int(w) // int(merge))


class NemoChonkPreprocessor:
    """Uses `mistral_common`'s exact `ImageEncoder` when `tekken.json` is present, with PIL Pixtral fallback."""

    def __init__(self, snapshot: str | None = None, *, patch_size: int = 14, merge: int = 2,
                 longest_edge: int = 1540, dtype: torch.dtype | None = torch.float32):
        self.patch_size = int(patch_size)
        self.merge = int(merge)
        self.longest_edge = int(longest_edge)
        self.dtype = dtype
        self._mc_enc = None
        if snapshot is not None:
            tek = os.path.join(snapshot, "tekken.json")
            if os.path.isfile(tek):
                try:
                    from PIL import Image as PILImage
                    from mistral_common.protocol.instruct.chunk import ImageChunk
                    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

                    mtok = MistralTokenizer.from_file(tek)
                    enc = getattr(mtok.instruct_tokenizer, "image_encoder", None)
                    if enc is not None and int(enc.image_config.max_image_size) == self.longest_edge:
                        # Probe mistral_common's ImageEncoder now: without a working OpenCV (cv2)
                        # install, from_file succeeds and the first request image fails with
                        # NameError/ImportError inside transform_image.
                        probe_side = max(1, self.patch_size * self.merge)
                        enc(ImageChunk(image=PILImage.new("RGB", (probe_side, probe_side), (0, 0, 0))))
                        self._mc_enc = enc
                except Exception as exc:
                    print(
                        f"[nemochonk-vision] mistral_common ImageEncoder unavailable "
                        f"({type(exc).__name__}: {exc}); falling back to PIL Pixtral preprocessor "
                        "(install opencv-python-headless for exact mistral_common parity)",
                        flush=True,
                    )
                    self._mc_enc = None
        self.proc = self._mc_enc
        self.backend = "mistral_common" if self._mc_enc is not None else "pil"

    def __call__(self, pil, source: str = "") -> NemoChonkImage:
        rgb = pil.convert("RGB")
        pv_chw = None
        enc = self._mc_enc
        if enc is not None:
            try:
                from mistral_common.protocol.instruct.chunk import ImageChunk

                res = enc(ImageChunk(image=rgb))
                arr = np.ascontiguousarray(res.image, dtype=np.float32)  # [3, H, W]
                pv_chw = torch.from_numpy(arr).unsqueeze(0)
            except (ImportError, NameError, OSError) as exc:
                print(
                    f"[nemochonk-vision] mistral_common ImageEncoder failed "
                    f"({type(exc).__name__}: {exc}); switching to PIL Pixtral preprocessor "
                    "(install opencv-python-headless for exact mistral_common parity)",
                    flush=True,
                )
                self._mc_enc = None
                self.proc = None
                self.backend = "pil"
        if pv_chw is None:
            from PIL import Image as PILImage

            w0, h0 = rgb.size
            nh, nw = pixtral_resize_size(h0, w0, self.longest_edge, self.patch_size, self.merge)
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
        return NemoChonkImage(pixel_values=patches, grid=grid, digest=digest_of(patches, grid), source=source)


def expand(
    ids: list[int],
    images: list[NemoChonkImage],
    image_token_id: int = 10,
    image_break_id: int = 12,
    image_end_id: int = 13,
    merge: int = 2,
) -> tuple[list[int], list[Span]]:
    """Expand each `[IMG]` placeholder into Mistral v15 Pixtral row grid with `[IMG_BREAK]` and `[IMG_END]`.

    Returns `(expanded_ids, spans)` where each merged patch row `r` of image `j` gets its own
    `Span(start, ncols, image=j, offset=r * ncols)` so `[IMG_BREAK]` and `[IMG_END]` stay text tokens.
    """
    pads = [i for i, tok in enumerate(ids) if tok == image_token_id]
    if len(pads) != len(images):
        raise ValueError(f"the prompt has {len(pads)} image placeholders for {len(images)} images")
    out: list[int] = []
    spans: list[Span] = []
    prev = 0
    for j, (idx, img) in enumerate(zip(pads, images)):
        out.extend(ids[prev:idx])
        _, h, w = img.grid
        nrows, ncols = int(h) // int(merge), int(w) // int(merge)
        for r in range(nrows):
            spans.append(Span(len(out), ncols, j, offset=r * ncols))
            out.extend([image_token_id] * ncols)
            out.append(image_end_id if r == nrows - 1 else image_break_id)
        prev = idx + 1
    out.extend(ids[prev:])
    return out, spans


class MMContext:
    """One request's images for NemoChonk (NoPE/1D positions, content-addressed `key_ids`)."""

    def __init__(
        self,
        ids: list[int],
        spans: list[Span],
        images: list[NemoChonkImage],
        tower: "NemoChonkVisionTower",
        eng_cfg,
        *,
        cache: EmbedCache | None = None,
        on_encode=None,
    ):
        self.n = len(ids)
        self.spans = spans
        self.images = images
        self.tower = tower
        self.merge = tower.cfg.spatial_merge_size
        self.delta = 0
        self.axes = ()
        self.pos3 = torch.arange(self.n, dtype=torch.long).view(1, -1).expand(3, -1).contiguous()
        self.cache = cache
        self.on_encode = on_encode
        self._emb: dict[int, torch.Tensor] = {}
        self.encoded = 0
        self.key_ids = list(ids)
        for s in spans:
            kid = key_id(images[s.image].digest)
            self.key_ids[s.start : s.start + s.n] = [kid] * s.n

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


class NemoChonkVisionTower:
    """30-layer Pixtral ViT + 2x2 patch-merger + GELU-tanh vision-language adapter."""

    def __init__(
        self,
        cfg: NemoChonkVisionConfig,
        tensors: dict[str, torch.Tensor],
        *,
        device: str | torch.device = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
        fp32: bool | None = None,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.out_dtype = out_dtype
        self.fp32 = (_S.get("NEMOCHONK_VISION_FP32", "1") != "0") if fp32 is None else bool(fp32)
        self.work_dtype = torch.float32 if self.fp32 else out_dtype
        self.dtype = self.work_dtype
        self.t = {k: v.to(device=self.device, dtype=self.work_dtype).contiguous() for k, v in tensors.items()}
        missing = [k for k in self._required() if k not in self.t]
        if missing:
            raise RuntimeError(f"NemoChonk vision tower missing {len(missing)} tensors, e.g. {missing[:4]}")
        self.stats = {"images": 0, "patches": 0, "ms": 0.0, "fp32": self.fp32}
        self.side_images = True
        self._lock = threading.Lock()
        self.snapshot: str | None = None
        self.model_cfg: NemoChonkConfig | None = None

    def _required(self) -> list[str]:
        out = [
            "vision_encoder.patch_conv.weight",
            "vision_encoder.ln_pre.weight",
            "patch_merger.merging_layer.weight",
            "vision_language_adapter.w_in.weight",
            "vision_language_adapter.w_out.weight",
        ]
        if self.cfg.add_pre_mm_projector_layer_norm:
            out.append("pre_mm_projector_norm.weight")
        for i in range(self.cfg.num_hidden_layers):
            p = f"vision_encoder.transformer.layers.{i}"
            out += [
                f"{p}.attention_norm.weight",
                f"{p}.attention.wq.weight",
                f"{p}.attention.wk.weight",
                f"{p}.attention.wv.weight",
                f"{p}.attention.wo.weight",
                f"{p}.ffn_norm.weight",
                f"{p}.feed_forward.w1.weight",
                f"{p}.feed_forward.w2.weight",
                f"{p}.feed_forward.w3.weight",
            ]
        return out

    @classmethod
    def from_checkpoint(
        cls,
        snapshot: str,
        cfg: NemoChonkConfig | None = None,
        *,
        device: str | torch.device = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
        fp32: bool | None = None,
    ) -> "NemoChonkVisionTower":
        from safetensors import safe_open

        full_cfg = cfg or load_nemochonk_config(snapshot)
        vcfg = NemoChonkVisionConfig.from_model_config(full_cfg)
        if vcfg is None:
            raise RuntimeError(f"{snapshot}: missing vision_encoder config")

        wm, shards = _resolve_weight_map(snapshot)
        by_shard: dict[str, list[str]] = {s: [] for s in shards}
        vis_prefixes = (
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
            "mm_embeddings.vision_encoder.",
            "mm_embeddings.patch_merger.",
            "mm_embeddings.pre_mm_projector_norm.",
            "mm_embeddings.vision_language_projection.",
        )
        for k, sh in wm.items():
            if k.startswith(vis_prefixes):
                by_shard[sh].append(k)

        tensors: dict[str, torch.Tensor] = {}
        for sh in shards:
            keys = by_shard[sh]
            if not keys:
                continue
            with safe_open(os.path.join(snapshot, sh), framework="pt", device="cpu") as sf:
                for k in keys:
                    norm_k = k.removeprefix("mm_embeddings.")
                    norm_k = norm_k.replace("vision_language_projection.0.", "vision_language_adapter.w_in.")
                    norm_k = norm_k.replace("vision_language_projection.2.", "vision_language_adapter.w_out.")
                    tensors[norm_k] = sf.get_tensor(k)

        tower = cls(vcfg, tensors, device=device, out_dtype=out_dtype, fp32=fp32)
        tower.snapshot = snapshot
        tower.model_cfg = full_cfg
        return tower

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.t.values())

    def activation_bytes(self, n_patches: int) -> int:
        c = self.cfg
        bpe = 4 if self.fp32 else 2
        per = bpe * (6 * c.hidden_size + 3 * c.intermediate_size) + 4 * c.num_channels * c.patch_size * c.patch_size
        return int(n_patches) * per

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        """Encode one image (`[h*w, 3, 14, 14]` or `[1, 3, H, W]`) -> `[(h//2)*(w//2), 3072]` bf16."""
        t0 = time.perf_counter()
        c = self.cfg
        t_g, h, w = (int(g) for g in grid)
        if t_g != 1:
            raise ValueError(f"NemoChonk Pixtral expects temporal grid t=1, got {grid}")
        n = h * w
        if pixel_values.dim() == 4 and pixel_values.shape[0] == n and pixel_values.shape[1] == c.num_channels:
            chw = unpack_patches_to_chw(pixel_values, grid)
        elif pixel_values.dim() == 4 and pixel_values.shape[0] == 1 and pixel_values.shape[1] == c.num_channels:
            chw = pixel_values
        else:
            raise ValueError(f"unexpected pixel_values shape {tuple(pixel_values.shape)} for grid {grid}")

        with self._lock, _Fp32VisionGuard(self.fp32, self.device.type == "cuda"):
            x_img = chw.to(device=self.device, dtype=self.work_dtype)
            # 1. Patch convolution -> [1, h*w, 2048]
            pe = F.conv2d(x_img, self.t["vision_encoder.patch_conv.weight"], stride=c.patch_size)
            pe = pe[..., :h, :w]
            x = pe.flatten(2).transpose(1, 2).contiguous()
            x = _rms_norm(x, self.t["vision_encoder.ln_pre.weight"], 1e-5)

            # 2. 2D Pixtral RoPE
            cos, sin = pixtral_rope_cos_sin(h, w, c.head_dim, c.rope_theta, self.device, self.work_dtype)
            cos_u = cos.unsqueeze(0).unsqueeze(0)
            sin_u = sin.unsqueeze(0).unsqueeze(0)
            scale = c.head_dim ** -0.5

            # 3. 30 Pixtral SwiGLU transformer layers
            for i in range(c.num_hidden_layers):
                p = f"vision_encoder.transformer.layers.{i}"
                y = _rms_norm(x, self.t[f"{p}.attention_norm.weight"], 1e-5)
                q = F.linear(y, self.t[f"{p}.attention.wq.weight"])
                k = F.linear(y, self.t[f"{p}.attention.wk.weight"])
                v = F.linear(y, self.t[f"{p}.attention.wv.weight"])
                q = q.view(1, n, c.num_attention_heads, c.head_dim).transpose(1, 2)
                k = k.view(1, n, c.num_attention_heads, c.head_dim).transpose(1, 2)
                v = v.view(1, n, c.num_attention_heads, c.head_dim).transpose(1, 2)
                q = _apply_interleaved_rope(q, cos_u, sin_u)
                k = _apply_interleaved_rope(k, cos_u, sin_u)
                o = _blocked_sdpa_noncausal(q, k, v, scale)
                o = o.transpose(1, 2).reshape(1, n, c.hidden_size).contiguous()
                x = x + F.linear(o, self.t[f"{p}.attention.wo.weight"])

                y = _rms_norm(x, self.t[f"{p}.ffn_norm.weight"], 1e-5)
                g = F.silu(F.linear(y, self.t[f"{p}.feed_forward.w1.weight"]))
                u = F.linear(y, self.t[f"{p}.feed_forward.w3.weight"])
                x = x + F.linear(g * u, self.t[f"{p}.feed_forward.w2.weight"])

            # 4. Pre-projector RMSNorm -> channel-first 2x2 patch merger -> GELU-tanh VL adapter
            feat = x.squeeze(0)
            if c.add_pre_mm_projector_layer_norm:
                feat = _rms_norm(feat, self.t["pre_mm_projector_norm.weight"], c.projector_norm_eps)
            m = c.spatial_merge_size
            grid_2d = feat.view(h, w, c.hidden_size).permute(2, 0, 1).unsqueeze(0).contiguous()
            merged = F.unfold(grid_2d, kernel_size=m, stride=m)
            merged = merged.view(c.hidden_size * m * m, -1).t().contiguous()
            merged = F.linear(merged, self.t["patch_merger.merging_layer.weight"])
            out = F.linear(merged, self.t["vision_language_adapter.w_in.weight"])
            out = F.gelu(out, approximate="tanh" if c.projector_gelu_tanh_approximate else "none")
            out = F.linear(out, self.t["vision_language_adapter.w_out.weight"])
            out = out.to(self.out_dtype).contiguous()

        self.stats["images"] += 1
        self.stats["patches"] += n
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out

    def preprocessor(self, max_pixels: int = 0) -> NemoChonkPreprocessor:
        longest_edge = self.cfg.image_size
        if max_pixels and max_pixels > 0:
            longest_edge = min(longest_edge, int(math.isqrt(int(max_pixels))))
        return NemoChonkPreprocessor(
            self.snapshot,
            patch_size=self.cfg.patch_size,
            merge=self.cfg.spatial_merge_size,
            longest_edge=longest_edge,
            dtype=torch.float32 if self.fp32 else self.out_dtype,
        )

    def warm(self) -> None:
        m = self.cfg.spatial_merge_size * 2
        self.encode(
            torch.zeros((m * m, self.cfg.num_channels, self.cfg.patch_size, self.cfg.patch_size), dtype=self.work_dtype),
            (1, m, m),
        )

    def context(self, ids: list[int], images: list[NemoChonkImage],
                cache: EmbedCache | None = None, on_encode=None):
        c = self.cfg
        full, spans = expand(
            list(ids),
            images,
            image_token_id=c.image_token_id,
            image_break_id=c.image_break_token_id,
            image_end_id=c.image_end_token_id,
            merge=c.spatial_merge_size,
        )
        return full, MMContext(full, spans, images, self, self.model_cfg, cache=cache, on_encode=on_encode)


def serve_hooks(path: str, cfg: NemoChonkConfig, device: str):
    """Server `ctx.vision` hooks returning `(tower_of, config_of)` for `build.Family.vision`."""
    vcfg = NemoChonkVisionConfig.from_model_config(cfg)
    if vcfg is None:
        return None, lambda p: None

    def config_of(snap: str):
        return vcfg

    def tower_of(vc):
        return NemoChonkVisionTower.from_checkpoint(path, cfg, device=str(device))

    return tower_of, config_of
