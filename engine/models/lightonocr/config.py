"""LightOnOCR-3-1B configuration reader with strict schema validation.

Reads `lightonai/LightOnOCR-3-1B` (`LightOnOCRForConditionalGeneration` / `lighton_ocr`):
  - Language backbone: Qwen3-0.6B dense GQA (28 layers, H=1024, I=3072, 16Q/8KV, head_dim=128,
    per-head QK-norm, standard 1D NeoX RoPE with theta=1,000,000, max_pos=16,384, tied embeddings).
  - Vision tower: 24-layer Pixtral ViT (H=1024, I=4096 SwiGLU, 16 heads, head_dim=64, patch_size=14,
    image_size=1540, 2D Pixtral RoPE theta=10,000, RMSNorm eps=1e-5) + LightOnOCR 2x2 patch-merger
    MLP projector (RMSNorm eps=text.rms_norm_eps, channel-first F.unfold merge, linear_1, exact GELU,
    linear_2).
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

ARCHITECTURES = ("LightOnOCRForConditionalGeneration", "LightOnOcrForConditionalGeneration")
FAMILY_TYPES = ("lighton_ocr",)


def resolve_snapshot(path: str) -> str:
    """Accept a snapshot directory or a `snapshots` parent directory."""
    path = os.path.expanduser(path)
    if os.path.isfile(os.path.join(path, "config.json")):
        return path
    hits = sorted(glob.glob(os.path.join(path, "*", "config.json")))
    if not hits:
        raise FileNotFoundError(f"no config.json under {path}")
    return os.path.dirname(hits[0])


@dataclass(frozen=True)
class LightOnOCRVisionConfig:
    """Pixtral ViT + LightOnOCR 2x2 patch-merger projector configuration."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    patch_size: int
    image_size: int
    num_channels: int = 3
    hidden_act: str = "silu"
    rope_theta: float = 10000.0
    spatial_merge_size: int = 2
    projector_hidden_act: str = "gelu"
    multimodal_projector_bias: bool = False
    out_hidden_size: int = 1024
    projector_norm_eps: float = 1e-6
    image_token_id: int = 151655
    video_token_id: int | None = None
    vision_start_token_id: int | None = None
    vision_end_token_id: int | None = None

    @property
    def depth(self) -> int:
        return self.num_hidden_layers

    @property
    def in_channels(self) -> int:
        return self.num_channels

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def max_patches_per_side(self) -> int:
        return self.image_size // self.patch_size


@dataclass
class LightOnOCRConfig:
    """Validated LightOnOCR-3-1B text + vision configuration."""

    path: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool = True
    use_qk_norm: bool = True
    image_token_id: int = 151655
    eos_token_ids: list[int] = field(default_factory=list)
    bos_token_id: int | None = None
    vision: LightOnOCRVisionConfig | None = None

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    def kv_bytes_per_token(self, kv_fp8: bool = False) -> int:
        """Per-token KV cache bytes across all attention layers."""
        if kv_fp8:
            return self.num_hidden_layers * 2 * self.num_key_value_heads * (self.head_dim + 4)
        return self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 2


def _parse_eos(raw: dict, gen: dict) -> list[int]:
    val = gen.get("eos_token_id")
    if val is None:
        val = raw.get("eos_token_id")
    if val is None:
        val = (raw.get("text_config") or {}).get("eos_token_id")
    if val is None:
        return []
    if isinstance(val, list):
        return [int(x) for x in val if x is not None]
    return [int(val)]


def load_lightonocr_config(path: str) -> LightOnOCRConfig:
    """Load and strictly validate a LightOnOCR-3-1B checkpoint configuration."""
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as fh:
        raw = json.load(fh)

    archs = [str(a) for a in (raw.get("architectures") or [])]
    mtype = str(raw.get("model_type", ""))
    if not (any(a in ARCHITECTURES for a in archs) or mtype in FAMILY_TYPES):
        raise ValueError(f"{snap}: not a LightOnOCR checkpoint (architectures={archs}, model_type={mtype!r})")

    t = raw.get("text_config") or {}
    if not isinstance(t, dict) or not t:
        raise ValueError(f"{snap}: missing text_config")

    text_type = str(t.get("model_type", ""))
    if text_type != "qwen3":
        raise ValueError(f"{snap}: unsupported LightOnOCR text_config.model_type={text_type!r} (expected 'qwen3')")
    if str(t.get("hidden_act", "silu")) != "silu":
        raise ValueError(f"{snap}: unsupported text hidden_act={t.get('hidden_act')!r}")
    if bool(t.get("attention_bias", False)):
        raise ValueError(f"{snap}: text attention_bias=True is not supported")
    if not bool(t.get("use_qk_norm", True)):
        raise ValueError(f"{snap}: LightOnOCR Qwen3 backbone requires use_qk_norm=True")
    if bool(t.get("use_sliding_window", False)) or t.get("sliding_window") is not None:
        raise ValueError(f"{snap}: sliding_window is not supported")

    n_layers = int(t["num_hidden_layers"])
    layer_types = t.get("layer_types")
    if layer_types is not None:
        if len(layer_types) != n_layers or any(lt != "full_attention" for lt in layer_types):
            raise ValueError(f"{snap}: expected {n_layers} full_attention layers")

    rp = t.get("rope_parameters") or {}
    rope_type = str(rp.get("rope_type", "default"))
    if rope_type != "default":
        raise ValueError(f"{snap}: unsupported text rope_type={rope_type!r}")
    rope_theta = float(rp.get("rope_theta", t.get("rope_theta", 1_000_000.0)))

    gen = {}
    gen_path = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gen_path):
        with open(gen_path, encoding="utf-8") as fh:
            gen = json.load(fh)

    hidden_size = int(t["hidden_size"])
    rms_norm_eps = float(t.get("rms_norm_eps", 1e-6))

    v = raw.get("vision_config")
    vision = None
    if isinstance(v, dict) and v:
        vtype = str(v.get("model_type", "pixtral"))
        if vtype != "pixtral":
            raise ValueError(f"{snap}: unsupported vision_config.model_type={vtype!r} (expected 'pixtral')")
        if str(v.get("hidden_act", "silu")) != "silu":
            raise ValueError(f"{snap}: unsupported vision hidden_act={v.get('hidden_act')!r}")
        if str(raw.get("projector_hidden_act", "gelu")) != "gelu":
            raise ValueError(f"{snap}: unsupported projector_hidden_act={raw.get('projector_hidden_act')!r}")
        if bool(raw.get("multimodal_projector_bias", False)):
            raise ValueError(f"{snap}: multimodal_projector_bias=True is not supported")
        vrp = v.get("rope_parameters") or {}
        if str(vrp.get("rope_type", "default")) != "default":
            raise ValueError(f"{snap}: unsupported vision rope_type={vrp.get('rope_type')!r}")
        v_hidden = int(v["hidden_size"])
        v_heads = int(v["num_attention_heads"])
        v_head_dim = int(v.get("head_dim") or (v_hidden // v_heads))
        vision = LightOnOCRVisionConfig(
            hidden_size=v_hidden,
            intermediate_size=int(v["intermediate_size"]),
            num_hidden_layers=int(v["num_hidden_layers"]),
            num_attention_heads=v_heads,
            head_dim=v_head_dim,
            patch_size=int(v.get("patch_size", 14)),
            image_size=int(v.get("image_size", 1540)),
            num_channels=int(v.get("num_channels", 3)),
            hidden_act=str(v.get("hidden_act", "silu")),
            rope_theta=float(vrp.get("rope_theta", v.get("rope_theta", 10000.0))),
            spatial_merge_size=int(raw.get("spatial_merge_size", 2)),
            projector_hidden_act=str(raw.get("projector_hidden_act", "gelu")),
            multimodal_projector_bias=bool(raw.get("multimodal_projector_bias", False)),
            out_hidden_size=hidden_size,
            projector_norm_eps=rms_norm_eps,
            image_token_id=int(raw.get("image_token_id", 151655)),
        )

    bos = gen.get("bos_token_id")
    if bos is None:
        bos = t.get("bos_token_id", raw.get("bos_token_id"))

    return LightOnOCRConfig(
        path=snap,
        hidden_size=hidden_size,
        intermediate_size=int(t["intermediate_size"]),
        num_hidden_layers=n_layers,
        num_attention_heads=int(t["num_attention_heads"]),
        num_key_value_heads=int(t["num_key_value_heads"]),
        head_dim=int(t.get("head_dim") or (hidden_size // int(t["num_attention_heads"]))),
        vocab_size=int(t["vocab_size"]),
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=int(t.get("max_position_embeddings", 16384)),
        tie_word_embeddings=bool(t.get("tie_word_embeddings", raw.get("tie_word_embeddings", True))),
        use_qk_norm=bool(t.get("use_qk_norm", True)),
        image_token_id=int(raw.get("image_token_id", 151655)),
        eos_token_ids=_parse_eos(raw, gen),
        bos_token_id=None if bos is None else int(bos),
        vision=vision,
    )
