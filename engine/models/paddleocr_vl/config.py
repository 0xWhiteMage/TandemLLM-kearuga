"""PaddleOCR-VL-1.8 configuration reader and strict schema validator.

PaddleOCR-VL-1.8 pairs an 18-layer ERNIE-4.5-0.3B language backbone (GQA 16Q/2KV, head_dim=128,
dense SwiGLU H=1024/I=3072, no QK-norm, no bias, standard RMSNorm eps=1e-5, untied lm_head,
3D contiguous NeoX M-RoPE with section [16, 24, 24] at theta=500,000) with a 27-layer SigLIP/NaViT
vision encoder and 2x2 spatial-merging `mlp_AR` projector.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

FAMILY_TYPES = ("paddleocr_vl",)
ARCHITECTURES = ("PaddleOCRVLForConditionalGeneration",)

KNOWN = {
    "architectures",
    "model_type",
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "max_position_embeddings",
    "eos_token_id",
    "pad_token_id",
    "bos_token_id",
    "tie_word_embeddings",
    "use_3d_rope",
    "rope_is_neox_style",
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "vision_config",
}

IGNORED = {
    "dtype",
    "torch_dtype",
    "transformers_version",
    "auto_map",
    "use_cache",
    "use_flash_attention",
    "attention_probs_dropout_prob",
    "hidden_dropout_prob",
    "ignored_index",
    "compression_ratio",
    "max_sequence_length",
    "weight_share_add_bias",
    "quantization_config",
    "initializer_range",
    "bos_token_id",
}

FIXED = {
    "hidden_act": "silu",
    "use_bias": False,
    "sliding_window": None,
}


def is_paddleocr_vl(raw: dict) -> bool:
    """True when `raw` (checkpoint config.json) selects the `paddleocr_vl` family."""
    t = raw.get("text_config") or raw
    mt = str(raw.get("model_type", ""))
    tmt = str(t.get("model_type", ""))
    archs = [str(a) for a in (raw.get("architectures") or [])]
    return mt in FAMILY_TYPES or tmt in FAMILY_TYPES or any(a in ARCHITECTURES for a in archs)


@dataclass
class PaddleOCRVLConfig:
    path: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    eos_token_id: int
    pad_token_id: int | None = 0
    bos_token_id: int | None = 1
    tie_word_embeddings: bool = False
    use_3d_rope: bool = True
    rope_is_neox_style: bool = True
    mrope_section: list[int] = field(default_factory=lambda: [16, 24, 24])
    image_token_id: int = 100295
    video_token_id: int = 101307
    vision_start_token_id: int = 101305
    vision_end_token_id: int = 101306
    vision_config: dict | None = None
    eos_token_ids: list[int] = field(default_factory=list)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim)

    @property
    def layer_types(self) -> list[str]:
        return ["full_attention"] * int(self.num_hidden_layers)

    def kv_bytes_per_token(self, elem: int = 2) -> int:
        """Total KV cache bytes per token across all layers (BF16 default: 18,432 B/tok)."""
        return int(self.num_hidden_layers) * 2 * int(self.num_key_value_heads) * int(self.head_dim) * int(elem)


def config_from_dict(raw: dict, path: str = "", gen: dict | None = None) -> PaddleOCRVLConfig:
    t = raw.get("text_config") or raw
    eos = t.get("eos_token_id", raw.get("eos_token_id", (gen or {}).get("eos_token_id")))
    if isinstance(eos, list):
        eos_first = int(eos[0])
        raw_eos = [int(x) for x in eos]
    elif eos is not None:
        eos_first = int(eos)
        raw_eos = [eos_first]
    else:
        eos_first = 2
        raw_eos = [2]

    gen_eos: list[int] = []
    if gen and gen.get("eos_token_id") is not None:
        ge = gen["eos_token_id"]
        gen_eos = [int(x) for x in ge] if isinstance(ge, list) else [int(ge)]
    stop_ids = list(dict.fromkeys(gen_eos or raw_eos))

    num_heads = int(t["num_attention_heads"])
    num_kv = int(t.get("num_key_value_heads") or num_heads)
    head_dim = int(t.get("head_dim") or (int(t["hidden_size"]) // num_heads))
    rs = t.get("rope_scaling") or raw.get("rope_scaling") or {}
    raw_sec = rs.get("mrope_section")
    if raw_sec is not None:
        mrope_section = [int(x) for x in raw_sec]
    else:
        half = head_dim // 2
        a = half // 4
        b = (half - a) // 2
        mrope_section = [a, b, half - a - b]

    vc = raw.get("vision_config")
    cfg = PaddleOCRVLConfig(
        path=path,
        vocab_size=int(t["vocab_size"]),
        hidden_size=int(t["hidden_size"]),
        intermediate_size=int(t["intermediate_size"]),
        num_hidden_layers=int(t["num_hidden_layers"]),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        rms_norm_eps=float(t.get("rms_norm_eps", 1e-5)),
        rope_theta=float(t.get("rope_theta", 500000.0)),
        max_position_embeddings=int(t.get("max_position_embeddings", 131072)),
        eos_token_id=eos_first,
        pad_token_id=t.get("pad_token_id", raw.get("pad_token_id", 0)),
        bos_token_id=t.get("bos_token_id", raw.get("bos_token_id", 1)),
        tie_word_embeddings=bool(t.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
        use_3d_rope=bool(t.get("use_3d_rope", raw.get("use_3d_rope", True))),
        rope_is_neox_style=bool(t.get("rope_is_neox_style", raw.get("rope_is_neox_style", True))),
        mrope_section=mrope_section,
        image_token_id=int(raw.get("image_token_id", t.get("image_token_id", 100295))),
        video_token_id=int(raw.get("video_token_id", t.get("video_token_id", 101307))),
        vision_start_token_id=int(raw.get("vision_start_token_id", t.get("vision_start_token_id", 101305))),
        vision_end_token_id=int(raw.get("vision_end_token_id", t.get("vision_end_token_id", 101306))),
        vision_config=dict(vc) if isinstance(vc, dict) else None,
        eos_token_ids=stop_ids,
    )
    validate(cfg, t)
    return cfg


def validate(cfg: PaddleOCRVLConfig, t: dict) -> None:
    unknown = sorted(set(t) - KNOWN - IGNORED - set(FIXED))
    if unknown:
        raise ValueError(f"PaddleOCR-VL config field(s) this engine does not know: {', '.join(unknown)}")
    for k, want in FIXED.items():
        if k in t and t[k] != want:
            raise ValueError(f"PaddleOCR-VL config {k}={t[k]!r}: this engine implements {want!r} only")
    if cfg.num_attention_heads % cfg.num_key_value_heads != 0:
        raise ValueError(
            f"num_attention_heads {cfg.num_attention_heads} not divisible by num_key_value_heads {cfg.num_key_value_heads}"
        )
    if (cfg.num_attention_heads // cfg.num_key_value_heads) > 16:
        raise ValueError(
            f"GQA group ratio {cfg.num_attention_heads // cfg.num_key_value_heads} exceeds kernel limit 16"
        )
    if cfg.head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {cfg.head_dim}")
    if not cfg.rope_is_neox_style:
        raise ValueError("PaddleOCR-VL requires rope_is_neox_style=True (split-half NeoX rotary)")
    if len(cfg.mrope_section) != 3 or sum(cfg.mrope_section) != cfg.head_dim // 2:
        raise ValueError(
            f"mrope_section {cfg.mrope_section} must have 3 entries summing to head_dim//2={cfg.head_dim // 2}"
        )
    rs = t.get("rope_scaling")
    if isinstance(rs, dict):
        rt = rs.get("rope_type", rs.get("type", "default"))
        if rt not in ("default", "mrope", None):
            raise ValueError(f"unsupported rope_scaling type {rt!r}; only default/mrope is implemented")
    if cfg.num_hidden_layers < 1 or cfg.hidden_size < 1 or cfg.intermediate_size < 1:
        raise ValueError("num_hidden_layers, hidden_size, and intermediate_size must be positive")


def load_paddleocr_vl_config(path: str | None = None) -> PaddleOCRVLConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    if not is_paddleocr_vl(raw):
        raise ValueError(f"{snap}: not a PaddleOCR-VL config")
    gen = None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        with open(gp, encoding="utf-8") as f:
            gen = json.load(f)
    return config_from_dict(raw, snap, gen)
