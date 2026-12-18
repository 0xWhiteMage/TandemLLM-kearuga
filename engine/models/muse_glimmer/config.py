"""Muse Glimmer 1.5 (`muse_glimmer`) target, vision, and DFlash-2 assistant configuration parsers."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

FAMILY_TYPES = ("muse_glimmer", "muse_glimmer_text")
ARCHITECTURES = ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM")

# Verified special token IDs in Muse Glimmer 1.5 tokenizer_config.json
DEFAULT_BOS_ID = 200000
DEFAULT_EOS_TEXT_ID = 200001
DEFAULT_EOM_ID = 200007
DEFAULT_EOT_ID = 200008
DEFAULT_START_ID = 200022
DEFAULT_MESSAGE_ID = 200023
DEFAULT_PATCH_ID = 200092
DEFAULT_VIDEO_ID = 200093
DEFAULT_MASK_ID = 201818


@dataclass(frozen=True)
class MuseVisionConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 50
    num_attention_heads: int = 16
    head_dim: int = 96
    patch_size: int = 14
    patch_temporal: int = 2
    merge_size: int = 2
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    rope_theta: float = 10000.0
    layer_types: tuple[str, ...] = ()
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"
    out_hidden_size: int = 6656
    image_token_id: int = DEFAULT_PATCH_ID
    video_token_id: int = DEFAULT_VIDEO_ID
    use_ij_pos_encoding: bool = True
    max_image_tokens: int = 4096
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    rescale_factor: float = 1.0 / 255.0
    resample: int = 1  # PIL.Image.Resampling.LANCZOS

    @property
    def depth(self) -> int:
        return self.num_hidden_layers

    @property
    def spatial_merge_size(self) -> int:
        return self.merge_size

    @property
    def window_size(self) -> int:
        return self.pos_emb_height * self.patch_size

    @property
    def patch_dim(self) -> int:
        return self.patch_temporal * 3 * self.patch_size * self.patch_size


@dataclass(frozen=True)
class MuseAssistantConfig:
    path: str = ""
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    sliding_window: int = 2048
    block_size: int = 16
    mask_token_id: int = DEFAULT_MASK_ID
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    is_causal: bool = False
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    quantization_config: dict | None = None


@dataclass
class MuseGlimmerConfig:
    path: str
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    sliding_window: int
    layer_types: tuple[str, ...]
    layer_rope_theta: tuple[float, ...]
    qk_scale_factor: float
    rms_norm_eps: float
    post_norm_eps: float
    output_multiplier: float
    final_logit_softcapping: float
    tie_word_embeddings: bool
    eos_token_id: int
    eos_token_ids: list[int] = field(default_factory=list)
    bos_token_id: int | None = DEFAULT_BOS_ID
    pad_token_id: int | None = None
    image_token_id: int = DEFAULT_PATCH_ID
    video_token_id: int = DEFAULT_VIDEO_ID
    eom_token_id: int = DEFAULT_EOM_ID
    eot_token_id: int = DEFAULT_EOT_ID
    start_token_id: int = DEFAULT_START_ID
    message_token_id: int = DEFAULT_MESSAGE_ID
    vision: MuseVisionConfig | None = None
    quantization_config: dict | None = None

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "sliding_attention"

    def is_full(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"

    def rope_theta_of(self, layer_idx: int) -> float:
        return float(self.layer_rope_theta[layer_idx])

    @property
    def sliding_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_sliding(i))

    @property
    def full_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_full(i))


def _parse_vision_config(raw: dict, out_hidden_size: int, proc_raw: dict | None = None) -> MuseVisionConfig | None:
    vc = raw.get("vision_config")
    if not isinstance(vc, dict):
        return None
    hidden_act = str(vc.get("hidden_act", "gelu"))
    if hidden_act != "gelu":
        raise ValueError(f"unsupported vision hidden_act {hidden_act!r} (expected 'gelu')")
    hs = int(vc["hidden_size"])
    nh = int(vc["num_attention_heads"])
    if hs % nh != 0:
        raise ValueError(f"vision hidden_size {hs} not divisible by num_attention_heads {nh}")
    n_layers = int(vc["num_hidden_layers"])
    ltypes = tuple(str(x) for x in vc.get("layer_types") or ())
    if len(ltypes) != n_layers:
        raise ValueError(f"vision layer_types len {len(ltypes)} != num_hidden_layers {n_layers}")
    bad_vt = set(ltypes) - {"window_attention", "full_attention"}
    if bad_vt:
        raise ValueError(f"unsupported vision layer_types: {sorted(bad_vt)}")
    ph = int(vc.get("pos_emb_height", 32))
    pw = int(vc.get("pos_emb_width", 32))
    if ph != pw:
        raise ValueError(f"expected square vision pos_emb grid, got ({ph}, {pw})")
    rp = vc.get("rope_parameters") or {}
    rope_theta = float(rp.get("rope_theta", vc.get("rope_theta", 10000.0)))
    ip = (proc_raw or {}).get("image_processor") if isinstance(proc_raw, dict) else None
    ip = ip if isinstance(ip, dict) else {}
    return MuseVisionConfig(
        hidden_size=hs,
        intermediate_size=int(vc["intermediate_size"]),
        num_hidden_layers=n_layers,
        num_attention_heads=nh,
        head_dim=hs // nh,
        patch_size=int(vc.get("patch_size", ip.get("patch_size", 14))),
        patch_temporal=int(vc.get("patch_temporal", ip.get("temporal_patch_size", 2))),
        merge_size=int(vc.get("merge_size", ip.get("merge_size", 2))),
        pos_emb_height=ph,
        pos_emb_width=pw,
        layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
        hidden_act=hidden_act,
        rope_theta=rope_theta,
        layer_types=ltypes,
        projector_hidden_size=int(raw.get("projector_hidden_size", 4096)),
        projector_hidden_act=str(raw.get("projector_hidden_act", "gelu")),
        out_hidden_size=out_hidden_size,
        image_token_id=int(raw.get("image_token_id", DEFAULT_PATCH_ID)),
        video_token_id=int(raw.get("video_token_id", DEFAULT_VIDEO_ID)),
        use_ij_pos_encoding=bool(vc.get("use_ij_pos_encoding", True)),
        max_image_tokens=int(ip.get("max_image_tokens", 4096)),
        image_mean=tuple(float(x) for x in ip.get("image_mean", (0.5, 0.5, 0.5))),
        image_std=tuple(float(x) for x in ip.get("image_std", (0.5, 0.5, 0.5))),
        rescale_factor=float(ip.get("rescale_factor", 1.0 / 255.0)),
        resample=int(ip.get("resample", 1)),
    )


def config_from_dict(raw: dict, path: str = "", proc_raw: dict | None = None,
                     gen_raw: dict | None = None) -> MuseGlimmerConfig:
    """Parse and strictly validate a `muse_glimmer` or `muse_glimmer_text` config.json mapping."""
    mt = str(raw.get("model_type") or "")
    if mt not in FAMILY_TYPES:
        raise ValueError(f"model_type {mt!r} not in {FAMILY_TYPES}")
    tc = raw["text_config"] if isinstance(raw.get("text_config"), dict) else raw

    hidden_act = str(tc.get("hidden_activation", tc.get("hidden_act", "silu")))
    if hidden_act != "silu":
        raise ValueError(f"unsupported hidden_activation {hidden_act!r} (expected 'silu')")
    if bool(tc.get("attention_bias", False)):
        raise ValueError("attention_bias=True is not implemented for muse_glimmer")
    if bool(tc.get("tie_word_embeddings", False)):
        raise ValueError("tie_word_embeddings=True is not implemented for muse_glimmer")

    n_layers = int(tc["num_hidden_layers"])
    hidden_size = int(tc["hidden_size"])
    intermediate_size = int(tc["intermediate_size"])
    num_q = int(tc["num_attention_heads"])
    num_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc.get("head_dim") or (hidden_size // num_q))
    if num_q % num_kv != 0:
        raise ValueError(f"num_attention_heads {num_q} not divisible by num_key_value_heads {num_kv}")

    layer_types = tuple(str(x) for x in tc.get("layer_types") or ())
    if len(layer_types) != n_layers:
        raise ValueError(f"layer_types len {len(layer_types)} != num_hidden_layers {n_layers}")
    bad_lt = set(layer_types) - {"sliding_attention", "full_attention"}
    if bad_lt:
        raise ValueError(f"unsupported layer_types: {sorted(bad_lt)}")

    default_theta = float((tc.get("rope_parameters") or {}).get("rope_theta", tc.get("rope_theta", 500000.0)))
    raw_thetas = tc.get("layer_rope_theta")
    if raw_thetas is None:
        layer_rope_theta = tuple(default_theta if lt == "sliding_attention" else 0.0 for lt in layer_types)
    else:
        layer_rope_theta = tuple(float(x or 0.0) for x in raw_thetas)
        if len(layer_rope_theta) != n_layers:
            raise ValueError(f"layer_rope_theta len {len(layer_rope_theta)} != num_hidden_layers {n_layers}")

    sliding_window = int(tc.get("sliding_window", 2048))
    if any(lt == "sliding_attention" for lt in layer_types) and sliding_window < 2:
        raise ValueError(f"sliding_window must be >= 2 when sliding_attention is present, got {sliding_window}")

    # Stop IDs: <|end_of_text|> (200001) and <|eot|> (200008). <|eom|> (200007) is explicitly NOT a stop token.
    raw_eos = (gen_raw or {}).get("eos_token_id", tc.get("eos_token_id", [DEFAULT_EOS_TEXT_ID, DEFAULT_EOT_ID]))
    if isinstance(raw_eos, int):
        eos_ids = [int(raw_eos)]
        if DEFAULT_EOT_ID not in eos_ids and int(raw_eos) == DEFAULT_EOS_TEXT_ID:
            eos_ids.append(DEFAULT_EOT_ID)
    elif isinstance(raw_eos, (list, tuple)) and raw_eos:
        eos_ids = [int(x) for x in raw_eos]
    else:
        eos_ids = [DEFAULT_EOS_TEXT_ID, DEFAULT_EOT_ID]
    eos_ids = [eid for eid in dict.fromkeys(eos_ids) if eid != DEFAULT_EOM_ID]

    vision = _parse_vision_config(raw, out_hidden_size=hidden_size, proc_raw=proc_raw)

    return MuseGlimmerConfig(
        path=path,
        model_type=mt,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=n_layers,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        vocab_size=int(tc["vocab_size"]),
        max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
        sliding_window=sliding_window,
        layer_types=layer_types,
        layer_rope_theta=layer_rope_theta,
        qk_scale_factor=float(tc.get("qk_scale_factor", 3.87)),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
        post_norm_eps=float(tc.get("post_norm_eps", 1e-8)),
        output_multiplier=float(tc.get("output_multiplier", 1.0)),
        final_logit_softcapping=float(tc.get("final_logit_softcapping", 0.0)),
        tie_word_embeddings=False,
        eos_token_id=eos_ids[-1],
        eos_token_ids=eos_ids,
        bos_token_id=None if tc.get("bos_token_id") is None else int(tc.get("bos_token_id", DEFAULT_BOS_ID)),
        pad_token_id=None if tc.get("pad_token_id") is None else int(tc["pad_token_id"]),
        image_token_id=int(raw.get("image_token_id", DEFAULT_PATCH_ID)),
        video_token_id=int(raw.get("video_token_id", DEFAULT_VIDEO_ID)),
        vision=vision,
        quantization_config=raw.get("quantization_config") or tc.get("quantization_config"),
    )


def assistant_config_from_dict(raw: dict, path: str = "") -> MuseAssistantConfig:
    """Parse and validate a Muse Glimmer 1.5 `DFlash2DraftModel` assistant config.json."""
    df = raw.get("dflash_config") or {}
    tids = tuple(int(x) for x in df.get("target_layer_ids", raw.get("target_layer_ids", (1, 13, 25, 37, 49))))
    if not tids:
        raise ValueError("DFlash-2 assistant config must specify non-empty target_layer_ids")
    hs = int(raw["hidden_size"])
    nh = int(raw["num_attention_heads"])
    nkv = int(raw["num_key_value_heads"])
    hd = int(raw.get("head_dim") or (hs // nh))
    bs = int(raw.get("block_size", df.get("block_size", 16)))
    if bs < 2 or bs > 32:
        raise ValueError(f"unsupported DFlash-2 block_size {bs}")
    return MuseAssistantConfig(
        path=path,
        hidden_size=hs,
        intermediate_size=int(raw["intermediate_size"]),
        num_hidden_layers=int(raw["num_hidden_layers"]),
        num_attention_heads=nh,
        num_key_value_heads=nkv,
        head_dim=hd,
        vocab_size=int(raw["vocab_size"]),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
        rope_theta=float(raw.get("rope_theta", (raw.get("rope_parameters") or {}).get("rope_theta", 500000.0))),
        sliding_window=int(raw.get("sliding_window", 2048)),
        block_size=bs,
        mask_token_id=int(df.get("mask_token_id", raw.get("mask_token_id", DEFAULT_MASK_ID))),
        target_layer_ids=tids,
        is_causal=bool(raw.get("is_causal", False)),
        conv_kernel_size=int(df.get("conv_kernel_size", raw.get("conv_kernel_size", 2))),
        conv_group_size=int(df.get("conv_group_size", raw.get("conv_group_size", 16))),
        selector_rank=int(df.get("selector_rank", raw.get("selector_rank", 256))),
        selector_top_k=int(df.get("selector_top_k", raw.get("selector_top_k", 16))),
        quantization_config=raw.get("quantization_config"),
    )


def load_muse_glimmer_config(path: str) -> MuseGlimmerConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    proc_raw = None
    proc_path = os.path.join(snap, "processor_config.json")
    if os.path.isfile(proc_path):
        with open(proc_path, encoding="utf-8") as f:
            proc_raw = json.load(f)
    gen_raw = None
    gen_path = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gen_path):
        with open(gen_path, encoding="utf-8") as f:
            gen_raw = json.load(f)
    return config_from_dict(raw, path=snap, proc_raw=proc_raw, gen_raw=gen_raw)


def load_muse_assistant_config(path: str) -> MuseAssistantConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    return assistant_config_from_dict(raw, path=snap)
