"""NemoChonk (Mistral 5 hybrid GDP-3 + DSA Sparse MQA + Shortcut Latent MoE) configuration parser.

Supports both Mistral native `params.json` and HuggingFace-style `config.json` checkpoints.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

ARCHITECTURES = ("MistralLarge5ForCausalLM", "MistralLarge5ForConditionalGeneration")
FAMILY_TYPES = ("mistral_large_5", "nemochonk")

_MIXER_SYMS = {"M": "linear_attention", "*": "full_attention"}
_FFN_SYMS = {"-": "dense", "E": "moe"}


def detect_nemochonk(raw: dict) -> bool:
    """Detect native Mistral 5 `params.json` or `config.json` without colliding with other families."""
    if not isinstance(raw, dict):
        return False
    pat = raw.get("hybrid_layer_pattern")
    if not isinstance(pat, str) or "M" not in pat or "*" not in pat:
        return False
    if not isinstance(raw.get("gdp"), dict) or not isinstance(raw.get("dsa"), dict):
        return False
    res = raw.get("residual")
    if isinstance(res, dict) and isinstance(res.get("wide_residual"), dict):
        return True
    return False


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str], list[int]]:
    """Split `hybrid_layer_pattern` into `(mixers, ffns, sublayer_to_block)`."""
    mixers: list[str] = []
    ffns: list[str] = []
    sub_to_block: list[int] = []
    block = -1
    for i, sym in enumerate(pattern):
        if sym in _MIXER_SYMS:
            block += 1
            mixers.append(_MIXER_SYMS[sym])
            ffns.append("none")
            sub_to_block.append(block)
        elif sym in _FFN_SYMS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMS[sym]
            sub_to_block.append(block)
        else:
            raise ValueError(f"Unexpected symbol {sym!r} at index {i} of hybrid_layer_pattern {pattern!r}")
    return mixers, ffns, sub_to_block


@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_type: str        # "linear_attention" or "full_attention"
    ffn_type: str          # "none", "dense", or "moe"
    has_indexer: bool
    use_sparse: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


@dataclass
class NemoChonkConfig:
    # Core server-required fields (`build.CFG_FIELDS`)
    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False

    # Sparse MQA + DSA
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    dsa_topk: int = 2048
    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_norm_eps: float = 1e-6
    dsa_fp8_kv_cache: bool = True

    # GDP-3 linear attention
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    gdp_decay_lower_bound: float | None = None

    # Wide residual
    wide_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1

    # Dense FFN & Shortcut Latent MoE
    intermediate_size: int = 12288
    activation_clamp_scale: float = 16.0
    moe_num_experts: int = 512
    moe_num_experts_per_tok: int = 10
    moe_routed_scale: float = 3.16
    moe_expert_hidden_dim: int = 4096
    moe_expert_latent_dim: int = 768
    moe_expert_latent_rms_norm: bool = True
    moe_num_shared_experts: int = 1
    moe_shortcut: bool = True
    moe_router_bias_space: str = "score"

    # Output head
    unemb_logits_in_fp32: bool = True

    # Layout & sublayer mapping
    hybrid_layer_pattern: str = ""
    num_sublayers: int = 72
    sublayer_blocks: tuple[int, ...] = ()
    block_specs: tuple[BlockSpec, ...] = ()

    # Optional MTP & Vision sub-configs (raw dicts)
    mtp: dict = field(default_factory=dict)
    vision_encoder: dict = field(default_factory=dict)
    quantization: dict = field(default_factory=dict)
    converted: dict = field(default_factory=dict)
    eos_token_ids: tuple[int, ...] = (2,)
    bos_token_id: int = 1


def load_nemochonk_config(path: str) -> NemoChonkConfig:
    raw = None
    for fname in ("params.json", "config.json"):
        p = os.path.join(path, fname)
        if os.path.isfile(p):
            with open(p) as f:
                raw = json.load(f)
            break
    if raw is None:
        raise FileNotFoundError(f"No params.json or config.json found in {path}")
    return nemochonk_config_from_dict(raw)


def nemochonk_config_from_dict(raw: dict) -> NemoChonkConfig:
    pat = str(raw["hybrid_layer_pattern"])
    mixers, ffns, sub_to_block = parse_hybrid_layer_pattern(pat)
    n_blocks = len(mixers)

    dsa = raw.get("dsa") or {}
    gdp = raw.get("gdp") or {}
    moe = raw.get("moe") or {}
    wide = (raw.get("residual") or {}).get("wide_residual") or {}
    ret = wide.get("retention") or {}

    sharing_raw = dsa.get("sharing")
    sharing_list = sharing_raw.split(",") if isinstance(sharing_raw, str) else sharing_raw
    # Map sublayer-indexed sharing onto block indices
    block_sharing: dict[int, str] = {}
    if isinstance(sharing_list, list):
        for sub_i, mode in enumerate(sharing_list):
            if sub_i < len(sub_to_block) and mode in ("full", "shared"):
                block_sharing[sub_to_block[sub_i]] = mode

    specs = []
    for bi in range(n_blocks):
        m = mixers[bi]
        if m == "full_attention":
            mode = block_sharing.get(bi, "full")
            use_sparse = mode in ("full", "shared")
            has_idx = mode == "full"
        else:
            use_sparse = False
            has_idx = False
        specs.append(BlockSpec(bi, m, ffns[bi], has_idx, use_sparse))

    decay_cfg = gdp.get("decay") or {}
    lb = decay_cfg.get("lower_bound")

    return NemoChonkConfig(
        vocab_size=int(raw.get("vocab_size", 262144)),
        hidden_size=int(raw.get("dim", raw.get("hidden_size", 3072))),
        num_hidden_layers=n_blocks,
        max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
        rms_norm_eps=float(raw.get("norm_eps", raw.get("rms_norm_eps", 1e-5))),
        tie_word_embeddings=bool(raw.get("tied_embeddings", raw.get("tie_word_embeddings", False))),
        num_attention_heads=int(raw.get("n_heads", raw.get("num_attention_heads", 16))),
        num_key_value_heads=int(raw.get("n_kv_heads", raw.get("num_key_value_heads", 1))),
        head_dim=int(raw.get("head_dim", 256)),
        dsa_topk=int(dsa.get("topk", 2048)),
        dsa_n_heads=int(dsa.get("n_heads", 4)),
        dsa_head_dim=int(dsa.get("head_dim", 128)),
        dsa_norm_eps=float(dsa.get("norm_eps", 1e-6)),
        dsa_fp8_kv_cache=bool(dsa.get("fp8_kv_cache", True)),
        gdp_n_qk_heads=int(gdp.get("n_qk_heads", 24)),
        gdp_n_v_heads=int(gdp.get("n_v_heads", 24)),
        gdp_qk_head_dim=int(gdp.get("qk_head_dim", 128)),
        gdp_v_head_dim=int(gdp.get("v_head_dim", 64)),
        gdp_conv_kernel_size=int(gdp.get("conv_kernel_size", 4)),
        gdp_num_householder=int(gdp.get("num_householder", 3)),
        gdp_decay_lower_bound=None if lb is None else float(lb),
        wide_residual_streams=int(wide.get("num_residuals", 3)),
        wide_residual_max_forget=float(ret.get("max_forget", 0.1)),
        intermediate_size=int(raw.get("hidden_dim", raw.get("intermediate_size", 12288))),
        activation_clamp_scale=float(raw.get("squared_relu_tanh_clamp_scale", 16.0)),
        moe_num_experts=int(moe.get("num_experts", 512)),
        moe_num_experts_per_tok=int(moe.get("num_experts_per_tok", 10)),
        moe_routed_scale=float(moe.get("routed_scale", 3.16)),
        moe_expert_hidden_dim=int(moe.get("expert_hidden_dim", 4096)),
        moe_expert_latent_dim=int(moe.get("expert_latent_dim", 768)),
        moe_expert_latent_rms_norm=bool(moe.get("expert_latent_rms_norm", True)),
        moe_num_shared_experts=int(moe.get("num_shared_experts", 1)),
        moe_shortcut=bool(moe.get("shortcut_moe_pos1", True)),
        moe_router_bias_space=str(moe.get("router_bias_space", "score")),
        unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
        hybrid_layer_pattern=pat,
        num_sublayers=len(pat),
        sublayer_blocks=tuple(sub_to_block),
        block_specs=tuple(specs),
        mtp=dict(raw.get("mtp") or {}),
        vision_encoder=dict(raw.get("vision_encoder") or {}),
        quantization=dict(raw.get("quantization") or {}),
        converted=dict(raw.get("converted") or {}),
    )
