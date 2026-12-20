"""Cascade-3 (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) configuration parser and strict validator."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

PATTERN_MAP = {"M": "mamba", "*": "attention", "E": "moe"}
VALID_BLOCK_TYPES = ("mamba", "attention", "moe")

DEFAULT_BOS_ID = 1
DEFAULT_EOS_IDS = (2, 11)
DEFAULT_IM_END_ID = 11

FIXED_INVARIANTS = {
    "mlp_hidden_act": "relu2",
    "mamba_hidden_act": "silu",
    "use_conv_bias": True,
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "n_shared_experts": 1,
    "mamba_proj_bias": False,
    "attention_bias": False,
    "mlp_bias": False,
    "use_bias": False,
    "residual_in_fp32": False,
    "sliding_window": None,
}


@dataclass
class Cascade3Config:
    path: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    eos_token_ids: list[int] = field(default_factory=lambda: list(DEFAULT_EOS_IDS))
    eos_token_id: int = DEFAULT_IM_END_ID
    bos_token_id: int | None = DEFAULT_BOS_ID
    pad_token_id: int | None = 0

    # Adapter & pack metadata
    tandem_adapter: str = ""
    tandem_adapter_version: str = ""
    tandem_source_revision: str = ""

    # Hybrid layer layout
    hybrid_override_pattern: str = ""
    layer_types: tuple[str, ...] = ()

    # Mamba-2
    mamba_num_heads: int = 64
    mamba_head_dim: int = 64
    ssm_state_size: int = 128
    n_groups: int = 8
    conv_kernel: int = 4
    chunk_size: int = 128
    time_step_limit: tuple[float, float] = (0.0, float("inf"))

    # NoPE GQA
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128

    # MoE (non-gated ReLU^2 routed + shared)
    n_routed_experts: int = 128
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 1856
    moe_shared_expert_intermediate_size: int = 3712
    routed_scaling_factor: float = 2.5

    # Norms, context, quantization
    layer_norm_epsilon: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    quantization_config: dict | None = None

    @property
    def rms_norm_eps(self) -> float:
        return self.layer_norm_epsilon

    @property
    def intermediate(self) -> int:
        return self.mamba_num_heads * self.mamba_head_dim

    @property
    def conv_dim(self) -> int:
        return self.intermediate + 2 * self.n_groups * self.ssm_state_size

    @property
    def in_proj_dim(self) -> int:
        return self.intermediate + self.conv_dim + self.mamba_num_heads

    @property
    def conv_state_len(self) -> int:
        return self.conv_kernel - 1

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def gqa(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def layers_of(self, kind: str) -> tuple[int, ...]:
        return tuple(i for i, t in enumerate(self.layer_types) if t == kind)

    @property
    def mamba_layers(self) -> tuple[int, ...]:
        return self.layers_of("mamba")

    @property
    def attention_layers(self) -> tuple[int, ...]:
        return self.layers_of("attention")

    @property
    def moe_layers(self) -> tuple[int, ...]:
        return self.layers_of("moe")


def _parse_time_step_limit(raw_lim) -> tuple[float, float]:
    if raw_lim is None:
        return (0.0, float("inf"))
    if not isinstance(raw_lim, (list, tuple)) or len(raw_lim) != 2:
        raise ValueError(f"time_step_limit must be a 2-element sequence, got {raw_lim!r}")
    vals = []
    for v in raw_lim:
        if isinstance(v, dict) and "__float__" in v:
            vals.append(float(v["__float__"]))
        else:
            vals.append(float(v))
    lo, hi = vals[0], vals[1]
    if lo < 0.0 or hi < lo or math.isnan(lo) or math.isnan(hi):
        raise ValueError(f"invalid time_step_limit {(lo, hi)!r}")
    return (lo, hi)


def _parse_layer_types(raw: dict) -> tuple[str, tuple[str, ...]]:
    pat = raw.get("hybrid_override_pattern")
    lbt = raw.get("layers_block_type")
    if isinstance(pat, str) and pat:
        bad = sorted(set(pat) - set(PATTERN_MAP))
        if bad:
            raise ValueError(f"unsupported hybrid_override_pattern symbols {bad!r}; expected M, *, E")
        types = tuple(PATTERN_MAP[ch] for ch in pat)
        if lbt is not None and tuple(str(x) for x in lbt) != types:
            raise ValueError("hybrid_override_pattern and layers_block_type disagree")
        return pat, types
    if isinstance(lbt, (list, tuple)) and lbt:
        types = tuple(str(x) for x in lbt)
        bad = sorted(set(types) - set(VALID_BLOCK_TYPES))
        if bad:
            raise ValueError(f"unsupported layers_block_type values {bad!r}")
        inv = {v: k for k, v in PATTERN_MAP.items()}
        return "".join(inv[t] for t in types), types
    raise ValueError("Cascade-3 config requires hybrid_override_pattern or layers_block_type")


def _parse_eos_ids(raw: dict, gen_raw: dict | None) -> tuple[int, list[int]]:
    def _as_list(val) -> list[int]:
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return [int(x) for x in val]
        return [int(val)]

    cfg_eos = _as_list(raw.get("eos_token_id"))
    gen_eos = _as_list((gen_raw or {}).get("eos_token_id"))
    # Preserve generation_config.json ordering (e.g. [2, 11]) while never dropping config.json's eos_token_id.
    merged: list[int] = []
    for x in gen_eos + cfg_eos:
        if x not in merged:
            merged.append(x)
    if not merged:
        merged = list(DEFAULT_EOS_IDS)
    primary = cfg_eos[0] if cfg_eos else merged[-1]
    return int(primary), merged


def config_from_dict(raw: dict, path: str = "", gen_raw: dict | None = None) -> Cascade3Config:
    """Parse and strictly validate a Cascade-3 `config.json` mapping (+ optional `generation_config.json`)."""
    for key, expected in FIXED_INVARIANTS.items():
        if key in raw and raw[key] != expected:
            raise ValueError(f"Cascade-3 invariant violated: {key}={raw[key]!r} (expected {expected!r})")

    pat, layer_types = _parse_layer_types(raw)
    n_layers = int(raw.get("num_hidden_layers", len(layer_types)))
    if n_layers != len(layer_types):
        raise ValueError(f"num_hidden_layers {n_layers} != len(layer_types) {len(layer_types)}")
    if n_layers < 1:
        raise ValueError("num_hidden_layers must be >= 1")

    eps = float(raw.get("layer_norm_epsilon", raw.get("norm_eps", raw.get("rms_norm_eps", 1e-5))))
    for alias in ("norm_eps", "rms_norm_eps"):
        if alias in raw and raw[alias] is not None and float(raw[alias]) != eps:
            raise ValueError(f"{alias}={raw[alias]} disagrees with layer_norm_epsilon={eps}")

    hidden_size = int(raw["hidden_size"])
    num_q = int(raw["num_attention_heads"])
    num_kv = int(raw.get("num_key_value_heads", num_q))
    head_dim = int(raw.get("head_dim") or (hidden_size // num_q))
    if num_q % num_kv != 0:
        raise ValueError(f"num_attention_heads {num_q} not divisible by num_key_value_heads {num_kv}")

    mamba_heads = int(raw["mamba_num_heads"])
    mamba_hd = int(raw["mamba_head_dim"])
    ssm_state = int(raw["ssm_state_size"])
    n_groups = int(raw["n_groups"])
    conv_k = int(raw.get("conv_kernel", 4))
    chunk_size = int(raw.get("chunk_size", 128))
    if mamba_heads % n_groups != 0:
        raise ValueError(f"mamba_num_heads {mamba_heads} not divisible by n_groups {n_groups}")
    if (mamba_heads * mamba_hd) % n_groups != 0:
        raise ValueError("mamba_num_heads * mamba_head_dim must be divisible by n_groups")
    if conv_k < 2:
        raise ValueError(f"conv_kernel must be >= 2, got {conv_k}")

    n_routed = int(raw.get("n_routed_experts", 128))
    top_k = int(raw.get("num_experts_per_tok", 6))
    if "moe" in layer_types and not (0 < top_k <= n_routed):
        raise ValueError(f"num_experts_per_tok {top_k} out of range for n_routed_experts={n_routed}")
    moe_inter = int(raw.get("moe_intermediate_size", raw.get("intermediate_size", 1856)))
    shared_inter = int(raw.get("moe_shared_expert_intermediate_size", 3712))
    routed_scale = float(raw.get("routed_scaling_factor", 2.5))

    dt_limit = _parse_time_step_limit(raw.get("time_step_limit"))
    eos_id, eos_ids = _parse_eos_ids(raw, gen_raw)

    return Cascade3Config(
        path=path,
        vocab_size=int(raw["vocab_size"]),
        hidden_size=hidden_size,
        num_hidden_layers=n_layers,
        eos_token_ids=eos_ids,
        eos_token_id=eos_id,
        bos_token_id=None if raw.get("bos_token_id") is None else int(raw["bos_token_id"]),
        pad_token_id=None if raw.get("pad_token_id") is None else int(raw["pad_token_id"]),
        tandem_adapter=str(raw.get("tandem_adapter") or ""),
        tandem_adapter_version=str(raw.get("tandem_adapter_version") or ""),
        tandem_source_revision=str(raw.get("tandem_source_revision") or ""),
        hybrid_override_pattern=pat,
        layer_types=layer_types,
        mamba_num_heads=mamba_heads,
        mamba_head_dim=mamba_hd,
        ssm_state_size=ssm_state,
        n_groups=n_groups,
        conv_kernel=conv_k,
        chunk_size=chunk_size,
        time_step_limit=dt_limit,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        n_routed_experts=n_routed,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        moe_shared_expert_intermediate_size=shared_inter,
        routed_scaling_factor=routed_scale,
        layer_norm_epsilon=eps,
        max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        quantization_config=raw.get("quantization_config"),
    )


def load_cascade3_config(path: str) -> Cascade3Config:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    gen_raw = None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        with open(gp, encoding="utf-8") as f:
            gen_raw = json.load(f)
    return config_from_dict(raw, path=snap, gen_raw=gen_raw)
