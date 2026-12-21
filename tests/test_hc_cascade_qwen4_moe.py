"""Unit, numerical-parity, dual-plan, multi-lane, server-hook, config/loader, and CUDA tests for `hc_cascade_qwen4_moe`.

Run on CPU host:
    nice -n 10 pytest -v tests/test_hc_cascade_qwen4_moe.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import types

import numpy as np
try:
    import pytest
except ImportError:
    from scriptmode import Skip as _ScriptSkip

    class _Approx:
        def __init__(self, expected: float, rel: float = 1e-6, abs_: float = 1e-12):
            self.expected, self.rel, self.abs_ = expected, rel, abs_

        def __eq__(self, other) -> bool:
            return math.isclose(float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs_)

    @contextlib.contextmanager
    def _raises(exc_type, match: str | None = None):
        try:
            yield
        except exc_type as exc:
            if match is not None and not re.search(match, str(exc)):
                raise AssertionError(f"{exc!r} did not match {match!r}") from exc
            return
        raise AssertionError(f"expected {exc_type.__name__} to be raised")

    class _Mark:
        @staticmethod
        def skipif(cond: bool, reason: str = ""):
            def _dec(fn):
                return fn
            return _dec

    def _skip(reason: str = ""):
        raise _ScriptSkip(reason)

    pytest = types.SimpleNamespace(raises=_raises, approx=_Approx, skip=_skip, mark=_Mark())
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine import models as M  # noqa: E402
from engine.methods.ops.tap import TapSink  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.methods.passes.trace import Recorder  # noqa: E402
from engine.methods.serving import build as BLD  # noqa: E402
from engine.methods.serving.serving import JointServing  # noqa: E402
from engine.models.hc_cascade_qwen4_moe import arch as HC_ARCH  # noqa: E402
from engine.models.hc_cascade_qwen4_moe import cascade as CS  # noqa: E402
from engine.models.hc_cascade_qwen4_moe import describe as HCD  # noqa: E402
from engine.models.hc_cascade_qwen4_moe.config import (  # noqa: E402
    HCCascadeQwen4MoeConfig,
    HCCascadeV4Config,
    config_from_dict as hc_config_from_dict,
    expected_adapter_keys,
    load_hc_cascade_adapter_tensors,
)
from engine.models.qwen4_moe import describe as Q4D  # noqa: E402
from engine.models.qwen4_moe import names as Q4N  # noqa: E402
from engine.models.qwen4_moe import ple as PLE  # noqa: E402
from engine.models.qwen4_moe.config import config_from_dict as q4_config_from_dict  # noqa: E402
from engine.spec import ThinkBudget  # noqa: E402
from server import app as srv_app  # noqa: E402
from server import round_runner as srv_rr  # noqa: E402


# ------------------------------------------------------------------ Independent reference math
def _rand(shape, g: torch.Generator, scale: float = 0.08, dtype=torch.float32) -> torch.Tensor:
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype)


def _ref_unweighted_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def _ref_rms_plus_one(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    orig = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig[:-1], -1, group_size)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        y = y.reshape(orig)
    return (y * (1.0 + w.float())).to(x.dtype)


def _ref_hc_open(h: torch.Tensor, sd: dict, prefix: str, hc: int, H: int, eps: float, use_combine: bool = True):
    hn = _ref_rms_plus_one(h, sd[prefix + "hc_norm.weight"], eps, group_size=H)
    d = F.silu(F.linear(hn, sd[prefix + "input_mix_weight_down.weight"]) / hc)
    u = torch.sigmoid(F.linear(d, sd[prefix + "input_mix_weight_up.weight"])).unflatten(-1, (hc, H))
    mixed = (u * hn.unflatten(-1, (hc, H))).mean(dim=-2)
    if not use_combine:
        return mixed
    inj = 2.0 * torch.sigmoid(F.linear(hn, sd[prefix + "block_inject_weight.weight"]) / hc)
    return mixed, h, inj, hn


def _ref_router_refine(
    tensors: dict[str, torch.Tensor],
    layer_id: int,
    hc_state: torch.Tensor,
    *,
    max_delta: float = 2.0,
) -> torch.Tensor:
    pfx = f"router_refiners.{layer_id}."
    dw = tensors[pfx + "down_proj.weight"].float()
    uw = tensors[pfx + "up_proj.weight"].float()
    d = F.linear(F.silu(F.linear(hc_state.float(), dw)), uw)
    if max_delta > 0.0:
        d = max_delta * torch.tanh(d / max_delta)
    return d


def _ref_routed_experts(
    x: torch.Tensor,
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    top_idx: torch.Tensor,
    top_val: torch.Tensor,
) -> torch.Tensor:
    M, H = x.shape
    dt = x.dtype
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    for m in range(M):
        xm = x[m:m + 1]
        acc = torch.zeros((1, H), dtype=torch.float32, device=x.device)
        for k in range(top_idx.shape[1]):
            e = int(top_idx[m, k])
            w_sc = float(top_val[m, k])
            g_e, u_e = F.linear(xm, w13_all[e].to(dt)).chunk(2, dim=-1)
            ye = F.linear(F.silu(g_e) * u_e, w2_all[e].to(dt))
            acc = acc + (ye.to(dt) * w_sc).float() if dt != torch.float32 else (acc + ye * w_sc)
        out[m:m + 1] = acc
    return out.to(dt)


def _ref_hop2_cascade(
    tensors: dict[str, torch.Tensor],
    layer_id: int,
    h_post1: torch.Tensor,
    gate_w: torch.Tensor,
    w13_all: torch.Tensor,
    w2_all: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    top_k: int,
    norm_topk_prob: bool = True,
    max_delta: float = 2.0,
    target_lanes: tuple[int, ...] = (2, 3),
    eps: float = 1e-6,
    phase_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pfx = f"hop2_cascades.{layer_id}."
    orig_dtype = h_post1.dtype
    M = int(h_post1.shape[0])
    h4 = h_post1.reshape(M, hc_count, hidden_size)
    h_unit4 = _ref_unweighted_rmsnorm(h4, eps=eps)
    h_unit_flat = h_unit4.reshape(M, hc_count * hidden_size)

    ugw = tensors[pfx + "u_gate_w"].float().reshape(1, -1)
    ugb = tensors[pfx + "u_gate_b"].float().reshape(1)
    u_raw = torch.sigmoid(F.linear(h_unit_flat, ugw, ugb))
    u_t = u_raw * phase_mask.float().reshape(M, 1) if phase_mask is not None else u_raw

    q_base = h_unit4.mean(dim=-2)
    q_delta = F.linear(F.silu(F.linear(h_unit_flat, tensors[pfx + "query_down"].float())), tensors[pfx + "query_up"].float())
    q_hop2 = (q_base + q_delta).to(orig_dtype)

    base_logits = F.linear(q_hop2.to(gate_w.dtype), gate_w).float()
    r_delta = F.linear(
        F.silu(F.linear(q_hop2.float(), tensors[pfx + "router_delta_down"].float())),
        tensors[pfx + "router_delta_up"].float(),
    )
    if max_delta > 0.0:
        r_delta = max_delta * torch.tanh(r_delta / max_delta)
    probs = F.softmax(base_logits + r_delta, dim=-1)
    wv, iv = torch.topk(probs, min(top_k, probs.shape[-1]), dim=-1)
    if norm_topk_prob:
        wv = wv / wv.sum(dim=-1, keepdim=True)
    exp_out = _ref_routed_experts(q_hop2, w13_all, w2_all, iv, wv.to(orig_dtype).float())

    exp_unit = _ref_unweighted_rmsnorm(exp_out, eps=eps)
    proj = F.silu(F.linear(exp_unit, tensors[pfx + "out_down"].float()))
    lane_delta = F.linear(proj, tensors[pfx + "out_up"].float()).reshape(M, len(target_lanes), hidden_size)
    g_tanh = torch.tanh(tensors[pfx + "g_hop2"].float())
    scaled = (u_t.unsqueeze(-1) * g_tanh.unsqueeze(0) * lane_delta).to(orig_dtype)

    out_h4 = h4.clone()
    active = (phase_mask > 0).unsqueeze(-1) if phase_mask is not None else None
    for i, lane_idx in enumerate(target_lanes):
        upd = out_h4[:, lane_idx, :] + scaled[:, i, :]
        out_h4[:, lane_idx, :] = torch.where(active, upd, out_h4[:, lane_idx, :]) if active is not None else upd
    return out_h4.reshape(M, hc_count * hidden_size)


def _find_exports_v40_dir() -> str | None:
    for cand in (
        (os.environ.get("HCCASCADE_TEST_EXPORTS") or "").strip(),
        os.path.expanduser("~/dgx/loop4-hc/exports_v40"),
    ):
        if cand and os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
            return cand
    return None


def _load_external_cascade_v4_module():
    import importlib

    for cand in (
        (os.environ.get("HCCASCADE_REF_MODULE") or "").strip(),
        os.path.expanduser("~/dgx/loop4-hc/loop4hc/cascade_v4.py"),
    ):
        if cand and os.path.isfile(cand):
            pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(cand)))
            added = pkg_root not in sys.path
            if added:
                sys.path.insert(0, pkg_root)
            try:
                return importlib.import_module("loop4hc.cascade_v4")
            finally:
                if added and pkg_root in sys.path:
                    sys.path.remove(pkg_root)
    return None


# ------------------------------------------------------------------ Synthetic 6-layer Qwen4-MoE + HC-Cascade helpers
def _make_synthetic_sidecar(
    cfg: HCCascadeV4Config,
    *,
    seed: int = 77,
    zero_identity: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd = cfg.hc_count * cfg.hidden_size
    H = cfg.hidden_size
    E = cfg.num_experts
    n_lanes = len(cfg.hop2_target_lanes)
    t: dict[str, torch.Tensor] = {}

    for lid in range(cfg.router_refine_start, cfg.router_refine_end):
        pfx = f"router_refiners.{lid}."
        if zero_identity:
            t[pfx + "down_proj.weight"] = torch.zeros(cfg.router_refine_rank, sd, dtype=torch.float32)
            t[pfx + "up_proj.weight"] = torch.zeros(E, cfg.router_refine_rank, dtype=torch.float32)
        else:
            t[pfx + "down_proj.weight"] = _rand((cfg.router_refine_rank, sd), g, 0.12)
            t[pfx + "up_proj.weight"] = _rand((E, cfg.router_refine_rank), g, 0.15)

    for lid in range(cfg.hop2_start, cfg.hop2_end):
        pfx = f"hop2_cascades.{lid}."
        if zero_identity:
            t[pfx + "u_gate_w"] = torch.zeros(sd, dtype=torch.float32)
            t[pfx + "u_gate_b"] = torch.full((1,), cfg.hop2_u_gate_bias, dtype=torch.float32)
            t[pfx + "query_down"] = torch.zeros(cfg.hop2_query_rank, sd, dtype=torch.float32)
            t[pfx + "query_up"] = torch.zeros(H, cfg.hop2_query_rank, dtype=torch.float32)
            t[pfx + "router_delta_down"] = torch.zeros(cfg.hop2_router_rank, H, dtype=torch.float32)
            t[pfx + "router_delta_up"] = torch.zeros(E, cfg.hop2_router_rank, dtype=torch.float32)
            t[pfx + "g_hop2"] = torch.full((n_lanes, H), cfg.hop2_gate_init, dtype=torch.float32)
            t[pfx + "out_down"] = torch.zeros(cfg.hop2_out_rank, H, dtype=torch.float32)
            t[pfx + "out_up"] = torch.zeros(n_lanes * H, cfg.hop2_out_rank, dtype=torch.float32)
        else:
            t[pfx + "u_gate_w"] = _rand((sd,), g, 0.15)
            t[pfx + "u_gate_b"] = torch.tensor([0.2], dtype=torch.float32)
            t[pfx + "query_down"] = _rand((cfg.hop2_query_rank, sd), g, 0.12)
            t[pfx + "query_up"] = _rand((H, cfg.hop2_query_rank), g, 0.12)
            t[pfx + "router_delta_down"] = _rand((cfg.hop2_router_rank, H), g, 0.12)
            t[pfx + "router_delta_up"] = _rand((E, cfg.hop2_router_rank), g, 0.15)
            t[pfx + "g_hop2"] = torch.full((n_lanes, H), cfg.hop2_gate_init, dtype=torch.float32) + _rand((n_lanes, H), g, 0.1)
            t[pfx + "out_down"] = _rand((cfg.hop2_out_rank, H), g, 0.12)
            t[pfx + "out_up"] = _rand((n_lanes * H, cfg.hop2_out_rank), g, 0.15)
    return t


def _tiny_6layer_raw_config(*, as_hc_cascade: bool = True, phase_gated: bool = True) -> dict:
    num_layers = 6
    layer_types = ["full_attention" if ((i + 1) % 4 == 0) else "linear_attention" for i in range(num_layers)]
    raw = {
        "architectures": (
            ["HCCascadeQwen4MoeForConditionalGeneration"]
            if as_hc_cascade
            else ["Qwen4MoeForConditionalGeneration"]
        ),
        "model_type": "hc_cascade_qwen4_moe" if as_hc_cascade else "qwen4_moe",
        "image_token_id": 120,
        "video_token_id": 121,
        "vision_start_token_id": 122,
        "vision_end_token_id": 123,
        "language_model_only": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 64,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "indexer_budget": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "norm_topk_prob": True,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ngram_vocab_size_base": 29,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 4,
            "seed": 1234,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
            "max_position_embeddings": 512,
            "vocab_size": 128,
            "eos_token_id": 3,
            "bos_token_id": 3,
            "tie_word_embeddings": False,
        },
    }
    if as_hc_cascade:
        raw["hc_cascade"] = {
            "version": "v4.0",
            "router_refine_start": 2,
            "router_refine_end": 6,
            "router_refine_rank": 8,
            "router_max_logit_delta": 2.0,
            "hop2_start": 2,
            "hop2_end": 4,
            "hop2_query_rank": 16,
            "hop2_router_rank": 8,
            "hop2_out_rank": 12,
            "hop2_u_gate_bias": -2.5,
            "hop2_gate_init": 0.55,
            "hop2_target_lanes": [2, 3],
            "phase_gated": phase_gated,
        }
    return raw


def _make_tiny_state_dict(cfg, seed: int = 42, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H, hc, R = cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank
    HC = hc * H
    t: dict[str, torch.Tensor] = {}
    t["model.language_model.embed_tokens.weight"] = _rand((cfg.vocab_size, H), g, 0.1, dtype)
    t["lm_head.weight"] = _rand((cfg.vocab_size, H), g, 0.08, dtype)
    t["model.language_model.hyper_connection_mixer.hc_norm.weight"] = _rand((HC,), g, 0.05, dtype)
    t["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = _rand((R, HC), g, 0.06, dtype)
    t["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = _rand((HC, R), g, 0.06, dtype)

    for li in range(cfg.num_hidden_layers):
        prefix = f"model.language_model.layers.{li}."
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hp = f"{prefix}{hc_name}."
            t[hp + "hc_norm.weight"] = _rand((HC,), g, 0.05, dtype)
            t[hp + "input_mix_weight_down.weight"] = _rand((R, HC), g, 0.06, dtype)
            t[hp + "input_mix_weight_up.weight"] = _rand((HC, R), g, 0.06, dtype)
            t[hp + "block_inject_weight.weight"] = _rand((hc, HC), g, 0.06, dtype)

        if cfg.is_full(li):
            sa = f"{prefix}self_attn."
            t[sa + "q_proj.weight"] = _rand((cfg.num_attention_heads * 2 * cfg.head_dim, H), g, 0.08, dtype)
            t[sa + "k_proj.weight"] = _rand((cfg.num_key_value_heads * cfg.head_dim, H), g, 0.08, dtype)
            t[sa + "v_proj.weight"] = _rand((cfg.num_key_value_heads * cfg.head_dim, H), g, 0.08, dtype)
            t[sa + "o_proj.weight"] = _rand((H, cfg.num_attention_heads * cfg.head_dim), g, 0.08, dtype)
            t[sa + "q_norm.weight"] = _rand((cfg.head_dim,), g, 0.05, dtype)
            t[sa + "k_norm.weight"] = _rand((cfg.head_dim,), g, 0.05, dtype)
            t[sa + "indexer.index_qk_proj.weight"] = _rand(
                ((cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, H), g, 0.08, dtype
            )
            t[sa + "indexer.q_layernorm.weight"] = _rand((cfg.indexer_head_dim,), g, 0.05, dtype)
            t[sa + "indexer.k_layernorm.weight"] = _rand((cfg.indexer_head_dim,), g, 0.05, dtype)
        else:
            la = f"{prefix}linear_attn."
            t[la + "in_proj_qkv.weight"] = _rand((cfg.linear_conv_dim, H), g, 0.08, dtype)
            t[la + "in_proj_z.weight"] = _rand((cfg.linear_value_dim, H), g, 0.08, dtype)
            t[la + "out_proj.weight"] = _rand((H, cfg.linear_value_dim), g, 0.08, dtype)
            t[la + "in_proj_a.weight"] = _rand((cfg.linear_num_value_heads, H), g, 0.08, dtype)
            t[la + "in_proj_b.weight"] = _rand((cfg.linear_num_value_heads, H), g, 0.08, dtype)
            t[la + "conv1d.weight"] = _rand((cfg.linear_conv_dim, 1, cfg.linear_conv_kernel_dim), g, 0.1, dtype)
            t[la + "A_log"] = torch.empty(cfg.linear_num_value_heads, dtype=torch.float32).uniform_(-2.0, 0.5, generator=g)
            t[la + "dt_bias"] = torch.empty(cfg.linear_num_value_heads, dtype=torch.float32).uniform_(-0.5, 0.5, generator=g)
            t[la + "norm.weight"] = (1.0 + _rand((cfg.linear_value_head_dim,), g, 0.05, dtype))

        mp = f"{prefix}mlp."
        t[mp + "gate.weight"] = _rand((cfg.num_experts, H), g, 0.1, dtype)
        t[mp + "shared_expert.gate_proj.weight"] = _rand((cfg.shared_expert_intermediate_size, H), g, 0.08, dtype)
        t[mp + "shared_expert.up_proj.weight"] = _rand((cfg.shared_expert_intermediate_size, H), g, 0.08, dtype)
        t[mp + "shared_expert.down_proj.weight"] = _rand((H, cfg.shared_expert_intermediate_size), g, 0.08, dtype)
        t[mp + "shared_expert_gate.weight"] = _rand((1, H), g, 0.1, dtype)
        t[mp + "experts.gate_up_proj"] = _rand((cfg.num_experts, 2 * cfg.moe_intermediate_size, H), g, 0.08, dtype)
        t[mp + "experts.down_proj"] = _rand((cfg.num_experts, H, cfg.moe_intermediate_size), g, 0.08, dtype)

        if cfg.has_ple(li):
            p = f"{prefix}ple."
            t[p + "key_proj.weight"] = _rand((HC, cfg.ple_embed_dim), g, 0.08, dtype)
            t[p + "value_proj.weight"] = _rand((H, cfg.ple_embed_dim), g, 0.08, dtype)
            t[p + "norm_key.weight"] = _rand((HC,), g, 0.05, dtype)
            t[p + "norm_query.weight"] = _rand((HC,), g, 0.05, dtype)
            t[p + "norm_conv.weight"] = _rand((HC,), g, 0.05, dtype)
            t[p + "conv1d.weight"] = _rand((HC, 1, cfg.ple_conv_kernel_size), g, 0.1, dtype)
            pidx = cfg.ple_index(li)
            mult = PLE.layer_multipliers(cfg.vocab_size, cfg.ngram_size, pidx, cfg.seed)
            sizes, offsets, total = PLE.head_sizes(cfg.ngram_vocab_size_base, cfg.ngram_heads, pidx)
            div = cfg.make_ngram_vocab_size_divisible_by
            padded = math.ceil(total / div) * div
            t[p + "ple_embedding.layer_multipliers"] = torch.tensor(mult, dtype=torch.long)
            t[p + "ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.long)
            t[p + "ple_embedding.ngram_heads_offsets"] = torch.tensor(offsets, dtype=torch.long)
            t[p + "ple_embedding.ngram_embedding.weight"] = _rand((padded, cfg.ple_row_dim), g, 0.1, dtype)
    return t


def _ref_hc_cascade_forward_full(
    cfg: HCCascadeQwen4MoeConfig,
    sd: dict[str, torch.Tensor],
    sidecar: dict[str, torch.Tensor] | None,
    input_ids: list[int],
    token_phase_mask: list[int],
) -> torch.Tensor:
    """Independent step-by-step FP32 reference for complete 6-layer HC-Cascade v4.0 forward."""
    ids = torch.tensor([input_ids], dtype=torch.long)
    pm = torch.tensor(token_phase_mask, dtype=torch.int32)
    T = int(ids.shape[1])
    H, hc, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    P = "model.language_model."
    h = F.embedding(ids, sd[P + "embed_tokens.weight"]).repeat(1, 1, hc)

    rd = cfg.rotary_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0)
    sin = emb.sin().unsqueeze(0)

    def rot(x, c, s):
        xr, xn = x[..., :rd], x[..., rd:]
        xh = torch.cat((-xr[..., rd // 2:], xr[..., :rd // 2]), dim=-1)
        return torch.cat((xr * c + xh * s, xn), dim=-1)

    for li in range(cfg.num_hidden_layers):
        lp = f"model.language_model.layers.{li}."
        if cfg.has_ple(li):
            pp = lp + "ple."
            ng = PLE.NGramHash.from_config(cfg, ple_index=cfg.ple_index(li))
            ctx = torch.full((1, ng.context_len), ng.eos, dtype=torch.long)
            rids = ng.ids(ids, ctx)
            pe = F.embedding(rids, sd[pp + "ple_embedding.ngram_embedding.weight"]).flatten(-2)
            kn = _ref_rms_plus_one(F.linear(pe, sd[pp + "key_proj.weight"]), sd[pp + "norm_key.weight"], eps, H).unflatten(-1, (hc, H))
            val = F.linear(pe, sd[pp + "value_proj.weight"])
            qn = _ref_rms_plus_one(h, sd[pp + "norm_query.weight"], eps, H).unflatten(-1, (hc, H))
            gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(H)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
            gvn = _ref_rms_plus_one(gv, sd[pp + "norm_conv.weight"], eps, H)
            w_c = sd[pp + "conv1d.weight"]
            pad = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
            c_out = F.conv1d(gvn.transpose(1, 2), w_c, None, padding=pad, groups=hc * H, dilation=cfg.ngram_size)[:, :, :T]
            h = h + gv + F.silu(c_out).transpose(1, 2)

        x, h_in, inj, _ = _ref_hc_open(h, sd, lp + "attn_hyper_connection.", hc, H, eps, True)
        if cfg.is_linear(li):
            la = lp + "linear_attn."
            qkv = F.linear(x, sd[la + "in_proj_qkv.weight"]).transpose(1, 2)
            z = F.linear(x, sd[la + "in_proj_z.weight"]).reshape(1, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            a = F.linear(x, sd[la + "in_proj_a.weight"])
            b = F.linear(x, sd[la + "in_proj_b.weight"])
            conv_w = sd[la + "conv1d.weight"]
            qkv = F.silu(F.conv1d(qkv, conv_w, None, padding=cfg.linear_conv_kernel_dim - 1, groups=cfg.linear_conv_dim)[:, :, :T]).transpose(1, 2)
            q_g, k_g, v_g = torch.split(qkv, [cfg.linear_key_dim, cfg.linear_key_dim, cfg.linear_value_dim], dim=-1)
            rep = cfg.linear_num_value_heads // cfg.linear_num_key_heads
            q_g = q_g.view(T, cfg.linear_num_key_heads, cfg.linear_key_head_dim).repeat_interleave(rep, 1)
            k_g = k_g.view(T, cfg.linear_num_key_heads, cfg.linear_key_head_dim).repeat_interleave(rep, 1)
            v_g = v_g.view(T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            q_g = q_g * torch.rsqrt((q_g * q_g).sum(-1, keepdim=True) + 1e-6) * (cfg.linear_key_head_dim ** -0.5)
            k_g = k_g * torch.rsqrt((k_g * k_g).sum(-1, keepdim=True) + 1e-6)
            beta = torch.sigmoid(b[0])
            g_dec = -torch.exp(sd[la + "A_log"].float()) * F.softplus(a[0].float() + sd[la + "dt_bias"].float())
            S = torch.zeros(cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim)
            outs = []
            for ti in range(T):
                S = S * torch.exp(g_dec[ti]).view(-1, 1, 1)
                kv_m = torch.einsum("hkv,hk->hv", S, k_g[ti])
                S = S + k_g[ti].unsqueeze(-1) * ((v_g[ti] - kv_m) * beta[ti].view(-1, 1)).unsqueeze(1)
                outs.append(torch.einsum("hkv,hk->hv", S, q_g[ti]))
            co = torch.stack(outs, dim=0)
            co_n = co * torch.rsqrt(co.pow(2).mean(-1, keepdim=True) + eps) * sd[la + "norm.weight"]
            co_g = co_n * torch.sigmoid(z[0].float())
            sub = F.linear(co_g.reshape(1, T, -1), sd[la + "out_proj.weight"])
        else:
            sa = lp + "self_attn."
            Hq, Hk, D_ = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            qg = F.linear(x, sd[sa + "q_proj.weight"]).view(1, T, Hq, 2 * D_)
            q_s, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(1, T, Hq * D_)
            k_s = F.linear(x, sd[sa + "k_proj.weight"]).view(1, T, Hk, D_)
            v_s = F.linear(x, sd[sa + "v_proj.weight"]).view(1, T, Hk, D_)
            q_s = rot(_ref_rms_plus_one(q_s, sd[sa + "q_norm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
            k_s = rot(_ref_rms_plus_one(k_s, sd[sa + "k_norm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
            nhi, ihd, ratio = cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio
            iqk = F.linear(x, sd[sa + "indexer.index_qk_proj.weight"])
            iq_s, ik_s = torch.split(iqk, [nhi * ihd, ihd], dim=-1)
            iq_s = rot(_ref_rms_plus_one(iq_s.view(1, T, nhi, ihd), sd[sa + "indexer.q_layernorm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
            nblk_all = T // ratio
            if nblk_all > 0:
                g_k = ik_s[0, :nblk_all * ratio].view(nblk_all, ratio, ihd).mean(dim=1)
                g_k = _ref_rms_plus_one(g_k, sd[sa + "indexer.k_layernorm.weight"], eps)
                g_k = rot(g_k, cos[0, torch.arange(nblk_all) * ratio], sin[0, torch.arange(nblk_all) * ratio])
            rep = Hq // Hk
            top_b = cfg.indexer_budget // ratio
            outs = []
            for ti in range(T):
                vis = ti + 1
                nb = vis // ratio
                if nb <= top_b:
                    sel = torch.arange(vis)
                else:
                    sc = torch.relu(iq_s[0, ti] @ g_k[:nb].T).sum(dim=0) / math.sqrt(ihd)
                    top = torch.sort(sc, descending=True, stable=True).indices[:top_b]
                    blk = torch.sort(top).values
                    sel = torch.cat([(blk.unsqueeze(-1) * ratio + torch.arange(ratio)).flatten(), torch.arange(nb * ratio, vis)])
                km = k_s[0, sel].transpose(0, 1).repeat_interleave(rep, 0)
                vm = v_s[0, sel].transpose(0, 1).repeat_interleave(rep, 0)
                att = torch.softmax(torch.einsum("hd,hnd->hn", q_s[0, ti], km) * (D_ ** -0.5), dim=-1)
                outs.append(torch.einsum("hn,hnd->hd", att, vm))
            ao = torch.stack(outs, dim=0).reshape(1, T, Hq * D_) * torch.sigmoid(gate)
            sub = F.linear(ao, sd[sa + "o_proj.weight"])
        h = h_in + (sub.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        x, h_in, inj, hc_norm_state = _ref_hc_open(h, sd, lp + "mlp_hyper_connection.", hc, H, eps, True)
        mp = lp + "mlp."
        rl = F.linear(x[0], sd[mp + "gate.weight"])
        if sidecar is not None and cfg.router_refine_start <= li < cfg.router_refine_end:
            delta = _ref_router_refine(sidecar, li, hc_norm_state[0], max_delta=cfg.router_max_logit_delta)
            ref_rl = (rl.float() + delta).to(rl.dtype)
            rl = torch.where((pm > 0).unsqueeze(-1), ref_rl, rl)
        rp = F.softmax(rl.float(), dim=-1)
        rw, ri = torch.topk(rp, cfg.num_experts_per_tok, dim=-1)
        if cfg.norm_topk_prob:
            rw = rw / rw.sum(dim=-1, keepdim=True)
        w13_all = sd[mp + "experts.gate_up_proj"]
        w2_all = sd[mp + "experts.down_proj"]
        mo = _ref_routed_experts(x[0], w13_all, w2_all, ri, rw.to(rl.dtype).float())
        se_g = F.linear(x[0], sd[mp + "shared_expert.gate_proj.weight"])
        se_u = F.linear(x[0], sd[mp + "shared_expert.up_proj.weight"])
        se_o = F.linear(F.silu(se_g) * se_u, sd[mp + "shared_expert.down_proj.weight"])
        se_w = torch.sigmoid(F.linear(x[0], sd[mp + "shared_expert_gate.weight"]))
        sub_m = (mo + se_w * se_o).unsqueeze(0)
        h = h_in + (sub_m.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        if sidecar is not None and cfg.hop2_start <= li < cfg.hop2_end:
            h_new = _ref_hop2_cascade(
                sidecar, li, h[0], sd[mp + "gate.weight"], w13_all, w2_all,
                hc_count=hc, hidden_size=H, top_k=cfg.num_experts_per_tok,
                norm_topk_prob=cfg.norm_topk_prob, max_delta=cfg.router_max_logit_delta,
                target_lanes=cfg.hop2_target_lanes, eps=eps, phase_mask=pm,
            )
            h = h_new.unsqueeze(0)

    x_end = _ref_hc_open(h, sd, P + "hyper_connection_mixer.", hc, H, eps, False)
    return F.linear(x_end[0], sd["lm_head.weight"])


class _StubBank:
    def __init__(self, w13: torch.Tensor, w2: torch.Tensor):
        self.w13 = w13
        self.w2 = w2
        self.E = int(w13.shape[0])


class _StubMoEOp(Q4D.Qwen4MoEOp):
    def __init__(self, w13: torch.Tensor, w2: torch.Tensor, k: int):
        self.bank = _StubBank(w13, w2)
        self.k = int(k)
        self.E = int(w13.shape[0])


class _StubRefExperts(torch.nn.Module):
    def __init__(self, w13: torch.Tensor, w2: torch.Tensor):
        super().__init__()
        self.w13 = w13
        self.w2 = w2

    def forward(self, x: torch.Tensor, top_idx: torch.Tensor, top_val: torch.Tensor) -> torch.Tensor:
        return _ref_routed_experts(x, self.w13, self.w2, top_idx, top_val.float())


# ------------------------------------------------------------------ Test 1: Module parity (synthetic + real exports_v40)
def test_module_parity_synthetic_and_real_exports():
    ext_mod = _load_external_cascade_v4_module()
    g = torch.Generator().manual_seed(2026)
    dev = torch.device("cpu")

    # 1) Synthetic small dims: exact bitwise match against standalone reference AND external cascade_v4.py
    ccfg = HCCascadeV4Config(
        num_hidden_layers=6, hidden_size=64, hc_count=4, num_experts=8, top_k=2,
        router_refine_start=2, router_refine_end=6, router_refine_rank=8,
        hop2_start=2, hop2_end=4, hop2_query_rank=16, hop2_router_rank=8, hop2_out_rank=12,
    )
    tensors = _make_synthetic_sidecar(ccfg, seed=101, zero_identity=False)
    tensors_zero = _make_synthetic_sidecar(ccfg, seed=102, zero_identity=True)
    assert set(tensors.keys()) == set(expected_adapter_keys(ccfg))

    for dt in (torch.bfloat16, torch.float32):
        hc_in = _rand((6, ccfg.hc_count * ccfg.hidden_size), g, 0.35, dt)
        gate_w = _rand((ccfg.num_experts, ccfg.hidden_size), g, 0.1, dt)
        w13 = _rand((ccfg.num_experts, 64, ccfg.hidden_size), g, 0.08, dt)
        w2 = _rand((ccfg.num_experts, ccfg.hidden_size, 32), g, 0.08, dt)
        stub_moe = _StubMoEOp(w13, w2, ccfg.top_k)
        stub_exp = _StubRefExperts(w13, w2)
        pm = torch.tensor([1, 1, 0, 1, 0, 0], dtype=torch.int32)

        # RouterRefiner parity + row-invariance + zero-identity
        rr = CS.HCCascadeRouterRefiner(ccfg.stream_dim, ccfg.num_experts, ccfg.router_refine_rank, ccfg.router_max_logit_delta)
        rr.load_from_tensors(tensors, 2, dev)
        got1 = rr(hc_in[:1])
        ref1 = _ref_router_refine(tensors, 2, hc_in[:1], max_delta=ccfg.router_max_logit_delta)
        assert (got1 - ref1).abs().max().item() < 1e-6, f"RouterRefiner M=1 mismatch ({dt}): {(got1 - ref1).abs().max()}"
        if ext_mod is not None:
            ext_rr = ext_mod.FourStreamHCRouterRefine(ccfg.stream_dim, ccfg.num_experts, ccfg.router_refine_rank, ccfg.router_max_logit_delta)
            ext_rr.down_proj.weight.data.copy_(tensors["router_refiners.2.down_proj.weight"])
            ext_rr.up_proj.weight.data.copy_(tensors["router_refiners.2.up_proj.weight"])
            assert (got1 - ext_rr(hc_in[:1])).abs().max().item() < 1e-6
        got6 = rr(hc_in)
        for r in range(6):
            assert torch.equal(got6[r], rr(hc_in[r:r + 1])[0]), f"RouterRefiner row-invariance broken r={r} ({dt})"

        rr_z = CS.HCCascadeRouterRefiner(ccfg.stream_dim, ccfg.num_experts, ccfg.router_refine_rank)
        rr_z.load_from_tensors(tensors_zero, 2, dev)
        assert (rr_z(hc_in).abs().max().item()) == 0.0

        # Hop2 parity + orthogonal lanes (0, 1 untouched) + phase_mask=0 bitwise identity + row-invariance
        h2 = CS.HCCascadeHop2(
            ccfg.hc_count, ccfg.hidden_size, ccfg.num_experts, ccfg.top_k,
            query_rank=ccfg.hop2_query_rank, router_rank=ccfg.hop2_router_rank, out_rank=ccfg.hop2_out_rank,
            u_gate_bias=ccfg.hop2_u_gate_bias, gate_init=ccfg.hop2_gate_init,
            max_logit_delta=ccfg.router_max_logit_delta, target_lanes=ccfg.hop2_target_lanes, eps=ccfg.rms_eps,
        )
        h2.load_from_tensors(tensors, 2, dev)
        got_h1 = h2(hc_in[:1], gate_w, stub_moe.bank, stub_moe, phase_mask=pm[:1])
        ref_h1 = _ref_hop2_cascade(
            tensors, 2, hc_in[:1], gate_w, w13, w2,
            hc_count=ccfg.hc_count, hidden_size=ccfg.hidden_size, top_k=ccfg.top_k,
            max_delta=ccfg.router_max_logit_delta, target_lanes=ccfg.hop2_target_lanes,
            eps=ccfg.rms_eps, phase_mask=pm[:1],
        )
        tol_h2 = 1e-5 if dt == torch.float32 else 2e-2
        assert (got_h1.float() - ref_h1.float()).abs().max().item() <= tol_h2, (
            f"Hop2 M=1 mismatch ({dt}): {(got_h1.float() - ref_h1.float()).abs().max()}"
        )
        if ext_mod is not None:
            ext_h2 = ext_mod.StatelessTwoHopMoECascade(
                ccfg.hc_count, ccfg.hidden_size, ccfg.num_experts,
                query_rank=ccfg.hop2_query_rank, router_rank=ccfg.hop2_router_rank, out_rank=ccfg.hop2_out_rank,
                u_gate_bias=ccfg.hop2_u_gate_bias, gate_init=ccfg.hop2_gate_init,
                max_logit_delta=ccfg.router_max_logit_delta, target_lanes=ccfg.hop2_target_lanes, eps=ccfg.rms_eps,
            )
            for k in ("u_gate_w", "u_gate_b", "query_down", "query_up", "router_delta_down",
                      "router_delta_up", "g_hop2", "out_down", "out_up"):
                getattr(ext_h2, k).data.copy_(tensors[f"hop2_cascades.2.{k}"])
            with torch.no_grad():
                ext_out = ext_h2(hc_in[:1], gate_w, stub_exp, top_k=ccfg.top_k, token_mask=pm[:1].float().view(1, 1))
            assert (got_h1.float() - ext_out.float()).abs().max().item() <= (1e-5 if dt == torch.float32 else 2e-2)

        got_h6 = h2(hc_in, gate_w, stub_moe.bank, stub_moe, phase_mask=pm)
        # Lanes 0 and 1 MUST be bitwise identical to input on ALL rows (orthogonal injection into lanes 2, 3 only)
        in4 = hc_in.reshape(6, 4, 64)
        out4 = got_h6.reshape(6, 4, 64)
        assert torch.equal(out4[:, 0, :], in4[:, 0, :])
        assert torch.equal(out4[:, 1, :], in4[:, 1, :])
        # Active rows alter lanes 2 & 3; inactive rows (pm == 0) stay bitwise identical on ALL 4 lanes
        assert not torch.equal(out4[0, 2:, :], in4[0, 2:, :])
        for r in (2, 4, 5):
            assert torch.equal(got_h6[r], hc_in[r]), f"Hop2 pm=0 row {r} mutated ({dt})"
        for r in range(6):
            sr = h2(hc_in[r:r + 1], gate_w, stub_moe.bank, stub_moe, phase_mask=pm[r:r + 1])[0]
            assert torch.equal(got_h6[r], sr), f"Hop2 row-invariance broken r={r} ({dt})"

        # Zero-identity Hop2 preserves input bitwise
        h2_z = CS.HCCascadeHop2(
            ccfg.hc_count, ccfg.hidden_size, ccfg.num_experts, ccfg.top_k,
            query_rank=ccfg.hop2_query_rank, router_rank=ccfg.hop2_router_rank, out_rank=ccfg.hop2_out_rank,
        )
        h2_z.load_from_tensors(tensors_zero, 2, dev)
        assert torch.equal(h2_z(hc_in, gate_w, stub_moe.bank, stub_moe, phase_mask=pm), hc_in)

    # 2) Per-stream unweighted RMSNorm axis check (distinct stream scales [1.0, 10.0, 0.1, 5.0])
    scales = torch.tensor([1.0, 10.0, 0.1, 5.0], dtype=torch.float32).view(1, 4, 1)
    x_ax = _rand((4, 4, 64), g, 0.5, torch.float32) * scales
    got_ax = CS._row_invariant_unweighted_rmsnorm_fp32(x_ax, eps=1e-6)
    ref_ax = _ref_unweighted_rmsnorm(x_ax, eps=1e-6)
    assert torch.equal(got_ax, ref_ax)
    wrong_flat = _ref_unweighted_rmsnorm(x_ax.reshape(4, 256), eps=1e-6).reshape(4, 4, 64)
    assert (got_ax - wrong_flat).abs().max().item() > 0.5

    # 3) Real Colab-trained exports_v40 weights (FP32 + BF16) when available locally
    exp_dir = _find_exports_v40_dir()
    if exp_dir is not None:
        with open(os.path.join(exp_dir, "config.json"), encoding="utf-8") as f:
            real_meta = json.load(f)
        real_cfg = HCCascadeV4Config(
            num_hidden_layers=int(real_meta["num_hidden_layers"]),
            hidden_size=int(real_meta["hidden_size"]),
            hc_count=int(real_meta["hc_count"]),
            num_experts=int(real_meta["num_experts"]),
            top_k=int(real_meta["top_k"]),
            router_refine_start=int(real_meta["router_refine_start"]),
            router_refine_end=int(real_meta["router_refine_end"]),
            router_refine_rank=int(real_meta["router_refine_rank"]),
            router_max_logit_delta=float(real_meta["router_max_logit_delta"]),
            hop2_start=int(real_meta["hop2_start"]),
            hop2_end=int(real_meta["hop2_end"]),
            hop2_query_rank=int(real_meta["hop2_query_rank"]),
            hop2_router_rank=int(real_meta["hop2_router_rank"]),
            hop2_out_rank=int(real_meta["hop2_out_rank"]),
            hop2_u_gate_bias=float(real_meta["hop2_u_gate_bias"]),
            hop2_gate_init=float(real_meta["hop2_gate_init"]),
            hop2_target_lanes=tuple(int(x) for x in real_meta["hop2_target_lanes"]),
            rms_eps=float(real_meta["rms_eps"]),
        )
        assert len(expected_adapter_keys(real_cfg)) == 200

        fp32_p = os.path.join(exp_dir, "hc_cascade_v40_qwen4_35b_fp32.safetensors")
        bf16_p = os.path.join(exp_dir, "hc_cascade_v40_qwen4_35b_bf16.safetensors")
        assert os.path.isfile(fp32_p) and os.path.isfile(bf16_p)

        t_fp32 = load_hc_cascade_adapter_tensors(fp32_p, real_cfg)
        t_bf16 = load_hc_cascade_adapter_tensors(bf16_p, real_cfg)
        assert len(t_fp32) == 200 and len(t_bf16) == 200
        assert all(v.dtype == torch.float32 for v in t_fp32.values())
        assert all(v.dtype in (torch.float32, torch.bfloat16) for v in t_bf16.values())

        # Verify all 28 router refiners & all 16 Hop-2 modules load cleanly and match real reference on L12 & L27
        x_real = _rand((3, 8192), g, 0.3, torch.bfloat16)
        pm_real = torch.tensor([1, 0, 1], dtype=torch.int32)
        for lid in (12, 27, 39):
            rr_r = CS.HCCascadeRouterRefiner(8192, 256, 16, 2.0)
            rr_r.load_from_tensors(t_fp32, lid, dev)
            got_r = rr_r(x_real)
            ref_r = _ref_router_refine(t_fp32, lid, x_real, max_delta=2.0)
            assert (got_r - ref_r).abs().max().item() < 1e-6, f"Real FP32 RouterRefiner L{lid} mismatch"
            for r in range(3):
                assert torch.equal(got_r[r], rr_r(x_real[r:r + 1])[0])
            if ext_mod is not None:
                ext_rr = ext_mod.FourStreamHCRouterRefine(8192, 256, 16, 2.0)
                ext_rr.down_proj.weight.data.copy_(t_fp32[f"router_refiners.{lid}.down_proj.weight"])
                ext_rr.up_proj.weight.data.copy_(t_fp32[f"router_refiners.{lid}.up_proj.weight"])
                assert (got_r[:1] - ext_rr(x_real[:1])).abs().max().item() < 1e-6

        # Real Hop-2 weights (H=2048, E=256, k=8) with compact intermediate_size=16 stub experts for fast CPU check
        gate_real = _rand((256, 2048), g, 0.05, torch.bfloat16)
        w13_real = _rand((256, 32, 2048), g, 0.04, torch.bfloat16)
        w2_real = _rand((256, 2048, 16), g, 0.04, torch.bfloat16)
        stub_moe_r = _StubMoEOp(w13_real, w2_real, 8)
        stub_exp_r = _StubRefExperts(w13_real, w2_real)
        for lid in (12, 27):
            h2_r = CS.HCCascadeHop2(4, 2048, 256, 8)
            h2_r.load_from_tensors(t_fp32, lid, dev)
            got_hr = h2_r(x_real, gate_real, stub_moe_r.bank, stub_moe_r, phase_mask=pm_real)
            ref_hr = _ref_hop2_cascade(
                t_fp32, lid, x_real, gate_real, w13_real, w2_real,
                hc_count=4, hidden_size=2048, top_k=8, phase_mask=pm_real,
            )
            assert (got_hr[:1].float() - ref_hr[:1].float()).abs().max().item() < 1e-2, f"Real FP32 Hop2 L{lid} mismatch"
            assert torch.equal(got_hr[1], x_real[1]), f"Real FP32 Hop2 L{lid} pm=0 row mutated"
            assert torch.equal(got_hr.reshape(3, 4, 2048)[:, :2, :], x_real.reshape(3, 4, 2048)[:, :2, :])
            for r in range(3):
                assert torch.equal(got_hr[r], h2_r(x_real[r:r + 1], gate_real, stub_moe_r.bank, stub_moe_r, phase_mask=pm_real[r:r + 1])[0])
            if ext_mod is not None:
                ext_h2 = ext_mod.StatelessTwoHopMoECascade(4, 2048, 256)
                for k in ("u_gate_w", "u_gate_b", "query_down", "query_up", "router_delta_down",
                          "router_delta_up", "g_hop2", "out_down", "out_up"):
                    getattr(ext_h2, k).data.copy_(t_fp32[f"hop2_cascades.{lid}.{k}"])
                with torch.no_grad():
                    ext_hr = ext_h2(x_real[:1], gate_real, stub_exp_r, top_k=8, token_mask=pm_real[:1].float().view(1, 1))
                assert (got_hr[:1].float() - ext_hr.float()).abs().max().item() < 1e-2

        # BF16 sidecar casts cleanly to FP32 on module load and matches FP32 sidecar within BF16 precision
        rr_bf = CS.HCCascadeRouterRefiner(8192, 256, 16, 2.0)
        rr_bf.load_from_tensors(t_bf16, 12, dev)
        assert rr_bf.down_t.dtype == torch.float32 and rr_bf.up_t.dtype == torch.float32
        rr_fp = CS.HCCascadeRouterRefiner(8192, 256, 16, 2.0)
        rr_fp.load_from_tensors(t_fp32, 12, dev)
        assert (rr_bf(x_real) - rr_fp(x_real)).abs().max().item() < 1e-2


# ------------------------------------------------------------------ Test 2: Full 6-layer E2E parity, bitwise stock identity, dual-plan dispatch, D49 trace
def test_host_e2e_bitwise_stock_identity_reference_parity_and_dual_plan():
    raw_stock = _tiny_6layer_raw_config(as_hc_cascade=False)
    cfg_stock = q4_config_from_dict(raw_stock)
    raw_pg = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=True)
    cfg_pg = hc_config_from_dict(raw_pg)
    raw_uni = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=False)
    cfg_uni = hc_config_from_dict(raw_uni)

    sc_zero = _make_synthetic_sidecar(cfg_pg.cascade_cfg, seed=11, zero_identity=True)
    sc_nz = _make_synthetic_sidecar(cfg_pg.cascade_cfg, seed=12, zero_identity=False)

    prompt = [10, 21, 5, 42, 17, 3, 88, 19, 7, 33, 64, 12, 91]  # 13 tokens -> sparse QSA + EOS PLE reset
    END_ID = 90
    think_toks = [23, 3]
    ans_toks = [END_ID, 77, 15]
    all_gen = think_toks + ans_toks

    for dtype in (torch.float32, torch.bfloat16):
        sd = _make_tiny_state_dict(cfg_pg, seed=29, dtype=dtype)
        m_stock = Q4D.describe(cfg_stock, Q4N.host_loaded(cfg_stock, sd, dtype=dtype), device="cpu", max_len=128, dtype=dtype, tap_layers=(3, 5))
        m_zero = HCD.describe(cfg_pg, Q4N.host_loaded(cfg_pg, sd, dtype=dtype), device="cpu", max_len=128, dtype=dtype, sidecar_tensors=sc_zero, tap_layers=(3, 5))
        m_pg = HCD.describe(cfg_pg, Q4N.host_loaded(cfg_pg, sd, dtype=dtype), device="cpu", max_len=128, dtype=dtype, sidecar_tensors=sc_nz, tap_layers=(3, 5))

        # Strictly 6 physical layers = 12 sites (1.00x KV/GDN/prefix), zero base-weight duplication across stock & cascade plans
        assert len(m_pg.sites) == 12 and len(m_pg._hc_stock_model.sites) == 12
        stock_moes = [s.op for s in m_pg._hc_stock_model.sites if isinstance(s.op, Q4D.Qwen4MoEOp)]
        casc_moes = [s.op for s in m_pg.sites if isinstance(s.op, Q4D.Qwen4MoEOp)]
        for sm, cm in zip(stock_moes, casc_moes):
            assert sm.bank is cm.bank
            assert sm.router.w is cm.router.w

        rt_stock = Runtime(m_stock, "cpu", 128)
        rt_zero = Runtime(m_zero, "cpu", 128)
        rt_pg = Runtime(m_pg, "cpu", 128)
        HCD.attach_dual_plan(rt_zero)
        HCD.attach_dual_plan(rt_pg)

        # (a) Zero-identity sidecar matches Stock qwen4_moe BITWISE on prefill & cascade-active decode
        st_s = rt_stock.new_state(128)
        st_z = rt_zero.new_state(128)
        st_z._hc_phase_in_think = True
        assert torch.equal(rt_zero.prompt(st_z, prompt, head="all"), rt_stock.prompt(st_s, prompt, head="all"))
        for tok in all_gen:
            assert torch.equal(rt_zero.decode(tok, st_z)["logits"][0], rt_stock.decode(tok, st_s)["logits"][0])
            st_s.length += 1
            st_z.length += 1

        # (b) Trained-scale non-zero sidecar with in_think=False matches Stock qwen4_moe BITWISE (logits, hidden, Qwen4Tap)
        #     AND dispatches strictly to `stock` plan!
        st_s2 = rt_stock.new_state(128)
        st_off = rt_pg.new_state(128)
        st_s2.taps = TapSink((3, 5), 128, cfg_stock.hidden_size, device="cpu", dtype=dtype)
        st_off.taps = TapSink((3, 5), 128, cfg_pg.hidden_size, device="cpu", dtype=dtype)
        st_off._hc_phase_in_think = False

        rt_pg.plans.dispatch_counts["stock"] = 0
        rt_pg.plans.dispatch_counts["cascade"] = 0
        lg_pf_s = rt_stock.prompt(st_s2, prompt, head="all")
        lg_pf_off = rt_pg.prompt(st_off, prompt, head="all")
        assert torch.equal(lg_pf_off, lg_pf_s), f"phase-gated chunk prefill != stock ({dtype})"
        assert rt_pg.plans.dispatch_counts["stock"] == 1 and rt_pg.plans.dispatch_counts["cascade"] == 0

        for tok in all_gen:
            rb_s = rt_stock.decode(tok, st_s2)
            rb_off = rt_pg.decode(tok, st_off)
            st_s2.length += 1
            st_off.length += 1
            assert torch.equal(rb_off["logits"][0], rb_s["logits"][0]), f"in_think=False decode logits != stock ({dtype})"
            assert torch.equal(rb_off["hidden"][0], rb_s["hidden"][0]), f"in_think=False decode hidden != stock ({dtype})"
            for k in (3, 5):
                assert torch.equal(st_off.taps.rows[k][:st_off.length], st_s2.taps.rows[k][:st_s2.length])
        assert rt_pg.plans.dispatch_counts["stock"] == 1 + len(all_gen)
        assert rt_pg.plans.dispatch_counts["cascade"] == 0

        # Verify block verify with in_think=False ALSO dispatches stock and matches stock bitwise
        blk = [41, 42, 43, 44]
        pars = [-1, 0, 1, 2]
        assert torch.equal(rt_pg.verify(blk, pars, st_off)["logits"], rt_stock.verify(blk, pars, st_s2)["logits"])
        assert rt_pg.plans.dispatch_counts["cascade"] == 0

        # (c) D49 trace guard: zero ops outside bound Steps on chunk prefill, stock decode, cascade decode & cascade verify
        st_tr = rt_pg.new_state(128)
        st_tr._hc_phase_in_think = False
        with Recorder() as rec_pf:
            rt_pg.prompt(st_tr, prompt[:6], head="last", trace=rec_pf)
        assert rec_pf.outside() == [], rec_pf.outside()[:4]
        with Recorder() as rec_st:
            rt_pg.decode(think_toks[0], st_tr, trace=rec_st)
        assert rec_st.outside() == [], rec_st.outside()[:4]
        st_tr.length += 1
        st_tr._hc_phase_in_think = True
        with Recorder() as rec_cd:
            rt_pg.decode(think_toks[1], st_tr, trace=rec_cd)
        assert rec_cd.outside() == [], rec_cd.outside()[:4]
        st_tr.length += 1
        with Recorder() as rec_cv:
            rt_pg.verify([11, END_ID, 12], [-1, 0, 1], st_tr, trace=rec_cv)
        assert rec_cv.outside() == [], rec_cv.outside()[:4]

    # (d) FP32 exact numerical parity against independent full-model reference (phase_gated AND uniform_cascade)
    sd_f32 = _make_tiny_state_dict(cfg_pg, seed=29, dtype=torch.float32)
    m_pg_f32 = HCD.describe(cfg_pg, Q4N.host_loaded(cfg_pg, sd_f32, dtype=torch.float32), device="cpu", max_len=128, dtype=torch.float32, sidecar_tensors=sc_nz)
    rt_pg_f32 = Runtime(m_pg_f32, "cpu", 128)
    HCD.attach_dual_plan(rt_pg_f32)

    full_seq = prompt + all_gen
    pg_mask = [0] * len(prompt) + [1, 1, 0, 0, 0]
    ref_pg = _ref_hc_cascade_forward_full(cfg_pg, sd_f32, sc_nz, full_seq, pg_mask)

    st_p = rt_pg_f32.new_state(128)
    st_p._hc_phase_in_think = False
    lg_pf = rt_pg_f32.prompt(st_p, prompt, head="all")
    assert (lg_pf - ref_pg[:len(prompt)]).abs().max().item() < 5e-6

    st_p._hc_phase_in_think = True
    st_p._hc_think_end_id = END_ID
    for j, tok in enumerate(all_gen):
        if tok == END_ID:
            st_p._hc_phase_in_think = False
        lg = rt_pg_f32.decode(tok, st_p)["logits"][0]
        st_p.length += 1
        diff = (lg - ref_pg[len(prompt) + j]).abs().max().item()
        assert diff < 5e-6, f"FP32 phase-gated decode[{j}] diff={diff:.3e}"
    # Confirm cascade actually altered thinking logits vs stock
    ref_stock = _ref_hc_cascade_forward_full(cfg_pg, sd_f32, None, full_seq, [0] * len(full_seq))
    assert (ref_pg[len(prompt)] - ref_stock[len(prompt)]).abs().max().item() > 1e-3

    # Uniform cascade (`phase_gated=False`): runs cascade on chunk prefill AND decode even with in_think=False
    m_uni_f32 = HCD.describe(cfg_uni, Q4N.host_loaded(cfg_uni, sd_f32, dtype=torch.float32), device="cpu", max_len=128, dtype=torch.float32, sidecar_tensors=sc_nz)
    rt_uni_f32 = Runtime(m_uni_f32, "cpu", 128)
    HCD.attach_dual_plan(rt_uni_f32)
    ref_uni = _ref_hc_cascade_forward_full(cfg_uni, sd_f32, sc_nz, full_seq, [1] * len(full_seq))

    st_u = rt_uni_f32.new_state(128)
    st_u._hc_phase_in_think = False  # ignored in uniform_cascade!
    rt_uni_f32.plans.dispatch_counts["stock"] = 0
    rt_uni_f32.plans.dispatch_counts["cascade"] = 0
    lg_pf_u = rt_uni_f32.prompt(st_u, prompt, head="all")
    assert (lg_pf_u - ref_uni[:len(prompt)]).abs().max().item() < 5e-6
    assert (lg_pf_u - lg_pf).abs().max().item() > 1e-3, "uniform_cascade prefill must differ from stock"
    for j, tok in enumerate(all_gen):
        lg = rt_uni_f32.decode(tok, st_u)["logits"][0]
        st_u.length += 1
        assert (lg - ref_uni[len(prompt) + j]).abs().max().item() < 5e-6
    assert rt_uni_f32.plans.dispatch_counts["stock"] == 0 and rt_uni_f32.plans.dispatch_counts["cascade"] == 1 + len(all_gen)


# ------------------------------------------------------------------ Test 3: Row-invariance, self_check, </think> transitions, branching tree, end_text
def test_row_invariance_selfcheck_think_end_transition_and_tree():
    raw_pg = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=True)
    cfg_pg = hc_config_from_dict(raw_pg)
    sc_nz = _make_synthetic_sidecar(cfg_pg.cascade_cfg, seed=55, zero_identity=False)
    prompt = [10, 21, 5, 42, 17, 3, 88, 19, 7, 33, 64, 12, 91]
    END_ID = 90

    # Unit check on compute_phase_mask_np (linear, branching tree, root=end_id, multi-token end_text, uniform)
    m_lin = CS.compute_phase_mask_np([11, 12, END_ID, 13, 14], [-1, 0, 1, 2, 3], in_think=True, end_id=END_ID)
    assert m_lin.tolist() == [1, 1, 0, 0, 0]
    m_root_end = CS.compute_phase_mask_np([END_ID, 13], [-1, 0], in_think=True, end_id=END_ID)
    assert m_root_end.tolist() == [0, 0]
    # Tree: 0(t0) -> 1(END) -> 2(a0), 0(t0) -> 3(t1) -> 4(t2)
    m_tree = CS.compute_phase_mask_np([11, END_ID, 13, 14, 15], [-1, 0, 1, 0, 3], in_think=True, end_id=END_ID)
    assert m_tree.tolist() == [1, 0, 0, 1, 1]
    # Multi-token end_text fallback
    m_et = CS.compute_phase_mask_np([11, 81, 82, 13], [-1, 0, 1, 2], in_think=True, end_id=None, end_text=(81, 82))
    assert m_et.tolist() == [1, 1, 0, 0]
    # Uniform cascade overrides in_think=False
    m_uni = CS.compute_phase_mask_np([11, END_ID, 13], [-1, 0, 1], in_think=False, end_id=END_ID, phase_gated=False)
    assert m_uni.tolist() == [1, 1, 1]

    # Full BF16 bitwise row-invariance (matching Qwen4-MoE's BF16 exactness contract) + FP32 parity check (< 1e-6)
    for dtype in (torch.bfloat16, torch.float32):
        sd = _make_tiny_state_dict(cfg_pg, seed=37, dtype=dtype)
        m_pg = HCD.describe(cfg_pg, Q4N.host_loaded(cfg_pg, sd, dtype=dtype), device="cpu", max_len=128, dtype=dtype, sidecar_tensors=sc_nz)
        rt = Runtime(m_pg, "cpu", 128)

        if dtype == torch.bfloat16:
            # 1) Load-time self_check passes BITWISE on default cascade path (before attach_dual_plan, matching build.build)
            res_casc = self_check(rt, prompt, steps=8, widths=(2, 4, 8), log=None)
            assert res_casc["ok"], f"BF16 cascade self_check failed: {res_casc}"

            # 2) Attach dual-plan and verify self_check still passes BITWISE
            HCD.attach_dual_plan(rt)
            res_dual = self_check(rt, prompt, steps=8, widths=(2, 4, 8), log=None)
            assert res_dual["ok"], f"BF16 dual-plan self_check failed: {res_dual}"
        else:
            HCD.attach_dual_plan(rt)

        def _assert_row_match(got_row: torch.Tensor, ref_row: torch.Tensor, msg: str) -> None:
            if dtype == torch.bfloat16:
                assert torch.equal(got_row, ref_row), f"{msg}: max_diff={(got_row - ref_row).abs().max().item()}"
            else:
                assert (got_row - ref_row).abs().max().item() < 1e-6, f"{msg}: max_diff={(got_row - ref_row).abs().max().item()}"

        # 3) Explicit </think> linear block [t0, t1, END_ID, a0, a1] matches token-by-token M=1 BITWISE in BF16 (<1e-6 FP32)!
        block_toks = [23, 24, END_ID, 25, 26]
        block_pars = [-1, 0, 1, 2, 3]

        st_blk = rt.new_state(128)
        st_blk._hc_phase_in_think = False
        rt.prompt(st_blk, prompt, head="last")
        st_blk._hc_phase_in_think = True
        st_blk._hc_think_end_id = END_ID
        rb_blk = rt.verify(block_toks, block_pars, st_blk)
        blk_logits = rb_blk["logits"].clone()
        assert rt.plans.last_used == "cascade"

        st_ref = rt.new_state(128)
        st_ref._hc_phase_in_think = False
        rt.prompt(st_ref, prompt, head="last")
        st_ref._hc_phase_in_think = True
        st_ref._hc_think_end_id = END_ID
        ref_rows = []
        for tok in block_toks:
            if tok == END_ID:
                st_ref._hc_phase_in_think = False
            ref_rows.append(rt.decode(tok, st_ref)["logits"][0].clone())
            st_ref.length += 1
        for r in range(len(block_toks)):
            _assert_row_match(blk_logits[r], ref_rows[r], f"</think> linear block row {r} vs M=1 ({dtype})")

        # 4) Branching DFS tree where branch A crosses </think> ([1, 0, 0]) while branch B stays active ([1, 1, 1])!
        tree_toks = [23, END_ID, 25, 24, 27]
        tree_pars = [-1, 0, 1, 0, 3]
        st_tr = rt.new_state(128)
        st_tr._hc_phase_in_think = False
        rt.prompt(st_tr, prompt, head="last")
        st_tr._hc_phase_in_think = True
        st_tr._hc_think_end_id = END_ID
        tree_logits = rt.verify(tree_toks, tree_pars, st_tr)["logits"].clone()

        # Verify branch A ([23, END_ID, 25]) and branch B ([23, 24, 27]) token-by-token
        for branch_rows, branch_seq in (((0, 1, 2), [23, END_ID, 25]), ((0, 3, 4), [23, 24, 27])):
            st_b = rt.new_state(128)
            st_b._hc_phase_in_think = False
            rt.prompt(st_b, prompt, head="last")
            st_b._hc_phase_in_think = True
            st_b._hc_think_end_id = END_ID
            for r_idx, tok in zip(branch_rows, branch_seq):
                if tok == END_ID:
                    st_b._hc_phase_in_think = False
                got_1 = rt.decode(tok, st_b)["logits"][0]
                st_b.length += 1
                _assert_row_match(tree_logits[r_idx], got_1, f"DFS tree row {r_idx} ({dtype})")

        # 5) Multi-token end_text fallback matches token-by-token M=1 bitwise
        et_toks = [23, 81, 82, 25]
        et_pars = [-1, 0, 1, 2]
        st_et = rt.new_state(128)
        st_et._hc_phase_in_think = False
        rt.prompt(st_et, prompt, head="last")
        st_et._hc_phase_in_think = True
        st_et._hc_think_end_id = None
        st_et._hc_think_end_text = (81, 82)
        et_logits = rt.verify(et_toks, et_pars, st_et)["logits"].clone()

        st_et1 = rt.new_state(128)
        st_et1._hc_phase_in_think = False
        rt.prompt(st_et1, prompt, head="last")
        st_et1._hc_phase_in_think = True
        for r_idx, tok in enumerate(et_toks):
            if r_idx >= 2:
                st_et1._hc_phase_in_think = False
            got_1 = rt.decode(tok, st_et1)["logits"][0]
            st_et1.length += 1
            _assert_row_match(et_logits[r_idx], got_1, f"end_text row {r_idx} ({dtype})")


# ------------------------------------------------------------------ Test 4: Multi-lane independent phase & JointServing.forward_tree_multi
def test_multilane_independent_phase_and_joint_serving_mixed_phase():
    raw_stock = _tiny_6layer_raw_config(as_hc_cascade=False)
    cfg_stock = q4_config_from_dict(raw_stock)
    raw_pg = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=True)
    cfg_pg = hc_config_from_dict(raw_pg)
    sc_nz = _make_synthetic_sidecar(cfg_pg.cascade_cfg, seed=71, zero_identity=False)
    sd = _make_tiny_state_dict(cfg_pg, seed=72, dtype=torch.bfloat16)

    m_pg = HCD.describe(cfg_pg, Q4N.host_loaded(cfg_pg, sd, dtype=torch.bfloat16), device="cpu", max_len=128, dtype=torch.bfloat16, sidecar_tensors=sc_nz)
    rt = Runtime(m_pg, "cpu", 128)
    srv0 = JointServing(rt, 128, HCD.FAMILY, cfg_pg)
    HCD.attach_phase_api(srv0)
    srv1, _ = srv0.side_slot(128)

    assert hasattr(srv0, "set_reasoning_phase") and hasattr(srv1, "set_reasoning_phase")

    # Stock reference serving for lane 1 verification
    m_stock = Q4D.describe(cfg_stock, Q4N.host_loaded(cfg_stock, sd, dtype=torch.bfloat16), device="cpu", max_len=128, dtype=torch.bfloat16)
    rt_stock = Runtime(m_stock, "cpu", 128)
    srv_stock = JointServing(rt_stock, 128, Q4D.FAMILY, cfg_stock)

    prompt0 = [10, 21, 5, 42, 17, 3, 88, 19]
    prompt1 = [31, 7, 14, 62, 11, 29, 4, 53, 18]
    blk0 = torch.tensor([23, 24, 90, 25], dtype=torch.long)  # crosses </think>=90 mid-block!
    pars0 = [-1, 0, 1, 2]
    blk1 = torch.tensor([51, 52, 53], dtype=torch.long)
    pars1 = [-1, 0, 1]

    # Prefill all lanes with phase=False
    srv0.set_reasoning_phase(False, end_id=90)
    srv1.set_reasoning_phase(False, end_id=90)
    srv0.forward(torch.tensor(prompt0), 0, prompt=True)
    srv1.forward(torch.tensor(prompt1), 0, prompt=True)
    srv_stock.forward(torch.tensor(prompt1), 0, prompt=True)

    # Mixed-phase joint pass: lane 0 active (in_think=True, end_id=90), lane 1 inactive (in_think=False)
    srv0.set_reasoning_phase(True, end_id=90)
    srv1.set_reasoning_phase(False, end_id=90)
    assert srv0.reasoning_phase is True and srv1.reasoning_phase is False

    lone0 = srv0.forward_tree(blk0, pars0, len(prompt0)).clone()
    lone1 = srv1.forward_tree(blk1, pars1, len(prompt1)).clone()
    stock1 = srv_stock.forward_tree(blk1, pars1, len(prompt1)).clone()
    assert torch.equal(lone1, stock1), "inactive side slot lone verify != stock"

    rt.plans.dispatch_counts["stock"] = 0
    rt.plans.dispatch_counts["cascade"] = 0
    j_lg0, j_lg1 = JointServing.forward_tree_multi([
        (srv0, blk0, pars0, len(prompt0)),
        (srv1, blk1, pars1, len(prompt1)),
    ])
    assert rt.plans.dispatch_counts["cascade"] == 1 and rt.plans.dispatch_counts["stock"] == 0
    assert torch.equal(j_lg0, lone0), "mixed-phase joint lane 0 != lone cascade"
    assert torch.equal(j_lg1, lone1), "mixed-phase joint lane 1 != lone stock"
    assert torch.equal(j_lg1, stock1), "mixed-phase joint lane 1 != stock qwen4_moe"

    # Both lanes inactive (in_think=False): joint pass MUST dispatch `stock` plan (0.00 ms cascade overhead)
    srv0.set_reasoning_phase(False, end_id=90)
    srv1.set_reasoning_phase(False, end_id=90)
    lone0_off = srv0.forward_tree(blk0, pars0, len(prompt0)).clone()
    rt.plans.dispatch_counts["stock"] = 0
    rt.plans.dispatch_counts["cascade"] = 0
    j_off0, j_off1 = JointServing.forward_tree_multi([
        (srv0, blk0, pars0, len(prompt0)),
        (srv1, blk1, pars1, len(prompt1)),
    ])
    assert rt.plans.dispatch_counts["stock"] == 1 and rt.plans.dispatch_counts["cascade"] == 0
    assert torch.equal(j_off0, lone0_off)
    assert torch.equal(j_off1, stock1)


# ------------------------------------------------------------------ Test 5: server/app.py & server/round_runner.py phase hooks
def test_server_and_round_runner_reasoning_phase_hooks(monkeypatch):
    THINK_OPEN, THINK_END, EOS = 89, 90, 96
    VOCAB = 97

    if "engine.model" not in sys.modules:
        try:
            import engine.model  # noqa: F401
        except ModuleNotFoundError:
            stub_model = types.ModuleType("engine.model")
            stub_model.h2d = lambda vals, dtype=torch.long, device="cpu": torch.tensor(vals, dtype=dtype, device=device)
            monkeypatch.setitem(sys.modules, "engine.model", stub_model)

    # 1) _sync_reasoning_phase: safe no-op on engines without set_reasoning_phase
    srv_app._sync_reasoning_phase(object(), True, None)

    # 2) Recording fake engine to verify exact phase transitions across _generate_stream (plain, chain, tree),
    #    _force_close, _context_prefill, _ask_in_place, and round_runner.Runner
    class _PhaseFakeEng:
        max_len = 256
        vocab = VOCAB

        def __init__(self, script_tokens: list[int]):
            self.script = list(script_tokens)
            self.step = 0
            self.phase_log: list[tuple[str, bool, int | None]] = []
            self.reasoning_phase: bool = False
            self.end_id: int | None = None
            self.kv = types.SimpleNamespace(length=0, max_len=256)
            self.hidden_post_norm = torch.zeros(1, 8, 8)
            self.picks = None
            self.tap = None
            self.caps = types.SimpleNamespace(caches=False, side_slots=False, joint_verify=False, joint_plain=False,
                                              side_lane=False, anchor_grid=0, shadow=False, conductor={})

        def set_reasoning_phase(self, active: bool, end_id=HCD._UNSET, end_text=HCD._UNSET):
            self.reasoning_phase = bool(active)
            if end_id is not HCD._UNSET:
                self.end_id = end_id
            self.phase_log.append(("set", self.reasoning_phase, self.end_id))

        def _logits_for(self, tok: int) -> torch.Tensor:
            row = torch.full((VOCAB,), -5.0)
            row[tok] = 10.0
            return row

        def forward(self, ids, start: int, last_only: bool = True, prompt: bool = False):
            T = int(ids.numel())
            self.phase_log.append(("forward", self.reasoning_phase, self.end_id))
            self.kv.length = start + T
            tok = self.script[self.step] if self.step < len(self.script) else EOS
            self.step += 1
            return self._logits_for(tok).view(1, 1, VOCAB)

        def forward_block(self, block, start: int):
            self.phase_log.append(("forward_block", self.reasoning_phase, self.end_id))
            n = int(block.numel())
            rows = []
            for _ in range(n):
                tok = self.script[self.step] if self.step < len(self.script) else EOS
                self.step += 1
                rows.append(self._logits_for(tok))
            self.hidden_post_norm = torch.zeros(1, n, 8)
            return torch.stack(rows, dim=0)

        def rollback_to(self, keep: int):
            self.kv.length += int(keep)

        def forward_tree(self, block, parents, start: int):
            self.phase_log.append(("forward_tree", self.reasoning_phase, self.end_id))
            n = int(block.numel())
            rows = []
            for _ in range(n):
                tok = self.script[self.step] if self.step < len(self.script) else EOS
                self.step += 1
                rows.append(self._logits_for(tok))
            self.hidden_post_norm = torch.zeros(1, n, 8)
            return torch.stack(rows, dim=0)

        def commit_tree(self, path: list):
            self.kv.length += len(path)

        def settle(self):
            pass

        def resume_at(self, n: int):
            self.kv.length = int(n)

        def discard_pending(self):
            pass

        def restart(self):
            self.kv.length = 0

        def reset(self):
            self.restart()

    class _FakeTok:
        unk_token_id = 0
        eos_token_id = EOS
        _sp = {"<think>": THINK_OPEN, "</think>": THINK_END}

        def convert_tokens_to_ids(self, s):
            return self._sp.get(s, -1)

        def __call__(self, text, add_special_tokens=False):
            if text in self._sp:
                ids = [self._sp[text]]
            elif "</think>" in text:
                ids = [THINK_END]
            else:
                ids = [1]
            return types.SimpleNamespace(input_ids=ids)

    fake_tok = _FakeTok()

    saved_state = dict(srv_app.STATE)
    try:
        # 2a) Plain decode with thinking prompt: prefill=False -> decode=True -> after </think> decode=False
        eng_plain = _PhaseFakeEng([11, 12, THINK_END, 21, EOS])
        srv_app.STATE.clear()
        srv_app.STATE.update(
            engine=eng_plain, drafter=None, k=1, tree=False, sampled_tree=False,
            relax=srv_app.Relax(1.0, 1), verbose=False, state_store=None, prefix_cache=False,
            prefix_chunk=0, session_cache=False, tok=fake_tok, device="cpu", max_len=256,
            default_max_tokens=32, model="t", cfg_eos=EOS,
        )
        think_on = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        out_plain = list(srv_app._generate_stream(
            torch.tensor([1, 2, THINK_OPEN], dtype=torch.long), 16, {EOS}, think=think_on,
        ))
        assert out_plain == [11, 12, THINK_END, 21, EOS]
        fwd_phases = [act for ev, act, _ in eng_plain.phase_log if ev == "forward"]
        # prefill -> False; forward(11) -> True; forward(12) -> True; forward(THINK_END) -> False; forward(21) -> False
        assert fwd_phases == [False, True, True, False, False], fwd_phases

        # 2b) Non-thinking prompt: ALWAYS False on prefill & every decode step
        eng_off = _PhaseFakeEng([21, 22, EOS])
        srv_app.STATE["engine"] = eng_off
        think_off = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        out_off = list(srv_app._generate_stream(
            torch.tensor([1, THINK_OPEN, THINK_END, 2], dtype=torch.long), 16, {EOS}, think=think_off,
        ))
        assert out_off == [21, 22, EOS]
        assert all(act is False for ev, act, _ in eng_off.phase_log if ev == "forward")

        # 2c) _force_close: runs forced closing forward with active=False and stays False afterward
        eng_fc = _PhaseFakeEng([11, 12, 13, 21, EOS])
        srv_app.STATE["engine"] = eng_fc
        think_bud = ThinkBudget(fake_tok, budget=2, phrase="</think>")
        out_fc = list(srv_app._generate_stream(
            torch.tensor([1, 2, THINK_OPEN], dtype=torch.long), 16, {EOS}, think=think_bud,
        ))
        assert THINK_END in out_fc and out_fc[-1] == EOS
        assert eng_fc.reasoning_phase is False
        # The forced close forward and the following answer step must both run with active=False
        fc_fwds = [act for ev, act, _ in eng_fc.phase_log if ev == "forward"]
        assert fc_fwds[0] is False and fc_fwds[1] is True and fc_fwds[-1] is False, fc_fwds

        # 2d) _ask_in_place: forces active=False during probe and restores prior active=True in finally!
        eng_probe = _PhaseFakeEng([5])
        eng_probe.set_reasoning_phase(True, end_id=THINK_END)
        real_clone, real_load = srv_app.cache.state_clone, srv_app.cache.state_load
        srv_app.cache.state_clone = lambda _e: {}
        srv_app.cache.state_load = lambda _e, _s: None
        try:
            scores = srv_app._ask_in_place(eng_probe, 0, "cpu", [1, 2], [5, 6])
            assert len(scores) == 2
        finally:
            srv_app.cache.state_clone, srv_app.cache.state_load = real_clone, real_load
        probe_fwds = [act for ev, act, _ in eng_probe.phase_log if ev == "forward"]
        assert probe_fwds == [False]
        assert eng_probe.reasoning_phase is True and eng_probe.end_id == THINK_END

        # 2e) _context_prefill: forces active=False
        eng_cp = _PhaseFakeEng([5])
        eng_cp.set_reasoning_phase(True, end_id=THINK_END)
        srv_app.STATE["engine"] = eng_cp
        srv_app._context_prefill([1, 2, 3], 0, None, None, None)
        assert [act for ev, act, _ in eng_cp.phase_log if ev == "forward"] == [False]
        assert eng_cp.reasoning_phase is False

        # 2f) Tree speculative path in _generate_stream: flips phase False after </think> commits
        from engine.tree import DraftTree

        class _TreeDrafter:
            def __init__(self, plans):
                self._plans = list(plans)
                self._i = 0

            def reset(self):
                pass

            def observe(self, toks):
                pass

            def propose_tree(self, ctx, k, **kw):
                if self._i < len(self._plans):
                    toks, pars = self._plans[self._i]
                    self._i += 1
                    return DraftTree(tokens=list(toks), parents=list(pars))
                return DraftTree(tokens=[int(ctx[-1])], parents=[-1])

        eng_tree = _PhaseFakeEng([11, THINK_END, 21, 22, EOS])
        dr_tree = _TreeDrafter([
            ([11, THINK_END], [-1, 0]),   # round 1: anchor=11 (inside think), draft=THINK_END -> both accepted!
            ([21, 22], [-1, 0]),          # round 2: anchor=21 (answer phase, active=False!)
        ])
        srv_app.STATE.update(engine=eng_tree, drafter=dr_tree, k=2, tree=True)
        think_tr = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        out_tr = list(srv_app._generate_stream(
            torch.tensor([1, 2, THINK_OPEN], dtype=torch.long), 16, {EOS}, think=think_tr,
        ))
        assert THINK_END in out_tr and out_tr[-1] == EOS
        tree_ev = [(ev, act) for ev, act, _ in eng_tree.phase_log if ev in ("forward", "forward_tree")]
        # prefill=False, tree round 1 (in_think)=True, tree round 2 (after </think>)=False
        assert tree_ev[0] == ("forward", False) and tree_ev[1] == ("forward_tree", True) and tree_ev[2] == ("forward_tree", False), tree_ev

        # 2g) Chain speculative path in _generate_stream: flips phase False after </think> commits
        class _ChainDrafter:
            def __init__(self, plans):
                self._plans = list(plans)
                self._i = 0

            def reset(self):
                pass

            def observe(self, toks):
                pass

            def propose(self, ctx, k):
                if self._i < len(self._plans):
                    p = self._plans[self._i]
                    self._i += 1
                    return list(p)
                return []

        eng_chain = _PhaseFakeEng([11, THINK_END, 21, 22, EOS])
        dr_chain = _ChainDrafter([[THINK_END], [22]])
        srv_app.STATE.update(engine=eng_chain, drafter=dr_chain, k=2, tree=False)
        think_ch = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        out_ch = list(srv_app._generate_stream(
            torch.tensor([1, 2, THINK_OPEN], dtype=torch.long), 16, {EOS}, think=think_ch,
        ))
        assert THINK_END in out_ch and out_ch[-1] == EOS
        ch_ev = [(ev, act) for ev, act, _ in eng_chain.phase_log if ev in ("forward", "forward_block")]
        assert ch_ev[0] == ("forward", False) and ch_ev[1] == ("forward_block", True) and ch_ev[2] == ("forward_block", False), ch_ev
        srv_app.STATE.update(drafter=None, k=1, tree=False)

        # 3) round_runner.Runner: independent per-lane set_reasoning_phase in add, _tail, _tail_a, and _plain
        class _DummyDrafter:
            def observe(self, toks):
                pass

        eng_a = _PhaseFakeEng([21, EOS])
        eng_b = _PhaseFakeEng([15, EOS])
        th_a = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        th_a.start([1, THINK_OPEN])
        th_b = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        th_b.start([1, THINK_OPEN])

        def _make_task(slot_idx, eng, th, tok):
            return srv_rr.Task(
                slot=slot_idx, eng=eng, drafter=_DummyDrafter(), sampler=None, pen=None, pstop=None,
                ctx=[1, THINK_OPEN, tok], pos=2, tok=tok, n_out=1, max_new=16, eos={EOS},
                bs=srv_app.BlockStats(), k=2, deadline=0.0, device="cpu", think=th, sup=None,
            )

        t_a = _make_task(0, eng_a, th_a, 11)
        t_b = _make_task(1, eng_b, th_b, 12)

        runner = object.__new__(srv_rr.Runner)
        runner.app = srv_app
        runner.stats = {"plain": 0, "joint": 0, "errors": 0}
        runner._round_tok = 0
        runner._after = lambda _t: None
        runner._next_stop = lambda _t: None
        runner._push = lambda _t, _toks: None

        # Initial sync on both lanes: both active=True with end_id=THINK_END
        runner._sync_reasoning_phase(t_a)
        runner._sync_reasoning_phase(t_b)
        assert eng_a.reasoning_phase is True and eng_a.end_id == THINK_END
        assert eng_b.reasoning_phase is True and eng_b.end_id == THINK_END

        # _tail on lane A emits </think> -> lane A flips False while lane B stays True!
        tree_a = types.SimpleNamespace(tokens=[11, THINK_END], depths=lambda: [0, 1])
        runner._tail(t_a, tree_a, [0, 1], [THINK_END, 21])
        assert eng_a.reasoning_phase is False
        assert eng_b.reasoning_phase is True

        # _tail_a (PIPE=1) on lane B with normal thinking token keeps lane B True; then </think> flips False
        tree_b1 = types.SimpleNamespace(tokens=[12, 13], depths=lambda: [0, 1])
        runner._tail_a(t_b, tree_b1, [0, 1], [13, 14])
        assert eng_b.reasoning_phase is True
        tree_b2 = types.SimpleNamespace(tokens=[14, THINK_END], depths=lambda: [0, 1])
        runner._tail_a(t_b, tree_b2, [0, 1], [THINK_END, 22])
        assert eng_b.reasoning_phase is False

        # _plain step emitting </think> flips phase False immediately
        eng_c = _PhaseFakeEng([THINK_END, 25, EOS])
        th_c = ThinkBudget(fake_tok, budget=0, phrase="</think>")
        th_c.start([1, THINK_OPEN])
        t_c = _make_task(2, eng_c, th_c, 11)
        runner._sync_reasoning_phase(t_c)
        assert eng_c.reasoning_phase is True
        runner._plain(t_c)
        assert eng_c.reasoning_phase is False
    finally:
        srv_app.STATE.clear()
        srv_app.STATE.update(saved_state)


# ------------------------------------------------------------------ Test 6: Arch registry, knobs, bundled load/build, 40L DFlash2 taps, profile & card
def test_arch_registry_knobs_bundled_build_profile_and_dflash2_taps(monkeypatch):
    from safetensors.torch import save_file
    from server import model_card

    # 1) Registry detection: hc_cascade vs stock qwen4_moe vs loop4hc_qwen4_moe
    raw_cond = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=True)
    assert M.architecture(raw_cond).name == "hc_cascade_qwen4_moe"
    raw_causal = dict(raw_cond["text_config"], architectures=["HCCascadeQwen4MoeForCausalLM"],
                      model_type="hc_cascade_qwen4_moe", hc_cascade=raw_cond["hc_cascade"])
    assert M.architecture(raw_causal).name == "hc_cascade_qwen4_moe"
    # Stock Qwen4 config carrying hc_cascade metadata block is detected by HC_ARCH.detect()
    # (and M.architecture matches strictly by architectures / model_type in rank order)
    raw_meta = _tiny_6layer_raw_config(as_hc_cascade=False)
    raw_meta["hc_cascade"] = dict(raw_cond["hc_cascade"])
    assert HC_ARCH.detect(raw_meta) is True
    assert HC_ARCH.ARCH.rank < M.REGISTRY["qwen4_moe"].rank
    # Pure stock Qwen4 config is completely unaffected
    raw_stock = _tiny_6layer_raw_config(as_hc_cascade=False)
    assert M.architecture(raw_stock).name == "qwen4_moe"
    assert HC_ARCH.detect(raw_stock) is False
    # Loop4HC config is completely unaffected
    raw_l4 = _tiny_6layer_raw_config(as_hc_cascade=False)
    raw_l4["architectures"] = ["Loop4HCQwen4MoeForConditionalGeneration"]
    raw_l4["model_type"] = "loop4hc_qwen4_moe"
    raw_l4["loop4hc"] = {"core_start": 2, "core_end": 4, "mixer_layers": [3], "num_passes": 2}
    assert M.architecture(raw_l4).name == "loop4hc_qwen4_moe"

    # 2) Knobs: QWEN38_HCCASCADE_* overrides & validation
    monkeypatch.setenv("QWEN38_HCCASCADE_PHASE_GATED", "0")
    monkeypatch.setenv("QWEN38_HCCASCADE_SIDECAR_PREC", "bf16")
    monkeypatch.setenv("QWEN38_HCCASCADE_ADAPTER_PATH", "none")
    cfg_ov = hc_config_from_dict(raw_cond)
    assert cfg_ov.phase_gated is False
    assert cfg_ov.sidecar_prec == "bf16"
    assert cfg_ov.sidecar_path is None

    monkeypatch.setenv("QWEN38_HCCASCADE_SIDECAR_PREC", "fp8")
    with pytest.raises(ValueError, match="HCCASCADE_SIDECAR_PREC"):
        hc_config_from_dict(raw_cond)
    monkeypatch.delenv("QWEN38_HCCASCADE_PHASE_GATED", raising=False)
    monkeypatch.delenv("QWEN38_HCCASCADE_SIDECAR_PREC", raising=False)
    monkeypatch.delenv("QWEN38_HCCASCADE_ADAPTER_PATH", raising=False)

    # 3) Bundled directory load() + build.build() + attach_phase_api() + sidecar dir detect()
    cfg_base = hc_config_from_dict(raw_cond)
    sd = _make_tiny_state_dict(cfg_base, seed=91, dtype=torch.bfloat16)
    sidecar = _make_synthetic_sidecar(cfg_base.cascade_cfg, seed=92, zero_identity=False)
    with tempfile.TemporaryDirectory() as td:
        hc_dir = os.path.join(td, "hc_cascade")
        os.makedirs(hc_dir, exist_ok=True)
        sc_fp32 = os.path.join(hc_dir, "hc_cascade_v40_qwen4_35b_fp32.safetensors")
        sc_bf16 = os.path.join(hc_dir, "hc_cascade_v40_qwen4_35b_bf16.safetensors")
        save_file(sidecar, sc_fp32, metadata={"version": "v4.0"})
        save_file({k: v.to(torch.bfloat16) for k, v in sidecar.items()}, sc_bf16, metadata={"version": "v4.0"})
        with open(os.path.join(hc_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(raw_cond["hc_cascade"], f)
        save_file(sd, os.path.join(td, "model.safetensors"))

        # Sidecar directory triggers HC_ARCH.detect even with plain qwen4_moe config.json
        assert HC_ARCH.detect(raw_stock, path=td) is True

        with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as f:
            json.dump(raw_cond, f)

        cfg_loaded, loaded, timing = HCD.load(td, device="cpu", log=None)
        assert cfg_loaded.sidecar_path == os.path.abspath(sc_fp32)
        assert loaded.sidecar_tensors is not None and len(loaded.sidecar_tensors) == len(sidecar)
        assert "hc-cascade-v40-pg-fp32" in timing["notes"]

        monkeypatch.setenv("QWEN38_HCCASCADE_SIDECAR_PREC", "bf16")
        cfg_bf16 = M.REGISTRY["hc_cascade_qwen4_moe"].load_config(td)
        assert cfg_bf16.sidecar_path == os.path.abspath(sc_bf16)
        monkeypatch.delenv("QWEN38_HCCASCADE_SIDECAR_PREC", raising=False)

        srv, info = BLD.build(HCD.FAMILY, td, max_len=128, tok=None, log=None, device="cpu", check=True, arch_side_slots=True)
        assert info["self_check"]["ok"], info["self_check"]
        HCD.attach_phase_api(srv)
        assert hasattr(srv, "set_reasoning_phase")
        cm = srv.cost()
        assert cm.section_bytes > 0 and cm.view_bytes_per_token > 0
        assert cm.prefill_tok_s == pytest.approx(HCD.PREFILL_TOK_S_EST)

        # Standalone flat CausalLM config
        with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as f:
            json.dump(raw_causal, f)
        cfg_flat, loaded_flat, _ = HCD.load(td, device="cpu", log=None)
        assert cfg_flat.num_hidden_layers == 6 and loaded_flat.sidecar_tensors is not None

    # 4) 40-layer DFlash2 tap site placement matches Stock qwen4_moe (`[19, 23, 27, 31, 35]` -> site indices 40,48,56,64,72)
    with tempfile.TemporaryDirectory() as df_dir:
        with open(os.path.join(df_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35]}}, f)
        monkeypatch.setenv("QWEN38_QWEN4_DFLASH2_CKPT", df_dir)
        assert Q4D._tap_layers_for_dflash2() == (19, 23, 27, 31, 35)
        monkeypatch.delenv("QWEN38_QWEN4_DFLASH2_CKPT", raising=False)
    assert HCD._profile_of("/models/hc-cascade-v40-qwen4-35b-a3b-nvfp4") == "hc-cascade-v40-qwen4-35b-a3b-nvfp4"

    # 5) Registry model card + ops profile check
    found = model_card.find("hc-cascade-v40-qwen4-35b-a3b-nvfp4")
    assert found is not None and found["model"] == "hc-cascade-qwen4-35b-a3b"
    mc = model_card.card({"pack": "hc-cascade-v40-qwen4-35b-a3b-nvfp4", "max_len": 262144})
    assert mc["model"] == "hc-cascade-qwen4-35b-a3b" and mc["context_length"] == 262144
    prof_path = os.path.join(ROOT, "ops", "profiles", "hc-cascade-v40-qwen4-35b-a3b-nvfp4.env")
    assert os.path.isfile(prof_path)
    out = subprocess.run(
        ["bash", "-c", f'set -a; REPO="{ROOT}"; . "{prof_path}"; echo "$TANDEM_ENGINE_HCCASCADE_PHASE_GATED|$TANDEM_ENGINE_HCCASCADE_SIDECAR_PREC|${{TANDEM_ENGINE_KV_FP8:-0}}|$TANDEM_ENGINE_QWEN4_DFLASH2_CKPT"'],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    parts_env = out.split("|")
    assert parts_env[:3] == ["1", "fp32", "0"] and parts_env[3].endswith("qwen4-35b-a3b-dflash2"), out


# ------------------------------------------------------------------ Test 6b: Standalone adapter over unmodified base
def test_standalone_adapter_on_unmodified_base_detection_profile_and_fetch(monkeypatch):
    """Standalone HC-Cascade v4.0 adapter overlays unmodified Qwen4-MoE base weights via
    `QWEN38_HCCASCADE_ADAPTER_PATH`, leaving stock `qwen4_moe` and all other families untouched."""
    from safetensors.torch import save_file

    raw_stock = _tiny_6layer_raw_config(as_hc_cascade=False)
    assert "hc_cascade" not in raw_stock

    # 1) Stock isolation: unset / empty / disable tokens NEVER dispatch to hc_cascade_qwen4_moe
    monkeypatch.delenv("QWEN38_HCCASCADE_ADAPTER_PATH", raising=False)
    assert M.architecture(raw_stock).name == "qwen4_moe"
    for off_val in ("", "   ", "none", "NONE", "off", "0", "false", "zero"):
        monkeypatch.setenv("QWEN38_HCCASCADE_ADAPTER_PATH", off_val)
        assert M.architecture(raw_stock).name == "qwen4_moe", off_val
        assert HC_ARCH.detect(raw_stock) is False, off_val

    # 2) Active standalone adapter path dispatches unmodified qwen4_moe to hc_cascade_qwen4_moe
    #    while NEVER hijacking loop4hc_qwen4_moe, other families, or unknown architectures.
    monkeypatch.setenv("QWEN38_HCCASCADE_ADAPTER_PATH", "/tmp/hc-cascade-v40-qwen4-35b-a3b")
    assert M.architecture(raw_stock).name == "hc_cascade_qwen4_moe"
    assert HC_ARCH.detect(raw_stock) is True

    raw_l4 = _tiny_6layer_raw_config(as_hc_cascade=False)
    raw_l4["architectures"] = ["Loop4HCQwen4MoeForConditionalGeneration"]
    raw_l4["model_type"] = "loop4hc_qwen4_moe"
    raw_l4["loop4hc"] = {"core_start": 2, "core_end": 4, "mixer_layers": [3], "num_passes": 2}
    assert M.architecture(raw_l4).name == "loop4hc_qwen4_moe"
    assert HC_ARCH.detect(raw_l4) is False

    raw_other_q35 = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}
    assert M.architecture(raw_other_q35).name == "qwen3_5"
    assert HC_ARCH.detect(raw_other_q35) is False

    raw_other_mc5 = {"architectures": ["MiniCPM5MoeForCausalLM"], "model_type": "minicpm5_moe"}
    assert M.architecture(raw_other_mc5).name == "minicpm5_moe"
    assert HC_ARCH.detect(raw_other_mc5) is False

    raw_unknown = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
    assert HC_ARCH.detect(raw_unknown) is False
    with pytest.raises(ValueError):
        M.architecture(raw_unknown)

    # 3) End-to-end load + build from unmodified base dir + SEPARATE adapter dir (flat config.json)
    custom_adapter_meta = {
        "version": "hc-cascade-v4.0",
        "base_model_id": "Qwen/Qwen4-35B-A3B",
        "num_hidden_layers": 6,
        "hidden_size": 64,
        "hc_count": 4,
        "num_experts": 8,
        "top_k": 2,
        "router_refine_start": 1,
        "router_refine_end": 5,
        "router_refine_rank": 6,
        "router_max_logit_delta": 1.75,
        "hop2_start": 2,
        "hop2_end": 5,
        "hop2_query_rank": 10,
        "hop2_router_rank": 6,
        "hop2_out_rank": 8,
        "hop2_u_gate_bias": -2.0,
        "hop2_gate_init": 0.45,
        "hop2_target_lanes": [2, 3],
        "phase_gated": False,
        "rms_eps": 1e-6,
    }
    ccfg_custom = HCCascadeV4Config.from_dict(custom_adapter_meta)
    base_cfg = q4_config_from_dict(raw_stock)
    base_sd = _make_tiny_state_dict(base_cfg, seed=131, dtype=torch.bfloat16)
    sidecar = _make_synthetic_sidecar(ccfg_custom, seed=132, zero_identity=False)

    with tempfile.TemporaryDirectory() as td:
        base_dir = os.path.join(td, "qwen4-35b-a3b-nvfp4")
        adapter_dir = os.path.join(td, "hc-cascade-v40-qwen4-35b-a3b")
        os.makedirs(base_dir)
        os.makedirs(adapter_dir)
        with open(os.path.join(base_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(raw_stock, f)
        save_file(base_sd, os.path.join(base_dir, "model.safetensors"))

        sc_fp32 = os.path.join(adapter_dir, "hc_cascade_v40_qwen4_35b_fp32.safetensors")
        save_file(sidecar, sc_fp32, metadata={"version": "hc-cascade-v4.0"})
        with open(os.path.join(adapter_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(custom_adapter_meta, f)

        monkeypatch.setenv("QWEN38_HCCASCADE_ADAPTER_PATH", adapter_dir)
        monkeypatch.delenv("QWEN38_HCCASCADE_PHASE_GATED", raising=False)
        monkeypatch.delenv("QWEN38_HCCASCADE_SIDECAR_PREC", raising=False)

        with open(os.path.join(base_dir, "config.json"), encoding="utf-8") as f:
            arch = M.architecture(json.load(f))
        assert arch.name == "hc_cascade_qwen4_moe"
        assert HC_ARCH.detect(base_dir) is True

        cfg_loaded, loaded, timing = HCD.load(base_dir, device="cpu", log=None)
        assert cfg_loaded.sidecar_path == os.path.abspath(sc_fp32)
        assert cfg_loaded.explicit_sidecar is True
        assert cfg_loaded.router_refine_start == 1 and cfg_loaded.router_refine_end == 5
        assert cfg_loaded.router_refine_rank == 6
        assert cfg_loaded.router_max_logit_delta == pytest.approx(1.75)
        assert cfg_loaded.hop2_start == 2 and cfg_loaded.hop2_end == 5
        assert cfg_loaded.hop2_query_rank == 10 and cfg_loaded.hop2_router_rank == 6 and cfg_loaded.hop2_out_rank == 8
        assert cfg_loaded.phase_gated is False
        assert loaded.sidecar_tensors is not None and len(loaded.sidecar_tensors) == len(sidecar)
        assert "hc-cascade-v40-uni-fp32" in timing["notes"]

        # Env override takes precedence over adapter config.json
        monkeypatch.setenv("QWEN38_HCCASCADE_PHASE_GATED", "1")
        cfg_pg_env = M.REGISTRY["hc_cascade_qwen4_moe"].load_config(base_dir)
        assert cfg_pg_env.phase_gated is True

        srv, info = BLD.build(HCD.FAMILY, base_dir, max_len=128, tok=None, log=None, device="cpu", check=True, arch_side_slots=True)
        assert info["self_check"]["ok"], info["self_check"]

        # Explicit sidecar's config.json takes precedence over a stale <base_dir>/hc_cascade/config.json
        stale_hc_dir = os.path.join(base_dir, "hc_cascade")
        os.makedirs(stale_hc_dir, exist_ok=True)
        with open(os.path.join(stale_hc_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"router_refine_start": 3, "router_refine_end": 6, "router_refine_rank": 4, "phase_gated": True}, f)
        monkeypatch.delenv("QWEN38_HCCASCADE_PHASE_GATED", raising=False)
        cfg_override = M.REGISTRY["hc_cascade_qwen4_moe"].load_config(base_dir)
        assert cfg_override.router_refine_start == 1 and cfg_override.router_refine_end == 5
        assert cfg_override.router_refine_rank == 6 and cfg_override.phase_gated is False
        os.remove(os.path.join(stale_hc_dir, "config.json"))
        os.rmdir(stale_hc_dir)

        # Switching back (unsetting env) leaves the unmodified base_dir strictly stock qwen4_moe
        monkeypatch.delenv("QWEN38_HCCASCADE_ADAPTER_PATH", raising=False)
        monkeypatch.delenv("QWEN38_HCCASCADE_PHASE_GATED", raising=False)
        with open(os.path.join(base_dir, "config.json"), encoding="utf-8") as f:
            assert M.architecture(json.load(f)).name == "qwen4_moe"
        assert HC_ARCH.detect(base_dir) is False

    # 4) _profile_of resolves StairCut profile accurately for base dirs, HF snapshots, and basename precedence
    for p in (
        "/models/qwen4-35b-a3b-nvfp4",
        "/models/hc-cascade-v40-qwen4-35b-a3b-nvfp4",
        "/cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7",
    ):
        assert HCD._profile_of(p) == "hc-cascade-v40-qwen4-35b-a3b-nvfp4", p
    assert HCD._profile_of("/tmp/nvfp4-experiments/qwen4-35b-a3b-fp8") == "hc-cascade-v40-qwen4-35b-a3b-fp8"
    assert HCD._profile_of("/tmp/fp8-experiments/qwen4-35b-a3b-nvfp4") == "hc-cascade-v40-qwen4-35b-a3b-nvfp4"
    assert HCD._profile_of("/cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/abcdef01") == "hc-cascade-v40-qwen4-35b-a3b-fp8"

    # 5) ops/profiles wiring & switch-back isolation (hc-cascade -> stock qwen4 unsets adapter env)
    hc_prof = os.path.join(ROOT, "ops", "profiles", "hc-cascade-v40-qwen4-35b-a3b-nvfp4.env")
    q4_prof = os.path.join(ROOT, "ops", "profiles", "qwen4-35b-a3b-nvfp4.env")
    hc_env = subprocess.run(
        [
            "bash", "-c",
            f'set -a; REPO="{ROOT}"; . "{hc_prof}"; '
            'printf "%s|%s|%s|%s|%s|%s" '
            '"$QSE_WEIGHTS_HF" "$QSE_WEIGHTS_REVISION" "$QSE_WEIGHTS_GB" '
            '"$QSE_WEIGHTS_DIR" "$TANDEM_ENGINE_HCCASCADE_ADAPTER_PATH" "$QSE_ASSETS"',
        ],
        capture_output=True, text=True, check=True,
    ).stdout.split("|")
    assert hc_env[0] == "RadixArk/Qwen4-35B-A3B-NVFP4"
    assert hc_env[1] == "7d83fac3c8f038eebf69d6373e332853fb5001a7"
    assert hc_env[2] == "46.92"
    assert hc_env[3].endswith("/models/qwen4-35b-a3b-nvfp4")
    assert hc_env[4].endswith("/models/hc-cascade-v40-qwen4-35b-a3b")
    assert hc_env[3] != hc_env[4]
    assert "qwen4-35b-a3b-dflash2/model.safetensors" in hc_env[5]
    assert "hc-cascade-v40-qwen4-35b-a3b/hc_cascade_v40_qwen4_35b_fp32.safetensors" in hc_env[5]
    assert "hc-cascade-v40-qwen4-35b-a3b/config.json" in hc_env[5]

    back_env = subprocess.run(
        [
            "bash", "-c",
            f'set -a; REPO="{ROOT}"; . "{hc_prof}"; . "{q4_prof}"; '
            'printf "%s|%s|%s" "${TANDEM_ENGINE_HCCASCADE_ADAPTER_PATH:-<unset>}" '
            '"${TANDEM_ENGINE_HCCASCADE_PHASE_GATED:-<unset>}" "${TANDEM_ENGINE_HCCASCADE_SIDECAR_PREC:-<unset>}"',
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    assert back_env == "<unset>|<unset>|<unset>", back_env

    # 6) Offline ops/fetch_weights.py asset resolution for hc-cascade-v40-qwen4-35b-a3b-nvfp4
    fw_spec = importlib.util.spec_from_file_location("fetch_weights_test_mod", os.path.join(ROOT, "ops", "fetch_weights.py"))
    fw_mod = importlib.util.module_from_spec(fw_spec)
    assert fw_spec.loader is not None
    fw_spec.loader.exec_module(fw_mod)

    seen_calls: list[tuple[str, str | None]] = []

    def _fake_hub_files(repo: str, revision: str | None = None) -> dict:
        seen_calls.append((repo, revision))
        if repo == "0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B":
            return {
                "repo": repo,
                "revision": revision,
                "commit": "445767e42f985083fe0c93cc6f18ea0165af96de",
                "files": {
                    "config.json": {"size": 489, "sha256": None},
                    "hc_cascade_v40_qwen4_35b_fp32.safetensors": {
                        "size": 76371848,
                        "sha256": "b2db284ee9b6d141d31fdb736df7f5498f96a9061365a9e4f2cdba25a90b4d17",
                    },
                    "hc_cascade_v40_qwen4_35b_fp32.json": {"size": 489, "sha256": None},
                },
            }
        if repo == "RadixArk/Qwen4-35B-A3B-Dflash2":
            return {
                "repo": repo,
                "revision": revision,
                "commit": "dflash2mockcommit",
                "files": {
                    "config.json": {"size": 1024, "sha256": None},
                    "model.safetensors": {"size": 790_000_000, "sha256": "deadbeef" * 8},
                },
            }
        raise AssertionError(f"unexpected HF repo queried: {repo!r}")

    with tempfile.TemporaryDirectory() as fake_home:
        monkeypatch.setenv("HOME", fake_home)
        monkeypatch.setattr(fw_mod, "hub_files", _fake_hub_files)
        rc = fw_mod.assets("hc-cascade-v40-qwen4-35b-a3b-nvfp4", ROOT, dry_run=True, margin_gb=0.0)
        assert rc == 0
    assert seen_calls == [
        ("0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B", "445767e42f985083fe0c93cc6f18ea0165af96de"),
        ("RadixArk/Qwen4-35B-A3B-Dflash2", None),
    ], seen_calls


# ------------------------------------------------------------------ Test 7: CUDA / Triton row-invariance & Dual-Plan CUDA Graphs (Spark GPU)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton GPU — run on Spark")
def test_cuda_triton_row_invariance_and_dual_plan_cudagraphs():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/Triton GPU — run on Spark")
    from engine.methods.passes.graphs import GraphCache
    from engine.models.graph_set import GraphSet

    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(404)

    # 1) Direct Triton pure-FP32 row-invariant kernels: M=1 vs M=2, 4, 8, 16, 32 bitwise torch.equal
    x_mm = _rand((32, 8192), g, 0.3, torch.float32).to(dev)
    w_mm = _rand((8192, 64), g, 0.1, torch.float32).to(dev)
    ref_mm = torch.cat([CS._row_invariant_fp32_mm(x_mm[i:i + 1], w_mm) for i in range(32)], dim=0)
    for m in (2, 4, 8, 16, 32):
        assert torch.equal(CS._row_invariant_fp32_mm(x_mm[:m], w_mm), ref_mm[:m]), f"Triton fp32_mm failed at M={m}"

    x_rn = _rand((32, 4, 2048), g, 0.4, torch.bfloat16).to(dev)
    ref_rn = torch.cat([CS._row_invariant_unweighted_rmsnorm_fp32(x_rn[i:i + 1]) for i in range(32)], dim=0)
    for m in (2, 4, 8, 16, 32):
        assert torch.equal(CS._row_invariant_unweighted_rmsnorm_fp32(x_rn[:m]), ref_rn[:m]), f"Triton rmsnorm failed at M={m}"

    lg_sm = _rand((32, 256), g, 1.0, torch.float32).to(dev)
    r_ids, r_wts = zip(*[CS._row_invariant_softmax_topk_fp32(lg_sm[i:i + 1], 8, round_w_dtype=torch.bfloat16) for i in range(32)])
    ref_ids, ref_wts = torch.cat(r_ids, dim=0), torch.cat(r_wts, dim=0)
    for m in (2, 4, 8, 16, 32):
        gi, gw = CS._row_invariant_softmax_topk_fp32(lg_sm[:m], 8, round_w_dtype=torch.bfloat16)
        assert torch.equal(gi, ref_ids[:m]) and torch.equal(gw, ref_wts[:m]), f"Triton softmax_topk failed at M={m}"

    # 2) Full 6-layer NVFP4 dual-plan CUDA Graph capture & replay on ONE shared GraphCache (stock + cascade)
    raw_pg = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=True)
    # Use SM121a kernel-valid dims (R % 32 == 0, GDN K=V=128, QSA D=256, indexer D=128, NVFP4 I=512, top_k=8)
    tc = raw_pg["text_config"]
    tc["hidden_size"] = 256
    tc["hc_lowrank"] = 32
    tc["head_dim"] = 256
    tc["indexer_head_dim"] = 128
    tc["linear_key_head_dim"] = 128
    tc["linear_value_head_dim"] = 128
    tc["ple_embed_dim"] = 256
    tc["num_experts"] = 16
    tc["num_experts_per_tok"] = 8
    tc["moe_intermediate_size"] = 512
    tc["shared_expert_intermediate_size"] = 256
    raw_pg["hc_cascade"]["hidden_size"] = 256
    raw_pg["hc_cascade"]["num_experts"] = 16
    raw_pg["hc_cascade"]["top_k"] = 8
    cfg_pg = hc_config_from_dict(raw_pg)
    sd = {k: v.to(dev) for k, v in _make_tiny_state_dict(cfg_pg, seed=61, dtype=torch.bfloat16).items()}
    sc = _make_synthetic_sidecar(cfg_pg.cascade_cfg, seed=62, zero_identity=False)
    m_pg = HCD.describe(
        cfg_pg,
        Q4N.host_loaded(cfg_pg, sd, dtype=torch.bfloat16, experts_fmt="nvfp4"),
        device="cuda",
        max_len=128,
        dtype=torch.bfloat16,
        sidecar_tensors=sc,
    )
    rt = Runtime(m_pg, "cuda", 128)
    HCD.attach_dual_plan(rt)

    gc = GraphCache(GraphSet(), warmups=1)
    st = rt.new_state(128)
    prompt = [10, 21, 5, 42, 17, 3, 88, 19]
    st._hc_phase_in_think = False
    rt.prompt(st, prompt, head="last")

    # Capture & replay both stock (active=False) and cascade (active=True) at M=4 on the same GraphCache
    blk = [23, 24, 90, 25]
    pars = [-1, 0, 1, 2]
    st._hc_phase_in_think = False
    eager_stock = rt.verify(blk, pars, st, key=4, graphs=None)["logits"].clone()
    st._hc_phase_in_think = True
    st._hc_think_end_id = 90
    eager_casc = rt.verify(blk, pars, st, key=4, graphs=None)["logits"].clone()
    assert not torch.equal(eager_stock, eager_casc)

    for _ in range(3):
        st._hc_phase_in_think = False
        g_stock = rt.verify(blk, pars, st, key=4, graphs=gc)["logits"].clone()
        st._hc_phase_in_think = True
        g_casc = rt.verify(blk, pars, st, key=4, graphs=gc)["logits"].clone()
        assert torch.equal(g_stock, eager_stock)
        assert torch.equal(g_casc, eager_casc)
    assert len(gc.graphs) >= 2, "stock and cascade plans must namespace distinct CUDA graphs via plan.digest()"
    gc.drop()

    # 3) Multi-lane joint CUDA Graph `cls` transition regression (`cls=(0, 1024)` -> `(1024, 1024)` -> replay `(0, 1024)`)
    # Verifies `_MonotonicMultiEntPool` assigns capture-unique slots and never aliases G1/G2 `GraphSet.pool()` pointers.
    raw_ml = _tiny_6layer_raw_config(as_hc_cascade=True, phase_gated=True)
    tc_ml = raw_ml["text_config"]
    tc_ml["hidden_size"] = 256
    tc_ml["hc_lowrank"] = 32
    tc_ml["head_dim"] = 256
    tc_ml["indexer_head_dim"] = 128
    tc_ml["indexer_budget"] = 2048  # top_blocks=512 (SK.qsa_select TOPK=512) -> cls=0 for n<=2048, cls=1024 for n>2048
    tc_ml["linear_key_head_dim"] = 128
    tc_ml["linear_value_head_dim"] = 128
    tc_ml["ple_embed_dim"] = 256
    tc_ml["num_experts"] = 16
    tc_ml["num_experts_per_tok"] = 8
    tc_ml["moe_intermediate_size"] = 512
    tc_ml["shared_expert_intermediate_size"] = 256
    raw_ml["hc_cascade"]["hidden_size"] = 256
    raw_ml["hc_cascade"]["num_experts"] = 16
    raw_ml["hc_cascade"]["top_k"] = 8
    cfg_ml = hc_config_from_dict(raw_ml)
    sd_ml = {k: v.to(dev) for k, v in _make_tiny_state_dict(cfg_ml, seed=71, dtype=torch.bfloat16).items()}
    sc_ml = _make_synthetic_sidecar(cfg_ml.cascade_cfg, seed=72, zero_identity=False)
    m_ml = HCD.describe(
        cfg_ml,
        Q4N.host_loaded(cfg_ml, sd_ml, dtype=torch.bfloat16, experts_fmt="nvfp4"),
        device="cuda",
        max_len=2560,
        dtype=torch.bfloat16,
        sidecar_tensors=sc_ml,
    )
    rt_ml = Runtime(m_ml, "cuda", 2560)
    HCD.attach_dual_plan(rt_ml)
    jgc = GraphCache(GraphSet(), warmups=0, max_graphs=64)
    jgc.add_on_drop(Q4D.reset_multi_pools)
    HCD._harden_multi_pools(257)

    st0 = rt_ml.new_state(2560)
    st1 = rt_ml.new_state(2560)
    st0._hc_phase_in_think = False
    st1._hc_phase_in_think = False
    p_short = [10, 21, 5, 42, 17, 3, 88, 19]
    p_long = [11 + (i * 7) % 90 for i in range(2064)]
    rt_ml.prompt(st0, p_short, head="last")
    rt_ml.prompt(st1, p_long, head="last")
    st0._hc_phase_in_think = True
    st1._hc_phase_in_think = True

    blk0, blk1 = [23, 24, 25, 26], [31, 32, 33, 34]
    pars = [-1, 0, 1, 2]

    def _run_joint(graphs_arg):
        parts = [
            rt_ml.stage(st0, blk0, pars, key=("ml0", 4)),
            rt_ml.stage(st1, blk1, pars, key=("ml1", 4)),
        ]
        rt_ml.rows(parts, write=False, graphs=graphs_arg)
        rt_ml._sync()
        return [p.rb["logits"][:4].clone() for p in parts], [dict(p.cls) for p in parts]

    # Step A: capture G1 at cls=(0, 1024)
    eager_g1, cls_g1 = _run_joint(None)
    assert cls_g1[0]["qsa"] == 0 and cls_g1[1]["qsa"] == 1024, cls_g1
    cap_g1, _ = _run_joint(jgc)
    assert torch.equal(cap_g1[0], eager_g1[0]) and torch.equal(cap_g1[1], eager_g1[1])

    # Step B: advance st0 past 2048 tokens -> capture G2 at cls=(1024, 1024) (same states/M/slots, different cls!)
    st0._hc_phase_in_think = False
    rt_ml.prompt(st0, [50 + (i % 40) for i in range(2056)], head="last")
    st0._hc_phase_in_think = True
    eager_g2, cls_g2 = _run_joint(None)
    assert cls_g2[0]["qsa"] == 1024 and cls_g2[1]["qsa"] == 1024, cls_g2
    cap_g2, _ = _run_joint(jgc)
    assert torch.equal(cap_g2[0], eager_g2[0]) and torch.equal(cap_g2[1], eager_g2[1])
    assert len(jgc.graphs) == 2

    # Step C: reset st0 back to cls=0 -> replay still-live G1; must remain finite & bitwise equal to eager!
    st0.reset_inplace()
    st0._hc_phase_in_think = False
    rt_ml.prompt(st0, p_short, head="last")
    st0._hc_phase_in_think = True
    eager_g1_again, cls_g1_again = _run_joint(None)
    assert cls_g1_again[0]["qsa"] == 0 and cls_g1_again[1]["qsa"] == 1024
    replay_g1, _ = _run_joint(jgc)
    assert len(jgc.graphs) == 2, "must replay cached G1 rather than recapping"
    assert torch.isfinite(replay_g1[0]).all() and torch.isfinite(replay_g1[1]).all()
    assert torch.equal(replay_g1[0], eager_g1_again[0]) and torch.equal(replay_g1[1], eager_g1_again[1])
    jgc.drop()
    assert all(p._next_cap == 1 for p in list(Q4D._MULTI_POOLS))


if __name__ == "__main__":
    import scriptmode
    scriptmode.run(globals())
