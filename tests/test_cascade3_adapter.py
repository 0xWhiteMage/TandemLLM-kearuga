"""CPU parity, routing isolation, poisoned-tail padding, router/seam, and loader tests for Cascade-3."""

from __future__ import annotations

import json
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.methods.formats.base import Format, Product  # noqa: E402
from engine.methods.ops.base import Props  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.mix_mamba2 import MixMamba2, ssd_chunked  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.models import REGISTRY, architecture  # noqa: E402
from engine.models.cascade3.config import Cascade3Config, config_from_dict, load_cascade3_config  # noqa: E402
from engine.models.cascade3.describe import BLOCK_ROWS, CAPS, describe, manifest  # noqa: E402
from engine.models.cascade3.exl3_format import MUL1, Cascade3Exl3Format, Cascade3Exl3Weight  # noqa: E402
from engine.models.cascade3.load import LoadedCascade3, load_cascade3_weights  # noqa: E402
from engine.models.cascade3.moe import (  # noqa: E402
    Cascade3Exl3Relu2Bank,
    Cascade3PlainRelu2Bank,
    add2,
    rmsnorm_cascade3,
    route_select_cascade3,
)
from engine.models.cascade3.spec import DEFAULT_CARD_SAMPLING, SERVE_SPEC  # noqa: E402
from engine.models.cascade3.tokenizer import Cascade3Tokenizer, split_reasoning_fallback  # noqa: E402
from tools import exl3_linear as X  # noqa: E402


# ------------------------------------------------------------------ Helpers: Synthetic Model & HF Oracle
def _tiny_raw_config(*, marked: bool = True, pattern: str = "ME*") -> dict:
    cfg = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "vocab_size": 512,
        "hidden_size": 256,
        "num_hidden_layers": len(pattern),
        "hybrid_override_pattern": pattern,
        "mamba_num_heads": 4,
        "mamba_head_dim": 32,
        "ssm_state_size": 16,
        "n_groups": 2,
        "conv_kernel": 4,
        "chunk_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 192,
        "moe_shared_expert_intermediate_size": 384,
        "routed_scaling_factor": 2.5,
        "layer_norm_epsilon": 1e-5,
        "norm_eps": 1e-5,
        "max_position_embeddings": 4096,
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
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 11,
        "pad_token_id": 0,
    }
    if marked:
        cfg["tandem_adapter"] = "cascade3"
        cfg["tandem_adapter_version"] = "1"
        cfg["tandem_source_revision"] = "test-rev"
    return cfg


def _build_synthetic_bf16_tensors(cfg: Cascade3Config, seed: int = 42) -> dict[str, torch.Tensor]:
    """Build deterministic BF16 + FP32 checkpoint tensors with `backbone.` prefixes."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rand_bf16(shape, scale=0.05):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16)

    def rand_norm(dim):
        return (1.0 + 0.1 * torch.randn((dim,), generator=g, dtype=torch.float32)).to(torch.bfloat16)

    H = cfg.hidden_size
    tensors: dict[str, torch.Tensor] = {
        "backbone.embeddings.weight": rand_bf16((cfg.vocab_size, H), 0.1),
        "backbone.norm_f.weight": rand_norm(H),
        "lm_head.weight": rand_bf16((cfg.vocab_size, H), 0.05),
    }
    for li, lt in enumerate(cfg.layer_types):
        lp = f"backbone.layers.{li}."
        m = lp + "mixer."
        tensors[lp + "norm.weight"] = rand_norm(H)
        if lt == "mamba":
            tensors[m + "in_proj.weight"] = rand_bf16((cfg.in_proj_dim, H), 0.06)
            tensors[m + "out_proj.weight"] = rand_bf16((H, cfg.intermediate), 0.06)
            tensors[m + "conv1d.weight"] = rand_bf16((cfg.conv_dim, 1, cfg.conv_kernel), 0.15)
            tensors[m + "conv1d.bias"] = rand_bf16((cfg.conv_dim,), 0.05)
            tensors[m + "A_log"] = (torch.randn((cfg.mamba_num_heads,), generator=g) * 0.5 - 1.0).to(torch.float32)
            tensors[m + "dt_bias"] = (torch.randn((cfg.mamba_num_heads,), generator=g) * 0.3 - 1.5).to(torch.float32)
            tensors[m + "D"] = (torch.randn((cfg.mamba_num_heads,), generator=g) * 0.2 + 1.0).to(torch.float32)
            tensors[m + "norm.weight"] = rand_norm(cfg.intermediate)
        elif lt == "attention":
            tensors[m + "q_proj.weight"] = rand_bf16((cfg.q_dim, H), 0.06)
            tensors[m + "k_proj.weight"] = rand_bf16((cfg.kv_dim, H), 0.06)
            tensors[m + "v_proj.weight"] = rand_bf16((cfg.kv_dim, H), 0.06)
            tensors[m + "o_proj.weight"] = rand_bf16((H, cfg.q_dim), 0.06)
        elif lt == "moe":
            tensors[m + "gate.weight"] = (torch.randn((cfg.n_routed_experts, H), generator=g) * 0.1).to(torch.float32)
            tensors[m + "gate.e_score_correction_bias"] = (
                torch.randn((cfg.n_routed_experts,), generator=g) * 0.05
            ).to(torch.float32)
            tensors[m + "shared_experts.up_proj.weight"] = rand_bf16((cfg.moe_shared_expert_intermediate_size, H), 0.05)
            tensors[m + "shared_experts.down_proj.weight"] = rand_bf16((H, cfg.moe_shared_expert_intermediate_size), 0.05)
            for e in range(cfg.n_routed_experts):
                tensors[m + f"experts.{e}.up_proj.weight"] = rand_bf16((cfg.moe_intermediate_size, H), 0.05)
                tensors[m + f"experts.{e}.down_proj.weight"] = rand_bf16((H, cfg.moe_intermediate_size), 0.05)
    return tensors


def _save_synthetic_checkpoint(tmp_path, raw_cfg: dict, tensors: dict[str, torch.Tensor]) -> str:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    with open(ckpt / "config.json", "w", encoding="utf-8") as f:
        json.dump(raw_cfg, f)
    with open(ckpt / "generation_config.json", "w", encoding="utf-8") as f:
        json.dump({"bos_token_id": 1, "eos_token_id": [2, 11], "pad_token_id": 0}, f)
    save_file(tensors, str(ckpt / "model.safetensors"))
    return str(ckpt)


def _hf_oracle_forward(cfg: Cascade3Config, raw_w: dict[str, torch.Tensor], tokens: list[int]) -> dict:
    """Independent pure-PyTorch HF `NemotronHForCausalLM` oracle forward pass on raw `backbone.*` weights."""
    tok_t = torch.tensor(tokens, dtype=torch.long)
    T = len(tokens)
    eps = cfg.layer_norm_epsilon

    def rms(x, w):
        xf = x.float()
        return (w.float() * (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps))).to(torch.bfloat16)

    h = raw_w["backbone.embeddings.weight"][tok_t].to(torch.bfloat16)
    mamba_S = {}
    mamba_conv = {}
    kv_cache = {}

    for li, lt in enumerate(cfg.layer_types):
        lp = f"backbone.layers.{li}."
        m = lp + "mixer."
        n = rms(h, raw_w[lp + "norm.weight"])

        if lt == "mamba":
            I = cfg.intermediate
            CD = cfg.conv_dim
            Hh = cfg.mamba_num_heads
            D = cfg.mamba_head_dim
            N = cfg.ssm_state_size
            G = cfg.n_groups
            rep = Hh // G
            S_taps = cfg.conv_state_len

            proj = F.linear(n.float(), raw_w[m + "in_proj.weight"].float()).to(torch.bfloat16)
            z = proj[:, :I]
            xbc_raw = proj[:, I : I + CD]
            dt_raw = proj[:, I + CD : I + CD + Hh]

            wc = raw_w[m + "conv1d.weight"].reshape(CD, cfg.conv_kernel).float()
            cb = raw_w[m + "conv1d.bias"].float()
            conv_st = torch.zeros((CD, S_taps), dtype=torch.bfloat16)
            win = torch.cat([conv_st, xbc_raw.transpose(0, 1)], dim=1)
            conv_out = F.conv1d(win.float().unsqueeze(0), wc.unsqueeze(1), cb, groups=CD)[0].transpose(0, 1)
            xbc_act = F.silu(conv_out).to(torch.bfloat16)
            mamba_conv[li] = win[:, -S_taps:].unsqueeze(0).clone()

            A = -torch.exp(raw_w[m + "A_log"].float())
            dt_bias = raw_w[m + "dt_bias"].float()
            d_skip = raw_w[m + "D"].float()
            dt = F.softplus(dt_raw.float() + dt_bias)

            S = torch.zeros((Hh, D, N), dtype=torch.float32)
            ys = []
            for t in range(T):
                x_t = xbc_act[t, :I].float().view(Hh, D)
                B_t = xbc_act[t, I : I + G * N].float().view(G, N).repeat_interleave(rep, dim=0)
                C_t = xbc_act[t, I + G * N :].float().view(G, N).repeat_interleave(rep, dim=0)
                dA = torch.exp(dt[t] * A)
                S = S * dA[:, None, None] + (dt[t][:, None] * x_t)[:, :, None] * B_t[:, None, :]
                y_t = ((S * C_t[:, None, :]).sum(dim=-1) + d_skip[:, None] * x_t).to(torch.bfloat16)
                ys.append(y_t.reshape(I))
            mamba_S[li] = S.unsqueeze(0).clone()
            y = torch.stack(ys, dim=0)

            xg = y.float() * F.silu(z.float())
            xg_grp = xg.view(T, G, -1)
            xg_norm = (xg_grp * torch.rsqrt(xg_grp.pow(2).mean(dim=-1, keepdim=True) + eps)).view(T, I)
            g = (xg_norm * raw_w[m + "norm.weight"].float()).to(torch.bfloat16)
            out = F.linear(g.float(), raw_w[m + "out_proj.weight"].float()).to(torch.bfloat16)
            h = (h.float() + out.float()).to(torch.bfloat16)

        elif lt == "attention":
            Hq, Hk, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            rep = Hq // Hk
            q = F.linear(n.float(), raw_w[m + "q_proj.weight"].float()).to(torch.bfloat16).view(T, Hq, D)
            k = F.linear(n.float(), raw_w[m + "k_proj.weight"].float()).to(torch.bfloat16).view(T, Hk, D)
            v = F.linear(n.float(), raw_w[m + "v_proj.weight"].float()).to(torch.bfloat16).view(T, Hk, D)
            kv_cache[li] = (k.transpose(0, 1).clone(), v.transpose(0, 1).clone())

            k_rep = k.transpose(0, 1).repeat_interleave(rep, dim=0).float()  # [Hq, T, D]
            v_rep = v.transpose(0, 1).repeat_interleave(rep, dim=0).float()
            q_h = q.transpose(0, 1).float()
            scores = torch.matmul(q_h, k_rep.transpose(-1, -2)) * (D ** -0.5)
            mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            o = torch.matmul(probs, v_rep).transpose(0, 1).reshape(T, Hq * D).to(torch.bfloat16)
            out = F.linear(o.float(), raw_w[m + "o_proj.weight"].float()).to(torch.bfloat16)
            h = (h.float() + out.float()).to(torch.bfloat16)

        elif lt == "moe":
            logits_r = F.linear(n.float(), raw_w[m + "gate.weight"].float())
            scores_r = torch.sigmoid(logits_r)
            sel_r = scores_r + raw_w[m + "gate.e_score_correction_bias"].float()
            ids = torch.sort(sel_r, dim=-1, descending=True, stable=True).indices[:, : cfg.num_experts_per_tok]
            wts = torch.gather(scores_r, 1, ids)
            wts = (wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)) * cfg.routed_scaling_factor

            routed_acc = torch.zeros((T, cfg.hidden_size), dtype=torch.float32)
            for t in range(T):
                for s_i in range(cfg.num_experts_per_tok):
                    e = int(ids[t, s_i].item())
                    u = F.linear(n[t : t + 1].float(), raw_w[m + f"experts.{e}.up_proj.weight"].float()).to(torch.bfloat16)
                    a = F.relu(u.float()).square().to(torch.bfloat16)
                    ye = F.linear(a.float(), raw_w[m + f"experts.{e}.down_proj.weight"].float()).to(torch.bfloat16)
                    routed_acc[t] += ye.float().squeeze(0) * wts[t, s_i]
            routed_out = routed_acc.to(torch.bfloat16)

            su = F.linear(n.float(), raw_w[m + "shared_experts.up_proj.weight"].float()).to(torch.bfloat16)
            sa = F.relu(su.float()).square().to(torch.bfloat16)
            shared_out = F.linear(sa.float(), raw_w[m + "shared_experts.down_proj.weight"].float()).to(torch.bfloat16)

            # Exact 2-rounding MoE seam: BF16(h + BF16(routed + shared))
            moe_sum = (routed_out.float() + shared_out.float()).to(torch.bfloat16)
            h = (h.float() + moe_sum.float()).to(torch.bfloat16)

    n_final = rms(h, raw_w["backbone.norm_f.weight"])
    logits = F.linear(n_final.float(), raw_w["lm_head.weight"].float())
    return {"logits": logits, "hidden": n_final, "m2_S": mamba_S, "m2_conv": mamba_conv, "kv": kv_cache}


# ------------------------------------------------------------------ 1. Routing & Config Isolation
def test_routing_positive_and_negative_isolation():
    assert "cascade3" in REGISTRY
    assert REGISTRY["cascade3"].rank == 1
    assert REGISTRY["cascade3"].rank < REGISTRY["nemotron_h"].rank

    # Marked Cascade-3 config routes strictly to cascade3.
    marked = _tiny_raw_config(marked=True)
    assert architecture(marked).name == "cascade3"

    # Unmarked NemotronHForCausalLM (upstream Cascade-3 / Lightning) routes to legacy nemotron_h.
    unmarked = _tiny_raw_config(marked=False)
    assert architecture(unmarked).name == "nemotron_h"

    # Bolt / Super VL / Puzzle / wrong tandem_adapter all stay isolated from cascade3.
    bolt = {"architectures": ["NemotronH_Omni_Reasoning_V3"], "model_type": "nemotron_h_omni"}
    assert architecture(bolt).name == "nemotron_h"

    super_vl = {"architectures": ["NemotronH_Nano_Omni_Reasoning_V3"], "llm_config": {"model_type": "nemotron_h"}}
    assert architecture(super_vl).name == "nemotron_h"

    puzzle = {"architectures": ["NemotronHPuzzleForCausalLM"], "model_type": "nemotron_h_puzzle"}
    assert architecture(puzzle).name == "nemotron_h"

    wrong_tag = {**unmarked, "tandem_adapter": "other_family"}
    assert architecture(wrong_tag).name == "nemotron_h"


def test_spec_caps_and_52_layer_config_validation():
    assert SERVE_SPEC.tool_format == "xml_exact"
    assert SERVE_SPEC.side_slots is True
    assert SERVE_SPEC.reasoning.opens_itself is False
    assert SERVE_SPEC.reasoning.close == "</think>"
    assert SERVE_SPEC.prompt.system_first is True
    assert DEFAULT_CARD_SAMPLING["top_k"] == 0
    assert DEFAULT_CARD_SAMPLING["temperature"] == 1.0
    assert DEFAULT_CARD_SAMPLING["top_p"] == 0.95
    assert CAPS.grid_only is True
    assert CAPS.anchor_grid == 4096

    # Real 52-layer Cascade-3 pattern & generation_config EOS preservation.
    raw_52 = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "tandem_adapter": "cascade3",
        "vocab_size": 131072,
        "hidden_size": 2688,
        "num_hidden_layers": 52,
        "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        "mamba_num_heads": 64,
        "mamba_head_dim": 64,
        "ssm_state_size": 128,
        "n_groups": 8,
        "conv_kernel": 4,
        "chunk_size": 128,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 1856,
        "moe_shared_expert_intermediate_size": 3712,
        "routed_scaling_factor": 2.5,
        "layer_norm_epsilon": 1e-5,
        "norm_eps": 1e-5,
        "max_position_embeddings": 1048576,
        "mlp_hidden_act": "relu2",
        "mamba_hidden_act": "silu",
        "use_conv_bias": True,
        "norm_topk_prob": True,
        "eos_token_id": 11,
        "bos_token_id": 1,
    }
    gen = {"bos_token_id": 1, "eos_token_id": [2, 11], "pad_token_id": 0}
    cfg = config_from_dict(raw_52, gen_raw=gen)
    assert len(cfg.mamba_layers) == 23
    assert len(cfg.attention_layers) == 6
    assert len(cfg.moe_layers) == 23
    assert cfg.intermediate == 4096
    assert cfg.conv_dim == 6144
    assert cfg.in_proj_dim == 10304
    assert cfg.eos_token_ids == [2, 11]

    # Reject broken invariants.
    for bad_key, bad_val in (
        ("mlp_hidden_act", "silu"),
        ("mamba_hidden_act", "gelu"),
        ("use_conv_bias", False),
        ("norm_topk_prob", False),
    ):
        bad = {**raw_52, bad_key: bad_val}
        with pytest.raises(ValueError, match=bad_key):
            config_from_dict(bad, gen_raw=gen)

    # Manifest lists knobs.py and mix_mamba2.py.
    mods = set(manifest().modules)
    assert "engine/models/cascade3/knobs.py" in mods
    assert "engine/methods/ops/mix_mamba2.py" in mods


# ------------------------------------------------------------------ 2. Exact Math Reference Parity & Tree/Commit
def test_synthetic_cascade3_hf_oracle_parity_decode_tree_commit_and_selfcheck(tmp_path):
    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg, gen_raw={"eos_token_id": [2, 11]})
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=7)
    ckpt_dir = _save_synthetic_checkpoint(tmp_path, raw_cfg, raw_w)

    cfg_loaded, loaded, _ = load_cascade3_weights(ckpt_dir, device="cpu", log=None)
    assert cfg_loaded.eos_token_ids == [2, 11]
    model = describe(cfg_loaded, loaded, device="cpu", max_len=256)
    rt = Runtime(model, device="cpu", max_len=256)

    # Confirm anc column width is BLOCK_ROWS + 1 == 65.
    anc_cols = [c for c in rt.cols if c.name == "anc"]
    assert len(anc_cols) == 1 and anc_cols[0].width == BLOCK_ROWS + 1

    # (a) Chunk prefill vs independent pure-PyTorch HF oracle.
    prompt = [5, 17, 42, 99, 12, 3, 200, 77, 13, 88, 41, 6]
    oracle = _hf_oracle_forward(cfg_loaded, raw_w, prompt)

    st = rt.new_state(256)
    lg_chunk = rt.prompt(st, prompt, head="all")
    assert lg_chunk.shape == (len(prompt), cfg_loaded.vocab_size)
    max_abs = (lg_chunk - oracle["logits"]).abs().max().item()
    cos = F.cosine_similarity(lg_chunk.reshape(-1), oracle["logits"].reshape(-1), dim=0).item()
    assert max_abs < 1e-2, f"chunk logits max_abs={max_abs}"
    assert cos > 0.9999, f"chunk logits cosine={cos}"

    # Verify recurrent states (m2.S, m2.conv) and KV cache against HF oracle.
    assert (st["m2.S.0"] - oracle["m2_S"][0]).abs().max().item() < 1e-3
    assert (st["m2.conv.0"].float() - oracle["m2_conv"][0].float()).abs().max().item() < 1e-2
    assert (st["k.2"][:, : len(prompt)].float() - oracle["kv"][2][0].float()).abs().max().item() < 1e-2
    assert (st["v.2"][:, : len(prompt)].float() - oracle["kv"][2][1].float()).abs().max().item() < 1e-2

    # (b) Multi-step M=1 decode vs M=4 chain & M=8 branching tree verify bit-for-bit (torch.equal).
    snap = st.clone()
    L0 = st.length

    # Tree topology (M=8, DFS pre-order with multiple branches & saved tiles):
    #   0 (-1) -> 1 (0) -> 2 (1)
    #                  \-> 7 (1)
    #         \-> 3 (0) -> 4 (3) -> 5 (4)
    #                  \-> 6 (3)
    tree_toks = [31, 44, 58, 72, 91, 105, 118, 133]
    tree_parents = [-1, 0, 1, 0, 3, 4, 3, 1]
    paths = []
    for i, p in enumerate(tree_parents):
        paths.append([i] if p < 0 else paths[p] + [i])

    # Compute ground-truth logits for EVERY tree node by running M=1 decode along its path.
    decode_logits: list[torch.Tensor] = []
    decode_states: dict[tuple[int, ...], tuple] = {}
    for i, pa in enumerate(paths):
        st.restore(snap)
        st.length = L0
        lg_i = None
        for node in pa:
            rb = rt.decode(tree_toks[node], st)
            st.length += 1
            lg_i = rb["logits"][0].clone()
        decode_logits.append(lg_i)
        if pa == [0, 3, 4, 5]:
            decode_states[tuple(pa)] = (
                st["m2.S.0"].clone(),
                st["m2.conv.0"].clone(),
                st["k.2"][:, : L0 + len(pa)].clone(),
                st["v.2"][:, : L0 + len(pa)].clone(),
                st.clone(),
            )

    # Verify M=4 chain along [0, 3, 4, 5] bit-for-bit.
    st.restore(snap)
    st.length = L0
    chain4_toks = [tree_toks[n] for n in (0, 3, 4, 5)]
    rb_c4 = rt.verify(chain4_toks, [-1, 0, 1, 2], st)
    for j, node in enumerate((0, 3, 4, 5)):
        assert torch.equal(rb_c4["logits"][j], decode_logits[node]), f"M=4 chain mismatch at row {j}"

    # Verify M=8 branching tree bit-for-bit at EVERY single node.
    st.restore(snap)
    st.length = L0
    rb_t8 = rt.verify(tree_toks, tree_parents, st)
    for i in range(len(tree_toks)):
        assert torch.equal(rb_t8["logits"][i], decode_logits[i]), f"M=8 tree mismatch at node {i} (path {paths[i]})"

    # (c) commit_step() on moved non-contiguous branch [0, 3, 4, 5] matches sequential M=1 decode bit-for-bit!
    rt.commit(st, [0, 3, 4, 5])
    ref_S, ref_conv, ref_k, ref_v, ref_st = decode_states[(0, 3, 4, 5)]
    assert st.length == L0 + 4
    assert torch.equal(st["m2.S.0"], ref_S), "commit_step m2.S mismatch"
    assert torch.equal(st["m2.conv.0"], ref_conv), "commit_step m2.conv mismatch"
    assert torch.equal(st["k.2"][:, : st.length], ref_k), "commit_step K cache mismatch"
    assert torch.equal(st["v.2"][:, : st.length], ref_v), "commit_step V cache mismatch"

    # Subsequent decode steps after commit stay bit-for-bit identical!
    st_ref = rt.new_state(256)
    st_ref.restore(ref_st)
    st_ref["k.2"][:, : L0 + 4].copy_(ref_k)
    st_ref["v.2"][:, : L0 + 4].copy_(ref_v)
    st_ref.length = L0 + 4
    for nxt_tok in (19, 241):
        lg_a = rt.decode(nxt_tok, st)["logits"][0].clone()
        st.length += 1
        lg_b = rt.decode(nxt_tok, st_ref)["logits"][0].clone()
        st_ref.length += 1
        assert torch.equal(lg_a, lg_b), f"post-commit decode mismatch for tok={nxt_tok}"

    # (d) Full runtime self_check (chains, tree, 2-lane verify_multi, state image).
    res = self_check(rt, prompt, steps=6, widths=(2, 4, 6), log=None)
    assert res["ok"] is True, f"self_check failed: {res}"
    assert res["first_diff"] is None


def test_windowed_chunk_snap_hook_and_prefix_continuation(tmp_path):
    """Verify `ctx.snap` fires on multi-chunk passes and non-zero `part.start` matches single-chunk prefill."""
    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=19)
    ckpt_dir = _save_synthetic_checkpoint(tmp_path, raw_cfg, raw_w)
    cfg_l, loaded, _ = load_cascade3_weights(ckpt_dir, device="cpu", log=None)
    model = describe(cfg_l, loaded, device="cpu", max_len=256)
    rt = Runtime(model, device="cpu", max_len=256)

    toks = [11 + (i * 17) % 400 for i in range(20)]
    st_full = rt.new_state(256)
    lg_full = rt.prompt(st_full, toks, head="all")

    snapped = []

    def snap_cb(part, names, state):
        snapped.append((part.key, tuple(names), state["m2.S.0"].clone(), state["m2.conv.0"].clone()))

    st_win = rt.new_state(256)
    res = rt.chunks([(st_win, toks[:12], "all"), (st_win, toks[12:], "all")], snap=snap_cb)
    assert len(snapped) == 2
    assert snapped[0][1] == ("m2.S.0", "m2.conv.0")
    assert snapped[1][1] == ("m2.S.0", "m2.conv.0")

    lg_win = torch.cat([res[0]["logits"], res[1]["logits"]], dim=0)
    assert (lg_win - lg_full).abs().max().item() < 1e-2
    assert (st_win["m2.S.0"] - st_full["m2.S.0"]).abs().max().item() < 1e-4
    assert torch.equal(st_win["m2.conv.0"], st_full["m2.conv.0"])


def test_partial_tail_chunk_135_dt_zero_masking():
    """Partial tail `T = 135` with `chunk_size = 128` must match exact sequential recurrence (dt=0 after softplus)."""
    g = torch.Generator(device="cpu").manual_seed(123)
    T, H, D, N, G_grp, Q = 135, 4, 32, 16, 2, 128
    rep = H // G_grp

    x = torch.randn((T, H, D), generator=g, dtype=torch.float32) * 0.5
    dt_raw = torch.randn((T, H), generator=g, dtype=torch.float32) - 1.0
    dt_bias = torch.randn((H,), generator=g, dtype=torch.float32) * 0.5 - 1.0
    dt = F.softplus(dt_raw + dt_bias)
    A = -torch.exp(torch.randn((H,), generator=g, dtype=torch.float32) * 0.4 - 0.5)
    B = torch.randn((T, G_grp, N), generator=g, dtype=torch.float32) * 0.3
    C = torch.randn((T, G_grp, N), generator=g, dtype=torch.float32) * 0.3
    S0 = torch.randn((H, D, N), generator=g, dtype=torch.float32) * 0.2

    y_chunk, S_chunk = ssd_chunked(x, dt, A, B, C, S0, chunk_size=Q)

    # Exact sequential reference over all T=135 steps.
    S_ref = S0.clone()
    ys = []
    for t in range(T):
        dA = torch.exp(dt[t] * A)
        Bt = B[t].repeat_interleave(rep, dim=0)
        Ct = C[t].repeat_interleave(rep, dim=0)
        S_ref = S_ref * dA[:, None, None] + (dt[t][:, None] * x[t])[:, :, None] * Bt[:, None, :]
        ys.append((S_ref * Ct[:, None, :]).sum(dim=-1))
    y_ref = torch.stack(ys, dim=0)

    assert (y_chunk - y_ref).abs().max().item() < 1e-4
    assert (S_chunk - S_ref).abs().max().item() < 1e-4

    # Also verify through full MixMamba2 op (`exact_chunk=False` vs `exact_chunk=True`) on T=135!
    cfg = config_from_dict(_tiny_raw_config(marked=True, pattern="M"))
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=55)
    loaded = LoadedCascade3(
        W={
            "embeddings.weight": raw_w["backbone.embeddings.weight"],
            "norm_f.weight": raw_w["backbone.norm_f.weight"],
            "lm_head": raw_w["lm_head.weight"],
            "layers.0.norm.weight": raw_w["backbone.layers.0.norm.weight"],
            "layers.0.mixer.in_proj": raw_w["backbone.layers.0.mixer.in_proj.weight"],
            "layers.0.mixer.out_proj": raw_w["backbone.layers.0.mixer.out_proj.weight"],
            "layers.0.mixer.conv1d.weight": raw_w["backbone.layers.0.mixer.conv1d.weight"],
            "layers.0.mixer.conv1d.bias": raw_w["backbone.layers.0.mixer.conv1d.bias"],
            "layers.0.mixer.dt_bias": raw_w["backbone.layers.0.mixer.dt_bias"],
            "layers.0.mixer.A_log": raw_w["backbone.layers.0.mixer.A_log"],
            "layers.0.mixer.D": raw_w["backbone.layers.0.mixer.D"],
            "layers.0.mixer.norm.weight": raw_w["backbone.layers.0.mixer.norm.weight"],
        }
    )
    rt_ssd = Runtime(describe(cfg, loaded, device="cpu", max_len=256, exact_chunk=False), device="cpu", max_len=256)
    rt_seq = Runtime(describe(cfg, loaded, device="cpu", max_len=256, exact_chunk=True), device="cpu", max_len=256)

    toks = [(i * 29 + 7) % cfg.vocab_size for i in range(135)]
    st_ssd = rt_ssd.new_state(256)
    st_seq = rt_seq.new_state(256)
    lg_ssd = rt_ssd.prompt(st_ssd, toks, head="all")
    lg_seq = rt_seq.prompt(st_seq, toks, head="all")

    assert (lg_ssd - lg_seq).abs().max().item() < 1e-2
    assert F.cosine_similarity(lg_ssd.reshape(-1), lg_seq.reshape(-1), dim=0).item() > 0.99999
    assert (st_ssd["m2.S.0"] - st_seq["m2.S.0"]).abs().max().item() < 1e-4
    assert torch.equal(st_ssd["m2.conv.0"], st_seq["m2.conv.0"])


# ------------------------------------------------------------------ 3. Poisoned-Tail Padding Regressions
class _PoisonedTailLinear(Format):
    """Test-only format appending poisoned `1e4` / `NaN` columns past logical `in_proj_dim`."""

    name = "test_poisoned_tail"

    def handles(self, w) -> bool:
        return isinstance(w, tuple) and len(w) == 2 and w[0] == "poison_proj"

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        weight = w[1]

        def run(x2, out=None, f32=False):
            M = x2.shape[0]
            clean = torch.cat([F.linear(x2[i : i + 1].float(), weight.float()).to(x2.dtype) for i in range(M)], dim=0)
            pad_tail = torch.full((M, 64), 1e4, dtype=x2.dtype, device=x2.device)
            pad_tail[:, 32:] = float("nan")
            y = torch.cat([clean, pad_tail], dim=-1)
            return y if out is None else out.copy_(y)

        return Product(run, Props(True, "R", True), launches=("poison_proj",))


def test_poisoned_tail_in_proj_mamba2_and_exl3_unpadded():
    """Poisoned trailing columns past logical `in_proj_dim` must have ZERO bleed into `dt`, `xBC`, or output."""
    cfg = config_from_dict(_tiny_raw_config(marked=True, pattern="M"))
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=77)
    base_W = {
        "embeddings.weight": raw_w["backbone.embeddings.weight"],
        "norm_f.weight": raw_w["backbone.norm_f.weight"],
        "lm_head": raw_w["lm_head.weight"],
        "layers.0.norm.weight": raw_w["backbone.layers.0.norm.weight"],
        "layers.0.mixer.in_proj": raw_w["backbone.layers.0.mixer.in_proj.weight"],
        "layers.0.mixer.out_proj": raw_w["backbone.layers.0.mixer.out_proj.weight"],
        "layers.0.mixer.conv1d.weight": raw_w["backbone.layers.0.mixer.conv1d.weight"],
        "layers.0.mixer.conv1d.bias": raw_w["backbone.layers.0.mixer.conv1d.bias"],
        "layers.0.mixer.dt_bias": raw_w["backbone.layers.0.mixer.dt_bias"],
        "layers.0.mixer.A_log": raw_w["backbone.layers.0.mixer.A_log"],
        "layers.0.mixer.D": raw_w["backbone.layers.0.mixer.D"],
        "layers.0.mixer.norm.weight": raw_w["backbone.layers.0.mixer.norm.weight"],
    }

    # Case 1: MixMamba2 receiving raw padded projection tensor with 1e4 & NaN tail columns!
    clean_model = describe(cfg, LoadedCascade3(W=dict(base_W)), device="cpu", max_len=64, exact_chunk=True)
    poison_fmts = (_PoisonedTailLinear(),)
    poison_model = describe(cfg, LoadedCascade3(W=dict(base_W)), device="cpu", max_len=64, exact_chunk=True)
    poison_model.sites[0].op.in_proj = Linear(("poison_proj", base_W["layers.0.mixer.in_proj"]), poison_fmts)

    rt_clean = Runtime(clean_model, device="cpu", max_len=64)
    rt_poison = Runtime(poison_model, device="cpu", max_len=64)

    toks = [3, 14, 15, 92, 65, 35]
    st_c, st_p = rt_clean.new_state(64), rt_poison.new_state(64)
    lg_c = rt_clean.prompt(st_c, toks, head="all")
    lg_p = rt_poison.prompt(st_p, toks, head="all")
    assert torch.isfinite(lg_p).all()
    assert torch.equal(lg_c, lg_p)
    assert torch.equal(st_c["m2.S.0"], st_p["m2.S.0"])
    assert torch.equal(st_c["m2.conv.0"], st_p["m2.conv.0"])

    # Verify decode / block regime too!
    d_c = rt_clean.verify([10, 20, 30], [-1, 0, 1], st_c)["logits"]
    d_p = rt_poison.verify([10, 20, 30], [-1, 0, 1], st_p)["logits"]
    assert torch.equal(d_c, d_p)

    # Case 2: Cascade3Exl3Weight with out_unpadded=324 < out_features=384 and poisoned svh[324:]!
    blk = X.random_block(384, 256, 4, device="cpu", seed=9)
    svh_clean = blk.svh.clone()
    svh_clean[324:].zero_()
    svh_poison = blk.svh.clone()
    svh_poison[324:356] = 1e4
    svh_poison[356:] = float("nan")

    w_clean = Cascade3Exl3Weight(blk.t, blk.suh, svh_clean, mul1=MUL1, out_unpadded=324)
    w_poison = Cascade3Exl3Weight(blk.t, blk.suh, svh_poison, mul1=MUL1, out_unpadded=324)
    fmt = Cascade3Exl3Format(rows_max=64)
    p_clean = fmt.bind(w_clean, "block", device="cpu")
    p_poison = fmt.bind(w_poison, "block", device="cpu")

    x = torch.randn((5, 256), dtype=torch.bfloat16)
    y_clean = p_clean(x)
    y_poison = p_poison(x)
    assert y_poison.shape == (5, 324)
    assert torch.isfinite(y_poison).all()
    assert torch.equal(y_clean, y_poison)


def test_poisoned_tail_moe_plain_and_exl3_banks():
    """Poisoned padded MoE channels `[logical..padded)` must produce ZERO bleed after ReLU^2 and before down."""
    g = torch.Generator(device="cpu").manual_seed(31)
    E, H, I_log, I_pad = 4, 256, 192, 256

    # (a) Plain BF16 bank: clean [E, 192, 256] vs padded [E, 256, 256] with 1e4 / NaN in [192:256].
    up_clean = (torch.randn((E, I_log, H), generator=g) * 0.05).to(torch.bfloat16)
    dn_clean = (torch.randn((E, H, I_log), generator=g) * 0.05).to(torch.bfloat16)
    up_pad = torch.zeros((E, I_pad, H), dtype=torch.bfloat16)
    dn_pad = torch.zeros((E, H, I_pad), dtype=torch.bfloat16)
    up_pad[:, :I_log, :] = up_clean
    dn_pad[:, :, :I_log] = dn_clean
    up_pad[:, I_log : I_log + 32, :] = 1e4
    up_pad[:, I_log + 32 :, :] = float("nan")
    dn_pad[:, :, I_log : I_log + 32] = 1e4
    dn_pad[:, :, I_log + 32 :] = float("nan")

    bank_clean = Cascade3PlainRelu2Bank(up_clean, dn_clean, logical_intermediate=I_log)
    bank_pad = Cascade3PlainRelu2Bank(up_pad, dn_pad, logical_intermediate=I_log)

    x = (torch.randn((6, H), generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [3, 0], [1, 2]], dtype=torch.int32)

    assert torch.equal(bank_clean.moe_relu2(x, ids), bank_pad.moe_relu2(x, ids))
    assert torch.equal(bank_clean.moe_relu2_chunk(x, ids), bank_pad.moe_relu2_chunk(x, ids))

    # (b) EXL3-SC Relu2Bank: padded I=256 with logical=192 (Hadamard block [128..256) straddles 192!).
    up_tr_list, up_su_list, up_sv_list = [], [], []
    dn_tr_list, dn_su_list, dn_sv_list = [], [], []
    for e in range(E):
        u_blk = X.random_block(I_pad, H, 4, device="cpu", seed=100 + e)
        d_blk = X.random_block(H, I_pad, 4, device="cpu", seed=200 + e)
        up_tr_list.append(u_blk.t)
        up_su_list.append(u_blk.suh[0])
        up_sv_list.append(u_blk.svh)
        dn_tr_list.append(d_blk.t)
        dn_su_list.append(d_blk.suh[0])
        dn_sv_list.append(d_blk.svh)

    up_tr = torch.stack(up_tr_list)
    up_suh = torch.stack(up_su_list)
    up_svh_clean = torch.stack(up_sv_list)
    up_svh_clean[:, I_log:].zero_()
    dn_tr = torch.stack(dn_tr_list)
    dn_suh_clean = torch.stack(dn_su_list)
    dn_suh_clean[:, I_log:].zero_()
    dn_svh = torch.stack(dn_sv_list)

    up_svh_poison = up_svh_clean.clone()
    up_svh_poison[:, I_log : I_log + 32] = 1e4
    up_svh_poison[:, I_log + 32 :] = float("nan")
    dn_suh_poison = dn_suh_clean.clone()
    dn_suh_poison[:, I_log : I_log + 32] = 1e4
    dn_suh_poison[:, I_log + 32 :] = 1e4

    ex_clean = Cascade3Exl3Relu2Bank.from_slabs(
        up_tr, up_suh, up_svh_clean, dn_tr, dn_suh_clean, dn_svh,
        logical_intermediate=I_log, gr=4, layer=1,
    )
    ex_poison = Cascade3Exl3Relu2Bank.from_slabs(
        up_tr, up_suh, up_svh_poison, dn_tr, dn_suh_poison, dn_svh,
        logical_intermediate=I_log, gr=4, layer=1,
    )
    # Confirm Relu2Bank configuration invariants & load-time defense-in-depth dn_suh tail zeroing.
    assert ex_poison.bank.activation == "relu2"
    assert ex_poison.bank.clamp_scale is None
    assert ex_poison.bank.out_f32 is False
    assert (ex_poison.bank._slabs[4][:, I_log:] == 0).all()

    # Even if dn_suh is re-poisoned post-construction (non-zero finite), runtime tail zeroing blocks all bleed!
    ex_poison.bank._slabs[4][:, I_log:].fill_(500.0)
    yd_clean = ex_clean.moe_relu2(x, ids)
    yd_poison = ex_poison.moe_relu2(x, ids)
    assert torch.isfinite(yd_poison).all()
    assert torch.equal(yd_clean, yd_poison)


def test_exl3_checkpoint_streaming_loader_and_mul1_audit(tmp_path):
    """Test sequential shard streaming of a synthetic EXL3-SC `mul1` checkpoint (padded in_proj & MoE slabs)."""
    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=88)

    # Replace in_proj (padded 324->384), out_proj (256->256), and layer 1 experts (padded 192->256) with EXL3 mul1.
    mul1_t = torch.tensor([MUL1 - (1 << 32)], dtype=torch.int32)
    exl3_tensors = dict(raw_w)

    def put_exl3(prefix: str, N_pad: int, K_pad: int, seed: int, *, poison_tail_from: int | None = None):
        exl3_tensors.pop(prefix + ".weight", None)
        b = X.random_block(N_pad, K_pad, 4, device="cpu", seed=seed)
        svh = b.svh.clone()
        if poison_tail_from is not None:
            svh[poison_tail_from:] = 100.0
        exl3_tensors[prefix + ".trellis"] = b.t
        exl3_tensors[prefix + ".suh"] = b.suh[0]
        exl3_tensors[prefix + ".svh"] = svh
        exl3_tensors[prefix + ".mul1"] = mul1_t.clone()

    put_exl3("backbone.layers.0.mixer.in_proj", 384, cfg.hidden_size, seed=1, poison_tail_from=cfg.in_proj_dim)
    put_exl3("backbone.layers.0.mixer.out_proj", cfg.hidden_size, cfg.intermediate, seed=2)
    for e in range(cfg.n_routed_experts):
        put_exl3(f"backbone.layers.1.mixer.experts.{e}.up_proj", 256, cfg.hidden_size, seed=10 + e)
        put_exl3(f"backbone.layers.1.mixer.experts.{e}.down_proj", cfg.hidden_size, 256, seed=50 + e)

    ckpt_dir = _save_synthetic_checkpoint(tmp_path, raw_cfg, exl3_tensors)
    cfg_l, loaded, timing = load_cascade3_weights(ckpt_dir, device="cpu", log=None)
    assert timing["format"] == "exl3"
    assert isinstance(loaded.W["layers.0.mixer.in_proj"], Cascade3Exl3Weight)
    assert loaded.W["layers.0.mixer.in_proj"].out_features == 384
    assert loaded.W["layers.0.mixer.in_proj"].out_unpadded == cfg_l.in_proj_dim == 324
    assert isinstance(loaded.experts[1], Cascade3Exl3Relu2Bank)
    assert loaded.experts[1].logical_intermediate == 192
    assert loaded.experts[1].I == 256
    assert (loaded.experts[1].bank._slabs[4][:, 192:] == 0).all()

    # Forward + self_check runs cleanly end-to-end on the loaded EXL3 checkpoint!
    rt = Runtime(describe(cfg_l, loaded, device="cpu", max_len=64), device="cpu", max_len=64)
    res = self_check(rt, [5, 11, 22, 33, 44], steps=4, widths=(2, 4), log=None)
    assert res["ok"] is True, res

    # Bad mul1 must raise ValueError!
    bad_tensors = dict(exl3_tensors)
    bad_tensors["backbone.layers.0.mixer.in_proj.mul1"] = torch.tensor([0x12345678], dtype=torch.int32)
    bad_dir = _save_synthetic_checkpoint(tmp_path / "bad_mul1", raw_cfg, bad_tensors)
    with pytest.raises(ValueError, match="mul1"):
        load_cascade3_weights(bad_dir, device="cpu", log=None)


# ------------------------------------------------------------------ 4. FP32 Router, 2-Rounding Seam & Tokenizer
def test_fp32_router_selection_bias_eps_scale_tiebreak_and_row_invariance():
    # Bias affects selection ONLY, not final normalized weights!
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)  # all sigmoids = 0.5
    bias = torch.tensor([0.0, 0.1, 0.2, 0.0], dtype=torch.float32)
    ids, wts = route_select_cascade3(logits, bias, k=2, scale=2.5, eps=1e-20)
    assert ids[0].tolist() == [2, 1]
    # Both chosen sigmoids are 0.5 -> normalized [0.5, 0.5] * 2.5 = [1.25, 1.25] (bias NOT added to weights!).
    assert torch.allclose(wts[0], torch.tensor([1.25, 1.25]), atol=1e-6)

    # Deterministic lower-index tie-breaking.
    ids_tie, _ = route_select_cascade3(torch.zeros((1, 8), dtype=torch.float32), torch.zeros(8), k=3)
    assert ids_tie[0].tolist() == [0, 1, 2]

    # eps=1e-20 prevents NaN when all sigmoids underflow to 0.
    tiny = torch.full((1, 8), -1000.0, dtype=torch.float32)
    ids_z, wts_z = route_select_cascade3(tiny, torch.zeros(8), k=2, scale=2.5, eps=1e-20)
    assert torch.isfinite(wts_z).all()
    assert ids_z[0].tolist() == [0, 1]

    # Row invariance M=1 vs M=16.
    g = torch.Generator().manual_seed(99)
    lg16 = torch.randn((16, 128), generator=g, dtype=torch.float32)
    b128 = torch.randn((128,), generator=g, dtype=torch.float32) * 0.2
    ids16, wts16 = route_select_cascade3(lg16, b128, k=6, scale=2.5, eps=1e-20)
    for r in range(16):
        id1, wt1 = route_select_cascade3(lg16[r : r + 1], b128, k=6, scale=2.5, eps=1e-20)
        assert torch.equal(ids16[r], id1[0])
        assert torch.equal(wts16[r], wt1[0])


def test_exact_two_rounding_moe_residual_seam():
    """Verify `add2` executes exact 2 BF16 roundings `BF16(h + BF16(routed + shared))`, not 1 FP32 sum."""
    # Choose values where BF16(d_routed + d_shared) rounds BEFORE adding to h, producing a DIFFERENT BF16
    # result than BF16(FP32(h) + FP32(d_routed) + FP32(d_shared)):
    #   h = 1.0 (ULP at 1.0 in BF16 is 2^-7 = 0.0078125; half-ULP = 0.00390625)
    #   d_routed = 0.00390625 (2^-8), d_shared = 0.0000152587890625 (2^-16)
    #   Wait: let's pick d_routed = 0.00390625 (2^-8) and d_shared = 0.0000152587890625 (2^-16):
    #   In BF16, ULP at 2^-8 is 2^-15 (3.05e-5), half-ULP is 2^-16 (1.525e-5).
    #   So BF16(2^-8 + 2^-16) ties-to-even -> 2^-8 = 0.00390625!
    #   Then BF16(1.0 + 2^-8) ties-to-even -> 1.0!
    #   Whereas 1-rounding FP32: 1.0 + 2^-8 + 2^-16 = 1.0039215... > 1.00390625 -> rounds UP to 1.0078125!
    h = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    d_r = torch.tensor([[2.0 ** -8, 2.0 ** -8]], dtype=torch.bfloat16)
    d_s = torch.tensor([[2.0 ** -16, 2.0 ** -16]], dtype=torch.bfloat16)
    w = torch.ones((2,), dtype=torch.bfloat16)

    one_round = (h.float() + d_r.float() + d_s.float()).to(torch.bfloat16)
    two_round = (h.float() + (d_r.float() + d_s.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert not torch.equal(one_round, two_round), "test fixture must separate 1-rounding vs 2-rounding"

    h_next, n_next = add2(h, d_r, d_s, w, 1e-5)
    assert torch.equal(h_next, two_round)
    assert torch.equal(n_next, rmsnorm_cascade3(two_round, w, 1e-5))


def test_tokenizer_wrapper_and_nano_v3_reasoning_fallback():
    class _FakeTok:
        eos_token_id = 2
        unk_token_id = None

        def convert_tokens_to_ids(self, tok):
            return {"<|im_start|>": 10, "<|im_end|>": 11, "</s>": 2}.get(tok)

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

        def apply_chat_template(self, messages, **kwargs):
            return (messages, kwargs)

    tok = Cascade3Tokenizer(_FakeTok())
    assert tok.eos_token_ids == [11, 2]
    assert tok.assistant_end_id() == 11
    assert tok.template_marks() == (10, [ord(c) for c in "user"], 11)

    # Tool-call JSON string arguments normalized to dict, defaults set cleanly.
    msgs, kw = tok.apply_chat_template([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "search", "arguments": '{"q": "hi"}'}}],
        }
    ])
    assert kw["enable_thinking"] is True
    assert kw["truncate_history_thinking"] is False
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == {"q": "hi"}

    # nano_v3 reasoning fallback tests:
    assert split_reasoning_fallback("step 1</think>\nFinal answer.", enable_thinking=True) == ("Final answer.", "step 1")
    assert split_reasoning_fallback("Plain reply", enable_thinking=False) == ("Plain reply", None)
    # Empty final content after </think> falls back to pre-tag content!
    assert split_reasoning_fallback("Answer inside before tag</think>", enable_thinking=False) == (
        "Answer inside before tag",
        None,
    )
    assert split_reasoning_fallback("Only thought then close</think>   ", enable_thinking=True) == (
        "Only thought then close",
        None,
    )
    assert split_reasoning_fallback("</think>", enable_thinking=True) == ("", None)
    assert split_reasoning_fallback("still thinking...", enable_thinking=True) == ("", "still thinking...")


def test_lite_tokenizer_jinja_whitespace_and_add_bos_parity(tmp_path):
    """`_LiteTokenizerBackend` matches HF `trim_blocks`/`lstrip_blocks` and respects `add_bos_token`."""
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from engine.models.cascade3.tokenizer import _LiteTokenizerBackend

    vocab = {
        "<pad>": 0, "<s>": 1, "</s>": 2, "<|im_start|>": 3, "<|im_end|>": 4,
        "<think>": 5, "</think>": 6, "hello": 7, "world": 8, "user": 9,
        "assistant": 10, "system": 11, "ok": 12,
    }
    rt = HFTokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    rt.pre_tokenizer = Whitespace()

    # Exact Cascade-3 macro + indented block style where missing trim_blocks/lstrip_blocks drifts!
    tpl = (
        "{% macro tag(x) %}\n"
        "{{- x -}}\n"
        "{% endmacro %}\n"
        "{% if messages[0]['role'] == 'system' %}\n"
        "    {{- '<|im_start|>system\\n' ~ tag(messages[0]['content']) ~ '<|im_end|>\\n' -}}\n"
        "    {% set loop_messages = messages[1:] %}\n"
        "{% else %}\n"
        "    {% set loop_messages = messages %}\n"
        "{% endif %}\n"
        "{% for m in loop_messages %}\n"
        "    {% if m['role'] == 'user' %}\n"
        "        {{- '<|im_start|>user\\n' ~ m['content'] ~ '<|im_end|>\\n' -}}\n"
        "    {% else %}\n"
        "        {{- '<|im_start|>assistant\\n' ~ m['content'] ~ '<|im_end|>\\n' -}}\n"
        "    {% endif %}\n"
        "{% endfor %}\n"
        "{% if add_generation_prompt %}\n"
        "    {{- '<|im_start|>assistant\\n<think>' -}}\n"
        "{% endif %}"
    )

    from jinja2 import BaseLoader, Environment
    hf_env = Environment(loader=BaseLoader(), autoescape=False, trim_blocks=True, lstrip_blocks=True)
    raw_env = Environment(loader=BaseLoader(), autoescape=False)

    for add_bos in (False, True):
        d = tmp_path / f"tok_bos_{int(add_bos)}"
        d.mkdir()
        rt.save(str(d / "tokenizer.json"))
        (d / "tokenizer_config.json").write_text(
            json.dumps({
                "bos_token": "<s>",
                "eos_token": "<|im_end|>",
                "pad_token": "<pad>",
                "add_bos_token": add_bos,
            }),
            encoding="utf-8",
        )
        (d / "chat_template.jinja").write_text(tpl, encoding="utf-8")

        lite = _LiteTokenizerBackend(str(d))
        wrapped = Cascade3Tokenizer(lite, backend_name="lite")
        assert wrapped.backend_name == "lite"

        # 1. Jinja trim_blocks + lstrip_blocks must match HF transformers (zero stray leading/inter-block newlines).
        msgs = [
            {"role": "system", "content": "ok"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        rendered = wrapped.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        expected = (
            "<|im_start|>system\nok<|im_end|>\n"
            "<|im_start|>user\nhello<|im_end|>\n"
            "<|im_start|>assistant\nworld<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
        assert rendered == expected, f"whitespace drift: {rendered!r} != {expected!r}"
        assert rendered == hf_env.from_string(tpl).render(messages=msgs, add_generation_prompt=True)
        # Confirm default Jinja Environment WITHOUT trim_blocks/lstrip_blocks drifts on this exact template:
        assert raw_env.from_string(tpl).render(messages=msgs, add_generation_prompt=True) != expected

        # 2. encode() respects add_bos_token strictly (when no post_processor overrides it).
        enc_ids = lite.encode("hello world", add_special_tokens=True)
        if add_bos:
            assert enc_ids[0] == 1 and enc_ids[1:] == [7, 8]
        else:
            assert enc_ids == [7, 8]

        # 3. continue_final_message=True strips trailing eos/im_end cleanly (matching HF render_jinja_template),
        #    handles trailing whitespace, and rejects simultaneous add_generation_prompt=True.
        cont_msgs = [
            {"role": "system", "content": "ok"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        cont = wrapped.apply_chat_template(
            cont_msgs, tokenize=False, add_generation_prompt=False, continue_final_message=True
        )
        assert cont == "<|im_start|>system\nok<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nworld"
        assert "<|im_end|>" not in cont.split("<|im_start|>assistant\n")[-1]
        cont_ws = wrapped.apply_chat_template(
            cont_msgs[:-1] + [{"role": "assistant", "content": "world   \n"}],
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )
        assert cont_ws.endswith("<|im_start|>assistant\nworld   \n")
        with pytest.raises(ValueError, match="not compatible"):
            wrapped.apply_chat_template(
                cont_msgs, tokenize=False, add_generation_prompt=True, continue_final_message=True
            )

    # 4. _profile_of maps K6mix-H8 directories to cascade3-exl3-k6mix-h8 (distinct StairCut price file!).
    from engine.models.cascade3.describe import _profile_of
    assert _profile_of("/models/nemotron-labs-cascade-3-30b-a3b-exl3") == "cascade3-exl3"
    assert _profile_of("/models/nemotron-labs-cascade-3-30b-a3b-exl3-k6mix-h8") == "cascade3-exl3-k6mix-h8"
    assert _profile_of("/models/nemotron-labs-cascade-3-30b-a3b-exl3-6.0") == "cascade3-exl3-k6mix-h8"
    assert _profile_of("/models/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-SC-K6mix-H8-mul1") == "cascade3-exl3-k6mix-h8"


# ------------------------------------------------------------------ 5. Serving Protocol, Windowed Prefill & M=64 Block
def test_window_joint_serving_build_prefill_window_multilane_and_m64_anc(tmp_path):
    """End-to-end `build.build` -> `WindowJointServing` protocol, `prefill_window` snapshots, 2-lane commit, and M=64."""
    from engine.methods.serving import build as srv_build
    from engine.methods.serving.serving import WindowJointServing
    from engine.models.cascade3.describe import FAMILY

    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=202)

    # Save as a 2-shard checkpoint with model.safetensors.index.json to test sharded streaming.
    ckpt = tmp_path / "sharded_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    with open(ckpt / "config.json", "w", encoding="utf-8") as f:
        json.dump(raw_cfg, f)
    with open(ckpt / "generation_config.json", "w", encoding="utf-8") as f:
        json.dump({"bos_token_id": 1, "eos_token_id": [2, 11], "pad_token_id": 0}, f)
    keys = sorted(raw_w.keys())
    mid = len(keys) // 2
    s1 = {k: raw_w[k] for k in keys[:mid]}
    s2 = {k: raw_w[k] for k in keys[mid:]}
    save_file(s1, str(ckpt / "model-00001-of-00002.safetensors"))
    save_file(s2, str(ckpt / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    with open(ckpt / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": wmap}, f)

    srv, info = srv_build.build(FAMILY, str(ckpt), max_len=256, device="cpu", check=False, arch_side_slots=True)
    assert isinstance(srv, WindowJointServing)
    assert srv.cost().section_bytes > 0
    assert srv.cost().view_bytes_per_token > 0
    assert srv.memory_parts()["weights"] > 0

    # Verify M=64 full BLOCK_ROWS chain verify succeeds (requires anc column width == 65, not default 33!).
    srv.restart()
    prompt_ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    srv.forward(prompt_ids, 0, prompt=True)
    m64_toks = torch.tensor([(i * 7 + 13) % cfg.vocab_size for i in range(BLOCK_ROWS)], dtype=torch.long)
    m64_parents = list(range(-1, BLOCK_ROWS - 1))
    lg64 = srv.forward_tree(m64_toks, m64_parents, start=6)
    assert lg64.shape == (BLOCK_ROWS, cfg.vocab_size)
    assert torch.isfinite(lg64).all()

    # Verify WindowJointServing.prefill_window with >= 65-token chunks exercises snap_fn & validates every section!
    srv.restart()
    all_toks = torch.tensor([(i * 13 + 5) % cfg.vocab_size for i in range(140)], dtype=torch.long)
    sec_bufs = [[torch.empty_like(t) for t in srv.state.sections().values()], None]
    lg_win, hs_win, _ = srv.prefill_window([all_toks[:70], all_toks[70:]], [0, 70], bufs=sec_bufs)
    assert lg_win.shape == (1, 1, cfg.vocab_size)
    assert len(hs_win) == 2 and hs_win[0].shape[1] == 70 and hs_win[1].shape[1] == 70
    assert srv.kv.length == 140

    # Compare chunk-0 snapped sections against a fresh 70-token prefill!
    e2, _ = srv.side_slot(256)
    e2.forward(all_toks[:70], 0, prompt=True)
    for snapped_t, ref_t in zip(sec_bufs[0], e2.state.sections().values()):
        assert torch.equal(snapped_t, ref_t), "prefill_window chunk-0 snapshot must match 70-token prefill"

    # Verify 2-lane forward_tree_multi + commit_tree_multi (exercises MixMamba2.commit_layers_multi fallback).
    b1 = torch.tensor([10, 20, 30], dtype=torch.long)
    b2 = torch.tensor([15, 25, 35], dtype=torch.long)
    lgs = WindowJointServing.forward_tree_multi([
        (srv, b1, [-1, 0, 1], srv.kv.length),
        (e2, b2, [-1, 0, 1], e2.kv.length),
    ])
    assert len(lgs) == 2 and lgs[0].shape == (3, cfg.vocab_size) and lgs[1].shape == (3, cfg.vocab_size)
    WindowJointServing.commit_tree_multi([(srv, [0, 1]), (e2, [0, 1, 2])])
    assert srv.kv.length == 142
    assert e2.kv.length == 73


# ------------------------------------------------------------------ 6. SM121a Wiring, Knobs & 23-Layer Window Once-Per-Layer
def test_prefill_window_4chunk_runs_exl3_and_fp8_moe_banks_once_per_layer_23_calls():
    """Verify Cascade3Exl3Relu2Bank & Cascade3Relu2FP8Bank expose Props(True,'R',False) + lanes=='once'
    and execute EXACTLY ONCE per layer (23 calls total for 23 MoE layers) across a 4-chunk prefill_window."""
    from engine.methods.serving.serving import WindowJointServing
    from engine.models.cascade3.describe import FAMILY
    from engine.models.cascade3.moe import Cascade3Experts
    from tools import k_exl3_relu2_fp8 as KFP8

    pattern_52 = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    raw_52 = _tiny_raw_config(marked=True, pattern=pattern_52)
    raw_52.update({
        "vocab_size": 64,
        "hidden_size": 128,
        "mamba_num_heads": 2,
        "mamba_head_dim": 16,
        "ssm_state_size": 8,
        "n_groups": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "moe_shared_expert_intermediate_size": 128,
    })
    cfg = config_from_dict(raw_52)
    assert len(cfg.moe_layers) == 23

    # Build lightweight shared slabs for the 23 MoE layers and compact BF16 weights for all 52 layers.
    g = torch.Generator(device="cpu").manual_seed(314)
    H = cfg.hidden_size
    base_W: dict = {
        "embeddings.weight": (torch.randn((cfg.vocab_size, H), generator=g) * 0.05).to(torch.bfloat16),
        "norm_f.weight": torch.ones((H,), dtype=torch.bfloat16),
        "lm_head": (torch.randn((cfg.vocab_size, H), generator=g) * 0.05).to(torch.bfloat16),
    }
    m_in = (torch.randn((cfg.in_proj_dim, H), generator=g) * 0.04).to(torch.bfloat16)
    m_out = (torch.randn((H, cfg.intermediate), generator=g) * 0.04).to(torch.bfloat16)
    m_wc = (torch.randn((cfg.conv_dim, cfg.conv_kernel), generator=g) * 0.08).to(torch.bfloat16)
    m_cb = torch.zeros((cfg.conv_dim,), dtype=torch.bfloat16)
    m_alog = torch.full((cfg.mamba_num_heads,), -1.0, dtype=torch.float32)
    m_dt = torch.full((cfg.mamba_num_heads,), -1.0, dtype=torch.float32)
    m_D = torch.ones((cfg.mamba_num_heads,), dtype=torch.float32)
    m_nw = torch.ones((cfg.intermediate,), dtype=torch.bfloat16)
    a_qkv = (torch.randn((cfg.q_dim + 2 * cfg.kv_dim, H), generator=g) * 0.04).to(torch.bfloat16)
    a_o = (torch.randn((H, cfg.q_dim), generator=g) * 0.04).to(torch.bfloat16)
    e_gate = (torch.randn((cfg.n_routed_experts, H), generator=g) * 0.05).to(torch.float32)
    e_bias = torch.zeros((cfg.n_routed_experts,), dtype=torch.float32)
    e_su = (torch.randn((128, H), generator=g) * 0.04).to(torch.bfloat16)
    e_sd = (torch.randn((H, 128), generator=g) * 0.04).to(torch.bfloat16)
    ln_w = torch.ones((H,), dtype=torch.bfloat16)

    for li, lt in enumerate(cfg.layer_types):
        base_W[f"layers.{li}.norm.weight"] = ln_w
        m = f"layers.{li}.mixer."
        if lt == "mamba":
            base_W[m + "in_proj"] = m_in
            base_W[m + "out_proj"] = m_out
            base_W[m + "conv1d.weight"] = m_wc
            base_W[m + "conv1d.bias"] = m_cb
            base_W[m + "A_log"] = m_alog
            base_W[m + "dt_bias"] = m_dt
            base_W[m + "D"] = m_D
            base_W[m + "norm.weight"] = m_nw
        elif lt == "attention":
            base_W[m + "qkv"] = a_qkv
            base_W[m + "o_proj"] = a_o
        elif lt == "moe":
            base_W[m + "gate.weight"] = e_gate
            base_W[m + "gate.e_score_correction_bias"] = e_bias
            base_W[m + "shared_experts.up_proj"] = e_su
            base_W[m + "shared_experts.down_proj"] = e_sd

    # Build one real EXL3 slab set (E=4, X=128, I=128) and wrap with a lightweight call counter.
    up_tr_l, up_su_l, up_sv_l, dn_tr_l, dn_su_l, dn_sv_l = [], [], [], [], [], []
    for e in range(cfg.n_routed_experts):
        ub = X.random_block(128, H, 4, device="cpu", seed=900 + e)
        db = X.random_block(H, 128, 4, device="cpu", seed=950 + e)
        up_tr_l.append(ub.t)
        up_su_l.append(ub.suh[0])
        up_sv_l.append(ub.svh)
        dn_tr_l.append(db.t)
        dn_su_l.append(db.suh[0])
        dn_sv_l.append(db.svh)
    base_exl3 = Cascade3Exl3Relu2Bank.from_slabs(
        torch.stack(up_tr_l), torch.stack(up_su_l), torch.stack(up_sv_l),
        torch.stack(dn_tr_l), torch.stack(dn_su_l), torch.stack(dn_sv_l),
        logical_intermediate=128, gr=4, layer=1,
    )
    base_fp8 = KFP8.Cascade3Relu2FP8Bank.from_bank(base_exl3)

    # First verify both bank classes bind with exact Props(True, "R", False) and lanes == "once" on CPU & CUDA.
    for bank_obj in (base_exl3, base_fp8):
        for dev_str in ("cpu", "cuda"):
            step = Cascade3Experts(bank_obj).bind("chunk", device=dev_str)[0]
            assert step.props == Props(True, "R", False), (type(bank_obj).__name__, dev_str, step.props)
            assert step.lanes == "once", (type(bank_obj).__name__, dev_str, step.lanes)

    # Now run an actual 4-chunk WindowJointServing.prefill_window across all 52 layers (23 MoE layers)
    # and assert the expert bank runs EXACTLY ONCE per layer == 23 calls total, receiving all 4 chunks at once!
    for bank_cls, base_bank in (
        ("Cascade3Exl3Relu2Bank", base_exl3),
        ("Cascade3Relu2FP8Bank", base_fp8),
    ):
        call_rows: list[tuple[int, int]] = []

        class _CountedExl3(Cascade3Exl3Relu2Bank):
            def __init__(self, inner, layer_id: int):
                super().__init__(inner.bank, logical_intermediate=inner.logical_intermediate)
                self._lid = layer_id

            def moe_relu2_chunk(self, x: torch.Tensor, ids: torch.Tensor, *, rows: int = 64) -> torch.Tensor:
                call_rows.append((self._lid, int(x.shape[0])))
                # Fast stub with exact shape/dtype after verifying real Props/lanes & window batching.
                return torch.zeros((int(ids.numel()), self.X), dtype=torch.float32, device=x.device)

        class _CountedFP8(KFP8.Cascade3Relu2FP8Bank):
            def __init__(self, inner, layer_id: int):
                super().__init__(inner.bank, logical_intermediate=inner.logical_intermediate)
                self._lid = layer_id

            def moe_relu2_chunk(
                self, x: torch.Tensor, ids: torch.Tensor, *, rows: int = 64, out_dtype: torch.dtype = torch.float32
            ) -> torch.Tensor:
                call_rows.append((self._lid, int(x.shape[0])))
                return torch.zeros((int(ids.numel()), self.X), dtype=out_dtype, device=x.device)

        wrapper_cls = _CountedFP8 if bank_cls == "Cascade3Relu2FP8Bank" else _CountedExl3
        loaded = LoadedCascade3(
            W=base_W,
            experts={li: wrapper_cls(base_bank, li) for li in cfg.moe_layers},
            notes="exl3",
        )
        model = describe(cfg, loaded, device="cpu", max_len=512)
        rt = Runtime(model, device="cpu", max_len=512)
        assert rt.prefill_joint_ok is True

        srv = WindowJointServing(rt, 512, FAMILY, cfg)
        srv.loaded = loaded
        # 4 consecutive chunks of 66 tokens (>= _WINDOW_MIN_CHUNK=65) -> 1 window of 264 tokens!
        chunk_len = 66
        toks = [torch.tensor([(c * 13 + i) % cfg.vocab_size for i in range(chunk_len)], dtype=torch.long) for c in range(4)]
        starts = [c * chunk_len for c in range(4)]
        lg, hs, _ = srv.prefill_window(toks, starts)
        assert lg.shape == (1, 1, cfg.vocab_size)
        assert len(hs) == 4
        assert srv.kv.length == 4 * chunk_len
        assert len(call_rows) == 23, f"{bank_cls}: expected 23 expert-bank calls across 4-chunk window, got {len(call_rows)}"
        assert [lid for lid, _ in call_rows] == list(cfg.moe_layers)
        assert all(nrows == 4 * chunk_len for _, nrows in call_rows), call_rows


def test_sm121_kernel_wiring_knobs_shared_op_commit_multi_and_manifest(monkeypatch):
    """Verify SM121a knobs, manifest entries, Cascade3SharedRelu2Op, Cascade3Exl3Format, and commit_layers_multi."""
    from types import SimpleNamespace

    from engine.models.cascade3.attn import Cascade3NoPEAttn
    from engine.models.cascade3.exl3_format import Cascade3Exl3Kernels, Cascade3SharedRelu2Op, make_exl3_kernels
    from engine.models.cascade3.moe import Cascade3Combine
    from engine.settings import KNOBS, SETTINGS
    from tools import k_exl3_relu2_fp8 as KFP8
    from tools import k_mamba2_sm121 as M2K
    from tools import k_nope_gqa as KGQA

    # 1. All 4 SM121a kernel modules are declared in Cascade-3's manifest().
    mods = set(manifest().modules)
    for req in (
        "tools/k_exl3_rows128.py",
        "tools/k_mamba2_sm121.py",
        "tools/k_nope_gqa.py",
        "tools/k_exl3_relu2_fp8.py",
    ):
        assert req in mods, f"{req} missing from cascade3 manifest().modules"

    # 2. All SM121a / FP8 knobs registered under engine/models/cascade3/ and live-readable.
    for k, want_default in (
        ("CASCADE3_SM121_KERNELS", "1"),
        ("CASCADE3_FP8_MOE_PREFILL", "1"),
        ("CASCADE3_FP8_PREFILL", "0"),
        ("CASCADE3_DENSE_FP8_CACHE", "0"),
    ):
        assert k in KNOBS and KNOBS[k][1].startswith("engine/models/cascade3/"), (k, KNOBS.get(k))
        monkeypatch.delenv(f"QWEN38_{k}", raising=False)
        assert SETTINGS.get(k) == want_default
        flipped = "0" if want_default == "1" else "1"
        monkeypatch.setenv(f"QWEN38_{k}", flipped)
        assert SETTINGS.get(k) == flipped
        monkeypatch.delenv(f"QWEN38_{k}", raising=False)

    # 3. Cascade3Exl3Format & Cascade3SharedRelu2Op CUDA bind dispatch + A/B knob toggling (metadata check on Mac CPU).
    b_up = X.random_block(256, 128, 4, device="cpu", seed=11)
    b_dn = X.random_block(128, 256, 4, device="cpu", seed=12)
    w_up = Cascade3Exl3Weight(b_up.t, b_up.suh, b_up.svh, in_features=128, out_features=256, out_unpadded=192)
    w_dn = Cascade3Exl3Weight(b_dn.t, b_dn.suh, b_dn.svh, in_features=256, out_features=128, out_unpadded=128)
    w_head = Cascade3Exl3Weight(b_up.t, b_up.suh, b_up.svh, in_features=128, out_features=256, out_unpadded=256, out_fp32=True)

    # Locked default (FP8_PREFILL=0, DENSE_FP8_CACHE=0): SM121a rows128 decode ON, dense FP8 prefill OFF.
    ex_def = make_exl3_kernels()
    assert ex_def.sm121_rows is True and ex_def.fp8_prefill is False and ex_def.dense_fp8_cache_on is False
    assert ex_def.fp8_cache is None
    fmt_def = Cascade3Exl3Format(rows_max=64, kernels=ex_def)
    assert fmt_def.bind(w_up, "block", device="cuda", rows=64).launches == ("k_exl3_rows128",)
    assert fmt_def.bind(w_up, "chunk", device="cuda", rows=4096).scalars["fp8_prefill"] is False

    # Opt-in dense FP8 prefill ON -> k_exl3_rows128 for row/block, k_exl3_relu2_fp8 for chunk (never FP8 for out_fp32 lm_head!).
    monkeypatch.setenv("QWEN38_CASCADE3_FP8_PREFILL", "1")
    monkeypatch.setenv("QWEN38_CASCADE3_DENSE_FP8_CACHE", "1")
    ex_k = make_exl3_kernels()
    assert ex_k.fp8_cache.enabled is True
    fmt = Cascade3Exl3Format(rows_max=64, kernels=ex_k)
    p_row = fmt.bind(w_up, "block", device="cuda", rows=64)
    p_chk = fmt.bind(w_up, "chunk", device="cuda", rows=4096)
    p_head_chk = fmt.bind(w_head, "chunk", device="cuda", rows=4096)
    assert p_row.launches == ("k_exl3_rows128",) and p_row.scalars["sm121_rows"] is True
    assert p_chk.launches == ("k_exl3_relu2_fp8.dense",) and p_chk.scalars["fp8_prefill"] is True
    assert p_head_chk.scalars["fp8_prefill"] is False

    sh_op = Cascade3SharedRelu2Op(w_up, w_dn, (fmt,), logical_intermediate=192, kernels=ex_k, label="L1.shared")
    sh_row_cuda = sh_op.bind("block", device="cuda", rows=64)[0]
    sh_chk_cuda = sh_op.bind("chunk", device="cuda", rows=4096)[0]
    assert sh_row_cuda.props == Props(True, "R", False)
    assert sh_row_cuda.launches == ("k_exl3_rows128.up", "k_exl3_rows128.relu2_rot_in", "k_exl3_rows128.down")
    assert sh_chk_cuda.props == Props(False, "G", False)
    assert sh_chk_cuda.launches == ("k_exl3_relu2_fp8.shared_bridge",)

    # CPU execution parity of Cascade3SharedRelu2Op vs explicit reference with logical tail zeroing.
    x_cpu = (torch.randn((4, 128), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    sh_cpu = sh_op.bind("block", device="cpu", rows=4)[0]
    y_sh = sh_cpu(SimpleNamespace(parts=[]), x_cpu)
    u_ref = torch.cat([X.reference_matmul(x_cpu[i : i + 1], b_up)[:, :192] for i in range(4)], dim=0)
    a_ref = F.pad(F.relu(u_ref.float()).square().to(torch.bfloat16), (0, 256 - 192))
    y_ref = torch.cat([X.reference_matmul(a_ref[i : i + 1], b_dn) for i in range(4)], dim=0)
    assert torch.equal(y_sh, y_ref)

    # Knobs OFF -> clean A/B fallback!
    monkeypatch.setenv("QWEN38_CASCADE3_SM121_KERNELS", "0")
    monkeypatch.setenv("QWEN38_CASCADE3_FP8_PREFILL", "0")
    monkeypatch.setenv("QWEN38_CASCADE3_DENSE_FP8_CACHE", "0")
    ex_off = make_exl3_kernels()
    assert ex_off.sm121_rows is False and ex_off.fp8_prefill is False and ex_off.dense_fp8_cache_on is False
    fmt_off = Cascade3Exl3Format(rows_max=64, kernels=ex_off)
    assert fmt_off.bind(w_up, "block", device="cuda", rows=64).scalars["sm121_rows"] is False
    assert fmt_off.bind(w_up, "chunk", device="cuda", rows=4096).scalars["fp8_prefill"] is False
    assert sh_op.bind("block", device="cuda", rows=64)[0].op == "mlp.dense"
    assert sh_op.bind("chunk", device="cuda", rows=4096)[0].op == "mlp.dense"
    monkeypatch.delenv("QWEN38_CASCADE3_SM121_KERNELS")
    monkeypatch.delenv("QWEN38_CASCADE3_FP8_PREFILL")
    monkeypatch.delenv("QWEN38_CASCADE3_DENSE_FP8_CACHE")

    # 4. describe(..., device="cuda") wiring check (pure metadata + single shared kernel instances across layers).
    cfg_small = config_from_dict(_tiny_raw_config(marked=True, pattern="MEME*M*"))
    raw_small = _build_synthetic_bf16_tensors(cfg_small, seed=33)
    W_s = {
        "embeddings.weight": raw_small["backbone.embeddings.weight"],
        "norm_f.weight": raw_small["backbone.norm_f.weight"],
        "lm_head": raw_small["lm_head.weight"],
    }
    experts_s = {}
    up_s = torch.stack([b_up.t] * cfg_small.n_routed_experts)
    up_su = torch.stack([b_up.suh[0]] * cfg_small.n_routed_experts)
    up_sv = torch.stack([b_up.svh] * cfg_small.n_routed_experts)
    dn_s = torch.stack([b_dn.t] * cfg_small.n_routed_experts)
    dn_su = torch.stack([b_dn.suh[0]] * cfg_small.n_routed_experts)
    dn_sv = torch.stack([b_dn.svh] * cfg_small.n_routed_experts)
    for li, lt in enumerate(cfg_small.layer_types):
        W_s[f"layers.{li}.norm.weight"] = raw_small[f"backbone.layers.{li}.norm.weight"]
        m = f"layers.{li}.mixer."
        if lt == "mamba":
            for k in ("in_proj", "out_proj"):
                W_s[m + k] = raw_small[f"backbone.{m}{k}.weight"]
            for k in ("conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "D", "norm.weight"):
                W_s[m + k] = raw_small[f"backbone.{m}{k}"]
        elif lt == "attention":
            W_s[m + "qkv"] = torch.cat(
                [raw_small[f"backbone.{m}{k}.weight"] for k in ("q_proj", "k_proj", "v_proj")], dim=0
            )
            W_s[m + "o_proj"] = raw_small[f"backbone.{m}o_proj.weight"]
        elif lt == "moe":
            W_s[m + "gate.weight"] = raw_small[f"backbone.{m}gate.weight"]
            W_s[m + "gate.e_score_correction_bias"] = raw_small[f"backbone.{m}gate.e_score_correction_bias"]
            W_s[m + "shared_experts.up_proj"] = w_up
            W_s[m + "shared_experts.down_proj"] = w_dn
            experts_s[li] = Cascade3Exl3Relu2Bank.from_slabs(
                up_s, up_su, up_sv, dn_s, dn_su, dn_sv, logical_intermediate=192, gr=4, layer=li
            )

    loaded_s = LoadedCascade3(W=W_s, experts=experts_s, notes="exl3")
    model_cuda = describe(cfg_small, loaded_s, device="cuda", max_len=256)
    mamba_ops = [s.op for s in model_cuda.sites if isinstance(s.op, MixMamba2)]
    attn_ops = [s.op for s in model_cuda.sites if isinstance(s.op, Cascade3NoPEAttn)]
    moe_ops = [s.op for s in model_cuda.sites if s.op.name == "mlp.moe"]

    assert len(mamba_ops) == 3 and isinstance(mamba_ops[0].kernels, M2K.Mamba2SM121Kernels)
    assert all(op.kernels is mamba_ops[0].kernels for op in mamba_ops)
    assert len(attn_ops) == 2 and isinstance(attn_ops[0].kernels, KGQA.NoPEGQAKernels)
    assert all(op.kernels is attn_ops[0].kernels for op in attn_ops)
    assert len(moe_ops) == 2
    assert all(isinstance(op.experts.bank, KFP8.Cascade3Relu2FP8Bank) for op in moe_ops)
    assert all(isinstance(op.shared, Cascade3SharedRelu2Op) for op in moe_ops)
    assert all(isinstance(op.combine, Cascade3Combine) for op in moe_ops)
    assert isinstance(loaded_s._exl3_kernels, Cascade3Exl3Kernels)

    # A/B toggle: CASCADE3_FP8_MOE_PREFILL=0 keeps plain Cascade3Exl3Relu2Bank (NOT wrapped in FP8 bank).
    monkeypatch.setenv("QWEN38_CASCADE3_FP8_MOE_PREFILL", "0")
    model_fp16_moe = describe(cfg_small, loaded_s, device="cuda", max_len=256)
    moe_ops_off = [s.op for s in model_fp16_moe.sites if s.op.name == "mlp.moe"]
    assert all(type(op.experts.bank) is Cascade3Exl3Relu2Bank for op in moe_ops_off)
    monkeypatch.delenv("QWEN38_CASCADE3_FP8_MOE_PREFILL")

    # 5. Cascade3NoPEAttn.commit_layers_multi returns False cleanly on CPU & supports BF16 combine on CPU.
    fake_st = {attn_ops[0].k: torch.zeros((2, 16, 32), dtype=torch.bfloat16), attn_ops[0].v: torch.zeros((2, 16, 32), dtype=torch.bfloat16)}
    assert Cascade3NoPEAttn.commit_layers_multi(attn_ops, [(fake_st, {}, [0, 1])]) is False
    comb = Cascade3Combine(torch.bfloat16, E=4).bind("chunk", device="cpu")[0]
    yd_bf = torch.randn((6, 16), dtype=torch.bfloat16)
    ids_c = torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.int32)
    wts_c = torch.tensor([[1.0, 1.5], [0.5, 2.0], [1.25, 1.25]], dtype=torch.float32)
    out_c = comb(SimpleNamespace(), yd_bf, ids_c, wts_c)
    assert out_c.shape == (3, 16) and out_c.dtype == torch.bfloat16


# ------------------------------------------------------------------ 7. P0 & P1 Review Fix Regression Tests
def _pack_signs_i16(suh: torch.Tensor) -> torch.Tensor:
    """Pack +-1 fp16 signs into exllamav3 LSB-first int16 bitfields (`unpack_signs` inverse)."""
    bits = (suh.reshape(-1, 16) < 0).to(torch.int32)
    shifts = torch.arange(16, dtype=torch.int32)
    packed = (bits << shifts).sum(dim=-1).to(torch.uint16).view(torch.int16)
    return packed.contiguous()


def test_loader_strict_header_coverage_negative_cases(tmp_path):
    """P0.2: Header-only coverage map rejects missing expert parts, bad stacked mul1 words,
    wrong shapes (no broadcast), duplicate aliases, out-of-bounds experts, and mcg codebooks."""
    from tools import exl3_linear as X

    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=404)
    mul1_i32 = torch.tensor([MUL1 - (1 << 32)], dtype=torch.int32)

    exl3_base = dict(raw_w)

    def put_exl3(prefix: str, N_pad: int, K_pad: int, seed: int):
        exl3_base.pop(prefix + ".weight", None)
        b = X.random_block(N_pad, K_pad, 4, device="cpu", seed=seed)
        exl3_base[prefix + ".trellis"] = b.t
        exl3_base[prefix + ".suh"] = b.suh[0]
        exl3_base[prefix + ".svh"] = b.svh
        exl3_base[prefix + ".mul1"] = mul1_i32.clone()

    put_exl3("backbone.layers.0.mixer.in_proj", 384, cfg.hidden_size, seed=1)
    for e in range(cfg.n_routed_experts):
        put_exl3(f"backbone.layers.1.mixer.experts.{e}.up_proj", 256, cfg.hidden_size, seed=10 + e)
        put_exl3(f"backbone.layers.1.mixer.experts.{e}.down_proj", cfg.hidden_size, 256, seed=50 + e)

    # 1. Deleted expert component (.svh missing on one expert).
    bad_del = dict(exl3_base)
    del bad_del["backbone.layers.1.mixer.experts.3.up_proj.svh"]
    with pytest.raises(ValueError, match="missing .svh/.sv"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "del_svh", raw_cfg, bad_del), device="cpu", log=None)

    # 2. Missing .mul1 on a routed expert.
    bad_no_mul1 = dict(exl3_base)
    del bad_no_mul1["backbone.layers.1.mixer.experts.5.down_proj.mul1"]
    with pytest.raises(ValueError, match="mul1"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "no_mul1", raw_cfg, bad_no_mul1), device="cpu", log=None)

    # 3. Entire expert missing (silent hole in torch.empty previously!).
    bad_hole = {k: v for k, v in exl3_base.items() if not k.startswith("backbone.layers.1.mixer.experts.4.up_proj.")}
    with pytest.raises(ValueError, match="missing routed expert 4 up_proj"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "hole", raw_cfg, bad_hole), device="cpu", log=None)

    # 4. Wrong shape that would broadcast in copy_ (e.g. scalar suh [1] or mismatched BF16 expert shape).
    bad_bcast = dict(exl3_base)
    bad_bcast["backbone.layers.1.mixer.experts.2.up_proj.suh"] = torch.ones((1,), dtype=torch.float16)
    with pytest.raises(ValueError, match="shape"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "bcast", raw_cfg, bad_bcast), device="cpu", log=None)

    bad_bf16_sh = dict(raw_w)
    bad_bf16_sh["backbone.layers.1.mixer.experts.1.up_proj.weight"] = torch.zeros((256, cfg.hidden_size), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="intermediate"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "bf16_sh", raw_cfg, bad_bf16_sh), device="cpu", log=None)

    # 5. Duplicate sign alias (.suh AND .su) + duplicate canonical alias (backbone.norm_f.weight AND norm_f.weight).
    bad_dup_sign = dict(exl3_base)
    bad_dup_sign["backbone.layers.0.mixer.in_proj.su"] = _pack_signs_i16(exl3_base["backbone.layers.0.mixer.in_proj.suh"])
    with pytest.raises(ValueError, match="duplicate input sign aliases"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "dup_sign", raw_cfg, bad_dup_sign), device="cpu", log=None)

    bad_dup_key = dict(raw_w)
    bad_dup_key["norm_f.weight"] = raw_w["backbone.norm_f.weight"].clone()
    with pytest.raises(ValueError, match="Duplicate canonical tensor key"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "dup_key", raw_cfg, bad_dup_key), device="cpu", log=None)

    # 6. Out-of-bounds expert index.
    bad_oob = dict(raw_w)
    bad_oob[f"backbone.layers.1.mixer.experts.{cfg.n_routed_experts}.up_proj.weight"] = (
        raw_w["backbone.layers.1.mixer.experts.0.up_proj.weight"].clone()
    )
    with pytest.raises(ValueError, match="out of bounds"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "oob", raw_cfg, bad_oob), device="cpu", log=None)

    # 7. Stacked EXL3 with packed .su/.sv signs succeeds, AND corrupted stacked .mul1 word > 0 is rejected!
    stacked_ok = {k: v for k, v in exl3_base.items() if ".experts." not in k}
    E = cfg.n_routed_experts
    b_up = [X.random_block(256, cfg.hidden_size, 4, device="cpu", seed=100 + e) for e in range(E)]
    b_dn = [X.random_block(cfg.hidden_size, 256, 4, device="cpu", seed=200 + e) for e in range(E)]
    stacked_ok["backbone.layers.1.mixer.experts.up_proj.trellis"] = torch.stack([b.t for b in b_up], dim=0)
    stacked_ok["backbone.layers.1.mixer.experts.up_proj.su"] = torch.stack([_pack_signs_i16(b.suh[0]) for b in b_up], dim=0)
    stacked_ok["backbone.layers.1.mixer.experts.up_proj.sv"] = torch.stack([_pack_signs_i16(b.svh) for b in b_up], dim=0)
    stacked_ok["backbone.layers.1.mixer.experts.up_proj.mul1"] = mul1_i32.repeat(E)
    stacked_ok["backbone.layers.1.mixer.experts.down_proj.trellis"] = torch.stack([b.t for b in b_dn], dim=0)
    stacked_ok["backbone.layers.1.mixer.experts.down_proj.suh"] = torch.stack([b.suh[0] for b in b_dn], dim=0)
    stacked_ok["backbone.layers.1.mixer.experts.down_proj.svh"] = torch.stack([b.svh for b in b_dn], dim=0)
    stacked_ok["backbone.layers.1.mixer.experts.down_proj.mul1"] = mul1_i32.repeat(E)
    # Also confirm gate.weight FP16 -> FP32 widening stays intact!
    stacked_ok["backbone.layers.1.mixer.gate.weight"] = raw_w["backbone.layers.1.mixer.gate.weight"].to(torch.float16)

    _, loaded_stk, _ = load_cascade3_weights(
        _save_synthetic_checkpoint(tmp_path / "stacked_ok", raw_cfg, stacked_ok), device="cpu", log=None
    )
    assert isinstance(loaded_stk.experts[1], Cascade3Exl3Relu2Bank)
    assert loaded_stk.W["layers.1.mixer.gate.weight"].dtype == torch.float32

    bad_stk_mul1 = dict(stacked_ok)
    corrupt_m = mul1_i32.repeat(E).clone()
    corrupt_m[3] = 0x12345678  # Word 0 is valid; word 3 is corrupted!
    bad_stk_mul1["backbone.layers.1.mixer.experts.up_proj.mul1"] = corrupt_m
    with pytest.raises(ValueError, match=r"\[3\].*mul1"):
        load_cascade3_weights(_save_synthetic_checkpoint(tmp_path / "bad_stk_mul1", raw_cfg, bad_stk_mul1), device="cpu", log=None)


def test_commit_bounds_consumed_guard_preflight_and_interleaved_collapse(monkeypatch):
    """P0.3 + P1.4: Negative row indices rejected, consumed blocks cannot double-commit,
    preflight prevents partial double-apply, and interleaved Mamba+Attn collapses to 1+1 calls."""
    from engine.models.cascade3.attn import Cascade3NoPEAttn
    from engine.models.cascade3.guards import install_commit_guards

    cfg = config_from_dict(_tiny_raw_config(marked=True, pattern="M*M*M*"))
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=505)
    W = {
        "embeddings.weight": raw_w["backbone.embeddings.weight"],
        "norm_f.weight": raw_w["backbone.norm_f.weight"],
        "lm_head": raw_w["lm_head.weight"],
    }
    for li, lt in enumerate(cfg.layer_types):
        W[f"layers.{li}.norm.weight"] = raw_w[f"backbone.layers.{li}.norm.weight"]
        m = f"layers.{li}.mixer."
        if lt == "mamba":
            for k in ("in_proj", "out_proj"):
                W[m + k] = raw_w[f"backbone.{m}{k}.weight"]
            for k in ("conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "D", "norm.weight"):
                W[m + k] = raw_w[f"backbone.{m}{k}"]
        elif lt == "attention":
            W[m + "qkv"] = torch.cat([raw_w[f"backbone.{m}{k}.weight"] for k in ("q_proj", "k_proj", "v_proj")], dim=0)
            W[m + "o_proj"] = raw_w[f"backbone.{m}o_proj.weight"]

    rt = Runtime(describe(cfg, LoadedCascade3(W=W, experts={}), device="cpu", max_len=64), "cpu", 64)
    install_commit_guards(rt)

    # 1. Negative row index [0, -1] rejected (even though parents[-1] == 0 in a 2-node chain!).
    st = rt.new_state(64)
    rt.prompt(st, [1, 2, 3])
    rt.verify([4, 5], [-1, 0], st)
    with pytest.raises(ValueError, match="outside"):
        rt.commit(st, [0, -1])
    with pytest.raises(ValueError, match="outside"):
        rt.commit(st, [0, 5])

    # 2. Repeated commit of a consumed block raises ValueError.
    rt.commit(st, [0, 1])
    assert st.block is None and st.length == 5
    with pytest.raises(ValueError, match="no uncommitted block"):
        rt.commit(st, [0])

    # 3. commit_multi also rejects [0, -1] and consumed blocks BEFORE mutating any lane.
    st_a, st_b = rt.new_state(64), rt.new_state(64)
    rt.prompt(st_a, [1, 2, 3])
    rt.prompt(st_b, [4, 5, 6])
    rt.verify_multi([([7, 8], [-1, 0], st_a), ([9, 10], [-1, 0], st_b)])
    with pytest.raises(ValueError, match="outside"):
        rt.commit_multi([(st_a, [0, 1]), (st_b, [0, -1])])
    assert st_a.length == 3 and st_a.block is not None and st_b.length == 3 and st_b.block is not None

    # 4. Interleaved M*M*M* collapses to EXACTLY 1 MixMamba2 call (3 ops) + 1 Cascade3NoPEAttn call (3 ops)!
    mamba_calls = []
    attn_calls = []

    def _rec_mamba_multi(cls, ops, entries):
        mamba_calls.append([op.layer for op in ops])
        return True

    def _rec_attn_multi(cls, ops, entries):
        attn_calls.append([op.layer for op in ops])
        return True

    with monkeypatch.context() as mp:
        mp.setattr(MixMamba2, "can_commit_layers_multi", classmethod(lambda cls, ops, entries: True))
        mp.setattr(MixMamba2, "commit_layers_multi", classmethod(_rec_mamba_multi))
        mp.setattr(Cascade3NoPEAttn, "can_commit_layers_multi", classmethod(lambda cls, ops, entries: True))
        mp.setattr(Cascade3NoPEAttn, "commit_layers_multi", classmethod(_rec_attn_multi))
        rt.commit_multi([(st_a, [0, 1]), (st_b, [0])])

    assert mamba_calls == [[0, 2, 4]], f"Expected 1 collapsed Mamba call, got {mamba_calls}"
    assert attn_calls == [[1, 3, 5]], f"Expected 1 collapsed Attn call, got {attn_calls}"
    assert st_a.length == 5 and st_a.block is None
    assert st_b.length == 4 and st_b.block is None

    # 5. Preflight prevents group 0 from mutating when group 1 fails preflight!
    st_c, st_d = rt.new_state(64), rt.new_state(64)
    st_c_ref = rt.new_state(64)
    rt.prompt(st_c, [1, 2, 3])
    rt.prompt(st_c_ref, [1, 2, 3])
    rt.prompt(st_d, [4, 5, 6])
    rt.verify_multi([([7, 8, 9], [-1, 0, 0], st_c), ([10, 11, 12], [-1, 0, 0], st_d)])
    mamba_mut_calls = []
    with monkeypatch.context() as mp:
        mp.setattr(MixMamba2, "can_commit_layers_multi", classmethod(lambda cls, ops, entries: True))
        mp.setattr(
            MixMamba2,
            "commit_layers_multi",
            classmethod(lambda cls, ops, entries: (mamba_mut_calls.append(len(ops)), True)[1]),
        )
        mp.setattr(Cascade3NoPEAttn, "can_commit_layers_multi", classmethod(lambda cls, ops, entries: False))
        rt.commit_multi([(st_c, [0, 2]), (st_d, [0, 1])])
    assert mamba_mut_calls == [], "Preflight must prevent group 0 from executing when group 1 is ineligible"
    assert st_c.length == 5 and st_c.block is None and st_d.length == 5 and st_d.block is None

    # Verify fallback state matches sequential decode reference!
    rt.decode(7, st_c_ref); st_c_ref.length += 1
    rt.decode(9, st_c_ref); st_c_ref.length += 1
    for k in st_c.sections():
        assert torch.equal(st_c[k], st_c_ref[k])

    # 6. If a buggy group returns False AFTER an earlier group already mutated, raise RuntimeError (no double-apply!).
    rt.verify_multi([([13, 14], [-1, 0], st_c), ([15, 16], [-1, 0], st_d)])
    with monkeypatch.context() as mp:
        mp.setattr(MixMamba2, "can_commit_layers_multi", classmethod(lambda cls, ops, entries: True))
        mp.setattr(MixMamba2, "commit_layers_multi", classmethod(lambda cls, ops, entries: True))
        mp.setattr(Cascade3NoPEAttn, "can_commit_layers_multi", classmethod(lambda cls, ops, entries: True))
        mp.setattr(Cascade3NoPEAttn, "commit_layers_multi", classmethod(lambda cls, ops, entries: False))
        with pytest.raises(RuntimeError, match="already mutated state"):
            rt.commit_multi([(st_c, [0, 1]), (st_d, [0, 1])])


def test_sequential_write_fp8_moe_sorted_of_pair_and_combine_invariance():
    """P1.1: Cascade3Experts(bf16_pair=True) dispatches to moe_relu2_chunk_sorted_bf16 returning
    `(yd_sorted, sorted_of_pair)`, and Cascade3Combine gathers via `sorted_of_pair` in ascending expert ID order."""
    from types import SimpleNamespace

    from engine.methods.ops.base import Props
    from engine.models.cascade3.moe import Cascade3Combine, Cascade3Experts

    T, S, X_dim, E = 5, 6, 32, 8
    g = torch.Generator().manual_seed(707)
    x = torch.randn((T, X_dim), generator=g, dtype=torch.bfloat16)
    ids = torch.tensor(
        [
            [5, 1, 7, 2, 0, 4],
            [3, -1, 6, 1, E, 2],
            [7, 6, 5, 4, 3, 2],
            [0, 1, 2, 3, 4, 5],
            [-1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    wts = torch.rand((T, S), generator=g, dtype=torch.float32) * 2.5

    # Build a synthetic pair-ordered output and its exact expert-sorted permutation (`sorted_of_pair`).
    yd_pair = (torch.randn((T * S, X_dim), generator=g) * 0.5).to(torch.bfloat16)
    flat_ids = ids.reshape(-1)
    valid_mask = (flat_ids >= 0) & (flat_ids < E)
    valid_pairs = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    order = valid_pairs[torch.argsort(flat_ids[valid_pairs], stable=True)]
    yd_sorted = torch.zeros_like(yd_pair)
    yd_sorted[: order.numel()] = yd_pair[order]
    sorted_of_pair = torch.full((T * S,), -1, dtype=torch.int32)
    sorted_of_pair[order] = torch.arange(order.numel(), dtype=torch.int32)

    calls = []

    class _FakeSortedFP8Bank:
        E = 8
        I = 64
        logical_intermediate = 48

        @staticmethod
        def chunk_props():
            return Props(True, "R", False)

        def moe_relu2_chunk_sorted_bf16(self, x_in, ids_in):
            calls.append(("sorted", tuple(x_in.shape), tuple(ids_in.shape)))
            return yd_sorted, sorted_of_pair

        def moe_relu2_chunk_bf16(self, x_in, ids_in):
            raise AssertionError("Should prefer sequential moe_relu2_chunk_sorted_bf16 over scatter")

    ex_op = Cascade3Experts(_FakeSortedFP8Bank(), bf16_pair=True)
    ex_step = ex_op.bind("chunk", device="cuda")[0]
    assert ex_step.props == Props(True, "R", False)
    assert ex_step.lanes == "once"
    assert ex_step.scalars["sorted_pair"] is True

    ret = ex_step(SimpleNamespace(), x, ids)
    assert isinstance(ret, tuple) and len(ret) == 2
    assert ret[0] is yd_sorted and ret[1] is sorted_of_pair
    assert calls == [("sorted", (T, X_dim), (T, S))]

    comb_step = Cascade3Combine(torch.bfloat16, E=E).bind("chunk", device="cpu")[0]
    out_sorted = comb_step(SimpleNamespace(), ret, ids, wts)
    out_pair = comb_step(SimpleNamespace(), yd_pair, ids, wts)
    assert torch.equal(out_sorted, out_pair), "sorted_of_pair gather-combine must equal pair-ordered combine"
    assert torch.equal(out_sorted[-1], torch.zeros(X_dim, dtype=torch.bfloat16)), "all-invalid row must be zero"

    # Slot-order permutation invariance (ascending expert-ID accumulation).
    perm = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long)
    ids_p = ids[:, perm].contiguous()
    wts_p = wts[:, perm].contiguous()
    sop_p = sorted_of_pair.view(T, S)[:, perm].reshape(-1).contiguous()
    out_perm = comb_step(SimpleNamespace(), (yd_sorted, sop_p), ids_p, wts_p)
    assert torch.equal(out_sorted, out_perm), "Combine must be bit-invariant under slot permutation"


def test_prefill_joint_ok_rejects_t1_continuation_without_prompt_rows(tmp_path):
    """P0.6: `_prefill_joint_ok` rejects `T == 1, start > 0` when `caps.prompt_rows` is False (slot 0 & side slots)."""
    from dataclasses import replace

    from engine.models.cascade3.describe import build_serving

    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    ckpt = _save_synthetic_checkpoint(tmp_path, raw_cfg, _build_synthetic_bf16_tensors(cfg, seed=606))
    srv, _ = build_serving(ckpt, max_len=128, device="cpu", check=False, arch_side_slots=True, log=None)
    srv.fn._joint_prefill = True

    # Cold 1-token prompt at start=0 is allowed.
    assert srv._prefill_joint_ok(1, 0) is True
    # Advance to start=8.
    srv.forward(torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long), 0, prompt=True)
    assert srv.kv.length == 8
    # 1-token continuation after cached prefix MUST be rejected when prompt_rows=False!
    assert srv.caps.prompt_rows is False
    assert srv._prefill_joint_ok(1, 8) is False
    # 2-token continuation at start=8 IS allowed.
    assert srv._prefill_joint_ok(2, 8) is True
    # Side slots MUST also inherit the hardened `_prefill_joint_ok` guard!
    side, _ = srv.side_slot(128)
    side.forward(torch.tensor([1, 2, 3, 4], dtype=torch.long), 0, prompt=True)
    assert side._prefill_joint_ok(1, 4) is False
    assert side._prefill_joint_ok(2, 4) is True
    # When prompt_rows=True, T=1 continuation IS allowed.
    srv.caps = replace(srv.caps, prompt_rows=True)
    assert srv._prefill_joint_ok(1, 8) is True


def test_graph_eligibility_selfcheck_fail_workspace_and_mamba_fused_prefill(tmp_path, monkeypatch):
    """P0.4 + P0.5 + P1.2: Graph capture gated on kernel graph_safe via FAMILY.graphs BEFORE self_check,
    failed self_check disables ALL verification paths (including joint_verify/joint_plain), bounded
    attention workspace reuses one backing pointer, and MixMamba2 dispatches to `prefill_fused` +
    `CASCADE3_MAMBA_BF16_BMM` knob."""
    from dataclasses import replace
    from types import SimpleNamespace

    from engine.methods.serving.serving import Serving, WindowServing
    from engine.models.cascade3.describe import FAMILY, _graphs_enabled, build_serving
    from engine.models.cascade3.guards import ops_graph_safe, set_last_graph_safe
    from engine.settings import KNOBS, SETTINGS
    from tools import k_mamba2_sm121 as M2K
    from tools import k_nope_gqa as KGQA

    assert "engine/models/cascade3/guards.py" in manifest().modules

    # 1. Graph eligibility gating on CUDA for host-sync fallback kernels BEFORE self_check via FAMILY.graphs.
    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=707)
    ckpt = _save_synthetic_checkpoint(tmp_path / "bf16_ckpt", raw_cfg, raw_w)
    _, loaded_bf16, _ = load_cascade3_weights(ckpt, device="cpu", log=None)

    m_fallback = describe(cfg, loaded_bf16, device="cpu", max_len=128)
    assert ops_graph_safe(m_fallback.ops(), "cpu") is True
    assert ops_graph_safe(m_fallback.ops(), "cuda") is False, "Host-sync fallbacks must not be CUDA graph-safe"
    assert m_fallback.sites[0].op.graph_safe("cuda") is False   # MixMamba2 without CUDA kernels
    assert m_fallback.sites[1].op.experts.graph_safe("cuda") is False  # Plain BF16 MoE bank
    assert m_fallback.sites[2].op.graph_safe("cuda") is False   # Cascade3NoPEAttn without CUDA kernels

    # describe(..., device="cuda") on BF16 fallback sets last_graph_safe=False -> FAMILY.graphs() is False
    # BEFORE Serving.__init__ allocates GraphCache or build.py runs self_check!
    m_cuda_bf16 = describe(cfg, loaded_bf16, device="cuda", max_len=128)
    assert ops_graph_safe(m_cuda_bf16.ops(), "cuda") is False
    assert _graphs_enabled() is False and FAMILY.graphs() is False

    rt_cpu = Runtime(m_fallback, "cpu", 128)
    rt_fake_cuda = SimpleNamespace(
        model=m_fallback,
        device=torch.device("cuda"),
        backend=SimpleNamespace(device=torch.device("cuda"), can_capture=True, streams=False, pinned=False),
        classed=rt_cpu.classed,
        new_state=lambda cap, paged=True: rt_cpu.new_state(cap, paged=paged),
    )
    srv_gated = Serving(rt_fake_cuda, 128, FAMILY, cfg)
    assert srv_gated.gc is None, "Serving must disable GraphCache via FAMILY.graphs when fallback host-sync ops are active"
    set_last_graph_safe(True)

    # 2. Failed self_check disables ALL verification paths (joint_verify, joint_plain, JointServing, graphs)
    #    via build_serving / install_cascade3_runtime_guards!
    def _bad_describe(c, ld, dev, ml):
        m = describe(c, ld, dev, ml)
        orig_attn = m.sites[2].op
        orig_bind = orig_attn.bind

        def _poison_block(regime, device=None, rows=None):
            steps = orig_bind(regime, device, rows)
            if regime == "block":
                s0 = steps[0]
                orig_fn = s0.fn

                def _bad_fn(ctx, n):
                    y = orig_fn(ctx, n)
                    if n.shape[0] == 2:
                        y = y + 1.0
                    return y

                return [replace(s0, fn=_bad_fn)]
            return steps

        orig_attn.bind = _poison_block
        return m

    bad_fam = replace(FAMILY, describe=_bad_describe, check_prompt=lambda tok: [1, 2, 3, 4, 5, 6])
    srv_bad, info_bad = build_serving(ckpt, max_len=128, device="cpu", check=True, log=None, family=bad_fam)
    assert info_bad["self_check"]["ok"] is False
    assert srv_bad.caps.joint_verify is False
    assert srv_bad.caps.joint_plain is False
    assert srv_bad.gc is None
    assert not hasattr(srv_bad, "forward_tree_multi")
    assert isinstance(srv_bad, WindowServing)
    assert getattr(srv_bad.fn, "_joint_graphs", False) is False
    side_bad, _ = srv_bad.side_slot(128)
    assert side_bad.caps.joint_verify is False and not hasattr(side_bad, "forward_tree_multi")

    # 3. P0.5 bounded shared NoPE GQA workspace reuses one fixed backing allocation & prices into CostModel.
    ak = KGQA.NoPEGQAKernels(hq=32, hk=2, d=128, max_rows=64, max_len=32768)
    assert ak.workspace_bytes() == 64 * 32 * 64 * 130 * 4
    w1 = ak.get_workspace(M_tot=8, ns=4, device="cpu")
    w2 = ak.get_workspace(M_tot=32, ns=16, device="cpu")
    w3 = ak.get_workspace(M_tot=64, ns=64, device="cpu")
    assert w1["pm"].data_ptr() == w2["pm"].data_ptr() == w3["pm"].data_ptr()
    assert w1["pl"].data_ptr() == w2["pl"].data_ptr() == w3["pl"].data_ptr()
    assert w1["pacc"].data_ptr() == w2["pacc"].data_ptr() == w3["pacc"].data_ptr()
    assert len(ak._ws) == 1

    # 4. P1.2: CASCADE3_MAMBA_BF16_BMM knob + MixMamba2 fused chunk prefill wiring + snap() + exact_chunk bypass.
    assert "CASCADE3_MAMBA_BF16_BMM" in KNOBS
    assert KNOBS["CASCADE3_MAMBA_BF16_BMM"][1] == "engine/models/cascade3/describe.py"
    monkeypatch.delenv("QWEN38_CASCADE3_MAMBA_BF16_BMM", raising=False)
    assert SETTINGS.get("CASCADE3_MAMBA_BF16_BMM") == "1"
    monkeypatch.setenv("QWEN38_CASCADE3_MAMBA_BF16_BMM", "0")
    assert SETTINGS.get("CASCADE3_MAMBA_BF16_BMM") == "0"
    m_bf16_off = describe(cfg, loaded_bf16, device="cuda", max_len=256)
    assert m_bf16_off.sites[0].op.kernels.bf16_bmm is False
    monkeypatch.delenv("QWEN38_CASCADE3_MAMBA_BF16_BMM", raising=False)
    m_bf16_on = describe(cfg, loaded_bf16, device="cuda", max_len=256)
    assert m_bf16_on.sites[0].op.kernels.bf16_bmm is True
    assert hasattr(m_bf16_on.sites[0].op.kernels, "prefill_fused")

    # Verify MixMamba2 calls prefill_fused BEFORE unfused conv+ssd and preserves snap() & exact_chunk bypass!
    fused_calls = []

    class _SpyMambaKernels(M2K.Mamba2SM121Kernels):
        supports_cpu_prefill_fused = True

        def prefill_fused(self, proj, conv_st, S0, wc, cb, A, d_skip, dt_bias, **kw):
            fused_calls.append(int(proj.shape[0]))
            return M2K.mamba2_chunk_ssd_fused(proj, conv_st, S0, wc, cb, A, d_skip, dt_bias, **kw)

    m_fused = describe(cfg, loaded_bf16, device="cpu", max_len=256, exact_chunk=False, mamba_kernels=_SpyMambaKernels(n_groups=cfg.n_groups))
    m_ref = describe(cfg, loaded_bf16, device="cpu", max_len=256, exact_chunk=False, mamba_kernels=None)
    rt_fused = Runtime(m_fused, "cpu", 256)
    rt_ref = Runtime(m_ref, "cpu", 256)
    st_f, st_r = rt_fused.new_state(256), rt_ref.new_state(256)
    snaps = []
    prompt_toks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    out_f = rt_fused.chunks([(st_f, prompt_toks, "last")], snap=lambda p, names, st: snaps.append(names))[0]["logits"]
    out_r = rt_ref.chunks([(st_r, prompt_toks, "last")])[0]["logits"]
    assert fused_calls == [10], f"Expected prefill_fused called once with T=10, got {fused_calls}"
    assert snaps == [("m2.S.0", "m2.conv.0")]
    assert torch.equal(out_f, out_r)
    assert torch.equal(st_f["m2.S.0"], st_r["m2.S.0"])
    assert torch.equal(st_f["m2.conv.0"], st_r["m2.conv.0"])

    # When exact_chunk=True, prefill_fused MUST be bypassed!
    fused_calls.clear()
    m_exact = describe(cfg, loaded_bf16, device="cpu", max_len=256, exact_chunk=True, mamba_kernels=_SpyMambaKernels(n_groups=cfg.n_groups))
    rt_exact = Runtime(m_exact, "cpu", 256)
    st_e = rt_exact.new_state(256)
    rt_exact.prompt(st_e, prompt_toks)
    assert fused_calls == [], f"exact_chunk=True must bypass prefill_fused, got {fused_calls}"


def test_nope_workspace_canonical_device_single_alloc_and_oversize_refusal(monkeypatch):
    """P0.3: `_canon_device('cuda') == _canon_device('cuda:0')`, single shared workspace allocation
    with identical `data_ptr()`, and RuntimeError refusal on oversize requests after init."""
    from tools import k_nope_gqa as KGQA

    # 1. Canonical device mapping: indexless 'cuda' resolves to concrete 'cuda:<idx>'.
    assert KGQA._canon_device("cuda") == KGQA._canon_device("cuda:0")
    assert KGQA._canon_device(torch.device("cuda")).index == (
        torch.cuda.current_device() if torch.cuda.is_available() else 0
    )
    assert KGQA._canon_device("cpu") == torch.device("cpu")

    # 2. Single allocation & identical data_ptr() across varying (M_tot, ns) up to max_rows/max_ns.
    ak = KGQA.NoPEGQAKernels(hq=32, hk=2, d=128, max_rows=64, max_len=32768)
    w1 = ak.get_workspace(M_tot=4, ns=2, device="cpu")
    w2 = ak.get_workspace(M_tot=32, ns=32, device="cpu")
    w3 = ak.get_workspace(M_tot=64, ns=ak.max_ns, device="cpu")
    assert len(ak._ws) == 1
    assert w1["pm"].data_ptr() == w2["pm"].data_ptr() == w3["pm"].data_ptr()
    assert w1["pl"].data_ptr() == w2["pl"].data_ptr() == w3["pl"].data_ptr()
    assert w1["pacc"].data_ptr() == w2["pacc"].data_ptr() == w3["pacc"].data_ptr()

    # 3. Oversize request after allocation MUST raise RuntimeError (never silently reallocate!).
    with pytest.raises(RuntimeError, match="refusing to reallocate"):
        ak.get_workspace(M_tot=65, ns=ak.max_ns, device="cpu")

    # 4. Verify indexless 'cuda' vs 'cuda:0' hit the EXACT SAME `_ws` slot (even on CPU via fake backing entry).
    ak_cuda = KGQA.NoPEGQAKernels(hq=32, hk=2, d=128, max_rows=16, max_len=8192)
    alloc_elems = 16 * 32 * max(2, ak_cuda.max_ns)
    dummy = torch.empty(alloc_elems * 130, dtype=torch.float32, device="cpu")
    cdev = KGQA._canon_device("cuda")
    ak_cuda._ws[cdev] = (alloc_elems, dummy[:alloc_elems], dummy[alloc_elems : 2 * alloc_elems], dummy[2 * alloc_elems :])
    va = ak_cuda.get_workspace(M_tot=4, ns=2, device=torch.device("cuda"))
    vb = ak_cuda.get_workspace(M_tot=8, ns=2, device=torch.device("cuda", cdev.index))
    assert len(ak_cuda._ws) == 1
    assert va["pm"].data_ptr() == vb["pm"].data_ptr()
    assert va["pl"].data_ptr() == vb["pl"].data_ptr()
    assert va["pacc"].data_ptr() == vb["pacc"].data_ptr()

    # 5. Live CUDA check when available.
    if torch.cuda.is_available():
        ak_gpu = KGQA.NoPEGQAKernels(hq=32, hk=2, d=128, max_rows=16, max_len=8192, device=torch.device("cuda"))
        assert len(ak_gpu._ws) == 1
        g1 = ak_gpu.get_workspace(M_tot=4, ns=2, device=torch.device("cuda"))
        g2 = ak_gpu.get_workspace(M_tot=16, ns=ak_gpu.max_ns, device=torch.device("cuda", torch.cuda.current_device()))
        assert len(ak_gpu._ws) == 1
        assert g1["pm"].data_ptr() == g2["pm"].data_ptr()


def test_logical_commit_bounds_all_item_prevalidation_and_attn_preflight(tmp_path):
    """P0.4: Logical commit bounds reject `[0, 1]` on a 1-row lane padded to 4 rows, ALL-item
    pre-validation runs before sequential fallback / empty-path consumption, and
    `Cascade3NoPEAttn.can_commit_layers_multi` mirrors all `nope_gqa.cu` layout & capacity checks."""
    from types import SimpleNamespace

    from engine.models.cascade3.attn import Cascade3NoPEAttn
    from engine.models.cascade3.describe import build_serving

    raw_cfg = _tiny_raw_config(marked=True, pattern="M*M*")
    cfg = config_from_dict(raw_cfg)
    ckpt = _save_synthetic_checkpoint(tmp_path, raw_cfg, _build_synthetic_bf16_tensors(cfg, seed=818))
    srv0, _ = build_serving(ckpt, max_len=128, device="cpu", check=False, arch_side_slots=True, log=None)
    srv1, _ = srv0.side_slot(128)
    rt = srv0.fn

    srv0.forward(torch.tensor([1, 2, 3], dtype=torch.long), 0, prompt=True)
    srv1.forward(torch.tensor([4, 5, 6], dtype=torch.long), 0, prompt=True)

    # 1. Stage a 4-row physical block whose logical verified width is 1 (simulating joint padding of 1->4).
    rt.verify([7, 7, 7, 7], [-1, 0, 1, 2], srv0.st)
    srv0.st._logical_block_len = 1
    with pytest.raises(ValueError, match="outside logical bounds"):
        rt.commit(srv0.st, [0, 1])
    assert srv0.st.length == 3 and srv0.st.block is not None

    # Valid commit of row [0] succeeds and clears both block and _logical_block_len.
    rt.commit(srv0.st, [0])
    assert srv0.st.length == 4 and srv0.st.block is None and srv0.st._logical_block_len is None

    # 2. Real forward_tree_multi with mixed widths (lane 0: 1 row, lane 1: 4 rows) + logical bound enforcement!
    srv0.forward_tree_multi([
        (srv0, torch.tensor([8], dtype=torch.long), [-1], 4),
        (srv1, torch.tensor([9, 10, 11, 12], dtype=torch.long), [-1, 0, 1, 2], 3),
    ])
    assert srv0.st._logical_block_len == 1 and srv1.st._logical_block_len == 4
    # Even if srv0.st.block had physical padding (or 1 row), committing [0, 1] on srv0 must fail
    # BEFORE mutating srv1!
    with pytest.raises(ValueError, match="outside logical bounds"):
        rt.commit_multi([(srv1.st, [0, 1]), (srv0.st, [0, 1])])
    assert srv1.st.length == 3 and srv1.st.block is not None
    assert srv0.st.length == 4 and srv0.st.block is not None

    # 3. ALL-item pre-validation runs BEFORE empty-path consumption and BEFORE sequential fallback (`trace`).
    with pytest.raises(ValueError, match="outside logical bounds"):
        rt.commit_multi([(srv1.st, []), (srv0.st, [0, -1])])
    assert srv1.st.block is not None, "Empty-path lane must NOT be consumed when another lane fails validation"

    # Duplicate state rejected even when forced into sequential path (`trace` non-None).
    with pytest.raises(ValueError, match="distinct states"):
        rt.commit_multi([(srv0.st, [0]), (srv0.st, [0])], trace=SimpleNamespace())
    assert srv0.st.length == 4 and srv0.st.block is not None

    # Clean commit succeeds.
    rt.commit_multi([(srv0.st, [0]), (srv1.st, [0, 1, 2])])
    assert srv0.st.length == 5 and srv1.st.length == 6

    # 4. Cascade3NoPEAttn.can_commit_layers_multi mirrors all nope_gqa.cu layout & capacity checks!
    attn_ops = [s.op for s in rt.model.sites if isinstance(s.op, Cascade3NoPEAttn)]
    fake_kern = SimpleNamespace(kv_commit_layers_multi=lambda *a, **k: None)
    for op in attn_ops:
        op.kernels = fake_kern

    class _FakeCudaTensor:
        def __init__(self, shape, strides, dtype=torch.bfloat16, dev="cuda:0"):
            self.shape = tuple(shape)
            self._strides = tuple(strides)
            self.dtype = dtype
            self.is_cuda = True
            self.device = torch.device(dev)

        def dim(self):
            return len(self.shape)

        def stride(self, i):
            return self._strides[i]

    class _FakeState:
        def __init__(self, length: int, data: dict):
            self.length = length
            self._data = data

        def __getitem__(self, k):
            return self._data[k]

    def _make_entry(cap_k=32, cap_v=32, length=10, ks=(4096, 128, 1), vs=(4096, 128, 1), d=128, hk=2):
        st_d = {}
        for op in attn_ops:
            st_d[op.k] = _FakeCudaTensor((hk, cap_k, d), ks)
            st_d[op.v] = _FakeCudaTensor((hk, cap_v, d), vs)
        return (_FakeState(length, st_d), {}, [0, 2, 3])  # moved path: max_r=3 -> needs L0+3 < cap

    # Baseline valid moved commit passes preflight (match attn_ops head_dim!).
    d_op = attn_ops[0].D
    hk_op = attn_ops[0].hk
    ks_ok = (32 * d_op, d_op, 1)
    assert Cascade3NoPEAttn.can_commit_layers_multi(
        attn_ops, [_make_entry(d=d_op, hk=hk_op, ks=ks_ok, vs=ks_ok), _make_entry(d=d_op, hk=hk_op, ks=ks_ok, vs=ks_ok)]
    ) is True
    # vc capacity too small even when kc fits!
    assert Cascade3NoPEAttn.can_commit_layers_multi(
        attn_ops, [_make_entry(cap_k=32, cap_v=13, length=10, d=d_op, hk=hk_op, ks=ks_ok, vs=ks_ok)]
    ) is False
    # Non-8-multiple stride(1) rejected.
    assert Cascade3NoPEAttn.can_commit_layers_multi(
        attn_ops, [_make_entry(d=d_op, hk=hk_op, ks=(32 * d_op, d_op + 2, 1), vs=ks_ok)]
    ) is False
    # Non-unit inner stride(2) rejected.
    assert Cascade3NoPEAttn.can_commit_layers_multi(
        attn_ops, [_make_entry(d=d_op, hk=hk_op, ks=ks_ok, vs=(32 * d_op, d_op, 2))]
    ) is False
    # Cross-layer stride mismatch within an 8-layer chunk rejected!
    e_mix = _make_entry(d=d_op, hk=hk_op, ks=ks_ok, vs=ks_ok)
    e_mix[0][attn_ops[1].k]._strides = (64 * d_op, d_op, 1)
    assert Cascade3NoPEAttn.can_commit_layers_multi(attn_ops, [e_mix]) is False


def test_loader_negative_byte_ranges_dup_json_and_normalized_expert_collision(tmp_path):
    """P1.3: Loader rejects negative offsets, out-of-bounds end_off, overlapping byte ranges,
    duplicate JSON header keys, and leading-zero normalized expert collisions (`01` vs `1`)."""
    import struct

    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)

    def _write_bad_ckpt_dir(name: str, header_json: bytes, payload_len: int = 64) -> str:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(raw_cfg))
        with open(d / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(header_json)))
            f.write(header_json)
            f.write(b"\x00" * payload_len)
        return str(d)

    # 1. Negative start offset.
    d_neg = _write_bad_ckpt_dir(
        "neg",
        b'{"a":{"dtype":"BF16","shape":[8],"data_offsets":[-4,12]}}',
    )
    with pytest.raises(ValueError, match="out of shard data bounds"):
        load_cascade3_weights(d_neg, device="cpu", log=None)

    # 2. Out-of-bounds end_off past EOF.
    d_oob = _write_bad_ckpt_dir(
        "oob",
        b'{"a":{"dtype":"BF16","shape":[8],"data_offsets":[0,80]}}',
        payload_len=64,
    )
    with pytest.raises(ValueError, match="out of shard data bounds"):
        load_cascade3_weights(d_oob, device="cpu", log=None)

    # 3. Overlapping byte ranges between two tensors.
    d_ovl = _write_bad_ckpt_dir(
        "ovl",
        b'{"a":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[8],"data_offsets":[8,24]}}',
        payload_len=64,
    )
    with pytest.raises(ValueError, match="overlapping tensor byte ranges"):
        load_cascade3_weights(d_ovl, device="cpu", log=None)

    # 4. Duplicate JSON header key.
    d_dup = _write_bad_ckpt_dir(
        "dup",
        b'{"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"a":{"dtype":"BF16","shape":[4],"data_offsets":[8,16]}}',
        payload_len=64,
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_cascade3_weights(d_dup, device="cpu", log=None)

    # 5. Leading-zero normalized expert collision (`experts.01` vs `experts.1`).
    raw_w = _build_synthetic_bf16_tensors(cfg, seed=919)
    bad_norm_dup = dict(raw_w)
    bad_norm_dup["backbone.layers.1.mixer.experts.01.up_proj.weight"] = (
        raw_w["backbone.layers.1.mixer.experts.1.up_proj.weight"].clone()
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cascade3_weights(
            _save_synthetic_checkpoint(tmp_path / "norm_dup", raw_cfg, bad_norm_dup),
            device="cpu",
            log=None,
        )


def test_fp8_dense_skip_knob_and_format_binding(monkeypatch):
    """P1.2: `CASCADE3_FP8_DENSE_SKIP` knob & selective projection format binding (`all` vs subset)."""
    from engine.methods.ops.mix_mamba2 import MixMamba2
    from engine.models.cascade3.attn import Cascade3NoPEAttn
    from engine.models.cascade3.describe import parse_fp8_dense_skip
    from engine.models.cascade3.exl3_format import Cascade3Exl3Weight, Cascade3SharedRelu2Op
    from engine.models.cascade3.moe import Cascade3Exl3Relu2Bank
    from engine.settings import KNOBS, SETTINGS
    from tools import exl3_linear as X

    assert "CASCADE3_FP8_DENSE_SKIP" in KNOBS
    assert KNOBS["CASCADE3_FP8_DENSE_SKIP"][1] == "engine/models/cascade3/describe.py"
    monkeypatch.delenv("QWEN38_CASCADE3_FP8_DENSE_SKIP", raising=False)
    assert SETTINGS.get("CASCADE3_FP8_DENSE_SKIP") == ""

    assert parse_fp8_dense_skip("") == frozenset()
    assert parse_fp8_dense_skip("all") == frozenset(("mamba_in", "mamba_out", "attn_qkv", "attn_o", "shared"))
    assert parse_fp8_dense_skip(" mamba_in , ATTN_QKV ") == frozenset(("mamba_in", "attn_qkv"))
    with pytest.raises(ValueError, match="Unknown CASCADE3_FP8_DENSE_SKIP"):
        parse_fp8_dense_skip("mamba_in,bogus_tag")

    # Build a synthetic EXL3 LoadedCascade3 (M + E + *) so every dense projection is EXL3.
    cfg = config_from_dict(_tiny_raw_config(marked=True, pattern="ME*"))
    raw = _build_synthetic_bf16_tensors(cfg, seed=929)

    def _mk_exl3(N_pad: int, K_pad: int, N_unpad: int, seed: int) -> Cascade3Exl3Weight:
        b = X.random_block(N_pad, K_pad, 4, device="cpu", seed=seed)
        return Cascade3Exl3Weight(b.t, b.suh, b.svh, in_features=K_pad, out_features=N_pad, out_unpadded=N_unpad)

    H = cfg.hidden_size
    I = cfg.mamba_num_heads * cfg.mamba_head_dim
    CD = I + 2 * cfg.n_groups * cfg.ssm_state_size
    in_unpad = I + CD + cfg.mamba_num_heads
    in_pad = ((in_unpad + 127) // 128) * 128
    qkv_dim = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim
    qkv_pad = ((qkv_dim + 127) // 128) * 128
    sh_dim = cfg.moe_shared_expert_intermediate_size

    b_up = X.random_block(256, H, 4, device="cpu", seed=11)
    b_dn = X.random_block(H, 256, 4, device="cpu", seed=12)
    W = {
        "embeddings.weight": raw["backbone.embeddings.weight"],
        "norm_f.weight": raw["backbone.norm_f.weight"],
        "lm_head": raw["lm_head.weight"],
        "layers.0.norm.weight": raw["backbone.layers.0.norm.weight"],
        "layers.0.mixer.in_proj": _mk_exl3(in_pad, H, in_unpad, 1),
        "layers.0.mixer.out_proj": _mk_exl3(H, I, H, 2),
        "layers.0.mixer.conv1d.weight": raw["backbone.layers.0.mixer.conv1d.weight"],
        "layers.0.mixer.conv1d.bias": raw["backbone.layers.0.mixer.conv1d.bias"],
        "layers.0.mixer.dt_bias": raw["backbone.layers.0.mixer.dt_bias"],
        "layers.0.mixer.A_log": raw["backbone.layers.0.mixer.A_log"],
        "layers.0.mixer.D": raw["backbone.layers.0.mixer.D"],
        "layers.0.mixer.norm.weight": raw["backbone.layers.0.mixer.norm.weight"],
        "layers.1.norm.weight": raw["backbone.layers.1.norm.weight"],
        "layers.1.mixer.gate.weight": raw["backbone.layers.1.mixer.gate.weight"],
        "layers.1.mixer.gate.e_score_correction_bias": raw["backbone.layers.1.mixer.gate.e_score_correction_bias"],
        "layers.1.mixer.shared_experts.up_proj": _mk_exl3(sh_dim, H, sh_dim, 3),
        "layers.1.mixer.shared_experts.down_proj": _mk_exl3(H, sh_dim, H, 4),
        "layers.2.norm.weight": raw["backbone.layers.2.norm.weight"],
        "layers.2.mixer.qkv": _mk_exl3(qkv_pad, H, qkv_dim, 5),
        "layers.2.mixer.o_proj": _mk_exl3(H, cfg.num_attention_heads * cfg.head_dim, H, 6),
    }
    E = cfg.n_routed_experts
    experts = {
        1: Cascade3Exl3Relu2Bank.from_slabs(
            torch.stack([b_up.t] * E),
            torch.stack([b_up.suh[0]] * E),
            torch.stack([b_up.svh] * E),
            torch.stack([b_dn.t] * E),
            torch.stack([b_dn.suh[0]] * E),
            torch.stack([b_dn.svh] * E),
            logical_intermediate=cfg.moe_intermediate_size,
            gr=4,
            layer=1,
        )
    }

    def _chunk_fp8_flags(model):
        m_op = model.sites[0].op
        e_op = model.sites[1].op
        a_op = model.sites[2].op
        assert isinstance(m_op, MixMamba2) and isinstance(a_op, Cascade3NoPEAttn)
        sh_step = e_op.shared.bind("chunk", device="cuda", rows=4096)[0]
        return {
            "mamba_in": m_op.in_proj.bind("chunk", device="cuda", rows=4096)[0].launches == ("k_exl3_relu2_fp8.dense",),
            "mamba_out": m_op.out_proj.bind("chunk", device="cuda", rows=4096)[0].launches == ("k_exl3_relu2_fp8.dense",),
            "attn_qkv": a_op.qkv.bind("chunk", device="cuda", rows=4096)[0].launches == ("k_exl3_relu2_fp8.dense",),
            "attn_o": a_op.out.bind("chunk", device="cuda", rows=4096)[0].launches == ("k_exl3_relu2_fp8.dense",),
            "shared": sh_step.launches == ("k_exl3_relu2_fp8.shared_bridge",),
            "shared_decode_sm121": isinstance(e_op.shared, Cascade3SharedRelu2Op)
            and e_op.shared.bind("block", device="cuda", rows=16)[0].launches[0] == "k_exl3_rows128.up",
        }

    # 0. Locked default (FP8_PREFILL=0, DENSE_FP8_CACHE=0): dense projections use Control path,
    #    decode still uses SM121a k_exl3_rows128, and DenseFP8Cache is NOT allocated!
    monkeypatch.delenv("QWEN38_CASCADE3_FP8_PREFILL", raising=False)
    monkeypatch.delenv("QWEN38_CASCADE3_DENSE_FP8_CACHE", raising=False)
    loaded_locked = LoadedCascade3(W=W, experts=experts, notes="exl3")
    flags_locked = _chunk_fp8_flags(describe(cfg, loaded_locked, device="cuda", max_len=256))
    assert all(flags_locked[k] is False for k in ("mamba_in", "mamba_out", "attn_qkv", "attn_o", "shared"))
    assert flags_locked["shared_decode_sm121"] is True
    assert loaded_locked._exl3_kernels.fp8_cache is None

    # 1. Opt-in FP8 dense prefill enabled + empty skip: all 5 dense projection tags use FP8 prefill.
    monkeypatch.setenv("QWEN38_CASCADE3_FP8_PREFILL", "1")
    monkeypatch.setenv("QWEN38_CASCADE3_DENSE_FP8_CACHE", "1")
    loaded_def = LoadedCascade3(W=W, experts=experts, notes="exl3")
    flags_def = _chunk_fp8_flags(describe(cfg, loaded_def, device="cuda", max_len=256))
    assert all(flags_def[k] is True for k in ("mamba_in", "mamba_out", "attn_qkv", "attn_o", "shared"))
    assert loaded_def._exl3_kernels.fp8_cache is not None

    # 2. Skip=all: EVERY dense projection routes to non-FP8 Control path (identical to locked default),
    #    decode still uses SM121a k_exl3_rows128, and DenseFP8Cache is NOT allocated!
    monkeypatch.setenv("QWEN38_CASCADE3_FP8_DENSE_SKIP", "all")
    loaded_all = LoadedCascade3(W=W, experts=experts, notes="exl3")
    flags_all = _chunk_fp8_flags(describe(cfg, loaded_all, device="cuda", max_len=256))
    assert flags_all == flags_locked
    assert loaded_all._exl3_kernels.fp8_cache is None

    # 3. Selective skip="mamba_in,attn_qkv": ONLY those two switch off FP8; others remain FP8.
    monkeypatch.setenv("QWEN38_CASCADE3_FP8_DENSE_SKIP", "mamba_in,attn_qkv")
    flags_sub = _chunk_fp8_flags(describe(cfg, LoadedCascade3(W=W, experts=experts, notes="exl3"), device="cuda", max_len=256))
    assert flags_sub["mamba_in"] is False and flags_sub["attn_qkv"] is False
    assert flags_sub["mamba_out"] is True and flags_sub["attn_o"] is True and flags_sub["shared"] is True
    monkeypatch.delenv("QWEN38_CASCADE3_FP8_DENSE_SKIP")
    monkeypatch.delenv("QWEN38_CASCADE3_FP8_PREFILL")
    monkeypatch.delenv("QWEN38_CASCADE3_DENSE_FP8_CACHE")


def test_self_check_status_and_decode_plain_multi_parity(tmp_path):
    """P1.3 + P1.4: Explicit `self_check_status` ('skipped'/'passed') and family-local direct-write
    `decode_plain_multi` bit-exact parity vs independent solo `forward()` decode steps."""
    from dataclasses import replace

    from engine.models.cascade3.describe import FAMILY, build_serving

    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    ckpt = _save_synthetic_checkpoint(tmp_path, raw_cfg, _build_synthetic_bf16_tensors(cfg, seed=939))

    # 1. check=False -> explicit "skipped" status (distinct from "passed"!).
    srv0, info_skip = build_serving(ckpt, max_len=128, device="cpu", check=False, arch_side_slots=True, log=None)
    assert info_skip["self_check"] is None
    assert info_skip["self_check_status"] == "skipped"

    # 2. check=True -> explicit "passed" status.
    fam_chk = replace(FAMILY, check_prompt=lambda tok: [1, 2, 3, 4, 5, 6])
    srv_ok, info_ok = build_serving(ckpt, max_len=128, device="cpu", check=True, log=None, family=fam_chk)
    assert info_ok["self_check"]["ok"] is True
    assert info_ok["self_check_status"] == "passed"

    # 3. Direct-write `decode_plain_multi` bit-exact parity against independent solo decode steps!
    srv1, _ = srv0.side_slot(128)
    ref0, _ = srv0.side_slot(128)
    ref1, _ = srv0.side_slot(128)

    p0 = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    p1 = torch.tensor([5, 9, 13, 17, 19], dtype=torch.long)
    srv0.forward(p0, 0, prompt=True)
    ref0.forward(p0, 0, prompt=True)
    srv1.forward(p1, 0, prompt=True)
    ref1.forward(p1, 0, prompt=True)

    seq0 = [21, 22, 23]
    seq1 = [31, 32, 33]
    for step_i, (t0, t1) in enumerate(zip(seq0, seq1)):
        outs = srv0.decode_plain_multi([(srv0, t0, 4 + step_i), (srv1, t1, 5 + step_i)])
        r0 = ref0.forward(torch.tensor([t0], dtype=torch.long), 4 + step_i)
        r1 = ref1.forward(torch.tensor([t1], dtype=torch.long), 5 + step_i)
        assert torch.equal(outs[0], r0), f"decode_plain_multi lane 0 drifted at step {step_i}"
        assert torch.equal(outs[1], r1), f"decode_plain_multi lane 1 drifted at step {step_i}"
        assert srv0.st.length == ref0.st.length == 5 + step_i and srv0.st.block is None
        assert srv1.st.length == ref1.st.length == 6 + step_i and srv1.st.block is None

    for k in srv0.st.sections():
        assert torch.equal(srv0.st[k], ref0.st[k]), f"Lane 0 section {k} drifted after decode_plain_multi"
        assert torch.equal(srv1.st[k], ref1.st[k]), f"Lane 1 section {k} drifted after decode_plain_multi"
    for name, _, _ in srv0.st.views():
        assert torch.equal(srv0.st[name][:, : srv0.st.length], ref0.st[name][:, : ref0.st.length])
        assert torch.equal(srv1.st[name][:, : srv1.st.length], ref1.st[name][:, : ref1.st.length])


def test_phase7_packaging_prices_card_and_registry():
    """Phase 7: Verify Cascade-3 StairCut price file, profile env, card.json, model.yaml, and locked defaults."""
    from engine.methods.serving.build import price_path
    from engine.methods.staircut import PriceModel
    from engine.models.cascade3.describe import FAMILY
    from server import model_card
    from server.setup import registry

    assert FAMILY.prefill_tok_s == 7000.0

    # 1. StairCut price files resolve via build.price_path and load cleanly through PriceModel.load (K4 & K6mix-H8).
    pf = price_path(FAMILY, "/tmp/nemotron-labs-cascade-3-30b-a3b-exl3", "dgx-spark")
    assert pf.endswith("ops/prices/nemotron-labs-cascade-3-30b-a3b/cascade3-exl3.dgx-spark.json")
    assert os.path.isfile(pf), f"Missing price file {pf}"
    pm = PriceModel.load(pf, log=lambda *a: None)
    assert sorted(pm.table) == [0, 64, 256, 512]
    for cls in (0, 64, 256, 512):
        ch = pm.prices(16, "chain", cls)
        assert len(ch) == 17 and all(ch[i] <= ch[i + 1] for i in range(1, 16)), (cls, ch)
        assert pm.prior(1, "plain", cls) > 0.0
    assert pm.step == 2.079

    pf6 = price_path(FAMILY, "/tmp/nemotron-labs-cascade-3-30b-a3b-exl3-k6mix-h8", "dgx-spark")
    assert pf6.endswith("ops/prices/nemotron-labs-cascade-3-30b-a3b/cascade3-exl3-k6mix-h8.dgx-spark.json")
    assert os.path.isfile(pf6), f"Missing price file {pf6}"
    pm6 = PriceModel.load(pf6, log=lambda *a: None)
    assert sorted(pm6.table) == [0, 16, 64, 128, 256, 512]
    for cls in (0, 16, 64, 128, 256, 512):
        ch = pm6.prices(16, "chain", cls)
        assert len(ch) == 17 and all(ch[i] <= ch[i + 1] for i in range(1, 16)), (cls, ch)
        assert pm6.prior(1, "plain", cls) > 0.0
    assert pm6.step == 4.57

    # 2. Model card matches both `cascade3-exl3-k6mix-h8` and `cascade3-exl3`, text-only, thinking + tools + structured.
    for pack_id in ("cascade3-exl3-k6mix-h8", "cascade3-exl3"):
        card = model_card.card(
            {
                "pack": pack_id,
                "max_len": 1048576,
                "max_output": 32768,
                "vision": False,
                "effort_caps": {"low": 1024, "medium": 8192, "high": 16384, "xhigh": 0},
                "label": "TandemLLM",
                "loaded": True,
            }
        )
        assert card["model"] == "nemotron-labs-cascade-3-30b-a3b"
        assert card["label"] == "Nemotron-Labs-Cascade-3-30B-A3B"
        assert card["context_length"] == 1048576 and card["max_output"] == 32768
        assert card["capabilities"]["thinking"] is True
        assert card["capabilities"]["tools"] is True
        assert card["capabilities"]["parallel_tool_calls"] is True
        assert card["capabilities"]["structured"] is True
        assert card["capabilities"]["vision"] is False

    # 3. Registry loads models/nemotron-labs-cascade-3-30b-a3b/model.yaml cleanly with zero unregistered knobs.
    m_path = os.path.join(ROOT, "models", "nemotron-labs-cascade-3-30b-a3b", "model.yaml")
    m = registry.load(m_path)
    assert m["id"] == "nemotron-labs-cascade-3-30b-a3b" and m["engine"] == "cascade3"
    assert [p["id"] for p in m["profiles"]] == ["cascade3-exl3-k6mix-h8", "cascade3-exl3"]
    assert registry.recommended_profile(m)["id"] == "cascade3-exl3-k6mix-h8"
    assert registry.unregistered_keys(m) == []


def test_lazy_graph_gate_decode_plain_multi_validation_and_dup_commit_tree_multi(tmp_path):
    """Live-stress & Astra fixes: lazy M>1 verify graph capture gate (warmups=1, hit-2 capture,
    precapture override, drop reset), pre-stage validation in `decode_plain_multi`, and
    duplicate-lane rejection in `commit_tree_multi` without mutating state."""
    from types import SimpleNamespace

    from engine.methods.passes.graphs import GraphCache
    from engine.models.cascade3.describe import build_serving
    from engine.models.cascade3.guards import _install_lazy_graph_gate

    # 1. Lazy GraphCache gate unit verification (fake capture-capable backend on CPU).
    events: list[str] = []

    class _FakeGraph:
        def __init__(self, fn):
            self._fn = fn
            self.replays = 0

        def replay(self):
            self.replays += 1
            events.append("replay")
            self._fn()

        def reset(self):
            events.append("reset")

    class _FakeBackend:
        device = torch.device("cpu")
        can_capture = True

        def capture(self, fn, warmups, graph_set):
            events.append(f"capture(w={warmups})")
            for _ in range(warmups):
                fn()
            return _FakeGraph(fn)

        def trim(self):
            pass

    gc = GraphCache(warmups=2, max_graphs=64, backend="cpu")
    gc.backend = _FakeBackend()
    fake_srv = SimpleNamespace(gc=gc, _in_precapture=False)
    _install_lazy_graph_gate(fake_srv)
    assert gc.warmups == 1

    calls = 0

    def _work():
        nonlocal calls
        calls += 1

    k_row = ("dig", "row", 1, (), (1,), True, (10,), (1,))
    k_commit = ("commit", (0, 2), 2, False, 10, 1)
    k_blk5 = ("dig", "block", 5, (), (5,), False, (10,), (1,))
    k_blk8 = ("dig", "block", 8, (), (8,), False, (10,), (1,))

    # M == 1 row captures immediately on hit 1.
    events.clear()
    gc.run(k_row, _work)
    assert gc.captures == 1 and k_row in gc.graphs and events == ["capture(w=1)", "replay"]

    # Commit key captures immediately on hit 1.
    events.clear()
    gc.run(k_commit, _work)
    assert gc.captures == 2 and k_commit in gc.graphs and events == ["capture(w=1)", "replay"]

    # M > 1 verify key (M=5): hit 1 executes eagerly (NO capture!), hit 2 captures, hit 3 replays!
    events.clear()
    c_before = calls
    gc.run(k_blk5, _work)
    assert gc.captures == 2 and k_blk5 not in gc.graphs and events == [] and calls == c_before + 1

    gc.run(k_blk5, _work)
    assert gc.captures == 3 and k_blk5 in gc.graphs and events == ["capture(w=1)", "replay"]

    events.clear()
    gc.run(k_blk5, _work)
    assert gc.captures == 3 and events == ["replay"]

    # Explicit precapture mode captures M > 1 (M=8) immediately on hit 1!
    events.clear()
    fake_srv._in_precapture = True
    gc.run(k_blk8, _work)
    fake_srv._in_precapture = False
    assert gc.captures == 4 and k_blk8 in gc.graphs and events == ["capture(w=1)", "replay"]

    # gc.drop() clears `seen` so the next M=5 hit runs eagerly again before capturing on hit 2!
    gc.drop()
    assert gc._cascade3_lazy_seen == {}
    events.clear()
    gc.run(k_blk5, _work)
    assert gc.captures == 4 and k_blk5 not in gc.graphs and events == []
    gc.run(k_blk5, _work)
    assert gc.captures == 5 and k_blk5 in gc.graphs and events == ["capture(w=1)", "replay"]

    # 2. `decode_plain_multi` pre-validates ALL lanes BEFORE staging ANY lane + rejects full lanes!
    raw_cfg = _tiny_raw_config(marked=True, pattern="ME*")
    cfg = config_from_dict(raw_cfg)
    ckpt = _save_synthetic_checkpoint(tmp_path, raw_cfg, _build_synthetic_bf16_tensors(cfg, seed=949))
    srv0, _ = build_serving(ckpt, max_len=16, device="cpu", check=False, arch_side_slots=True, log=None)
    srv1, _ = srv0.side_slot(16)

    srv0.forward(torch.tensor([1, 2, 3, 4], dtype=torch.long), 0, prompt=True)
    srv1.forward(torch.tensor([5, 6, 7], dtype=torch.long), 0, prompt=True)
    assert srv0.st.block is None and srv1.st.block is None

    # Lane 1 has wrong start (99 != 3) -> MUST raise ValueError and leave ZERO dangling st.block on srv0!
    with pytest.raises(ValueError, match="forward at 99"):
        srv0.decode_plain_multi([(srv0, 10, 4), (srv1, 11, 99)])
    assert srv0.st.block is None and srv1.st.block is None
    assert srv0.st.length == 4 and srv1.st.length == 3

    # Fill srv1 to max_len == 16 -> decode_plain_multi MUST reject full lane (solo AND multi) with zero side effects!
    srv1.forward(torch.tensor(list(range(10, 23)), dtype=torch.long), 3, prompt=True)
    assert srv1.st.length == 16
    with pytest.raises(ValueError, match="exceeds window/cap"):
        srv0.decode_plain_multi([(srv0, 10, 4), (srv1, 11, 16)])
    assert srv0.st.block is None and srv1.st.block is None
    assert srv0.st.length == 4 and srv1.st.length == 16
    with pytest.raises(ValueError, match="exceeds window/cap"):
        srv0.decode_plain_multi([(srv1, 11, 16)])
    assert srv1.st.length == 16

    # 3. `commit_tree_multi([(s, [0]), (s, [0])])` rejects duplicate lanes BEFORE mutating `s`!
    srv0.forward_tree(torch.tensor([12, 13], dtype=torch.long), [-1, 0], start=4)
    assert srv0.st.length == 4 and srv0.st.block is not None
    with pytest.raises(ValueError, match="distinct"):
        srv0.commit_tree_multi([(srv0, [0]), (srv0, [0])])
    assert srv0.st.length == 4 and srv0.st.block is not None, "Duplicate commit_tree_multi must not advance state"

    # Normal single commit still succeeds cleanly afterward.
    srv0.commit_tree([0, 1])
    assert srv0.st.length == 6 and srv0.st.block is None


def test_profile_of_maps_k6mix_hf_snapshots_and_aliases():
    from engine.models.cascade3.describe import _profile_of

    for path in (
        "/models/nemotron-labs-cascade-3-30b-a3b-exl3-k6mix-h8",
        "/models/cascade3-exl3-k6mix-h8",
        "/models/cascade3-k6mix-h8-mul1",
        "/cache/hub/models--0xBakeer--TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-6.0/snapshots/abcdef0123456789",
        "/models/nemotron-exl3_6.0",
    ):
        assert _profile_of(path) == "cascade3-exl3-k6mix-h8", path
    assert _profile_of("/models/nemotron-labs-cascade-3-30b-a3b-exl3") == "cascade3-exl3"
    assert _profile_of("/models/cascade3-exl3") == "cascade3-exl3"
    assert _profile_of("/models/cascade3-bf16") == "cascade3-bf16"


if __name__ == "__main__":
    from scriptmode import run_pytest
    run_pytest(__file__)



