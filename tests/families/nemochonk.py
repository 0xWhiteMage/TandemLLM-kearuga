"""Tiny CPU NemoChonk model (GDP-3 + Dense, GDP-3 + Shortcut Latent MoE, SMQA+DSA + Shortcut Latent MoE, wide residuals)."""

from families.base import one_ulp
from families.runtime import RuntimeDriver

NEEDS = "torch"
PERTURB = "embed"


def build(perturb: bool = False) -> RuntimeDriver:
    import torch
    from engine.methods.formats.mxfp4 import MXFP4MoEBank
    from engine.methods.passes.runtime import Runtime
    from engine.models.nemochonk import describe
    from engine.models.nemochonk.config import nemochonk_config_from_dict
    from engine.models.nemochonk.names import LoadedNemoChonk

    raw_cfg = {
        "vocab_size": 64,
        "dim": 64,
        "hidden_dim": 128,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 16,
        "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": "M-ME*E",  # 3 blocks: (GDP+Dense), (GDP+MoE), (SMQA+MoE)
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 2,
        },
        "dsa": {
            "topk": 8,
            "n_heads": 2,
            "head_dim": 16,
            "norm_eps": 1e-6,
            "fp8_kv_cache": False,
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "num_shared_experts": 1,
            "shortcut_moe_pos1": True,
            "router_bias_space": "score",
        },
    }
    cfg = nemochonk_config_from_dict(raw_cfg)
    g = torch.Generator().manual_seed(321)

    def w(*shape):
        return (torch.randn(*shape, generator=g) * 0.04).bfloat16()

    embed = w(cfg.vocab_size, cfg.hidden_size)
    if perturb:
        one_ulp(embed)
    head = w(cfg.vocab_size, cfg.hidden_size)
    norm = torch.ones(cfg.hidden_size, dtype=torch.bfloat16)
    readout_logit = torch.zeros(cfg.wide_residual_streams, dtype=torch.float32)

    blocks = []
    H = cfg.hidden_size
    for spec in cfg.block_specs:
        blk = {
            "attn_read_logit": torch.zeros(cfg.wide_residual_streams, dtype=torch.float32),
            "attn_write_logit": torch.zeros(cfg.wide_residual_streams, dtype=torch.float32),
            "attn_ret_logit": torch.zeros(cfg.wide_residual_streams, dtype=torch.float32),
            "attn_norm": torch.ones(H, dtype=torch.bfloat16),
        }
        if spec.is_linear_attention:
            q_d = cfg.gdp_n_v_heads * cfg.gdp_qk_head_dim
            k_d = cfg.gdp_n_v_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim
            v_d = cfg.gdp_n_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim
            o_d = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim
            C = q_d + k_d + v_d
            blk["gdp_qkv_gate"] = w(C + o_d, H)
            blk["gdp_decay_beta"] = w(cfg.gdp_n_v_heads * (1 + cfg.gdp_num_householder), H)
            blk["gdp_wo"] = w(H, o_d)
            blk["gdp_conv"] = w(C, cfg.gdp_conv_kernel_size)
            blk["gdp_a_log"] = torch.zeros(cfg.gdp_n_v_heads, dtype=torch.float32)
            blk["gdp_dt_bias"] = torch.zeros(cfg.gdp_n_v_heads, dtype=torch.float32)
            blk["gdp_o_norm"] = torch.ones(o_d, dtype=torch.bfloat16)
        else:
            q_d = cfg.num_attention_heads * cfg.head_dim
            blk["smqa_qkv"] = w(q_d + 2 * cfg.head_dim, H)
            blk["smqa_wo"] = w(H, q_d)
            blk["idx_q_in_w"] = torch.ones(H, dtype=torch.bfloat16)
            blk["idx_q_in_b"] = torch.zeros(H, dtype=torch.bfloat16)
            blk["idx_wq_b"] = w(cfg.dsa_n_heads * cfg.dsa_head_dim, H)
            blk["idx_wk"] = w(cfg.dsa_head_dim, H)
            blk["idx_weights_proj"] = w(cfg.dsa_n_heads, H)
            blk["idx_k_norm_w"] = torch.ones(cfg.dsa_head_dim, dtype=torch.bfloat16)
            blk["idx_k_norm_b"] = torch.zeros(cfg.dsa_head_dim, dtype=torch.bfloat16)

        blk["ffn_read_logit"] = torch.zeros(cfg.wide_residual_streams, dtype=torch.float32)
        blk["ffn_write_logit"] = torch.zeros(cfg.wide_residual_streams, dtype=torch.float32)
        blk["ffn_ret_logit"] = torch.zeros(cfg.wide_residual_streams, dtype=torch.float32)
        blk["ffn_norm"] = torch.ones(H, dtype=torch.bfloat16)
        if spec.is_moe:
            E, I_e, L_e = cfg.moe_num_experts, cfg.moe_expert_hidden_dim, cfg.moe_expert_latent_dim
            blk["sc_read_logit"] = torch.zeros(cfg.wide_residual_streams, dtype=torch.float32)
            blk["sc_norm"] = torch.ones(H, dtype=torch.bfloat16)
            blk["moe_gate"] = w(E, H)
            blk["moe_router_bias"] = torch.zeros(E, dtype=torch.float32)
            blk["moe_down"] = w(L_e, H)
            blk["moe_latent_norm"] = torch.ones(L_e, dtype=torch.bfloat16)
            blk["moe_up"] = w(H, L_e)
            blk["moe_bank"] = MXFP4MoEBank(
                w1=torch.randint(0, 256, (E, I_e, L_e // 2), generator=g, dtype=torch.uint8),
                w1_scale=torch.full((E, I_e, L_e // 32), 125, dtype=torch.uint8),
                w2=torch.randint(0, 256, (E, L_e, I_e // 2), generator=g, dtype=torch.uint8),
                w2_scale=torch.full((E, L_e, I_e // 32), 125, dtype=torch.uint8),
                E=E,
                gated=False,
                activation="clamped_relu2",
                clamp_scale=cfg.activation_clamp_scale,
            )
            blk["shared_w1"] = w(I_e, H)
            blk["shared_w2"] = w(H, I_e)
        else:
            blk["dense_w1"] = w(cfg.intermediate_size, H)
            blk["dense_w2"] = w(H, cfg.intermediate_size)
        blocks.append(blk)

    loaded = LoadedNemoChonk(embed=embed, norm=norm, readout_logit=readout_logit, head=head, blocks=blocks)
    model = describe.describe(cfg, loaded, device="cpu", max_len=128)
    return RuntimeDriver("nemochonk", Runtime(model, "cpu", max_len=128), 128)
