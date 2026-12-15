"""LightOnOCR decoder with tied embeddings and per-head query and key norms."""

from families.base import one_ulp
from families.runtime import RuntimeDriver

NEEDS = "torch"
PERTURB = "embed_tokens.weight"


def build(perturb: bool = False) -> RuntimeDriver:
    import torch
    from engine.methods.passes.runtime import Runtime
    from engine.models.lightonocr import describe, names
    from engine.models.lightonocr.config import LightOnOCRConfig

    cfg = LightOnOCRConfig(path="", hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64,
                           rms_norm_eps=1e-6, rope_theta=1e6, max_position_embeddings=256)
    generator = torch.Generator().manual_seed(123)

    def weight(rows, cols):
        return (torch.randn(rows, cols, generator=generator) * 0.05).bfloat16()

    weights = {PERTURB: weight(64, 32), "norm.weight": torch.ones(32)}
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        for op in ("input_layernorm", "post_attention_layernorm"):
            weights[p + op + ".weight"] = torch.ones(32)
        for k, n in (("q", 32), ("k", 16), ("v", 16), ("o", 32)):
            weights[p + f"self_attn.{k}_proj.weight"] = weight(n, 32)
        for k in ("q", "k"):
            weights[p + f"self_attn.{k}_norm.weight"] = torch.ones(8)
        for k in ("gate", "up"):
            weights[p + f"mlp.{k}_proj.weight"] = weight(64, 32)
        weights[p + "mlp.down_proj.weight"] = weight(32, 64)
    if perturb:
        one_ulp(weights[PERTURB])
    loaded = names.host_loaded(cfg, weights, dtype=torch.bfloat16)
    model = describe.describe(cfg, loaded, device="cpu", max_len=256, dtype=torch.bfloat16, kv_fp8=False)
    return RuntimeDriver("lightonocr", Runtime(model, "cpu", max_len=256), 256)
