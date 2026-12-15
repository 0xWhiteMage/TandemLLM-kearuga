"""PaddleOCR-VL text decoder. The vendor parity suite covers image inputs."""

from families.base import one_ulp
from families.runtime import RuntimeDriver

NEEDS = "torch"
PERTURB = "lm_head.weight"


def build(perturb: bool = False) -> RuntimeDriver:
    import torch
    from test_paddleocr_vl import _tiny_cfg_and_weights
    from engine.methods.passes.runtime import Runtime
    from engine.models.paddleocr_vl import describe, names

    cfg, weights = _tiny_cfg_and_weights(seed=777)
    weights[PERTURB] = weights[PERTURB].bfloat16()
    if perturb:
        one_ulp(weights[PERTURB])
    loaded = names.host_loaded(cfg, weights, dtype=torch.bfloat16)
    model = describe.describe(cfg, loaded, device="cpu", max_len=256, dtype=torch.bfloat16, kv_fp8=False)
    return RuntimeDriver("paddleocr_vl", Runtime(model, "cpu", max_len=256), 256)
