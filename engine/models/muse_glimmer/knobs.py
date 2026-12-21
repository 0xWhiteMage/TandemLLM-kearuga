"""Muse Glimmer 1.5 family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "MUSE_GRAPHS": ("1", "engine/models/muse_glimmer/describe.py"),
    "MUSE_MLP_MODE": ("static_w4a4", "engine/models/muse_glimmer/describe.py"),
    "MUSE_ASSISTANT_CKPT": ("", "engine/models/muse_glimmer/describe.py"),
    "MUSE_DFLASH": ("1", "engine/models/muse_glimmer/describe.py"),
    "MUSE_DFLASH_FP4": ("1", "engine/models/muse_glimmer/dflash2_head.py"),
    "MUSE_DFLASH_GRAPHS": ("1", "engine/models/muse_glimmer/dflash2_head.py"),
    "MUSE_DFLASH_TREE": ("auto", "engine/models/muse_glimmer/dflash2_tree.py"),
    "MUSE_VISION_MODE": ("reference_fp32", "engine/models/muse_glimmer/vision.py"),
    "MUSE_EXL3": ("", "engine/models/muse_glimmer/names.py"),
    "MUSE_EXL3_FP8_PREFILL": ("1", "engine/models/muse_glimmer/exl3_format.py"),
    "MUSE_DRAFT_HEAD_EXL3": ("", "engine/models/muse_glimmer/names.py"),
    "MUSE_NVFP4_FP8_ATTN": ("1", "engine/models/muse_glimmer/cuda_ops.py"),
    "MUSE_LANE_PLAIN": ("0", "engine/models/muse_glimmer/describe.py"),
}
