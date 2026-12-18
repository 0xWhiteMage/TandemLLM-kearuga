"""Muse Glimmer 1.5 family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "MUSE_GRAPHS": ("1", "engine/models/muse_glimmer/describe.py"),
    "MUSE_MLP_MODE": ("static_w4a4", "engine/models/muse_glimmer/describe.py"),
    "MUSE_EXACT_CHUNK": ("0", "engine/models/muse_glimmer/describe.py"),
    "MUSE_ASSISTANT_CKPT": ("", "engine/models/muse_glimmer/describe.py"),
    "MUSE_DFLASH": ("1", "engine/models/muse_glimmer/describe.py"),
    "MUSE_VISION_MODE": ("reference_fp32", "engine/models/muse_glimmer/vision.py"),
    "MUSE_EXL3": ("", "engine/models/muse_glimmer/names.py"),
    "MUSE_DRAFT_HEAD_EXL3": ("", "engine/models/muse_glimmer/names.py"),
    "MUSE_MAX_CHECKPOINTS": ("8", "engine/models/muse_glimmer/describe.py"),
    "MUSE_FOLD_QK_SCALE": ("0", "engine/models/muse_glimmer/describe.py"),
    "MUSE_LANE_PLAIN": ("0", "engine/models/muse_glimmer/describe.py"),
    "MUSE_WIDTHS": ("", "engine/models/muse_glimmer/describe.py"),
}
