"""Cascade-3 family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "CASCADE3_GRAPHS": ("1", "engine/models/cascade3/describe.py"),
    "CASCADE3_JOINT_GRAPHS": ("1", "engine/models/cascade3/describe.py"),
    "CASCADE3_PREFILL_WINDOW": ("4", "engine/models/cascade3/describe.py"),
    "CASCADE3_SM121_KERNELS": ("1", "engine/models/cascade3/describe.py"),
    "CASCADE3_MAMBA_BF16_BMM": ("1", "engine/models/cascade3/describe.py"),
    "CASCADE3_FP8_PREFILL": ("0", "engine/models/cascade3/exl3_format.py"),
    "CASCADE3_FP8_DENSE_SKIP": ("", "engine/models/cascade3/describe.py"),
    "CASCADE3_FP8_MOE_PREFILL": ("1", "engine/models/cascade3/describe.py"),
    "CASCADE3_DENSE_FP8_CACHE": ("0", "engine/models/cascade3/exl3_format.py"),
    "CASCADE3_EXL3_GR": ("4", "engine/models/cascade3/load.py"),
    "CASCADE3_EXACT_CHUNK": ("0", "engine/models/cascade3/describe.py"),
    "CASCADE3_LANE_PLAIN": ("0", "engine/models/cascade3/describe.py"),
}
