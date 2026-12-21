"""NemoChonk family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "NEMOCHONK_GRAPHS": ("1", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_EXACT_CHUNK": ("0", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_MXFP8_CONVERT": ("1", "engine/models/nemochonk/names.py"),
    "NEMOCHONK_MTP": ("1", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_MTP_DEPTH": ("3", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_DRAFT_HEAD": ("", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_VISION_FP32": ("1", "engine/models/nemochonk/vision.py"),
    "NEMOCHONK_EXL3": ("", "engine/models/nemochonk/names.py"),
    "NEMOCHONK_EXL3_EXPERTS": ("", "engine/models/nemochonk/names.py"),
    "NEMOCHONK_LM_HEAD": ("", "engine/models/nemochonk/names.py"),
    "NEMOCHONK_WIDTHS": ("", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_LANE_PLAIN": ("0", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_ANCHOR_GRID": ("4096", "engine/models/nemochonk/describe.py"),
    "NEMOCHONK_OFF_THINK_PAIR": ("1", "engine/models/nemochonk/tokenizer.py"),
}
