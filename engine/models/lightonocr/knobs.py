"""LightOnOCR-3-1B family knobs: registered into `engine.settings.KNOBS` at import and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "LIGHTONOCR_GRAPHS": ("1", "engine/models/lightonocr/describe.py"),
    "LIGHTONOCR_VISION_FP32": ("1", "engine/models/lightonocr/vision.py"),
    "LIGHTONOCR_KV_FP8": ("0", "engine/models/lightonocr/describe.py"),
}
