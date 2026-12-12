"""PaddleOCR-VL-1.8 family knobs: registered into `engine.settings.KNOBS` at import and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "PADDLEOCR_VL_GRAPHS": ("1", "engine/models/paddleocr_vl/describe.py"),
    "PADDLEOCR_VL_VISION_FP32": ("1", "engine/models/paddleocr_vl/vision.py"),
    "PADDLEOCR_VL_KV_FP8": ("0", "engine/models/paddleocr_vl/describe.py"),
}
