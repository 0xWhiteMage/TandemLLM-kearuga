"""PaddleOCR-VL-1.8 (0.9B ERNIE-4.5 + 27-layer SigLIP/NaViT ViT) declarative model family."""

from engine.models.paddleocr_vl.config import (
    ARCHITECTURES,
    FAMILY_TYPES,
    PaddleOCRVLConfig,
    config_from_dict,
    is_paddleocr_vl,
    load_paddleocr_vl_config,
)

__all__ = [
    "ARCHITECTURES",
    "FAMILY_TYPES",
    "PaddleOCRVLConfig",
    "config_from_dict",
    "is_paddleocr_vl",
    "load_paddleocr_vl_config",
]
