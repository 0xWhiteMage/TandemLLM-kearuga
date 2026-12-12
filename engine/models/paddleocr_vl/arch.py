"""The `paddleocr_vl` family entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.paddleocr_vl.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.paddleocr_vl.spec import SERVE_SPEC

ARCH = register(Arch(
    name="paddleocr_vl",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.paddleocr_vl.config:load_paddleocr_vl_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/paddleocr_vl",
    serve="engine.models.paddleocr_vl.describe:serve",
    manifest="engine.models.paddleocr_vl.describe:manifest",
    spec=SERVE_SPEC,
))
