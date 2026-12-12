"""The `lightonocr` family entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.lightonocr.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.lightonocr.spec import SERVE_SPEC

ARCH = register(Arch(
    name="lightonocr",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.lightonocr.config:load_lightonocr_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/lightonocr",
    serve="engine.models.lightonocr.describe:serve",
    manifest="engine.models.lightonocr.describe:manifest",
    spec=SERVE_SPEC,
    uses=("engine/models/lfm2_moe/kernels.py",),
))
