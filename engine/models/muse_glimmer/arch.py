"""The `muse_glimmer` family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.muse_glimmer.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.muse_glimmer.spec import SERVE_SPEC

ARCH = register(Arch(
    name="muse_glimmer",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.muse_glimmer.config:load_muse_glimmer_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/muse_glimmer",
    serve="engine.models.muse_glimmer.describe:serve",
    manifest="engine.models.muse_glimmer.describe:manifest",
    spec=SERVE_SPEC,
))
