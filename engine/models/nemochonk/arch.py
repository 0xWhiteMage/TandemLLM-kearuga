"""The `nemochonk` family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.nemochonk.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.nemochonk.spec import SERVE_SPEC

ARCH = register(Arch(
    name="nemochonk",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.nemochonk.config:load_nemochonk_config",
    engine="engine.methods.serving.serving:JointServing",
    package="models/nemochonk",
    serve="engine.models.nemochonk.describe:serve",
    manifest="engine.models.nemochonk.describe:manifest",
    spec=SERVE_SPEC,
    detect="engine.models.nemochonk.config:detect_nemochonk",
))
