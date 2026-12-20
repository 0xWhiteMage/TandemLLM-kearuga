"""The `cascade3` family's entry in the model registry (`engine/models/__init__.py` discovers it).

Strictly isolated via `tandem_adapter == "cascade3"` detection at `rank=1` so unmarked
`NemotronHForCausalLM` checkpoints continue routing to legacy `nemotron_h` (`rank=2`).
"""

from __future__ import annotations

from engine.models import Arch, register
from engine.models.cascade3.spec import SERVE_SPEC


def detect(raw: dict) -> bool:
    """Select `cascade3` ONLY for explicitly marked Cascade-3 checkpoints."""
    if not isinstance(raw, dict):
        return False
    if raw.get("tandem_adapter") != "cascade3":
        return False
    mt = str(raw.get("model_type") or "")
    archs = [str(a) for a in (raw.get("architectures") or ())]
    return mt == "nemotron_h" or "NemotronHForCausalLM" in archs


ARCH = register(Arch(
    name="cascade3",
    architectures=("TandemCascade3ForCausalLM",),
    model_types=("tandem_cascade3",),
    rank=1,
    detect="engine.models.cascade3.arch:detect",
    config="engine.models.cascade3.config:load_cascade3_config",
    engine="engine.methods.serving.serving:WindowJointServing",
    package="models/cascade3",
    serve="engine.models.cascade3.describe:serve",
    manifest="engine.models.cascade3.describe:manifest",
    spec=SERVE_SPEC,
))
