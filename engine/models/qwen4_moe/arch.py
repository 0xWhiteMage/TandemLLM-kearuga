"""The `qwen4_moe` family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.qwen4_moe.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.qwen4_moe.spec import SERVE_SPEC

ARCH = register(Arch(
    name="qwen4_moe",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.qwen4_moe.config:load_qwen4_moe_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/qwen4_moe",
    serve="engine.models.qwen4_moe.describe:serve",
    manifest="engine.models.qwen4_moe.describe:manifest",
    spec=SERVE_SPEC,
    shares=(
        "engine/models/qwen4_moe/config.py",
        "engine/models/qwen4_moe/csrc/kernels/qwen4_sm121.cu",
        "engine/models/qwen4_moe/describe.py",
        "engine/models/qwen4_moe/fitq_loader.py",
        "engine/models/qwen4_moe/kernels.py",
        "engine/models/qwen4_moe/knobs.py",
        "engine/models/qwen4_moe/names.py",
        "engine/models/qwen4_moe/ple.py",
        "engine/models/qwen4_moe/spec.py",
        "engine/models/qwen4_moe/tokenizer.py",
    ),
))
