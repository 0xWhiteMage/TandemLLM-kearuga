"""PaddleOCR-VL-1.8 serving specification (`ServeSpec`).

PaddleOCR-VL-1.8 is a specialized non-thinking vision-language document parsing model:
  - Its chat template emits no `<think>` block and `opens_itself=False`, so the server injects
    no reasoning wrapper regardless of client `enable_thinking` settings.
  - `side_slots=True` enables multi-lane concurrent serving (up to 8 lanes with joint verify and
    multi-lane image serving via `side_images=True`).
"""

from engine.models.adapter import PromptSpec, ReasoningSpec, ServeSpec

SERVE_SPEC = ServeSpec(
    tool_format="xml",
    call_wrapper=(),
    reasoning=ReasoningSpec(opens_itself=False),
    prompt=PromptSpec(system_first=True),
    side_slots=True,
)
