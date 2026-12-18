"""NemoChonk ServeSpec: bracket_args tool format, self-opening `[THINK]` reasoning, and side slots."""

from engine.models.adapter import EffortSpec, PromptSpec, ReasoningSpec, ServeSpec

# Mistral v15 tekken reasoning effort levels (`low`, `high`, `max`).
# Map `xhigh` to `"high"` (uncapped by ThinkBudget except answer_reserve) so agentic coding turns
# stay focused instead of spiraling into 32k-token internal design essays under `"max"`.
EFFORT = EffortSpec(
    words=(
        ("off", "none"),
        ("none", "none"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "high"),
        ("max", "max"),
    ),
    default="high",
)

SERVE_SPEC = ServeSpec(
    tool_format="bracket_args",
    side_slots=True,
    reasoning=ReasoningSpec(
        opens_itself=True,
        close="\n</think>\n\n",
        effort=EFFORT,
    ),
    prompt=PromptSpec(system_first=False),
)
