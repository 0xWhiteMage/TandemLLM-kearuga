"""Muse Glimmer 1.5 ServeSpec: ATEM XML tool format, recipient-channel reasoning, and effort ladder."""

from engine.models.adapter import EffortSpec, PromptSpec, ReasoningSpec, ServeSpec

# Exact Glimmer 1.5 chat_template.jinja ladder:
#   {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}, default 'xhigh'.
# `EffortSpec.words` carries (level, template_word) pairs (`engine/models/adapter.py:108-121`).
EFFORT = EffortSpec(
    words=(
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ),
    default="xhigh",
)

SERVE_SPEC = ServeSpec(
    tool_format="atem_xml",
    side_slots=True,
    reasoning=ReasoningSpec(
        opens_itself=True,
        multi_think=True,
        close="<|eom|><|start|>assistant to=user<|message|>",
        effort=EFFORT,
    ),
    prompt=PromptSpec(
        system_first=False,
        forward_response_format=True,
    ),
)
