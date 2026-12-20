"""Cascade-3 ServeSpec (`xml_exact` tool format, prompt-opened `<think>`, and official card sampling)."""

from __future__ import annotations

from engine.models.adapter import PromptSpec, ReasoningSpec, ServeSpec

SERVE_SPEC = ServeSpec(
    tool_format="xml_exact",
    side_slots=True,
    reasoning=ReasoningSpec(
        opens_itself=False,
        close="</think>",
    ),
    prompt=PromptSpec(system_first=True),
)

DEFAULT_CARD_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 0,
    "min_p": 0.0,
    "source": "cascade3_card",
}
