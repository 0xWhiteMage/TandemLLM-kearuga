"""LightOnOCR-3-1B tokenizer wrapper normalizing OpenAI message shapes for `chat_template.jinja`.

Upstream `LightOnOCR-3-1B/chat_template.jinja` checks `message['role'] != 'system'` on the first
message and accepts `content['type'] == 'image'`, `'image' in content`, `'image_url' in content`,
and plain string `content`. This wrapper normalizes `developer -> system` and `input_image -> image`
so OpenAI Chat Completions and Responses API requests render identically to `LightOnOcrProcessor`.
"""

from __future__ import annotations

from typing import Any


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI message/part variants without mutating the caller's list."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        m = dict(msg)
        if m.get("role") == "developer":
            m["role"] = "system"
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    parts.append(p)
                    continue
                kind = p.get("type")
                if kind == "input_image":
                    parts.append({"type": "image"})
                elif kind == "input_text" and "text" in p:
                    parts.append({"type": "text", "text": str(p["text"])})
                elif kind == "text" and p.get("text") == "":
                    # Empty text part beside an image matches LightOnOCR transcription mode ("")
                    continue
                else:
                    parts.append(p)
            m["content"] = parts
        out.append(m)
    return out


class LightOnOCRTokenizer:
    """Thin proxy over HuggingFace `AutoTokenizer` with OpenAI multimodal normalization."""

    def __init__(self, inner):
        self._tok = inner

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def __len__(self) -> int:
        return len(self._tok)

    def apply_chat_template(self, conversation, *args, **kwargs):
        # Upstream template does not take thinking kwargs; strip unknown keys only if not accepted
        msgs = normalize_messages(conversation) if isinstance(conversation, list) else conversation
        return self._tok.apply_chat_template(msgs, *args, **kwargs)


def load_tokenizer(path: str) -> LightOnOCRTokenizer:
    """Load the LightOnOCR-3-1B tokenizer wrapped with OpenAI message normalization."""
    from transformers import AutoTokenizer

    inner = AutoTokenizer.from_pretrained(path)
    return LightOnOCRTokenizer(inner)
