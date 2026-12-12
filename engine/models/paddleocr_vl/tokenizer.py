"""Tokenizer wrapper for `PaddlePaddle/PaddleOCR-VL-1.8`.

Upstream `chat_template.jinja` iterates over `message["content"]` expecting a list of content
dicts where images carry `{"type": "image"}` and text carries `{"type": "text", "text": "..."}`.
Standard OpenAI Chat Completions requests send either plain-string `content` or multimodal lists
using `{"type": "image_url", "image_url": {"url": "..."}}` / `{"type": "input_image", ...}` and
optional `developer` roles.

`PaddleOCRVLTokenizer` normalizes messages before invoking the upstream Jinja template so both
OpenAI clients and Hugging Face message dicts produce identical token streams, while preserving
all OCR layout/table/spotting tokens (`<|LOC_0..1000|>`, `<fcel>`, `<ecel>`, `<nl>`, etc.).
"""

from __future__ import annotations

import os
from typing import Any

from server.stream import Detokenizer


def _normalize_content(content: Any) -> list[dict[str, Any]]:
    """Convert string, None, or OpenAI content list into PaddleOCR-VL Jinja content dicts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content)}]
    out: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            out.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            out.append({"type": "text", "text": str(item)})
            continue
        kind = item.get("type")
        if kind in ("image", "image_url", "input_image") or "image_url" in item or "image" in item:
            out.append({"type": "image"})
        elif kind in ("text", "input_text") or "text" in item:
            out.append({"type": "text", "text": str(item.get("text") or "")})
        else:
            out.append(item)
    return out


def normalize_messages(messages: Any) -> Any:
    """Normalize OpenAI/HF chat messages for `PaddleOCR-VL`'s `chat_template.jinja`."""
    if not isinstance(messages, list):
        return messages
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        out.append({**m, "role": role, "content": _normalize_content(m.get("content"))})
    return out


class PaddleOCRVLTokenizer:
    """Thin proxy around PaddleOCR-VL's HuggingFace tokenizer with OpenAI message normalization."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __len__(self) -> int:
        return len(self._tok)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def apply_chat_template(self, messages, *args, **kwargs):
        norm = normalize_messages(messages)
        return self._tok.apply_chat_template(norm, *args, **kwargs)

    def encode(self, *args, **kwargs):
        return self._tok.encode(*args, **kwargs)

    def decode(self, *args, **kwargs) -> str:
        return self._tok.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs) -> list[str]:
        return self._tok.batch_decode(*args, **kwargs)

    def make_detokenizer(self, skip_special_tokens: bool = True, in_think: bool = False) -> Detokenizer:
        return Detokenizer(lambda ids: self.decode(ids, skip_special_tokens=skip_special_tokens))


def load_tokenizer(path: str) -> PaddleOCRVLTokenizer:
    """Load the checkpoint tokenizer and attach `chat_template.jinja` if not auto-populated."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if not getattr(tok, "chat_template", None):
        jinja = os.path.join(path, "chat_template.jinja")
        if os.path.isfile(jinja):
            with open(jinja, encoding="utf-8") as f:
                tok.chat_template = f.read()
    return PaddleOCRVLTokenizer(tok)
