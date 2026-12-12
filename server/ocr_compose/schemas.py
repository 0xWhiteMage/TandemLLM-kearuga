"""Typed schemas, profile loader, request parsing, and structured errors for `/v1/ocr/compose`."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STAGES = (
    "VALIDATING",
    "PREPARING",
    "LOADING_MODELS",
    "EXTRACTING",
    "ALIGNING",
    "VERIFYING",
    "RECOGNIZING_REGIONS",
    "RECONCILING",
    "COMPOSING",
    "VALIDATING_OUTPUT",
    "COMPLETED",
    "COMPLETED_WITH_WARNINGS",
    "FAILED",
    "CANCELLED",
)

EFFORT_LEVELS = ("off", "none", "low", "medium", "high", "xhigh")
COMPOSER_INPUT_MODES = ("text_only", "with_images", "auto")
MERGE_STRATEGIES = ("preserve_user_content", "replace_generated_sections", "generate_new")
SEVERITIES = ("critical", "high", "medium", "low")

BLOCK_TYPES = frozenset({
    "title", "heading", "paragraph", "list", "table", "table_cell",
    "checkbox", "form_field", "handwriting", "annotation", "correction",
    "signature", "stamp", "logo", "image", "header", "footer", "sidebar",
    "page_number", "unknown",
})

_PKG_DIR = Path(__file__).resolve().parent
_PROFILES_DIR = _PKG_DIR / "profiles"
_PROMPTS_DIR = _PKG_DIR / "prompts"


class ComposeError(Exception):
    """Structured API error carrying HTTP status, error code, stage, and retryability."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        model: str | None = None,
        stage: str | None = None,
        page_index: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.model = model
        self.stage = stage
        self.page_index = page_index
        self.retryable = bool(retryable)

    def to_payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.model is not None:
            err["model"] = self.model
        if self.stage is not None:
            err["stage"] = self.stage
        if self.page_index is not None:
            err["page_index"] = self.page_index
        return {"error": err}


def load_profile(name: str = "familienablage") -> dict[str, Any]:
    """Load a named composition profile YAML (defaults to `familienablage`)."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", (name or "familienablage").strip()) or "familienablage"
    path = _PROFILES_DIR / f"{safe}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in _PROFILES_DIR.glob("*.yaml"))
        raise ComposeError(
            400,
            "UNKNOWN_PROFILE",
            f"Unknown profile {name!r}; available: {', '.join(available)}",
            stage="validating",
        )
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def list_profiles() -> list[dict[str, Any]]:
    out = []
    for p in sorted(_PROFILES_DIR.glob("*.yaml")):
        with open(p, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        out.append({
            "id": p.stem,
            "version": doc.get("version", "1.0.0"),
            "default_ocr_models": doc.get("default_ocr_models", []),
            "default_composer_model": doc.get("default_composer_model", "TandemLLM"),
            "default_composer_input": doc.get("default_composer_input", "text_only"),
            "default_reasoning_effort": doc.get("default_reasoning_effort", "high"),
            "default_verify": bool(doc.get("default_verify", False)),
            "default_targeted_reocr": bool(doc.get("default_targeted_reocr", False)),
            "categories": doc.get("categories", []),
            "document_types": doc.get("document_types", []),
        })
    return out


def load_prompt(name: str) -> str:
    path = _PROMPTS_DIR / f"{name}.md"
    return path.read_text(encoding="utf-8").strip()


def sanitize_filename(name: str | None, fallback: str = "document.pdf") -> str:
    """Return a safe basename without directory traversal or control characters."""
    if not name or not isinstance(name, str):
        return fallback
    base = os.path.basename(name.replace("\\", "/")).strip()
    base = re.sub(r"[\x00-\x1f\x7f]", "", base)
    return base or fallback


def output_filename_for(filename: str) -> str:
    """Replace the PDF/image extension with `.md`, preserving the exact stem."""
    base = sanitize_filename(filename)
    stem, ext = os.path.splitext(base)
    if ext.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp", ".gif"):
        return f"{stem}.md"
    return f"{base}.md"


def parse_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


@dataclass
class ComposeOptions:
    verify: bool = False
    detect_handwriting: bool = True
    detect_corrections: bool = True
    detect_checkboxes: bool = True
    preserve_tables: bool = True
    preserve_headers: bool = True
    preserve_footers: bool = True
    preserve_signatures: bool = True
    generate_summary: bool = True
    generate_frontmatter: bool = True
    targeted_reocr: bool = False
    return_sources: bool = False
    return_discrepancies: bool = True
    return_page_markdown: bool = False
    allow_partial_results: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ComposeOptions":
        d = raw or {}
        return cls(
            verify=parse_bool(d.get("verify"), False),
            detect_handwriting=parse_bool(d.get("detect_handwriting"), True),
            detect_corrections=parse_bool(d.get("detect_corrections"), True),
            detect_checkboxes=parse_bool(d.get("detect_checkboxes"), True),
            preserve_tables=parse_bool(d.get("preserve_tables"), True),
            preserve_headers=parse_bool(d.get("preserve_headers"), True),
            preserve_footers=parse_bool(d.get("preserve_footers"), True),
            preserve_signatures=parse_bool(d.get("preserve_signatures"), True),
            generate_summary=parse_bool(d.get("generate_summary"), True),
            generate_frontmatter=parse_bool(d.get("generate_frontmatter"), True),
            targeted_reocr=parse_bool(d.get("targeted_reocr"), False),
            return_sources=parse_bool(d.get("return_sources"), False),
            return_discrepancies=parse_bool(d.get("return_discrepancies"), True),
            return_page_markdown=parse_bool(d.get("return_page_markdown"), False),
            allow_partial_results=parse_bool(d.get("allow_partial_results"), False),
        )


@dataclass
class ComposeRequest:
    models: list[str] | None
    composer_model: str
    reasoning_effort: str
    temperature: float
    raw_bytes: bytes
    mime_type: str
    filename: str
    composer_input: str = "text_only"
    pages: Any = None
    language: str = "auto"
    profile: str = "familienablage"
    metadata_hints: dict[str, Any] = field(default_factory=dict)
    options: ComposeOptions = field(default_factory=ComposeOptions)
    existing_markdown: str | None = None
    merge_strategy: str = "preserve_user_content"
    dpi: int | None = None
    verification_dpi: int | None = None
    max_reocr_attempts: int | None = None


@dataclass
class NormalizedBlock:
    id: str
    type: str
    text: str
    reading_order: int
    bbox: list[int] | None = None
    confidence: float | None = None
    rows: list[list[str]] | None = None
    checked: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "text": self.text,
            "bbox": self.bbox,
            "reading_order": self.reading_order,
            "confidence": self.confidence,
        }
        if self.rows is not None:
            out["rows"] = self.rows
        if self.checked is not None:
            out["checked"] = self.checked
        return out


@dataclass
class NormalizedPage:
    page_index: int
    model: str
    width: int
    height: int
    raw_markdown: str
    clean_markdown: str
    blocks: list[NormalizedBlock] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    checkboxes: list[dict[str, Any]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "model": self.model,
            "width": self.width,
            "height": self.height,
            "blocks": [b.to_dict() for b in self.blocks],
            "flags": list(self.flags),
        }


@dataclass
class Discrepancy:
    id: str
    page_index: int
    type: str
    severity: str
    location: dict[str, Any]
    candidates: list[dict[str, Any]]
    reason: str = ""
    needs_reocr: bool = False
    reocr_results: list[dict[str, Any]] = field(default_factory=list)
    resolution: dict[str, Any] = field(
        default_factory=lambda: {"status": "pending", "selected_value": None, "method": None}
    )

    def to_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "page_index": self.page_index,
            "type": self.type,
            "severity": self.severity,
            "location": self.location,
            "candidates": self.candidates,
            "resolution": self.resolution,
        }
        if self.reason:
            d["reason"] = self.reason
        if self.reocr_results:
            d["reocr_results"] = self.reocr_results
        return d
