"""Deterministic post-composition validator checking YAML, structure, tables, pages, and fidelity."""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from server.ocr_compose.normalization import parse_html_table, plain_text_lines
from server.ocr_compose.reconciliation import ReconciledPage
from server.ocr_compose.schemas import Discrepancy

_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_PLACEHOLDER_RE = re.compile(
    r"(?:YYYY-MM-DD|\bHH:MM\b|<BASE64|TODO:|TBD\b|\[insert\b|\[placeholder\b)",
    re.IGNORECASE,
)
_COMMENTARY_RE = re.compile(
    r"^(?:Here is the (?:complete|final|reconciled)|I have (?:reconciled|transcribed)|As an AI|Hier ist (?:die|das) (?:vollständige|finale))",
    re.IGNORECASE | re.MULTILINE,
)
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_PAGE_HEADING_RE = re.compile(r"^###\s+(?:Seite|Page|الصفحة)\s+(\d+)\s*$", re.MULTILINE)


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_composed_output(
    *,
    markdown: str,
    frontmatter: dict[str, Any],
    reconciled_pages: list[ReconciledPage],
    requested_page_indices: list[int],
    discrepancies: list[Discrepancy],
    generate_frontmatter: bool,
    generate_summary: bool,
    summary_markdown: str,
    source_primary_by_page: dict[int, str],
) -> ValidationReport:
    """Run all deterministic Section 21 checks against the assembled Markdown document."""
    errors: list[str] = []
    warnings: list[str] = []

    body = markdown or ""
    if not body.strip():
        return ValidationReport(ok=False, errors=["Final Markdown document is empty."])

    # 1. YAML frontmatter parse + required fields + type checks + metadata parity
    if generate_frontmatter:
        m = _FM_RE.match(body)
        if not m:
            errors.append("Missing YAML frontmatter block.")
        else:
            try:
                parsed_fm = yaml.safe_load(m.group(1))
                if not isinstance(parsed_fm, dict):
                    errors.append("YAML frontmatter did not parse to a mapping.")
                else:
                    for req_key in ("title", "category", "document_type", "language", "file", "pages", "review_required", "review_reasons"):
                        if req_key not in parsed_fm:
                            errors.append(f"YAML frontmatter missing required field '{req_key}'.")
                    if not isinstance(parsed_fm.get("pages"), int):
                        errors.append("YAML field 'pages' must be an integer.")
                    if not isinstance(parsed_fm.get("review_required"), bool):
                        errors.append("YAML field 'review_required' must be a boolean.")
                    if not isinstance(parsed_fm.get("review_reasons"), list):
                        errors.append("YAML field 'review_reasons' must be a list.")
                    if not isinstance(parsed_fm.get("tags", []), list):
                        errors.append("YAML field 'tags' must be a list.")
                    d_val = parsed_fm.get("date")
                    if d_val is not None and not isinstance(d_val, _dt.date) and not (
                        isinstance(d_val, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", d_val)
                    ):
                        errors.append(f"YAML field 'date' has invalid type/format: {d_val!r}.")
                    # Consistency with API metadata
                    if parsed_fm.get("title") != frontmatter.get("title"):
                        errors.append("YAML title does not match structured API metadata.")
                    if parsed_fm.get("pages") != frontmatter.get("pages"):
                        errors.append("YAML pages count does not match structured API metadata.")
            except yaml.YAMLError as exc:
                errors.append(f"Invalid YAML frontmatter syntax: {exc}")
            body = body[m.end():]

    # 2. Summary present when requested
    if generate_summary and not (summary_markdown or "").strip():
        warnings.append("Summary was requested but composer produced an empty summary.")

    # 3. Every requested original 1-based page number present exactly once, in order
    expected_pages = [i + 1 for i in sorted(requested_page_indices)]
    found_pages = [int(x) for x in _PAGE_HEADING_RE.findall(body)]
    if found_pages != expected_pages:
        errors.append(
            f"Page headings mismatch: expected {expected_pages}, found {found_pages}."
        )

    # 4. Template placeholders, model commentary leakage, & accidental raw JSON wrapper leakage
    if _PLACEHOLDER_RE.search(body):
        errors.append("Unresolved template placeholder detected in output.")
    if _COMMENTARY_RE.search(body):
        errors.append("Unexpected model meta-commentary detected in output.")
    if re.search(r"```json\s*\n\s*\{\s*\"verified_markdown\"", body):
        errors.append("Raw composer JSON payload leaked into verified transcription.")

    # 5. Balanced HTML tables
    t_open = len(re.findall(r"<table\b", body, re.IGNORECASE))
    t_close = len(re.findall(r"</table\s*>", body, re.IGNORECASE))
    if t_open != t_close:
        errors.append(f"Unbalanced HTML <table> tags ({t_open} open vs {t_close} close).")
    for tbl_m in _HTML_TABLE_RE.finditer(body):
        _rows, balanced = parse_html_table(tbl_m.group(0))
        if not balanced:
            errors.append("Malformed HTML table detected in final output.")

    # 6. Markdown table column consistency check
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 2:
            tbl = [s]
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("|"):
                tbl.append(lines[j].strip())
                j += 1
            if len(tbl) >= 3:
                col_counts = [len(r.strip("|").split("|")) for r in tbl]
                if len(set(col_counts)) > 1:
                    warnings.append(
                        f"Markdown table around line {i + 1} has inconsistent column counts ({sorted(set(col_counts))})."
                    )
            i = j
        else:
            i += 1

    # 7. Significant source paragraph drop check (compare verified page vs primary OCR length)
    for rp in reconciled_pages:
        src = (source_primary_by_page.get(rp.page_index) or "").strip()
        dst = (rp.verified_markdown or "").strip()
        if len(src) >= 400 and len(dst) < len(src) * 0.40:
            errors.append(
                f"Page {rp.page_index + 1} verified text ({len(dst)} chars) is severely truncated compared to primary OCR ({len(src)} chars)."
            )
        elif len(src) >= 300 and len(dst) < len(src) * 0.50:
            warnings.append(
                f"Page {rp.page_index + 1} verified text ({len(dst)} chars) is substantially shorter than primary OCR ({len(src)} chars); check for omission."
            )
        elif len(src) >= 100 and not plain_text_lines(dst):
            errors.append(f"Page {rp.page_index + 1} transcription became empty after reconciliation.")

    # 8. Review flags must match unresolved critical discrepancies
    unresolved_crit = [
        d for d in discrepancies
        if d.severity == "critical" and d.resolution.get("status") != "resolved"
    ]
    if unresolved_crit and not frontmatter.get("review_required"):
        errors.append("Unresolved critical discrepancy exists but review_required is False.")

    return ValidationReport(ok=(len(errors) == 0), errors=errors, warnings=warnings)
