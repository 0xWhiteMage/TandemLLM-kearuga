"""Deterministic Familienablage YAML frontmatter, Markdown assembly, and existing-MD merger."""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any

import yaml

from server.ocr_compose.reconciliation import ReconciledPage

_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_GENERATED_H2_RE = re.compile(
    r"^##\s+(?:Zusammenfassung|Summary|الملخص|Volltext|Full Text|النص الكامل)\s*$",
    re.MULTILINE | re.IGNORECASE,
)


def _headings_for(profile_cfg: dict[str, Any], language: str) -> dict[str, str]:
    all_h = profile_cfg.get("headings") or {}
    lang = (language or "de").strip().lower()
    if lang in all_h:
        return dict(all_h[lang])
    if lang.startswith("en"):
        return dict(all_h.get("en") or {"summary": "Summary", "full_text": "Full Text", "page": "Page"})
    if lang.startswith("ar"):
        return dict(all_h.get("ar") or {"summary": "الملخص", "full_text": "النص الكامل", "page": "الصفحة"})
    return dict(all_h.get("de") or {"summary": "Zusammenfassung", "full_text": "Volltext", "page": "Seite"})


def build_frontmatter_dict(
    meta: dict[str, Any],
    *,
    filename: str,
    total_pages: int,
    review_required: bool,
    review_reasons: list[str],
) -> dict[str, Any]:
    """Construct the canonical Familienablage YAML frontmatter dictionary in deterministic key order."""
    # Convert ISO date string to datetime.date so YAML emits unquoted `YYYY-MM-DD` cleanly
    date_val: Any = meta.get("date")
    if isinstance(date_val, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", date_val):
        try:
            date_val = _dt.date.fromisoformat(date_val)
        except ValueError:
            date_val = None
    elif not isinstance(date_val, _dt.date):
        date_val = None

    return {
        "title": str(meta.get("title") or filename),
        "date": date_val,
        "date_source": meta.get("date_source") if date_val is not None else None,
        "person": meta.get("person") or None,
        "category": str(meta.get("category") or "Sonstiges"),
        "subcategory": meta.get("subcategory") or None,
        "document_type": str(meta.get("document_type") or "Sonstiges"),
        "issuer": meta.get("issuer") or None,
        "recipient": meta.get("recipient") or None,
        "language": str(meta.get("language") or "de"),
        "tags": list(meta.get("tags") or []),
        "file": filename,
        "pages": int(total_pages),
        "review_required": bool(review_required),
        "review_reasons": list(review_reasons),
    }


def serialize_frontmatter_json_safe(fm: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy of `fm` (converting `datetime.date` to ISO string)."""
    out = dict(fm)
    if isinstance(out.get("date"), _dt.date):
        out["date"] = out["date"].isoformat()
    return out


def dump_yaml_frontmatter(fm: dict[str, Any]) -> str:
    """Serialize YAML frontmatter cleanly with preserved field order and UTF-8 characters."""
    dumped = yaml.safe_dump(
        fm,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=120,
    ).strip()
    return f"---\n{dumped}\n---"


def _normalize_page_headings(md: str) -> str:
    """Ensure headings inside `### Seite N` start at `####` or deeper so H1/H2/H3 never break structure."""
    lines = (md or "").splitlines()
    min_level: int | None = None
    in_fence = False
    for ln in lines:
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^(#{1,6})\s+\S", ln)
        if m:
            lvl = len(m.group(1))
            if min_level is None or lvl < min_level:
                min_level = lvl
    if min_level is None or min_level >= 4:
        return (md or "").strip()
    shift = 4 - min_level
    out: list[str] = []
    in_fence = False
    for ln in lines:
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            out.append(ln)
            continue
        if not in_fence:
            m = re.match(r"^(#{1,6})(\s+\S.*)$", ln)
            if m:
                new_lvl = min(6, len(m.group(1)) + shift)
                out.append("#" * new_lvl + m.group(2))
                continue
        out.append(ln)
    return "\n".join(out).strip()


def _strip_empty_headings(md: str) -> str:
    """Remove any empty `###` / `####` headings that have no content before the next heading."""
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^#{3,6}\s+\S", ln):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines) or re.match(r"^#{1,6}\s+\S", lines[j]):
                i = j
                continue
        out.append(ln)
        i += 1
    return "\n".join(out).strip()


def _parse_existing_markdown(existing_md: str) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Parse existing Markdown into `(yaml_dict, [(heading_or_preamble, section_text)])`."""
    fm_dict: dict[str, Any] = {}
    body = existing_md or ""
    m = _FM_RE.match(body)
    if m:
        try:
            loaded = yaml.safe_load(m.group(1))
            if isinstance(loaded, dict):
                fm_dict = loaded
        except yaml.YAMLError:
            pass
        body = body[m.end():]

    # Split body by level-2 headings (`## ...`) to isolate user custom sections vs generated ones
    sections: list[tuple[str, str]] = []
    cur_h = ""
    cur_lines: list[str] = []
    for ln in body.splitlines():
        if re.match(r"^##\s+\S", ln):
            if cur_lines or cur_h:
                sections.append((cur_h, "\n".join(cur_lines).strip()))
            cur_h = ln.strip()
            cur_lines = []
        else:
            cur_lines.append(ln)
    if cur_lines or cur_h:
        sections.append((cur_h, "\n".join(cur_lines).strip()))
    return fm_dict, sections


def assemble_markdown(
    *,
    frontmatter: dict[str, Any],
    summary_markdown: str,
    reconciled_pages: list[ReconciledPage],
    profile_cfg: dict[str, Any],
    generate_frontmatter: bool = True,
    generate_summary: bool = True,
    existing_markdown: str | None = None,
    merge_strategy: str = "preserve_user_content",
) -> tuple[str, dict[str, Any], list[str]]:
    """Deterministically assemble the final archival Markdown document.

    Preserves verified page transcriptions verbatim and supports merging with an existing
    Markdown companion without losing custom YAML fields or user-written sections.
    Returns `(final_markdown, merged_frontmatter, merge_warnings)`.
    """
    lang = str(frontmatter.get("language") or "de")
    h = _headings_for(profile_cfg, lang)
    merged_fm = dict(frontmatter)
    merge_warnings: list[str] = []
    preserved_sections: list[tuple[str, str]] = []

    if existing_markdown and merge_strategy != "generate_new":
        ex_fm, ex_sections = _parse_existing_markdown(existing_markdown)
        # Preserve custom YAML keys and non-conflicting user metadata
        if merge_strategy == "preserve_user_content":
            for k, v in ex_fm.items():
                if k not in merged_fm:
                    merged_fm[k] = v
                elif k == "tags" and isinstance(v, list):
                    combined = list(merged_fm.get("tags") or [])
                    for t in v:
                        s = str(t).strip().lower()
                        if s and s not in combined:
                            combined.append(s)
                    merged_fm["tags"] = combined
                elif k in ("person", "category", "subcategory") and v and not merged_fm.get(k):
                    merged_fm[k] = v
                elif k in ("title", "date", "issuer") and v and merged_fm.get(k) and str(v) != str(merged_fm.get(k)):
                    merge_warnings.append(
                        f"Existing frontmatter field '{k}' ({v}) differs from newly extracted value ({merged_fm.get(k)}); preserved existing metadata where configured."
                    )
                    if k == "title":
                        merged_fm[k] = v

        # Preserve user-written sections (any H2 section other than generated Summary / Volltext)
        for sec_h, sec_body in ex_sections:
            if not sec_body:
                continue
            if sec_h and _GENERATED_H2_RE.match(sec_h):
                continue
            preserved_sections.append((sec_h, sec_body))

    parts: list[str] = []
    if generate_frontmatter:
        parts.append(dump_yaml_frontmatter(merged_fm))

    # Preserve preamble user notes (before first H2) if any
    for sec_h, sec_body in preserved_sections:
        if not sec_h and sec_body:
            parts.append(sec_body)

    clean_summary = _strip_empty_headings(summary_markdown or "")
    if generate_summary and clean_summary:
        parts.append(f"## {h['summary']}\n\n{clean_summary}")

    # Preserve named user-written H2 sections (e.g. `## Notizen`, `## Links`, wikilinks)
    for sec_h, sec_body in preserved_sections:
        if sec_h and sec_body:
            parts.append(f"{sec_h}\n\n{sec_body}")

    # Full verified transcription with 1-based original page numbers
    page_chunks: list[str] = []
    for rp in sorted(reconciled_pages, key=lambda p: p.page_index):
        pg_num = rp.page_index + 1
        body = _normalize_page_headings(rp.verified_markdown or "")
        page_chunks.append(f"### {h['page']} {pg_num}\n\n{body}")
    parts.append(f"## {h['full_text']}\n\n" + "\n\n".join(page_chunks))

    final_md = "\n\n".join(p.strip() for p in parts if p.strip()) + "\n"
    return final_md, merged_fm, merge_warnings
