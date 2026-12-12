"""Dedicated OCR output adapters normalizing heterogeneous model outputs into a common block tree.

Supports LightOnOCR, OCRia, PaddleOCR-VL, and any future registered OCR model via a clean
fallback adapter. Preserves raw model output verbatim and never fabricates bounding boxes or
confidence scores when the source model did not provide them.
"""

from __future__ import annotations

import html as _html
import re
import unicodedata
from html.parser import HTMLParser
from typing import Any

from server.ocr_compose.schemas import NormalizedBlock, NormalizedPage

# Model-specific grounding / special tokens to strip cleanly
_GROUNDING_BBOX_RE = re.compile(
    r"(?:<\|ref\|>.*?<\|/ref\|>\s*)?<\|det\|>\s*\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]\s*<\|/det\|>",
    re.DOTALL,
)
_PADDLE_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")
_OUTER_FENCE_RE = re.compile(r"^\s*```(?:markdown|md|html)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_CHECKBOX_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?(\[[ xX✓✔☑☒]\]|[☐☑☒✓✔])\s+(.*)$")
_INLINE_CHECKBOX_RE = re.compile(r"(\[[ xX✓✔]\]|[☐☑☒])")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_RE = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+(.*)$")
_PAGE_NUM_RE = re.compile(r"^\s*(?:Seite|Page)\s+\d+(?:\s*(?:von|of|/)\s*\d+)?\s*$", re.IGNORECASE)
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_SOFT_HYPHEN_RE = re.compile(r"\u00ad")
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")


class _HTMLTableParser(HTMLParser):
    """Extract normalized rows/cells from an HTML `<table>` without losing empty cells."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None
        self._colspan: int = 1
        self.unbalanced = False
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        t = tag.lower()
        if t == "table":
            self._depth += 1
        elif t == "tr":
            self._cur_row = []
        elif t in ("td", "th"):
            if self._cur_row is None:
                self._cur_row = []
            self._cur_cell = []
            self._colspan = 1
            for k, v in attrs:
                if k.lower() == "colspan" and v and v.isdigit():
                    self._colspan = max(1, min(20, int(v)))
        elif t == "br" and self._cur_cell is not None:
            self._cur_cell.append(" ")

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if t == "table":
            self._depth -= 1
            if self._depth < 0:
                self.unbalanced = True
        elif t in ("td", "th"):
            if self._cur_row is not None and self._cur_cell is not None:
                val = " ".join("".join(self._cur_cell).split())
                self._cur_row.append(val)
                for _ in range(self._colspan - 1):
                    self._cur_row.append("")
            self._cur_cell = None
            self._colspan = 1
        elif t == "tr":
            if self._cur_row is not None:
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str):
        if self._cur_cell is not None:
            self._cur_cell.append(data)


def parse_html_table(html_str: str) -> tuple[list[list[str]], bool]:
    """Parse an HTML table into rows of strings; return `(rows, is_balanced)`."""
    opens = len(re.findall(r"<table\b", html_str, re.IGNORECASE))
    closes = len(re.findall(r"</table\s*>", html_str, re.IGNORECASE))
    p = _HTMLTableParser()
    try:
        p.feed(html_str)
        p.close()
    except Exception:
        return [], False
    balanced = (opens == closes) and not p.unbalanced and p._depth == 0
    return p.rows, balanced


def parse_markdown_table(lines: list[str]) -> list[list[str]]:
    """Parse a GFM pipe table into cell rows (excluding the alignment separator row)."""
    rows: list[list[str]] = []
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            continue
        inner = s.strip("|")
        cells = [c.strip() for c in inner.split("|")]
        if cells and all(re.match(r"^:?-{2,}:?$", c) or c == "" for c in cells) and any("-" in c for c in cells):
            continue
        rows.append(cells)
    return rows


def _normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SOFT_HYPHEN_RE.sub("", text)
    text = text.replace("\u00a0", " ")
    return text


def _normalize_checkbox_symbols(text: str) -> str:
    text = text.replace("☑", "[x]").replace("☒", "[x]").replace("☐", "[ ]")
    text = re.sub(r"\[[X✓✔]\]", "[x]", text)
    return text


def _clean_by_adapter(model_id: str, raw: str, width: int, height: int) -> tuple[str, list[dict[str, Any]]]:
    """Model-specific cleanup preserving any native bounding boxes emitted by grounding models."""
    text = _normalize_unicode(raw or "")
    m = _OUTER_FENCE_RE.match(text)
    if m:
        text = m.group(1)

    native_boxes: list[dict[str, Any]] = []
    low = (model_id or "").lower()

    # Extract and strip `<|det|>[[x0,y0,x1,y1]]<|/det|>` if present (1000-scale normalized coords)
    def _cap_det(match: re.Match) -> str:
        x0, y0, x1, y1 = (int(match.group(i)) for i in range(1, 5))
        native_boxes.append({
            "bbox": [
                int(round(x0 / 1000.0 * width)),
                int(round(y0 / 1000.0 * height)),
                int(round(x1 / 1000.0 * width)),
                int(round(y1 / 1000.0 * height)),
            ]
        })
        return ""

    text = _GROUNDING_BBOX_RE.sub(_cap_det, text)
    if "paddle" in low:
        text = _PADDLE_LOC_RE.sub("", text)
    if "ocria" in low:
        # OCRia occasionally wraps semantic aside/margin notes in HTML tags; keep semantic text readable
        text = re.sub(r"</?(?:aside|header|footer|section|article|main|div|span)\b[^>]*>", "", text, flags=re.IGNORECASE)
    if "lighton" in low:
        # Remove empty image markdown placeholders that LightOnOCR sometimes emits for logos/stamps
        text = re.sub(r"!\[image\]\([^)]*\)", "[Grafik/Bild]", text)

    text = _normalize_checkbox_symbols(text)
    return text.strip(), native_boxes


def _detect_quality_flags(raw: str, clean: str) -> list[str]:
    """Detect degenerate OCR behaviors directly on a single model's page output."""
    flags: list[str] = []
    if not clean.strip():
        flags.append("empty_output")
        return flags

    # Unbalanced HTML table tags
    t_open = len(re.findall(r"<table\b", clean, re.IGNORECASE))
    t_close = len(re.findall(r"</table\s*>", clean, re.IGNORECASE))
    if t_open != t_close:
        flags.append("unbalanced_html_table")

    # Repetitive generation loop (same non-trivial line repeated >= 6 times consecutively)
    lines = [ln.strip() for ln in clean.splitlines() if len(ln.strip()) >= 8]
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= 6:
                flags.append("repetition_loop")
                break
        else:
            run = 1

    # Duplicated large paragraph blocks
    paras = [p.strip() for p in re.split(r"\n\s*\n", clean) if len(p.strip()) >= 80]
    if len(paras) >= 3 and len(set(paras)) <= len(paras) - 2:
        flags.append("duplicated_paragraphs")

    # Model meta-commentary leakage
    commentary_re = re.compile(
        r"^(?:Here is the transcription|Sure, here|I have transcribed|Note:|Hier ist die Transkription)",
        re.IGNORECASE | re.MULTILINE,
    )
    if commentary_re.search(clean):
        flags.append("model_commentary")

    # Premature truncation cue (abrupt cutoff mid-HTML-tag or mid-table without closing)
    tail = clean.rstrip()[-40:]
    if ("<td" in tail and "</td" not in tail) or ("<tr" in tail and "</tr" not in tail):
        flags.append("truncated_output")

    return flags


def normalize_page(
    *,
    page_index: int,
    model_id: str,
    raw_markdown: str,
    width: int,
    height: int,
) -> NormalizedPage:
    """Convert one OCR model's raw page output into a structured `NormalizedPage`."""
    clean, _native_boxes = _clean_by_adapter(model_id, raw_markdown, width, height)
    flags = _detect_quality_flags(raw_markdown, clean)

    blocks: list[NormalizedBlock] = []
    tables: list[dict[str, Any]] = []
    checkboxes: list[dict[str, Any]] = []
    order = 0

    def _add(btype: str, text: str, *, rows: list[list[str]] | None = None, checked: bool | None = None) -> None:
        nonlocal order
        order += 1
        blocks.append(NormalizedBlock(
            id=f"p{page_index}-b{order:04d}",
            type=btype,
            text=text,
            reading_order=order,
            bbox=None,
            confidence=None,
            rows=rows,
            checked=checked,
        ))

    # Split out HTML tables first so they stay intact as table blocks
    pos = 0
    segments: list[tuple[str, str]] = []
    for m in _HTML_TABLE_RE.finditer(clean):
        if m.start() > pos:
            segments.append(("md", clean[pos:m.start()]))
        segments.append(("html_table", m.group(0)))
        pos = m.end()
    if pos < len(clean):
        segments.append(("md", clean[pos:]))

    for seg_kind, seg_text in segments:
        if seg_kind == "html_table":
            rows, balanced = parse_html_table(seg_text)
            if not balanced and "unbalanced_html_table" not in flags:
                flags.append("unbalanced_html_table")
            tables.append({"format": "html", "rows": rows, "raw": seg_text, "balanced": balanced})
            _add("table", seg_text, rows=rows)
            continue

        lines = seg_text.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i]
            stripped = ln.strip()
            if not stripped:
                i += 1
                continue

            # GFM pipe table
            if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
                tbl_lines = [ln]
                j = i + 1
                while j < len(lines) and lines[j].strip().startswith("|"):
                    tbl_lines.append(lines[j])
                    j += 1
                if len(tbl_lines) >= 2:
                    rows = parse_markdown_table(tbl_lines)
                    raw_tbl = "\n".join(tbl_lines)
                    tables.append({"format": "markdown", "rows": rows, "raw": raw_tbl, "balanced": True})
                    _add("table", raw_tbl, rows=rows)
                    i = j
                    continue

            # Page number footer/header
            if _PAGE_NUM_RE.match(stripped):
                _add("page_number", stripped)
                i += 1
                continue

            # Heading
            hm = _HEADING_RE.match(stripped)
            if hm:
                lvl = len(hm.group(1))
                _add("title" if lvl == 1 else "heading", hm.group(2).strip())
                i += 1
                continue

            # Checkbox line
            cm = _CHECKBOX_LINE_RE.match(ln)
            if cm:
                mark = cm.group(1)
                checked = mark in ("[x]", "[X]", "[✓]", "[✔]", "☑", "☒", "✓", "✔")
                label = cm.group(2).strip()
                checkboxes.append({
                    "checked": checked, "label": label, "raw": stripped,
                    "line_idx": i, "total_lines": max(1, len(lines)),
                })
                _add("checkbox", stripped, checked=checked)
                i += 1
                continue

            # Inline checkbox group (e.g. `[x] Ja  [ ] Nein`)
            if _INLINE_CHECKBOX_RE.search(stripped):
                for im_cb in re.finditer(r"(\[[ xX✓✔]\])\s*([^\[|\n]{1,60})", stripped):
                    chk = im_cb.group(1).lower() != "[ ]"
                    lbl = im_cb.group(2).strip(" ·,;|:")
                    if lbl:
                        checkboxes.append({
                            "checked": chk, "label": lbl, "raw": im_cb.group(0).strip(),
                            "line_idx": i, "total_lines": max(1, len(lines)),
                        })
                _add("form_field", stripped)
                i += 1
                continue

            # Bracketed visual markers (signature / stamp / handwriting / image)
            low_s = stripped.lower()
            if "unterschrift" in low_s or "signature" in low_s:
                if stripped.startswith("[") and stripped.endswith("]"):
                    _add("signature", stripped)
                    i += 1
                    continue
            if stripped.startswith("[") and stripped.endswith("]") and ("stempel" in low_s or "stamp" in low_s):
                _add("stamp", stripped)
                i += 1
                continue
            if stripped.startswith("[") and stripped.endswith("]") and ("handschrift" in low_s or "handwritten" in low_s):
                _add("handwriting", stripped)
                i += 1
                continue

            # Bullet / numbered list block
            if _LIST_RE.match(ln):
                list_lines = [ln]
                j = i + 1
                while j < len(lines) and lines[j].strip() and (
                    _LIST_RE.match(lines[j]) or lines[j].startswith("  ")
                ):
                    if _CHECKBOX_LINE_RE.match(lines[j]):
                        break
                    list_lines.append(lines[j])
                    j += 1
                _add("list", "\n".join(list_lines))
                i = j
                continue

            # Regular paragraph (accumulate until blank line or structural break)
            para_lines = [ln]
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                ns = nxt.strip()
                if not ns:
                    break
                if (
                    ns.startswith("|")
                    or _HEADING_RE.match(ns)
                    or _CHECKBOX_LINE_RE.match(nxt)
                    or _LIST_RE.match(nxt)
                    or _PAGE_NUM_RE.match(ns)
                ):
                    break
                para_lines.append(nxt)
                j += 1
            _add("paragraph", "\n".join(para_lines))
            i = j

    return NormalizedPage(
        page_index=page_index,
        model=model_id,
        width=width,
        height=height,
        raw_markdown=raw_markdown,
        clean_markdown=clean,
        blocks=blocks,
        tables=tables,
        checkboxes=checkboxes,
        flags=flags,
    )


def plain_text_lines(text: str) -> list[str]:
    """Strip HTML/Markdown decoration to plain comparable lines."""
    s = _HTML_TAG_STRIP_RE.sub(" ", _html.unescape(text or ""))
    out = []
    for ln in s.splitlines():
        cleaned = " ".join(ln.replace("**", "").replace("__", "").split())
        if cleaned:
            out.append(cleaned)
    return out
