"""Deterministic Python discrepancy detector executed before TandemLLM reconciliation.

Detects:
  1. Cross-model numeric, decimal, unit, arrow (`↑`/`↓`), currency, date, and identifier mismatches
     including common OCR digit-confusion patterns (`! 8.42` -> `18.42`, `3.75↑` -> `3.15↑`,
     `14.2↓` -> `14.21`, `9.8↑` -> `9.81`).
  2. Table structure & cell-level disagreements (row count mismatch, shifted columns, empty vs
     non-empty cell conflict, unbalanced HTML tables).
  3. Checkbox state conflicts (`[x]` vs `[ ]`) and single-model checkbox presence triggers.
  4. Medical/legal negation differences (`kein`/`nicht`/`Ausschluss`/`o.B.`/`negativ`/`positiv`).
  5. Missing sections, sidebar splice anomalies, repetition loops, and premature truncation.
  6. Independent visual verification triggers even when all models agree (dense numerical lab
     tables, checkbox groups, handwritten annotations / crossed-out date cues).
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from server.ocr_compose.normalization import plain_text_lines
from server.ocr_compose.schemas import Discrepancy, NormalizedPage

_DATE_RE = re.compile(r"\b(?:\d{1,2}\.\d{1,2}\.\d{2,4}|\d{4}-\d{2}-\d{2})\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_NUM_TOKEN_RE = re.compile(
    r"(?:[!<>≤≥±+-]\s*)?\d+(?:[.,]\d+)?(?:\s*[↑↓+-]|(?:\s*(?:EUR|€|USD|\$|%|mg/d[lL]|mmol/[lL]|µmol/[lL]|g/d[lL]|U/[lL]|ng/m[lL]|pg/m[lL]|ml|mg|µg|kg|cm|mm|Hz|kU/[lL]|Gpt/[lL]|Tpt/[lL]|f[lL]|pg|s|min)))?"
)
_NEGATION_RE = re.compile(
    r"\b(?:kein(?:e|en|er|es|em)?|nicht|ohne|negativ|positiv|unauffällig|auffällig|Ausschluss|ausgeschlossen|keinerlei|nie|niemals|no|not|none|negative|positive|normal|abnormal)\b",
    re.IGNORECASE,
)
_HANDWRITING_CUE_RE = re.compile(
    r"(?:handschrift|durchgestrichen|korrektur|unterschrift|stempel|~~.+?~~|\[unsicher|\[unleserlich|\b§\s*\d+[a-z]?\b|einwilligung|überweisung)",
    re.IGNORECASE,
)
# Specific OCR failure pattern: leading `!` misread as leading digit `1`, or trailing `↑`/`↓` misread as `1`
_LEADING_ONE_BANG_RE = re.compile(r"^!\s*(\d+(?:[.,]\d+)?)$")
_ARROW_TO_ONE_RE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*([↑↓])$")


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9äöüß]+", " ", (s or "").lower()).strip()


def _extract_numbers(text: str) -> list[str]:
    return [" ".join(m.group(0).split()) for m in _NUM_TOKEN_RE.finditer(text or "")]


def _is_known_ocr_digit_confusion(a: str, b: str) -> str | None:
    """Identify the specific observed OCR failure patterns for higher-priority tagging."""
    sa, sb = a.strip(), b.strip()
    # Leading `!` misread as leading digit `1` (e.g., `! 8.42` vs `18.42`)
    for x, y in ((sa, sb), (sb, sa)):
        m = _LEADING_ONE_BANG_RE.match(x)
        if m and y == "1" + m.group(1):
            return "exclamation_as_leading_digit"
        m2 = _ARROW_TO_ONE_RE.match(x)
        if m2 and y == m2.group(1) + "1":
            return "arrow_as_trailing_digit"
    # Same numeric skeleton differing by one digit with arrow
    if ("↑" in sa or "↓" in sa or "↑" in sb or "↓" in sb) and sa != sb:
        return "arrowed_numeric_mismatch"
    return None


def _estimate_y_band(line_idx: int, total_lines: int) -> tuple[float, float, float, float]:
    """Estimate normalized vertical band `[x0, y0, x1, y1]` from line reading order."""
    n = max(1, total_lines)
    center = (line_idx + 0.5) / n
    y0 = max(0.0, center - 0.12)
    y1 = min(1.0, center + 0.12)
    return (0.0, round(y0, 3), 1.0, round(y1, 3))


def detect_page_discrepancies(
    page_index: int,
    pages_by_model: list[NormalizedPage],
    *,
    native_text: str = "",
    native_text_quality: str = "none",
    detect_handwriting: bool = True,
    detect_checkboxes: bool = True,
    id_counter: list[int] | None = None,
) -> tuple[list[Discrepancy], list[str]]:
    """Compare independent OCR outputs for one page and return `(discrepancies, review_cues)`."""
    if id_counter is None:
        id_counter = [0]
    discrepancies: list[Discrepancy] = []
    review_cues: list[str] = []

    def _add(
        dtype: str,
        severity: str,
        location: dict[str, Any],
        candidates: list[dict[str, Any]],
        *,
        reason: str = "",
        needs_reocr: bool = False,
    ) -> None:
        id_counter[0] += 1
        discrepancies.append(Discrepancy(
            id=f"discrepancy-{id_counter[0]:03d}",
            page_index=page_index,
            type=dtype,
            severity=severity,
            location=location,
            candidates=candidates,
            reason=reason,
            needs_reocr=needs_reocr,
        ))

    if not pages_by_model:
        return discrepancies, ["incomplete_page"]

    # 1. Per-model structural/degeneration flags (empty, repetition, truncation, unbalanced HTML)
    for pg in pages_by_model:
        for fl in pg.flags:
            sev = "critical" if fl in ("empty_output", "repetition_loop", "truncated_output") else "high"
            _add(
                f"model_quality_{fl}",
                sev,
                {"block_type": "page", "norm_box": [0.0, 0.0, 1.0, 1.0]},
                [{"model": pg.model, "value": fl}],
                reason=f"Model {pg.model} flagged {fl} on page {page_index + 1}.",
                needs_reocr=(fl in ("empty_output", "truncated_output")),
            )
            if fl == "truncated_output":
                review_cues.append("truncated_ocr_output")
            elif fl == "repetition_loop":
                review_cues.append("suspected_ocr_hallucination")

    # 2. Cross-model comparison when >= 2 OCR models ran
    primary = pages_by_model[0]
    if len(pages_by_model) >= 2:
        for other in pages_by_model[1:]:
            # 2a. Length / missing-section divergence
            len_a = len(primary.clean_markdown)
            len_b = len(other.clean_markdown)
            if max(len_a, len_b) >= 200:
                ratio = min(len_a, len_b) / max(len_a, len_b)
                if ratio < 0.65:
                    _add(
                        "missing_section_or_truncation",
                        "high",
                        {"block_type": "page", "norm_box": [0.0, 0.0, 1.0, 1.0]},
                        [
                            {"model": primary.model, "value": f"{len_a} chars"},
                            {"model": other.model, "value": f"{len_b} chars"},
                        ],
                        reason=f"Large transcription length gap ({len_a} vs {len_b} chars).",
                        needs_reocr=True,
                    )

            # 2b. Checkbox comparison
            if detect_checkboxes and (primary.checkboxes or other.checkboxes):
                map_a = {_norm_key(c["label"]): c for c in primary.checkboxes if _norm_key(c["label"])}
                map_b = {_norm_key(c["label"]): c for c in other.checkboxes if _norm_key(c["label"])}
                for key in sorted(set(map_a) | set(map_b)):
                    ca, cb = map_a.get(key), map_b.get(key)
                    ref_cb = ca or cb
                    cb_band = list(_estimate_y_band(
                        int(ref_cb.get("line_idx", 0)), int(ref_cb.get("total_lines", 1))
                    )) if ref_cb else [0.0, 0.2, 1.0, 0.8]
                    if ca and cb and ca["checked"] != cb["checked"]:
                        _add(
                            "checkbox_mismatch",
                            "critical",
                            {"block_type": "checkbox", "label": ca["label"], "norm_box": cb_band},
                            [
                                {"model": primary.model, "value": f"{'[x]' if ca['checked'] else '[ ]'} {ca['label']}"},
                                {"model": other.model, "value": f"{'[x]' if cb['checked'] else '[ ]'} {cb['label']}"},
                            ],
                            reason="Models disagree on checkbox state.",
                            needs_reocr=True,
                        )
                    elif (ca is None) != (cb is None):
                        present_m = primary.model if ca else other.model
                        present_c = ca or cb
                        _add(
                            "checkbox_missing_in_model",
                            "high",
                            {"block_type": "checkbox", "label": present_c["label"], "norm_box": cb_band},
                            [
                                {"model": present_m, "value": present_c["raw"]},
                                {"model": other.model if ca else primary.model, "value": None},
                            ],
                            reason="Checkbox detected by only one OCR model.",
                            needs_reocr=True,
                        )

            # 2c. Table-by-table & cell-by-cell comparison
            n_tbl_a, n_tbl_b = len(primary.tables), len(other.tables)
            if n_tbl_a != n_tbl_b:
                _add(
                    "table_count_mismatch",
                    "high",
                    {"block_type": "table", "norm_box": [0.0, 0.15, 1.0, 0.92]},
                    [
                        {"model": primary.model, "value": f"{n_tbl_a} table(s)"},
                        {"model": other.model, "value": f"{n_tbl_b} table(s)"},
                    ],
                    reason="Models detected different numbers of tables.",
                    needs_reocr=True,
                )

            for t_idx in range(min(n_tbl_a, n_tbl_b)):
                rows_a = primary.tables[t_idx].get("rows") or []
                rows_b = other.tables[t_idx].get("rows") or []
                if abs(len(rows_a) - len(rows_b)) >= 2:
                    _add(
                        "table_row_count_mismatch",
                        "critical",
                        {"block_type": "table", "table_index": t_idx, "norm_box": [0.0, 0.15, 1.0, 0.92]},
                        [
                            {"model": primary.model, "value": f"{len(rows_a)} rows"},
                            {"model": other.model, "value": f"{len(rows_b)} rows"},
                        ],
                        reason="Significant row count disagreement in table.",
                        needs_reocr=True,
                    )
                # Align rows by first-column row label (critical for lab tables!)
                by_label_a: dict[str, tuple[int, list[str]]] = {}
                by_label_b: dict[str, tuple[int, list[str]]] = {}
                for ri, row in enumerate(rows_a):
                    if row and _norm_key(row[0]):
                        by_label_a.setdefault(_norm_key(row[0]), (ri, row))
                for ri, row in enumerate(rows_b):
                    if row and _norm_key(row[0]):
                        by_label_b.setdefault(_norm_key(row[0]), (ri, row))

                for rkey in sorted(set(by_label_a) & set(by_label_b)):
                    ri_a, ra = by_label_a[rkey]
                    _ri_b, rb = by_label_b[rkey]
                    max_cols = max(len(ra), len(rb))
                    y_band = _estimate_y_band(ri_a, max(len(rows_a), 1))
                    # Detect shifted columns or empty-vs-filled cell discrepancies
                    for ci in range(1, max_cols):
                        va = ra[ci].strip() if ci < len(ra) else ""
                        vb = rb[ci].strip() if ci < len(rb) else ""
                        if va == vb:
                            continue
                        if (not va) != (not vb):
                            _add(
                                "table_empty_cell_mismatch",
                                "critical",
                                {
                                    "block_type": "table_cell",
                                    "table_index": t_idx,
                                    "row": ri_a,
                                    "row_label": ra[0],
                                    "column": ci,
                                    "norm_box": list(y_band),
                                },
                                [
                                    {"model": primary.model, "value": va},
                                    {"model": other.model, "value": vb},
                                ],
                                reason="One model has an empty table cell where the other has a value (possible shift or hallucination).",
                                needs_reocr=True,
                            )
                            continue
                        pattern = _is_known_ocr_digit_confusion(va, vb)
                        has_num = bool(_NUM_TOKEN_RE.search(va) or _NUM_TOKEN_RE.search(vb))
                        if pattern or has_num:
                            _add(
                                pattern or "numeric_mismatch",
                                "critical",
                                {
                                    "block_type": "table_cell",
                                    "table_index": t_idx,
                                    "row": ri_a,
                                    "row_label": ra[0],
                                    "column": ci,
                                    "norm_box": list(y_band),
                                },
                                [
                                    {"model": primary.model, "value": va},
                                    {"model": other.model, "value": vb},
                                ],
                                reason=f"Table cell value disagreement in row {ra[0]!r}"
                                       + (f" ({pattern})" if pattern else "."),
                                needs_reocr=True,
                            )

            # 2d. Line-level sequence alignment for dates, times, numbers, negations, and prose
            lines_a = plain_text_lines(primary.clean_markdown)
            lines_b = plain_text_lines(other.clean_markdown)
            sm = difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    continue
                seg_a = " ".join(lines_a[i1:i2])
                seg_b = " ".join(lines_b[j1:j2])
                y_band = _estimate_y_band(i1, max(len(lines_a), 1))

                # Dates & times mismatch
                dates_a = set(_DATE_RE.findall(seg_a))
                dates_b = set(_DATE_RE.findall(seg_b))
                if dates_a != dates_b and (dates_a or dates_b):
                    _add(
                        "date_mismatch",
                        "critical",
                        {"block_type": "paragraph", "line_range": [i1, i2], "norm_box": list(y_band)},
                        [
                            {"model": primary.model, "value": seg_a[:220]},
                            {"model": other.model, "value": seg_b[:220]},
                        ],
                        reason=f"Date disagreement: {sorted(dates_a)} vs {sorted(dates_b)}.",
                        needs_reocr=True,
                    )
                    continue

                times_a = set(_TIME_RE.findall(seg_a))
                times_b = set(_TIME_RE.findall(seg_b))
                if times_a != times_b and (times_a or times_b):
                    _add(
                        "time_mismatch",
                        "high",
                        {"block_type": "paragraph", "line_range": [i1, i2], "norm_box": list(y_band)},
                        [
                            {"model": primary.model, "value": seg_a[:220]},
                            {"model": other.model, "value": seg_b[:220]},
                        ],
                        reason=f"Time disagreement: {sorted(times_a)} vs {sorted(times_b)}.",
                        needs_reocr=True,
                    )
                    continue

                # Negation flip mismatch
                neg_a = {m.group(0).lower() for m in _NEGATION_RE.finditer(seg_a)}
                neg_b = {m.group(0).lower() for m in _NEGATION_RE.finditer(seg_b)}
                if neg_a != neg_b:
                    _add(
                        "negation_mismatch",
                        "critical",
                        {"block_type": "paragraph", "line_range": [i1, i2], "norm_box": list(y_band)},
                        [
                            {"model": primary.model, "value": seg_a[:240]},
                            {"model": other.model, "value": seg_b[:240]},
                        ],
                        reason="Potential negation or clinical polarity disagreement.",
                        needs_reocr=True,
                    )
                    continue

                # Numeric / dosage / measurement mismatch in prose
                nums_a = _extract_numbers(seg_a)
                nums_b = _extract_numbers(seg_b)
                if nums_a != nums_b and (nums_a or nums_b):
                    # Check for explicit digit confusion patterns
                    pat = None
                    for na in nums_a:
                        for nb in nums_b:
                            pat = pat or _is_known_ocr_digit_confusion(na, nb)
                    _add(
                        pat or "numeric_mismatch",
                        "critical",
                        {"block_type": "paragraph", "line_range": [i1, i2], "norm_box": list(y_band)},
                        [
                            {"model": primary.model, "value": seg_a[:240]},
                            {"model": other.model, "value": seg_b[:240]},
                        ],
                        reason=f"Numeric mismatch: {nums_a[:5]} vs {nums_b[:5]}.",
                        needs_reocr=True,
                    )
                    continue

                # Large missing block (>80 chars) on one side (e.g. sidebar or paragraph dropped)
                if tag in ("delete", "insert") and max(len(seg_a), len(seg_b)) >= 80:
                    _add(
                        "missing_block",
                        "high",
                        {"block_type": "paragraph", "line_range": [i1, i2], "norm_box": list(y_band)},
                        [
                            {"model": primary.model, "value": seg_a[:240]},
                            {"model": other.model, "value": seg_b[:240]},
                        ],
                        reason="Substantial text block present in only one OCR output.",
                        needs_reocr=False,
                    )

    # 3. Cross-check against usable native PDF text layer for dates & critical numbers
    if native_text_quality == "usable" and native_text:
        native_dates = set(_DATE_RE.findall(native_text))
        ocr_dates = set(_DATE_RE.findall(primary.clean_markdown))
        missing_dates = native_dates - ocr_dates
        if missing_dates:
            _add(
                "native_text_date_diff",
                "high",
                {"block_type": "page", "norm_box": [0.0, 0.0, 1.0, 1.0]},
                [
                    {"model": primary.model, "value": sorted(ocr_dates)},
                    {"model": "pdf_native_text", "value": sorted(native_dates)},
                ],
                reason=f"Native PDF text layer contains date(s) absent from primary OCR: {sorted(missing_dates)}.",
                needs_reocr=False,
            )

    # 4. Independent visual verification triggers EVEN WHEN ALL MODELS AGREE (Section 9.3)
    combined_text = primary.clean_markdown
    if detect_checkboxes and len(primary.checkboxes) >= 2:
        if not any(d.type.startswith("checkbox") for d in discrepancies):
            _add(
                "visual_check_checkbox_group",
                "medium",
                {"block_type": "checkbox", "norm_box": [0.0, 0.15, 1.0, 0.90]},
                [{"model": pg.model, "value": f"{len(pg.checkboxes)} checkboxes"} for pg in pages_by_model],
                reason="Page contains checkbox group; verify visually even on model agreement.",
                needs_reocr=True,
            )

    if detect_handwriting and _HANDWRITING_CUE_RE.search(combined_text):
        _add(
            "visual_check_handwriting_or_form",
            "medium",
            {"block_type": "handwriting", "norm_box": [0.0, 0.0, 1.0, 1.0]},
            [{"model": primary.model, "value": "handwriting/form/correction cue detected"}],
            reason="Page contains form/handwriting/correction cues requiring visual confirmation.",
            needs_reocr=False,
        )

    # Dense numerical table trigger (>= 8 numeric rows)
    for t_idx, tbl in enumerate(primary.tables):
        rows = tbl.get("rows") or []
        num_rows = sum(1 for r in rows if any(_NUM_TOKEN_RE.search(c) for c in r[1:]))
        if num_rows >= 8 and not any(d.location.get("table_index") == t_idx for d in discrepancies):
            _add(
                "visual_check_dense_numeric_table",
                "medium",
                {"block_type": "table", "table_index": t_idx, "norm_box": [0.0, 0.12, 1.0, 0.92]},
                [{"model": primary.model, "value": f"{num_rows} numeric rows"}],
                reason="Dense numerical table warrants visual verification.",
                needs_reocr=True,
            )

    # Cap discrepancies per page to the highest-priority 40 items so prompts stay focused
    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    discrepancies.sort(key=lambda d: (sev_rank.get(d.severity, 9), d.id))
    return discrepancies[:40], sorted(set(review_cues))
