"""TandemLLM page-level reconciliation, cross-page analysis, and document-level composition.

Communicates strictly with the local TandemLLM inference endpoint (`http://127.0.0.1:8000/v1` by
default) with `X-Tandem: raw` so chat-memory injection and router effort overrides never interfere.
Supports native multimodal vision (original page image + high-resolution disputed crops) when
advertised by `/v1/models`. Preserves verified page transcriptions verbatim during final assembly.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from server.ocr_compose.pdf_utils import PageAsset, resize_for_model
from server.ocr_compose.reocr import ReocrRegion
from server.ocr_compose.schemas import (
    ComposeError,
    ComposeOptions,
    Discrepancy,
    NormalizedPage,
    load_prompt,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class ComposerCapabilities:
    model_id: str
    vision: bool = False
    structured: bool = False
    effort_levels: list[str] = field(default_factory=list)
    max_images: int = 0
    context_length: int = 131072
    max_output: int = 32768


@dataclass
class ReconciledPage:
    page_index: int
    verified_markdown: str
    language: str = "de"
    page_facts: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0
    inspected_vision: bool = False
    images_sent: int = 0
    discovered_discrepancies: list[dict[str, Any]] = field(default_factory=list)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the top-level JSON object from an LLM completion."""
    cleaned = _THINK_TAG_RE.sub("", text or "").strip()
    m = _JSON_BLOCK_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise ValueError("composer response did not contain a valid JSON object")


async def discover_composer_capabilities(base_url: str, requested_model: str) -> ComposerCapabilities:
    """Query local TandemLLM `/v1/models` to verify vision & reasoning_effort capabilities."""
    url = base_url.rstrip("/")
    caps = ComposerCapabilities(model_id=requested_model)
    try:
        async with httpx.AsyncClient(timeout=5.0) as cli:
            r = await cli.get(f"{url}/models")
            if r.status_code != 200:
                return caps
            data = (r.json() or {}).get("data") or []
            chosen = None
            for card in data:
                if not isinstance(card, dict):
                    continue
                if card.get("id") == requested_model:
                    chosen = card
                    break
            if chosen is None and data:
                chosen = data[0]
            if isinstance(chosen, dict):
                tandem = chosen.get("tandem") if isinstance(chosen.get("tandem"), dict) else {}
                c = tandem.get("capabilities") if isinstance(tandem.get("capabilities"), dict) else {}
                caps.vision = bool(c.get("vision", False))
                caps.structured = bool(c.get("structured", False))
                caps.effort_levels = list(c.get("effort_levels") or [])
                caps.max_images = int(tandem.get("max_images") or (8 if caps.vision else 0))
                if isinstance(tandem.get("context_length"), int):
                    caps.context_length = tandem["context_length"]
                if isinstance(tandem.get("max_output"), int) and tandem["max_output"] > 0:
                    caps.max_output = tandem["max_output"]
    except Exception:
        pass
    return caps


async def _call_composer(
    *,
    base_url: str,
    model_id: str,
    system_prompt: str,
    user_content: Any,
    reasoning_effort: str,
    supported_efforts: list[str],
    temperature: float,
    max_tokens: int,
    structured_json: bool = False,
    answer_reserve: int = 10240,
    timeout_s: float = 900.0,
) -> tuple[str, int, int, float]:
    """Call local TandemLLM `/v1/chat/completions` with `X-Tandem: raw` and streaming accumulation."""
    url = base_url.rstrip("/")
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if structured_json:
        payload["response_format"] = {"type": "json_object"}
    eff = (reasoning_effort or "").strip().lower()
    if eff:
        if supported_efforts and eff not in supported_efforts:
            if eff == "xhigh" and "high" in supported_efforts:
                eff = "high"
            elif eff == "none" and "off" in supported_efforts:
                eff = "off"
        payload["reasoning_effort"] = eff
        # Guard against uncapped `xhigh` (budget=0) consuming the entire output window and truncating
        # long JSON transcriptions: guarantee at least `answer_reserve` tokens remain for the JSON body.
        if eff == "xhigh":
            safe_budget = max(4096, min(18432, int(max_tokens) - int(answer_reserve)))
            payload["max_reasoning_tokens"] = safe_budget

    headers = {
        "Content-Type": "application/json",
        "X-Tandem": "raw",
    }
    t0 = time.perf_counter()
    parts: list[str] = []
    usage: dict[str, Any] = {}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0)) as cli:
            async with cli.stream("POST", f"{url}/chat/completions", json=payload, headers=headers) as r:
                if r.status_code != 200:
                    err_s = (await r.aread()).decode(errors="replace")[:300]
                    raise ComposeError(
                        503 if r.status_code >= 500 else r.status_code,
                        "COMPOSER_FAILED",
                        f"Composer model {model_id!r} returned HTTP {r.status_code}: {err_s}",
                        model=model_id,
                        stage="reconciling",
                        retryable=(r.status_code >= 500),
                    )
                ct = (r.headers.get("content-type") or "").lower()
                if "text/event-stream" in ct:
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        ds = line[5:].strip()
                        if not ds or ds == "[DONE]":
                            continue
                        try:
                            ev = json.loads(ds)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(ev.get("usage"), dict):
                            usage = ev["usage"]
                        choices = ev.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            piece = delta.get("content")
                            if piece:
                                parts.append(piece)
                else:
                    doc = json.loads(await r.aread())
                    piece = ((doc.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    parts.append(piece)
                    if isinstance(doc.get("usage"), dict):
                        usage = doc["usage"]
    except ComposeError:
        raise
    except httpx.TimeoutException:
        raise ComposeError(
            504,
            "COMPOSER_TIMEOUT",
            f"Composer model {model_id!r} timed out after {timeout_s:.0f}s.",
            model=model_id,
            stage="reconciling",
            retryable=True,
        ) from None
    except Exception as exc:
        raise ComposeError(
            503,
            "COMPOSER_UNREACHABLE",
            f"Composer model {model_id!r} unreachable: {exc}",
            model=model_id,
            stage="reconciling",
            retryable=True,
        ) from None

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return "".join(parts), int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), elapsed_ms


async def reconcile_page_with_composer(
    *,
    composer_url: str,
    caps: ComposerCapabilities,
    asset: PageAsset,
    total_pages: int,
    norm_pages: list[NormalizedPage],
    page_discrepancies: list[Discrepancy],
    page_regions: list[ReocrRegion],
    options: ComposeOptions,
    language_hint: str,
    reasoning_effort: str,
    temperature: float,
    allow_vision: bool = False,
    timeout_s: float = 900.0,
) -> ReconciledPage:
    """Stage A: Reconcile one page from independent OCR runs (+ optional vision when `allow_vision=True`)."""
    if asset.is_blank and all(not p.clean_markdown.strip() for p in norm_pages):
        return ReconciledPage(
            page_index=asset.page_index,
            verified_markdown="[Leere Seite]" if language_hint != "en" else "[Blank page]",
            language="de" if language_hint in ("auto", "de") else language_hint,
        )

    sys_prompt = load_prompt("reconciliation")
    use_vision_now = bool(allow_vision and caps.vision and caps.max_images >= 1)

    # Build rich structured text payload for this page
    sections: list[str] = [
        f"## Page Context\n- Original page number (1-based): {asset.page_index + 1} of {total_pages}",
        f"- Requested language: {language_hint}",
        f"- Composer input mode: {'with_images (original page + high-res crops attached)' if use_vision_now else 'text_only (NO PDF or image input attached — compare OCR texts only; never claim visual inspection)'}",
        f"- Options: preserve_tables={options.preserve_tables}, detect_checkboxes={options.detect_checkboxes}, "
        f"detect_handwriting={options.detect_handwriting}, detect_corrections={options.detect_corrections}, "
        f"preserve_headers={options.preserve_headers}, preserve_footers={options.preserve_footers}, "
        f"preserve_signatures={options.preserve_signatures}",
    ]

    if asset.native_text:
        sections.append(
            f"## Native PDF Text Layer (quality={asset.native_text_quality})\n"
            f"```text\n{asset.native_text[:12000]}\n```"
        )

    sections.append("## Independent OCR Transcriptions")
    for idx, npg in enumerate(norm_pages):
        role = "Primary candidate" if idx == 0 else f"Independent verification model #{idx + 1}"
        flags_s = f" [flags: {', '.join(npg.flags)}]" if npg.flags else ""
        sections.append(
            f"### Model `{npg.model}` ({role}){flags_s}\n"
            f"```markdown\n{npg.clean_markdown}\n```"
        )

    if page_discrepancies:
        disc_json = json.dumps([d.to_dict() for d in page_discrepancies], ensure_ascii=False, indent=2)
        sections.append(f"## Deterministic Discrepancies & Visual Check Triggers\n```json\n{disc_json}\n```")

    if page_regions:
        re_lines = []
        for reg in page_regions:
            re_lines.append(f"### Crop `{reg.region_id}` (dpi={reg.dpi}, type={reg.block_type}, discrepancies={reg.discrepancy_ids})")
            for tr in reg.transcriptions:
                re_lines.append(f"- `{tr['model']}` @ {tr['dpi']} DPI:\n```text\n{tr['text']}\n```")
        sections.append("## Targeted High-Resolution Re-OCR Results\n" + "\n".join(re_lines))

    sections.append(
        "## Required JSON Response Schema\n"
        "Return ONLY one JSON object with these exact keys:\n"
        "{\n"
        '  "verified_markdown": "Complete, faithful, professionally formatted Markdown transcription of THIS page only (do NOT include YAML frontmatter or the `### Seite N` wrapper heading).",\n'
        '  "language": "ISO 639-1 code of this page, e.g. de, en, ar",\n'
        '  "resolved_discrepancies": [{"id": "discrepancy-001", "selected_value": "...", "method": "visual_inspection|reocr_confirmation|native_text|consensus|contextual"}],\n'
        '  "unresolved_discrepancies": [{"id": "discrepancy-002", "reason": "short factual reason"}],\n'
        '  "page_facts": ["concise extracted facts (dates, diagnoses, amounts, deadlines, names, IDs) strictly from this page"],\n'
        '  "review_reasons": ["zero or more canonical reason codes from: unreadable_text, handwriting_uncertain, handwritten_correction, uncertain_checkbox, conflicting_document_date, unresolved_numeric_discrepancy, unresolved_name_discrepancy, table_structure_uncertain, missing_document_region, suspected_ocr_hallucination, truncated_ocr_output, incomplete_page"]\n'
        "}"
    )

    text_prompt = "\n\n".join(sections)
    inspected_vision = False
    images_sent = 0
    if use_vision_now:
        content_parts: list[dict[str, Any]] = []
        # Attach original rendered page image (capped at 1600px for crisp visual inspection)
        pg_jpg, _, _, pg_mime = await asyncio.to_thread(resize_for_model, asset.ref_bytes, 1600, jpeg_quality=90)
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:{pg_mime};base64,{base64.b64encode(pg_jpg).decode('ascii')}"},
        })
        images_sent += 1
        # Attach up to min(4, max_images - 1) high-resolution disputed crops
        max_crops = max(0, min(4, caps.max_images - 1))
        for reg in page_regions[:max_crops]:
            cr_jpg, _, _, cr_mime = await asyncio.to_thread(resize_for_model, reg.crop_bytes, 1400, jpeg_quality=92)
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{cr_mime};base64,{base64.b64encode(cr_jpg).decode('ascii')}"},
            })
            images_sent += 1
        content_parts.append({"type": "text", "text": text_prompt})
        user_content: Any = content_parts
        inspected_vision = True
    else:
        user_content = text_prompt

    raw_out, pt, ct, elapsed_ms = await _call_composer(
        base_url=composer_url,
        model_id=caps.model_id,
        system_prompt=sys_prompt,
        user_content=user_content,
        reasoning_effort=reasoning_effort,
        supported_efforts=caps.effort_levels,
        temperature=temperature,
        max_tokens=min(32768, caps.max_output or 32768),
        structured_json=caps.structured,
        answer_reserve=12288,
        timeout_s=timeout_s,
    )

    parsed: dict[str, Any] | None = None
    try:
        parsed = extract_json_object(raw_out)
    except ValueError:
        # If `xhigh` exhausted the output window in internal thinking before closing JSON,
        # retry ONCE with bounded `high` effort (16k thinking cap -> >=16k room for complete JSON).
        eff_low = (reasoning_effort or "").strip().lower()
        retry_eff = "high" if eff_low == "xhigh" else ("medium" if eff_low == "high" else None)
        if retry_eff:
            try:
                raw2, pt2, ct2, ms2 = await _call_composer(
                    base_url=composer_url,
                    model_id=caps.model_id,
                    system_prompt=sys_prompt,
                    user_content=user_content,
                    reasoning_effort=retry_eff,
                    supported_efforts=caps.effort_levels,
                    temperature=temperature,
                    max_tokens=min(32768, caps.max_output or 32768),
                    structured_json=caps.structured,
                    answer_reserve=12288,
                    timeout_s=timeout_s,
                )
                pt += pt2
                ct += ct2
                elapsed_ms += ms2
                parsed = extract_json_object(raw2)
            except Exception:
                parsed = None

    if parsed is None:
        # Never dump truncated raw JSON into verified_markdown; fall back cleanly to primary OCR and flag review
        stripped = _THINK_TAG_RE.sub("", raw_out).strip()
        looks_like_json = stripped.startswith("```json") or stripped.startswith("{")
        fallback_md = norm_pages[0].clean_markdown if looks_like_json else (stripped or norm_pages[0].clean_markdown)
        return ReconciledPage(
            page_index=asset.page_index,
            verified_markdown=fallback_md,
            language="de" if language_hint in ("auto", "de") else language_hint,
            review_reasons=["insufficient_verification"],
            prompt_tokens=pt,
            completion_tokens=ct,
            elapsed_ms=elapsed_ms,
            inspected_vision=inspected_vision,
            images_sent=images_sent,
        )

    verified_md = str(parsed.get("verified_markdown") or "").strip()
    primary_len = len(norm_pages[0].clean_markdown)
    # Guard against mid-string truncation (e.g., grammar-constrained JSON closing early):
    # if verified output lost >60% of a substantial primary OCR page, retry ONCE cleanly without JSON grammar.
    if primary_len >= 400 and len(verified_md) < primary_len * 0.40:
        try:
            raw_fix, pt_f, ct_f, ms_f = await _call_composer(
                base_url=composer_url,
                model_id=caps.model_id,
                system_prompt=sys_prompt,
                user_content=user_content,
                reasoning_effort="high" if (reasoning_effort or "").lower() == "xhigh" else reasoning_effort,
                supported_efforts=caps.effort_levels,
                temperature=temperature,
                max_tokens=min(32768, caps.max_output or 32768),
                structured_json=False,
                answer_reserve=12288,
                timeout_s=timeout_s,
            )
            pt += pt_f
            ct += ct_f
            elapsed_ms += ms_f
            parsed_fix = extract_json_object(raw_fix)
            cand_md = str(parsed_fix.get("verified_markdown") or "").strip()
            if len(cand_md) > len(verified_md):
                parsed = parsed_fix
                verified_md = cand_md
        except Exception:
            pass

    # Update discrepancy resolution states from composer decisions
    disc_map = {d.id: d for d in page_discrepancies}
    for item in parsed.get("resolved_discrepancies") or []:
        if not isinstance(item, dict):
            continue
        d_obj = disc_map.get(str(item.get("id") or ""))
        if d_obj is not None:
            method = str(item.get("method") or "composer_reconciliation")
            if method == "visual_inspection" and not inspected_vision:
                method = "composer_reconciliation"
            d_obj.resolution = {
                "status": "resolved",
                "selected_value": item.get("selected_value"),
                "method": method,
            }
    discovered_discs: list[dict[str, Any]] = []
    for item in parsed.get("unresolved_discrepancies") or []:
        if not isinstance(item, dict):
            continue
        d_obj = disc_map.get(str(item.get("id") or ""))
        if d_obj is not None:
            d_obj.resolution = {
                "status": "unresolved",
                "selected_value": None,
                "method": str(item.get("reason") or "manual_review_required"),
            }
        elif item.get("reason") or item.get("type"):
            discovered_discs.append(dict(item, page_index=asset.page_index))

    if not verified_md:
        verified_md = norm_pages[0].clean_markdown
    lang = str(parsed.get("language") or "de").strip().lower()[:8] or "de"
    facts = [str(x).strip() for x in (parsed.get("page_facts") or []) if str(x).strip()]
    reasons = [str(x).strip() for x in (parsed.get("review_reasons") or []) if str(x).strip()]

    return ReconciledPage(
        page_index=asset.page_index,
        verified_markdown=verified_md,
        language=lang,
        page_facts=facts,
        review_reasons=reasons,
        prompt_tokens=pt,
        completion_tokens=ct,
        elapsed_ms=elapsed_ms,
        inspected_vision=inspected_vision,
        images_sent=images_sent,
        discovered_discrepancies=discovered_discs,
    )


def analyze_cross_page_continuity(reconciled_pages: list[ReconciledPage]) -> dict[str, Any]:
    """Stage B: Deterministic cross-page inspection for multi-page tables, continuations, and dates."""
    date_re = re.compile(r"\b(\d{1,2}\.\d{1,2}\.\d{4}|\d{4}-\d{2}-\d{2})\b")
    notes: list[str] = []
    dates_per_page: dict[int, list[str]] = {}
    for idx, rp in enumerate(reconciled_pages):
        found = sorted(set(date_re.findall(rp.verified_markdown)))
        if found:
            dates_per_page[rp.page_index + 1] = found
        if idx > 0:
            prev = reconciled_pages[idx - 1].verified_markdown.rstrip()
            cur = rp.verified_markdown.lstrip()
            if prev.endswith("|") and cur.startswith("|"):
                notes.append(f"Table continues from page {reconciled_pages[idx - 1].page_index + 1} to page {rp.page_index + 1}.")
            elif prev and prev[-1] not in ".!?:|>" and cur and cur[0].islower():
                notes.append(f"Paragraph appears to continue across page {reconciled_pages[idx - 1].page_index + 1} -> {rp.page_index + 1}.")
    return {"notes": notes, "dates_per_page": dates_per_page}


async def compose_document_metadata_and_summary(
    *,
    composer_url: str,
    caps: ComposerCapabilities,
    reconciled_pages: list[ReconciledPage],
    cross_page: dict[str, Any],
    profile_cfg: dict[str, Any],
    filename: str,
    total_pages: int,
    metadata_hints: dict[str, Any],
    language_pref: str,
    generate_summary: bool,
    reasoning_effort: str,
    temperature: float,
    timeout_s: float = 600.0,
) -> tuple[dict[str, Any], str, list[str], int, int, float]:
    """Stage C: Generate YAML metadata fields, classification, and factual summary (NEVER regenerating Volltext)."""
    sys_prompt = load_prompt("document_compose")

    # Determine primary language from reconciled pages unless explicitly overridden
    if language_pref and language_pref != "auto":
        primary_lang = language_pref.strip().lower()
    else:
        lang_counts: dict[str, int] = {}
        for rp in reconciled_pages:
            lang_counts[rp.language] = lang_counts.get(rp.language, 0) + 1
        primary_lang = max(lang_counts, key=lang_counts.get) if lang_counts else "de"

    page_blocks = []
    for rp in reconciled_pages:
        facts_s = "\n".join(f"- {f}" for f in rp.page_facts[:20])
        # Keep bounded slice per page so huge 40-page documents never blow context
        body_excerpt = rp.verified_markdown[:12000]
        page_blocks.append(
            f"### Page {rp.page_index + 1}\n"
            + (f"Extracted facts:\n{facts_s}\n\n" if facts_s else "")
            + f"Verified transcription:\n```markdown\n{body_excerpt}\n```"
        )

    user_prompt = (
        f"## Document Info\n"
        f"- Source filename: `{filename}`\n"
        f"- Total PDF pages: {total_pages} (processed: {[rp.page_index + 1 for rp in reconciled_pages]})\n"
        f"- Primary language: `{primary_lang}`\n"
        f"- Generate summary: {generate_summary}\n"
        f"- Caller metadata hints: {json.dumps(metadata_hints or {}, ensure_ascii=False)}\n"
        f"- Cross-page continuity: {json.dumps(cross_page, ensure_ascii=False)}\n\n"
        f"## Allowed Classification Taxonomy\n"
        f"- Categories: {json.dumps(profile_cfg.get('categories', []), ensure_ascii=False)}\n"
        f"- Document types: {json.dumps(profile_cfg.get('document_types', []), ensure_ascii=False)}\n\n"
        f"## Verified Pages\n\n" + "\n\n".join(page_blocks) + "\n\n"
        "## Required JSON Response Schema\n"
        "Return ONLY one JSON object:\n"
        "{\n"
        '  "title": "Specific descriptive document title in the document language",\n'
        '  "date": "YYYY-MM-DD or null if uncertain",\n'
        '  "date_source": "document | explicit_user_metadata | verified_document_metadata | null",\n'
        '  "person": "Person name or null",\n'
        '  "category": "One category from taxonomy",\n'
        '  "subcategory": "Subcategory or null",\n'
        '  "document_type": "One document type from taxonomy",\n'
        '  "issuer": "Issuing institution/organization or null",\n'
        '  "recipient": "Intended recipient or null",\n'
        '  "language": "ISO 639-1 code",\n'
        '  "tags": ["lowercase", "normalized", "tags"],\n'
        '  "summary_markdown": "Concise factual summary body in Markdown (using ### subsections ONLY when relevant non-empty content exists; omit the outer ## Zusammenfassung/## Summary heading). Empty string if generate_summary is false.",\n'
        '  "review_reasons": ["zero or more review reasons such as document_date_uncertain or conflicting_document_date"]\n'
        "}"
    )

    raw_out, pt, ct, elapsed_ms = await _call_composer(
        base_url=composer_url,
        model_id=caps.model_id,
        system_prompt=sys_prompt,
        user_content=user_prompt,
        reasoning_effort=reasoning_effort,
        supported_efforts=caps.effort_levels,
        temperature=temperature,
        max_tokens=min(16384, caps.max_output or 16384),
        structured_json=caps.structured,
        answer_reserve=6144,
        timeout_s=timeout_s,
    )

    parsed: dict[str, Any] | None = None
    try:
        parsed = extract_json_object(raw_out)
    except ValueError:
        eff_low = (reasoning_effort or "").strip().lower()
        retry_eff = "high" if eff_low == "xhigh" else ("medium" if eff_low == "high" else None)
        if retry_eff:
            try:
                raw2, pt2, ct2, ms2 = await _call_composer(
                    base_url=composer_url,
                    model_id=caps.model_id,
                    system_prompt=sys_prompt,
                    user_content=user_prompt,
                    reasoning_effort=retry_eff,
                    supported_efforts=caps.effort_levels,
                    temperature=temperature,
                    max_tokens=min(16384, caps.max_output or 16384),
                    structured_json=caps.structured,
                    answer_reserve=6144,
                    timeout_s=timeout_s,
                )
                pt += pt2
                ct += ct2
                elapsed_ms += ms2
                parsed = extract_json_object(raw2)
            except Exception:
                parsed = None

    if parsed is None:
        parsed = {
            "title": filename,
            "date": None,
            "date_source": None,
            "person": (metadata_hints or {}).get("person"),
            "category": (metadata_hints or {}).get("category") or "Sonstiges",
            "subcategory": (metadata_hints or {}).get("subcategory"),
            "document_type": "Sonstiges",
            "issuer": None,
            "recipient": None,
            "language": primary_lang,
            "tags": [],
            "summary_markdown": "",
            "review_reasons": ["insufficient_verification", "document_date_uncertain"],
        }

    # Normalize metadata cleanly
    raw_date = parsed.get("date")
    if isinstance(raw_date, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", raw_date.strip()):
        norm_date: str | None = raw_date.strip()
    else:
        norm_date = None

    date_src = parsed.get("date_source")
    if norm_date is None:
        date_src = None
    elif date_src not in ("document", "explicit_user_metadata", "verified_document_metadata"):
        date_src = "document"

    tags_raw = parsed.get("tags") if isinstance(parsed.get("tags"), list) else []
    tags_norm: list[str] = []
    for t in tags_raw:
        s = re.sub(r"\s+", "-", str(t).strip().lower())
        if s and s not in tags_norm:
            tags_norm.append(s)

    meta = {
        "title": str(parsed.get("title") or filename).strip(),
        "date": norm_date,
        "date_source": date_src,
        "person": str(parsed["person"]).strip() if parsed.get("person") else (metadata_hints or {}).get("person"),
        "category": str(parsed.get("category") or (metadata_hints or {}).get("category") or "Sonstiges").strip(),
        "subcategory": str(parsed["subcategory"]).strip() if parsed.get("subcategory") else (metadata_hints or {}).get("subcategory"),
        "document_type": str(parsed.get("document_type") or "Sonstiges").strip(),
        "issuer": str(parsed["issuer"]).strip() if parsed.get("issuer") else None,
        "recipient": str(parsed["recipient"]).strip() if parsed.get("recipient") else None,
        "language": str(parsed.get("language") or primary_lang).strip().lower() or primary_lang,
        "tags": tags_norm,
    }
    summary_md = str(parsed.get("summary_markdown") or "").strip() if generate_summary else ""
    # Strip accidental outer `## Zusammenfassung` / `## Summary` heading if composer included it
    summary_md = re.sub(r"^##\s+(?:Zusammenfassung|Summary|الملخص)\s*\n+", "", summary_md, flags=re.IGNORECASE).strip()
    doc_reasons = [str(x).strip() for x in (parsed.get("review_reasons") or []) if str(x).strip()]
    if norm_date is None and "document_date_uncertain" not in doc_reasons:
        doc_reasons.append("document_date_uncertain")

    return meta, summary_md, doc_reasons, pt, ct, elapsed_ms


def _normalize_meta_dict(
    parsed: dict[str, Any],
    *,
    filename: str,
    metadata_hints: dict[str, Any],
    primary_lang: str,
) -> tuple[dict[str, Any], list[str]]:
    raw_date = parsed.get("date")
    if isinstance(raw_date, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", raw_date.strip()):
        norm_date: str | None = raw_date.strip()
    else:
        norm_date = None

    date_src = parsed.get("date_source")
    if norm_date is None:
        date_src = None
    elif date_src not in ("document", "explicit_user_metadata", "verified_document_metadata"):
        date_src = "document"

    tags_raw = parsed.get("tags") if isinstance(parsed.get("tags"), list) else []
    tags_norm: list[str] = []
    for t in tags_raw:
        s = re.sub(r"\s+", "-", str(t).strip().lower())
        if s and s not in tags_norm:
            tags_norm.append(s)

    meta = {
        "title": str(parsed.get("title") or filename).strip(),
        "date": norm_date,
        "date_source": date_src,
        "person": str(parsed["person"]).strip() if parsed.get("person") else (metadata_hints or {}).get("person"),
        "category": str(parsed.get("category") or (metadata_hints or {}).get("category") or "Sonstiges").strip(),
        "subcategory": str(parsed["subcategory"]).strip() if parsed.get("subcategory") else (metadata_hints or {}).get("subcategory"),
        "document_type": str(parsed.get("document_type") or "Sonstiges").strip(),
        "issuer": str(parsed["issuer"]).strip() if parsed.get("issuer") else None,
        "recipient": str(parsed["recipient"]).strip() if parsed.get("recipient") else None,
        "language": str(parsed.get("language") or primary_lang).strip().lower() or primary_lang,
        "tags": tags_norm,
    }
    doc_reasons = [str(x).strip() for x in (parsed.get("review_reasons") or []) if str(x).strip()]
    if norm_date is None and "document_date_uncertain" not in doc_reasons:
        doc_reasons.append("document_date_uncertain")
    return meta, doc_reasons


async def compose_single_pass_text_only(
    *,
    composer_url: str,
    caps: ComposerCapabilities,
    assets: list[PageAsset],
    total_pages: int,
    norm_by_page: dict[int, list[NormalizedPage]],
    disc_by_page: dict[int, list[Discrepancy]],
    profile_cfg: dict[str, Any],
    filename: str,
    metadata_hints: dict[str, Any],
    options: ComposeOptions,
    language_pref: str,
    reasoning_effort: str,
    temperature: float,
    timeout_s: float = 900.0,
) -> tuple[list[ReconciledPage], dict[str, Any], str, list[dict[str, Any]], list[str], int, int, float] | None:
    """Single-pass strictly text-only TandemLLM reconciliation + metadata + summary (ZERO images).

    Eliminates redundant per-page + document-level double passes for typical 1-4 page documents.
    Returns `None` if parsing fails or any requested page is missing/severely truncated so the
    caller can cleanly fall back to per-page text-only reconciliation.
    """
    sys_prompt = load_prompt("single_pass_text_only")
    primary_lang = language_pref.strip().lower() if (language_pref and language_pref != "auto") else "de"

    page_sections: list[str] = []
    for a in assets:
        p_lines = [f"### Page {a.page_index + 1} (page_index={a.page_index})"]
        if a.is_blank and all(not p.clean_markdown.strip() for p in norm_by_page[a.page_index]):
            p_lines.append("[Blank page]")
            page_sections.append("\n".join(p_lines))
            continue
        if a.native_text and a.native_text_quality == "usable":
            p_lines.append(f"Native PDF text layer (usable):\n```text\n{a.native_text[:8000]}\n```")
        for idx, npg in enumerate(norm_by_page[a.page_index]):
            role = "Primary OCR" if idx == 0 else f"Independent OCR #{idx + 1}"
            flags_s = f" [flags: {', '.join(npg.flags)}]" if npg.flags else ""
            p_lines.append(f"#### `{npg.model}` ({role}){flags_s}\n```markdown\n{npg.clean_markdown}\n```")
        p_discs = disc_by_page.get(a.page_index) or []
        if p_discs:
            p_lines.append(
                "Detected discrepancies:\n```json\n"
                + json.dumps([d.to_dict() for d in p_discs], ensure_ascii=False)
                + "\n```"
            )
        page_sections.append("\n\n".join(p_lines))

    user_prompt = (
        f"## Document Context\n"
        f"- Composer input mode: `text_only` (NO PDF or image input provided)\n"
        f"- Source filename: `{filename}`\n"
        f"- Total PDF pages: {total_pages}; selected 0-based indices: {[a.page_index for a in assets]}\n"
        f"- Requested language: `{language_pref}`\n"
        f"- Generate summary: {options.generate_summary}\n"
        f"- Options: preserve_tables={options.preserve_tables}, detect_checkboxes={options.detect_checkboxes}, "
        f"detect_handwriting={options.detect_handwriting}, detect_corrections={options.detect_corrections}, "
        f"preserve_headers={options.preserve_headers}, preserve_footers={options.preserve_footers}, "
        f"preserve_signatures={options.preserve_signatures}\n"
        f"- Caller metadata hints: {json.dumps(metadata_hints or {}, ensure_ascii=False)}\n\n"
        f"## Allowed Classification Taxonomy\n"
        f"- Categories: {json.dumps(profile_cfg.get('categories', []), ensure_ascii=False)}\n"
        f"- Document types: {json.dumps(profile_cfg.get('document_types', []), ensure_ascii=False)}\n\n"
        f"## Independent OCR Outputs By Page\n\n"
        + "\n\n".join(page_sections)
        + "\n\n## Required JSON Response Schema\n"
        "Return ONLY one JSON object:\n"
        "{\n"
        '  "title": "Specific descriptive document title in document language",\n'
        '  "date": "YYYY-MM-DD or null",\n'
        '  "date_source": "document | explicit_user_metadata | verified_document_metadata | null",\n'
        '  "person": "Person name or null",\n'
        '  "category": "Category from taxonomy",\n'
        '  "subcategory": "Subcategory or null",\n'
        '  "document_type": "Document type from taxonomy",\n'
        '  "issuer": "Issuing institution or null",\n'
        '  "recipient": "Intended recipient or null",\n'
        '  "language": "ISO 639-1 code",\n'
        '  "tags": ["lowercase", "deduplicated", "tags"],\n'
        '  "summary_markdown": "Concise factual summary Markdown using ### subsections only when relevant non-empty content exists (omit outer ## Zusammenfassung/## Summary). Empty string if generate_summary is false.",\n'
        '  "pages": [\n'
        '    {"page_index": 0, "verified_markdown": "Complete verbatim reconciled Markdown for this page (use ####/##### headings, never include ### Seite N wrapper)", "page_facts": ["key facts"]}\n'
        "  ],\n"
        '  "resolved_discrepancies": [{"id": "discrepancy-001", "selected_value": "...", "method": "ocr_comparison|native_text|consensus|contextual"}],\n'
        '  "unresolved_discrepancies": [{"id": "optional", "page_index": 0, "type": "numeric_mismatch|date_mismatch|checkbox_mismatch|handwriting_uncertain|text_mismatch", "severity": "critical|high|medium|low", "candidates": [{"model": "...", "value": "..."}], "reason": "short factual reason"}],\n'
        '  "review_reasons": ["zero or more canonical reason codes"]\n'
        "}"
    )

    raw_out, pt, ct, elapsed_ms = await _call_composer(
        base_url=composer_url,
        model_id=caps.model_id,
        system_prompt=sys_prompt,
        user_content=user_prompt,
        reasoning_effort=reasoning_effort,
        supported_efforts=caps.effort_levels,
        temperature=temperature,
        max_tokens=min(32768, caps.max_output or 32768),
        structured_json=caps.structured,
        answer_reserve=14336,
        timeout_s=timeout_s,
    )

    try:
        parsed = extract_json_object(raw_out)
    except ValueError:
        return None

    pages_raw = parsed.get("pages")
    if not isinstance(pages_raw, list):
        return None
    by_idx: dict[int, dict[str, Any]] = {}
    for item in pages_raw:
        if isinstance(item, dict) and isinstance(item.get("page_index"), int):
            by_idx[item["page_index"]] = item

    # Verify every requested page is present and not severely truncated
    reconciled: list[ReconciledPage] = []
    lang_out = str(parsed.get("language") or primary_lang).strip().lower()[:8] or primary_lang
    for a in assets:
        item = by_idx.get(a.page_index)
        if a.is_blank and all(not p.clean_markdown.strip() for p in norm_by_page[a.page_index]):
            reconciled.append(ReconciledPage(
                page_index=a.page_index,
                verified_markdown="[Leere Seite]" if lang_out != "en" else "[Blank page]",
                language=lang_out,
                inspected_vision=False,
                images_sent=0,
            ))
            continue
        if item is None:
            return None
        vmd = str(item.get("verified_markdown") or "").strip()
        src_len = len(norm_by_page[a.page_index][0].clean_markdown)
        if not vmd or (src_len >= 400 and len(vmd) < src_len * 0.40):
            return None
        facts = [str(x).strip() for x in (item.get("page_facts") or []) if str(x).strip()]
        reconciled.append(ReconciledPage(
            page_index=a.page_index,
            verified_markdown=vmd,
            language=lang_out,
            page_facts=facts,
            inspected_vision=False,
            images_sent=0,
        ))

    # Apply discrepancy resolutions onto any pre-detected deterministic discrepancies
    all_disc_map = {d.id: d for plist in disc_by_page.values() for d in plist}
    for ritem in parsed.get("resolved_discrepancies") or []:
        if not isinstance(ritem, dict):
            continue
        d_obj = all_disc_map.get(str(ritem.get("id") or ""))
        if d_obj is not None:
            method = str(ritem.get("method") or "ocr_comparison")
            if method == "visual_inspection":
                method = "ocr_comparison"
            d_obj.resolution = {
                "status": "resolved",
                "selected_value": ritem.get("selected_value"),
                "method": method,
            }

    discovered_unresolved: list[dict[str, Any]] = []
    for uitem in parsed.get("unresolved_discrepancies") or []:
        if not isinstance(uitem, dict):
            continue
        d_obj = all_disc_map.get(str(uitem.get("id") or ""))
        if d_obj is not None:
            d_obj.resolution = {
                "status": "unresolved",
                "selected_value": None,
                "method": str(uitem.get("reason") or "manual_review_required"),
            }
        elif uitem.get("reason") or uitem.get("type"):
            discovered_unresolved.append(uitem)

    meta, doc_reasons = _normalize_meta_dict(
        parsed, filename=filename, metadata_hints=metadata_hints, primary_lang=primary_lang
    )
    summary_md = str(parsed.get("summary_markdown") or "").strip() if options.generate_summary else ""
    summary_md = re.sub(r"^##\s+(?:Zusammenfassung|Summary|الملخص)\s*\n+", "", summary_md, flags=re.IGNORECASE).strip()
    return reconciled, meta, summary_md, discovered_unresolved, doc_reasons, pt, ct, elapsed_ms


async def repair_pages_with_composer(
    *,
    composer_url: str,
    caps: ComposerCapabilities,
    reconciled_pages: list[ReconciledPage],
    validation_errors: list[str],
    source_primary_by_page: dict[int, str],
    reasoning_effort: str,
    temperature: float,
    timeout_s: float = 300.0,
) -> tuple[list[ReconciledPage], int, int]:
    """Bounded single-pass targeted repair for deterministic validation failures (Section 21)."""
    sys_prompt = load_prompt("repair")
    pages_payload = [
        {
            "page_index": rp.page_index,
            "page_number": rp.page_index + 1,
            "current_markdown": rp.verified_markdown,
            "primary_source_excerpt": (source_primary_by_page.get(rp.page_index) or "")[:8000],
        }
        for rp in reconciled_pages
    ]
    user_prompt = (
        "## Deterministic Validation Errors\n"
        + "\n".join(f"- {e}" for e in validation_errors)
        + "\n\n## Pages To Repair\n```json\n"
        + json.dumps(pages_payload, ensure_ascii=False, indent=2)
        + "\n```\n\n"
        "Return ONLY one JSON object:\n"
        '{"pages": [{"page_index": 0, "verified_markdown": "..."}]}'
    )
    try:
        raw_out, pt, ct, _ = await _call_composer(
            base_url=composer_url,
            model_id=caps.model_id,
            system_prompt=sys_prompt,
            user_content=user_prompt,
            reasoning_effort=reasoning_effort if reasoning_effort in ("off", "none", "low", "medium") else "high",
            supported_efforts=caps.effort_levels,
            temperature=temperature,
            max_tokens=16384,
            timeout_s=timeout_s,
        )
        parsed = extract_json_object(raw_out)
        fixed_map: dict[int, str] = {}
        for item in parsed.get("pages") or []:
            if isinstance(item, dict) and isinstance(item.get("page_index"), int):
                md = str(item.get("verified_markdown") or "").strip()
                if md:
                    fixed_map[item["page_index"]] = md
        if not fixed_map:
            return reconciled_pages, pt, ct
        updated: list[ReconciledPage] = []
        for rp in reconciled_pages:
            if rp.page_index in fixed_map:
                updated.append(ReconciledPage(
                    page_index=rp.page_index,
                    verified_markdown=fixed_map[rp.page_index],
                    language=rp.language,
                    page_facts=list(rp.page_facts),
                    review_reasons=list(rp.review_reasons),
                    prompt_tokens=rp.prompt_tokens,
                    completion_tokens=rp.completion_tokens,
                    elapsed_ms=rp.elapsed_ms,
                    inspected_vision=rp.inspected_vision,
                ))
            else:
                updated.append(rp)
        return updated, pt, ct
    except Exception:
        return reconciled_pages, 0, 0
