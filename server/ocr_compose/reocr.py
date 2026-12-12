"""Targeted high-resolution regional re-OCR for disputed or visually ambiguous page regions.

Renders padded 350–450 DPI crops directly from the original PDF and submits them only using
each OCR model's supported recognition modes (never unsupported free-form instructions). Also
retains the high-resolution crop images so a vision-capable composer model can inspect them.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from server.ocr_compose.pdf_utils import PageAsset, render_highres_crop_sync, resize_for_model
from server.ocr_compose.scheduler import call_worker_image_ocr, plan_execution_waves
from server.ocr_compose.schemas import Discrepancy


@dataclass
class ReocrRegion:
    region_id: str
    page_index: int
    block_type: str
    norm_box: tuple[float, float, float, float]
    dpi: int
    pixel_bbox: list[int]
    discrepancy_ids: list[str]
    crop_bytes: bytes
    crop_mime: str
    crop_width: int
    crop_height: int
    transcriptions: list[dict[str, Any]] = field(default_factory=list)


def _select_prompt_for_model(spec: Any, block_type: str) -> str:
    """Pick a supported prompt/mode for `spec` without sending unsupported free-form instructions."""
    modes = [str(m) for m in (getattr(spec, "modes", None) or [])]
    if block_type in ("table", "table_cell"):
        for m in modes:
            if "table" in m.lower():
                return m
    if block_type == "formula":
        for m in modes:
            if "formula" in m.lower():
                return m
    return spec.resolved_default_prompt()


def _merge_boxes(boxes: list[tuple[float, float, float, float]], max_regions: int = 3) -> list[tuple[float, float, float, float]]:
    """Cluster overlapping vertical bands into at most `max_regions` focused crops per page.

    Caps merged band height to `0.50` so targeted regional re-OCR stays genuinely regional instead
    of re-transcribing the entire page a third time.
    """
    if not boxes:
        return []
    specific = [b for b in boxes if (b[3] - b[1]) < 0.85]
    work = sorted(specific or boxes, key=lambda b: (b[1], b[0]))
    merged: list[list[float]] = []
    for x0, y0, x1, y1 in work:
        if merged and y0 <= merged[-1][3] + 0.03 and (max(merged[-1][3], y1) - min(merged[-1][1], y0)) <= 0.50:
            merged[-1][0] = min(merged[-1][0], x0)
            merged[-1][1] = min(merged[-1][1], y0)
            merged[-1][2] = max(merged[-1][2], x1)
            merged[-1][3] = max(merged[-1][3], y1)
        else:
            merged.append([x0, y0, x1, y1])
    return [(b[0], b[1], b[2], b[3]) for b in merged[:max_regions]]


async def run_targeted_reocr(
    *,
    pool: Any,
    model_ids: list[str],
    assets_by_page: dict[int, PageAsset],
    discrepancies: list[Discrepancy],
    pdf_path: str | None,
    work_dir: str,
    verification_dpi: int = 350,
    maximum_dpi: int = 450,
    crop_padding_pct: float = 20.0,
    max_attempts: int = 2,
    request_timeout_s: float = 600.0,
    strip_fence_fn: Callable[[str], str],
) -> tuple[list[ReocrRegion], float, int, int]:
    """Render and re-OCR disputed high-resolution regions.

    Returns `(regions, reocr_ms, extra_prompt_tokens, extra_completion_tokens)`.
    """
    t0 = time.perf_counter()
    flagged = [d for d in discrepancies if d.needs_reocr]
    if not flagged:
        return [], 0.0, 0, 0

    # Group flagged discrepancies per page into <= 3 merged crops per page
    by_page: dict[int, list[Discrepancy]] = {}
    for d in flagged:
        by_page.setdefault(d.page_index, []).append(d)

    regions: list[ReocrRegion] = []
    reg_num = 0
    for p_idx, p_discs in sorted(by_page.items()):
        asset = assets_by_page.get(p_idx)
        if asset is None or asset.is_blank:
            continue
        raw_boxes: list[tuple[float, float, float, float]] = []
        for d in p_discs:
            nb = d.location.get("norm_box")
            if isinstance(nb, (list, tuple)) and len(nb) == 4:
                raw_boxes.append((float(nb[0]), float(nb[1]), float(nb[2]), float(nb[3])))
            else:
                raw_boxes.append((0.0, 0.0, 1.0, 1.0))
        merged = _merge_boxes(raw_boxes, max_regions=3)
        for box in merged:
            reg_num += 1
            # Associate discrepancies whose box overlaps this merged crop
            matched = []
            btype = "paragraph"
            for d in p_discs:
                nb = d.location.get("norm_box") or [0.0, 0.0, 1.0, 1.0]
                if nb[3] >= box[1] - 0.05 and nb[1] <= box[3] + 0.05:
                    matched.append(d.id)
                    bt = str(d.location.get("block_type") or "paragraph")
                    if bt in ("table", "table_cell", "checkbox", "handwriting"):
                        btype = bt
            crop_b, cw, ch, cmime, pbbox = await asyncio.to_thread(
                render_highres_crop_sync,
                pdf_path=pdf_path,
                ref_bytes=asset.ref_bytes,
                page_index=p_idx,
                norm_box=box,
                dpi=verification_dpi,
                padding_pct=crop_padding_pct,
                work_dir=work_dir,
                crop_tag=f"r{reg_num}",
                pdf_width_pts=asset.pdf_width_pts,
                pdf_height_pts=asset.pdf_height_pts,
            )
            regions.append(ReocrRegion(
                region_id=f"reocr-{reg_num:03d}",
                page_index=p_idx,
                block_type=btype,
                norm_box=box,
                dpi=verification_dpi,
                pixel_bbox=pbbox,
                discrepancy_ids=matched or [p_discs[0].id],
                crop_bytes=crop_b,
                crop_mime=cmime,
                crop_width=cw,
                crop_height=ch,
            ))

    if not regions:
        return [], (time.perf_counter() - t0) * 1e3, 0, 0

    # Prefer currently-loaded requested OCR models first to avoid needless eviction/reload swaps.
    # If requested models can co-reside in memory, run up to 2 models on the crops; if models are
    # memory-scheduled in single-model waves, keep using the already-warm model(s) (0 extra swaps!)
    # while passing all high-resolution crop PNGs directly to vision-capable TandemLLM.
    snap = pool.status_snapshot()
    loaded = {mid for mid, info in (snap.get("models") or {}).items() if info.get("loaded")}
    reocr_models = sorted(model_ids, key=lambda m: (0 if m in loaded else 1, model_ids.index(m)))
    waves, _ = plan_execution_waves(pool, reocr_models[:2])
    if len(waves) == 1:
        chosen = reocr_models[:2]
    else:
        warm = [m for m in reocr_models if m in loaded]
        chosen = warm[:1] if warm else reocr_models[:1]

    extra_pt = 0
    extra_ct = 0
    disc_by_id = {d.id: d for d in discrepancies}

    for mid in chosen:
        spec = pool.specs[mid]
        w = None
        try:
            w, _ = await pool.acquire(mid)
            sem = asyncio.Semaphore(max(1, min(4, int(spec.parallel))))
            strip_fn = strip_fence_fn if spec.strip_markdown_fence else None

            async def _crop_call(reg: ReocrRegion) -> None:
                nonlocal extra_pt, extra_ct
                prompt_text = _select_prompt_for_model(spec, reg.block_type)
                send_b, _, _, send_mime = await asyncio.to_thread(
                    resize_for_model, reg.crop_bytes, spec.max_edge or 1600, jpeg_quality=94
                )
                async with sem:
                    md, pt, ct, p_ms = await call_worker_image_ocr(
                        base_url=w.base_url,
                        model_id=spec.id,
                        img_bytes=send_b,
                        img_mime=send_mime,
                        prompt_text=prompt_text,
                        max_tokens=min(2048, spec.default_max_tokens),
                        temperature=0.0,
                        strip_fence_fn=strip_fn,
                        timeout_s=request_timeout_s,
                    )
                extra_pt += pt
                extra_ct += ct
                entry = {
                    "region_id": reg.region_id,
                    "model": mid,
                    "dpi": reg.dpi,
                    "bbox": reg.pixel_bbox,
                    "text": md.strip(),
                    "elapsed_ms": round(p_ms, 1),
                }
                reg.transcriptions.append(entry)
                for did in reg.discrepancy_ids:
                    d_obj = disc_by_id.get(did)
                    if d_obj is not None:
                        d_obj.reocr_results.append(entry)

            await asyncio.gather(*[_crop_call(reg) for reg in regions])
        except asyncio.CancelledError:
            raise
        except Exception:
            # Re-OCR failure is non-fatal; TandemLLM still receives full-page transcripts + crop images
            pass
        finally:
            if w is not None:
                await pool.release(w)

    # Optional attempt 2 at maximum_dpi (450 DPI) ONLY if crops from 2 models still disagree on critical items.
    # Reuse the last-run (currently warm!) model `chosen[-1]` to avoid an unnecessary eviction/reload swap.
    if max_attempts >= 2 and maximum_dpi > verification_dpi and len(chosen) >= 1:
        still_disputed = [
            reg for reg in regions
            if len(reg.transcriptions) >= 2
            and reg.transcriptions[0]["text"] != reg.transcriptions[1]["text"]
            and any(disc_by_id[did].severity == "critical" for did in reg.discrepancy_ids if did in disc_by_id)
        ][:2]
        if still_disputed:
            mid_hi = chosen[-1]
            spec_hi = pool.specs[mid_hi]
            w_hi = None
            try:
                w_hi, _ = await pool.acquire(mid_hi)
                strip_fn = strip_fence_fn if spec_hi.strip_markdown_fence else None
                for reg in still_disputed:
                    asset = assets_by_page[reg.page_index]
                    hi_b, hw, hh, hmime, hbbox = await asyncio.to_thread(
                        render_highres_crop_sync,
                        pdf_path=pdf_path,
                        ref_bytes=asset.ref_bytes,
                        page_index=reg.page_index,
                        norm_box=reg.norm_box,
                        dpi=maximum_dpi,
                        padding_pct=crop_padding_pct,
                        work_dir=work_dir,
                        crop_tag=f"{reg.region_id}-hi",
                        pdf_width_pts=asset.pdf_width_pts,
                        pdf_height_pts=asset.pdf_height_pts,
                    )
                    reg.crop_bytes, reg.crop_width, reg.crop_height, reg.crop_mime = hi_b, hw, hh, hmime
                    reg.dpi, reg.pixel_bbox = maximum_dpi, hbbox
                    send_hi, _, _, send_hmime = await asyncio.to_thread(
                        resize_for_model, hi_b, spec_hi.max_edge or 1600, jpeg_quality=94
                    )
                    md, pt, ct, p_ms = await call_worker_image_ocr(
                        base_url=w_hi.base_url,
                        model_id=spec_hi.id,
                        img_bytes=send_hi,
                        img_mime=send_hmime,
                        prompt_text=_select_prompt_for_model(spec_hi, reg.block_type),
                        max_tokens=min(2048, spec_hi.default_max_tokens),
                        temperature=0.0,
                        strip_fence_fn=strip_fn,
                        timeout_s=request_timeout_s,
                    )
                    extra_pt += pt
                    extra_ct += ct
                    entry = {
                        "region_id": reg.region_id,
                        "model": mid_hi,
                        "dpi": maximum_dpi,
                        "bbox": hbbox,
                        "text": md.strip(),
                        "elapsed_ms": round(p_ms, 1),
                    }
                    reg.transcriptions.append(entry)
                    for did in reg.discrepancy_ids:
                        if did in disc_by_id:
                            disc_by_id[did].reocr_results.append(entry)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            finally:
                if w_hi is not None:
                    await pool.release(w_hi)

    return regions, (time.perf_counter() - t0) * 1e3, extra_pt, extra_ct
