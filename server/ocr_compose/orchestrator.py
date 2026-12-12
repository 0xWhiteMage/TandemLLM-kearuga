"""End-to-end Multi-Model OCR & Document Intelligence orchestrator and async job manager.

Coordinates all pipeline stages (VALIDATING -> PREPARING -> LOADING_MODELS -> EXTRACTING ->
ALIGNING -> VERIFYING -> RECOGNIZING_REGIONS -> RECONCILING -> COMPOSING -> VALIDATING_OUTPUT
-> COMPLETED / COMPLETED_WITH_WARNINGS / FAILED / CANCELLED) with strict privacy isolation
(private 0700 temp directories wiped on completion/cancellation, opaque IDs in operational logs).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from server.ocr_compose import VERSIONS
from server.ocr_compose.discrepancy import detect_page_discrepancies
from server.ocr_compose.markdown_builder import (
    assemble_markdown,
    build_frontmatter_dict,
    serialize_frontmatter_json_safe,
)
from server.ocr_compose.normalization import normalize_page
from server.ocr_compose.pdf_utils import detect_document_type, prepare_document_pages
from server.ocr_compose.reconciliation import (
    ReconciledPage,
    analyze_cross_page_continuity,
    compose_document_metadata_and_summary,
    compose_single_pass_text_only,
    discover_composer_capabilities,
    reconcile_page_with_composer,
    repair_pages_with_composer,
)
from server.ocr_compose.reocr import ReocrRegion, run_targeted_reocr
from server.ocr_compose.scheduler import run_independent_ocr_models
from server.ocr_compose.schemas import (
    COMPOSER_INPUT_MODES,
    EFFORT_LEVELS,
    MERGE_STRATEGIES,
    ComposeError,
    ComposeRequest,
    Discrepancy,
    NormalizedPage,
    load_profile,
    output_filename_for,
)
from server.ocr_compose.validation import validate_composed_output


def cleanup_orphaned_workdirs() -> int:
    """Remove any orphaned `ocr-compose-*` / `ocr-pdfinfo-*` temp dirs owned by this user."""
    tmp_root = tempfile.gettempdir()
    uid = os.getuid() if hasattr(os, "getuid") else None
    removed = 0
    try:
        entries = os.listdir(tmp_root)
    except OSError:
        return 0
    for name in entries:
        if not (name.startswith("ocr-compose-") or name.startswith("ocr-pdfinfo-")):
            continue
        full = os.path.join(tmp_root, name)
        try:
            st = os.lstat(full)
            if uid is not None and st.st_uid != uid:
                continue
            if os.path.isdir(full) and not os.path.islink(full):
                shutil.rmtree(full, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


@dataclass
class ComposeSettings:
    composer_url: str = "http://127.0.0.1:8000/v1"
    composer_model: str = "TandemLLM"
    max_ocr_models: int = 3
    max_parallel_documents: int = 2
    max_parallel_pages_per_model: int = 4
    max_reocr_attempts: int = 2
    default_dpi: int = 200
    verification_dpi: int = 350
    maximum_dpi: int = 450
    crop_padding_percent: float = 20.0
    job_retention_s: float = 1800.0
    max_queued_jobs: int = 16


@dataclass
class JobProgress:
    pages_total: int = 0
    pages_extracted: int = 0
    pages_verified: int = 0
    pages_composed: int = 0
    models_total: int = 0
    models_completed: int = 0
    discrepancies_detected: int = 0
    discrepancies_resolved: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "pages_total": self.pages_total,
            "pages_extracted": self.pages_extracted,
            "pages_verified": self.pages_verified,
            "pages_composed": self.pages_composed,
            "models_total": self.models_total,
            "models_completed": self.models_completed,
            "discrepancies_detected": self.discrepancies_detected,
            "discrepancies_resolved": self.discrepancies_resolved,
        }


@dataclass
class ComposeJob:
    id: str
    status: str = "queued"              # lowercase stage name for API clarity
    stage: str = "VALIDATING"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    progress: JobProgress = field(default_factory=JobProgress)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    error_status: int = 500
    task: asyncio.Task | None = None

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        self.status = stage.lower()
        self.updated_at = time.time()

    def status_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress.to_dict(),
            "status_url": f"/v1/ocr/compose/{self.id}",
            "result_url": f"/v1/ocr/compose/{self.id}/result",
            "elapsed_ms": round((time.time() - self.created_at) * 1e3, 1),
        }
        if self.error is not None:
            out["error"] = self.error
        return out


def validate_compose_request(
    req: ComposeRequest,
    pool: Any,
    settings: ComposeSettings,
    max_doc_bytes: int,
) -> tuple[list[str], dict[str, Any]]:
    """Validate models, options, sizes, and profile before touching GPU or disk."""
    if len(req.raw_bytes) > max_doc_bytes:
        raise ComposeError(
            413,
            "DOCUMENT_TOO_LARGE",
            f"Document exceeds {max_doc_bytes // (1 << 20)} MiB size limit.",
            stage="validating",
        )
    profile_cfg = load_profile(req.profile)

    if req.merge_strategy not in MERGE_STRATEGIES:
        raise ComposeError(
            400,
            "INVALID_MERGE_STRATEGY",
            f"Invalid merge_strategy {req.merge_strategy!r}; expected one of {', '.join(MERGE_STRATEGIES)}.",
            stage="validating",
        )
    if req.reasoning_effort and req.reasoning_effort.lower() not in EFFORT_LEVELS:
        raise ComposeError(
            400,
            "INVALID_REASONING_EFFORT",
            f"Invalid reasoning_effort {req.reasoning_effort!r}; expected one of {', '.join(EFFORT_LEVELS)}.",
            stage="validating",
        )
    if (req.composer_input or "text_only").lower() not in COMPOSER_INPUT_MODES:
        raise ComposeError(
            400,
            "INVALID_COMPOSER_INPUT",
            f"Invalid composer_input {req.composer_input!r}; expected one of {', '.join(COMPOSER_INPUT_MODES)}.",
            stage="validating",
        )
    if not (0.0 <= req.temperature <= 2.0):
        raise ComposeError(400, "INVALID_TEMPERATURE", "temperature must be between 0.0 and 2.0.", stage="validating")

    # Resolve & validate selected OCR models (1..max_ocr_models, no duplicates, preserve order)
    if req.models is None:
        raw_models = list(profile_cfg.get("default_ocr_models") or [pool.default_model])
    else:
        raw_models = list(req.models)
    if len(raw_models) < 1:
        raise ComposeError(422, "NO_OCR_MODELS", "Select at least one OCR model.", stage="validating")
    if len(raw_models) > settings.max_ocr_models:
        raise ComposeError(
            422,
            "TOO_MANY_OCR_MODELS",
            f"Requested {len(raw_models)} OCR models; maximum allowed is {settings.max_ocr_models}.",
            stage="validating",
        )

    resolved: list[str] = []
    seen: set[str] = set()
    available = sorted(mid for mid, sp in pool.specs.items() if sp.enabled)
    for m_raw in raw_models:
        key = str(m_raw or "").strip().lower()
        mid = pool.aliases.get(key)
        if not mid or mid not in pool.specs:
            raise ComposeError(
                422,
                "UNKNOWN_OCR_MODEL",
                f"Unknown OCR model {m_raw!r}; available: {', '.join(available)}.",
                model=str(m_raw),
                stage="validating",
            )
        if not pool.specs[mid].enabled:
            raise ComposeError(
                422,
                "MODEL_DISABLED",
                f"OCR model {mid!r} is disabled; available: {', '.join(available)}.",
                model=mid,
                stage="validating",
            )
        if mid in seen:
            raise ComposeError(
                400,
                "DUPLICATE_OCR_MODEL",
                f"Duplicate OCR model {mid!r} in models list.",
                model=mid,
                stage="validating",
            )
        seen.add(mid)
        resolved.append(mid)

    return resolved, profile_cfg


async def execute_compose_pipeline(
    *,
    job: ComposeJob,
    req: ComposeRequest,
    pool: Any,
    settings: ComposeSettings,
    max_doc_bytes: int,
    max_pages: int,
    request_timeout_s: float,
    strip_fence_fn: Callable[[str], str],
) -> dict[str, Any]:
    """Run the full multi-model OCR & TandemLLM composition pipeline."""
    t_total = time.perf_counter()
    job.set_stage("VALIDATING")

    t_val = time.perf_counter()
    model_ids, profile_cfg = validate_compose_request(req, pool, settings, max_doc_bytes)
    is_pdf, norm_mime = detect_document_type(req.raw_bytes, req.mime_type, req.filename)
    validate_in_ms = (time.perf_counter() - t_val) * 1e3

    job.progress.models_total = len(model_ids)
    print(
        f"[ocr-compose] id={job.id} start models={model_ids} composer={req.composer_model} "
        f"composer_input={req.composer_input} effort={req.reasoning_effort} "
        f"verify={req.options.verify} reocr={req.options.targeted_reocr} bytes={len(req.raw_bytes)}",
        flush=True,
    )

    work_dir = tempfile.mkdtemp(prefix=f"{job.id}-")
    os.chmod(work_dir, 0o700)
    try:
        # Stage 1: Prepare document (validate PDF, extract native text, render reference pages once)
        job.set_stage("PREPARING")
        t_prep = time.perf_counter()
        ref_dpi = int(req.dpi or settings.default_dpi)
        total_pages, assets, pdf_path = await prepare_document_pages(
            req.raw_bytes,
            is_pdf=is_pdf,
            mime_type=norm_mime,
            pages_param=req.pages,
            max_pages=max_pages,
            ref_dpi=ref_dpi,
            work_dir=work_dir,
        )
        render_ms = (time.perf_counter() - t_prep) * 1e3
        print(f"[ocr-compose] id={job.id} prepared pages={len(assets)}/{total_pages} render_ms={render_ms:.0f}", flush=True)
        job.progress.pages_total = len(assets)
        assets_by_page = {a.page_index: a for a in assets}
        processed_indices = [a.page_index for a in assets]
        partial_doc = len(processed_indices) < total_pages

        # Stage 2 & 3: Resource-aware independent OCR extraction
        extracted_pages_seen: set[int] = set()

        def _on_model_done(_mid: str) -> None:
            job.progress.models_completed += 1

        def _on_page_done(_mid: str, p_idx: int) -> None:
            extracted_pages_seen.add(p_idx)
            job.progress.pages_extracted = len(extracted_pages_seen)

        t_ocr = time.perf_counter()
        model_runs, exec_mode, queue_ms = await run_independent_ocr_models(
            pool=pool,
            model_ids=model_ids,
            assets=assets,
            temperature=req.temperature,
            max_parallel_pages=settings.max_parallel_pages_per_model,
            request_timeout_s=request_timeout_s,
            allow_partial_results=req.options.allow_partial_results,
            strip_fence_fn=strip_fence_fn,
            on_stage=job.set_stage,
            on_model_done=_on_model_done,
            on_page_done=_on_page_done,
        )
        ocr_ms = (time.perf_counter() - t_ocr) * 1e3
        print(f"[ocr-compose] id={job.id} extracted mode={exec_mode} ocr_ms={ocr_ms:.0f}", flush=True)

        ok_runs = [r for r in model_runs if r.status == "completed"]
        failed_runs = [r for r in model_runs if r.status != "completed"]
        warnings: list[str] = []
        review_reasons: list[str] = []

        if failed_runs:
            review_reasons.append("partial_model_failure")
            for fr in failed_runs:
                warnings.append(f"Secondary OCR model {fr.model_id!r} failed and was omitted (partial results allowed).")
        if len(ok_runs) == 1 and len(model_ids) == 1 and req.options.verify:
            review_reasons.append("single_model_only")

        # Stage 4: Normalize all independent OCR outputs
        job.set_stage("ALIGNING")
        t_cmp = time.perf_counter()
        norm_by_page: dict[int, list[NormalizedPage]] = {a.page_index: [] for a in assets}
        for run in ok_runs:
            for a in assets:
                raw_md = run.pages.get(a.page_index, "")
                norm_by_page[a.page_index].append(
                    normalize_page(
                        page_index=a.page_index,
                        model_id=run.model_id,
                        raw_markdown=raw_md,
                        width=a.ref_width,
                        height=a.ref_height,
                    )
                )

        # Stage 5: Deterministic discrepancy detection
        job.set_stage("VERIFYING")
        all_discrepancies: list[Discrepancy] = []
        disc_by_page: dict[int, list[Discrepancy]] = {}
        id_counter = [0]
        if req.options.verify:
            for a in assets:
                p_discs, p_cues = detect_page_discrepancies(
                    a.page_index,
                    norm_by_page[a.page_index],
                    native_text=a.native_text,
                    native_text_quality=a.native_text_quality,
                    detect_handwriting=req.options.detect_handwriting,
                    detect_checkboxes=req.options.detect_checkboxes,
                    id_counter=id_counter,
                )
                disc_by_page[a.page_index] = p_discs
                all_discrepancies.extend(p_discs)
                for c in p_cues:
                    if c not in review_reasons:
                        review_reasons.append(c)
        else:
            for a in assets:
                disc_by_page[a.page_index] = []

        comparison_ms = (time.perf_counter() - t_cmp) * 1e3
        job.progress.discrepancies_detected = len(all_discrepancies)

        # Stage 6: Targeted high-resolution regional re-OCR
        reocr_regions: list[ReocrRegion] = []
        reocr_ms = 0.0
        reocr_pt = 0
        reocr_ct = 0
        if req.options.verify and req.options.targeted_reocr and any(d.needs_reocr for d in all_discrepancies):
            job.set_stage("RECOGNIZING_REGIONS")
            reocr_regions, reocr_ms, reocr_pt, reocr_ct = await run_targeted_reocr(
                pool=pool,
                model_ids=[r.model_id for r in ok_runs],
                assets_by_page=assets_by_page,
                discrepancies=all_discrepancies,
                pdf_path=pdf_path,
                work_dir=work_dir,
                verification_dpi=int(req.verification_dpi or settings.verification_dpi),
                maximum_dpi=settings.maximum_dpi,
                crop_padding_pct=settings.crop_padding_percent,
                max_attempts=int(req.max_reocr_attempts or settings.max_reocr_attempts),
                request_timeout_s=request_timeout_s,
                strip_fence_fn=strip_fence_fn,
            )
            print(f"[ocr-compose] id={job.id} reocr regions={len(reocr_regions)} reocr_ms={reocr_ms:.0f}", flush=True)

        regions_by_page: dict[int, list[ReocrRegion]] = {a.page_index: [] for a in assets}
        for reg in reocr_regions:
            regions_by_page.setdefault(reg.page_index, []).append(reg)

        # Stage 7 & 8: TandemLLM composition (single-pass text_only fast path OR multi-stage)
        job.set_stage("RECONCILING")
        t_comp = time.perf_counter()
        composer_id = req.composer_model or settings.composer_model
        caps = await discover_composer_capabilities(settings.composer_url, composer_id)

        ci_req = (req.composer_input or "text_only").strip().lower()
        if ci_req == "text_only":
            use_vision = False
        elif ci_req == "with_images":
            use_vision = bool(caps.vision and caps.max_images >= 1)
        else:  # "auto"
            use_vision = bool(req.options.verify and req.options.targeted_reocr and caps.vision and caps.max_images >= 1)
        composer_input_used = "with_images" if use_vision else "text_only"

        composer_pt = 0
        composer_ct = 0
        composer_passes = 0
        total_primary_chars = sum(len(norm_by_page[a.page_index][0].clean_markdown) for a in assets)

        def _append_composer_discrepancies(items: list[dict[str, Any]]) -> None:
            for uitem in items:
                id_counter[0] += 1
                p_idx = int(uitem.get("page_index") if isinstance(uitem.get("page_index"), int) else assets[0].page_index)
                sev = str(uitem.get("severity") or "medium").lower()
                if sev not in ("critical", "high", "medium", "low"):
                    sev = "medium"
                cands = uitem.get("candidates") if isinstance(uitem.get("candidates"), list) else []
                all_discrepancies.append(Discrepancy(
                    id=f"discrepancy-{id_counter[0]:03d}",
                    page_index=p_idx,
                    type=str(uitem.get("type") or "ocr_discrepancy"),
                    severity=sev,
                    location={"block_type": "text", "source": "composer_comparison"},
                    candidates=cands,
                    reason=str(uitem.get("reason") or ""),
                    needs_reocr=False,
                    resolution={
                        "status": "unresolved",
                        "selected_value": None,
                        "method": str(uitem.get("reason") or "manual_review_required"),
                    },
                ))

        single_pass_res = None
        if not use_vision and len(assets) <= 4 and total_primary_chars <= 22000:
            single_pass_res = await compose_single_pass_text_only(
                composer_url=settings.composer_url,
                caps=caps,
                assets=assets,
                total_pages=total_pages,
                norm_by_page=norm_by_page,
                disc_by_page=disc_by_page,
                profile_cfg=profile_cfg,
                filename=req.filename,
                metadata_hints=req.metadata_hints,
                options=req.options,
                language_pref=req.language,
                reasoning_effort=req.reasoning_effort,
                temperature=req.temperature,
                timeout_s=max(request_timeout_s, 900.0),
            )

        if single_pass_res is not None:
            reconciled_pages, meta, summary_md, comp_discs, doc_reasons, sp_pt, sp_ct, _sp_ms = single_pass_res
            composer_pt += sp_pt
            composer_ct += sp_ct
            composer_passes = 1
            _append_composer_discrepancies(comp_discs)
            job.progress.pages_verified = len(reconciled_pages)
            job.progress.pages_composed = len(reconciled_pages)
            job.progress.discrepancies_detected = len(all_discrepancies)
            job.progress.discrepancies_resolved = sum(
                1 for d in all_discrepancies if d.resolution.get("status") == "resolved"
            )
            composer_ms = (time.perf_counter() - t_comp) * 1e3
        else:
            # Multi-page or vision-enabled path: parallel page reconciliation + Stage C metadata/summary
            comp_sem = asyncio.Semaphore(4 if not use_vision else 2)

            async def _reconcile_one(a: PageAsset) -> ReconciledPage:
                async with comp_sem:
                    rp = await reconcile_page_with_composer(
                        composer_url=settings.composer_url,
                        caps=caps,
                        asset=a,
                        total_pages=total_pages,
                        norm_pages=norm_by_page[a.page_index],
                        page_discrepancies=disc_by_page[a.page_index],
                        page_regions=regions_by_page[a.page_index],
                        options=req.options,
                        language_hint=req.language,
                        reasoning_effort=req.reasoning_effort,
                        temperature=req.temperature,
                        allow_vision=use_vision,
                        timeout_s=max(request_timeout_s, 900.0),
                    )
                    job.progress.pages_verified += 1
                    job.progress.discrepancies_resolved = sum(
                        1 for d in all_discrepancies if d.resolution.get("status") == "resolved"
                    )
                    return rp

            reconciled_pages = await asyncio.gather(*[_reconcile_one(a) for a in assets])
            reconciled_pages.sort(key=lambda p: p.page_index)
            for rp in reconciled_pages:
                composer_pt += rp.prompt_tokens
                composer_ct += rp.completion_tokens
                if rp.discovered_discrepancies:
                    _append_composer_discrepancies(rp.discovered_discrepancies)
                for rr in rp.review_reasons:
                    if rr not in review_reasons:
                        review_reasons.append(rr)

            job.set_stage("COMPOSING")
            cross_page = analyze_cross_page_continuity(reconciled_pages)
            meta, summary_md, doc_reasons, doc_pt, doc_ct, _doc_ms = await compose_document_metadata_and_summary(
                composer_url=settings.composer_url,
                caps=caps,
                reconciled_pages=reconciled_pages,
                cross_page=cross_page,
                profile_cfg=profile_cfg,
                filename=req.filename,
                total_pages=total_pages,
                metadata_hints=req.metadata_hints,
                language_pref=req.language,
                generate_summary=req.options.generate_summary,
                reasoning_effort=req.reasoning_effort,
                temperature=req.temperature,
                timeout_s=max(request_timeout_s, 600.0),
            )
            composer_pt += doc_pt
            composer_ct += doc_ct
            composer_passes = len(reconciled_pages) + 1
            composer_ms = (time.perf_counter() - t_comp) * 1e3
            job.progress.pages_composed = len(reconciled_pages)
            job.progress.discrepancies_detected = len(all_discrepancies)

        for rr in doc_reasons:
            if rr not in review_reasons:
                review_reasons.append(rr)

        # Finalize discrepancy stats & review_required
        resolved_n = sum(1 for d in all_discrepancies if d.resolution.get("status") == "resolved")
        unresolved_list = [d for d in all_discrepancies if d.resolution.get("status") != "resolved"]
        crit_unresolved = [d for d in unresolved_list if d.severity == "critical"]
        if crit_unresolved and "unresolved_numeric_discrepancy" not in review_reasons:
            for cd in crit_unresolved:
                if "checkbox" in cd.type and "uncertain_checkbox" not in review_reasons:
                    review_reasons.append("uncertain_checkbox")
                elif "date" in cd.type and "conflicting_document_date" not in review_reasons:
                    review_reasons.append("conflicting_document_date")
                elif "table" in cd.type and "table_structure_uncertain" not in review_reasons:
                    review_reasons.append("table_structure_uncertain")
                elif "unresolved_numeric_discrepancy" not in review_reasons:
                    review_reasons.append("unresolved_numeric_discrepancy")

        # Keep review_reasons clean & deduplicated
        review_reasons = list(dict.fromkeys(r for r in review_reasons if r))
        review_required = bool(review_reasons or crit_unresolved)

        frontmatter_raw = build_frontmatter_dict(
            meta,
            filename=req.filename,
            total_pages=total_pages,
            review_required=review_required,
            review_reasons=review_reasons,
        )

        # Assemble final Markdown deterministically (preserving verified pages verbatim!)
        final_md, merged_fm, merge_warnings = assemble_markdown(
            frontmatter=frontmatter_raw,
            summary_markdown=summary_md,
            reconciled_pages=reconciled_pages,
            profile_cfg=profile_cfg,
            generate_frontmatter=req.options.generate_frontmatter,
            generate_summary=req.options.generate_summary,
            existing_markdown=req.existing_markdown,
            merge_strategy=req.merge_strategy,
        )
        warnings.extend(merge_warnings)

        # Stage 9: Deterministic output validation
        job.set_stage("VALIDATING_OUTPUT")
        t_val_out = time.perf_counter()
        source_primary_map = {a.page_index: norm_by_page[a.page_index][0].clean_markdown for a in assets}
        vrep = validate_composed_output(
            markdown=final_md,
            frontmatter=merged_fm,
            reconciled_pages=reconciled_pages,
            requested_page_indices=processed_indices,
            discrepancies=all_discrepancies,
            generate_frontmatter=req.options.generate_frontmatter,
            generate_summary=req.options.generate_summary,
            summary_markdown=summary_md,
            source_primary_by_page=source_primary_map,
        )
        warnings.extend(vrep.warnings)
        if not vrep.ok:
            # Section 21: attempt one bounded targeted repair pass before surfacing warnings
            reconciled_pages, rep_pt, rep_ct = await repair_pages_with_composer(
                composer_url=settings.composer_url,
                caps=caps,
                reconciled_pages=reconciled_pages,
                validation_errors=vrep.errors,
                source_primary_by_page=source_primary_map,
                reasoning_effort=req.reasoning_effort,
                temperature=req.temperature,
                timeout_s=min(request_timeout_s, 300.0),
            )
            composer_pt += rep_pt
            composer_ct += rep_ct
            final_md, merged_fm, _ = assemble_markdown(
                frontmatter=merged_fm,
                summary_markdown=summary_md,
                reconciled_pages=reconciled_pages,
                profile_cfg=profile_cfg,
                generate_frontmatter=req.options.generate_frontmatter,
                generate_summary=req.options.generate_summary,
                existing_markdown=req.existing_markdown,
                merge_strategy=req.merge_strategy,
            )
            vrep = validate_composed_output(
                markdown=final_md,
                frontmatter=merged_fm,
                reconciled_pages=reconciled_pages,
                requested_page_indices=processed_indices,
                discrepancies=all_discrepancies,
                generate_frontmatter=req.options.generate_frontmatter,
                generate_summary=req.options.generate_summary,
                summary_markdown=summary_md,
                source_primary_by_page=source_primary_map,
            )
            if not vrep.ok:
                # Mark review required and surface validation issues transparently
                review_required = True
                if "insufficient_verification" not in review_reasons:
                    review_reasons.append("insufficient_verification")
                merged_fm["review_required"] = True
                merged_fm["review_reasons"] = list(review_reasons)
                final_md, merged_fm, _ = assemble_markdown(
                    frontmatter=merged_fm,
                    summary_markdown=summary_md,
                    reconciled_pages=reconciled_pages,
                    profile_cfg=profile_cfg,
                    generate_frontmatter=req.options.generate_frontmatter,
                    generate_summary=req.options.generate_summary,
                    existing_markdown=req.existing_markdown,
                    merge_strategy=req.merge_strategy,
                )
                for err_msg in vrep.errors:
                    warnings.append(f"Validation warning: {err_msg}")
        validation_ms = (time.perf_counter() - t_val_out) * 1e3

        elapsed_ms = (time.perf_counter() - t_total) * 1e3
        final_stage = "COMPLETED_WITH_WARNINGS" if (warnings or review_required) else "COMPLETED"
        job.set_stage(final_stage)
        job.finished_at = time.time()

        fm_json = serialize_frontmatter_json_safe(merged_fm)
        ocr_pt = sum(r.prompt_tokens for r in model_runs) + reocr_pt
        ocr_ct = sum(r.completion_tokens for r in model_runs) + reocr_ct
        ocr_load_ms = sum(r.load_ms for r in model_runs)

        total_images_sent = sum(rp.images_sent for rp in reconciled_pages)
        model_usage = [r.usage_dict() for r in model_runs]
        model_usage.append({
            "model": composer_id,
            "role": "composer",
            "composer_input": composer_input_used,
            "vision_used": total_images_sent > 0,
            "images_sent": total_images_sent,
            "passes": composer_passes,
            "reasoning_effort": req.reasoning_effort,
            "elapsed_ms": round(composer_ms, 1),
            "prompt_tokens": composer_pt,
            "completion_tokens": composer_ct,
            "pages_processed": len(reconciled_pages),
            "status": "completed",
        })

        response: dict[str, Any] = {
            "id": job.id,
            "object": "ocr.composition",
            "status": final_stage.lower(),
            "versions": dict(VERSIONS),
            "filename": req.filename,
            "output_filename": output_filename_for(req.filename),
            "models": model_ids,
            "composer_model": composer_id,
            "composer_input": composer_input_used,
            "composer_input_requested": ci_req,
            "reasoning_effort": req.reasoning_effort,
            "document": {
                "title": fm_json["title"],
                "date": fm_json["date"],
                "date_source": fm_json["date_source"],
                "language": fm_json["language"],
                "category": fm_json["category"],
                "subcategory": fm_json["subcategory"],
                "document_type": fm_json["document_type"],
                "issuer": fm_json["issuer"],
                "recipient": fm_json["recipient"],
                "person": fm_json["person"],
                "pages": total_pages,
                "processed_pages": processed_indices,
                "partial_document": partial_doc,
            },
            "markdown": final_md,
            "summary": summary_md,
            "frontmatter": fm_json,
            "quality": {
                "review_required": review_required,
                "review_reasons": review_reasons,
                "discrepancies_total": len(all_discrepancies),
                "discrepancies_resolved": resolved_n,
                "discrepancies_unresolved": len(unresolved_list),
                "critical_unresolved": len(crit_unresolved),
                "reocr_regions": len(reocr_regions),
                "pages_verified": len(reconciled_pages),
                "vision_verified": total_images_sent > 0,
                "composer_images_sent": total_images_sent,
            },
            "discrepancies": [d.to_dict() for d in all_discrepancies] if req.options.return_discrepancies else [],
            "warnings": warnings,
            "usage_info": {
                "pages_processed": len(reconciled_pages),
                "doc_size_bytes": len(req.raw_bytes),
                "input_type": "pdf" if is_pdf else "image",
                "mime_type": norm_mime,
                "chars_extracted": len(final_md),
                "prompt_tokens": ocr_pt + composer_pt,
                "completion_tokens": ocr_ct + composer_ct,
                "total_tokens": ocr_pt + ocr_ct + composer_pt + composer_ct,
                "ocr_prompt_tokens": ocr_pt,
                "ocr_completion_tokens": ocr_ct,
                "composer_prompt_tokens": composer_pt,
                "composer_completion_tokens": composer_ct,
                "composer_input": composer_input_used,
                "composer_images_sent": total_images_sent,
                "composer_passes": composer_passes,
                "validate_ms": round(validate_in_ms, 1),
                "load_ms": round(ocr_load_ms, 1),
                "cold_start": ocr_load_ms > 0.0,
                "render_ms": round(render_ms, 1),
                "queue_ms": round(queue_ms, 1),
                "ocr_ms": round(ocr_ms, 1),
                "comparison_ms": round(comparison_ms, 1),
                "reocr_ms": round(reocr_ms, 1),
                "composer_ms": round(composer_ms, 1),
                "validation_ms": round(validation_ms, 1),
                "elapsed_ms": round(elapsed_ms, 1),
                "pages_per_sec": round(len(reconciled_pages) / max(elapsed_ms / 1e3, 1e-6), 3),
                "execution_mode": exec_mode,
                "model_usage": model_usage,
            },
        }
        if req.options.return_page_markdown:
            response["pages"] = [
                {
                    "index": rp.page_index,
                    "page_number": rp.page_index + 1,
                    "markdown": rp.verified_markdown,
                    "language": rp.language,
                    "facts": rp.page_facts,
                    "review_reasons": rp.review_reasons,
                }
                for rp in reconciled_pages
            ]
        if req.options.return_sources:
            response["sources"] = [
                {
                    "model": r.model_id,
                    "status": r.status,
                    "pages": [
                        {"index": idx, "markdown": r.pages.get(idx, "")}
                        for idx in processed_indices
                    ],
                }
                for r in model_runs
            ]

        print(
            f"[ocr-compose] id={job.id} done status={final_stage} pages={len(reconciled_pages)} "
            f"mode={exec_mode} composer_input={composer_input_used} imgs={total_images_sent} passes={composer_passes} "
            f"disc={len(all_discrepancies)} resolved={resolved_n} "
            f"reocr={len(reocr_regions)} review={review_required} elapsed_ms={elapsed_ms:.0f}",
            flush=True,
        )
        return response
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


class ComposeJobManager:
    """Bounded async/sync job coordinator with cancellation and retention cleanup."""

    def __init__(self, settings: ComposeSettings):
        self.settings = settings
        self._jobs: dict[str, ComposeJob] = {}
        self._doc_sem = asyncio.Semaphore(max(1, int(settings.max_parallel_documents)))

    def _prune_expired(self) -> None:
        now = time.time()
        ttl = max(60.0, float(self.settings.job_retention_s))
        expired = [
            jid for jid, j in self._jobs.items()
            if j.finished_at is not None and (now - j.finished_at) > ttl
        ]
        for jid in expired:
            self._jobs.pop(jid, None)

    def _active_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j.finished_at is None)

    def create_job(self) -> ComposeJob:
        self._prune_expired()
        if self._active_count() >= self.settings.max_queued_jobs:
            raise ComposeError(
                429,
                "QUEUE_CAPACITY_EXCEEDED",
                f"Maximum concurrent/queued compose jobs ({self.settings.max_queued_jobs}) reached; retry shortly.",
                stage="validating",
                retryable=True,
            )
        jid = "ocr-compose-" + uuid.uuid4().hex[:12]
        job = ComposeJob(id=jid)
        self._jobs[jid] = job
        return job

    def get(self, job_id: str) -> ComposeJob | None:
        self._prune_expired()
        return self._jobs.get(job_id)

    async def run_sync(
        self,
        *,
        req: ComposeRequest,
        pool: Any,
        max_doc_bytes: int,
        max_pages: int,
        request_timeout_s: float,
        strip_fence_fn: Callable[[str], str],
    ) -> dict[str, Any]:
        # Validate eagerly before queuing so invalid requests fail immediately (400/413/415/422)
        validate_compose_request(req, pool, self.settings, max_doc_bytes)
        detect_document_type(req.raw_bytes, req.mime_type, req.filename)
        job = self.create_job()
        try:
            async with self._doc_sem:
                res = await execute_compose_pipeline(
                    job=job,
                    req=req,
                    pool=pool,
                    settings=self.settings,
                    max_doc_bytes=max_doc_bytes,
                    max_pages=max_pages,
                    request_timeout_s=request_timeout_s,
                    strip_fence_fn=strip_fence_fn,
                )
                job.result = res
                return res
        except asyncio.CancelledError:
            job.set_stage("CANCELLED")
            job.finished_at = time.time()
            raise
        except ComposeError as exc:
            job.set_stage("FAILED")
            job.error = exc.to_payload()["error"]
            job.error_status = exc.status_code
            job.finished_at = time.time()
            raise
        except Exception as exc:
            job.set_stage("FAILED")
            job.error = {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}", "retryable": False}
            job.error_status = 500
            job.finished_at = time.time()
            raise ComposeError(500, "INTERNAL_ERROR", f"{type(exc).__name__}: {exc}", stage=job.status) from None

    def submit_async(
        self,
        *,
        req: ComposeRequest,
        pool: Any,
        max_doc_bytes: int,
        max_pages: int,
        request_timeout_s: float,
        strip_fence_fn: Callable[[str], str],
    ) -> ComposeJob:
        # Validate eagerly before returning 202 queued
        validate_compose_request(req, pool, self.settings, max_doc_bytes)
        detect_document_type(req.raw_bytes, req.mime_type, req.filename)
        job = self.create_job()

        async def _runner() -> None:
            try:
                async with self._doc_sem:
                    res = await execute_compose_pipeline(
                        job=job,
                        req=req,
                        pool=pool,
                        settings=self.settings,
                        max_doc_bytes=max_doc_bytes,
                        max_pages=max_pages,
                        request_timeout_s=request_timeout_s,
                        strip_fence_fn=strip_fence_fn,
                    )
                    job.result = res
            except asyncio.CancelledError:
                job.set_stage("CANCELLED")
                job.finished_at = time.time()
            except ComposeError as exc:
                job.set_stage("FAILED")
                job.error = exc.to_payload()["error"]
                job.error_status = exc.status_code
                job.finished_at = time.time()
            except Exception as exc:
                job.set_stage("FAILED")
                job.error = {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}", "retryable": False}
                job.error_status = 500
                job.finished_at = time.time()

        job.task = asyncio.create_task(_runner())
        return job

    async def cancel_or_delete(self, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise ComposeError(404, "JOB_NOT_FOUND", f"Compose job {job_id!r} not found.")
        if job.task is not None and not job.task.done():
            job.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await job.task
            job.set_stage("CANCELLED")
            job.finished_at = time.time()
            return {"id": job_id, "status": "cancelled"}
        self._jobs.pop(job_id, None)
        return {"id": job_id, "status": "deleted"}
