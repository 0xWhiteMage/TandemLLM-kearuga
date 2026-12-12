"""Resource-aware multi-model OCR execution scheduler.

Computes an honest wave plan from live `WorkerPool` state (`max_loaded`, `MemAvailable`,
`mem_floor_gb`, per-model `need_gb`) so models run truly in parallel whenever hardware headroom
permits and automatically schedule into memory-safe waves when multiple large 4B models cannot
co-reside beside the primary chat engine. Never misrepresents queued execution as parallel.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from server.ocr_compose.pdf_utils import PageAsset, resize_for_model
from server.ocr_compose.schemas import ComposeError


@dataclass
class ModelRunResult:
    model_id: str
    status: str = "completed"           # completed | failed
    error: str | None = None
    load_ms: float = 0.0
    queue_ms: float = 0.0
    elapsed_ms: float = 0.0
    start_ts: float = 0.0
    end_ts: float = 0.0
    requested_concurrency: int = 1
    effective_concurrency: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    page_ms: list[float] = field(default_factory=list)
    pages: dict[int, str] = field(default_factory=dict)  # page_index -> raw markdown

    def usage_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "load_ms": round(self.load_ms, 1),
            "queue_ms": round(self.queue_ms, 1),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "page_ms": [round(x, 1) for x in self.page_ms],
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "requested_concurrency": self.requested_concurrency,
            "effective_concurrency": self.effective_concurrency,
            "pages_processed": len(self.pages),
            "status": self.status,
            **({"error": self.error} if self.error else {}),
        }


def plan_execution_waves(pool: Any, model_ids: list[str]) -> tuple[list[list[str]], str]:
    """Partition requested `model_ids` into memory-safe execution waves.

    Returns `(waves, planned_mode)` where `planned_mode` is one of:
    `"single"`, `"parallel"`, `"hybrid"`, `"resource_scheduled"`.
    """
    if len(model_ids) <= 1:
        return ([list(model_ids)] if model_ids else []), "single"

    snap = pool.status_snapshot()
    avail = snap.get("mem_available_gb")
    floor = float(getattr(pool, "mem_floor_gb", 12.0))
    cap = max(1, int(getattr(pool, "max_loaded", 2)))
    loaded_now = {mid for mid, info in (snap.get("models") or {}).items() if info.get("loaded")}

    # Estimate reclaimable memory from idle currently-loaded workers outside our immediate wave
    idle_reclaimable = sum(
        float(pool.specs[mid].need_gb)
        for mid, info in (snap.get("models") or {}).items()
        if info.get("loaded") and int(info.get("inflight") or 0) == 0
    )
    total_budget = None if avail is None else max(0.0, float(avail) + idle_reclaimable - floor)

    remaining = list(model_ids)
    waves: list[list[str]] = []
    while remaining:
        wave: list[str] = []
        wave_gb = 0.0
        # Prefer models already loaded to avoid unnecessary eviction in the first wave
        ordered = sorted(remaining, key=lambda m: (0 if m in loaded_now else 1, remaining.index(m)))
        for mid in ordered:
            need = float(pool.specs[mid].need_gb)
            info = (snap.get("models") or {}).get(mid) or {}
            marginal = 0.0 if (mid in loaded_now and int(info.get("inflight") or 0) > 0) else need
            if len(wave) >= cap:
                break
            if not wave:
                wave.append(mid)
                wave_gb += marginal
            elif total_budget is None or (wave_gb + marginal) <= total_budget:
                wave.append(mid)
                wave_gb += marginal
        # Preserve caller's original order inside each wave
        wave.sort(key=lambda m: model_ids.index(m))
        waves.append(wave)
        for mid in wave:
            remaining.remove(mid)
            loaded_now.discard(mid)

    if len(waves) == 1:
        return waves, "parallel"
    if any(len(w) > 1 for w in waves):
        return waves, "hybrid"
    return waves, "resource_scheduled"


async def _probe_effective_concurrency(base_url: str, fallback: int) -> int:
    """Read the running worker's actual parallel lane count from `/health`."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as cli:
            r = await cli.get(f"{base_url}/health")
            if r.status_code == 200:
                doc = r.json()
                par = doc.get("parallel")
                if isinstance(par, dict) and isinstance(par.get("n"), int) and par["n"] > 0:
                    return par["n"]
                if isinstance(par, int) and par > 0:
                    return par
    except Exception:
        pass
    return max(1, int(fallback))


async def call_worker_image_ocr(
    *,
    base_url: str,
    model_id: str,
    img_bytes: bytes,
    img_mime: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    strip_fence_fn: Callable[[str], str] | None,
    timeout_s: float = 600.0,
) -> tuple[str, int, int, float]:
    """Send one rendered image/crop to a loaded OCR worker and return `(md, p_tok, c_tok, ms)`."""
    b64 = base64.b64encode(img_bytes).decode("ascii")
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:{img_mime};base64,{b64}"}}
    ]
    if prompt_text:
        content.append({"type": "text", "text": prompt_text})
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    md_parts: list[str] = []
    usage: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0)) as cli:
        async with cli.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as r:
            if r.status_code != 200:
                err_b = (await r.aread()).decode(errors="replace")[:240]
                raise RuntimeError(f"worker HTTP {r.status_code}: {err_b}")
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
                        piece = (choices[0].get("delta") or {}).get("content")
                        if piece:
                            md_parts.append(piece)
            else:
                data = json.loads(await r.aread())
                piece = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                md_parts.append(piece)
                if isinstance(data.get("usage"), dict):
                    usage = data["usage"]
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    md = "".join(md_parts)
    if strip_fence_fn is not None:
        md = strip_fence_fn(md)
    return md, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), elapsed_ms


async def run_independent_ocr_models(
    *,
    pool: Any,
    model_ids: list[str],
    assets: list[PageAsset],
    temperature: float,
    max_parallel_pages: int,
    request_timeout_s: float,
    allow_partial_results: bool,
    strip_fence_fn: Callable[[str], str],
    on_stage: Callable[[str], None] | None = None,
    on_model_done: Callable[[str], None] | None = None,
    on_page_done: Callable[[str, int], None] | None = None,
) -> tuple[list[ModelRunResult], str, float]:
    """Execute independent OCR extraction across all requested models respecting memory headroom.

    Returns `(results_in_requested_order, actual_execution_mode, total_queue_ms)`.
    """
    waves, planned_mode = plan_execution_waves(pool, model_ids)
    # If multi-model parallel execution was downgraded due to tight MemAvailable while a co-resident
    # peer engine (e.g. :8000) supports POST /v1/cache/release, reclaim only the idle deficit first
    # so models can co-reside in true hardware parallel without touching active peer requests.
    if (
        len(waves) > 1
        and len(model_ids) >= 2
        and getattr(pool, "peer_release_url", None)
        and hasattr(pool, "try_peer_memory_release")
    ):
        snap = pool.status_snapshot()
        avail = snap.get("mem_available_gb")
        if avail is not None:
            floor = float(getattr(pool, "mem_floor_gb", 12.0))
            cap = max(1, int(getattr(pool, "max_loaded", 2)))
            target = model_ids[: min(len(model_ids), cap)]
            models_snap = snap.get("models") or {}
            unloaded_need = sum(
                float(pool.specs[m].need_gb)
                for m in target
                if not (models_snap.get(m) or {}).get("loaded")
            )
            other_idle = sum(
                float(pool.specs[m].need_gb)
                for m, info in models_snap.items()
                if m not in target and info.get("loaded") and int(info.get("inflight") or 0) == 0
            )
            deficit = (unloaded_need + floor) - (float(avail) + other_idle)
            if deficit > 0:
                reclaimed = await pool.try_peer_memory_release(deficit, why="ocr-compose-parallel")
                if reclaimed > 0:
                    await asyncio.sleep(0.25)
                    waves, planned_mode = plan_execution_waves(pool, model_ids)
    results_by_id: dict[str, ModelRunResult] = {}
    t_schedule_start = time.perf_counter()

    async def _run_one_model(mid: str) -> ModelRunResult:
        res = ModelRunResult(model_id=mid)
        spec = pool.specs[mid]
        res.requested_concurrency = min(max(1, int(max_parallel_pages)), max(1, int(spec.parallel)))
        t_q = time.perf_counter()
        res.queue_ms = (t_q - t_schedule_start) * 1e3

        w = None
        try:
            w, load_ms = await pool.acquire(mid)
            res.load_ms = load_ms
            eff = await _probe_effective_concurrency(w.base_url, spec.parallel)
            res.effective_concurrency = min(res.requested_concurrency, eff)
            prompt_text = spec.resolved_default_prompt()
            sem = asyncio.Semaphore(max(1, res.effective_concurrency))
            strip_fn = strip_fence_fn if spec.strip_markdown_fence else None
            res.start_ts = time.perf_counter()

            async def _run_page(asset: PageAsset) -> tuple[int, str, int, int, float]:
                if asset.is_blank:
                    if on_page_done:
                        on_page_done(mid, asset.page_index)
                    return asset.page_index, "", 0, 0, 0.0
                img_b, _w, _h, img_mime = await asyncio.to_thread(
                    resize_for_model, asset.ref_bytes, spec.max_edge
                )
                last_exc: Exception | None = None
                for attempt in range(2):
                    try:
                        async with sem:
                            md, pt, ct, p_ms = await call_worker_image_ocr(
                                base_url=w.base_url,
                                model_id=spec.id,
                                img_bytes=img_b,
                                img_mime=img_mime,
                                prompt_text=prompt_text,
                                max_tokens=spec.default_max_tokens,
                                temperature=temperature,
                                strip_fence_fn=strip_fn,
                                timeout_s=request_timeout_s,
                            )
                        if on_page_done:
                            on_page_done(mid, asset.page_index)
                        return asset.page_index, md, pt, ct, p_ms
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        last_exc = exc
                        if attempt == 0:
                            await asyncio.sleep(0.5)
                raise RuntimeError(f"page {asset.page_index}: {last_exc}")

            page_outs = await asyncio.gather(*[_run_page(a) for a in assets])
            page_outs.sort(key=lambda x: x[0])
            res.end_ts = time.perf_counter()
            res.elapsed_ms = (res.end_ts - res.start_ts) * 1e3
            for p_idx, md, pt, ct, p_ms in page_outs:
                res.pages[p_idx] = md
                res.prompt_tokens += pt
                res.completion_tokens += ct
                res.page_ms.append(p_ms)
            res.status = "completed"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            res.status = "failed"
            res.error = str(exc)
            res.end_ts = time.perf_counter()
            if res.start_ts:
                res.elapsed_ms = (res.end_ts - res.start_ts) * 1e3
        finally:
            if w is not None:
                await pool.release(w)
            if on_model_done:
                on_model_done(mid)
        return res

    for wave_idx, wave in enumerate(waves):
        if on_stage:
            on_stage("LOADING_MODELS" if wave_idx == 0 else "EXTRACTING")
        wave_tasks = [asyncio.create_task(_run_one_model(mid)) for mid in wave]
        if on_stage and wave_idx == 0:
            on_stage("EXTRACTING")
        wave_results = await asyncio.gather(*wave_tasks)
        for r in wave_results:
            results_by_id[r.model_id] = r
            if r.status != "completed" and not allow_partial_results:
                raise ComposeError(
                    503,
                    "OCR_MODEL_FAILED",
                    f"OCR model {r.model_id!r} failed during extraction: {r.error}",
                    model=r.model_id,
                    stage="extracting",
                    retryable=True,
                )

    ordered = [results_by_id[m] for m in model_ids]
    if not any(r.status == "completed" for r in ordered):
        raise ComposeError(
            503,
            "ALL_OCR_MODELS_FAILED",
            "All requested OCR models failed during extraction.",
            stage="extracting",
            retryable=True,
        )

    # Verify whether models actually overlapped in wall-clock execution (Section 6.4)
    ok_runs = [r for r in ordered if r.status == "completed" and r.start_ts > 0 and r.end_ts > 0]
    actual_mode = planned_mode
    if len(ok_runs) >= 2:
        overlapped = False
        for i in range(len(ok_runs)):
            for j in range(i + 1, len(ok_runs)):
                if min(ok_runs[i].end_ts, ok_runs[j].end_ts) > max(ok_runs[i].start_ts, ok_runs[j].start_ts):
                    overlapped = True
                    break
        if len(waves) == 1 and not overlapped:
            actual_mode = "sequential_observed"
        elif overlapped and len(waves) == 1:
            actual_mode = "parallel"

    total_queue_ms = sum(r.queue_ms for r in ordered)
    return ordered, actual_mode, total_queue_ms
