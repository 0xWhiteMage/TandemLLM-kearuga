# On-Demand OCR REST Gateway

TandemEngine includes an on-demand OCR REST gateway (`server/ocr_gateway.py`) that serves specialized vision-language OCR models beside the primary chat engine (`:8000`) without stopping, restarting, or crowding the primary model.

## Architecture & Lifecycle

- **Co-resident `QSE_PEER` workers:** Each OCR model runs as an isolated loopback `server/app.py` worker with `QSE_PEER=ocr-<id>` in its environment (`OPS-197`), so the primary engine's `ops/start.sh`, `ops/stop.sh`, and `ops/watchdog.sh` never interfere with OCR workers.
- **Lazy load on first call:** No OCR model consumes GPU memory at gateway startup. The first REST request targeting a model spawns its worker (with single-flight deduplication across concurrent requests) and waits for `/health`.
- **LRU pool cap (`max_loaded`, default `2`):** At most `max_loaded` OCR workers stay loaded simultaneously (configurable to `2`, `3`, etc. via `OCR_MAX_LOADED` or `--max-loaded`). Loading another model cleanly evicts the least-recently-used idle worker.
- **Memory headroom guard (`mem_floor_gb`, default `12.0` GiB):** Before spawning any worker, host `MemAvailable` is checked against `need_gb + mem_floor_gb`. Idle LRU workers are evicted if needed; if active workers cannot free enough headroom, the gateway returns HTTP `503` (`Retry-After`) instead of risking OOM beside the primary engine.
- **Idle auto-unload (`idle_timeout_s`, default `3600` s = 60 min):** A background reaper automatically unloads any OCR worker with zero inflight requests once it has been idle for 60 minutes.
- **Stateless OCR worker tuning & client abort propagation:** Workers run with multi-turn chat carry heuristics disabled (`--resident-gb 0 --cache-budget-gb 0`, `QWEN38_SIDE_NEW_FIRST=off`, `QWEN38_SIDE_CARRY=off`, `QWEN38_SIDE_NEW_WAIT_S=0`, `QWEN38_SIDE_SLOT0_WAIT_S=0`), eliminating 20 s idle-GPU stalls between independent pages and trimming ~1 GiB of unused cache overhead per worker. `/v1/ocr` streams page responses from local workers while monitoring `request.is_disconnected()`, cancelling upstream GPU decode within ~1 s on client abort.
- **Fast PDF rendering & page-cache reclamation:** Multi-page PDFs are rendered in parallel with `pdftoppm -jpeg -scale-to <edge>` (preventing 30+ MP blowups on 72-ppi scanned PDFs), and loaded checkpoint `*.safetensors` page-cache pages are released via `posix_fadvise(POSIX_FADV_DONTNEED)` immediately after worker startup so unified-memory headroom stays high.
- **Model-agnostic catalog:** All available OCR models, paths, memory estimates, default prompts, DPI, resize caps, and aliases live in `ops/ocr-models.json`.

## Measured Throughput on DGX Spark GB10 (Co-Resident Beside 35B Chat Engine)

| Model | Resident VRAM | Cold Load | 1-Page Wall | 7-Page PDF Wall | 7-Page Agg Tok/s | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `paddleocr-vl-1.8` | 3.46 GiB | 15.2 s | 8.6 s | 20.0 s (2.85 s/p) | 397.2 | Ultra-fast plain-text OCR & specialized prompts |
| `lightonocr-3-1b` | 3.44 GiB | 15.4 s | 15.2 s | 44.5 s (6.36 s/p) | 208.3 | Fast daily-driver Markdown & tables (default) |
| `lightonocr-3-4b` | 10.62 GiB | 25.6 s | 53.3 s | 138.6 s (19.8 s/p) | 63.4 (130.1 decode) | Highest accuracy: forms, checkboxes, handwriting, dense lab tables |
| `ocria-1` | 11.81 GiB | 27.0 s | 53.8 s | 143.7 s (20.5 s/p) | 60.0 | Rich semantic HTML/Markdown formatting & margin annotations |

## Starting the Gateway

```bash
OCR_GW_PYTHON=/path/to/venv/bin/python \
OCR_MAX_LOADED=2 \
OCR_IDLE_TIMEOUT_S=3600 \
OCR_MEM_FLOOR_GB=12.0 \
bash ops/ocr-gateway.sh start
```

Manage the gateway with `ops/ocr-gateway.sh {start|stop|restart|status}`.

## REST API Reference (`http://<host>:8100`)

### 1. Mistral-Compatible OCR Endpoint — `POST /v1/ocr`

Accepts either **JSON** (`document_url` or `image_url`, base64 `data:` URL or `https://` URL) or **`multipart/form-data`** file upload (PDF, PNG, JPEG, WEBP, BMP, GIF). Multi-page PDFs are rendered with `pdftoppm` and dispatched concurrently across the worker's parallel lanes.

**Multipart PDF upload (`curl`):**
```bash
curl -X POST http://localhost:8100/v1/ocr \
  -F "model=lightonocr-3-1b" \
  -F "file=@document.pdf"
```

**JSON request (Mistral OCR schema):**
```bash
curl -X POST http://localhost:8100/v1/ocr \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lightonocr-3-1b",
    "document": {
      "type": "document_url",
      "document_url": "data:application/pdf;base64,<BASE64_PDF>"
    },
    "pages": [0, 1],
    "temperature": 0.0
  }'
```

**Response format:**
```json
{
  "model": "lightonocr-3-1b",
  "pages": [
    {
      "index": 0,
      "markdown": "...",
      "images": [],
      "dimensions": {"dpi": 200, "height": 1540, "width": 1089}
    }
  ],
  "usage_info": {
    "pages_processed": 1,
    "doc_size_bytes": 412890,
    "prompt_tokens": 609,
    "completion_tokens": 512,
    "render_ms": 182.4,
    "load_ms": 0.0,
    "page_ms": [2410.5],
    "elapsed_ms": 2610.2
  }
}
```

### 2. OpenAI-Compatible Chat Completions — `POST /v1/chat/completions`

Supports standard OpenAI multimodal requests (both JSON and SSE `stream: true`), lazily loading the requested model on demand:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8100/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="lightonocr-3-1b",
    temperature=0.0,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
)
print(resp.choices[0].message.content)
```

### 3. Discovery, Live Configuration & Lifecycle Controls

- `GET /v1/models` — OpenAI-compatible model list with `name`, `context_length`, `max_output_tokens`, `input_modalities: ["text", "image"]`, and live `tandem_ocr` loaded/idle metadata (disabled models are omitted).
- `GET /v1/ocr/status` & `GET /health` — Live pool status, `MemAvailable`, loaded PIDs/ports, idle timers, and cumulative per-model document/page/token/error counters.
- `GET /v1/ocr/config` — Live gateway policy and per-model settings snapshot.
- `PUT /v1/ocr/config` & `PATCH /v1/ocr/config` — Validate, apply live, and atomically persist gateway (`default_model`, `max_loaded`, `idle_timeout_s`, `mem_floor_gb`, `max_pages`, `max_doc_mb`, `request_timeout_s`, `allow_private_urls`) and per-model (`enabled`, `dpi`, `max_edge`, `parallel`, `max_len`, `default_max_tokens`, `drafter`, `reasoning_effort`, `strip_markdown_fence`, `mem_ceiling_gib`, `mem_peak_gib`, `default_prompt`) overrides to `--override-config` (default `~/.tandem-ocr/config-override.json`). Lowering `max_loaded` or disabling a loaded model immediately evicts excess idle workers.
- `POST /v1/ocr/load` — Explicitly pre-warm a model: `{"model": "lightonocr-3-1b"}`.
- `POST /v1/ocr/unload` — Explicitly unload one idle model (`{"model": "lightonocr-3-1b"}`) or all idle models (`{"all": true}`).

### 4. Multi-Model OCR & Document Intelligence — `POST /v1/ocr/compose`

Processes PDFs or images through **1–3 independently selected OCR models** and reconciles them with the local `TandemLLM` model (`X-Tandem: raw`, structured JSON mode, `max_reasoning_tokens` answer-reserve protection) to produce archival Markdown with valid YAML frontmatter, a structured summary, and verbatim 1-based page transcriptions (`## Volltext` / `## Full Text`).

- **Composer input modes (`composer_input`):**
  - `text_only` *(default in pipeline v1.1.0)* — Sends **only** the independent OCR text outputs (plus native PDF text if present) to `TandemLLM` with `reasoning_effort=high`, `verify=false`, `targeted_reocr=false`, and `0` images attached. Documents up to 4 pages (≤ 22k chars) reconcile metadata, summary, and full transcription in **1 single LLM call**, eliminating doubled visual passes; longer documents automatically use 4-lane parallel text-only per-page reconciliation followed by document metadata/summary synthesis.
  - `with_images` *(opt-in visual audit)* — Enables deterministic discrepancy detection, 350–450 DPI regional crop re-OCR (`verify=true`, `targeted_reocr=true`), and attaches page/crop images to `TandemLLM` (`reasoning_effort=xhigh`) when the composer supports vision.
  - `auto` — Uses `with_images` when `verify=true` or `targeted_reocr=true` and the composer supports vision, otherwise `text_only`.
  - Every response explicitly reports `composer_input`, `composer_input_requested`, `quality.vision_verified`, `quality.composer_images_sent`, `usage_info.composer_images_sent`, and `usage_info.composer_passes` so clients can verify exactly whether images were transmitted.
- **Endpoints:**
  - `POST /v1/ocr/compose` — Sync or async (`?async=true` -> `202`) composition accepting both `multipart/form-data` uploads and Mistral-compatible JSON (`document.document_url` / `document.image_url`).
  - `GET /v1/ocr/compose/{job_id}` — Async stage & progress polling (`VALIDATING` -> `PREPARING` -> `LOADING_MODELS` -> `EXTRACTING` -> `ALIGNING` -> `VERIFYING` -> `RECOGNIZING_REGIONS` -> `RECONCILING` -> `COMPOSING` -> `VALIDATING_OUTPUT` -> `COMPLETED` / `COMPLETED_WITH_WARNINGS` / `FAILED` / `CANCELLED`).
  - `GET /v1/ocr/compose/{job_id}/result` — Retrieve completed composition result (`200`), in-progress status (`202`), or structured error.
  - `DELETE /v1/ocr/compose/{job_id}` — Cancel an active job or remove a finished job record and clean up temporary work directories.
  - `GET /v1/ocr/profiles` — Discover configured composition profiles (including `familienablage`), composer capabilities, defaults, limits, and pipeline/prompt/schema versions.
- **Resource-aware scheduling & automatic peer cache release:** Models execute in true hardware parallel (`execution_mode: "parallel"`) whenever their combined memory footprint fits within `MemAvailable - mem_floor_gb` and `max_loaded`. When `MemAvailable` is tight because a co-resident loopback TandemEngine instance (e.g. `:8000`) holds idle resident caches or idle KV-pool carry, the gateway automatically calls `POST /v1/cache/release` (configurable via `--peer-release-url` / `OCR_PEER_RELEASE_URL`, auto-derived from loopback `--composer-url`) to reclaim only idle peer caches without disturbing active requests or restarting the primary chat engine. If headroom still cannot fit all requested models concurrently, the scheduler falls back honestly to memory-safe waves (`execution_mode: "resource_scheduled"`).
- **Existing Markdown merge:** Passing `existing_markdown` with `merge_strategy` (`preserve_user_content` default, `replace_generated_sections`, or `generate_new`) preserves custom YAML fields, user-written sections, and wikilinks while refreshing generated summary and transcription sections without duplication.
- **Privacy & operational logging:** All inference stays strictly local; temporary directories use `0700` permissions and are deleted in `finally` (plus orphaned workdir cleanup at startup/shutdown); operational logs contain only opaque job IDs, stages, model IDs, and timings (never filenames or document contents).

**Multipart upload (`curl` — default text-only single-pass):**
```bash
curl -X POST https://<host>/v1/ocr/compose \
  -H "Authorization: Bearer <TOKEN>" \
  -F "file=@document.pdf" \
  -F "models=lightonocr-3-4b,ocria-1" \
  -F "composer_model=TandemLLM" \
  -F "composer_input=text_only" \
  -F "reasoning_effort=high" \
  -F "temperature=0.0" \
  -F "profile=familienablage"
```

**Measured 12-Page Benchmark on DGX Spark GB10 (Co-Resident Beside 35B Chat Engine):**

| Configuration (Same 12-Page Suite) | Mode | Load | OCR Wall | OCR s/page | Total Wall | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1. `lightonocr-3-4b` alone (cold / warm) | `single` | 22.4 s / 0 s | 259.8 s / 231.5 s | 21.65 / 19.29 | 259.8 s / 231.5 s | Baseline 4B single-model |
| 2. `ocria-1` alone (cold / warm) | `single` | 24.4 s / 0 s | 265.9 s / 236.6 s | 22.16 / 19.71 | 265.9 s / 236.6 s | Baseline OCRia-1 single-model |
| 3. `4B` then `ocria-1` sequential (cold) | `sequential` | 46.8 s | 526.7 s | 43.89 | 526.7 s | Two full single-model passes |
| 4a. `lightonocr-3-1b` + `paddleocr-vl-1.8` (2p cold check) | `parallel` | 34.6 s (overlap) | 36.0 s | 17.98 | 73.4 s | True simultaneous execution (1.84x overlap) |
| 4b. `4B` + `ocria-1` multi-model waves (`verify=false`) | `resource_scheduled` | 121.3 s | 609.7 s | 50.80 | 842.1 s | Memory-safe waves beside 35B engine |
| 5. `4B` + `ocria-1` + `TandemLLM` (`high`, no re-OCR) | `resource_scheduled` | 101.2 s | 590.7 s | 49.22 | 2,488.2 s | Vision page reconciliation + summary (no crops) |
| 6. `4B` + `ocria-1` + Re-OCR + `TandemLLM` (`xhigh`) | `resource_scheduled` | 167.8 s | 655.0 s | 54.58 | 3,291.9 s | Max-quality archival mode + 350 DPI crops |

### 5. TandemApp Unified `/v1` Integration

Register the gateway as a loopback backend in TandemApp (`TANDEM_BACKENDS=engine,ocr`, `TANDEM_BACKEND_OCR_KIND=generic`, `TANDEM_BACKEND_OCR_URL=http://127.0.0.1:8100/v1`) to expose all OCR routes through the single authenticated TandemApp `/v1` endpoint:

- **Single endpoint:** Clients call `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/ocr`, `POST /v1/ocr/compose`, `GET/DELETE /v1/ocr/compose/{job_id}`, `GET /v1/ocr/compose/{job_id}/result`, `GET /v1/ocr/profiles`, `GET /v1/ocr/status`, `POST /v1/ocr/load`, `POST /v1/ocr/unload`, `GET /v1/ocr/metrics`, and `GET|PUT /v1/ocr/config` with standard TandemApp Bearer API tokens or user sessions.
- **Metrics & ledger:** TandemApp records every `/v1/ocr`, `/v1/ocr/compose` (deduplicated once per async job ID), and OCR-routed `/v1/chat/completions` vision request in `ledger.sqlite3` (`requests` + `ocr_events`) and Prometheus (`qse_ocr_requests_total`, `qse_ocr_documents_total`, `qse_ocr_pages_total`, `qse_ocr_tokens_total`, `qse_ocr_bytes_total`, `qse_ocr_cold_loads_total`, `qse_ocr_duration_seconds`, `qse_ocr_page_seconds`).
- **Dashboard UI (`Fleet -> OCR`):** Provides per-token, per-model, and recent-document analytics, live worker pool load/unload controls, persistent gateway and per-model configuration editors, a quick document tester, and the **Multi-Model OCR** workspace (`#/ocr?tab=compose`) with presets, 1–3 ordered OCR model selectors, live async stage progress, synchronized PDF/Markdown split preview, raw Markdown editing, YAML/summary inspector, side-by-side source OCR comparison with per-page reprocessing, discrepancy manual override, and `.md`/`.json` downloads.
