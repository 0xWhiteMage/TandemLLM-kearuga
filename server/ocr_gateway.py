"""On-demand OCR REST gateway managing co-resident peer engine workers.

Provides industry-standard OCR and multimodal chat endpoints on one unified port while keeping
the primary chat engine untouched:

  * `POST /v1/ocr`                Mistral-compatible OCR endpoint accepting JSON (`document_url`
                                  or `image_url`, data: or https:) AND `multipart/form-data` file
                                  uploads (PDF/PNG/JPEG/WEBP/TIFF). Renders PDF pages with
                                  `pdftoppm`, fans pages across the worker's parallel lanes, and
                                  returns `{model, pages: [{index, markdown, images, dimensions}],
                                  usage_info}`.
  * `POST /v1/chat/completions`   OpenAI-compatible chat completions proxy (JSON and SSE streaming).
  * `GET  /v1/models`             OpenAI-compatible catalog with live loaded/idle status.
  * `GET  /v1/ocr/status`         Live worker pool status, memory headroom, and reaper config.
  * `GET  /health`                Gateway health summary.
  * `POST /v1/ocr/load`           Pre-warm a configured model on demand.
  * `POST /v1/ocr/unload`         Unload one idle model or all idle models (`{"all": true}`).

Lifecycle invariants:
  1. Workers spawn lazily on the first REST call naming a model, with `QSE_PEER=ocr-<id>` in
     their environment so the host's primary engine scripts (`ops/start.sh`, `ops/stop.sh`,
     `ops/watchdog.sh`) never interfere with them.
  2. At most `max_loaded` (default 2, configurable via CLI/env/catalog) workers are resident at
     once; starting another evicts the least-recently-used idle worker.
  3. Before every spawn, host `MemAvailable` is checked against `need_gb + mem_floor_gb`
     (default 12 GiB floor). Idle LRU workers are evicted until headroom suffices; if active
     workers cannot be evicted, HTTP 503 with `Retry-After` is returned instead of risking OOM.
  4. A background reaper unloads any worker idle for `idle_timeout_s` (default 3600 s = 60 min)
     with zero inflight requests.
  5. Model definitions live exclusively in the external JSON catalog (`--config`), keeping this
     shared gateway completely model-agnostic.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import contextlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image as PILImage


def read_mem_available_gb(meminfo_path: str = "/proc/meminfo") -> float | None:
    """Return host MemAvailable in GiB on Linux, or None when `/proc/meminfo` is unavailable."""
    try:
        with open(meminfo_path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def drop_model_page_cache(model_dir: str) -> None:
    """Evict OS file page-cache entries for loaded `*.safetensors` weights on unified-memory hosts."""
    fn = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fn is None or flag is None or not os.path.isdir(model_dir):
        return
    for name in os.listdir(model_dir):
        if not name.endswith(".safetensors"):
            continue
        path = os.path.join(model_dir, name)
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                fn(fd, 0, 0, flag)
            finally:
                os.close(fd)
        except OSError:
            pass


def safe_peer_name(model_id: str) -> str:
    """Map an arbitrary model id to a valid `QSE_PEER` token (`[A-Za-z0-9_-]`, <= 32 chars)."""
    clean = re.sub(r"[^A-Za-z0-9_-]+", "-", model_id).strip("-") or "worker"
    return f"ocr-{clean}"[:32]


def strip_outer_markdown_fence(text: str) -> str:
    """Unwrap a single outer ```markdown ... ``` fence if present."""
    s = text.strip()
    m = re.match(r"^```(?:markdown|md)?\s*\n(.*?)\n```\s*$", s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def _parse_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool):
        raise HTTPException(status_code=400, detail=f"{name} must be an integer")
    try:
        n = int(val)
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail=f"invalid integer for {name}: {val!r}") from None
    if lo is not None and n < lo:
        raise HTTPException(status_code=400, detail=f"{name} must be >= {lo} (got {n})")
    if hi is not None and n > hi:
        raise HTTPException(status_code=400, detail=f"{name} must be <= {hi} (got {n})")
    return n


def _parse_float(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool):
        raise HTTPException(status_code=400, detail=f"{name} must be a number")
    try:
        x = float(val)
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail=f"invalid number for {name}: {val!r}") from None
    if x != x:  # NaN
        raise HTTPException(status_code=400, detail=f"invalid number for {name}: NaN")
    if lo is not None and x < lo:
        raise HTTPException(status_code=400, detail=f"{name} must be >= {lo} (got {x})")
    if hi is not None and x > hi:
        raise HTTPException(status_code=400, detail=f"{name} must be <= {hi} (got {x})")
    return x


def parse_pages_spec(raw: Any, total_pages: int) -> list[int]:
    """Parse 0-based page selection (`[0, 2]` or `"0,2-4"`) into sorted unique valid indices."""
    if raw is None or raw == "":
        return list(range(total_pages))
    out: list[int] = []
    if isinstance(raw, list):
        for item in raw:
            idx = _parse_int(item, "pages item")
            if idx < 0 or idx >= total_pages:
                raise HTTPException(status_code=400, detail=f"page index {idx} out of range (0..{total_pages - 1})")
            if idx not in out:
                out.append(idx)
        return out
    if isinstance(raw, str):
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a_s, b_s = part.split("-", 1)
                a = _parse_int(a_s.strip(), "pages range start")
                b = _parse_int(b_s.strip(), "pages range end")
                if a > b or a < 0 or b >= total_pages:
                    raise HTTPException(status_code=400, detail=f"invalid page range {part!r} (0..{total_pages - 1})")
                for idx in range(a, b + 1):
                    if idx not in out:
                        out.append(idx)
            else:
                idx = _parse_int(part, "pages item")
                if idx < 0 or idx >= total_pages:
                    raise HTTPException(status_code=400, detail=f"page index {idx} out of range (0..{total_pages - 1})")
                if idx not in out:
                    out.append(idx)
        return out
    raise HTTPException(status_code=400, detail="pages must be a list of ints or a comma-separated string")


def resize_image_bytes(raw: bytes, max_edge: int) -> tuple[bytes, int, int, str]:
    """Decode an image, downscale preserving aspect ratio to `max_edge` if needed, return `(bytes, w, h, mime)`."""
    try:
        im = PILImage.open(io.BytesIO(raw))
        fmt = (im.format or "").upper()
        im.load()
        im = im.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"could not decode image ({type(exc).__name__})") from None
    w, h = im.size
    if max_edge > 0 and max(w, h) > max_edge:
        im.thumbnail((max_edge, max_edge), PILImage.Resampling.LANCZOS)
        w, h = im.size
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), w, h, "image/jpeg"
    if fmt == "JPEG":
        return raw, w, h, "image/jpeg"
    if fmt == "PNG":
        return raw, w, h, "image/png"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), w, h, "image/jpeg"


async def _pdf_metadata(pdf_path: str) -> tuple[int, float]:
    """Return `(num_pages, max_page_pts)` via `pdfinfo`, falling back to `(0, 842.0)`."""
    pdfinfo = shutil.which("pdfinfo")
    if not pdfinfo:
        return 0, 842.0
    proc = await asyncio.create_subprocess_exec(
        pdfinfo, pdf_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, _ = await proc.communicate()
    if proc.returncode != 0:
        return 0, 842.0
    txt = stdout.decode(errors="replace")
    pages = 0
    max_pts = 842.0
    m_p = re.search(r"^Pages:\s*(\d+)", txt, flags=re.MULTILINE)
    if m_p:
        pages = int(m_p.group(1))
    m_s = re.search(r"^Page size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts", txt, flags=re.MULTILINE)
    if m_s:
        max_pts = max(float(m_s.group(1)), float(m_s.group(2)))
    return pages, max_pts


async def render_pdf_to_images(
    pdf_bytes: bytes,
    *,
    dpi: int,
    max_edge: int,
    max_pages: int,
    pages_param: Any = None,
) -> list[tuple[int, bytes, int, int, str]]:
    """Render requested PDF pages in parallel via `pdftoppm -jpeg -scale-to <edge>`.

    Caps the rendered longest edge to avoid 30+ MP blowups on 72-ppi scanned PDFs whose page
    boxes report 1600+ pt dimensions, and renders only the requested page indices across up to
    8 worker processes.
    """
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise HTTPException(status_code=500, detail="pdftoppm is not installed on this host")
    td = tempfile.mkdtemp(prefix="ocr-gw-pdf-")
    try:
        pdf_path = os.path.join(td, "in.pdf")
        with open(pdf_path, "wb") as fh:
            fh.write(pdf_bytes)
        total_pages, max_pts = await _pdf_metadata(pdf_path)
        edge_cap = int(max_edge) if int(max_edge) > 0 else 2400
        # Target pixels for a standard page at `dpi`, bounded above by `edge_cap`
        target_edge = max(256, min(edge_cap, int(round(max_pts * float(dpi) / 72.0))))

        if total_pages > 0:
            usable = min(total_pages, int(max_pages))
            indices = parse_pages_spec(pages_param, usable)
            sem = asyncio.Semaphore(min(8, max(1, os.cpu_count() or 4)))

            async def _render_one(idx: int) -> tuple[int, bytes, int, int, str]:
                pno = idx + 1
                prefix = os.path.join(td, f"p{pno}")
                cmd = [
                    pdftoppm, "-jpeg", "-jpegopt", "quality=92",
                    "-scale-to", str(target_edge),
                    "-f", str(pno), "-l", str(pno),
                    pdf_path, prefix,
                ]
                async with sem:
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    _, stderr = await proc.communicate()
                if proc.returncode != 0:
                    msg = stderr.decode(errors="replace").strip()[:240]
                    raise HTTPException(status_code=400, detail=f"could not render PDF page {idx}: {msg or 'pdftoppm failed'}")
                hits = sorted(f for f in os.listdir(td) if f.startswith(f"p{pno}-") and f.endswith(".jpg"))
                if not hits:
                    raise HTTPException(status_code=400, detail=f"PDF page {idx} produced no image")
                raw = Path(td, hits[0]).read_bytes()
                with PILImage.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                return idx, raw, w, h, "image/jpeg"

            rendered = await asyncio.gather(*(_render_one(i) for i in indices))
            rendered.sort(key=lambda x: x[0])
            return rendered

        # Fallback when pdfinfo is absent
        out_prefix = os.path.join(td, "page")
        cmd = [
            pdftoppm, "-jpeg", "-jpegopt", "quality=92",
            "-scale-to", str(target_edge),
            "-l", str(int(max_pages)),
            pdf_path, out_prefix,
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            msg = stderr.decode(errors="replace").strip()[:240]
            raise HTTPException(status_code=400, detail=f"could not render PDF: {msg or 'pdftoppm failed'}")
        files = sorted(
            (f for f in os.listdir(td) if f.startswith("page-") and f.endswith(".jpg")),
            key=lambda n: int(n.rsplit("-", 1)[1].split(".", 1)[0]),
        )
        if not files:
            raise HTTPException(status_code=400, detail="PDF contained zero renderable pages")
        indices = parse_pages_spec(pages_param, len(files))
        out: list[tuple[int, bytes, int, int, str]] = []
        for idx in indices:
            raw = Path(td, files[idx]).read_bytes()
            with PILImage.open(io.BytesIO(raw)) as im:
                w, h = im.size
            out.append((idx, raw, w, h, "image/jpeg"))
        return out
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _decode_data_url(url: str, max_bytes: int) -> tuple[bytes, str]:
    head, sep, payload = url.partition(",")
    if not sep:
        raise HTTPException(status_code=400, detail="malformed data: URL")
    meta = head[5:].split(";")
    mime = (meta[0] if meta else "").lower().strip()
    if "base64" not in [m.lower().strip() for m in meta[1:]]:
        raise HTTPException(status_code=400, detail="data: URLs must be base64-encoded")
    if len(payload) > (max_bytes * 4) // 3 + 16:
        raise HTTPException(status_code=413, detail=f"document exceeds {max_bytes} byte limit")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="invalid base64 in data: URL") from None
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"document exceeds {max_bytes} byte limit")
    return raw, mime


async def fetch_document_bytes(url: str, max_bytes: int, allow_private: bool = False) -> tuple[bytes, str]:
    """Read a `data:` or `https://` document/image URL under byte and SSRF limits."""
    if url.startswith("data:"):
        return _decode_data_url(url, max_bytes)
    if url.startswith("https://") or (allow_private and url.startswith("http://")):
        from server import images as img_mod

        lim = img_mod.Limits(max_bytes=max_bytes, https=True, allow_private=allow_private)
        if url.startswith("https://"):
            try:
                raw = await asyncio.to_thread(img_mod.fetch_https, url, "document", lim)
            except img_mod.ImageRefusal as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            mime = "application/pdf" if raw[:5] == b"%PDF-" else "image/png"
            return raw, mime
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as cli:
            r = await cli.get(url)
            if r.status_code != 200:
                raise HTTPException(status_code=400, detail=f"could not fetch document (HTTP {r.status_code})")
            if len(r.content) > max_bytes:
                raise HTTPException(status_code=413, detail=f"document exceeds {max_bytes} byte limit")
            mime = (r.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            return r.content, mime
    raise HTTPException(status_code=400, detail="document URL must be a data: or https:// URL")


@dataclass
class ModelSpec:
    id: str
    label: str
    model_dir: str
    need_gb: float
    mem_ceiling_gib: int = 12
    mem_peak_gib: int = 16
    parallel: int = 4
    max_len: int = 16384
    default_max_tokens: int = 4096
    drafter: str = "none"
    reasoning_effort: str | None = None
    default_prompt: str = ""
    prompt_file: str | None = None
    modes: list[str] = field(default_factory=list)
    dpi: int = 200
    max_edge: int = 0
    strip_markdown_fence: bool = False
    aliases: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    def resolved_dir(self) -> str:
        return os.path.expanduser(self.model_dir)

    def resolved_default_prompt(self) -> str:
        if self.prompt_file:
            p = os.path.join(self.resolved_dir(), self.prompt_file)
            if os.path.isfile(p):
                return Path(p).read_text(encoding="utf-8").strip()
        return self.default_prompt


@dataclass
class WorkerHandle:
    spec: ModelSpec
    port: int
    proc: Any
    peer_name: str
    log_path: str
    loaded_at: float
    last_used: float
    inflight: int = 0
    requests: int = 0
    load_ms: float = 0.0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


def load_catalog(config_path: str) -> tuple[dict[str, ModelSpec], dict[str, str], str, dict[str, Any]]:
    """Read `ops/ocr-models.json` into `(specs, alias_map, default_model, defaults)`."""
    with open(config_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    defaults = dict(raw.get("defaults") or {})
    specs: dict[str, ModelSpec] = {}
    aliases: dict[str, str] = {}
    for mid, entry in (raw.get("models") or {}).items():
        spec = ModelSpec(
            id=mid,
            label=str(entry.get("label") or mid),
            model_dir=str(entry["model_dir"]),
            need_gb=float(entry.get("need_gb", 4.0)),
            mem_ceiling_gib=int(entry.get("mem_ceiling_gib", 12)),
            mem_peak_gib=int(entry.get("mem_peak_gib", 16)),
            parallel=int(entry.get("parallel", 4)),
            max_len=int(entry.get("max_len", 16384)),
            default_max_tokens=int(entry.get("default_max_tokens", 4096)),
            drafter=str(entry.get("drafter", "none")),
            reasoning_effort=entry.get("reasoning_effort"),
            default_prompt=str(entry.get("default_prompt", "")),
            prompt_file=entry.get("prompt_file"),
            modes=list(entry.get("modes") or []),
            dpi=int(entry.get("dpi", 200)),
            max_edge=int(entry.get("max_edge", 0)),
            strip_markdown_fence=bool(entry.get("strip_markdown_fence", False)),
            aliases=list(entry.get("aliases") or []),
            extra_args=list(entry.get("extra_args") or []),
            env=dict(entry.get("env") or {}),
        )
        specs[mid] = spec
        aliases[mid.lower()] = mid
        for al in spec.aliases:
            aliases[str(al).lower()] = mid
    default_model = str(raw.get("default_model") or next(iter(specs), ""))
    if default_model:
        aliases.setdefault("default", default_model)
    return specs, aliases, default_model, defaults


class WorkerPool:
    """Manages on-demand peer engine workers with LRU cap, memory headroom guard, and idle reaping."""

    def __init__(
        self,
        specs: dict[str, ModelSpec],
        aliases: dict[str, str],
        *,
        default_model: str,
        repo_dir: str,
        python_exe: str,
        log_dir: str,
        max_loaded: int = 2,
        idle_timeout_s: float = 3600.0,
        mem_floor_gb: float = 12.0,
        port_base: int = 8111,
        port_count: int = 8,
        startup_timeout_s: float = 180.0,
        spawn_fn: Callable[[ModelSpec, int, str, str], Any] | None = None,
        mem_fn: Callable[[], float | None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ):
        self.specs = specs
        self.aliases = aliases
        self.default_model = default_model
        self.repo_dir = os.path.abspath(repo_dir)
        self.python_exe = python_exe
        self.log_dir = os.path.abspath(log_dir)
        os.makedirs(self.log_dir, exist_ok=True)
        self.max_loaded = max(1, int(max_loaded))
        self.idle_timeout_s = max(1.0, float(idle_timeout_s))
        self.mem_floor_gb = max(0.0, float(mem_floor_gb))
        self.ports = [int(port_base) + i for i in range(max(1, int(port_count)))]
        self.startup_timeout_s = float(startup_timeout_s)
        self._spawn_fn = spawn_fn or self._default_spawn
        self._mem_fn = mem_fn or read_mem_available_gb
        self._clock = clock_fn or time.monotonic

        self._lock = asyncio.Lock()
        self._workers: dict[str, WorkerHandle] = {}
        self._loading: dict[str, asyncio.Future] = {}
        self._load_counts: dict[str, int] = {k: 0 for k in specs}
        self._unload_counts: dict[str, int] = {k: 0 for k in specs}
        self._reaper_task: asyncio.Task | None = None

    def resolve(self, model_name: str | None) -> ModelSpec:
        key = (model_name or self.default_model or "").strip().lower()
        mid = self.aliases.get(key)
        if not mid or mid not in self.specs:
            known = ", ".join(sorted(self.specs))
            raise HTTPException(status_code=404, detail=f"unknown OCR model {model_name!r}; available: {known}")
        return self.specs[mid]

    def _free_port(self) -> int:
        used = {w.port for w in self._workers.values() if w.is_alive()}
        for p in self.ports:
            if p not in used:
                return p
        raise HTTPException(status_code=503, detail="no free worker ports available")

    def _default_spawn(self, spec: ModelSpec, port: int, peer_name: str, log_path: str):
        model_dir = spec.resolved_dir()
        if not os.path.isdir(model_dir):
            raise RuntimeError(f"model directory does not exist: {model_dir}")
        app_py = os.path.join(self.repo_dir, "server", "app.py")
        cmd = [
            self.python_exe, "-u", app_py,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--model", model_dir,
            "--served-model", spec.id,
            "--vision", "on",
            "--kv-pool", "on",
            "--parallel", str(spec.parallel),
            "--max-len", str(spec.max_len),
            "--default-max-tokens", str(spec.default_max_tokens),
            "--drafter", spec.drafter,
            "--conductor", "raw",
            "--backends", "off",
            "--disk-cache", "off",
            "--usage-ledger", "off",
            "--cache-budget-gb", "0",
            "--resident-gb", "0",
            "--resident-stash-gb", "0",
            "--resident-pin-gb", "0",
            "--resident-park-gb", "0",
            "--mem-ceiling-gib", str(spec.mem_ceiling_gib),
            "--mem-peak-gib", str(spec.mem_peak_gib),
            "--reserve-slack-gib", "4",
        ]
        if spec.reasoning_effort:
            cmd += ["--reasoning-effort", spec.reasoning_effort]
        cmd += list(spec.extra_args)

        env = dict(os.environ)
        env["QSE_PEER"] = peer_name
        env["QSE_MODE"] = "engine"
        env["QSE_WEIGHTS"] = f"{spec.id}-bf16"
        env["PYTHONPATH"] = self.repo_dir + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        # Stateless OCR workers serve independent pages, not multi-turn chats: disable chat-carry
        # heuristics (SIDE_NEW_WAIT_S=20s, SIDE_SLOT0_WAIT_S=3s, SIDE_CARRY=600s) that stall new pages.
        env.setdefault("QWEN38_SIDE_NEW_FIRST", "off")
        env.setdefault("QWEN38_SIDE_CARRY", "off")
        env.setdefault("QWEN38_SIDE_NEW_WAIT_S", "0")
        env.setdefault("QWEN38_SIDE_SLOT0_WAIT_S", "0")
        env.setdefault("QWEN38_SIDE_RESIDENT_GB", "0")
        env.setdefault("QWEN38_SIDE_STASH_GB", "0")
        env.update({str(k): str(v) for k, v in spec.env.items()})

        log_fh = open(log_path, "ab")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=self.repo_dir,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_fh.close()
        return proc

    async def _stop_worker(self, w: WorkerHandle, reason: str) -> None:
        proc = w.proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                with contextlib.suppress(Exception):
                    proc.terminate()
            deadline = time.monotonic() + 15.0
            while proc.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.2)
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                with contextlib.suppress(Exception):
                    proc.kill()
                await asyncio.sleep(0.3)
        self._unload_counts[w.spec.id] = self._unload_counts.get(w.spec.id, 0) + 1
        print(f"[ocr-gw] unloaded model={w.spec.id} port={w.port} reason={reason}", flush=True)

    def _reap_dead_locked(self) -> None:
        dead = [mid for mid, w in self._workers.items() if not w.is_alive()]
        for mid in dead:
            w = self._workers.pop(mid)
            print(f"[ocr-gw] reaped exited worker model={mid} port={w.port} rc={w.proc.returncode}", flush=True)

    def _pick_lru_idle_locked(self, exclude: str | None = None) -> WorkerHandle | None:
        cands = [w for mid, w in self._workers.items() if mid != exclude and w.inflight == 0]
        if not cands:
            return None
        return min(cands, key=lambda w: w.last_used)

    async def _make_room_locked(self, spec: ModelSpec) -> None:
        self._reap_dead_locked()
        # 1. Enforce max_loaded cap
        while len(self._workers) >= self.max_loaded:
            victim = self._pick_lru_idle_locked(exclude=spec.id)
            if victim is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"all {self.max_loaded} loaded OCR slots are currently busy; retry shortly",
                    headers={"Retry-After": "5"},
                )
            self._workers.pop(victim.spec.id, None)
            await self._stop_worker(victim, reason="lru-evict")
            await asyncio.sleep(1.0)

        # 2. Enforce host MemAvailable headroom (protects primary engine beside us)
        while True:
            avail = self._mem_fn()
            if avail is None or (avail - spec.need_gb) >= self.mem_floor_gb:
                break
            victim = self._pick_lru_idle_locked(exclude=spec.id)
            if victim is None:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"insufficient memory to load {spec.id} (need {spec.need_gb:.1f} GiB + "
                        f"floor {self.mem_floor_gb:.1f} GiB, MemAvailable={avail:.1f} GiB)"
                    ),
                    headers={"Retry-After": "10"},
                )
            self._workers.pop(victim.spec.id, None)
            await self._stop_worker(victim, reason="mem-headroom-evict")
            await asyncio.sleep(1.5)

    async def _wait_healthy(self, w: WorkerHandle) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        async with httpx.AsyncClient(timeout=3.0) as cli:
            while time.monotonic() < deadline:
                if not w.is_alive():
                    tail = ""
                    with contextlib.suppress(OSError):
                        tail = Path(w.log_path).read_text(errors="replace")[-600:]
                    raise RuntimeError(f"worker {w.spec.id} exited early (rc={w.proc.returncode}): {tail}")
                try:
                    r = await cli.get(f"{w.base_url}/health")
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.25)
        raise RuntimeError(f"worker {w.spec.id} did not become healthy within {self.startup_timeout_s:.0f}s")

    async def acquire(self, model_name: str | None) -> tuple[WorkerHandle, float]:
        """Ensure `model_name` is loaded, increment `inflight`, and return `(worker, load_ms)`."""
        spec = self.resolve(model_name)
        while True:
            wait_fut: asyncio.Future | None = None
            async with self._lock:
                self._reap_dead_locked()
                w = self._workers.get(spec.id)
                if w is not None and w.is_alive():
                    w.inflight += 1
                    w.last_used = self._clock()
                    w.requests += 1
                    return w, 0.0
                if spec.id in self._loading:
                    wait_fut = self._loading[spec.id]
                else:
                    # Reserve single-flight loader slot
                    loop = asyncio.get_running_loop()
                    fut = loop.create_future()
                    fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
                    self._loading[spec.id] = fut
                    t0 = time.perf_counter()
                    try:
                        await self._make_room_locked(spec)
                        port = self._free_port()
                        peer = safe_peer_name(spec.id)
                        log_path = os.path.join(self.log_dir, f"{peer}-{port}.log")
                        print(f"[ocr-gw] loading model={spec.id} peer={peer} port={port}", flush=True)
                        proc = self._spawn_fn(spec, port, peer, log_path)
                        now = self._clock()
                        handle = WorkerHandle(
                            spec=spec, port=port, proc=proc, peer_name=peer,
                            log_path=log_path, loaded_at=now, last_used=now,
                        )
                    except Exception as exc:
                        self._loading.pop(spec.id, None)
                        if not fut.done():
                            fut.set_exception(exc)
                        raise

            if wait_fut is not None:
                await asyncio.shield(wait_fut)
                continue

            # Poll health outside lock so other loaded models continue serving unobstructed
            try:
                await self._wait_healthy(handle)
                drop_model_page_cache(spec.resolved_dir())
                load_ms = (time.perf_counter() - t0) * 1e3
                handle.load_ms = load_ms
                async with self._lock:
                    handle.last_used = self._clock()
                    handle.inflight += 1
                    handle.requests += 1
                    self._workers[spec.id] = handle
                    self._load_counts[spec.id] = self._load_counts.get(spec.id, 0) + 1
                    fut = self._loading.pop(spec.id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(handle)
                print(
                    f"[ocr-gw] ready model={spec.id} port={handle.port} load_ms={load_ms:.0f} "
                    f"loaded={len(self._workers)}/{self.max_loaded}",
                    flush=True,
                )
                return handle, load_ms
            except Exception as exc:
                await self._stop_worker(handle, reason="startup-failed")
                async with self._lock:
                    fut = self._loading.pop(spec.id, None)
                    if fut is not None and not fut.done():
                        fut.set_exception(exc)
                if isinstance(exc, HTTPException):
                    raise
                raise HTTPException(status_code=503, detail=str(exc)) from None

    async def release(self, w: WorkerHandle) -> None:
        async with self._lock:
            w.inflight = max(0, w.inflight - 1)
            w.last_used = self._clock()

    async def unload(self, model_name: str | None = None, *, unload_all: bool = False) -> list[str]:
        unloaded: list[str] = []
        async with self._lock:
            self._reap_dead_locked()
            targets = list(self._workers.keys()) if unload_all else [self.resolve(model_name).id]
            for mid in targets:
                w = self._workers.get(mid)
                if w is None:
                    continue
                if w.inflight > 0:
                    if not unload_all:
                        raise HTTPException(status_code=409, detail=f"model {mid} has {w.inflight} inflight request(s)")
                    continue
                self._workers.pop(mid, None)
                await self._stop_worker(w, reason="manual-unload")
                unloaded.append(mid)
        return unloaded

    async def reap_idle_once(self) -> list[str]:
        reaped: list[str] = []
        now = self._clock()
        async with self._lock:
            self._reap_dead_locked()
            for mid, w in list(self._workers.items()):
                if w.inflight == 0 and (now - w.last_used) >= self.idle_timeout_s:
                    self._workers.pop(mid, None)
                    await self._stop_worker(w, reason=f"idle-{now - w.last_used:.0f}s")
                    reaped.append(mid)
        return reaped

    def start_reaper(self) -> None:
        if self._reaper_task is not None:
            return
        interval = min(30.0, max(0.25, self.idle_timeout_s / 5.0))

        async def _loop():
            while True:
                await asyncio.sleep(interval)
                with contextlib.suppress(Exception):
                    await self.reap_idle_once()

        self._reaper_task = asyncio.create_task(_loop())

    async def shutdown(self) -> None:
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None
        async with self._lock:
            for mid in list(self._workers.keys()):
                w = self._workers.pop(mid)
                await self._stop_worker(w, reason="gateway-shutdown")

    def status_snapshot(self) -> dict[str, Any]:
        now = self._clock()
        avail = self._mem_fn()
        models_info: dict[str, Any] = {}
        for mid, spec in self.specs.items():
            w = self._workers.get(mid)
            alive = bool(w is not None and w.is_alive())
            idle_s = round(max(0.0, now - w.last_used), 1) if alive else None
            unload_in = round(max(0.0, self.idle_timeout_s - (now - w.last_used)), 1) if (alive and w.inflight == 0) else None
            models_info[mid] = {
                "id": mid,
                "label": spec.label,
                "loaded": alive,
                "loading": mid in self._loading,
                "port": w.port if alive else None,
                "pid": w.proc.pid if (alive and w.proc is not None) else None,
                "inflight": w.inflight if alive else 0,
                "requests": w.requests if alive else 0,
                "load_ms": round(w.load_ms, 1) if alive else None,
                "idle_s": idle_s,
                "unload_in_s": unload_in,
                "need_gb": spec.need_gb,
                "parallel": spec.parallel,
                "modes": spec.modes,
                "aliases": spec.aliases,
                "loads_total": self._load_counts.get(mid, 0),
                "unloads_total": self._unload_counts.get(mid, 0),
            }
        return {
            "status": "ok",
            "default_model": self.default_model,
            "max_loaded": self.max_loaded,
            "loaded_count": sum(1 for m in models_info.values() if m["loaded"]),
            "idle_timeout_s": self.idle_timeout_s,
            "mem_floor_gb": self.mem_floor_gb,
            "mem_available_gb": None if avail is None else round(avail, 2),
            "models": models_info,
        }


def build_app(
    pool: WorkerPool,
    *,
    request_timeout_s: float = 600.0,
    max_doc_mb: int = 64,
    max_pages: int = 64,
    allow_private_urls: bool = False,
) -> FastAPI:
    """Create the FastAPI application serving OpenAI-compatible and Mistral `/v1/ocr` APIs."""
    max_doc_bytes = int(max_doc_mb) * (1 << 20)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        pool.start_reaper()
        try:
            yield
        finally:
            await pool.shutdown()

    app = FastAPI(title="TandemEngine OCR Gateway", version="1.0", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return pool.status_snapshot()

    @app.get("/v1/ocr/status")
    async def ocr_status():
        return pool.status_snapshot()

    @app.get("/v1/models")
    async def list_models():
        snap = pool.status_snapshot()
        now_ts = int(time.time())
        data = []
        for mid, info in snap["models"].items():
            data.append({
                "id": mid,
                "object": "model",
                "created": now_ts,
                "owned_by": "tandem-ocr",
                "tandem_ocr": info,
            })
        return {"object": "list", "data": data}

    @app.post("/v1/ocr/load")
    async def load_endpoint(request: Request):
        body = await request.json() if (await request.body()) else {}
        model_name = body.get("model") if isinstance(body, dict) else None
        w, load_ms = await pool.acquire(model_name)
        await pool.release(w)
        return {"status": "loaded", "model": w.spec.id, "port": w.port, "load_ms": round(load_ms, 1)}

    @app.post("/v1/ocr/unload")
    async def unload_endpoint(request: Request):
        body = await request.json() if (await request.body()) else {}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="request body must be a JSON object")
        unload_all = bool(body.get("all", False))
        model_name = body.get("model")
        if not unload_all and not model_name:
            raise HTTPException(status_code=400, detail="specify 'model' or 'all': true")
        removed = await pool.unload(model_name, unload_all=unload_all)
        return {"status": "ok", "unloaded": removed}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="invalid JSON body") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")

        w, _ = await pool.acquire(body.get("model"))
        fwd_body = dict(body, model=w.spec.id)
        is_stream = bool(fwd_body.get("stream", False))

        if is_stream:
            client = httpx.AsyncClient(timeout=httpx.Timeout(request_timeout_s, connect=10.0))
            req = client.build_request("POST", f"{w.base_url}/v1/chat/completions", json=fwd_body)
            try:
                upstream = await client.send(req, stream=True)
            except Exception as exc:
                await client.aclose()
                await pool.release(w)
                raise HTTPException(status_code=502, detail=f"worker request failed: {exc}") from None

            async def _gen():
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    await upstream.aclose()
                    await client.aclose()
                    await pool.release(w)

            ct = upstream.headers.get("content-type", "text/event-stream")
            return StreamingResponse(_gen(), status_code=upstream.status_code, media_type=ct)

        async def _run_with_disconnect(coro):
            task = asyncio.create_task(coro)

            async def _watch() -> None:
                while not task.done():
                    if await request.is_disconnected():
                        task.cancel()
                        return
                    await asyncio.sleep(0.1)

            watcher = asyncio.create_task(_watch())
            try:
                return await task
            except asyncio.CancelledError:
                raise HTTPException(status_code=499, detail="client disconnected") from None
            finally:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher

        try:
            async def _do_chat():
                async with httpx.AsyncClient(timeout=httpx.Timeout(request_timeout_s, connect=10.0)) as cli:
                    return await cli.post(f"{w.base_url}/v1/chat/completions", json=fwd_body)

            r = await _run_with_disconnect(_do_chat())
            try:
                content = r.json()
            except Exception:
                content = {"raw": r.text}
            return JSONResponse(status_code=r.status_code, content=content)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"worker request failed: {exc}") from None
        finally:
            await pool.release(w)

    @app.post("/v1/ocr")
    async def ocr_endpoint(request: Request):
        t_start = time.perf_counter()
        ctype = (request.headers.get("content-type") or "").lower()

        model_name: str | None = None
        prompt_override: str | None = None
        pages_param: Any = None
        dpi_override: int | None = None
        max_tokens_override: int | None = None
        temperature: float = 0.0
        include_b64: bool = False
        raw_bytes: bytes = b""
        mime: str = ""

        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file") or form.get("document")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="multipart request requires a 'file' upload")
            raw_bytes = await upload.read()
            if len(raw_bytes) > max_doc_bytes:
                raise HTTPException(status_code=413, detail=f"file exceeds {max_doc_mb} MiB limit")
            mime = (getattr(upload, "content_type", None) or "").lower()
            fname = (getattr(upload, "filename", None) or "").lower()
            if not mime or mime == "application/octet-stream":
                mime = "application/pdf" if (fname.endswith(".pdf") or raw_bytes[:5] == b"%PDF-") else "image/png"
            model_name = form.get("model") or None
            if "prompt" in form:
                prompt_override = str(form.get("prompt"))
            if "pages" in form:
                pages_param = str(form.get("pages"))
            if form.get("dpi"):
                dpi_override = _parse_int(str(form.get("dpi")), "dpi", lo=36, hi=600)
            if form.get("max_tokens"):
                max_tokens_override = _parse_int(str(form.get("max_tokens")), "max_tokens", lo=1, hi=32768)
            if form.get("temperature"):
                temperature = _parse_float(str(form.get("temperature")), "temperature", lo=0.0, hi=2.0)
            if form.get("include_image_base64"):
                include_b64 = str(form.get("include_image_base64")).lower() in ("1", "true", "yes")
        else:
            try:
                body = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="invalid JSON body") from None
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="body must be a JSON object")
            model_name = body.get("model")
            if "prompt" in body and body["prompt"] is not None:
                prompt_override = str(body["prompt"])
            pages_param = body.get("pages")
            if body.get("dpi") is not None:
                dpi_override = _parse_int(body["dpi"], "dpi", lo=36, hi=600)
            if body.get("max_tokens") is not None:
                max_tokens_override = _parse_int(body["max_tokens"], "max_tokens", lo=1, hi=32768)
            if body.get("temperature") is not None:
                temperature = _parse_float(body["temperature"], "temperature", lo=0.0, hi=2.0)
            include_b64 = bool(body.get("include_image_base64", False))

            doc = body.get("document")
            url: str | None = None
            if isinstance(doc, dict):
                dtype = str(doc.get("type") or "").lower()
                if dtype == "document_url" or "document_url" in doc:
                    val = doc.get("document_url")
                    url = val.get("url") if isinstance(val, dict) else val
                elif dtype == "image_url" or "image_url" in doc:
                    val = doc.get("image_url")
                    url = val.get("url") if isinstance(val, dict) else val
                elif "url" in doc:
                    url = doc.get("url")
            elif isinstance(body.get("document_url"), str):
                url = body["document_url"]
            elif isinstance(body.get("image_url"), str):
                url = body["image_url"]
            if not url or not isinstance(url, str):
                raise HTTPException(status_code=400, detail="missing document.document_url or document.image_url")
            raw_bytes, mime = await fetch_document_bytes(url, max_doc_bytes, allow_private=allow_private_urls)

        spec = pool.resolve(model_name)
        dpi = int(dpi_override or spec.dpi)
        is_pdf = (mime == "application/pdf") or raw_bytes[:5] == b"%PDF-"

        t_render = time.perf_counter()
        if is_pdf:
            page_items = await render_pdf_to_images(
                raw_bytes,
                dpi=dpi,
                max_edge=spec.max_edge,
                max_pages=max_pages,
                pages_param=pages_param,
            )
        else:
            p_raw, pw, ph, p_mime = await asyncio.to_thread(resize_image_bytes, raw_bytes, spec.max_edge)
            page_items = [(0, p_raw, pw, ph, p_mime)]
        render_ms = (time.perf_counter() - t_render) * 1e3

        prompt_text = spec.resolved_default_prompt() if prompt_override is None else prompt_override
        max_tokens = int(max_tokens_override or spec.default_max_tokens)

        w, load_ms = await pool.acquire(spec.id)
        try:
            sem = asyncio.Semaphore(max(1, spec.parallel))
            async with httpx.AsyncClient(timeout=httpx.Timeout(request_timeout_s, connect=10.0)) as cli:
                async def _run_page(item: tuple[int, bytes, int, int, str]) -> dict[str, Any]:
                    idx, img_bytes, pw, ph, img_mime = item
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    content: list[dict[str, Any]] = [
                        {"type": "image_url", "image_url": {"url": f"data:{img_mime};base64,{b64}"}}
                    ]
                    if prompt_text:
                        content.append({"type": "text", "text": prompt_text})
                    payload = {
                        "model": spec.id,
                        "messages": [{"role": "user", "content": content}],
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    md_parts: list[str] = []
                    usage: dict[str, Any] = {}
                    async with sem:
                        t_p = time.perf_counter()
                        async with cli.stream("POST", f"{w.base_url}/v1/chat/completions", json=payload) as r:
                            if r.status_code != 200:
                                err_body = (await r.aread()).decode(errors="replace")[:300]
                                raise HTTPException(status_code=r.status_code, detail=f"page {idx} failed: {err_body}")
                            ct = (r.headers.get("content-type") or "").lower()
                            if "text/event-stream" in ct:
                                async for line in r.aiter_lines():
                                    if not line.startswith("data:"):
                                        continue
                                    data_s = line[5:].strip()
                                    if not data_s or data_s == "[DONE]":
                                        continue
                                    try:
                                        ev = json.loads(data_s)
                                    except json.JSONDecodeError:
                                        continue
                                    if isinstance(ev.get("usage"), dict):
                                        usage = ev["usage"]
                                    choices = ev.get("choices") or []
                                    if choices:
                                        delta = choices[0].get("delta") or {}
                                        piece = delta.get("content")
                                        if piece:
                                            md_parts.append(piece)
                            else:
                                data = json.loads(await r.aread())
                                piece = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                                md_parts.append(piece)
                                if isinstance(data.get("usage"), dict):
                                    usage = data["usage"]
                        p_ms = (time.perf_counter() - t_p) * 1e3
                    md = "".join(md_parts)
                    if spec.strip_markdown_fence:
                        md = strip_outer_markdown_fence(md)
                    ext = "jpg" if img_mime == "image/jpeg" else "png"
                    return {
                        "index": idx,
                        "markdown": md,
                        "images": [{"id": f"page-{idx}.{ext}", "image_base64": b64}] if include_b64 else [],
                        "dimensions": {"dpi": dpi if is_pdf else 0, "height": ph, "width": pw},
                        "_prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "_completion_tokens": int(usage.get("completion_tokens") or 0),
                        "_elapsed_ms": round(p_ms, 1),
                    }

                page_tasks = [asyncio.create_task(_run_page(it)) for it in page_items]

                async def _watch_disconnect() -> None:
                    while any(not t.done() for t in page_tasks):
                        if await request.is_disconnected():
                            for t in page_tasks:
                                t.cancel()
                            return
                        await asyncio.sleep(0.1)

                watcher = asyncio.create_task(_watch_disconnect())
                try:
                    results = await asyncio.gather(*page_tasks)
                except asyncio.CancelledError:
                    for t in page_tasks:
                        t.cancel()
                    with contextlib.suppress(Exception):
                        await asyncio.gather(*page_tasks, return_exceptions=True)
                    raise HTTPException(status_code=499, detail="client disconnected") from None
                finally:
                    watcher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watcher
        finally:
            await pool.release(w)

        results.sort(key=lambda x: x["index"])
        p_toks = sum(r.pop("_prompt_tokens") for r in results)
        c_toks = sum(r.pop("_completion_tokens") for r in results)
        page_ms = [r.pop("_elapsed_ms") for r in results]
        elapsed_ms = (time.perf_counter() - t_start) * 1e3

        return {
            "model": spec.id,
            "pages": results,
            "usage_info": {
                "pages_processed": len(results),
                "doc_size_bytes": len(raw_bytes),
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "render_ms": round(render_ms, 1),
                "load_ms": round(load_ms, 1),
                "page_ms": page_ms,
                "elapsed_ms": round(elapsed_ms, 1),
            },
        }

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="TandemEngine on-demand OCR REST gateway")
    p.add_argument("--host", default=os.environ.get("OCR_GW_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("OCR_GW_PORT", "8100")))
    p.add_argument("--config", default=os.environ.get("OCR_GW_CONFIG", os.path.join(repo, "ops", "ocr-models.json")))
    p.add_argument("--repo", default=repo)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--log-dir", default=os.environ.get("OCR_GW_LOG_DIR", os.path.join(repo, "logs", "ocr-gateway")))
    p.add_argument("--max-loaded", type=int, default=None)
    p.add_argument("--idle-timeout-s", type=float, default=None)
    p.add_argument("--mem-floor-gb", type=float, default=None)
    p.add_argument("--worker-port-base", type=int, default=None)
    p.add_argument("--allow-private-urls", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    a = parse_args(argv)
    specs, aliases, default_model, defaults = load_catalog(a.config)
    max_loaded = a.max_loaded or int(os.environ.get("OCR_MAX_LOADED") or defaults.get("max_loaded", 2))
    idle_s = a.idle_timeout_s if a.idle_timeout_s is not None else float(
        os.environ.get("OCR_IDLE_TIMEOUT_S") or defaults.get("idle_timeout_s", 3600)
    )
    mem_floor = a.mem_floor_gb if a.mem_floor_gb is not None else float(
        os.environ.get("OCR_MEM_FLOOR_GB") or defaults.get("mem_floor_gb", 12.0)
    )
    port_base = a.worker_port_base or int(os.environ.get("OCR_WORKER_PORT_BASE") or defaults.get("worker_port_base", 8111))

    pool = WorkerPool(
        specs, aliases,
        default_model=default_model,
        repo_dir=a.repo,
        python_exe=a.python,
        log_dir=a.log_dir,
        max_loaded=max_loaded,
        idle_timeout_s=idle_s,
        mem_floor_gb=mem_floor,
        port_base=port_base,
        port_count=int(defaults.get("worker_port_count", 8)),
        startup_timeout_s=float(defaults.get("startup_timeout_s", 180.0)),
    )
    app = build_app(
        pool,
        request_timeout_s=float(defaults.get("request_timeout_s", 600.0)),
        max_doc_mb=int(defaults.get("max_doc_mb", 64)),
        max_pages=int(defaults.get("max_pages", 64)),
        allow_private_urls=a.allow_private_urls,
    )
    print(
        f"[ocr-gw] listening on http://{a.host}:{a.port} models={list(specs)} "
        f"max_loaded={max_loaded} idle_timeout_s={idle_s:.0f} mem_floor_gb={mem_floor:.1f}",
        flush=True,
    )
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
