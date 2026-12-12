"""PDF validation, native text layer extraction, reference rendering, and high-res regional crops."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image as PILImage

from server.ocr_compose.schemas import ComposeError

SUPPORTED_IMAGE_MIMES = frozenset({
    "image/png", "image/jpeg", "image/jpg", "image/webp",
    "image/tiff", "image/bmp", "image/gif",
})

_PDF_PAGES_RE = re.compile(r"^Pages:\s*(\d+)", re.MULTILINE)
_PDF_ENC_RE = re.compile(r"^Encrypted:\s*(\S+)", re.MULTILINE)
_PDF_SIZE_RE = re.compile(r"^Page\s+size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts", re.MULTILINE)


@dataclass
class PageAsset:
    """One original document page rendered once at reference DPI plus native text (if any)."""
    page_index: int
    ref_bytes: bytes
    ref_mime: str
    ref_width: int
    ref_height: int
    ref_dpi: int
    native_text: str = ""
    native_text_quality: str = "none"   # none | suspicious | usable
    is_blank: bool = False
    pdf_width_pts: float | None = None
    pdf_height_pts: float | None = None


def detect_document_type(raw_bytes: bytes, mime_hint: str = "", filename: str = "") -> tuple[bool, str]:
    """Validate document bytes and return `(is_pdf, normalized_mime)`."""
    if not raw_bytes:
        raise ComposeError(400, "EMPTY_DOCUMENT", "Document payload is empty.", stage="validating")
    if raw_bytes[:5] == b"%PDF-":
        return True, "application/pdf"
    # Verify image bytes via Pillow so arbitrary/corrupt files fail cleanly with 415/422.
    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
            fmt = (im.format or "PNG").lower()
    except Exception:
        ext = os.path.splitext(filename or "")[1].lower()
        if ext == ".pdf" or (mime_hint or "").lower() == "application/pdf":
            raise ComposeError(
                422, "CORRUPT_PDF", "File is not a valid PDF document.", stage="validating"
            ) from None
        raise ComposeError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            f"Unsupported document format ({mime_hint or ext or 'unknown'}); expected PDF or image.",
            stage="validating",
        ) from None
    mime_map = {
        "jpeg": "image/jpeg", "jpg": "image/jpeg", "png": "image/png",
        "webp": "image/webp", "tiff": "image/tiff", "bmp": "image/bmp", "gif": "image/gif",
    }
    norm = mime_map.get(fmt, f"image/{fmt}")
    if norm not in SUPPORTED_IMAGE_MIMES:
        raise ComposeError(
            415, "UNSUPPORTED_MEDIA_TYPE", f"Unsupported image format {fmt!r}.", stage="validating"
        )
    return False, norm


def inspect_pdf(raw_bytes: bytes) -> dict[str, Any]:
    """Validate a PDF with `pdfinfo`, detecting corruption and encryption without logging content."""
    if shutil.which("pdfinfo") is None:
        raise ComposeError(500, "MISSING_DEPENDENCY", "pdfinfo is required on the host.", stage="validating")
    td = tempfile.mkdtemp(prefix="ocr-pdfinfo-")
    os.chmod(td, 0o700)
    try:
        pdf_path = os.path.join(td, "doc.pdf")
        with open(pdf_path, "wb") as fh:
            fh.write(raw_bytes)
        r = subprocess.run(
            ["pdfinfo", pdf_path],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode != 0:
            err = (r.stderr or "").lower()
            if "incorrect password" in err or "encrypted" in err:
                raise ComposeError(
                    422, "ENCRYPTED_PDF", "PDF is password-protected or encrypted.", stage="validating"
                )
            raise ComposeError(
                422, "CORRUPT_PDF", "PDF could not be parsed (corrupt or unreadable).", stage="validating"
            )
        out = r.stdout or ""
        m_enc = _PDF_ENC_RE.search(out)
        if m_enc and m_enc.group(1).lower() == "yes":
            # pdfinfo reports "yes (print:yes ...)" even for owner-password PDFs that still render;
            # reject only if `pdftoppm` cannot open it, or flag encrypted metadata.
            pass
        m_pg = _PDF_PAGES_RE.search(out)
        if not m_pg:
            raise ComposeError(422, "CORRUPT_PDF", "Could not determine PDF page count.", stage="validating")
        pages = int(m_pg.group(1))
        if pages <= 0:
            raise ComposeError(422, "EMPTY_PDF", "PDF contains zero pages.", stage="validating")
        m_sz = _PDF_SIZE_RE.search(out)
        w_pts = float(m_sz.group(1)) if m_sz else None
        h_pts = float(m_sz.group(2)) if m_sz else None
        return {"pages": pages, "width_pts": w_pts, "height_pts": h_pts}
    except subprocess.TimeoutExpired:
        raise ComposeError(422, "CORRUPT_PDF", "Timed out inspecting PDF metadata.", stage="validating") from None
    finally:
        shutil.rmtree(td, ignore_errors=True)


def parse_page_indices(pages_param: Any, total_pages: int, max_pages: int) -> list[int]:
    """Parse zero-based page selection (`"0,2-3"`, `[0, 2, 3]`, or `None` for all)."""
    if pages_param is None or pages_param == "":
        indices = list(range(total_pages))
    elif isinstance(pages_param, list):
        out: list[int] = []
        for item in pages_param:
            if isinstance(item, bool):
                raise ComposeError(400, "INVALID_PAGES", "Invalid boolean page index.", stage="validating")
            try:
                idx = int(item)
            except (TypeError, ValueError):
                raise ComposeError(400, "INVALID_PAGES", f"Invalid page index {item!r}.", stage="validating") from None
            if idx < 0 or idx >= total_pages:
                raise ComposeError(
                    400,
                    "PAGE_OUT_OF_RANGE",
                    f"Page index {idx} out of range (0..{total_pages - 1}).",
                    stage="validating",
                )
            if idx not in out:
                out.append(idx)
        indices = sorted(out)
    elif isinstance(pages_param, str):
        out_s: list[int] = []
        for part in pages_param.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a_s, _, b_s = part.partition("-")
                try:
                    a, b = int(a_s.strip()), int(b_s.strip())
                except ValueError:
                    raise ComposeError(400, "INVALID_PAGES", f"Invalid page range {part!r}.", stage="validating") from None
                if a < 0 or b < a or b >= total_pages:
                    raise ComposeError(
                        400,
                        "PAGE_OUT_OF_RANGE",
                        f"Page range {part!r} out of bounds (0..{total_pages - 1}).",
                        stage="validating",
                    )
                for idx in range(a, b + 1):
                    if idx not in out_s:
                        out_s.append(idx)
            else:
                try:
                    idx = int(part)
                except ValueError:
                    raise ComposeError(400, "INVALID_PAGES", f"Invalid page index {part!r}.", stage="validating") from None
                if idx < 0 or idx >= total_pages:
                    raise ComposeError(
                        400,
                        "PAGE_OUT_OF_RANGE",
                        f"Page index {idx} out of range (0..{total_pages - 1}).",
                        stage="validating",
                    )
                if idx not in out_s:
                    out_s.append(idx)
        indices = sorted(out_s)
    else:
        raise ComposeError(400, "INVALID_PAGES", "pages must be a string or list of integers.", stage="validating")

    if not indices:
        raise ComposeError(400, "INVALID_PAGES", "No valid pages selected.", stage="validating")
    if len(indices) > max_pages:
        raise ComposeError(
            400,
            "TOO_MANY_PAGES",
            f"Requested {len(indices)} pages exceeds maximum limit of {max_pages}.",
            stage="validating",
        )
    return indices


def _classify_native_text(text: str) -> str:
    """Assess whether an extracted PDF text layer looks usable or suspicious (hidden OCR)."""
    cleaned = text.strip()
    if len(cleaned) < 20:
        return "none"
    # High ratio of replacement chars or non-printable mojibake marks a broken hidden OCR layer.
    bad = sum(1 for ch in cleaned if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
    if bad / max(len(cleaned), 1) > 0.03:
        return "suspicious"
    # Very fragmented single-char lines indicate poor embedded OCR.
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines and sum(1 for ln in lines if len(ln) <= 2) / len(lines) > 0.5:
        return "suspicious"
    return "usable"


def _is_nearly_blank(img: PILImage.Image) -> bool:
    """Detect completely blank pages using grayscale pixel variance."""
    small = img.convert("L").resize((128, 128))
    pixels = list(small.getdata())
    if not pixels:
        return True
    mean = sum(pixels) / len(pixels)
    var = sum((p - mean) ** 2 for p in pixels) / len(pixels)
    return var < 8.0 and mean > 245.0


def extract_native_text_sync(pdf_path: str, page_index: int) -> tuple[str, str]:
    """Run `pdftotext -layout` for one 0-based page and classify layer quality."""
    if shutil.which("pdftotext") is None:
        return "", "none"
    pg1 = page_index + 1
    try:
        r = subprocess.run(
            ["pdftotext", "-layout", "-f", str(pg1), "-l", str(pg1), pdf_path, "-"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if r.returncode != 0:
            return "", "none"
        txt = (r.stdout or "").replace("\x0c", "").strip()
        return txt, _classify_native_text(txt)
    except Exception:
        return "", "none"


def _pdftoppm_scale_args(dpi: int, width_pts: float | None, height_pts: float | None) -> list[str]:
    """Return `-r <dpi>` for standard pages, or `-scale-to <px>` for oversized phone-scan media boxes.

    Phone-scanned PDFs frequently use 2.5x-3.5x A4 media boxes (e.g. 1830x2589 pts instead of
    595x842 pts). Rendering those with raw `-r 450` produces 150-185 megapixel rasters that
    exhaust RAM and trigger Pillow DecompressionBomb warnings. Normalizing the long edge to
    equivalent A4 DPI (842 pts = 11.69 in) keeps text sharp while bounding raster size cleanly.
    """
    max_pts = max(float(width_pts or 0.0), float(height_pts or 0.0))
    if max_pts > 920.0:
        a4_long_px = min(5400, max(1200, int(round(dpi * (842.0 / 72.0)))))
        return ["-scale-to", str(a4_long_px)]
    return ["-r", str(dpi)]


def _render_single_pdf_page_sync(
    pdf_path: str,
    page_index: int,
    dpi: int,
    out_dir: str,
    width_pts: float | None = None,
    height_pts: float | None = None,
) -> tuple[bytes, int, int, bool]:
    pg1 = page_index + 1
    prefix = os.path.join(out_dir, f"ref-{pg1}")
    scale_args = _pdftoppm_scale_args(dpi, width_pts, height_pts)
    r = subprocess.run(
        ["pdftoppm", "-png", *scale_args, "-f", str(pg1), "-l", str(pg1), pdf_path, prefix],
        capture_output=True,
        timeout=90,
    )
    if r.returncode != 0:
        err = (r.stderr or b"").decode(errors="replace").lower()
        if "password" in err or "encrypted" in err:
            raise ComposeError(422, "ENCRYPTED_PDF", "PDF requires a password to render.", stage="preparing")
        raise ComposeError(422, "PDF_RENDER_FAILED", f"Could not render PDF page {pg1}.", stage="preparing")
    matches = sorted(Path(out_dir).glob(f"ref-{pg1}*.png"))
    if not matches:
        raise ComposeError(422, "PDF_RENDER_FAILED", f"Renderer produced no image for page {pg1}.", stage="preparing")
    raw = matches[0].read_bytes()
    with PILImage.open(io.BytesIO(raw)) as im:
        w, h = im.size
        blank = _is_nearly_blank(im)
    return raw, w, h, blank


async def prepare_document_pages(
    raw_bytes: bytes,
    *,
    is_pdf: bool,
    mime_type: str,
    pages_param: Any,
    max_pages: int,
    ref_dpi: int = 200,
    work_dir: str,
) -> tuple[int, list[PageAsset], str | None]:
    """Validate, extract native PDF text, and render each selected page once at reference DPI.

    Returns `(total_pages, page_assets, pdf_path_in_workdir_or_None)`.
    """
    if not is_pdf:
        def _prep_img() -> PageAsset:
            with PILImage.open(io.BytesIO(raw_bytes)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                blank = _is_nearly_blank(rgb)
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                return PageAsset(
                    page_index=0,
                    ref_bytes=buf.getvalue(),
                    ref_mime="image/png",
                    ref_width=w,
                    ref_height=h,
                    ref_dpi=0,
                    native_text="",
                    native_text_quality="none",
                    is_blank=blank,
                )
        asset = await asyncio.to_thread(_prep_img)
        return 1, [asset], None

    info = await asyncio.to_thread(inspect_pdf, raw_bytes)
    total_pages = int(info["pages"])
    indices = parse_page_indices(pages_param, total_pages, max_pages)

    pdf_path = os.path.join(work_dir, "source.pdf")
    with open(pdf_path, "wb") as fh:
        fh.write(raw_bytes)
    os.chmod(pdf_path, 0o600)

    sem = asyncio.Semaphore(min(4, max(1, len(indices))))

    async def _one(idx: int) -> PageAsset:
        async with sem:
            render_dir = os.path.join(work_dir, f"p{idx}")
            os.makedirs(render_dir, mode=0o700, exist_ok=True)
            (img_bytes, w, h, blank), (ntxt, nqual) = await asyncio.gather(
                asyncio.to_thread(
                    _render_single_pdf_page_sync,
                    pdf_path, idx, ref_dpi, render_dir,
                    info.get("width_pts"), info.get("height_pts"),
                ),
                asyncio.to_thread(extract_native_text_sync, pdf_path, idx),
            )
            return PageAsset(
                page_index=idx,
                ref_bytes=img_bytes,
                ref_mime="image/png",
                ref_width=w,
                ref_height=h,
                ref_dpi=ref_dpi,
                native_text=ntxt,
                native_text_quality=nqual,
                is_blank=blank,
                pdf_width_pts=info.get("width_pts"),
                pdf_height_pts=info.get("height_pts"),
            )

    assets = await asyncio.gather(*[_one(i) for i in indices])
    assets.sort(key=lambda a: a.page_index)
    return total_pages, assets, pdf_path


def resize_for_model(ref_bytes: bytes, max_edge: int, *, jpeg_quality: int = 92) -> tuple[bytes, int, int, str]:
    """Derive a model-specific resized JPEG/PNG from the shared reference page image."""
    with PILImage.open(io.BytesIO(ref_bytes)) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max_edge > 0 and max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            im = im.resize((nw, nh), PILImage.Resampling.LANCZOS)
            w, h = nw, nh
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue(), w, h, "image/jpeg"


def render_highres_crop_sync(
    *,
    pdf_path: str | None,
    ref_bytes: bytes,
    page_index: int,
    norm_box: tuple[float, float, float, float],
    dpi: int = 350,
    padding_pct: float = 20.0,
    work_dir: str,
    crop_tag: str = "crop",
    pdf_width_pts: float | None = None,
    pdf_height_pts: float | None = None,
) -> tuple[bytes, int, int, str, list[int]]:
    """Render a padded high-resolution region directly from the original PDF (or fallback image).

    `norm_box` is `(x0, y0, x1, y1)` in normalized `[0.0, 1.0]` page coordinates.
    Returns `(png_bytes, width, height, mime, pixel_bbox_at_hi_dpi)`.
    """
    x0, y0, x1, y1 = norm_box
    bw = max(0.05, x1 - x0)
    bh = max(0.04, y1 - y0)
    pad_x = bw * (padding_pct / 100.0)
    pad_y = bh * (padding_pct / 100.0)
    cx0 = max(0.0, x0 - pad_x)
    cy0 = max(0.0, y0 - pad_y)
    cx1 = min(1.0, x1 + pad_x)
    cy1 = min(1.0, y1 + pad_y)

    full_bytes: bytes
    if pdf_path and os.path.isfile(pdf_path):
        cache_path = os.path.join(work_dir, f"hi-{page_index}-{dpi}.png")
        if os.path.isfile(cache_path):
            full_bytes = Path(cache_path).read_bytes()
        else:
            pg1 = page_index + 1
            prefix = os.path.join(work_dir, f"hi-{page_index}-{dpi}-{crop_tag}")
            scale_args = _pdftoppm_scale_args(dpi, pdf_width_pts, pdf_height_pts)
            r = subprocess.run(
                ["pdftoppm", "-png", *scale_args, "-f", str(pg1), "-l", str(pg1), pdf_path, prefix],
                capture_output=True,
                timeout=90,
            )
            matches = sorted(Path(work_dir).glob(f"hi-{page_index}-{dpi}-{crop_tag}*.png"))
            if r.returncode == 0 and matches:
                full_bytes = matches[0].read_bytes()
                with contextlib.suppress(OSError):
                    matches[0].replace(cache_path)
            else:
                full_bytes = ref_bytes
    else:
        full_bytes = ref_bytes

    with PILImage.open(io.BytesIO(full_bytes)) as im:
        im = im.convert("RGB")
        W, H = im.size
        px0 = max(0, int(round(cx0 * W)))
        py0 = max(0, int(round(cy0 * H)))
        px1 = min(W, max(px0 + 16, int(round(cx1 * W))))
        py1 = min(H, max(py0 + 16, int(round(cy1 * H))))
        crop = im.crop((px0, py0, px1, py1))
        # Guard against overly wide crops while keeping small text crisp
        cw, ch = crop.size
        if max(cw, ch) > 2200:
            s = 2200.0 / max(cw, ch)
            crop = crop.resize((max(1, int(round(cw * s))), max(1, int(round(ch * s)))), PILImage.Resampling.LANCZOS)
            cw, ch = crop.size
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        return buf.getvalue(), cw, ch, "image/png", [px0, py0, px1, py1]
