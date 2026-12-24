import base64
import gc
import hashlib
import io
import logging
import os
import re
import threading
import time
import unicodedata

import pymupdf as fitz
import requests
from PIL import Image

from config import Config

logger = logging.getLogger(__name__)

MIN_IMAGE_DIMENSION = 120
MIN_IMAGE_BYTES = 1024
MAX_RENDER_DIM = 2048
MAX_IMAGES_PER_PAGE = 4
MIN_DRAWINGS_FOR_VISUAL_PAGE = 12

_vision_lock = threading.Lock()
_genai_client = None
_genai_client_key = None


class PDFError(Exception):
    """An error with a friendly message that is safe to show to the user."""

    def __init__(self, message, code="pdf_error"):
        super().__init__(message)
        self.message = message
        self.code = code


class _MistralOCRDisabled(Exception):
    """Internal signal when Mistral OCR is unauthorized or out of budget for this run."""


def clean_extracted_text(text):
    """Normalize extracted PDF text while preserving English, Hindi, and Gujarati scripts."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")
    # Remove hyphenation at line breaks in English words while keeping real newlines
    text = re.sub(r"(?<=[A-Za-z])-\r?\n(?=[A-Za-z])", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_pdf_file(file_path):
    """Validate extension, size, PDF header, and PyMuPDF readability. Returns page count."""
    if not os.path.isfile(file_path):
        raise PDFError("The uploaded PDF file could not be found.", "no_file")

    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    if ext not in Config.ALLOWED_PDF_EXTENSIONS:
        raise PDFError("Only PDF (.pdf) files are supported.", "bad_format")

    size = os.path.getsize(file_path)
    if size == 0:
        raise PDFError("The uploaded PDF file is empty.", "empty_pdf")
    if size > Config.MAX_PDF_BYTES:
        max_mb = Config.MAX_PDF_BYTES // (1024 * 1024)
        raise PDFError(f"The PDF file is too large. Maximum allowed size is {max_mb} MB.", "too_large")

    with open(file_path, "rb") as f:
        header = f.read(1024)
    if b"%PDF-" not in header:
        raise PDFError("This file does not appear to be a valid PDF document.", "invalid_pdf")

    try:
        with fitz.open(file_path) as doc:
            if doc.needs_pass:
                raise PDFError(
                    "Password-protected PDFs are not supported. Please upload an unlocked PDF.",
                    "encrypted_pdf",
                )
            page_count = len(doc)
            if page_count == 0:
                raise PDFError("This PDF has no pages.", "empty_pdf")
            return page_count
    except PDFError:
        raise
    except Exception as exc:
        logger.warning("PyMuPDF failed to open %s: %s", file_path, exc)
        raise PDFError("This PDF file is corrupted or unreadable.", "invalid_pdf")


def _single_page_pdf_bytes(doc, page_index):
    """Render one page into a compressed single-page PDF for targeted OCR."""
    single = fitz.open()
    try:
        single.insert_pdf(doc, from_page=page_index, to_page=page_index)
        return single.tobytes(garbage=4, deflate=True)
    finally:
        single.close()


def _render_page_jpeg(page, dpi=None, quality=85):
    """Render a PyMuPDF page into a bounded RGB JPEG for OCR or Vision AI."""
    dpi = dpi or Config.PDF_RENDER_DPI
    rect = page.rect
    max_side = max(rect.width, rect.height, 1)
    zoom = dpi / 72.0
    if max_side * zoom > MAX_RENDER_DIM:
        zoom = MAX_RENDER_DIM / max_side
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    try:
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()
    finally:
        del pix


def _normalize_image_for_vision(raw_bytes, ext="png"):
    """Convert any PDF image format (CMYK, JPX, RGBA, oversized) into clean RGB JPEG/PNG bytes."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if max(img.size) > MAX_RENDER_DIM:
                img.thumbnail((MAX_RENDER_DIM, MAX_RENDER_DIM), Image.Resampling.LANCZOS)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            fmt = "PNG" if ext == "png" and len(raw_bytes) < 400_000 else "JPEG"
            if fmt == "JPEG":
                img.save(buf, format="JPEG", quality=85, optimize=True)
                return buf.getvalue(), "image/jpeg"
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue(), "image/png"
    except Exception:
        mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else 'png'}"
        return raw_bytes, mime


def _extract_page_tables(page):
    """Extract tables via PyMuPDF as clean Markdown tables so column/row relationships stay intact."""
    try:
        finder = page.find_tables()
    except Exception:
        return []

    tables_md = []
    for tbl in getattr(finder, "tables", []) or []:
        try:
            rows = tbl.extract() or []
        except Exception:
            continue
        cleaned_rows = []
        for row in rows:
            cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in (row or [])]
            if any(cells):
                cleaned_rows.append(cells)
        if len(cleaned_rows) < 2:
            continue
        col_count = max(len(r) for r in cleaned_rows)
        norm_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        header = "| " + " | ".join(norm_rows[0]) + " |"
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
        tables_md.append("\n".join([header, sep, *body]))
    return tables_md


def _call_mistral_ocr(payload_bytes, is_image=False):
    """
    Run Mistral OCR on a single-page PDF or rendered JPEG with retries and timeouts.
    Raises _MistralOCRDisabled on 401/402/403 so remaining pages skip straight to Vision AI.
    """
    if not Config.MISTRAL_API_KEY:
        return ""

    b64 = base64.b64encode(payload_bytes).decode("ascii")
    if is_image:
        document_block = {
            "type": "image_url",
            "image_url": f"data:image/jpeg;base64,{b64}",
        }
    else:
        document_block = {
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{b64}",
        }

    payload = {
        "model": Config.MISTRAL_OCR_MODEL,
        "document": document_block,
        "include_image_base64": False,
    }
    headers = {
        "Authorization": f"Bearer {Config.MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }

    max_attempts = max(1, Config.MISTRAL_OCR_MAX_RETRIES)
    timeout = (Config.MISTRAL_OCR_CONNECT_TIMEOUT, Config.MISTRAL_OCR_TIMEOUT)

    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.post(
                Config.MISTRAL_OCR_URL,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            logger.warning(
                "Mistral OCR network/timeout error (attempt %s/%s): %s",
                attempt, max_attempts, exc,
            )
            if attempt < max_attempts:
                time.sleep(Config.MISTRAL_OCR_RETRY_DELAY * attempt)
                continue
            return ""

        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError:
                logger.warning("Mistral OCR returned invalid JSON.")
                return ""
            pages = data.get("pages") or []
            parts = [p.get("markdown", "") for p in pages if isinstance(p, dict)]
            return clean_extracted_text("\n\n".join(parts))

        detail = resp.text[:240]
        if resp.status_code in (401, 402, 403):
            logger.warning("Mistral OCR disabled for this document (%s): %s", resp.status_code, detail)
            raise _MistralOCRDisabled(f"Mistral OCR unavailable (HTTP {resp.status_code}).")

        if resp.status_code == 429 or resp.status_code >= 500:
            logger.warning(
                "Mistral OCR temporary error %s (attempt %s/%s): %s",
                resp.status_code, attempt, max_attempts, detail,
            )
            if attempt < max_attempts:
                retry_after = resp.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else Config.MISTRAL_OCR_RETRY_DELAY * attempt
                except ValueError:
                    delay = Config.MISTRAL_OCR_RETRY_DELAY * attempt
                time.sleep(min(delay, 15.0))
                continue
            return ""

        logger.warning("Mistral OCR returned %s: %s", resp.status_code, detail)
        return ""

    return ""


def _get_genai_client():
    """Lazily initialize and cache the google.genai Client."""
    global _genai_client, _genai_client_key
    api_key = Config.VISION_API_KEY
    if not api_key:
        return None, None
    with _vision_lock:
        if _genai_client is None or _genai_client_key != api_key:
            from google import genai
            from google.genai import types

            _genai_client = genai.Client(api_key=api_key)
            _genai_client_key = api_key
            return _genai_client, types
        from google.genai import types
        return _genai_client, types


def _vision_via_google_genai(image_bytes, mime_type, prompt):
    client, types = _get_genai_client()
    response = client.models.generate_content(
        model=Config.VISION_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    return getattr(response, "text", "") or ""


def _vision_via_legacy_sdk(image_bytes, mime_type, prompt):
    import google.generativeai as legacy_genai

    legacy_genai.configure(api_key=Config.VISION_API_KEY)
    model = legacy_genai.GenerativeModel(Config.VISION_MODEL)
    response = model.generate_content([
        {"mime_type": mime_type, "data": image_bytes},
        prompt,
    ])
    return getattr(response, "text", "") or ""


def _vision_via_rest(image_bytes, mime_type, prompt):
    """Pure-HTTP Gemini Vision fallback if Python SDK imports fail in any environment."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{Config.VISION_MODEL}:generateContent"
    )
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": mime_type, "data": b64}},
                    {"text": prompt},
                ]
            }
        ]
    }
    resp = requests.post(
        url,
        headers={"Content-Type": "application/json", "x-goog-api-key": Config.VISION_API_KEY},
        json=payload,
        timeout=(15, Config.VISION_TIMEOUT),
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini REST HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "\n".join(p.get("text", "") for p in parts if isinstance(p, dict))


def _call_vision_ai(image_bytes, mime_type, context_hint="page"):
    """
    Extract text, tables, charts, and diagrams using Gemini Vision.
    Uses google-genai SDK first, falling back to google-generativeai or Gemini REST if needed.
    """
    if not Config.VISION_API_KEY:
        return ""

    if context_hint == "page":
        prompt = (
            "You are extracting content from a company document page for a RAG knowledge base. "
            "Accurately transcribe all visible headings, paragraphs, bullet points, tables (as clean Markdown tables), "
            "charts/graphs (include exact labels, values, trends), diagrams, product details, pricing, and contact info. "
            "Be factual and concise; do not invent anything not visible."
        )
    else:
        prompt = (
            "Describe this image, chart, table, or diagram from a company document concisely and accurately. "
            "Extract all visible headings, labels, numbers, prices, workflow steps, or policy details."
        )

    max_attempts = max(1, Config.VISION_MAX_RETRIES)
    for attempt in range(1, max_attempts + 1):
        try:
            try:
                raw_text = _vision_via_google_genai(image_bytes, mime_type, prompt)
            except ImportError as sdk_err:
                logger.warning("google.genai import unavailable (%s); trying fallback.", sdk_err)
                try:
                    raw_text = _vision_via_legacy_sdk(image_bytes, mime_type, prompt)
                except ImportError:
                    raw_text = _vision_via_rest(image_bytes, mime_type, prompt)
            return clean_extracted_text(raw_text)
        except Exception as exc:
            msg = str(exc).lower()
            retryable = any(tok in msg for tok in ("429", "500", "502", "503", "504", "timeout", "temporar", "unavailable"))
            logger.warning("Vision AI attempt %s/%s failed: %s", attempt, max_attempts, exc)
            if retryable and attempt < max_attempts:
                time.sleep(2.0 * attempt)
                continue
            return ""
    return ""


def _extract_unique_page_images(doc, page, seen_hashes):
    """Extract meaningful, non-duplicate embedded images from a page."""
    images = []
    seen_xrefs = set()
    for info in page.get_images(full=True):
        xref = info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        try:
            extracted = doc.extract_image(xref)
        except Exception:
            continue
        if not extracted:
            continue
        width = extracted.get("width", 0)
        height = extracted.get("height", 0)
        raw = extracted.get("image", b"")
        ext = (extracted.get("ext") or "png").lower()
        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION or len(raw) < MIN_IMAGE_BYTES:
            continue
        img_hash = hashlib.sha256(raw).hexdigest()
        if img_hash in seen_hashes:
            continue
        seen_hashes.add(img_hash)
        norm_bytes, mime = _normalize_image_for_vision(raw, ext)
        images.append((norm_bytes, mime))
        if len(images) >= MAX_IMAGES_PER_PAGE:
            break
    return images


def _is_ocr_text_incomplete(ocr_text):
    """True when OCR output is empty, very short, or still contains unresolved image tags."""
    stripped = (ocr_text or "").strip()
    if len(stripped) < 80:
        return True
    if "![" in stripped and len(stripped) < 250:
        return True
    return False


def extract_pdf_content(file_path, progress_callback=None):
    """
    Page-by-page multi-stage PDF extractor:
      1. PyMuPDF for native text & structured Markdown tables
      2. Mistral OCR for sparse/scanned pages (compact PDF or rendered JPEG, with retries)
      3. Gemini Vision for visual pages, charts, diagrams, or OCR fallback
    Preserves exact 1-based page numbers and per-page extraction metadata.
    """
    page_count = validate_pdf_file(file_path)
    pages_out = []
    methods_used = ["pymupdf"]
    warnings = []
    seen_image_hashes = set()
    ocr_enabled = bool(Config.MISTRAL_API_KEY)
    vision_calls = 0
    max_vision_calls = max(1, Config.MAX_VISION_PAGES_PER_DOC)

    with fitz.open(file_path) as doc:
        for idx in range(page_count):
            page_num = idx + 1
            if progress_callback:
                pct = 10 + int((idx / float(page_count)) * 70)
                progress_callback({
                    "stage": "extracting",
                    "current_page": page_num,
                    "total_pages": page_count,
                    "percent": pct,
                    "methods_used": list(methods_used),
                    "message": f"Processing page {page_num} of {page_count}…",
                })

            page = doc.load_page(idx)
            native_text = clean_extracted_text(page.get_text("text", sort=True))
            tables_md = _extract_page_tables(page)
            raw_img_count = len(page.get_images(full=True))
            drawing_count = len(page.get_drawings())
            unique_images = _extract_unique_page_images(doc, page, seen_image_hashes)

            page_sections = []
            page_sources = []

            if native_text:
                page_sections.append(native_text)
                page_sources.append("pymupdf")
            if tables_md:
                page_sections.append("[Tables]\n" + "\n\n".join(tables_md))
                page_sources.append("pymupdf_table")
                if "pymupdf_table" not in methods_used:
                    methods_used.append("pymupdf_table")

            is_sparse_page = len(native_text) < Config.PDF_OCR_MIN_CHARS and (
                raw_img_count > 0 or drawing_count > 0 or len(native_text) == 0
            )
            has_rich_visuals = (len(unique_images) >= 2) or (drawing_count >= MIN_DRAWINGS_FOR_VISUAL_PAGE)

            ocr_text = ""
            if is_sparse_page and ocr_enabled:
                try:
                    page_pdf = _single_page_pdf_bytes(doc, idx)
                    if len(page_pdf) > Config.MISTRAL_OCR_MAX_PDF_BYTES:
                        page_jpeg = _render_page_jpeg(page)
                        ocr_text = _call_mistral_ocr(page_jpeg, is_image=True)
                    else:
                        ocr_text = _call_mistral_ocr(page_pdf)
                except TypeError:
                    # Support legacy 1-arg mock signatures in tests
                    ocr_text = _call_mistral_ocr(_single_page_pdf_bytes(doc, idx))
                except _MistralOCRDisabled as disabled_err:
                    ocr_enabled = False
                    warnings.append(str(disabled_err))
                    ocr_text = ""

                if ocr_text:
                    page_sections.append(ocr_text)
                    page_sources.append("mistral_ocr")
                    if "mistral_ocr" not in methods_used:
                        methods_used.append("mistral_ocr")

            # Vision AI: understand visually designed pages, charts, diagrams, or OCR gaps
            if Config.VISION_API_KEY and vision_calls < max_vision_calls:
                need_full_page_vision = (
                    (is_sparse_page and _is_ocr_text_incomplete(ocr_text))
                    or has_rich_visuals
                )
                if need_full_page_vision:
                    vision_calls += 1
                    page_jpeg = _render_page_jpeg(page)
                    try:
                        vision_text = _call_vision_ai(page_jpeg, "image/jpeg", context_hint="page")
                    except TypeError:
                        vision_text = _call_vision_ai(page_jpeg, "image/jpeg")
                    if vision_text:
                        page_sections.append(f"[Visual & Diagram Content]\n{vision_text}")
                        page_sources.append("vision_ai")
                        if "vision_ai" not in methods_used:
                            methods_used.append("vision_ai")
                elif unique_images:
                    for img_bytes, mime in unique_images:
                        if vision_calls >= max_vision_calls:
                            break
                        vision_calls += 1
                        try:
                            vision_text = _call_vision_ai(img_bytes, mime, context_hint="diagram")
                        except TypeError:
                            vision_text = _call_vision_ai(img_bytes, mime)
                        if vision_text:
                            page_sections.append(f"[Diagram / Image]\n{vision_text}")
                            if "vision_ai" not in page_sources:
                                page_sources.append("vision_ai")
                            if "vision_ai" not in methods_used:
                                methods_used.append("vision_ai")

            combined = "\n\n".join(part for part in page_sections if part).strip()
            if combined:
                pages_out.append({
                    "page": page_num,
                    "text": combined,
                    "sources": page_sources or ["pymupdf"],
                    "table_count": len(tables_md),
                    "image_count": raw_img_count,
                })

            del page
            if page_num % 10 == 0:
                gc.collect()

    if not pages_out:
        if not Config.MISTRAL_API_KEY and not Config.VISION_API_KEY:
            raise PDFError(
                "No readable text was found in this PDF. Configure MISTRAL_API_KEY or GEMINI_API_KEY in .env for scanned PDFs.",
                "empty_pdf",
            )
        raise PDFError("No readable text could be extracted from this PDF.", "empty_pdf")

    return {
        "page_count": page_count,
        "pages": pages_out,
        "methods_used": methods_used,
        "warnings": warnings,
    }


def get_extractor_capabilities():
    """Report which PDF extraction layers are currently active."""
    return {
        "pymupdf": True,
        "mistral_ocr": bool(Config.MISTRAL_API_KEY),
        "vision_ai": bool(Config.VISION_API_KEY),
    }
