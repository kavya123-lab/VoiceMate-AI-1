import io
import os
import shutil
import sys
import tempfile
import time
from unittest.mock import MagicMock, patch

import pymupdf as fitz
import requests
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8")

from config import Config
import database
import pdf_processor
import rag_store

# Isolate test DB, uploads, and ChromaDB from production files
TMP_DIR = tempfile.mkdtemp(prefix="voicemate_kb_suite_")
Config.DATABASE_PATH = os.path.join(TMP_DIR, "test.db")
Config.KB_UPLOAD_FOLDER = os.path.join(TMP_DIR, "kb_uploads")
Config.CHROMA_DIR = os.path.join(TMP_DIR, "chroma_db")
Config.UPLOAD_FOLDER = os.path.join(TMP_DIR, "uploads")

import app as flask_app  # noqa: E402

database.init_db()
rag_store.reset_vector_client()


def make_pdf_bytes(pages_text, include_diagram=False, include_table=False, encrypt_password=None):
    """Build a real PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for idx, text in enumerate(pages_text):
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        if include_table and idx == 0:
            # Draw a real grid table with lines so page.find_tables() detects it
            x0, y0, col_w, row_h = 72, 140, 180, 26
            rows = [["Plan", "Monthly Price"], ["Starter", "$19"], ["Pro", "$49"]]
            for r_i, row in enumerate(rows):
                for c_i, cell in enumerate(row):
                    rect = fitz.Rect(x0 + c_i * col_w, y0 + r_i * row_h, x0 + (c_i + 1) * col_w, y0 + (r_i + 1) * row_h)
                    page.draw_rect(rect, color=(0.2, 0.2, 0.2), width=1)
                    page.insert_text((rect.x0 + 8, rect.y0 + 17), cell)
        if include_diagram and idx == 0:
            img = Image.new("RGB", (480, 260), color=(248, 250, 255))
            draw = ImageDraw.Draw(img)
            for step in range(0, 240, 8):
                draw.line([(step, 10), (470 - step, 250)], fill=(108, (step * 3) % 255, 236), width=2)
            draw.rectangle([20, 20, 460, 240], outline=(34, 179, 155), width=4)
            draw.text((40, 50), "VoiceMate RAG Flow: PDF -> PyMuPDF -> ChromaDB", fill=(20, 20, 40))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            page.insert_image(fitz.Rect(72, 260, 400, 440), stream=buf.getvalue())
    if encrypt_password:
        raw = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def run_tests():
    client_a = flask_app.app.test_client()
    client_b = flask_app.app.test_client()

    print("1. Testing PDF validation errors...")
    r = client_a.post("/api/kb/documents", data={})
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "no_file", r.get_json()

    r = client_a.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "bad_format", r.get_json()

    r = client_a.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(b""), "empty.pdf")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "empty_pdf", r.get_json()

    r = client_a.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(b"not a real pdf"), "fake.pdf")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "invalid_pdf", r.get_json()

    locked_pdf = make_pdf_bytes(["Secret company data"], encrypt_password="pass")
    r = client_a.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(locked_pdf), "locked.pdf")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "encrypted_pdf", r.get_json()
    print("   PASS validation errors")

    print("2. Testing Mistral OCR retry + 402 circuit-breaker + Vision fallback + GenAI SDK fallback...")
    # Timeout retry check
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {"pages": [{"markdown": "Recovered OCR text on retry."}]}
    with patch.object(Config, "MISTRAL_API_KEY", "test-mistral"), \
         patch.object(Config, "MISTRAL_OCR_MAX_RETRIES", 2), \
         patch.object(Config, "MISTRAL_OCR_RETRY_DELAY", 0.01), \
         patch("pdf_processor.requests.post", side_effect=[requests.Timeout("slow"), resp_ok]) as mock_post:
        txt = pdf_processor._call_mistral_ocr(b"%PDF-fake")
        assert "Recovered OCR text" in txt and mock_post.call_count == 2

    # 402 disables Mistral OCR cleanly without throwing user error
    resp_402 = MagicMock(status_code=402, text="no budget")
    with patch.object(Config, "MISTRAL_API_KEY", "test-mistral"), \
         patch("pdf_processor.requests.post", return_value=resp_402):
        try:
            pdf_processor._call_mistral_ocr(b"%PDF-fake")
            raise AssertionError("Expected _MistralOCRDisabled")
        except pdf_processor._MistralOCRDisabled:
            pass

    # Google GenAI SDK ImportError falls back cleanly to legacy/REST without crashing
    with patch.object(Config, "VISION_API_KEY", "test-vision"), \
         patch("pdf_processor._vision_via_google_genai", side_effect=ImportError("no google.genai")), \
         patch("pdf_processor._vision_via_legacy_sdk", return_value="Fallback Vision extracted chart: 42% growth."):
        v_txt = pdf_processor._call_vision_ai(b"img", "image/jpeg", context_hint="page")
        assert "42% growth" in v_txt
    print("   PASS Mistral OCR retry/402 circuit-breaker and GenAI fallback")

    print("3. Testing PyMuPDF tables + Mistral OCR + live/mocked Vision AI + async progress job...")
    hybrid_pdf = make_pdf_bytes(
        ["NovaTech Enterprise SLA: 99.95% uptime guarantee and 15 minute priority response.", ""],
        include_diagram=True,
        include_table=True,
    )
    with patch.object(Config, "MISTRAL_API_KEY", "test-mistral"), \
         patch.object(Config, "VISION_API_KEY", "test-vision"), \
         patch("pdf_processor._call_mistral_ocr", return_value="Scanned Page 2: Support hours are Monday to Saturday 9 AM to 8 PM IST."), \
         patch("pdf_processor._call_vision_ai", return_value="Architecture diagram showing VoiceMate client, Gnani STT/TTS, and ChromaDB RAG."):
        r_async = client_a.post(
            "/api/kb/documents",
            data={"file": (io.BytesIO(hybrid_pdf), "novatech_handbook.pdf"), "async": "true"},
            content_type="multipart/form-data",
        )
        assert r_async.status_code == 202 and r_async.get_json()["async"] is True, r_async.get_json()
        job_id = r_async.get_json()["job_id"]

        job = None
        for _ in range(60):
            r_job = client_a.get(f"/api/kb/jobs/{job_id}")
            assert r_job.status_code == 200
            job = r_job.get_json()["job"]
            if job["status"] in ("completed", "error"):
                break
            time.sleep(0.1)
        assert job and job["status"] == "completed" and job["percent"] == 100, job

    doc = job["document"]
    assert doc["page_count"] == 2
    assert "pymupdf" in doc["extraction_methods"] and "mistral_ocr" in doc["extraction_methods"] and "vision_ai" in doc["extraction_methods"], doc
    doc_id = doc["id"]
    print("   PASS async PDF job completed:", doc["extraction_methods"], "| chunks:", doc["chunk_count"])

    print("4. Testing duplicate upload prevention & preserved page metadata...")
    before_vectors = client_a.get("/api/kb/documents").get_json()["vector_count"]
    r_dup = client_a.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(hybrid_pdf), "novatech_handbook_duplicate.pdf")},
        content_type="multipart/form-data",
    )
    d_dup = r_dup.get_json()
    assert r_dup.status_code == 200 and d_dup["duplicate"] is True, d_dup
    assert client_a.get("/api/kb/documents").get_json()["vector_count"] == before_vectors

    # Verify page metadata & table extraction are preserved
    rag_store.reset_vector_client()
    r_search = client_b.post("/api/kb/search", json={"query": "What is the NovaTech SLA uptime and Starter price?"})
    matches = r_search.get_json()["matches"]
    assert matches and matches[0]["page"] == 1, matches
    r_ocr = client_b.post("/api/kb/search", json={"query": "What are the support hours on Saturday?"})
    assert r_ocr.get_json()["matches"][0]["page"] == 2
    print("   PASS duplicate prevention + page metadata preservation")

    print("5. Testing PDF replacement (PUT /api/kb/documents/<id>) & deletion...")
    updated_pdf = make_pdf_bytes(["NovaTech Enterprise SLA updated: 99.99% uptime guarantee."])
    r_rep = client_a.put(
        f"/api/kb/documents/{doc_id}",
        data={"file": (io.BytesIO(updated_pdf), "novatech_handbook_v2.pdf")},
        content_type="multipart/form-data",
    )
    assert r_rep.status_code == 200 and r_rep.get_json()["replaced"] is True
    matches2 = client_b.post("/api/kb/search", json={"query": "What is the NovaTech SLA uptime?"}).get_json()["matches"]
    assert matches2 and "99.99%" in matches2[0]["text"] and "99.95%" not in matches2[0]["text"]

    r_del = client_b.delete(f"/api/kb/documents/{doc_id}")
    assert r_del.status_code == 200
    assert client_a.get("/api/kb/documents").get_json()["vector_count"] == 0
    assert os.listdir(Config.KB_UPLOAD_FOLDER) == []
    print("   PASS replacement and deletion")

    if Config.VISION_API_KEY:
        print("6. Testing live Gemini Vision PDF page extraction...")
        scanned_img_pdf = make_pdf_bytes([""], include_diagram=True)
        with patch.object(Config, "MISTRAL_API_KEY", None):
            r_live = client_a.post(
                "/api/kb/documents",
                data={"file": (io.BytesIO(scanned_img_pdf), "live_diagram.pdf")},
                content_type="multipart/form-data",
            )
        d_live = r_live.get_json()
        assert r_live.status_code == 201 and "vision_ai" in d_live["document"]["extraction_methods"], d_live
        r_live_search = client_a.post("/api/kb/search", json={"query": "VoiceMate RAG Flow ChromaDB"})
        assert r_live_search.get_json()["matches"], r_live_search.get_json()
        print("   PASS live Gemini Vision extracted & indexed diagram PDF")

    print("\nALL KNOWLEDGE BASE TESTS PASSED")


if __name__ == "__main__":
    try:
        run_tests()
    finally:
        rag_store.reset_vector_client()
        shutil.rmtree(TMP_DIR, ignore_errors=True)
