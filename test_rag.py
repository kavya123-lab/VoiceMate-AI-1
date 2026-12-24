import io
import os
import shutil
import sys
import tempfile
from unittest.mock import patch

import pymupdf as fitz

sys.stdout.reconfigure(encoding="utf-8")

from config import Config
import database
import rag_store

TMP_DIR = tempfile.mkdtemp(prefix="voicemate_step3_")
Config.DATABASE_PATH = os.path.join(TMP_DIR, "test.db")
Config.KB_UPLOAD_FOLDER = os.path.join(TMP_DIR, "kb_uploads")
Config.CHROMA_DIR = os.path.join(TMP_DIR, "chroma_db")
Config.UPLOAD_FOLDER = os.path.join(TMP_DIR, "uploads")

import ai_brain  # noqa: E402
import app as flask_app  # noqa: E402

database.init_db()
rag_store.reset_vector_client()


def make_company_pdf():
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "NovaTech Cloud Services Catalog\n\n"
        "The NovaTech Starter Plan costs $19 per month and includes 500 voice minutes.\n"
        "The NovaTech Pro Plan costs $49 per month and includes 2,500 voice minutes and 24/7 phone support.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "NovaTech Refund and Cancellation Policy\n\n"
        "Customers may request a full refund within 14 days of their initial purchase.\n"
        "No partial refunds are issued after 14 days, and subscriptions can be cancelled anytime.",
    )
    raw = doc.tobytes()
    doc.close()
    return raw


def run_tests():
    client = flask_app.app.test_client()

    # Upload a company PDF
    pdf_bytes = make_company_pdf()
    r = client.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(pdf_bytes), "novatech_catalog.pdf")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 201, r.get_json()
    print("1. Uploaded test company PDF:", r.get_json()["document"]["filename"])

    # Unit check: follow-up retrieval enrichment & prompt injection
    with patch("ai_brain._post_to_llm") as mock_llm:
        mock_llm.return_value = {
            "choices": [{"message": {"content": "The NovaTech Pro Plan costs $49 per month."}}],
            "usage": {"total_tokens": 50},
        }
        res = ai_brain.generate_answer(
            "How much does it cost?",
            [{"role": "user", "content": "Tell me about the NovaTech Pro Plan."}],
            "en",
        )
        assert res["rag"]["used"] is True
        assert res["rag"]["sources"][0]["filename"] == "novatech_catalog.pdf"
        sent_system = mock_llm.call_args[0][0]["messages"][0]["content"]
        assert "[Company Knowledge Base]" in sent_system
        assert "$49 per month" in sent_system
    print("2. Unit check: follow-up retrieval + RAG prompt injection OK")

    # Live Sarvam LLM + ChromaDB end-to-end checks via /api/chat
    print("3. Live RAG test: Company pricing question...")
    r1 = client.post(
        "/api/chat",
        json={"text": "How much does the NovaTech Pro Plan cost?", "language": "en", "voice_output": False},
    )
    d1 = r1.get_json()
    assert r1.status_code == 200 and d1["rag"]["used"] is True, d1
    ans1 = d1["assistant_message"]["content"]
    print("   AI:", ans1)
    assert "49" in ans1, ans1
    conv_id = d1["conversation"]["id"]

    print("4. Live RAG test: Follow-up question in same conversation...")
    r2 = client.post(
        "/api/chat",
        json={"text": "What about refunds?", "language": "en", "voice_output": False, "conversation_id": conv_id},
    )
    d2 = r2.get_json()
    assert r2.status_code == 200 and d2["rag"]["used"] is True, d2
    ans2 = d2["assistant_message"]["content"]
    print("   AI:", ans2)
    assert "14" in ans2, ans2

    print("5. Live RAG test: Unavailable company detail triggers strict fallback...")
    r3 = client.post(
        "/api/chat",
        json={"text": "What is NovaTech's office address in Tokyo and CEO phone number?", "language": "en", "voice_output": False},
    )
    d3 = r3.get_json()
    assert r3.status_code == 200, d3
    ans3 = d3["assistant_message"]["content"]
    print("   AI:", ans3)
    assert "don't have that information" in ans3.lower() or "do not have that information" in ans3.lower(), ans3

    print("6. Live RAG test: General knowledge question answered directly...")
    r4 = client.post(
        "/api/chat",
        json={"text": "What is photosynthesis?", "language": "en", "voice_output": False},
    )
    d4 = r4.get_json()
    assert r4.status_code == 200 and d4["rag"]["used"] is False, d4
    ans4 = d4["assistant_message"]["content"]
    print("   AI:", ans4)
    assert "sunlight" in ans4.lower() or "light" in ans4.lower() or "plant" in ans4.lower(), ans4

    print("7. Live RAG test: Cross-lingual Hindi company query...")
    r5 = client.post(
        "/api/chat",
        json={"text": "रिफंड पॉलिसी कितने दिन की है?", "language": "hi", "voice_output": False},
    )
    d5 = r5.get_json()
    assert r5.status_code == 200 and d5["rag"]["used"] is True, d5
    ans5 = d5["assistant_message"]["content"]
    print("   AI:", ans5)
    assert "14" in ans5 or "१४" in ans5, ans5

    print("\nALL STEP 3 RAG INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    try:
        run_tests()
    finally:
        rag_store.reset_vector_client()
        shutil.rmtree(TMP_DIR, ignore_errors=True)
