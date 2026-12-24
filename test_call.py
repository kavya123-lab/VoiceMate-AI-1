import base64
import io
import os
import shutil
import sys
import tempfile
import wave

import pymupdf as fitz

sys.stdout.reconfigure(encoding="utf-8")

from config import Config
import database
import rag_store

TMP_DIR = tempfile.mkdtemp(prefix="voicemate_step5_")
Config.DATABASE_PATH = os.path.join(TMP_DIR, "test.db")
Config.KB_UPLOAD_FOLDER = os.path.join(TMP_DIR, "kb_uploads")
Config.CHROMA_DIR = os.path.join(TMP_DIR, "chroma_db")
Config.UPLOAD_FOLDER = os.path.join(TMP_DIR, "uploads")

import ai_brain  # noqa: E402
import app as flask_app  # noqa: E402

database.init_db()
rag_store.reset_vector_client()


def valid_wav(audio):
    if not audio or audio.get("mime") != "audio/wav":
        return False
    raw = base64.b64decode(audio["base64"])
    with wave.open(io.BytesIO(raw), "rb") as w:
        secs = w.getnframes() / float(w.getframerate())
    return raw[:4] == b"RIFF" and secs > 0.3


def run_tests():
    # 1. Unit checks for goodbye detection across en/hi/gu without false positives
    print("1. Testing goodbye detection...")
    assert ai_brain.is_goodbye_intent("Goodbye, thank you") is True
    assert ai_brain.is_goodbye_intent("End the call please") is True
    assert ai_brain.is_goodbye_intent("अलविदा बाय") is True
    assert ai_brain.is_goodbye_intent("આવજો બાય") is True
    assert ai_brain.is_goodbye_intent("How do I cancel my subscription?") is False
    assert ai_brain.is_goodbye_intent("What is your goodbye policy?") is False
    print("   PASS goodbye detection")

    client = flask_app.app.test_client()

    # Upload a small company PDF for RAG during the call
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 72), "NovaTech Basic Plan costs $25 per month and includes 1000 minutes.")
    pdf_bytes = doc.tobytes()
    doc.close()
    assert client.post(
        "/api/kb/documents",
        data={"file": (io.BytesIO(pdf_bytes), "call_kb.pdf")},
        content_type="multipart/form-data",
    ).status_code == 201

    # 2. Start call validation & customer details storage
    print("2. Testing customer details validation & /api/call/start...")
    r_bad_cust = client.post("/api/call/start", json={
        "language": "en",
        "customer_name": "A",
        "customer_whatsapp": "9876543210",
    })
    assert r_bad_cust.status_code == 400 and r_bad_cust.get_json()["error"]["code"] == "invalid_customer_details", r_bad_cust.get_json()

    r_start = client.post("/api/call/start", json={
        "language": "en",
        "voice_output": True,
        "customer_name": "Aarav Patel",
        "customer_whatsapp": "+91 98765-43210",
    })
    d_start = r_start.get_json()
    assert r_start.status_code == 201 and d_start["success"] is True, d_start
    conv_id = d_start["conversation"]["id"]
    assert d_start["conversation"]["session_type"] == "call"
    assert d_start["conversation"]["call_status"] == "active"
    assert d_start["conversation"]["customer_name"] == "Aarav Patel"
    assert d_start["conversation"]["customer_whatsapp"] == "+919876543210"
    assert d_start["greeting_message"]["role"] == "assistant"
    assert valid_wav(d_start["audio"]), d_start.get("audio_error")
    print("   Greeting:", d_start["greeting_message"]["content"])

    # 3. Voice call turn using text + real WAV audio if test_en-IN.wav exists
    print("3. Running call turn (/api/call/turn) with RAG...")
    r_turn1 = client.post(
        "/api/call/turn",
        json={
            "conversation_id": conv_id,
            "language": "en",
            "text": "How much does the NovaTech Basic Plan cost?",
            "voice_output": True,
        },
    )
    d_turn1 = r_turn1.get_json()
    assert r_turn1.status_code == 200 and d_turn1["end_call"] is False, d_turn1
    assert d_turn1["rag"]["used"] is True
    assert "25" in d_turn1["assistant_message"]["content"]
    assert valid_wav(d_turn1["audio"]), d_turn1.get("audio_error")
    print("   Turn 1 AI:", d_turn1["assistant_message"]["content"])

    if os.path.exists("test_en-IN.wav"):
        print("4. Running real WAV audio call turn (Gnani STT + Sarvam + Gnani TTS)...")
        with open("test_en-IN.wav", "rb") as f:
            r_wav = client.post(
                "/api/call/turn",
                data={
                    "conversation_id": str(conv_id),
                    "language": "en",
                    "voice_output": "true",
                    "audio": (f, "test_en-IN.wav"),
                },
                content_type="multipart/form-data",
            )
        d_wav = r_wav.get_json()
        assert r_wav.status_code == 200, d_wav
        assert d_wav["user_message"]["input_type"] == "voice"
        assert valid_wav(d_wav["audio"]), d_wav.get("audio_error")
        print("   Heard:", d_wav["user_message"]["content"])
        print("   Replied:", d_wav["assistant_message"]["content"])

    # 5. Silence prompt check
    print("5. Testing silence check-in (/api/call/silence)...")
    r_sil = client.post("/api/call/silence", json={"language": "hi", "voice_output": False})
    d_sil = r_sil.get_json()
    assert r_sil.status_code == 200 and d_sil["text"]
    print("   Silence prompt (hi):", d_sil["text"])

    # 6. Goodbye turn auto-closes call with polite closing + TTS
    print("6. Testing voice goodbye turn auto-ends call...")
    r_bye = client.post(
        "/api/call/turn",
        json={
            "conversation_id": conv_id,
            "language": "en",
            "text": "That's all, goodbye!",
            "voice_output": True,
        },
    )
    d_bye = r_bye.get_json()
    assert r_bye.status_code == 200 and d_bye["end_call"] is True, d_bye
    assert d_bye["conversation"]["call_status"] == "ended"
    assert d_bye["conversation"]["ended_at"] is not None
    assert d_bye["conversation"]["summary"], d_bye["conversation"]
    assert d_bye["conversation"]["duration_seconds"] is not None
    assert valid_wav(d_bye["audio"]), d_bye.get("audio_error")
    print("   Closing:", d_bye["assistant_message"]["content"])
    print("   Auto-summary:", d_bye["conversation"]["summary"])

    # 7. Explicit /api/call/end on a fresh call
    print("7. Testing explicit /api/call/end...")
    r_s2 = client.post("/api/call/start", json={
        "language": "gu",
        "voice_output": False,
        "customer_name": "Kavya Shah",
        "customer_whatsapp": "+919898989898",
    })
    cid2 = r_s2.get_json()["conversation"]["id"]
    r_end = client.post(
        "/api/call/end",
        json={"conversation_id": cid2, "language": "gu", "speak_closing": True, "voice_output": False},
    )
    d_end = r_end.get_json()
    assert r_end.status_code == 200 and d_end["conversation"]["call_status"] == "ended"
    assert d_end["conversation"]["summary"]
    assert d_end["closing_message"]["content"]
    print("   Gujarati closing:", d_end["closing_message"]["content"])

    # 8. Transcript JSON, TXT export, and on-demand summary refresh
    print("8. Testing transcript export & summary refresh...")
    r_tr_json = client.get(f"/api/conversations/{conv_id}/transcript")
    d_tr = r_tr_json.get_json()
    assert r_tr_json.status_code == 200 and len(d_tr["messages"]) >= 5, d_tr
    assert d_tr["summary"]

    r_tr_txt = client.get(f"/api/conversations/{conv_id}/transcript?format=txt")
    assert r_tr_txt.status_code == 200 and "Summary:" in r_tr_txt.get_data(as_text=True)

    r_sum = client.post(f"/api/conversations/{conv_id}/summary")
    assert r_sum.status_code == 200 and r_sum.get_json()["summary"]
    print("   PASS transcript JSON/TXT and summary endpoint")

    print("\nALL STEP 5 & 6 CALLING / CONVERSATION TESTS PASSED")


if __name__ == "__main__":
    try:
        run_tests()
    finally:
        rag_store.reset_vector_client()
        shutil.rmtree(TMP_DIR, ignore_errors=True)
