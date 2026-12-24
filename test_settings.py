import base64
import io
import os
import shutil
import sys
import tempfile
import wave

sys.stdout.reconfigure(encoding="utf-8")

from config import Config
import database
import rag_store

TMP_DIR = tempfile.mkdtemp(prefix="voicemate_step4_")
Config.DATABASE_PATH = os.path.join(TMP_DIR, "test.db")
Config.KB_UPLOAD_FOLDER = os.path.join(TMP_DIR, "kb_uploads")
Config.CHROMA_DIR = os.path.join(TMP_DIR, "chroma_db")
Config.UPLOAD_FOLDER = os.path.join(TMP_DIR, "uploads")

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
    client_a = flask_app.app.test_client()
    client_b = flask_app.app.test_client()

    print("1. Checking default global settings...")
    r = client_a.get("/api/settings")
    s = r.get_json()["settings"]
    assert r.status_code == 200 and s["company_name"] == "VoiceMate"
    print("   PASS defaults:", s["company_name"], "/", s["agent_name"])

    print("2. Updating settings from client A and reading from client B...")
    r_bad = client_a.put("/api/settings", json={"default_language": "fr"})
    assert r_bad.status_code == 400 and r_bad.get_json()["error"]["code"] == "unsupported_language"

    r_upd = client_a.put("/api/settings", json={
        "company_name": "Acme Robotics",
        "agent_name": "Maya",
        "system_prompt": "Always greet politely and mention our company name when asked who you are.",
        "welcome_message": "Hello! Welcome to {company_name}. I am {agent_name}, how may I assist you?",
        "fallback_message": "Sorry, I don't have that information. Could you please ask something else?",
        "default_language": "en",
    })
    assert r_upd.status_code == 200

    # Verify client B and /api/config reflect the global company configuration
    s_b = client_b.get("/api/settings").get_json()["settings"]
    cfg_b = client_b.get("/api/config").get_json()
    assert s_b["company_name"] == "Acme Robotics" and s_b["agent_name"] == "Maya"
    assert cfg_b["agent"]["company_name"] == "Acme Robotics"
    print("   PASS cross-session settings sync")

    print("3. Testing English greeting with voice synthesis...")
    g_en = client_b.post("/api/greeting", json={"language": "en", "voice_output": True})
    dg_en = g_en.get_json()
    assert g_en.status_code == 200
    assert "Acme Robotics" in dg_en["text"] and "Maya" in dg_en["text"]
    assert valid_wav(dg_en["audio"]), dg_en.get("audio_error")
    print("   EN Greeting:", dg_en["text"])

    print("4. Testing localized Hindi & Gujarati greetings...")
    g_hi = client_b.post("/api/greeting", json={"language": "hi", "voice_output": False}).get_json()
    g_gu = client_b.post("/api/greeting", json={"language": "gu", "voice_output": False}).get_json()
    print("   HI Greeting:", g_hi["text"])
    print("   GU Greeting:", g_gu["text"])
    assert g_hi["text"] and g_gu["text"]

    print("5. Testing chat persona reflects updated company/agent settings...")
    c = client_b.post("/api/chat", json={"text": "Who are you and which company do you work for?", "language": "en", "voice_output": False})
    ans = c.get_json()["assistant_message"]["content"]
    print("   AI:", ans)
    assert "Maya" in ans or "Acme Robotics" in ans, ans

    print("6. Testing reset to defaults...")
    r_rst = client_a.post("/api/settings/reset")
    assert r_rst.status_code == 200 and r_rst.get_json()["settings"]["company_name"] == "VoiceMate"
    print("   PASS settings reset")

    print("\nALL STEP 4 SETTINGS & GREETING TESTS PASSED")


if __name__ == "__main__":
    try:
        run_tests()
    finally:
        rag_store.reset_vector_client()
        shutil.rmtree(TMP_DIR, ignore_errors=True)
