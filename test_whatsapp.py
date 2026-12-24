import os
import shutil
import sys
import tempfile
from unittest.mock import MagicMock, patch

sys.stdout.reconfigure(encoding="utf-8")

from config import Config
import database
import rag_store

TMP_DIR = tempfile.mkdtemp(prefix="voicemate_whatsapp_")
Config.DATABASE_PATH = os.path.join(TMP_DIR, "test.db")
Config.KB_UPLOAD_FOLDER = os.path.join(TMP_DIR, "kb_uploads")
Config.CHROMA_DIR = os.path.join(TMP_DIR, "chroma_db")
Config.UPLOAD_FOLDER = os.path.join(TMP_DIR, "uploads")

import app as flask_app  # noqa: E402
import whatsapp_service  # noqa: E402

database.init_db()
rag_store.reset_vector_client()


def _make_mock_response(status_code=200, json_data=None, text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.text = text
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def run_tests():
    client = flask_app.app.test_client()

    # Preserve original WhatsApp config and restore after tests
    orig_token = Config.WHATSAPP_ACCESS_TOKEN
    orig_phone_id = Config.WHATSAPP_PHONE_NUMBER_ID
    orig_sender = Config.WHATSAPP_TEST_SENDER

    try:
        # 1. Missing Meta credentials saves failed status without breaking /api/call/end
        print("1. Testing missing Meta credentials fallback...")
        Config.WHATSAPP_ACCESS_TOKEN = ""
        Config.WHATSAPP_PHONE_NUMBER_ID = ""

        r_start = client.post("/api/call/start", json={
            "language": "en",
            "speak_greeting": False,
            "voice_output": False,
            "customer_name": "Aarav Patel",
            "customer_whatsapp": "+91 98765 43210",
        })
        assert r_start.status_code in (200, 201), f"call/start failed: {r_start.status_code} {r_start.get_json()}"
        conv1_id = r_start.get_json()["conversation"]["id"]

        with patch.object(flask_app, "summarize_conversation", return_value="Asked about pricing."):
            r_end = client.post("/api/call/end", json={
                "conversation_id": conv1_id,
                "language": "en",
                "speak_closing": False,
                "voice_output": False,
            })
        assert r_end.status_code == 200, f"call/end must succeed even without WA creds: {r_end.get_json()}"
        data_end = r_end.get_json()
        assert data_end["success"] is True
        assert data_end["conversation"]["call_status"] == "ended"
        assert data_end["whatsapp"]["status"] == "failed"
        assert data_end["whatsapp"]["error"]

        r_log = client.get(f"/api/conversations/{conv1_id}/whatsapp")
        assert r_log.status_code == 200
        log1 = r_log.get_json()["whatsapp"]
        assert log1 is not None
        assert log1["status"] == "failed"
        assert log1["recipient_number"] == "+919876543210"
        print("   PASS missing credentials non-blocking failure")

        # 2. Mocked Meta Cloud API 200 OK sends follow-up with summary & prevents duplicates
        print("2. Testing Meta Cloud API 200 OK + deduplication...")
        Config.WHATSAPP_ACCESS_TOKEN = "EAAG_SECRET_TEST_TOKEN_DO_NOT_LEAK"
        Config.WHATSAPP_PHONE_NUMBER_ID = "123456789012345"
        Config.WHATSAPP_TEST_SENDER = "+1 555 170 4322"

        r_start2 = client.post("/api/call/start", json={
            "language": "en",
            "speak_greeting": False,
            "voice_output": False,
            "customer_name": "Priya Shah",
            "customer_whatsapp": "+14155552671",
        })
        assert r_start2.status_code in (200, 201)
        conv2_id = r_start2.get_json()["conversation"]["id"]

        mock_post = MagicMock(return_value=_make_mock_response(
            200,
            {"messaging_product": "whatsapp", "messages": [{"id": "wamid.HBgLMTE0MTU1NTU="}]},
        ))
        with patch.object(flask_app, "summarize_conversation", return_value="Confirmed Pro Plan pricing and onboarding steps."), \
             patch("whatsapp_service.requests.post", mock_post):
            r_end2 = client.post("/api/call/end", json={
                "conversation_id": conv2_id,
                "language": "en",
                "speak_closing": False,
                "voice_output": False,
            })
            assert r_end2.status_code == 200
            wa2 = r_end2.get_json()["whatsapp"]
            assert wa2["status"] == "sent", wa2
            assert wa2["duplicate"] is False
            assert wa2["provider_msg_id"] == "wamid.HBgLMTE0MTU1NTU="

            # Verify Meta API payload (digits without '+') and summary inclusion
            assert mock_post.call_count == 1
            call_args, call_kwargs = mock_post.call_args
            assert f"/{Config.WHATSAPP_PHONE_NUMBER_ID}/messages" in call_args[0]
            assert call_kwargs["headers"]["Authorization"] == f"Bearer {Config.WHATSAPP_ACCESS_TOKEN}"
            payload = call_kwargs["json"]
            assert payload["to"] == "14155552671"
            assert "Priya Shah" in payload["text"]["body"]
            assert "Confirmed Pro Plan pricing and onboarding steps." in payload["text"]["body"]

            # Duplicate /api/call/end call must NOT send a second WhatsApp message
            r_end2_dup = client.post("/api/call/end", json={
                "conversation_id": conv2_id,
                "language": "en",
                "speak_closing": False,
                "voice_output": False,
            })
            assert r_end2_dup.status_code == 200
            wa2_dup = r_end2_dup.get_json()["whatsapp"]
            assert wa2_dup["status"] == "sent"
            assert wa2_dup["duplicate"] is True
            assert mock_post.call_count == 1
        print("   PASS Meta Cloud API 200 OK + deduplication on repeat end")

        # 3. Auto-end on goodbye (/api/call/turn) sends once, and subsequent /api/call/end deduplicates
        print("3. Testing goodbye /api/call/turn -> WhatsApp follow-up + dedup...")
        r_start3 = client.post("/api/call/start", json={
            "language": "en",
            "speak_greeting": False,
            "voice_output": False,
            "customer_name": "Rohan Mehta",
            "customer_whatsapp": "+919820012345",
        })
        conv3_id = r_start3.get_json()["conversation"]["id"]

        mock_post_turn = MagicMock(return_value=_make_mock_response(
            200,
            {"messaging_product": "whatsapp", "messages": [{"id": "wamid.GOODBYE_TURN_1"}]},
        ))
        with patch.object(flask_app, "generate_answer", return_value=("General reply", [])), \
             patch.object(flask_app, "summarize_conversation", return_value="Short goodbye call."), \
             patch("whatsapp_service.requests.post", mock_post_turn):
            r_turn = client.post("/api/call/turn", json={
                "conversation_id": conv3_id,
                "text": "Goodbye, thank you!",
                "language": "en",
                "voice_output": False,
            })
            assert r_turn.status_code == 200, r_turn.get_json()
            turn_data = r_turn.get_json()
            assert turn_data["end_call"] is True
            assert turn_data["whatsapp"]["status"] == "sent"
            assert turn_data["whatsapp"]["duplicate"] is False
            assert mock_post_turn.call_count == 1

            # If client also hits /api/call/end afterwards, it must not send again
            r_end3 = client.post("/api/call/end", json={
                "conversation_id": conv3_id,
                "language": "en",
                "speak_closing": False,
                "voice_output": False,
            })
            assert r_end3.status_code == 200
            assert r_end3.get_json()["whatsapp"]["duplicate"] is True
            assert mock_post_turn.call_count == 1
        print("   PASS goodbye turn + deduplication")

        # 4. Failed Meta API (401 / 500 / timeout) saves error cleanly without breaking call
        print("4. Testing Meta API 401/timeout error handling...")
        r_start4 = client.post("/api/call/start", json={
            "language": "en",
            "speak_greeting": False,
            "voice_output": False,
            "customer_name": "Meera Nair",
            "customer_whatsapp": "+919900011223",
        })
        conv4_id = r_start4.get_json()["conversation"]["id"]

        mock_post_err = MagicMock(return_value=_make_mock_response(
            401,
            {"error": {"message": "Invalid OAuth access token.", "code": 190}},
            text="Invalid OAuth access token.",
        ))
        with patch.object(flask_app, "summarize_conversation", return_value="Support inquiry."), \
             patch("whatsapp_service.requests.post", mock_post_err):
            r_end4 = client.post("/api/call/end", json={
                "conversation_id": conv4_id,
                "language": "en",
                "speak_closing": False,
                "voice_output": False,
            })
            assert r_end4.status_code == 200
            wa4 = r_end4.get_json()["whatsapp"]
            assert wa4["status"] == "failed"
            assert "190" in wa4["error"] or "Invalid OAuth access token" in wa4["error"]

        log4 = client.get(f"/api/conversations/{conv4_id}/whatsapp").get_json()["whatsapp"]
        assert log4["status"] == "failed"
        assert log4["error_message"]
        print("   PASS Meta API error saved cleanly")

        # 5. Security: never leak Meta tokens in HTML, JS, /api/config, or /api/whatsapp/status
        print("5. Testing no token exposure on frontend or status endpoints...")
        secret = Config.WHATSAPP_ACCESS_TOKEN
        phone_id = Config.WHATSAPP_PHONE_NUMBER_ID

        r_status = client.get("/api/whatsapp/status")
        assert r_status.status_code == 200
        status_json = r_status.get_json()
        assert status_json["configured"] is True
        assert status_json["sender"] == Config.WHATSAPP_TEST_SENDER
        assert secret not in str(status_json)
        assert phone_id not in str(status_json)

        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        assert secret not in r_cfg.get_data(as_text=True)

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert secret not in r_home.get_data(as_text=True)

        with open(os.path.join(os.path.dirname(__file__), "static", "script.js"), encoding="utf-8") as f:
            js_src = f.read()
        assert "WHATSAPP_ACCESS_TOKEN" not in js_src
        assert "WHATSAPP_PHONE_NUMBER_ID" not in js_src
        print("   PASS no Meta token exposure")

        print("\nALL WHATSAPP PHASE 2 TESTS PASSED!")
    finally:
        Config.WHATSAPP_ACCESS_TOKEN = orig_token
        Config.WHATSAPP_PHONE_NUMBER_ID = orig_phone_id
        Config.WHATSAPP_TEST_SENDER = orig_sender
        shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
