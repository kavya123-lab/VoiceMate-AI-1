import io
import json
import os
import shutil
import sys
import tempfile
import wave
from unittest.mock import MagicMock, patch

import pymupdf as fitz

sys.stdout.reconfigure(encoding="utf-8")

from config import Config
import database
import rag_store

TMP_DIR = tempfile.mkdtemp(prefix="voicemate_handoff_")
Config.DATABASE_PATH = os.path.join(TMP_DIR, "test.db")
Config.KB_UPLOAD_FOLDER = os.path.join(TMP_DIR, "kb_uploads")
Config.CHROMA_DIR = os.path.join(TMP_DIR, "chroma_db")
Config.UPLOAD_FOLDER = os.path.join(TMP_DIR, "uploads")

import ai_brain  # noqa: E402
import app as flask_app  # noqa: E402

database.init_db()
rag_store.reset_vector_client()


def _make_wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 8000)  # 0.5s dummy audio
    return buf.getvalue()


def _make_wa_resp():
    resp = MagicMock()
    resp.status_code = 200
    resp.ok = True
    resp.json.return_value = {"messaging_product": "whatsapp", "messages": [{"id": "wamid.HANDOFF_OK"}]}
    return resp


def run_tests():
    orig_token = Config.WHATSAPP_ACCESS_TOKEN
    orig_phone_id = Config.WHATSAPP_PHONE_NUMBER_ID

    try:
        # 1. Unit tests: relevance & confidence gating
        print("1. Testing handoff relevance & confidence checks...")
        cfg = {"company_name": "Acme Cloud", "fallback_message": "Sorry, I don't have that information. Could you please ask something else?"}

        # General knowledge answered directly -> NO handoff
        ev_gen = ai_brain.evaluate_handoff_need(
            "What is photosynthesis?",
            "Photosynthesis is how plants turn sunlight into energy.",
            [], True, "en", cfg,
        )
        assert ev_gen["needed"] is False, ev_gen

        # Unrelated off-topic question even with fallback -> NO handoff (relevance gate)
        ev_unrelated = ai_brain.evaluate_handoff_need(
            "What is the weather in Tokyo today?",
            "Sorry, I don't have that information. Could you please ask something else?",
            [], True, "en", cfg,
        )
        assert ev_unrelated["needed"] is False and ev_unrelated["relevant"] is False, ev_unrelated

        # Relevant company question missing from KB -> handoff needed
        ev_kb_miss = ai_brain.evaluate_handoff_need(
            "What is your cancellation fee for Enterprise plans?",
            "Sorry, I don't have that information. Could you please ask something else?",
            [], True, "en", cfg,
        )
        assert ev_kb_miss["needed"] is True and ev_kb_miss["reason"] == "kb_unavailable", ev_kb_miss

        # Weak KB chunk below confidence threshold + uncertain answer -> handoff needed
        ev_low_conf = ai_brain.evaluate_handoff_need(
            "Do you provide weekend SLA guarantees?",
            "I'm not sure about weekend SLA guarantees based on our documents.",
            [{"filename": "faq.pdf", "page": 1, "similarity": 0.37}],
            True, "en", cfg,
        )
        assert ev_low_conf["needed"] is True and ev_low_conf["reason"] == "low_confidence", ev_low_conf

        # High confidence KB hit answered clearly -> NO handoff
        ev_kb_ok = ai_brain.evaluate_handoff_need(
            "How much is Starter plan?",
            "The Acme Cloud Starter plan costs $19 per month.",
            [{"filename": "faq.pdf", "page": 1, "similarity": 0.81}],
            True, "en", cfg,
        )
        assert ev_kb_ok["needed"] is False, ev_kb_ok

        # Explicit manager request -> handoff needed immediately
        ev_req = ai_brain.evaluate_handoff_need(
            "Please connect me to a human manager.",
            "Sure.",
            [], True, "en", cfg,
        )
        assert ev_req["needed"] is True and ev_req["reason"] == "customer_requested_manager", ev_req
        print("   PASS relevance & confidence gating")

        # Separate Flask test clients represent two independent browsers (Customer & Manager)
        customer = flask_app.app.test_client()
        manager = flask_app.app.test_client()

        # Verify /manager page renders
        assert manager.get("/manager").status_code == 200

        # Upload small company PDF
        doc = fitz.open()
        p = doc.new_page()
        p.insert_text((72, 72), "Acme Cloud Starter Plan costs $19 per month and includes 500 minutes.")
        pdf_bytes = doc.tobytes()
        doc.close()
        r_kb = customer.post(
            "/api/kb/documents?sync=1",
            data={"file": (io.BytesIO(pdf_bytes), "acme_pricing.pdf")},
            content_type="multipart/form-data",
        )
        assert r_kb.status_code in (200, 201), r_kb.get_json()

        # 2. Customer starts call
        print("2. Testing customer call + KB hit vs unrelated vs handoff...")
        r_start = customer.post("/api/call/start", json={
            "language": "en",
            "voice_output": False,
            "customer_name": "Neha Joshi",
            "customer_whatsapp": "+919876543210",
        })
        assert r_start.status_code in (200, 201)
        conv_id = r_start.get_json()["conversation"]["id"]

        # Turn A: KB question answered cleanly (mock Sarvam _ask_llm to avoid external network dependency)
        with patch.object(ai_brain, "_ask_llm", return_value=("Acme Cloud Starter Plan costs $19 per month.", {})):
            r_turn_kb = customer.post("/api/call/turn", json={
                "conversation_id": conv_id,
                "text": "How much does Starter Plan cost?",
                "language": "en",
                "voice_output": False,
            })
        assert r_turn_kb.status_code == 200
        assert r_turn_kb.get_json()["handoff"] is None

        # Turn B: Unrelated off-topic question -> must NOT trigger handoff even if fallback returned
        with patch.object(ai_brain, "_ask_llm", return_value=("Sorry, I don't have that information. Could you please ask something else?", {})):
            r_turn_off = customer.post("/api/call/turn", json={
                "conversation_id": conv_id,
                "text": "Who won the cricket world cup in 1996?",
                "language": "en",
                "voice_output": False,
            })
        assert r_turn_off.status_code == 200
        assert r_turn_off.get_json()["handoff"] is None

        # Turn C: Missing company info -> MUST create manager handoff request
        with patch.object(ai_brain, "_ask_llm", return_value=("Sorry, I don't have that information. Could you please ask something else?", {})):
            r_turn_ho = customer.post("/api/call/turn", json={
                "conversation_id": conv_id,
                "text": "What is your refund policy for custom enterprise contracts?",
                "language": "en",
                "voice_output": False,
            })
        assert r_turn_ho.status_code == 200
        ho_data = r_turn_ho.get_json()
        assert ho_data["handoff_created"] is True
        handoff_id = ho_data["handoff"]["id"]
        assert ho_data["handoff"]["status"] == "pending"
        assert ho_data["handoff"]["customer_name"] == "Neha Joshi"
        assert ho_data["handoff"]["customer_whatsapp"] == "+919876543210"
        print("   PASS automatic handoff raised only for relevant unavailable info")

        # 3. Manager accepts from separate browser & AI is paused
        print("3. Testing cross-browser manager accept & AI pause...")
        r_list = manager.get("/api/handoffs?status=pending")
        assert r_list.status_code == 200
        assert any(h["id"] == handoff_id for h in r_list.get_json()["handoffs"])

        r_accept = manager.post(f"/api/handoffs/{handoff_id}/accept", json={"manager_name": "Alex"})
        assert r_accept.status_code == 200
        acc_json = r_accept.get_json()
        assert acc_json["handoff"]["status"] == "accepted"
        assert acc_json["conversation"]["ai_paused"] is True

        # Customer sends next turn -> AI MUST stay paused (generate_answer must NOT be called)
        with patch.object(flask_app, "generate_answer", side_effect=AssertionError("AI must be paused during takeover!")):
            r_turn_paused = customer.post("/api/call/turn", json={
                "conversation_id": conv_id,
                "text": "Hello Alex, can we get 30 days refund terms?",
                "language": "en",
                "voice_output": False,
            })
        assert r_turn_paused.status_code == 200
        paused_json = r_turn_paused.get_json()
        assert paused_json["ai_paused"] is True
        assert paused_json["assistant_message"] is None
        print("   PASS AI paused cleanly during manager takeover")

        # 4. Browser-to-browser WebRTC signaling & audio clip exchange
        print("4. Testing browser-to-browser signaling & voice clip relay...")
        r_sig_offer = manager.post(f"/api/handoffs/{handoff_id}/signal", json={
            "sender_role": "manager",
            "signal_type": "offer",
            "payload": {"type": "offer", "sdp": "v=0-mock-offer"},
        })
        assert r_sig_offer.status_code == 200

        r_cust_live = customer.get(f"/api/conversations/{conv_id}/live?after_msg_id=0&after_signal_id=0")
        assert r_cust_live.status_code == 200
        cust_live = r_cust_live.get_json()
        assert len(cust_live["signals"]) == 1
        assert json.loads(cust_live["signals"][0]["payload"])["type"] == "offer"

        r_sig_ans = customer.post(f"/api/handoffs/{handoff_id}/signal", json={
            "sender_role": "customer",
            "signal_type": "answer",
            "payload": {"type": "answer", "sdp": "v=0-mock-answer"},
        })
        assert r_sig_ans.status_code == 200

        r_mgr_poll = manager.get(f"/api/handoffs/{handoff_id}?after_msg_id=0&after_signal_id=0")
        mgr_sigs = r_mgr_poll.get_json()["signals"]
        assert len(mgr_sigs) == 1 and json.loads(mgr_sigs[0]["payload"])["type"] == "answer"
        assert any("30 days refund terms" in m["content"] for m in r_mgr_poll.get_json()["messages"])

        wav_bytes = _make_wav_bytes()
        with patch.object(flask_app, "transcribe_audio", return_value={"text": "Yes, I can approve 30 days.", "language": "en"}):
            r_mgr_voice = manager.post(
                f"/api/handoffs/{handoff_id}/message",
                data={
                    "audio": (io.BytesIO(wav_bytes), "manager_reply.wav"),
                    "manager_name": "Alex",
                    "voice_output": "true",
                },
                content_type="multipart/form-data",
            )
        assert r_mgr_voice.status_code == 200, r_mgr_voice.get_json()
        audio_url = r_mgr_voice.get_json()["audio_url"]
        assert audio_url
        assert customer.get(audio_url).data == wav_bytes
        print("   PASS browser-to-browser signaling & voice clip delivery")

        # 5. Manager ends conversation -> ends call, sends WhatsApp follow-up once (deduplicated)
        print("5. Testing manager resolve -> end call + deduplicated WhatsApp follow-up...")
        Config.WHATSAPP_ACCESS_TOKEN = "EAAG_MOCK_TOKEN"
        Config.WHATSAPP_PHONE_NUMBER_ID = "999888777"
        mock_wa = MagicMock(return_value=_make_wa_resp())
        with patch.object(flask_app, "summarize_conversation", return_value="Manager Alex approved 30-day enterprise refund terms."), \
             patch("whatsapp_service.requests.post", mock_wa):
            r_res = manager.post(f"/api/handoffs/{handoff_id}/resolve", json={"end_call": True})
            assert r_res.status_code == 200, r_res.get_json()
            res_json = r_res.get_json()
            assert res_json["handoff"]["status"] == "resolved"
            assert res_json["conversation"]["call_status"] == "ended"
            assert res_json["whatsapp"]["status"] == "sent"
            assert mock_wa.call_count == 1

            # Customer browser calling /api/call/end afterwards must NOT send duplicate WhatsApp
            r_dup_end = customer.post("/api/call/end", json={"conversation_id": conv_id, "speak_closing": False})
            assert r_dup_end.status_code == 200
            assert r_dup_end.get_json()["whatsapp"]["duplicate"] is True
            assert mock_wa.call_count == 1
        print("   PASS resolve ends call & prevents duplicate WhatsApp follow-up")

        # 6. No manager available -> keep request pending and inform customer politely
        print("6. Testing no-manager-available pending preservation & closing notice...")
        r_start2 = customer.post("/api/call/start", json={
            "language": "en",
            "voice_output": False,
            "customer_name": "Sonia Roy",
            "customer_whatsapp": "+919811122334",
        })
        assert r_start2.status_code in (200, 201)
        conv2_id = r_start2.get_json()["conversation"]["id"]

        with patch.object(ai_brain, "_ask_llm", return_value=("Sorry, I don't have that information. Could you please ask something else?", {})):
            r_turn2 = customer.post("/api/call/turn", json={
                "conversation_id": conv2_id,
                "text": "What is your custom OEM licensing price?",
                "language": "en",
                "voice_output": False,
            })
        assert r_turn2.status_code == 200
        ho2_id = r_turn2.get_json()["handoff"]["id"]

        mock_wa2 = MagicMock(return_value=_make_wa_resp())
        with patch.object(flask_app, "summarize_conversation", return_value="Asked about OEM licensing; handoff pending."), \
             patch("whatsapp_service.requests.post", mock_wa2):
            r_end2 = customer.post("/api/call/end", json={
                "conversation_id": conv2_id,
                "language": "en",
                "speak_closing": True,
                "voice_output": False,
            })
        assert r_end2.status_code == 200
        end2_json = r_end2.get_json()
        assert "pending" in end2_json["closing_message"]["content"].lower()
        assert end2_json["pending_handoff"]["status"] == "pending"
        assert end2_json["whatsapp"]["status"] == "sent"
        assert mock_wa2.call_count == 1
        pending_list = manager.get("/api/handoffs?status=pending").get_json()["handoffs"]
        assert any(h["id"] == ho2_id and h["status"] == "pending" for h in pending_list)
        print("   PASS pending handoff kept & customer informed when no manager available")

        # 7. Existing features preserved (history, stats keys, KB, settings, transcript)
        print("7. Testing existing history, stats, KB, settings, and transcript export...")
        r_convs = customer.get("/api/conversations")
        assert r_convs.status_code == 200
        assert len(r_convs.get_json()["conversations"]) >= 2

        r_stats = customer.get("/api/stats")
        assert r_stats.status_code == 200
        assert set(r_stats.get_json()["stats"].keys()) == {"conversations", "questions", "voice_questions"}

        r_kb_list = customer.get("/api/kb/documents")
        assert r_kb_list.status_code == 200
        assert len(r_kb_list.get_json()["documents"]) == 1

        r_settings = customer.get("/api/settings")
        assert r_settings.status_code == 200 and r_settings.get_json()["settings"]["company_name"]

        r_txt = customer.get(f"/api/conversations/{conv_id}/transcript?format=txt")
        assert r_txt.status_code == 200 and "Neha Joshi" or "Summary" in r_txt.get_data(as_text=True)
        print("   PASS existing history, stats, KB, settings, and transcript preserved")

        print("\nALL MANAGER HANDOFF & SAFETY TESTS PASSED!")
    finally:
        Config.WHATSAPP_ACCESS_TOKEN = orig_token
        Config.WHATSAPP_PHONE_NUMBER_ID = orig_phone_id
        rag_store.reset_vector_client()
        shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
