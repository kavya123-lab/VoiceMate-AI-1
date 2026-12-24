import audioop
import base64
import io
import json
import logging
import os
import re
import threading
import time
import uuid
import wave
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import wraps

from flask import Flask, Response, g, jsonify, render_template, request
from jinja2 import TemplateNotFound
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

import database
import rag_store
import whatsapp_service
from ai_brain import (
    AIError,
    append_followup_prompt,
    build_affirmative_continuation_message,
    build_closing_message,
    build_followup_ack_message,
    build_handoff_notice,
    build_pending_handoff_closing_note,
    build_silence_prompt,
    build_welcome_message,
    detect_text_language,
    generate_answer,
    is_affirmative_continuation,
    is_followup_ack_only,
    is_goodbye_intent,
    is_negative_followup,
    summarize_conversation,
)
from config import Config, get_language, get_tts_voice, validate_config
from pdf_processor import PDFError
from stt import STTError, transcribe_audio
from tts import TTSError, synthesize_speech

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("voicemate")

# ---------- Start-up: fail early with a clear message if something is missing ----------
validate_config()
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(Config.KB_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(Config.CHROMA_DIR, exist_ok=True)
database.init_db()
rag_store.cleanup_orphan_temp_pdfs()
threading.Thread(target=rag_store.warmup, daemon=True).start()

app = Flask(__name__)
# Render sits in front of the app. This lets Flask see the real visitor IP and that the page is https.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.config["SECRET_KEY"] = Config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH   # Flask rejects bigger uploads
app.json.ensure_ascii = False   # send Hindi/Gujarati as real characters, not \u escapes


# =====================================================================
# Errors: one consistent JSON shape for every failure
# =====================================================================
class ApiError(Exception):
    """An error raised by our own route code."""

    def __init__(self, message, code, status=None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


# Errors caused by what the user sent (HTTP 400)
USER_ERROR_CODES = {
    "unsupported_language", "empty_audio", "too_short", "too_long", "bad_format",
    "invalid_audio", "bad_sample_rate", "no_file", "empty_question", "empty_text",
    "bad_request", "no_speech", "invalid_pdf", "empty_pdf", "encrypted_pdf",
    "invalid_url", "empty_website", "crawl_failed",
    "invalid_customer_details", "bad_handoff_state",
}


def status_for(code):
    """Pick the HTTP status for one of our error codes."""
    if code == "not_found":
        return 404
    if code == "rate_limit":
        return 429
    if code == "timeout":
        return 504
    if code == "too_large":
        return 413
    if code in USER_ERROR_CODES:
        return 400
    return 502   # a problem with an outside service (Gnani, Sarvam)


def error_response(message, code, status=None):
    body = {"success": False, "error": {"code": code, "message": message}}
    return jsonify(body), (status or status_for(code))


@app.errorhandler(ApiError)
def handle_api_error(e):
    return error_response(e.message, e.code, e.status)


@app.errorhandler(STTError)
@app.errorhandler(AIError)
@app.errorhandler(TTSError)
@app.errorhandler(PDFError)
def handle_service_error(e):
    # These carry friendly messages written in stt.py, ai_brain.py, tts.py and pdf_processor.py
    return error_response(e.message, e.code)


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(e):
    return error_response("That file is too large.", "too_large", 413)


@app.errorhandler(Exception)
def handle_unexpected(e):
    if isinstance(e, HTTPException):
        if request.path.startswith("/api/"):
            return error_response(e.description, "http_error", e.code)
        return e
    logger.exception("Unexpected error")   # full details go to the log, not to the user
    return error_response("Something went wrong on the server. Please try again.", "server_error", 500)


# =====================================================================
# Who is this browser? (a random private id in a cookie: no login needed)
# =====================================================================
CLIENT_COOKIE = "voicemate_client"
CLIENT_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


@app.before_request
def identify_client():
    cookie_value = request.cookies.get(CLIENT_COOKIE, "")
    if CLIENT_ID_PATTERN.match(cookie_value):
        g.client_id = cookie_value
        g.new_client = False
    else:
        g.client_id = uuid.uuid4().hex
        g.new_client = True


@app.after_request
def remember_client(response):
    if getattr(g, "new_client", False):
        response.set_cookie(
            CLIENT_COOKIE,
            g.client_id,
            max_age=60 * 60 * 24 * 365,   # one year
            httponly=True,                # JavaScript cannot read it
            samesite="Lax",
            secure=request.is_secure,     # True automatically on https (works because of ProxyFix)
        )
    return response


# =====================================================================
# Small helpers
# =====================================================================
def get_json_body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def parse_language(raw, allow_auto=False):
    if allow_auto and raw in (None, "", "auto"):
        return "auto"
    lang = raw or Config.DEFAULT_LANGUAGE
    if not isinstance(lang, str) or get_language(lang) is None:
        supported = ", ".join(Config.LANGUAGES)
        raise ApiError(
            f"Language '{lang}' is not supported. Choose one of: {supported}.",
            "unsupported_language",
        )
    return lang


def parse_conversation_id(raw):
    if raw in (None, "", "null"):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ApiError("Invalid conversation id.", "bad_request", 400)


def parse_bool(raw):
    return raw is True or str(raw).strip().lower() in ("1", "true", "yes", "on")


def audio_payload(wav_bytes):
    """Generated speech travels inside the JSON as base64 text (it is never saved)."""
    return {"mime": "audio/wav", "base64": base64.b64encode(wav_bytes).decode("ascii")}


def wav_seconds(path):
    """Length of a WAV file, measured from its real size (headers can be wrong)."""
    try:
        with wave.open(path, "rb") as w:
            rate = w.getframerate()
            frame_bytes = w.getnchannels() * w.getsampwidth()
        return max(0, (os.path.getsize(path) - 44) // frame_bytes) / float(rate)
    except Exception:
        return 0.0


# =====================================================================
# Rate limit: protects your Gnani and Sarvam credits on a public site
# =====================================================================
RATE_LIMIT = 30        # requests that cost credits, per visitor ...
RATE_WINDOW = 600      # ... in this many seconds (10 minutes)
_hits = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limited(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        key = request.remote_addr or "unknown"
        if key in ("127.0.0.1", "::1"):        # your own computer is never limited
            return fn(*args, **kwargs)
        now = time.time()
        with _hits_lock:
            hits = _hits[key]
            while hits and now - hits[0] > RATE_WINDOW:
                hits.popleft()
            if len(hits) >= RATE_LIMIT:
                minutes = max(1, int(RATE_WINDOW - (now - hits[0])) // 60 + 1)
                raise ApiError(
                    f"You’ve reached the demo limit. Please try again in about {minutes} minute(s).",
                    "rate_limit", 429,
                )
            hits.append(now)
        return fn(*args, **kwargs)
    return wrapper


# =====================================================================
# Pages and basic info
# =====================================================================
@app.get("/")
def index():
    try:
        return render_template("index.html")
    except TemplateNotFound:
        return (
            "<h2>VoiceMate AI backend is running.</h2>"
            "<p>Try <a href='/api/health'>/api/health</a> or "
            "<a href='/api/config'>/api/config</a>.</p>"
        )


@app.get("/api/health")
def api_health():
    return jsonify({
        "success": True,
        "status": "ok",
        "models": {"stt": Config.STT_MODEL, "tts": Config.TTS_MODEL, "llm": Config.LLM_MODEL},
    })


@app.get("/api/config")
def api_config():
    settings = database.get_agent_settings()
    return jsonify({
        "success": True,
        "default_language": settings["default_language"],
        "languages": [
            {"key": key, "label": info["label"], "native": info["native"], "tts_voice": info["tts_voice"]}
            for key, info in Config.LANGUAGES.items()
        ],
        "limits": {
            "max_audio_seconds": Config.MAX_AUDIO_SECONDS,
            "max_question_chars": Config.MAX_QUESTION_CHARS,
        },
        "agent": {
            "company_name": settings["company_name"],
            "agent_name": settings["agent_name"],
            "welcome_message": settings["welcome_message"],
            "fallback_message": settings["fallback_message"],
        },
    })


# =====================================================================
# Speech to text:  audio file  ->  text  (the recording is saved for "Recent voice sessions")
# =====================================================================
@app.post("/api/transcribe")
@rate_limited
def api_transcribe():
    lang = parse_language(request.form.get("language"), allow_auto=True)

    file = request.files.get("audio")
    if file is None or not file.filename:
        raise ApiError("No audio was received. Please record again.", "no_file", 400)

    ext = os.path.splitext(file.filename)[1].lower().lstrip(".")
    if ext not in Config.ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(Config.ALLOWED_AUDIO_EXTENSIONS))
        raise ApiError(f"Unsupported audio type '.{ext}'. Allowed: {allowed}.", "bad_format", 400)

    # We choose the file name ourselves, so a user-supplied name can never be used as a path
    path = os.path.join(Config.UPLOAD_FOLDER, f"{uuid.uuid4().hex}.{ext}")
    file.save(path)
    recording_id = None
    try:
        result = transcribe_audio(path, lang)    # raises on failure, so bad audio is never saved
        resolved_lang = result["language"]
        if ext == "wav":
            with open(path, "rb") as f:
                recording_id = database.save_recording(
                    g.client_id, f.read(), wav_seconds(path), resolved_lang
                )
    finally:
        try:
            os.remove(path)   # the temporary file is always removed
        except OSError:
            logger.warning("Could not delete temporary file %s", path)

    return jsonify({
        "success": True,
        "text": result["text"],
        "language": resolved_lang,
        "detected_language": result["detected_language"],
        "model": result["model"],
        "recording_id": recording_id,
    })


# =====================================================================
# Chat:  text  ->  answer (+ optional audio), saved to history
# =====================================================================
@app.post("/api/chat")
@rate_limited
def api_chat():
    body = get_json_body()

    lang_param = parse_language(body.get("language"), allow_auto=True)

    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ApiError("Please type or say a question first.", "empty_question", 400)
    text = text.strip()
    if len(text) > Config.MAX_QUESTION_CHARS:
        raise ApiError(
            f"That question is too long. Please keep it under {Config.MAX_QUESTION_CHARS} characters.",
            "too_long", 400,
        )

    settings = database.get_agent_settings()
    requested_lang = (
        detect_text_language(text, fallback_lang=settings.get("default_language", Config.DEFAULT_LANGUAGE))
        if lang_param == "auto"
        else lang_param
    )

    input_type = body.get("input_type", "text")
    if input_type not in ("text", "voice"):
        input_type = "text"
    voice_output = parse_bool(body.get("voice_output"))
    conv_id = parse_conversation_id(body.get("conversation_id"))

    # Existing conversation -> load its history. No id (or ended call) -> start a new conversation.
    created_now = False
    conv_obj = None
    raw_cust_name = body.get("customer_name")
    raw_cust_whatsapp = body.get("customer_whatsapp")
    has_cust_input = bool(
        (isinstance(raw_cust_name, str) and raw_cust_name.strip())
        or (isinstance(raw_cust_whatsapp, str) and raw_cust_whatsapp.strip())
    )
    customer_name, customer_whatsapp = (
        parse_customer_details(raw_cust_name, raw_cust_whatsapp)
        if has_cust_input
        else ("", "")
    )
    if conv_id is None:
        lang = requested_lang
        tts_voice = get_tts_voice(lang)
        conv_obj = database.create_conversation(
            g.client_id,
            lang,
            customer_name=customer_name,
            customer_whatsapp=customer_whatsapp,
            tts_voice=tts_voice,
        )
        conv_id = conv_obj["id"]
        created_now = True
        history = []
    else:
        conv_obj = database.get_conversation(g.client_id, conv_id)
        if conv_obj is None:
            raise ApiError("Conversation not found.", "not_found", 404)
        if conv_obj.get("call_status") == "ended":
            lang = requested_lang
            tts_voice = get_tts_voice(lang)
            conv_obj = database.create_conversation(
                g.client_id,
                lang,
                customer_name=customer_name,
                customer_whatsapp=customer_whatsapp,
                tts_voice=tts_voice,
            )
            conv_id = conv_obj["id"]
            created_now = True
            history = []
        else:
            history = database.get_history_for_llm(g.client_id, conv_id)
            has_user_history = any(isinstance(m, dict) and m.get("role") == "user" for m in history)
            if lang_param == "auto" and has_user_history and conv_obj.get("language") in Config.LANGUAGES:
                lang = conv_obj["language"]
                tts_voice = conv_obj.get("tts_voice") or get_tts_voice(lang)
            else:
                lang = requested_lang
                tts_voice = (
                    conv_obj.get("tts_voice")
                    if conv_obj.get("language") == lang and conv_obj.get("tts_voice")
                    else get_tts_voice(lang)
                )
                if not has_user_history:
                    conv_obj = database.update_conversation_language_voice(g.client_id, conv_id, lang, tts_voice) or conv_obj

    # When manager takeover is active, AI responses stay paused
    if conv_obj and conv_obj.get("ai_paused"):
        user_message = database.add_message(g.client_id, conv_id, "user", text, lang, input_type)
        if input_type == "voice":
            try:
                recording_id = int(body.get("recording_id"))
            except (TypeError, ValueError):
                recording_id = None
            if recording_id is not None:
                database.attach_recording(g.client_id, recording_id, conv_id, user_message["id"])
                user_wav = database.get_recording_audio(g.client_id, recording_id)
                if user_wav:
                    _save_msg_wav(g.client_id, conv_id, user_message, user_wav, lang)
        else:
            _schedule_message_tts(g.client_id, conv_id, user_message, lang)
        active_handoff = database.get_active_handoff_for_conversation(conv_id)
        return jsonify({
            "success": True,
            "ai_paused": True,
            "conversation": database.get_conversation(g.client_id, conv_id),
            "user_message": user_message,
            "assistant_message": None,
            "audio": None,
            "audio_error": None,
            "rag": {"used": False, "sources": []},
            "handoff": active_handoff,
            "handoff_created": False,
        })

    # Apply conversation-ending and follow-up acknowledgment rules before calling the LLM
    declined_followup = is_negative_followup(text, history=history)
    if is_goodbye_intent(text, history=history):
        answer = build_closing_message(lang, agent_config=settings, declined_followup=declined_followup)
        ai_result = {"rag": {"used": False, "sources": []}, "handoff": {"needed": False, "reason": "goodbye"}}
    elif is_affirmative_continuation(text, history=history):
        answer = build_affirmative_continuation_message(lang)
        ai_result = {"rag": {"used": False, "sources": []}, "handoff": {"needed": False, "reason": "affirmative_continue"}}
    elif is_followup_ack_only(text, history=history):
        answer = build_followup_ack_message(lang)
        ai_result = {"rag": {"used": False, "sources": []}, "handoff": {"needed": False, "reason": "followup_ack"}}
    else:
        # Ask the LLM (with RAG context when available). If it fails, do not leave an empty conversation.
        try:
            ai_result = generate_answer(text, history, lang, agent_config=settings)
            answer = ai_result["text"]
        except Exception:
            if created_now:
                database.delete_conversation(g.client_id, conv_id)
            raise

    handoff_eval = ai_result.get("handoff") or {}
    handoff_obj = None
    handoff_created = False
    if handoff_eval.get("needed"):
        answer = build_handoff_notice(
            lang,
            handoff_eval.get("reason", "kb_unavailable"),
            include_followup=True,
        )

    # Save both messages only after we have a good answer
    user_message = database.add_message(g.client_id, conv_id, "user", text, lang, input_type)
    assistant_message = database.add_message(g.client_id, conv_id, "assistant", answer, lang, "text")

    if handoff_eval.get("needed"):
        handoff_obj, handoff_created = database.create_handoff(
            g.client_id,
            conv_id,
            text,
            reason=handoff_eval.get("reason", "kb_unavailable"),
            details=f"Confidence: {handoff_eval.get('confidence', 0.0)}; KB docs: {handoff_eval.get('kb_has_docs', False)}",
        )
    else:
        handoff_obj = database.get_active_handoff_for_conversation(conv_id)

    # Link the voice recording (saved by /api/transcribe) to the question it became
    user_wav_saved = False
    if input_type == "voice":
        try:
            recording_id = int(body.get("recording_id"))
        except (TypeError, ValueError):
            recording_id = None
        if recording_id is not None:
            database.attach_recording(g.client_id, recording_id, conv_id, user_message["id"])
            user_wav = database.get_recording_audio(g.client_id, recording_id)
            if user_wav:
                _save_msg_wav(g.client_id, conv_id, user_message, user_wav, lang)
                user_wav_saved = True
    if not user_wav_saved:
        _schedule_message_tts(g.client_id, conv_id, user_message, lang)

    # Voice output is a bonus: if Timbre fails, the user still gets the written answer
    audio = None
    audio_error = None
    if voice_output:
        try:
            assistant_wav = synthesize_speech(answer, lang, voice=tts_voice)
            audio = audio_payload(assistant_wav)
            _save_msg_wav(g.client_id, conv_id, assistant_message, assistant_wav, lang)
        except TTSError as e:
            logger.warning("Voice output failed [%s]: %s", e.code, e.message)
            audio_error = e.message
    else:
        _schedule_message_tts(g.client_id, conv_id, assistant_message, lang, voice=tts_voice)

    return jsonify({
        "success": True,
        "ai_paused": False,
        "conversation": database.get_conversation(g.client_id, conv_id),
        "user_message": user_message,
        "assistant_message": assistant_message,
        "audio": audio,
        "audio_error": audio_error,
        "rag": ai_result.get("rag"),
        "handoff": handoff_obj,
        "handoff_created": handoff_created,
        "handoff_eval": handoff_eval,
    })


# =====================================================================
# "Listen" button: speak an answer that is already saved in history
# =====================================================================
@app.post("/api/conversations/<int:conv_id>/messages/<int:message_id>/speech")
@rate_limited
def api_message_speech(conv_id, message_id):
    try:
        messages = database.get_messages(g.client_id, conv_id)
    except database.ConversationNotFound:
        raise ApiError("Conversation not found.", "not_found", 404)

    message = next((m for m in messages if m["id"] == message_id), None)
    if message is None or message["role"] != "assistant":
        raise ApiError("Message not found.", "not_found", 404)

    conv = database.get_conversation(g.client_id, conv_id)
    voice = (
        conv.get("tts_voice")
        if conv and conv.get("language") == message["language"] and conv.get("tts_voice")
        else get_tts_voice(message["language"])
    )
    wav = synthesize_speech(message["content"], message["language"], voice=voice)
    return jsonify({"success": True, "audio": audio_payload(wav)})


# =====================================================================
# Conversation history
# =====================================================================
@app.get("/api/conversations")
def api_list_conversations():
    return jsonify({"success": True, "conversations": database.list_conversations(g.client_id)})


@app.post("/api/conversations")
def api_new_conversation():
    lang = parse_language(get_json_body().get("language"))
    conversation = database.create_conversation(g.client_id, lang)
    return jsonify({"success": True, "conversation": conversation}), 201


@app.get("/api/conversations/<int:conv_id>")
def api_get_conversation(conv_id):
    conversation = database.get_conversation(g.client_id, conv_id)
    if conversation is None:
        raise ApiError("Conversation not found.", "not_found", 404)
    return jsonify({
        "success": True,
        "conversation": conversation,
        "messages": database.get_messages(g.client_id, conv_id),
    })


@app.delete("/api/conversations/<int:conv_id>")
def api_delete_conversation(conv_id):
    if not database.delete_conversation(g.client_id, conv_id):
        raise ApiError("Conversation not found.", "not_found", 404)
    return jsonify({"success": True})


@app.get("/api/stats")
def api_stats():
    return jsonify({"success": True, "stats": database.get_stats(g.client_id)})


# =====================================================================
# Recent voice sessions: your saved voice questions
# =====================================================================
@app.get("/api/recordings")
def api_list_recordings():
    return jsonify({"success": True, "recordings": database.list_recordings(g.client_id)})


@app.get("/api/recordings/<int:rec_id>/audio")
def api_recording_audio(rec_id):
    audio = database.get_recording_audio(g.client_id, rec_id)
    if audio is None:
        raise ApiError("Recording not found.", "not_found", 404)
    return Response(audio, mimetype="audio/wav")


@app.delete("/api/recordings/<int:rec_id>")
def api_delete_recording(rec_id):
    if not database.delete_recording(g.client_id, rec_id):
        raise ApiError("Recording not found.", "not_found", 404)
    return jsonify({"success": True})


def _wav_bytes_duration(wav_bytes):
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            rate = w.getframerate() or 16000
            return w.getnframes() / float(rate)
    except Exception:
        return 0.0


def _save_msg_wav(client_id, conv_id, msg_dict, wav_bytes, lang=None):
    """Store WAV bytes for a user or assistant message in conversation_audio."""
    if not msg_dict or not wav_bytes:
        return None
    return database.save_message_audio(
        client_id,
        conv_id,
        msg_dict["id"],
        msg_dict.get("role") or "assistant",
        wav_bytes,
        _wav_bytes_duration(wav_bytes),
        lang or msg_dict.get("language") or Config.DEFAULT_LANGUAGE,
    )


def _save_audio_block(client_id, conv_id, msg_dict, audio_block, lang=None):
    """Decode base64 WAV audio returned by _synthesize_optional and persist it."""
    if not msg_dict or not audio_block or not audio_block.get("base64"):
        return None
    try:
        wav_bytes = base64.b64decode(audio_block["base64"])
    except Exception:
        return None
    return _save_msg_wav(client_id, conv_id, msg_dict, wav_bytes, lang)


def _schedule_message_tts(client_id, conv_id, msg_dict, lang=None, voice=None):
    """Synthesize and persist speech for a text message in the background without blocking the response."""
    if not msg_dict or not (msg_dict.get("content") or "").strip():
        return
    if not Config.GNANI_API_KEY or app.config.get("TESTING"):
        return
    db_path = Config.DATABASE_PATH
    target_lang = lang or msg_dict.get("language") or Config.DEFAULT_LANGUAGE
    target_voice = (voice or "").strip() or get_tts_voice(target_lang)
    text = msg_dict["content"].strip()
    msg_id = msg_dict["id"]
    role = msg_dict.get("role") or "assistant"

    def _worker():
        try:
            if not os.path.exists(db_path):
                return
            wav_bytes = synthesize_speech(text, target_lang, voice=target_voice)
            if not os.path.exists(db_path):
                return
            database.save_message_audio(
                client_id, conv_id, msg_id, role, wav_bytes, _wav_bytes_duration(wav_bytes), target_lang
            )
        except Exception as exc:
            logger.debug("Background TTS recording skipped for msg %s: %s", msg_id, exc)

    threading.Thread(target=_worker, daemon=True).start()


def _normalize_pcm_16k(wav_bytes, target_rate=16000):
    """Decode any PCM WAV into 16 kHz mono 16-bit PCM frames so user and agent clips merge cleanly."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    if not frames:
        return b""
    if width != 2:
        frames = audioop.lin2lin(frames, width, 2)
    if channels == 2:
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    elif channels > 2:
        return b""
    if rate != target_rate:
        frames, _ = audioop.ratecv(frames, 2, 1, rate, target_rate, None)
    return frames


def _merge_wav_clips(clips, target_rate=16000):
    """Combine one or more WAV clips into a single 16 kHz mono WAV stream."""
    if len(clips) == 1:
        return clips[0]
    frames_out = []
    silence = b"\x00" * (int(target_rate * 0.25) * 2)
    for raw in clips:
        try:
            pcm = _normalize_pcm_16k(raw, target_rate=target_rate)
            if pcm:
                if frames_out:
                    frames_out.append(silence)
                frames_out.append(pcm)
        except Exception:
            continue
    if not frames_out:
        return clips[0]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(target_rate)
        out.writeframes(b"".join(frames_out))
    return buf.getvalue()


@app.get("/api/conversations/<int:conv_id>/audio")
def api_conversation_audio(conv_id):
    conv = database.get_conversation(g.client_id, conv_id)
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)

    messages = database.get_messages(g.client_id, conv_id)
    if not messages:
        raise ApiError("This conversation has no messages to replay.", "not_found", 404)

    audio_map = database.get_conversation_audio_map(g.client_id, conv_id)
    conv_lang = conv.get("language") or Config.DEFAULT_LANGUAGE
    conv_voice = conv.get("tts_voice") or get_tts_voice(conv_lang)
    clips = []

    for m in messages:
        msg_id = m["id"]
        wav_bytes = audio_map.get(msg_id)
        if not wav_bytes:
            content = (m.get("content") or "").strip()
            if not content:
                continue
            msg_lang = m.get("language") or conv_lang
            if msg_lang not in Config.LANGUAGES:
                msg_lang = conv_lang
            msg_voice = conv_voice if msg_lang == conv_lang else get_tts_voice(msg_lang)
            wav_bytes = synthesize_speech(content, msg_lang, voice=msg_voice)
            _save_msg_wav(g.client_id, conv_id, m, wav_bytes, msg_lang)
        clips.append(wav_bytes)

    if not clips:
        raise ApiError("This conversation has no audio to replay.", "not_found", 404)

    return Response(_merge_wav_clips(clips), mimetype="audio/wav")


# =====================================================================
# Company Knowledge Base (global persistent PDF documents + ChromaDB)
# =====================================================================
def _serialize_kb_doc(doc):
    """Strip internal filesystem path before sending document metadata to the browser."""
    if not doc:
        return None
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "file_size": doc["file_size"],
        "page_count": doc["page_count"],
        "chunk_count": doc["chunk_count"],
        "extraction_methods": doc["extraction_methods"],
        "crawl_stats": doc.get("crawl_stats"),
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
    }


@app.get("/api/kb/documents")
def api_list_kb_documents():
    overview = rag_store.get_kb_overview()
    return jsonify({
        "success": True,
        "documents": [_serialize_kb_doc(d) for d in overview["documents"]],
        "stats": overview["stats"],
        "vector_count": overview["vector_count"],
        "capabilities": overview["capabilities"],
    })


_kb_jobs = {}
_kb_jobs_lock = threading.Lock()
KB_JOB_TTL_SECONDS = 1800


def _prune_kb_jobs(now):
    stale = [
        jid for jid, job in _kb_jobs.items()
        if job.get("status") in ("completed", "error") and now - job.get("updated_ts", now) > KB_JOB_TTL_SECONDS
    ]
    for jid in stale:
        _kb_jobs.pop(jid, None)


def _update_kb_job(job_id, **fields):
    now = time.time()
    with _kb_jobs_lock:
        job = _kb_jobs.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updated_ts"] = now


def _start_kb_job(staged_path, filename, replace_doc_id=None, replace_same_name=True):
    job_id = uuid.uuid4().hex
    now = time.time()
    with _kb_jobs_lock:
        _prune_kb_jobs(now)
        _kb_jobs[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "status": "processing",
            "stage": "queued",
            "current_page": 0,
            "total_pages": 0,
            "percent": 2,
            "methods_used": [],
            "message": "Starting PDF processing…",
            "document": None,
            "replaced": False,
            "duplicate": False,
            "warnings": [],
            "error": None,
            "updated_ts": now,
        }

    def _worker():
        def _on_progress(info):
            _update_kb_job(
                job_id,
                stage=info.get("stage", "processing"),
                current_page=info.get("current_page", 0),
                total_pages=info.get("total_pages", 0),
                percent=info.get("percent", 0),
                methods_used=info.get("methods_used", []),
                message=info.get("message", "Processing…"),
            )

        try:
            result = rag_store.ingest_pdf_from_file(
                staged_path,
                filename,
                replace_doc_id=replace_doc_id,
                replace_same_name=replace_same_name,
                progress_callback=_on_progress,
            )
            _update_kb_job(
                job_id,
                status="completed",
                stage="completed",
                percent=100,
                document=_serialize_kb_doc(result["document"]),
                replaced=result.get("replaced", False),
                duplicate=result.get("duplicate", False),
                warnings=result.get("warnings") or [],
                methods_used=(result["document"] or {}).get("extraction_methods", []),
                message="Knowledge Base updated successfully.",
            )
        except PDFError as exc:
            _update_kb_job(
                job_id,
                status="error",
                stage="error",
                error={"code": exc.code, "message": exc.message},
                message=exc.message,
            )
        except Exception:
            logger.exception("Background KB ingestion failed for %s", filename)
            _update_kb_job(
                job_id,
                status="error",
                stage="error",
                error={"code": "server_error", "message": "Failed to process PDF document."},
                message="Failed to process PDF document.",
            )
        finally:
            if os.path.isfile(staged_path):
                try:
                    os.remove(staged_path)
                except OSError:
                    pass

    threading.Thread(target=_worker, daemon=True).start()
    return job_id


def _handle_kb_upload(file, replace_doc_id=None, replace_same_name=True):
    if file is None or not file.filename:
        raise ApiError("Please select a PDF document to upload.", "no_file", 400)

    ext = os.path.splitext(file.filename)[1].lower().lstrip(".")
    if ext not in Config.ALLOWED_PDF_EXTENSIONS:
        raise ApiError("Only PDF (.pdf) files are supported.", "bad_format", 400)

    if parse_bool(request.form.get("async")):
        staged_path = os.path.join(Config.KB_UPLOAD_FOLDER, f"tmp_stage_{uuid.uuid4().hex}.pdf")
        file.save(staged_path)
        job_id = _start_kb_job(
            staged_path,
            file.filename,
            replace_doc_id=replace_doc_id,
            replace_same_name=replace_same_name,
        )
        return jsonify({"success": True, "async": True, "job_id": job_id}), 202

    result = rag_store.ingest_pdf_from_file(
        file,
        file.filename,
        replace_doc_id=replace_doc_id,
        replace_same_name=replace_same_name,
    )
    status = 200 if (result["replaced"] or result.get("duplicate")) else 201
    return jsonify({
        "success": True,
        "replaced": result["replaced"],
        "duplicate": result.get("duplicate", False),
        "warnings": result.get("warnings") or [],
        "document": _serialize_kb_doc(result["document"]),
    }), status


@app.post("/api/kb/documents")
def api_upload_kb_document():
    file = request.files.get("file") or request.files.get("pdf")
    replace_id_raw = request.form.get("replace_id")
    replace_doc_id = parse_conversation_id(replace_id_raw) if replace_id_raw else None
    replace_same_name = parse_bool(request.form.get("replace_same_name", "true"))
    return _handle_kb_upload(file, replace_doc_id=replace_doc_id, replace_same_name=replace_same_name)


@app.put("/api/kb/documents/<int:doc_id>")
def api_replace_kb_document(doc_id):
    file = request.files.get("file") or request.files.get("pdf")
    return _handle_kb_upload(file, replace_doc_id=doc_id, replace_same_name=False)


def _start_kb_url_job(url, replace_doc_id=None, replace_same_url=True):
    job_id = uuid.uuid4().hex
    now = time.time()
    with _kb_jobs_lock:
        _prune_kb_jobs(now)
        _kb_jobs[job_id] = {
            "job_id": job_id,
            "filename": url,
            "status": "processing",
            "stage": "crawling",
            "current_page": 0,
            "total_pages": 0,
            "percent": 4,
            "methods_used": ["web_crawler"],
            "stats": None,
            "message": f"Starting website crawl for {url}…",
            "document": None,
            "replaced": False,
            "duplicate": False,
            "warnings": [],
            "error": None,
            "updated_ts": now,
        }

    def _worker():
        def _on_progress(info):
            _update_kb_job(
                job_id,
                stage=info.get("stage", "crawling"),
                current_page=info.get("current_page", 0),
                total_pages=info.get("total_pages", 0),
                percent=info.get("percent", 0),
                methods_used=info.get("methods_used", ["web_crawler"]),
                stats=info.get("stats"),
                message=info.get("message", "Crawling website…"),
            )

        try:
            result = rag_store.ingest_website_url(
                url,
                replace_doc_id=replace_doc_id,
                replace_same_url=replace_same_url,
                progress_callback=_on_progress,
            )
            _update_kb_job(
                job_id,
                status="completed",
                stage="completed",
                percent=100,
                document=_serialize_kb_doc(result["document"]),
                replaced=result.get("replaced", False),
                duplicate=result.get("duplicate", False),
                warnings=result.get("warnings") or [],
                methods_used=(result["document"] or {}).get("extraction_methods", ["web_crawler"]),
                stats=result.get("stats"),
                message="Website crawled and information fetched properly.",
            )
        except PDFError as exc:
            _update_kb_job(
                job_id,
                status="error",
                stage="error",
                error={"code": exc.code, "message": exc.message},
                message=exc.message,
            )
        except Exception:
            logger.exception("Background website crawl failed for %s", url)
            _update_kb_job(
                job_id,
                status="error",
                stage="error",
                error={"code": "crawl_failed", "message": "Failed to crawl website URL."},
                message="Failed to crawl website URL.",
            )

    threading.Thread(target=_worker, daemon=True).start()
    return job_id


@app.post("/api/kb/websites")
def api_ingest_kb_website():
    body = get_json_body() if request.is_json else request.form
    url = (body.get("url") or "").strip()
    if not url:
        raise ApiError("Please enter a website URL.", "invalid_url", 400)

    replace_id_raw = body.get("replace_id")
    replace_doc_id = parse_conversation_id(replace_id_raw) if replace_id_raw else None
    replace_same_url = parse_bool(body.get("replace_same_url", True))

    if parse_bool(body.get("async", False)):
        import web_crawler
        normalized = web_crawler._normalize_url(url)
        web_crawler._assert_public_host(normalized)
        job_id = _start_kb_url_job(
            normalized,
            replace_doc_id=replace_doc_id,
            replace_same_url=replace_same_url,
        )
        return jsonify({"success": True, "async": True, "job_id": job_id}), 202

    result = rag_store.ingest_website_url(
        url,
        replace_doc_id=replace_doc_id,
        replace_same_url=replace_same_url,
    )
    status = 200 if (result["replaced"] or result.get("duplicate")) else 201
    return jsonify({
        "success": True,
        "replaced": result["replaced"],
        "duplicate": result.get("duplicate", False),
        "warnings": result.get("warnings") or [],
        "document": _serialize_kb_doc(result["document"]),
        "stats": result.get("stats"),
        "message": "Website crawled and information fetched properly.",
    }), status


@app.get("/api/kb/jobs/<job_id>")
def api_kb_job_status(job_id):
    with _kb_jobs_lock:
        job = _kb_jobs.get(job_id)
        if not job:
            raise ApiError("Upload job not found.", "not_found", 404)
        snapshot = {k: v for k, v in job.items() if k != "updated_ts"}
    return jsonify({"success": True, "job": snapshot})


@app.delete("/api/kb/documents/<int:doc_id>")
def api_delete_kb_document(doc_id):
    deleted = rag_store.delete_document(doc_id)
    if deleted is None:
        raise ApiError("Document not found.", "not_found", 404)
    return jsonify({"success": True, "deleted_id": doc_id})


@app.post("/api/kb/search")
def api_search_kb():
    body = get_json_body()
    query = (body.get("query") or "").strip()
    if not query:
        raise ApiError("Please enter a search query.", "empty_question", 400)
    try:
        top_k = max(1, min(10, int(body.get("top_k", Config.RAG_TOP_K))))
    except (TypeError, ValueError):
        top_k = Config.RAG_TOP_K
    matches = rag_store.retrieve_context(query, top_k=top_k)
    return jsonify({"success": True, "query": query, "matches": matches})


# =====================================================================
# Global Agent Settings & Greeting (System Prompt, Welcome, Fallback)
# =====================================================================
@app.get("/api/settings")
def api_get_settings():
    return jsonify({"success": True, "settings": database.get_agent_settings()})


@app.put("/api/settings")
def api_update_settings():
    body = get_json_body()
    updates = {}

    limits = {
        "company_name": 120,
        "agent_name": 120,
        "system_prompt": 2000,
        "welcome_message": 500,
        "fallback_message": 500,
    }
    for field, max_len in limits.items():
        if field in body:
            val = body.get(field)
            if not isinstance(val, str):
                raise ApiError(f"Invalid value for '{field}'.", "bad_request", 400)
            val = val.strip()
            if len(val) > max_len:
                raise ApiError(f"'{field}' must be at most {max_len} characters.", "too_long", 400)
            updates[field] = val

    if "default_language" in body:
        updates["default_language"] = parse_language(body.get("default_language"))

    settings = database.update_agent_settings(updates)
    return jsonify({"success": True, "settings": settings})


@app.post("/api/settings/reset")
def api_reset_settings():
    settings = database.reset_agent_settings()
    return jsonify({"success": True, "settings": settings})


@app.post("/api/greeting")
@rate_limited
def api_greeting():
    body = get_json_body()
    settings = database.get_agent_settings()
    raw_lang = body.get("language")
    lang = (
        settings["default_language"]
        if raw_lang in (None, "", "auto")
        else parse_language(raw_lang)
    )
    voice_output = parse_bool(body.get("voice_output"))

    greeting_text = build_welcome_message(lang, agent_config=settings)
    audio = None
    audio_error = None
    if voice_output:
        try:
            audio = audio_payload(synthesize_speech(greeting_text, lang))
        except TTSError as e:
            logger.warning("Greeting TTS failed [%s]: %s", e.code, e.message)
            audio_error = e.message

    return jsonify({
        "success": True,
        "text": greeting_text,
        "language": lang,
        "audio": audio,
        "audio_error": audio_error,
    })


# =====================================================================
# Continuous Browser Voice Calling (/api/call/*)
# =====================================================================
def _synthesize_optional(text, lang, enabled=True, voice=None):
    """Return (audio_dict_or_None, error_str_or_None) so TTS failures never drop text replies."""
    if not enabled:
        return None, None
    try:
        return audio_payload(synthesize_speech(text, lang, voice=voice)), None
    except TTSError as e:
        logger.warning("Call TTS failed [%s]: %s", e.code, e.message)
        return None, e.message


WHATSAPP_E164_PATTERN = re.compile(r"^\+[1-9]\d{7,14}$")


def parse_customer_details(raw_name, raw_whatsapp):
    """Validate and normalize customer name and E.164 contact/WhatsApp number before starting a call."""
    name = " ".join((raw_name or "").split()) if isinstance(raw_name, str) else ""
    if len(name) < 2 or len(name) > 100 or not any(ch.isalpha() for ch in name):
        raise ApiError(
            "Please enter a valid customer name (at least 2 letters).",
            "invalid_customer_details",
            400,
        )

    cleaned_phone = re.sub(r"[\s\-()]+", "", raw_whatsapp) if isinstance(raw_whatsapp, str) else ""
    if not WHATSAPP_E164_PATTERN.match(cleaned_phone):
        raise ApiError(
            "Please enter a valid contact number with country code (for example, +919876543210).",
            "invalid_customer_details",
            400,
        )
    return name, cleaned_phone


@app.post("/api/call/start")
@rate_limited
def api_call_start():
    body = get_json_body()
    customer_name, customer_whatsapp = parse_customer_details(
        body.get("customer_name"), body.get("customer_whatsapp")
    )
    settings = database.get_agent_settings()
    raw_lang = body.get("language")
    lang = settings["default_language"] if raw_lang in (None, "", "auto") else parse_language(raw_lang)
    tts_voice = get_tts_voice(lang)
    voice_output = parse_bool(body.get("voice_output", True))

    conv = database.create_conversation(
        g.client_id,
        lang,
        session_type="call",
        customer_name=customer_name,
        customer_whatsapp=customer_whatsapp,
        tts_voice=tts_voice,
    )
    greeting_text = build_welcome_message(lang, agent_config=settings)
    greeting_msg = database.add_message(
        g.client_id, conv["id"], "assistant", greeting_text, lang, "text"
    )
    audio, audio_error = _synthesize_optional(greeting_text, lang, voice_output, voice=tts_voice)
    if audio:
        _save_audio_block(g.client_id, conv["id"], greeting_msg, audio, lang)
    else:
        _schedule_message_tts(g.client_id, conv["id"], greeting_msg, lang, voice=tts_voice)

    conv_data = database.get_conversation(g.client_id, conv["id"])
    return jsonify({
        "success": True,
        "session_id": conv_data["session_id"],
        "tts_voice": tts_voice,
        "conversation": conv_data,
        "greeting_message": greeting_msg,
        "audio": audio,
        "audio_error": audio_error,
    }), 201


@app.post("/api/call/turn")
@rate_limited
def api_call_turn():
    is_multipart = bool(request.files)
    if is_multipart:
        lang_param = parse_language(request.form.get("language"), allow_auto=True)
        conv_id = parse_conversation_id(request.form.get("conversation_id"))
        voice_output = parse_bool(request.form.get("voice_output", "true"))
        file = request.files.get("audio")
    else:
        body = get_json_body()
        lang_param = parse_language(body.get("language"), allow_auto=True)
        conv_id = parse_conversation_id(body.get("conversation_id"))
        voice_output = parse_bool(body.get("voice_output", True))
        file = None

    settings = database.get_agent_settings()
    conv_obj = None
    conv_lang = None
    if conv_id is not None:
        conv_obj = database.get_conversation(g.client_id, conv_id)
        if conv_obj is None:
            raise ApiError("Conversation not found.", "not_found", 404)
        conv_lang = conv_obj.get("language")
        history = database.get_history_for_llm(g.client_id, conv_id)
    else:
        history = []

    recording_id = None
    customer_wav_bytes = None
    customer_wav_dur = 0.0
    input_type = "text"
    detected_turn_lang = None
    if file is not None and file.filename:
        ext = os.path.splitext(file.filename)[1].lower().lstrip(".")
        if ext not in Config.ALLOWED_AUDIO_EXTENSIONS:
            allowed = ", ".join(sorted(Config.ALLOWED_AUDIO_EXTENSIONS))
            raise ApiError(f"Unsupported audio type '.{ext}'. Allowed: {allowed}.", "bad_format", 400)
        path = os.path.join(Config.UPLOAD_FOLDER, f"{uuid.uuid4().hex}.{ext}")
        file.save(path)
        try:
            stt_res = transcribe_audio(path, lang_param)
            user_text = stt_res["text"]
            detected_turn_lang = stt_res["language"]
            input_type = "voice"
            if ext == "wav":
                with open(path, "rb") as f:
                    customer_wav_bytes = f.read()
                customer_wav_dur = wav_seconds(path)
                recording_id = database.save_recording(
                    g.client_id, customer_wav_bytes, customer_wav_dur, detected_turn_lang
                )
        finally:
            try:
                os.remove(path)
            except OSError:
                logger.warning("Could not delete temporary call audio %s", path)
    else:
        raw_text = request.form.get("text") if is_multipart else get_json_body().get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ApiError("No audio or text was received.", "empty_question", 400)
        user_text = raw_text.strip()

    if len(user_text) > Config.MAX_QUESTION_CHARS:
        raise ApiError(
            f"That question is too long. Please keep it under {Config.MAX_QUESTION_CHARS} characters.",
            "too_long", 400,
        )

    fallback_lang = conv_lang or settings.get("default_language", Config.DEFAULT_LANGUAGE)
    has_user_history = any(isinstance(m, dict) and m.get("role") == "user" for m in history)
    if lang_param == "auto":
        # Lock detected spoken language & configured voice on the first customer turn so the voice stays consistent
        if has_user_history and conv_lang in Config.LANGUAGES:
            turn_lang = conv_lang
        else:
            turn_lang = detect_text_language(user_text, fallback_lang=(detected_turn_lang or fallback_lang))
    else:
        turn_lang = lang_param

    tts_voice = (
        conv_obj.get("tts_voice")
        if (conv_obj and conv_obj.get("language") == turn_lang and conv_obj.get("tts_voice"))
        else get_tts_voice(turn_lang)
    )

    if conv_id is None:
        conv_obj = database.create_conversation(g.client_id, turn_lang, session_type="call", tts_voice=tts_voice)
        conv_id = conv_obj["id"]
    elif not has_user_history and (conv_obj.get("language") != turn_lang or conv_obj.get("tts_voice") != tts_voice):
        conv_obj = database.update_conversation_language_voice(g.client_id, conv_id, turn_lang, tts_voice) or conv_obj

    # Pause AI response completely once a manager has taken over the conversation
    if conv_obj and conv_obj.get("ai_paused"):
        active_handoff = database.get_active_handoff_for_conversation(conv_id)
        audio_id = None
        if active_handoff and customer_wav_bytes:
            audio_id = database.save_handoff_audio(
                active_handoff["id"],
                "customer",
                customer_wav_bytes,
                mime_type="audio/wav",
                duration=customer_wav_dur,
            )
        user_message = database.add_message(
            g.client_id, conv_id, "user", user_text, turn_lang, input_type, audio_id=audio_id
        )
        if audio_id is not None:
            database.attach_handoff_audio_message(audio_id, user_message["id"])
        if recording_id is not None:
            database.attach_recording(g.client_id, recording_id, conv_id, user_message["id"])
        if customer_wav_bytes:
            _save_msg_wav(g.client_id, conv_id, user_message, customer_wav_bytes, turn_lang)
        else:
            _schedule_message_tts(g.client_id, conv_id, user_message, turn_lang)
        return jsonify({
            "success": True,
            "ai_paused": True,
            "language": turn_lang,
            "conversation": database.get_conversation(g.client_id, conv_id),
            "user_message": user_message,
            "assistant_message": None,
            "audio": None,
            "audio_error": None,
            "rag": {"used": False, "sources": []},
            "end_call": False,
            "whatsapp": None,
            "handoff": active_handoff,
            "handoff_created": False,
        })

    declined_followup = is_negative_followup(user_text, history=history)
    end_call = is_goodbye_intent(user_text, history=history)
    affirmative_cont = (not end_call) and is_affirmative_continuation(user_text, history=history)
    ack_only = (not end_call) and (not affirmative_cont) and is_followup_ack_only(user_text, history=history)
    handoff_eval = {"needed": False, "reason": "goodbye", "relevant": False, "confidence": 0.0}
    handoff_obj = None
    handoff_created = False

    if end_call:
        answer = build_closing_message(turn_lang, agent_config=settings, declined_followup=declined_followup)
        existing_ho = database.get_active_handoff_for_conversation(conv_id)
        if existing_ho and existing_ho.get("status") == "pending":
            answer = f"{build_pending_handoff_closing_note(turn_lang)} {answer}"
        rag_info = {"used": False, "sources": []}
    elif affirmative_cont:
        answer = build_affirmative_continuation_message(turn_lang)
        handoff_eval["reason"] = "affirmative_continue"
        rag_info = {"used": False, "sources": []}
    elif ack_only:
        answer = build_followup_ack_message(turn_lang)
        handoff_eval["reason"] = "followup_ack"
        rag_info = {"used": False, "sources": []}
    else:
        ai_res = generate_answer(user_text, history, turn_lang, agent_config=settings)
        answer = ai_res["text"]
        rag_info = ai_res.get("rag") or {"used": False, "sources": []}
        handoff_eval = ai_res.get("handoff") or handoff_eval
        if handoff_eval.get("needed"):
            answer = build_handoff_notice(
                turn_lang,
                handoff_eval.get("reason", "kb_unavailable"),
                include_followup=True,
            )
        else:
            answer = append_followup_prompt(answer, turn_lang)

    user_message = database.add_message(g.client_id, conv_id, "user", user_text, turn_lang, input_type)
    assistant_message = database.add_message(g.client_id, conv_id, "assistant", answer, turn_lang, "text")

    if handoff_eval.get("needed") and not end_call:
        handoff_obj, handoff_created = database.create_handoff(
            g.client_id,
            conv_id,
            user_text,
            reason=handoff_eval.get("reason", "kb_unavailable"),
            details=f"Confidence: {handoff_eval.get('confidence', 0.0)}; KB docs: {handoff_eval.get('kb_has_docs', False)}",
        )
    else:
        handoff_obj = database.get_active_handoff_for_conversation(conv_id)

    if handoff_obj and customer_wav_bytes:
        audio_id = database.save_handoff_audio(
            handoff_obj["id"],
            "customer",
            customer_wav_bytes,
            mime_type="audio/wav",
            duration=customer_wav_dur,
            message_id=user_message["id"],
        )
        database.attach_handoff_audio_message(audio_id, user_message["id"])
        user_message["audio_id"] = audio_id

    if recording_id is not None:
        database.attach_recording(g.client_id, recording_id, conv_id, user_message["id"])
    if customer_wav_bytes:
        _save_msg_wav(g.client_id, conv_id, user_message, customer_wav_bytes, turn_lang)
    else:
        _schedule_message_tts(g.client_id, conv_id, user_message, turn_lang, voice=tts_voice)

    if end_call:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fin_fut = pool.submit(_finalize_call_and_followup, g.client_id, conv_id, turn_lang)
            tts_fut = pool.submit(_synthesize_optional, answer, turn_lang, voice_output, tts_voice)
            updated_conv, wa_result = fin_fut.result()
            audio, audio_error = tts_fut.result()
    else:
        updated_conv = database.get_conversation(g.client_id, conv_id)
        wa_result = None
        audio, audio_error = _synthesize_optional(answer, turn_lang, voice_output, voice=tts_voice)

    if audio:
        _save_audio_block(g.client_id, conv_id, assistant_message, audio, turn_lang)
    else:
        _schedule_message_tts(g.client_id, conv_id, assistant_message, turn_lang, voice=tts_voice)

    return jsonify({
        "success": True,
        "ai_paused": False,
        "language": turn_lang,
        "tts_voice": tts_voice,
        "session_id": (updated_conv or {}).get("session_id", ""),
        "conversation": updated_conv,
        "user_message": user_message,
        "assistant_message": assistant_message,
        "audio": audio,
        "audio_error": audio_error,
        "rag": rag_info,
        "end_call": end_call,
        "whatsapp": wa_result,
        "handoff": handoff_obj,
        "handoff_created": handoff_created,
        "handoff_eval": handoff_eval,
    })


@app.post("/api/call/silence")
@rate_limited
def api_call_silence():
    body = get_json_body()
    settings = database.get_agent_settings()
    conv_id = parse_conversation_id(body.get("conversation_id"))
    conv = database.get_conversation(g.client_id, conv_id) if conv_id is not None else None
    raw_lang = body.get("language")
    if raw_lang in (None, "", "auto"):
        lang = (conv or {}).get("language") or settings["default_language"]
    else:
        lang = parse_language(raw_lang)
    tts_voice = (
        conv.get("tts_voice")
        if conv and conv.get("language") == lang and conv.get("tts_voice")
        else get_tts_voice(lang)
    )
    voice_output = parse_bool(body.get("voice_output", True))

    prompt_text = build_silence_prompt(lang)
    audio, audio_error = _synthesize_optional(prompt_text, lang, voice_output, voice=tts_voice)
    return jsonify({
        "success": True,
        "text": prompt_text,
        "language": lang,
        "tts_voice": tts_voice,
        "audio": audio,
        "audio_error": audio_error,
    })


@app.post("/api/call/end")
def api_call_end():
    body = get_json_body()
    conv_id = parse_conversation_id(body.get("conversation_id"))
    if conv_id is None:
        raise ApiError("Conversation id is required.", "bad_request", 400)

    conv = database.get_conversation(g.client_id, conv_id)
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)

    settings = database.get_agent_settings()
    raw_lang = body.get("language")
    lang = (
        conv.get("language") or settings["default_language"]
        if raw_lang in (None, "", "auto")
        else parse_language(raw_lang)
    )
    tts_voice = (
        conv.get("tts_voice")
        if conv.get("language") == lang and conv.get("tts_voice")
        else get_tts_voice(lang)
    )
    speak_closing = parse_bool(body.get("speak_closing", False))
    voice_output = parse_bool(body.get("voice_output", True))

    active_ho = database.get_active_handoff_for_conversation(conv_id)
    pending_handoff = active_ho if (active_ho and active_ho.get("status") == "pending") else None

    closing_message = None
    audio = None
    audio_error = None
    if speak_closing:
        closing_text = build_closing_message(lang, agent_config=settings)
        if pending_handoff:
            closing_text = f"{build_pending_handoff_closing_note(lang)} {closing_text}"
        closing_message = database.add_message(
            g.client_id, conv_id, "assistant", closing_text, lang, "text"
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            fin_fut = pool.submit(_finalize_call_and_followup, g.client_id, conv_id, lang)
            tts_fut = pool.submit(_synthesize_optional, closing_text, lang, voice_output, tts_voice)
            updated_conv, wa_result = fin_fut.result()
            audio, audio_error = tts_fut.result()
        if audio:
            _save_audio_block(g.client_id, conv_id, closing_message, audio, lang)
        else:
            _schedule_message_tts(g.client_id, conv_id, closing_message, lang, voice=tts_voice)
    else:
        updated_conv, wa_result = _finalize_call_and_followup(g.client_id, conv_id, lang)
    return jsonify({
        "success": True,
        "conversation": updated_conv,
        "closing_message": closing_message,
        "audio": audio,
        "audio_error": audio_error,
        "whatsapp": wa_result,
        "pending_handoff": pending_handoff,
    })


def _finalize_call_and_followup(client_id, conv_id, lang):
    """Finalize ended call with summary and dispatch a non-blocking WhatsApp follow-up."""
    summary = summarize_conversation(database.get_messages(client_id, conv_id), lang)
    updated_conv = database.end_call_conversation(
        client_id, conv_id, summary=summary, call_status="ended"
    )
    try:
        wa_result = whatsapp_service.send_call_followup(updated_conv)
    except Exception as exc:
        logger.warning("WhatsApp follow-up helper failed unexpectedly: %s", exc)
        wa_result = {
            "status": "failed",
            "duplicate": False,
            "error": str(exc),
            "recipient": (updated_conv or {}).get("customer_whatsapp") or "",
            "provider_msg_id": "",
        }
    return updated_conv, wa_result


@app.get("/api/whatsapp/status")
def api_whatsapp_status():
    return jsonify({
        "success": True,
        "configured": whatsapp_service.is_whatsapp_configured(),
        "sender": Config.WHATSAPP_TEST_SENDER,
    })


@app.get("/api/conversations/<int:conv_id>/whatsapp")
def api_conversation_whatsapp(conv_id):
    conv = database.get_conversation(g.client_id, conv_id)
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)
    log = database.get_whatsapp_log(conv_id, "followup")
    return jsonify({
        "success": True,
        "conversation_id": conv_id,
        "whatsapp": log,
    })


# =====================================================================
# Manager Handoff, Browser-to-Browser Audio & WebRTC Signaling
# =====================================================================
def _safe_public_conv(conv):
    if not conv:
        return None
    return {k: v for k, v in conv.items() if k != "client_id"}


@app.get("/manager")
def manager_console():
    return render_template("manager.html")


@app.get("/api/conversations/<int:conv_id>/live")
def api_conversation_live(conv_id):
    conv = database.get_conversation(g.client_id, conv_id)
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)
    after_msg_id = request.args.get("after_msg_id", 0, type=int) or 0
    after_sig_id = request.args.get("after_signal_id", 0, type=int) or 0

    handoff = database.get_active_handoff_for_conversation(conv_id)
    messages = database.get_messages_global(conv_id, after_id=after_msg_id)
    signals = (
        database.get_handoff_signals(handoff["id"], "customer", after_id=after_sig_id)
        if handoff
        else []
    )
    wa_log = database.get_whatsapp_log(conv_id, "followup") if conv.get("call_status") == "ended" else None
    return jsonify({
        "success": True,
        "conversation": conv,
        "handoff": handoff,
        "messages": messages,
        "signals": signals,
        "whatsapp": wa_log,
    })


@app.get("/api/handoffs")
def api_list_handoffs():
    status = request.args.get("status", "all")
    if status not in ("all", "pending", "accepted", "resolved", "cancelled"):
        status = "all"
    handoffs = database.list_handoffs(status=status)
    pending_count = sum(1 for h in database.list_handoffs(status="pending"))
    return jsonify({
        "success": True,
        "handoffs": handoffs,
        "pending_count": pending_count,
    })


@app.get("/api/handoffs/<int:handoff_id>")
def api_get_handoff(handoff_id):
    handoff = database.get_handoff(handoff_id)
    if handoff is None:
        raise ApiError("Handoff request not found.", "not_found", 404)
    after_msg_id = request.args.get("after_msg_id", 0, type=int) or 0
    after_sig_id = request.args.get("after_signal_id", 0, type=int) or 0
    conv = database.get_conversation_global(handoff["conversation_id"])
    messages = database.get_messages_global(handoff["conversation_id"], after_id=after_msg_id)
    signals = database.get_handoff_signals(handoff_id, "manager", after_id=after_sig_id)
    return jsonify({
        "success": True,
        "handoff": handoff,
        "conversation": _safe_public_conv(conv),
        "messages": messages,
        "signals": signals,
    })


@app.post("/api/handoffs/<int:handoff_id>/accept")
def api_accept_handoff(handoff_id):
    body = get_json_body() if request.is_json else {}
    manager_name = (body.get("manager_name") or "Manager").strip()[:60] or "Manager"

    handoff = database.get_handoff(handoff_id)
    if handoff is None:
        raise ApiError("Handoff request not found.", "not_found", 404)
    if handoff["status"] in ("resolved", "cancelled"):
        raise ApiError("This handoff request is already closed.", "bad_handoff_state", 400)

    was_pending = handoff["status"] == "pending"
    updated = database.accept_handoff(
        handoff_id, manager_name=manager_name, manager_client_id=g.client_id
    )
    notice_msg = None
    if was_pending:
        conv = database.get_conversation_global(updated["conversation_id"])
        lang = (conv or {}).get("language") or Config.DEFAULT_LANGUAGE
        notice_text = (
            f"{manager_name} has joined this browser session. AI responses are now paused."
        )
        notice_msg = database.add_handoff_message(
            handoff_id,
            "assistant",
            notice_text,
            language=lang,
            input_type="text",
            sender_type="manager",
            sender_name=manager_name,
        )

    conv = database.get_conversation_global(updated["conversation_id"])
    return jsonify({
        "success": True,
        "handoff": updated,
        "conversation": _safe_public_conv(conv),
        "notice_message": notice_msg,
    })


@app.post("/api/handoffs/<int:handoff_id>/message")
@rate_limited
def api_handoff_message(handoff_id):
    handoff = database.get_handoff(handoff_id)
    if handoff is None:
        raise ApiError("Handoff request not found.", "not_found", 404)
    if handoff["status"] != "accepted":
        raise ApiError("Accept the handoff request before sending manager messages.", "bad_handoff_state", 400)

    conv = database.get_conversation_global(handoff["conversation_id"])
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)

    is_multipart = bool(request.files)
    lang_param = parse_language(
        request.form.get("language") if is_multipart else (get_json_body().get("language") or conv.get("language")),
        allow_auto=True,
    )
    voice_output = parse_bool(
        request.form.get("voice_output", "true") if is_multipart else get_json_body().get("voice_output", True)
    )
    manager_name = (
        (request.form.get("manager_name") if is_multipart else get_json_body().get("manager_name"))
        or handoff.get("manager_name")
        or "Manager"
    ).strip()[:60] or "Manager"

    lang = conv.get("language") or Config.DEFAULT_LANGUAGE if lang_param == "auto" else lang_param
    file = request.files.get("audio") if is_multipart else None
    raw_text = request.form.get("text") if is_multipart else get_json_body().get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""

    audio_id = None
    audio_bytes = None
    input_type = "text"
    audio_mime = "audio/wav"
    audio_dur = 0.0

    if file is not None and file.filename:
        ext = os.path.splitext(file.filename)[1].lower().lstrip(".")
        if ext not in Config.ALLOWED_AUDIO_EXTENSIONS:
            allowed = ", ".join(sorted(Config.ALLOWED_AUDIO_EXTENSIONS))
            raise ApiError(f"Unsupported audio type '.{ext}'. Allowed: {allowed}.", "bad_format", 400)
        path = os.path.join(Config.UPLOAD_FOLDER, f"{uuid.uuid4().hex}.{ext}")
        file.save(path)
        try:
            with open(path, "rb") as f:
                audio_bytes = f.read()
            audio_mime = f"audio/{ext}" if ext != "wav" else "audio/wav"
            audio_dur = wav_seconds(path) if ext == "wav" else 0.0
            input_type = "voice"
            if not text:
                try:
                    stt_res = transcribe_audio(path, lang_param)
                    text = stt_res["text"]
                    lang = stt_res["language"] or lang
                except STTError as exc:
                    logger.warning("Manager audio STT fallback (%s): %s", exc.code, exc.message)
                    text = "[Manager voice message]"
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    elif not text:
        raise ApiError("Message text or audio is required.", "empty_question", 400)
    elif voice_output:
        audio_block, _ = _synthesize_optional(text, lang, True)
        if audio_block and audio_block.get("base64"):
            try:
                audio_bytes = base64.b64decode(audio_block["base64"])
                audio_mime = audio_block.get("mime") or "audio/wav"
            except Exception:
                audio_bytes = None

    if audio_bytes:
        audio_id = database.save_handoff_audio(
            handoff_id, "manager", audio_bytes, mime_type=audio_mime, duration=audio_dur
        )

    msg = database.add_handoff_message(
        handoff_id,
        "assistant",
        text,
        language=lang,
        input_type=input_type,
        sender_type="manager",
        sender_name=manager_name,
        audio_id=audio_id,
    )
    if audio_id is not None and msg is not None:
        database.attach_handoff_audio_message(audio_id, msg["id"])

    return jsonify({
        "success": True,
        "message": msg,
        "audio_url": f"/api/handoffs/{handoff_id}/audio/{audio_id}" if audio_id else None,
        "handoff": database.get_handoff(handoff_id),
    })


@app.post("/api/handoffs/<int:handoff_id>/resolve")
def api_resolve_handoff(handoff_id):
    handoff = database.get_handoff(handoff_id)
    if handoff is None:
        raise ApiError("Handoff request not found.", "not_found", 404)

    body = get_json_body() if request.is_json else {}
    end_call_flag = parse_bool(body.get("end_call", True))
    conv = database.get_conversation_global(handoff["conversation_id"])
    lang = (conv or {}).get("language") or Config.DEFAULT_LANGUAGE
    manager_name = handoff.get("manager_name") or "Manager"

    closing_text = (body.get("closing_text") or "").strip()
    if not closing_text:
        closing_text = (
            "Thank you for speaking with us. This live session has now ended."
            if end_call_flag
            else f"{manager_name} has resolved the handoff. VoiceMate AI is active again."
        )

    closing_msg = database.add_handoff_message(
        handoff_id,
        "assistant",
        closing_text,
        language=lang,
        input_type="text",
        sender_type="manager" if end_call_flag else "system",
        sender_name=manager_name,
    )
    if closing_msg and conv is not None:
        _schedule_message_tts(conv["client_id"], conv["id"], closing_msg, lang)
    updated_handoff = database.resolve_handoff(handoff_id, end_call=end_call_flag)

    wa_result = None
    updated_conv = database.get_conversation_global(handoff["conversation_id"])
    if end_call_flag and updated_conv is not None:
        updated_conv, wa_result = _finalize_call_and_followup(
            updated_conv["client_id"], updated_conv["id"], lang
        )

    return jsonify({
        "success": True,
        "handoff": updated_handoff,
        "conversation": _safe_public_conv(updated_conv),
        "closing_message": closing_msg,
        "whatsapp": wa_result,
    })


@app.post("/api/handoffs/<int:handoff_id>/signal")
def api_post_handoff_signal(handoff_id):
    handoff = database.get_handoff(handoff_id)
    if handoff is None:
        raise ApiError("Handoff request not found.", "not_found", 404)
    body = get_json_body()
    sender_role = body.get("sender_role")
    signal_type = body.get("signal_type")
    payload = body.get("payload")
    if sender_role not in ("customer", "manager"):
        raise ApiError("sender_role must be 'customer' or 'manager'.", "bad_request", 400)
    if signal_type not in ("offer", "answer", "ice", "bye"):
        raise ApiError("Unsupported signal_type.", "bad_request", 400)
    if payload is None:
        raise ApiError("Signal payload is required.", "bad_request", 400)

    payload_str = payload if isinstance(payload, str) else json.dumps(payload)
    sig = database.add_handoff_signal(handoff_id, sender_role, signal_type, payload_str)
    return jsonify({"success": True, "signal": sig})


@app.get("/api/handoffs/<int:handoff_id>/audio/<int:audio_id>")
def api_get_handoff_audio(handoff_id, audio_id):
    item = database.get_handoff_audio(handoff_id, audio_id)
    if item is None:
        raise ApiError("Handoff audio clip not found.", "not_found", 404)
    return Response(item["audio"], mimetype=item.get("mime_type") or "audio/wav")


@app.delete("/api/handoffs/<int:handoff_id>")
def api_delete_handoff(handoff_id):
    deleted = database.delete_handoff(handoff_id)
    if deleted is None:
        raise ApiError("Handoff request not found.", "not_found", 404)
    return jsonify({"success": True, **deleted})


# =====================================================================
# Conversation Summaries & Transcript Export
# =====================================================================
@app.post("/api/conversations/<int:conv_id>/summary")
@rate_limited
def api_conversation_summary(conv_id):
    conv = database.get_conversation(g.client_id, conv_id)
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)
    messages = database.get_messages(g.client_id, conv_id)
    lang = conv.get("language") or Config.DEFAULT_LANGUAGE
    summary = summarize_conversation(messages, lang)
    updated = database.update_conversation_summary(g.client_id, conv_id, summary)
    return jsonify({"success": True, "conversation": updated, "summary": summary})


@app.get("/api/conversations/<int:conv_id>/transcript")
def api_conversation_transcript(conv_id):
    conv = database.get_conversation(g.client_id, conv_id)
    if conv is None:
        raise ApiError("Conversation not found.", "not_found", 404)
    messages = database.get_messages(g.client_id, conv_id)

    if request.args.get("format") == "txt":
        lines = [
            f"Conversation #{conv['id']} - {conv['title']}",
            f"Type: {conv.get('session_type', 'chat')} | Language: {conv.get('language', 'en')} | Status: {conv.get('call_status', 'active')}",
            f"Started: {conv.get('started_at') or conv.get('created_at')} | Ended: {conv.get('ended_at') or '-'}",
        ]
        if conv.get("duration_seconds") is not None:
            lines.append(f"Duration: {conv['duration_seconds']}s")
        if conv.get("summary"):
            lines.append(f"Summary: {conv['summary']}")
        lines.append("-" * 60)
        for m in messages:
            who = "Customer" if m["role"] == "user" else "Agent"
            lines.append(f"[{m['created_at']}] {who} ({m['input_type']}): {m['content']}")
        body = "\n".join(lines) + "\n"
        return Response(
            body,
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="voicemate_transcript_{conv_id}.txt"'},
        )

    return jsonify({
        "success": True,
        "conversation": conv,
        "messages": messages,
        "summary": conv.get("summary", ""),
        "duration_seconds": conv.get("duration_seconds"),
    })


# =====================================================================
# Run the development server on your computer:  python app.py
# (On Render, gunicorn starts the app instead.)
# =====================================================================
# if __name__ == "__main__":
#     app.run(host="127.0.0.1", port=5000, debug=True)
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )