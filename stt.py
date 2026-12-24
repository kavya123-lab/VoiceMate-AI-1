import array
import logging
import math
import os
import re
import wave

import requests
from requests.adapters import HTTPAdapter

from config import Config, get_language

logger = logging.getLogger(__name__)

_stt_session = requests.Session()
_stt_session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8))
_stt_session.mount("http://", HTTPAdapter(pool_connections=4, pool_maxsize=8))

# Gnani accepts 8 kHz to 44.1 kHz audio only
MAX_SAMPLE_RATE = 44100
MIN_SAMPLE_RATE = 8000
MIN_SPEECH_PEAK = 0.012
MIN_SPEECH_RMS = 0.0025

MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "aac": "audio/aac",
    "m4a": "audio/mp4",
}


class STTError(Exception):
    """An error with a friendly message that is safe to show to the user."""

    def __init__(self, message, code="stt_error", fallback_ok=False):
        super().__init__(message)
        self.message = message
        self.code = code
        # True when trying the backup model might help (server trouble, timeout)
        self.fallback_ok = fallback_ok

def validate_audio(file_path):
    """Check the file BEFORE spending credits on it. Raises STTError if bad."""
    if not os.path.isfile(file_path):
        raise STTError("The audio file could not be found.", "no_file")

    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    if ext not in Config.ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(Config.ALLOWED_AUDIO_EXTENSIONS))
        raise STTError(f"Unsupported audio type '.{ext}'. Allowed: {allowed}.", "bad_format")

    size = os.path.getsize(file_path)
    if size == 0:
        raise STTError("The recording is empty. Please try again.", "empty_audio")
    if size > Config.MAX_AUDIO_BYTES:
        raise STTError("The audio file is too large.", "too_large")

    # We can measure duration and sample rate for WAV files with Python's built-in module
    if ext == "wav":
        try:
            with wave.open(file_path, "rb") as w:
                rate = w.getframerate()
                frame_bytes = w.getnchannels() * w.getsampwidth()
                header_frames = w.getnframes()
        except (wave.Error, EOFError):
            raise STTError("This is not a valid audio recording.", "invalid_audio")

        if not rate or not frame_bytes:
            raise STTError("This is not a valid audio recording.", "invalid_audio")

        # Some WAV files (including ones from streaming servers) carry a wrong
        # length in the header, so we also measure from the real file size.
        # The smaller number is the trustworthy one.
        real_frames = size // frame_bytes
        duration = min(header_frames, real_frames) / float(rate)

        if duration < Config.MIN_AUDIO_SECONDS:
            raise STTError("The recording is too short. Please speak a little longer.", "too_short")
        if duration > Config.MAX_AUDIO_SECONDS:
            raise STTError(
                f"The recording is longer than {Config.MAX_AUDIO_SECONDS} seconds. "
                "Please ask a shorter question.",
                "too_long",
            )
        if not (MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE):
            raise STTError(f"Unsupported audio sample rate: {rate} Hz.", "bad_sample_rate")

        # Reject pure-silence or near-flat background noise before spending STT credits
        try:
            with wave.open(file_path, "rb") as w:
                if w.getsampwidth() == 2 and w.getnchannels() in (1, 2):
                    raw_frames = w.readframes(min(w.getnframes(), rate * Config.MAX_AUDIO_SECONDS))
                    samples = array.array("h")
                    samples.frombytes(raw_frames)
                    if samples:
                        mean = sum(samples) / float(len(samples))
                        peak_norm = max(abs(x - mean) for x in samples) / 32768.0
                        rms_norm = math.sqrt(sum((x - mean) ** 2 for x in samples) / float(len(samples))) / 32768.0
                        if peak_norm < MIN_SPEECH_PEAK or rms_norm < MIN_SPEECH_RMS:
                            raise STTError("I couldn't hear any clear speech. Please try again.", "no_speech")
        except STTError:
            raise
        except Exception:
            pass
def _extract_error_message(response):
    """Read an error message from Gnani's reply without assuming its exact shape."""
    try:
        data = response.json()
    except ValueError:
        return response.text[:200]

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return err["message"]
        for key in ("message", "detail", "error"):
            if isinstance(data.get(key), str):
                return data[key]
    return str(data)[:200]


def _call_prisma(file_path, model, language_code):
    """Send one request to Prisma. Returns the parsed JSON or raises STTError."""
    form = {"language_code": language_code}
    # Prisma v2.5 is Gnani's default model, so we only send `model` for v3.0
    if model == Config.STT_MODEL:
        form["model"] = model

    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    mime = MIME_TYPES.get(ext, "application/octet-stream")

    try:
        with open(file_path, "rb") as f:
            response = _stt_session.post(
                Config.GNANI_STT_URL,
                headers={"X-API-Key-ID": Config.GNANI_API_KEY},
                files={"audio_file": (os.path.basename(file_path), f, mime)},
                data=form,
                timeout=Config.REQUEST_TIMEOUT,
            )
    except requests.Timeout:
        raise STTError("Speech recognition took too long. Please try again.", "timeout", fallback_ok=True)
    except requests.ConnectionError:
        raise STTError("Could not reach the speech service. Check your internet.", "connection", fallback_ok=True)

    if response.status_code == 200:
        try:
            return response.json()
        except ValueError:
            raise STTError("The speech service sent an unreadable reply.", "bad_reply", fallback_ok=True)

    detail = _extract_error_message(response)
    logger.error("Prisma %s returned %s: %s", model, response.status_code, detail)

    if response.status_code in (401, 403):
        raise STTError("The speech service rejected the API key or the credits are used up.", "auth")
    if response.status_code == 429:
        raise STTError("Too many requests right now. Please wait a moment and try again.", "rate_limit")
    if response.status_code == 400:
        raise STTError("The speech service could not process this audio.", "bad_request")
    if response.status_code >= 500:
        raise STTError("The speech service is having problems.", "server_error", fallback_ok=True)
    raise STTError(f"Unexpected speech service error ({response.status_code}).", "unexpected")


_NATIVE_HI_WORDS = {
    "है", "हैं", "हूँ", "हूं", "हो", "था", "थे", "थी", "का", "की", "के", "को", "में", "से", "पर",
    "ने", "भी", "तो", "ही", "या", "और", "लेकिन", "अगर", "क्योंकि", "क्या", "कैसे", "कब", "कहाँ",
    "कहां", "कौन", "क्यों", "कितना", "कितनी", "कितने", "नहीं", "नही", "हाँ", "हां", "जी", "मैं",
    "हम", "तुम", "आप", "यह", "वह", "ये", "वे", "मेरा", "मेरी", "मेरे", "आपका", "आपकी", "आपके",
    "हमारा", "हमारी", "मुझे", "हमें", "तुम्हें", "आपको", "उनको", "इसको", "उसको", "बताओ", "बताइए",
    "बताएं", "चाहिए", "सकता", "सकती", "सकते", "करना", "करें", "करो", "करता", "करती", "किया",
    "होता", "होती", "होते", "वाला", "वाली", "वाले", "नमस्ते", "धन्यवाद", "शुक्रिया", "अलविदा",
    "बंद", "चालू", "बस", "इतना", "सवाल", "जवाब", "जानकारी", "मदद", "अच्छा", "ठीक", "कुछ", "सब",
    "बहुत", "कृपया", "अभी", "फिर", "बाद", "पहले", "बारे", "साथ", "पास", "लिए",
}

_NATIVE_GU_WORDS = {
    "છે", "છો", "છું", "હતું", "હતો", "હતી", "હતા", "ના", "ની", "નું", "નાં", "ને", "માં", "થી",
    "પર", "માટે", "સાથે", "પાસે", "શું", "કેમ", "કેવી", "કેવો", "કેવું", "કેટલું", "કેટલા",
    "કેટલી", "ક્યાં", "કોણ", "ક્યારે", "નથી", "હા", "મને", "મારું", "મારી", "મારા", "મારે", "તમે",
    "તમારું", "તમારી", "તમારા", "તમારે", "આપણે", "આ", "તે", "એ", "કહો", "બતાવો", "જણાવો",
    "જોઈએ", "શકો", "શકું", "કરવું", "કરો", "કરવો", "આભાર", "નમસ્તે", "આવજો", "બંધ", "ચાલુ",
    "માહિતી", "મદદ", "બસ", "આટલું", "પૂછવું", "જવાબ", "સવાલ", "કંઈ", "કશું", "હવે", "પછી",
    "પહેલા", "વિશે", "કૃપા", "સારું", "બરાબર", "અને", "પણ", "તો", "જ",
}

_TRANSLIT_EN_WORDS = {
    # Devanagari transliterated English
    "प्लीज", "प्लीज़", "सेंड", "एंड", "द", "कॉल", "कोल", "ओके", "थैंक", "थैंक्यू", "थैंक्स",
    "यू", "नो", "यस", "आई", "वी", "ही", "शी", "इट", "इज", "आर", "वॉज", "वर", "विल", "कैन",
    "कैन्ट", "कांट", "कुड", "शुड", "हेल्प", "फ्रॉम", "फॉर", "विद", "इन", "ऑन", "एट", "टू",
    "ऑफ", "बाय", "गुडबाय", "हाय", "हेलो", "व्हाट", "व्हेन", "व्हेयर", "व्हाई", "हाउ", "हू",
    "व्हिच", "टेल", "मी", "अबाउट", "योर", "माय", "प्राइस", "प्लान", "स्टॉप", "डिसकनेक्ट",
    "वॉन्ट", "नीड", "थिंक", "नथिंग", "एल्स", "आन्सर्ड", "क्वेश्चन", "लैंग्वेज", "लैंगुएज",
    "टॉक", "लेटर", "दॅट्स", "दैट्स", "ऑल", "डोंट", "डजन्ट", "एनीथिंग", "फार्मटेक", "अक्षर",
    "वेबटेक", "मैनेजर", "ह्यूमन", "कनेक्ट", "ट्रांसफर", "स्टार्ट", "अवेलेबल", "कंपनी", "प्यारा",
    "हम्म", "हम", "सर", "मैम", "सॉरी", "एक्स्प्लेन", "डिटेल्स", "नंबर", "प्रोडक्ट", "सर्विस",
    # Gujarati transliterated English
    "પ્લીઝ", "સેન્ડ", "એન્ડ", "કૉલ", "કોલ", "ઓકે", "થેંક", "થેંક્યુ", "થેંક્સ", "યુ", "નો",
    "યસ", "કેન", "કેન્ટ", "હેલ્પ", "ફ્રોમ", "ફોર", "વિથ", "બાય", "ગુડબાય", "હેલો", "સ્ટોપ",
    "ડિસ્કનેક્ટ", "વોન્ટ", "નીડ", "નથિંગ", "એલ્સ", "ક્વેશ્ચન", "લેંગ્વેજ", "ટોક", "લેટર",
    "ધેટ્સ", "ઓલ", "ડોન્ટ", "એનીથિંગ", "પ્રોડક્ટ", "સર્વિસ", "પ્રાઇસ", "પ્લાન", "મેનેજર",
}

_ENGLISH_INDIC_VOWELS = ("\u0945", "\u0949", "\u0ac5", "\u0ac9")


def _has_unsupported_indic_script(text):
    """True when text uses an Indic script outside Devanagari/Gujarati (e.g. Gurmukhi, Tamil)."""
    for ch in text or "":
        o = ord(ch)
        if 0x0980 <= o <= 0x0A7F or 0x0B00 <= o <= 0x0D7F:
            return True
    return False


def _looks_like_transliterated_english(text):
    """
    Detect when Prisma indic-auto phonetically transliterated English speech into
    Devanagari/Gujarati (e.g. 'प्लीज सेंड द कॉल।', 'ओके, थैंक्यू।').
    Returns False if any native Hindi or Gujarati grammar word is present.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _has_unsupported_indic_script(cleaned):
        return True

    tokens = [t.strip(".,!?;:\"'()[]।॥-–—") for t in cleaned.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return False

    has_indic = any(0x0900 <= ord(c) <= 0x0AFF for c in cleaned)
    if not has_indic:
        return False

    if any(t in _NATIVE_HI_WORDS or t in _NATIVE_GU_WORDS for t in tokens):
        return False

    has_en_vowel = any(v in cleaned for v in _ENGLISH_INDIC_VOWELS)
    en_hits = sum(1 for t in tokens if t in _TRANSLIT_EN_WORDS)
    return has_en_vowel or en_hits >= 1


def _resolve_detected_language(detected_code, transcript, fallback="en"):
    """Map transcript script and Gnani Prisma detected_language_code to en|hi|gu."""
    has_gu = any(0x0A80 <= ord(ch) <= 0x0AFF for ch in (transcript or ""))
    has_hi = any(0x0900 <= ord(ch) <= 0x097F for ch in (transcript or ""))
    has_ascii = any("a" <= ch.lower() <= "z" for ch in (transcript or ""))

    if has_gu and not has_hi:
        return "gu"
    if has_hi and not has_gu:
        return "hi"
    if has_ascii and not has_gu and not has_hi and not _has_unsupported_indic_script(transcript):
        return "en"

    code = (detected_code or "").strip().lower()
    if code.startswith("hi"):
        return "hi"
    if code.startswith("gu"):
        return "gu"
    if code.startswith("en"):
        return "en"
    return fallback


def transcribe_audio(file_path, lang_key):
    """
    Turn an audio file into text.
    Supports lang_key='en'|'hi'|'gu' or 'auto' (using Prisma indic-auto detection).
    Returns: {"text": ..., "language": ..., "detected_language": ..., "model": ...}
    Raises:  STTError (with a friendly message) if anything goes wrong.
    """
    if lang_key == "auto":
        code = "indic-auto"
    else:
        language = get_language(lang_key)
        if language is None:
            raise STTError(f"Language '{lang_key}' is not supported yet.", "unsupported_language")
        code = language["stt_code"]

    validate_audio(file_path)

    try:
        result = _call_prisma(file_path, Config.STT_MODEL, code)
        used_model = Config.STT_MODEL
    except STTError as err:
        if not err.fallback_ok:
            raise
        logger.warning("Prisma v3.0 failed (%s). Trying fallback model.", err.code)
        result = _call_prisma(file_path, Config.STT_FALLBACK_MODEL, code)
        used_model = Config.STT_FALLBACK_MODEL

    text = (result.get("transcript") or "").strip()
    if not text or not any(ch.isalnum() for ch in text):
        raise STTError("I couldn't hear any speech. Please try again.", "no_speech")

    detected_code = result.get("detected_language_code")

    # If indic-auto transliterated English speech into Hindi/Gurmukhi/Gujarati, re-decode with en-IN
    if lang_key == "auto" and _looks_like_transliterated_english(text):
        try:
            en_res = _call_prisma(file_path, used_model, "en-IN")
            en_text = (en_res.get("transcript") or "").strip()
            if (
                en_text
                and any("a" <= ch.lower() <= "z" for ch in en_text)
                and not _has_unsupported_indic_script(en_text)
                and not any(0x0900 <= ord(ch) <= 0x0AFF for ch in en_text)
            ):
                logger.info("Corrected indic-auto transliteration '%s' -> '%s' (en-IN)", text, en_text)
                return {
                    "text": en_text,
                    "language": "en",
                    "detected_language": "en-IN",
                    "model": en_res.get("model", used_model),
                }
        except STTError as exc:
            logger.debug("en-IN re-transcription fallback skipped (%s)", exc.code)

    resolved_lang = (
        _resolve_detected_language(detected_code, text, fallback=Config.DEFAULT_LANGUAGE)
        if lang_key == "auto"
        else lang_key
    )

    return {
        "text": text,
        "language": resolved_lang,
        "detected_language": detected_code,
        "model": result.get("model", used_model),
    }


# ---------- Quick manual test: python stt.py <audio_file> <language_key> ----------
if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) != 3:
        raise SystemExit("Usage: python stt.py <audio_file> <language_key: en|hi|gu>")

    try:
        out = transcribe_audio(sys.argv[1], sys.argv[2])
        print("SUCCESS:", out)
    except STTError as e:
        print(f"STT ERROR [{e.code}]: {e.message}")