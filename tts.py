import io
import logging
import struct
import time
import wave

import requests
from requests.adapters import HTTPAdapter

from config import Config, get_language

logger = logging.getLogger(__name__)

_tts_session = requests.Session()
_tts_session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8))
_tts_session.mount("http://", HTTPAdapter(pool_connections=4, pool_maxsize=8))

# 16 kHz mono 16-bit WAV: this exact setting was tested in Phase 2 and works with Prisma too.
AUDIO_CONFIG = {
    "sample_rate": 16000,
    "num_channels": 1,
    "sample_width": 2,
    "encoding": "linear_pcm",
    "container": "wav",
}

# Our own safety limit (not a number from Gnani's docs). Answers are already short.
MAX_TTS_CHARS = 1500


class TTSError(Exception):
    """An error with a friendly message that is safe to show to the user."""

    def __init__(self, message, code="tts_error"):
        super().__init__(message)
        self.message = message
        self.code = code


def fix_wav_header(audio):
    """
    Timbre streams audio, so its WAV header contains a placeholder length.
    We rewrite the two size fields with the real values so every player is happy.
    """
    if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return audio  # not a WAV we understand: return it untouched

    marker = audio.find(b"data", 12)
    if marker == -1:
        return audio

    data_start = marker + 8                      # 4 bytes "data" + 4 bytes size
    data_size = len(audio) - data_start
    riff_size = len(audio) - 8

    return (
        audio[:4]
        + struct.pack("<I", riff_size)           # real total size
        + audio[8:marker + 4]                    # "WAVE", format chunk, "data"
        + struct.pack("<I", data_size)           # real audio size
        + audio[data_start:]                     # the audio itself
    )


def _adjust_wav_speed(audio_bytes, speed):
    """
    Adjust speech playback speed (without altering pitch) using WSOLA overlap-add
    on 16-bit mono PCM WAV audio so voices sound natural, clear, and well-paced.
    """
    if abs(speed - 1.0) < 0.01:
        return audio_bytes
    try:
        import numpy as np
    except ImportError:
        return audio_bytes

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            raw = w.readframes(w.getnframes())
    except Exception:
        return audio_bytes

    if not raw or width != 2 or channels != 1 or rate < 8000:
        return audio_bytes

    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    n = len(x)
    win_len = max(256, int(round(0.040 * rate)))
    if win_len % 4 != 0:
        win_len += 4 - (win_len % 4)
    if n < win_len * 2:
        return audio_bytes

    hs = win_len // 4
    tol = hs
    corr_len = win_len // 2
    ha_f = hs * float(speed)
    num_frames = max(1, int((n - win_len) / max(1e-3, ha_f)) + 1)

    out_len = (num_frames - 1) * hs + win_len
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    window = np.hanning(win_len).astype(np.float32)

    out[:win_len] += x[:win_len] * window
    norm[:win_len] += window
    prev_xa = 0

    for k in range(1, num_frames):
        ys = k * hs
        target_xa = int(round(k * ha_f))
        if target_xa + win_len > n:
            break

        nat = prev_xa + hs
        lo = max(0, target_xa - tol)
        hi = min(n - win_len, target_xa + tol)
        best_xa = target_xa

        if hi > lo and nat + corr_len <= n:
            ref = x[nat:nat + corr_len]
            ref_e = float(np.dot(ref, ref))
            if ref_e > 1e-6:
                span = x[lo:hi + corr_len]
                # Slide correlation across candidate windows without Python inner loops
                shape = (hi - lo + 1, corr_len)
                strides = (span.strides[0], span.strides[0])
                cands = np.lib.stride_tricks.as_strided(span, shape=shape, strides=strides)
                dots = cands @ ref
                energies = np.einsum("ij,ij->i", cands, cands)
                scores = dots / np.sqrt(np.maximum(energies * ref_e, 1e-12))
                best_xa = lo + int(np.argmax(scores))

        out[ys:ys + win_len] += x[best_xa:best_xa + win_len] * window
        norm[ys:ys + win_len] += window
        prev_xa = best_xa

    valid = norm > 1e-6
    out[valid] /= norm[valid]
    # Trim any trailing zero padding beyond the last populated frame
    last_nz = int(np.flatnonzero(valid)[-1]) + 1 if np.any(valid) else out_len
    pcm_i16 = np.clip(np.round(out[:last_nz] * 32768.0), -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_wav:
        out_wav.setnchannels(1)
        out_wav.setsampwidth(2)
        out_wav.setframerate(rate)
        out_wav.writeframes(pcm_i16.tobytes())
    return buf.getvalue()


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


def _post_to_timbre(payload):
    """One request, with one retry for temporary problems. Returns the audio bytes."""
    headers = {
        "Content-Type": "application/json",
        "X-API-Key-ID": Config.GNANI_API_KEY,
    }

    last_error = None
    for attempt in (1, 2):
        try:
            response = _tts_session.post(
                Config.GNANI_TTS_URL,
                headers=headers,
                json=payload,
                timeout=Config.REQUEST_TIMEOUT,
            )
        except requests.Timeout:
            last_error = TTSError("Voice generation took too long.", "timeout")
        except requests.ConnectionError:
            last_error = TTSError("Could not reach the voice service. Check your internet.", "connection")
        else:
            if response.status_code == 200:
                content_type = response.headers.get("Content-Type", "")
                if not response.content or "json" in content_type.lower():
                    logger.error("Timbre returned 200 but no audio: %s", response.text[:200])
                    raise TTSError("The voice service did not return any audio.", "no_audio")
                return response.content

            detail = _extract_error_message(response)
            logger.error("Timbre returned %s: %s", response.status_code, detail)
            code = response.status_code

            if code in (401, 403):
                raise TTSError("The voice service rejected the API key or the credits are used up.", "auth")
            if code == 400:
                raise TTSError("The voice service could not read this text.", "bad_request")
            if code == 429:
                last_error = TTSError("The voice service is busy. Please try again in a moment.", "rate_limit")
            elif code >= 500:
                last_error = TTSError("The voice service is having problems.", "server_error")
            else:
                raise TTSError(f"Unexpected voice service error ({code}).", "unexpected")

        # Only temporary problems reach this point: wait briefly, then retry once
        if attempt == 1:
            logger.warning("Temporary Timbre problem (%s). Retrying once...", last_error.code)
            time.sleep(1.5)

    raise last_error


def synthesize_speech(text, lang_key, voice=None):
    """
    Turn text into speech.
    Returns: WAV audio as bytes.
    Raises : TTSError (with a friendly message) if anything goes wrong.
    """
    language = get_language(lang_key)
    if language is None:
        raise TTSError(f"Language '{lang_key}' is not supported yet.", "unsupported_language")

    text = (text or "").strip()
    if not text:
        raise TTSError("There is no text to speak.", "empty_text")
    if len(text) > MAX_TTS_CHARS:
        # Cut at the last sentence end before the limit so the voice doesn't stop mid-word
        cut = text[:MAX_TTS_CHARS]
        for stop in ("।", ".", "?", "!"):
            pos = cut.rfind(stop)
            if pos > MAX_TTS_CHARS // 2:
                cut = cut[: pos + 1]
                break
        text = cut

    selected_voice = (voice or "").strip() or language["tts_voice"]
    raw_speed = language.get("tts_speed", 1.0)
    try:
        speed = round(max(0.75, min(1.30, float(raw_speed))), 2)
    except (TypeError, ValueError):
        speed = 1.0

    payload = {
        "text": text,
        "voice": selected_voice,
        "model": Config.TTS_MODEL,
        "language": language["tts_code"],
        "speed": 1.0,
        "audio_config": AUDIO_CONFIG,
    }

    audio = fix_wav_header(_post_to_timbre(payload))
    return _adjust_wav_speed(audio, speed)


# ---------- Manual test: python tts.py <language_key> ["your text"] ----------
if __name__ == "__main__":
    import sys
    import wave

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)

    SAMPLES = {
        "en": "Photosynthesis is how plants make food from sunlight, water and air.",
        "hi": "प्रकाश संश्लेषण वह प्रक्रिया है जिससे पौधे सूरज की रोशनी से अपना भोजन बनाते हैं।",
        "gu": "પ્રકાશસંશ્લેષણ એ છોડની સૂર્યપ્રકાશથી ખોરાક બનાવવાની રીત છે.",
    }

    if len(sys.argv) < 2:
        raise SystemExit('Usage: python tts.py <language_key: en|hi|gu> ["optional text"]')

    lang = sys.argv[1]
    sample_text = sys.argv[2] if len(sys.argv) > 2 else SAMPLES.get(lang, "")

    try:
        wav_bytes = synthesize_speech(sample_text, lang)
    except TTSError as e:
        raise SystemExit(f"TTS ERROR [{e.code}]: {e.message}")

    out_file = f"test_speech_{lang}.wav"
    with open(out_file, "wb") as f:
        f.write(wav_bytes)

    with wave.open(out_file, "rb") as w:
        seconds = w.getnframes() / float(w.getframerate())
    print(f"SUCCESS: saved {out_file} | {len(wav_bytes)} bytes | {seconds:.1f} seconds")