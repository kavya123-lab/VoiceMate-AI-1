# import os
# from dotenv import load_dotenv

# # Read the .env file once, here. Every other file imports from this module.
# load_dotenv()

# BASE_DIR = os.path.abspath(os.path.dirname(__file__))


# class Config:
#     # ---------- Flask ----------
#     SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me")

#     # ---------- Gnani credentials and endpoints ----------
#     GNANI_API_KEY = os.getenv("GNANI_API_KEY")
#     GNANI_STT_URL = os.getenv("GNANI_STT_URL", "https://api.vachana.ai/stt/v3")
#     GNANI_TTS_URL = os.getenv(
#         "GNANI_TTS_URL", "https://api.vachana.ai/api/v1/tts/inference"
#     )

#     # ---------- Models (verified in Phase 2) ----------
#     STT_MODEL = "prisma-v3.0"            # main speech-to-text model
#     STT_FALLBACK_MODEL = "prisma-v2.5"   # used if v3.0 fails
#     TTS_MODEL = "timbre-v2.5"

#     # ---------- Network ----------
#     REQUEST_TIMEOUT = 60                 # seconds before we give up on an API call

#     # ---------- Audio upload rules ----------
#     UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
#     MAX_CONTENT_LENGTH = 5 * 1024 * 1024   # 5 MB: Flask rejects bigger requests
#     ALLOWED_AUDIO_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "aac", "m4a"}
#     MAX_AUDIO_SECONDS = 30               # Gnani REST limit per request
#     MIN_AUDIO_SECONDS = 0.3              # shorter clips are treated as empty

#     # ---------- Database ----------
#     DATABASE_PATH = os.path.join(BASE_DIR, "voicemate.db")

#     # ---------- Languages ----------
#     # key = what the frontend sends. Every language here passed our Phase 2 test.
#     LANGUAGES = {
#         "en": {
#             "label": "English",
#             "native": "English",
#             "stt_code": "en-IN",
#             "tts_code": "en-IN",
#             "tts_voice": "Kaveri",
#             "llm_name": "English",
#         },
#         "hi": {
#             "label": "Hindi",
#             "native": "हिन्दी",
#             "stt_code": "hi-IN",
#             "tts_code": "hi-IN",
#             "tts_voice": "Nalini",
#             "llm_name": "Hindi",
#         },
#         "gu": {
#             "label": "Gujarati",
#             "native": "ગુજરાતી",
#             "stt_code": "gu-IN",
#             "tts_code": "gu-IN",
#             "tts_voice": "Falak",
#             "llm_name": "Gujarati",
#         },
#     }
#     DEFAULT_LANGUAGE = "en"


# def validate_config():
#     """Stop early with a clear message if something important is missing."""
#     problems = []
#     if not Config.GNANI_API_KEY or Config.GNANI_API_KEY == "paste_your_real_key_here":
#         problems.append("GNANI_API_KEY is missing in the .env file.")
#     if Config.SECRET_KEY == "dev-only-change-me":
#         print("WARNING: using the default SECRET_KEY. Set a real one before deploying.")
#     if problems:
#         raise RuntimeError(" ".join(problems))


# def get_language(lang_key):
#     """Return the settings for a language, or None if it is unsupported."""
#     return Config.LANGUAGES.get(lang_key)
import os
from dotenv import load_dotenv

# Read the .env file once, here. Every other file imports from this module.
load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    # ---------- Flask ----------
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me")

    # ---------- Gnani credentials and endpoints ----------
    GNANI_API_KEY = os.getenv("GNANI_API_KEY")
    GNANI_STT_URL = os.getenv("GNANI_STT_URL", "https://api.vachana.ai/stt/v3")
    GNANI_TTS_URL = os.getenv(
        "GNANI_TTS_URL", "https://api.vachana.ai/api/v1/tts/inference"
    )

    # ---------- Models (verified in Phase 2) ----------
    STT_MODEL = "prisma-v3.0"            # main speech-to-text model
    STT_FALLBACK_MODEL = "prisma-v2.5"   # used if v3.0 fails
    TTS_MODEL = "timbre-v2.5"

    # ---------- LLM (Sarvam, verified in Phase 4) ----------
    LLM_API_KEY = os.getenv("LLM_API_KEY")
    LLM_API_URL = os.getenv("LLM_API_URL", "https://api.sarvam.ai/v1/chat/completions")
    LLM_MODEL = os.getenv("LLM_MODEL", "sarvam-105b-conversations")
    LLM_TEMPERATURE = 0.4
    LLM_MAX_TOKENS = 500          # keeps answers short and cheap
    MAX_HISTORY_MESSAGES = 10     # how many earlier messages we send for context
    MAX_QUESTION_CHARS = 1000     # longest question we accept

    # ---------- Network ----------
    REQUEST_TIMEOUT = 60                 # seconds before we give up on an API call

    # ---------- Audio & PDF upload rules ----------
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    MAX_AUDIO_BYTES = 5 * 1024 * 1024      # 5 MB limit for voice uploads
    MAX_PDF_BYTES = 50 * 1024 * 1024       # 50 MB limit for company PDF uploads
    MAX_CONTENT_LENGTH = MAX_PDF_BYTES     # Flask request limit covers PDF uploads
    ALLOWED_AUDIO_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "aac", "m4a"}
    ALLOWED_PDF_EXTENSIONS = {"pdf"}
    MAX_AUDIO_SECONDS = 30               # Gnani REST limit per request
    MIN_AUDIO_SECONDS = 0.3              # shorter clips are treated as empty

    # ---------- Knowledge Base (RAG) & Persistent Storage ----------
    KB_UPLOAD_FOLDER = os.path.join(BASE_DIR, "kb_uploads")
    CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
    CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "company_knowledge_base")
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    RAG_CHUNK_SIZE = 700
    RAG_CHUNK_OVERLAP = 120
    RAG_TOP_K = 5
    RAG_MAX_DISTANCE = 0.65
    RAG_CONFIDENCE_THRESHOLD = float(os.getenv("RAG_CONFIDENCE_THRESHOLD", "0.45"))

    # ---------- PDF Extraction, OCR & Vision AI ----------
    PDF_OCR_MIN_CHARS = int(os.getenv("PDF_OCR_MIN_CHARS", "100"))
    PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "150"))
    MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
    MISTRAL_OCR_URL = os.getenv("MISTRAL_OCR_URL", "https://api.mistral.ai/v1/ocr")
    MISTRAL_OCR_MODEL = os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-latest")
    MISTRAL_OCR_CONNECT_TIMEOUT = int(os.getenv("MISTRAL_OCR_CONNECT_TIMEOUT", "15"))
    MISTRAL_OCR_TIMEOUT = int(os.getenv("MISTRAL_OCR_TIMEOUT", "120"))
    MISTRAL_OCR_MAX_RETRIES = int(os.getenv("MISTRAL_OCR_MAX_RETRIES", "3"))
    MISTRAL_OCR_RETRY_DELAY = float(os.getenv("MISTRAL_OCR_RETRY_DELAY", "2.0"))
    MISTRAL_OCR_MAX_PDF_BYTES = int(os.getenv("MISTRAL_OCR_MAX_PDF_BYTES", "1500000"))
    VISION_API_KEY = os.getenv("VISION_API_KEY") or os.getenv("GEMINI_API_KEY")
    VISION_MODEL = os.getenv("VISION_MODEL", "gemini-2.5-flash")
    VISION_TIMEOUT = int(os.getenv("VISION_TIMEOUT", "60"))
    VISION_MAX_RETRIES = int(os.getenv("VISION_MAX_RETRIES", "3"))
    MAX_VISION_PAGES_PER_DOC = int(os.getenv("MAX_VISION_PAGES_PER_DOC", "40"))
    WEB_CRAWL_MAX_PAGES = int(os.getenv("WEB_CRAWL_MAX_PAGES", "150"))
    WEB_CRAWL_TIMEOUT = int(os.getenv("WEB_CRAWL_TIMEOUT", "15"))
    WEB_CRAWL_MAX_VISION_IMAGES = int(os.getenv("WEB_CRAWL_MAX_VISION_IMAGES", "6"))

    # ---------- Meta WhatsApp Cloud API (Test Number Integration) ----------
    WHATSAPP_ACCESS_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN")
    WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    WHATSAPP_API_VERSION = os.getenv("WHATSAPP_API_VERSION", "v21.0")
    WHATSAPP_TEST_SENDER = os.getenv("WHATSAPP_TEST_SENDER", "")
    WHATSAPP_TIMEOUT = int(os.getenv("WHATSAPP_TIMEOUT", "20"))

    # ---------- Database ----------
    DATABASE_PATH = os.path.join(BASE_DIR, "voicemate.db")

    # ---------- Languages ----------
    # key = what the frontend sends. Every language here passed our Phase 2 test.
    LANGUAGES = {
        "en": {
            "label": "English",
            "native": "English",
            "stt_code": "en-IN",
            "tts_code": "en-IN",
            "tts_voice": os.getenv("TTS_VOICE_EN", "Kaveri"),
            "tts_speed": float(os.getenv("TTS_SPEED_EN", "0.91")),
            "llm_name": "English",
        },
        "hi": {
            "label": "Hindi",
            "native": "हिन्दी",
            "stt_code": "hi-IN",
            "tts_code": "hi-IN",
            "tts_voice": os.getenv("TTS_VOICE_HI", "Nalini"),
            "tts_speed": float(os.getenv("TTS_SPEED_HI", "1.0")),
            "llm_name": "Hindi",
        },
        "gu": {
            "label": "Gujarati",
            "native": "ગુજરાતી",
            "stt_code": "gu-IN",
            "tts_code": "gu-IN",
            "tts_voice": os.getenv("TTS_VOICE_GU", "Falak"),
            "tts_speed": float(os.getenv("TTS_SPEED_GU", "1.14")),
            "llm_name": "Gujarati",
        },
    }
    DEFAULT_LANGUAGE = "en"


def validate_config():
    """Stop early with a clear message if something important is missing."""
    problems = []
    if not Config.GNANI_API_KEY or Config.GNANI_API_KEY == "paste_your_real_key_here":
        problems.append("GNANI_API_KEY is missing in the .env file.")
    if not Config.LLM_API_KEY or "paste_your" in Config.LLM_API_KEY:
        problems.append("LLM_API_KEY is missing in the .env file.")
    if Config.SECRET_KEY == "dev-only-change-me":
        print("WARNING: using the default SECRET_KEY. Set a real one before deploying.")
    if problems:
        raise RuntimeError(" ".join(problems))


def get_language(lang_key):
    """Return the settings for a language, or None if it is unsupported."""
    return Config.LANGUAGES.get(lang_key)


def get_tts_voice(lang_key):
    """Return the configured TTS voice name for a language key."""
    info = Config.LANGUAGES.get(lang_key) or Config.LANGUAGES.get(Config.DEFAULT_LANGUAGE) or {}
    return info.get("tts_voice", "Kaveri")