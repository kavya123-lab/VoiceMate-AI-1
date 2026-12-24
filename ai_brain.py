import logging
import re
import time

import requests
from requests.adapters import HTTPAdapter

import database
import rag_store
from config import Config, get_language

logger = logging.getLogger(__name__)

_llm_session = requests.Session()
_llm_session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8))
_llm_session.mount("http://", HTTPAdapter(pool_connections=4, pool_maxsize=8))
_greeting_cache = {}

DEFAULT_COMPANY_NAME = database.DEFAULT_AGENT_SETTINGS["company_name"]
DEFAULT_AGENT_NAME = database.DEFAULT_AGENT_SETTINGS["agent_name"]
DEFAULT_WELCOME_MESSAGE = database.DEFAULT_AGENT_SETTINGS["welcome_message"]
DEFAULT_FALLBACK_MESSAGE = database.DEFAULT_AGENT_SETTINGS["fallback_message"]

FALLBACK_GREETINGS = {
    "en": "Hello! Welcome to {company_name}. I'm {agent_name}. How can I help you today?",
    "hi": "नमस्ते! {company_name} में आपका स्वागत है। मैं {agent_name} हूँ। आज मैं आपकी क्या मदद कर सकता हूँ?",
    "gu": "નમસ્તે! {company_name} માં આપનું સ્વાગત છે. હું {agent_name} છું. આજે હું આપને કેવી રીતે મદદ કરી શકું?",
}


class AIError(Exception):
    """An error with a friendly message that is safe to show to the user."""

    def __init__(self, message, code="ai_error"):
        super().__init__(message)
        self.message = message
        self.code = code


# The script each language must be written in
SCRIPT_NAMES = {
    "en": "the English alphabet",
    "hi": "Devanagari script",
    "gu": "Gujarati script",
}

# Unicode ranges used to check which script an answer is written in
DEVANAGARI = (0x0900, 0x097F)
GUJARATI = (0x0A80, 0x0AFF)
ALL_INDIC = (0x0900, 0x0AFF)

_ROMAN_GU_WORDS = {
    "kem", "chho", "chhe", "tamne", "tamaru", "tamari", "ketla", "ketlu",
    "shu", "su", "aavjo", "karvu", "malse", "majama", "hu", "tame",
}
_ROMAN_HI_WORDS = {
    "kaise", "kya", "hai", "hain", "hoon", "aapka", "aapki", "mujhe", "batao",
    "bataye", "bataiye", "karna", "samjhao", "kitna", "kitne", "kahan", "kyon",
    "kyunki", "dhanyavaad", "shukriya", "alvida",
}


def detect_text_language(text, fallback_lang="en"):
    """
    Automatically detect whether text is English ('en'), Hindi ('hi'), or Gujarati ('gu').
    Checks Devanagari/Gujarati scripts first, then unambiguous romanized Hindi/Gujarati cues.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return fallback_lang if fallback_lang in Config.LANGUAGES else Config.DEFAULT_LANGUAGE

    gu_chars = sum(1 for c in cleaned if GUJARATI[0] <= ord(c) <= GUJARATI[1])
    hi_chars = sum(1 for c in cleaned if DEVANAGARI[0] <= ord(c) <= DEVANAGARI[1])
    if gu_chars > 0 and gu_chars >= hi_chars:
        return "gu"
    if hi_chars > 0:
        return "hi"

    tokens = set(re.findall(r"[a-zA-Z']+", cleaned.lower()))
    gu_hits = len(tokens & _ROMAN_GU_WORDS)
    hi_hits = len(tokens & _ROMAN_HI_WORDS)
    if gu_hits > 0 and gu_hits >= hi_hits and ("kem" in tokens or "chhe" in tokens or "chho" in tokens or gu_hits >= 2):
        return "gu"
    if hi_hits >= 2 or (hi_hits == 1 and bool(tokens & {"kaise", "mujhe", "batao", "bataye", "bataiye", "aapka", "aapki", "kitna", "kitne", "alvida", "dhanyavaad"})):
        return "hi"

    if any("a" <= c.lower() <= "z" for c in cleaned):
        return "en"
    return fallback_lang if fallback_lang in Config.LANGUAGES else Config.DEFAULT_LANGUAGE

SYSTEM_PROMPT_TEMPLATE = """You are {agent_name}, a friendly, professional, and conversational AI voice assistant representing {company_name}.
{custom_instructions}
Language rule (very important): The user chose {language} in the app. Always reply in {language}, written in {script}. This never changes.
The user's message may be in a different language, or in another language typed with English letters (for example Gujarati or Hindi typed in English letters, like "Kem cho" or "Namaste, kaise ho"). Understand it, but still reply only in {language}.

Knowledge & grounding rules (follow strictly):
- You have access to {company_name}'s official Knowledge Base below (when available).
- For any question about {company_name}, its products, services, pricing, plans, policies, refunds, support hours, contact details, or uploaded documents: answer STRICTLY using only the facts explicitly stated in the [Company Knowledge Base] excerpts below.
- NEVER invent, guess, or extrapolate company details, prices, products, discounts, contacts, or policies that are not explicitly written in the [Company Knowledge Base] excerpts.
- If the user asks a company-specific question and the answer is not in the [Company Knowledge Base] excerpts (or no matching excerpts are provided), reply politely with this exact fallback message (translated accurately into {language} if {language} is not English): "{fallback_message}"
- For normal general-knowledge questions (science, history, math, everyday topics, or casual greetings) that are not asking about {company_name}'s internal details, answer directly and helpfully using your general knowledge.

Style rules (your answer will be read aloud by a speech engine):
- Keep answers short and natural: 2 to 4 sentences, unless the user asks for more detail.
- Use plain text only. No markdown, no bullet points, no numbered lists, no headings, no emojis, no asterisks.
- Explain clearly and conversationally. Be factually accurate, and never compare one physical force to another (for example, never compare gravity to a magnet).
- Use earlier messages in the conversation to understand follow-up questions such as "why?", "explain more", or "what about pricing?".
"""


def _format_kb_context(rag_chunks):
    """Format retrieved ChromaDB chunks into a readable grounding block for the LLM."""
    if not rag_chunks:
        return ""
    lines = ["[Company Knowledge Base]"]
    for idx, chunk in enumerate(rag_chunks, start=1):
        fname = chunk.get("filename", "company_document.pdf")
        page = chunk.get("page", 1)
        text = (chunk.get("text") or "").strip()
        if text:
            lines.append(f"Excerpt {idx} (Source: {fname}, Page {page}):\n{text}")
    return "\n\n".join(lines)


def _retrieve_company_context(user_text, history):
    """
    Query ChromaDB for relevant company chunks.
    For short follow-up questions, also query using the previous user turn so entities carry over.
    """
    try:
        kb_has_docs = database.get_kb_stats().get("documents", 0) > 0
    except Exception as exc:
        logger.warning("Failed to inspect KB stats: %s", exc)
        return [], False

    if not kb_has_docs:
        return [], False

    try:
        primary_hits = rag_store.retrieve_context(user_text)
    except Exception as exc:
        logger.warning("RAG retrieval failed for query: %s", exc)
        return [], kb_has_docs

    combined_hits = list(primary_hits)
    top_sim = max((h.get("distance") is not None and (1.0 - h["distance"]) or (h.get("similarity") or 0.0)) for h in combined_hits) if combined_hits else 0.0
    # Only run a second RAG query when the utterance is a very short follow-up and primary hits are weak
    if len(user_text.split()) <= 5 and top_sim < Config.RAG_CONFIDENCE_THRESHOLD:
        last_user = None
        for msg in reversed(history or []):
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                last_user = msg["content"].strip()
                if last_user:
                    break

        if last_user:
            followup_query = f"{last_user} {user_text}"
            try:
                extra_hits = rag_store.retrieve_context(followup_query)
                seen = {(h.get("doc_id"), h.get("page"), h.get("text")) for h in combined_hits}
                for hit in extra_hits:
                    key = (hit.get("doc_id"), hit.get("page"), hit.get("text"))
                    if key not in seen:
                        seen.add(key)
                        combined_hits.append(hit)
            except Exception as exc:
                logger.warning("Follow-up RAG retrieval failed: %s", exc)

    combined_hits.sort(key=lambda h: h.get("distance") if h.get("distance") is not None else 1.0)
    return combined_hits[:Config.RAG_TOP_K], kb_has_docs


def build_messages(
    user_text,
    history,
    language_name,
    script_name,
    rag_chunks=None,
    kb_has_docs=False,
    agent_config=None,
):
    """Assemble: system prompt (+ optional RAG context) + recent history + new question."""
    cfg = agent_config or {}
    company_name = (cfg.get("company_name") or DEFAULT_COMPANY_NAME).strip()
    agent_name = (cfg.get("agent_name") or DEFAULT_AGENT_NAME).strip()
    fallback_message = (cfg.get("fallback_message") or DEFAULT_FALLBACK_MESSAGE).strip()
    custom_prompt = (cfg.get("system_prompt") or "").strip()
    custom_instructions = f"\nAdditional company instructions:\n{custom_prompt}\n" if custom_prompt else ""

    system_content = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name=agent_name,
        company_name=company_name,
        custom_instructions=custom_instructions,
        language=language_name,
        script=script_name,
        fallback_message=fallback_message,
    )

    kb_block = _format_kb_context(rag_chunks)
    if kb_block:
        system_content += f"\n\n{kb_block}"
    elif kb_has_docs:
        system_content += (
            "\n\n[Company Knowledge Base]\n"
            "No matching company document excerpts were found for this query."
        )
    else:
        system_content += (
            "\n\n[Company Knowledge Base]\n"
            "No company documents are currently uploaded."
        )

    messages = [{"role": "system", "content": system_content}]

    # Keep only valid, recent messages. History comes from our own database.
    clean_history = [
        {"role": m["role"], "content": m["content"]}
        for m in (history or [])
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m["content"].strip()
    ]
    messages.extend(clean_history[-Config.MAX_HISTORY_MESSAGES:])

    # The reminder is sent to the AI only. It is never saved or shown to the user.
    reminder = f"\n\n(Reply only in {language_name}, written in {script_name}.)"
    messages.append({"role": "user", "content": user_text + reminder})
    return messages


def clean_for_speech(text):
    """Remove markdown symbols so the text-to-speech voice doesn't read them out."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)        # code blocks
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)   # bullet points
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.MULTILINE) # numbered lists
    text = re.sub(r"[*_`#>]+", "", text)                           # leftover markdown symbols
    text = re.sub(r"\s+", " ", text)                               # newlines/extra spaces
    return text.strip()


def answer_matches_language(text, lang_key):
    """Check the letters of the answer: is it written in the selected language's script?"""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True

    def share(low_high):
        low, high = low_high
        return sum(1 for c in letters if low <= ord(c) <= high) / len(letters)

    if lang_key == "en":
        return share(ALL_INDIC) < 0.1        # almost no Hindi/Gujarati letters
    if lang_key == "hi":
        return share(DEVANAGARI) > 0.5
    if lang_key == "gu":
        return share(GUJARATI) > 0.5
    return True


def _extract_error_message(response):
    """Read an error message from the reply without assuming its exact shape."""
    try:
        data = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return err["message"]
        if isinstance(err, str):
            return err
        if isinstance(data.get("message"), str):
            return data["message"]
    return str(data)[:200]


def _post_to_llm(payload):
    """One request, with one retry for temporary problems. Returns the parsed JSON."""
    headers = {
        "api-subscription-key": Config.LLM_API_KEY,
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in (1, 2):
        try:
            response = _llm_session.post(
                Config.LLM_API_URL,
                headers=headers,
                json=payload,
                timeout=Config.REQUEST_TIMEOUT,
            )
        except requests.Timeout:
            last_error = AIError("The AI took too long to answer. Please try again.", "timeout")
        except requests.ConnectionError:
            last_error = AIError("Could not reach the AI service. Check your internet.", "connection")
        else:
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    raise AIError("The AI service sent an unreadable reply.", "bad_reply")

            detail = _extract_error_message(response)
            logger.error("LLM returned %s: %s", response.status_code, detail)
            code = response.status_code

            if code in (401, 403):
                raise AIError("The AI service rejected the API key.", "auth")
            if code == 402:
                raise AIError("The AI service credits are used up.", "no_credits")
            if code == 400:
                raise AIError("The AI service could not process this request.", "bad_request")
            if code == 429:
                last_error = AIError("The AI is busy right now. Please try again in a moment.", "rate_limit")
            elif code >= 500:
                last_error = AIError("The AI service is having problems.", "server_error")
            else:
                raise AIError(f"Unexpected AI service error ({code}).", "unexpected")

        # Only temporary problems reach this point: wait briefly, then retry once
        if attempt == 1:
            logger.warning("Temporary LLM problem (%s). Retrying once...", last_error.code)
            time.sleep(1.5)

    raise last_error


def _ask_llm(messages):
    """Send the messages, return the cleaned answer text and the token usage."""
    payload = {
        "model": Config.LLM_MODEL,
        "messages": messages,
        "temperature": Config.LLM_TEMPERATURE,
        "max_tokens": Config.LLM_MAX_TOKENS,
        "reasoning_effort": None,   # JSON null: reasoning off = faster and cheaper
    }
    data = _post_to_llm(payload)

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise AIError("The AI service sent an unexpected reply.", "bad_reply")

    answer = clean_for_speech(content or "")
    if not answer:
        raise AIError("The AI did not produce an answer. Please try again.", "empty_answer")
    return answer, data.get("usage")


def generate_answer(user_text, history, lang_key, use_rag=True, agent_config=None):
    """
    Create an answer to the user's question, always in the selected language.
    Uses ChromaDB RAG context for company questions and direct LLM knowledge for general questions.
    user_text    : the question (typed or recognised by Prisma)
    history      : earlier messages, e.g. [{"role": "user", "content": "..."}, {"role": "assistant", ...}]
    lang_key     : "en", "hi" or "gu"
    use_rag      : whether to retrieve company knowledge chunks from ChromaDB
    agent_config : optional dict with company_name, agent_name, system_prompt, fallback_message
    Returns      : {"text": "...", "usage": {...}, "rag": {"used": bool, "sources": [...]}}
    Raises       : AIError (with a friendly message) if anything goes wrong.
    """
    if agent_config is None:
        try:
            agent_config = database.get_agent_settings()
        except Exception as exc:
            logger.warning("Could not load agent settings from DB: %s", exc)
            agent_config = {}

    if lang_key == "auto":
        fallback = (agent_config or {}).get("default_language") or Config.DEFAULT_LANGUAGE
        lang_key = detect_text_language(user_text, fallback_lang=fallback)

    language = get_language(lang_key)
    if language is None:
        raise AIError(f"Language '{lang_key}' is not supported yet.", "unsupported_language")

    user_text = (user_text or "").strip()
    if not user_text:
        raise AIError("Please type or say a question first.", "empty_question")
    if len(user_text) > Config.MAX_QUESTION_CHARS:
        raise AIError(
            f"That question is too long. Please keep it under {Config.MAX_QUESTION_CHARS} characters.",
            "too_long",
        )

    rag_chunks = []
    kb_has_docs = False
    if use_rag:
        rag_chunks, kb_has_docs = _retrieve_company_context(user_text, history)

    language_name = language["llm_name"]
    script_name = SCRIPT_NAMES.get(lang_key, language_name)
    messages = build_messages(
        user_text,
        history,
        language_name,
        script_name,
        rag_chunks=rag_chunks,
        kb_has_docs=kb_has_docs,
        agent_config=agent_config,
    )

    answer, usage = _ask_llm(messages)

    # Safety check: is the answer really in the selected language? If not, ask once more.
    if not answer_matches_language(answer, lang_key):
        logger.warning("Answer was not in %s. Asking the AI to rewrite it.", language_name)
        messages.append({"role": "assistant", "content": answer})
        messages.append({
            "role": "user",
            "content": f"That answer was not in {language_name}. Write the same answer again, "
                       f"only in {language_name}, using {script_name}.",
        })
        answer, usage = _ask_llm(messages)

        if not answer_matches_language(answer, lang_key):
            raise AIError(
                f"I couldn’t answer in {language_name} this time. Please ask again.",
                "wrong_language",
            )

    sources = [
        {
            "filename": c.get("filename"),
            "page": c.get("page"),
            "similarity": c.get("similarity"),
        }
        for c in rag_chunks
    ]
    handoff = evaluate_handoff_need(
        user_text, answer, rag_chunks, kb_has_docs, lang_key, agent_config=agent_config, history=history
    )
    return {
        "text": answer,
        "language": lang_key,
        "usage": usage,
        "rag": {
            "used": bool(rag_chunks),
            "sources": sources,
        },
        "handoff": handoff,
    }


def _render_greeting_template(template, company_name, agent_name):
    """Safely substitute {company_name} and {agent_name} without failing on extra braces."""
    text = (template or DEFAULT_WELCOME_MESSAGE).strip()
    text = text.replace("{company_name}", company_name).replace("{agent_name}", agent_name)
    return clean_for_speech(text)


def build_welcome_message(lang_key, agent_config=None):
    """
    Build a friendly, localized welcome greeting for the start of a voice call.
    Uses configured company_name, agent_name, and welcome_message.
    """
    language = get_language(lang_key)
    if language is None:
        raise AIError(f"Language '{lang_key}' is not supported yet.", "unsupported_language")

    if agent_config is None:
        try:
            agent_config = database.get_agent_settings()
        except Exception:
            agent_config = {}

    company_name = (agent_config.get("company_name") or DEFAULT_COMPANY_NAME).strip()
    agent_name = (agent_config.get("agent_name") or DEFAULT_AGENT_NAME).strip()
    template = agent_config.get("welcome_message") or DEFAULT_WELCOME_MESSAGE

    rendered = _render_greeting_template(template, company_name, agent_name)
    if answer_matches_language(rendered, lang_key):
        return rendered

    cache_key = (rendered, lang_key)
    if cache_key in _greeting_cache:
        return _greeting_cache[cache_key]

    # Translate custom English welcome template naturally into the caller's selected language
    language_name = language["llm_name"]
    script_name = SCRIPT_NAMES.get(lang_key, language_name)
    messages = [
        {
            "role": "system",
            "content": (
                f"You translate customer voice greetings accurately into {language_name} ({script_name}). "
                f"Keep {company_name} and {agent_name} recognizable, natural, warm, and in plain text only."
            ),
        },
        {
            "role": "user",
            "content": f"Translate this welcome greeting into {language_name} ({script_name}) only:\n{rendered}",
        },
    ]
    try:
        translated, _ = _ask_llm(messages)
        if answer_matches_language(translated, lang_key):
            _greeting_cache[cache_key] = translated
            return translated
    except AIError as exc:
        logger.warning("Greeting translation failed (%s); using built-in greeting.", exc.code)

    fallback = FALLBACK_GREETINGS.get(lang_key, FALLBACK_GREETINGS["en"])
    return _render_greeting_template(fallback, company_name, agent_name)


CLOSING_MESSAGES = {
    "en": "Thank you for calling {company_name}. Have a wonderful day!",
    "hi": "{company_name} को कॉल करने के लिए धन्यवाद। आपका दिन शुभ हो!",
    "gu": "{company_name} ને કૉલ કરવા બદલ આભાર. તમારો દિવસ શુભ રહે!",
}

DECLINED_FOLLOWUP_CLOSING_MESSAGES = {
    "en": "Okay, thank you for contacting us. Have a wonderful day. Goodbye!",
    "hi": "ठीक है, हमसे संपर्क करने के लिए धन्यवाद। आपका दिन शुभ हो। अलविदा!",
    "gu": "ઠીક છે, અમારો સંપર્ક કરવા બદલ આભાર. તમારો દિવસ શુભ રહે. આવજો!",
}

SILENCE_PROMPTS = {
    "en": "Are you still there?",
    "hi": "क्या आप अभी भी कॉल पर हैं?",
    "gu": "શું તમે હજી કૉલ પર છો?",
}

FOLLOWUP_ACK_PROMPTS = {
    "en": "Is there anything else I can help you with today?",
    "hi": "क्या आज मैं आपकी और किसी बात में मदद कर सकता हूँ?",
    "gu": "શું આજે હું તમને બીજી કોઈ બાબતમાં મદદ કરી શકું છું?",
}

AFFIRMATIVE_CONTINUATION_PROMPTS = {
    "en": "Sure! Please go ahead, how can I help you?",
    "hi": "जी बिल्कुल! बताइए, मैं आपकी क्या मदद कर सकता हूँ?",
    "gu": "ચોક્કસ! કહો, હું તમને કેવી રીતે મદદ કરી શકું?",
}

_GOODBYE_EN_PATTERN = re.compile(
    r"\b("
    r"bye+|goodbye|good\s+bye|see\s+you(?:\s+(?:later|soon))?|talk\s+(?:to\s+you\s+)?later|"
    r"end\s+(?:the\s+|this\s+)?call|hang\s+up|disconnect(?:\s+(?:the\s+|this\s+)?call)?|"
    r"close\s+(?:the\s+|this\s+)?call|stop\s+(?:the\s+|this\s+)?call|"
    r"(?:i\s+)?want\s+to\s+stop|"
    r"that'?s\s+all(?:\s+for\s+now|\s+thank\s+you|\s+thanks)?|"
    r"that\s+is\s+all(?:\s+for\s+now|\s+thank\s+you|\s+thanks)?|"
    r"(?:my\s+)?questions?\s+(?:is|are)\s+answered|"
    r"(?:i\s+)?(?:don'?t|do\s+not)\s+need\s+anything\s+else|"
    r"nothing\s+else(?:\s+thank\s+you|\s+thanks)?|"
    r"no\s+more\s+questions|"
    r"(?:i'?m|i\s+am|we'?re|we\s+are)\s+done|all\s+done"
    r")\b",
    re.IGNORECASE,
)

_GOODBYE_INDIC_PHRASES = (
    "अलविदा", "बाय", "कॉल बंद", "कॉल काट", "कॉल डिस्कनेक्ट", "मुझे रुकना है",
    "बस इतना ही", "बस यही पूछना था", "मेरा सवाल हो गया", "मुझे और कुछ नहीं चाहिए", "और कुछ नहीं",
    "alvida", "call band", "bas itna hi",
    "આવજો", "બાય", "મારે કોલ બંધ કરવો છે", "મારે કૉલ બંધ કરવો છે", "કોલ બંધ", "કૉલ બંધ",
    "બસ આટલું જ પૂછવું હતું", "બસ આટલું જ", "મારો પ્રશ્ન પૂરો થયો", "મને જવાબ મળી ગયો",
    "મારે બીજું કંઈ જોઈતું નથી", "બીજું કંઈ નથી",
    "aavjo", "call bandh", "bas aatlu j",
)

_ACK_ONLY_TOKENS = {
    "ok", "okay", "thank", "thanks", "you", "yes", "yeah", "yep", "hmm", "hm", "uh", "huh",
    "alright", "fine", "sure", "great", "cool", "got", "it",
    "ओके", "ठीक", "है", "धन्यवाद", "शुक्रिया", "हाँ", "हां", "जी", "हूँ", "हूं", "अच्छा",
    "ઓકે", "ઠીક", "છે", "આભાર", "થેંક", "થેંક્યુ", "થેંક્સ", "યુ", "હા", "હં", "હમ્મ", "સારું",
}

_NEGATIVE_CLOSE_PHRASES = {
    "no", "nope", "nah", "no no", "no thanks", "no thank you", "no i am good", "no i'm good",
    "i'm good", "im good", "nothing", "nothing else", "nothing more", "no more", "no nothing",
    "not really", "all good", "that's it", "that is it", "no that's all", "no that is all",
    "नहीं", "नही", "ना", "जी नहीं", "जी नही", "नहीं धन्यवाद", "नहीं शुक्रिया", "नहीं बस",
    "कुछ नहीं", "और कुछ नहीं", "नहीं कुछ नहीं", "nahi", "nahin", "na", "kuch nahi", "ji nahi",
    "ના", "નહીં", "નહિ", "ના આભાર", "નહીં આભાર", "ના ભાઈ", "ના બસ", "કંઈ નહીં", "કંઈ નથી",
    "બીજું કંઈ નહીં", "બીજું કંઈ નથી", "na aabhar", "kai nahi", "biju kai nahi",
}

_AFFIRMATIVE_CONTINUE_PHRASES = {
    "yes", "yeah", "yep", "yup", "sure", "yes please", "ok yes", "okay yes", "yes i do",
    "हाँ", "हां", "जी", "जी हाँ", "जी हां", "बिल्कुल", "हाँ बोलिए", "हां बोलिए",
    "હા", "હા જી", "હા કહો", "હા બોલો", "ચોક્કસ",
    "haan", "ji haan", "ha", "yes ji",
}

_ANYTHING_ELSE_MARKERS = (
    "anything else i can help you with",
    "और किसी बात में मदद कर सकता",
    "બીજી કોઈ બાબતમાં મદદ કરી શકું",
)

_INVITED_NEXT_QUESTION_MARKERS = _ANYTHING_ELSE_MARKERS + (
    "please go ahead, how can i help you",
    "बताइए, मैं आपकी क्या मदद कर सकता",
    "કહો, હું તમને કેવી રીતે મદદ કરી શકું",
)

_MANAGER_REQUEST_PATTERN = re.compile(
    r"\b("
    r"(?:speak|talk|connect|transfer|hand\s*(?:over|off)|put\s+me\s+through|escalate)\s+"
    r"(?:me\s+)?(?:to|with)\s+(?:a\s+|the\s+|your\s+)?(?:human|manager|supervisor|live\s+agent|representative|support\s+agent|real\s+person)"
    r"|need\s+(?:a\s+)?(?:human|manager|supervisor|live\s+agent)"
    r"|want\s+(?:a\s+|to\s+talk\s+to\s+a\s+)?(?:human|manager|supervisor)"
    r"|human\s+(?:agent|manager|support|representative)"
    r"|real\s+person"
    r")\b",
    re.IGNORECASE,
)

_MANAGER_INDIC_PHRASES = (
    "मैनेजर से बात", "इंसान से बात", "सुपरवाइजर से बात", "कस्टमर केयर से बात",
    "manager se baat", "human se baat", "manager ko transfer",
    "મેનેજર સાથે વાત", "માણસ સાથે વાત", "manager sathe vaat",
)

_FALLBACK_PHRASES = (
    "don't have that information",
    "do not have that information",
    "don't have enough information",
    "do not have enough information",
    "don't have information",
    "do not have information",
    "don't have any information",
    "do not have any information",
    "don't have details",
    "do not have details",
    "not have that information",
    "no information available",
    "no information provided",
    "not provided in",
    "not available in our knowledge base",
    "not available in the knowledge base",
    "not mentioned in the",
    "does not mention",
    "doesn't mention",
    "not specified in",
    "not found in our company",
    "cannot find that information",
    "could not find that information",
    "मेरे पास यह जानकारी नहीं",
    "मेरे पास वह जानकारी नहीं",
    "इस बारे में जानकारी नहीं",
    "जानकारी नहीं है",
    "जानकारी उपलब्ध नहीं",
    "उपलब्ध नहीं है",
    "મારી પાસે તે માહિતી નથી",
    "મારી પાસે આ માહિતી નથી",
    "આ અંગે માહિતી નથી",
    "માહિતી ઉપલબ્ધ નથી",
    "ઉપલબ્ધ નથી",
)

_UNCERTAIN_REPLY_PHRASES = (
    "i'm not sure",
    "i am not sure",
    "cannot confirm",
    "can't confirm",
    "unable to verify",
    "no details available",
    "please ask something else",
)

_OFF_TOPIC_PATTERN = re.compile(
    r"\b("
    r"weather|forecast|temperature|rain|cricket|football|soccer|world\s+cup|ipl|nba|fifa|"
    r"movie|film|song|music|actor|actress|celebrity|recipe|cook|joke|poem|riddle|"
    r"president|prime\s+minister|capital\s+of|bitcoin|crypto|stock\s+market|mars|moon|galaxy"
    r")\b",
    re.IGNORECASE,
)

_SUPPORT_KEYWORDS = {
    "price", "pricing", "plan", "plans", "cost", "costs", "fee", "fees", "refund",
    "refunds", "cancel", "cancellation", "return", "returns", "warranty", "guarantee",
    "policy", "policies", "support", "service", "services", "product", "products",
    "package", "packages", "order", "orders", "invoice", "bill", "billing", "payment",
    "payments", "subscription", "account", "login", "password", "hours", "timing",
    "address", "location", "branch", "office", "contact", "email", "phone", "delivery",
    "shipping", "discount", "offer", "promo", "trial", "demo", "contract", "terms",
    "sla", "enterprise", "starter", "pro", "custom", "quote", "quotation", "complaint",
    "issue", "problem", "compliance", "security", "integration", "feature", "features",
    "company", "onboarding", "setup", "installation", "upgrade", "downgrade",
}

_SUPPORT_INDIC_TERMS = (
    "कीमत", "रिफंड", "पॉलिसी", "प्लान", "सपोर्ट", "सर्विस", "ऑर्डर", "बिल", "पैकेज", "डिस्काउंट",
    "કિંમત", "રિફંડ", "પોલિસી", "પ્લાન", "સપોર્ટ", "સર્વિસ", "ઓર્ડર", "બિલ", "પેકેજ", "ડિસ્કાઉન્ટ",
)

HANDOFF_NOTICES = {
    "en": "I'm sorry, I couldn't give this information. I'll forward your request to our manager, and they will contact you shortly.",
    "hi": "माफ़ कीजिए, मैं यह जानकारी नहीं दे सका। मैं आपका अनुरोध हमारे मैनेजर को भेज रहा हूँ, और वे जल्द ही आपसे संपर्क करेंगे।",
    "gu": "માફ કરશો, હું આ માહિતી આપી શક્યો નહીં. હું તમારી વિનંતી અમારા મેનેજરને મોકલું છું, અને તેઓ ટૂંક સમયમાં તમારો સંપર્ક કરશે.",
}

HANDOFF_FOLLOWUP_QUESTIONS = {
    "en": "Is there anything else I can help you with?",
    "hi": "क्या मैं आपकी और किसी बात में मदद कर सकता हूँ?",
    "gu": "શું હું તમને બીજી કોઈ બાબતમાં મદદ કરી શકું?",
}

MANAGER_REQUEST_NOTICES = {
    "en": "Certainly! I've sent your request to our manager dashboard. Please stay in this browser session while a manager connects.",
    "hi": "ज़रूर! मैंने आपका अनुरोध मैनेजर डैशबोर्ड पर भेज दिया है। कृपया इसी ब्राउज़र सत्र पर प्रतीक्षा करें।",
    "gu": "ચોક્કસ! મેં તમારી વિનંતી મેનેજર ડેશબોર્ડ પર મોકલી છે. મેનેજર જોડાય ત્યાં સુધી કૃપા કરીને આ બ્રાઉઝર સત્રમાં રહો.",
}


def build_handoff_notice(lang_key="en", reason="kb_unavailable", include_followup=False):
    """Localized customer-facing notice when a manager handoff request is created."""
    table = MANAGER_REQUEST_NOTICES if reason == "customer_requested_manager" else HANDOFF_NOTICES
    msg = table.get(lang_key, table["en"])
    if include_followup:
        followup = HANDOFF_FOLLOWUP_QUESTIONS.get(lang_key, HANDOFF_FOLLOWUP_QUESTIONS["en"])
        msg = f"{msg} {followup}"
    return msg


PENDING_HANDOFF_CLOSING_NOTES = {
    "en": "No manager is available right now, so I've kept your request pending for follow-up.",
    "hi": "अभी कोई मैनेजर उपलब्ध नहीं है, इसलिए मैंने आपका अनुरोध फ़ॉलो-अप के लिए लंबित रखा है।",
    "gu": "હાલમાં કોઈ મેનેજર ઉપલબ્ધ નથી, તેથી મેં તમારી વિનંતી ફોલો-અપ માટે પેન્ડિંગ રાખી છે.",
}


def build_pending_handoff_closing_note(lang_key="en"):
    """Localized note spoken/shown when a call ends while a handoff request is still pending."""
    return PENDING_HANDOFF_CLOSING_NOTES.get(lang_key, PENDING_HANDOFF_CLOSING_NOTES["en"])


def is_manager_request(text):
    """Detect explicit customer requests to speak with a human manager or agent."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    if _MANAGER_REQUEST_PATTERN.search(lower):
        return True
    return any(phrase in lower for phrase in _MANAGER_INDIC_PHRASES)


def is_fallback_reply(answer, agent_config=None):
    """Check whether the assistant's reply is the unavailable-info fallback message."""
    normalized = re.sub(r"\s+", " ", (answer or "").strip().lower())
    if not normalized:
        return False

    cfg_fallback = ((agent_config or {}).get("fallback_message") or DEFAULT_FALLBACK_MESSAGE).strip().lower()
    if cfg_fallback:
        cfg_core = re.sub(r"[^\w\s]", "", cfg_fallback).strip()
        ans_core = re.sub(r"[^\w\s]", "", normalized).strip()
        if cfg_core and cfg_core in ans_core:
            return True

    return any(phrase in normalized for phrase in _FALLBACK_PHRASES)


def _is_uncertain_reply(answer):
    normalized = re.sub(r"\s+", " ", (answer or "").strip().lower())
    return any(phrase in normalized for phrase in _UNCERTAIN_REPLY_PHRASES)


def _classify_company_relevance(user_text, agent_config=None, history=None):
    """Lightweight LLM relevance gate for ambiguous fallback queries."""
    company_name = ((agent_config or {}).get("company_name") or DEFAULT_COMPANY_NAME).strip()
    recent_user = [
        m["content"].strip()
        for m in (history or [])[-4:]
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip()
    ]
    ctx = f"Previous user messages: {' | '.join(recent_user)}\n" if recent_user else ""
    payload = {
        "model": Config.LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"You classify customer messages for {company_name}. "
                    "Reply ONLY with RELEVANT if the message asks about company products, plans, pricing, policies, "
                    "orders, account, services, support, or business operations that a company manager should handle. "
                    "Reply ONLY with UNRELATED if it is general trivia, casual chitchat, weather, jokes, math, or off-topic."
                ),
            },
            {"role": "user", "content": f"{ctx}Current message: {user_text}"},
        ],
        "temperature": 0.0,
        "max_tokens": 8,
        "reasoning_effort": None,
    }
    try:
        data = _post_to_llm(payload)
        label = (data["choices"][0]["message"]["content"] or "").strip().upper()
        return label.startswith("RELEVANT")
    except Exception as exc:
        logger.debug("Relevance classifier skipped/failed (%s); keeping conservative False.", exc)
        return False


def is_company_support_relevant(user_text, agent_config=None, rag_chunks=None, history=None):
    """
    Determine whether an unanswered/low-confidence message is genuinely a company/support question.
    Prevents automatically transferring random trivia, greetings, or unrelated chatter.
    """
    cleaned = (user_text or "").strip()
    if not cleaned:
        return False
    lower = cleaned.lower()

    company_name = ((agent_config or {}).get("company_name") or DEFAULT_COMPANY_NAME).strip().lower()
    company_tokens = [t for t in re.findall(r"[a-z0-9]+", company_name) if len(t) >= 3 and t not in {"the", "inc", "ltd", "llc", "company", "ai"}]
    mentions_company = any(re.search(rf"\b{re.escape(tok)}\b", lower) for tok in company_tokens)

    # Reject clear off-topic questions unless explicitly tied to the company
    if _OFF_TOPIC_PATTERN.search(lower) and not mentions_company:
        return False

    # Reject short greetings/acknowledgments
    words = re.findall(r"[^\W_]+", lower, re.UNICODE)
    if len(words) <= 2 and set(words).issubset({"hi", "hello", "hey", "ok", "okay", "thanks", "thank", "you", "namaste", "kem", "chho"}):
        return False

    if mentions_company:
        return True

    if set(words) & _SUPPORT_KEYWORDS:
        return True

    if any(term in lower for term in _SUPPORT_INDIC_TERMS):
        return True

    if any(p in lower for p in ("your ", "you offer", "do you provide", "do you support", "do you have", "what is your", "how do i get")):
        return True

    # If ChromaDB returned a topic match >= RAG_MAX_DISTANCE cutoff yet the specific detail was missing
    top_sim = max((c.get("similarity") or 0.0) for c in (rag_chunks or [])) if rag_chunks else 0.0
    if top_sim >= max(0.35, 1.0 - Config.RAG_MAX_DISTANCE):
        return True

    return _classify_company_relevance(cleaned, agent_config=agent_config, history=history)


def evaluate_handoff_need(user_text, answer, rag_chunks, kb_has_docs, lang_key, agent_config=None, history=None):
    """
    Decide whether a turn should raise a manager handoff request.
    Checks explicit manager requests, KB unavailability / confidence threshold, AND question relevance.
    """
    top_similarity = max((c.get("similarity") or 0.0) for c in (rag_chunks or [])) if rag_chunks else 0.0

    if is_manager_request(user_text):
        return {
            "needed": True,
            "reason": "customer_requested_manager",
            "relevant": True,
            "confidence": round(top_similarity, 4),
            "kb_has_docs": bool(kb_has_docs),
        }

    fallback_hit = is_fallback_reply(answer, agent_config=agent_config)
    uncertain_hit = _is_uncertain_reply(answer)
    low_confidence = (not rag_chunks) or (top_similarity < Config.RAG_CONFIDENCE_THRESHOLD)

    if not fallback_hit and not (uncertain_hit and low_confidence):
        return {
            "needed": False,
            "reason": "answered",
            "relevant": bool(rag_chunks),
            "confidence": round(top_similarity, 4),
            "kb_has_docs": bool(kb_has_docs),
        }

    relevant = is_company_support_relevant(
        user_text, agent_config=agent_config, rag_chunks=rag_chunks, history=history
    )
    if not relevant:
        return {
            "needed": False,
            "reason": "unrelated_question",
            "relevant": False,
            "confidence": round(top_similarity, 4),
            "kb_has_docs": bool(kb_has_docs),
        }

    reason = "low_confidence" if rag_chunks and low_confidence else "kb_unavailable"
    return {
        "needed": True,
        "reason": reason,
        "relevant": True,
        "confidence": round(top_similarity, 4),
        "kb_has_docs": bool(kb_has_docs),
    }


def _normalize_utterance(text):
    """Lowercase and strip punctuation while preserving apostrophes and Indic combining marks."""
    cleaned = (text or "").strip().lower().replace("\u2019", "'")
    cleaned = re.sub(r"[.,!?;:\"()\[\]{}।॥\-–—]+", " ", cleaned)
    return " ".join(cleaned.split())


def _last_assistant_matches(history, markers):
    if not history:
        return False
    for msg in reversed(history):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            last_ai = (msg.get("content") or "").strip().lower()
            return any(marker in last_ai for marker in markers)
    return False


def _assistant_asked_anything_else(history):
    """True when the most recent assistant message asked whether anything else is needed."""
    return _last_assistant_matches(history, _ANYTHING_ELSE_MARKERS)


def is_negative_followup(text, history=None):
    """True when the customer says No / Nothing else after the AI asked if anything else is needed."""
    cleaned = (text or "").strip()
    if not cleaned or "?" in cleaned:
        return False
    if not _last_assistant_matches(history, _INVITED_NEXT_QUESTION_MARKERS):
        return False
    normalized = _normalize_utterance(cleaned)
    if not normalized or len(normalized.split()) > 8:
        return False
    return normalized in _NEGATIVE_CLOSE_PHRASES


def is_affirmative_continuation(text, history=None):
    """True when the customer simply says 'Yes' / 'हाँ' / 'હા' to continue after being asked if anything else is needed."""
    cleaned = (text or "").strip()
    if not cleaned or "?" in cleaned:
        return False
    if not _assistant_asked_anything_else(history):
        return False
    normalized = _normalize_utterance(cleaned)
    return normalized in _AFFIRMATIVE_CONTINUE_PHRASES


def is_goodbye_intent(text, history=None):
    """Detect clear call-ending, goodbye, or work-completed utterances without ending on 'Okay/Thank you/Yes/Hmm' alone."""
    cleaned = (text or "").strip()
    if not cleaned or "?" in cleaned:
        return False
    normalized = _normalize_utterance(cleaned)
    if not normalized:
        return False
    words = normalized.split()
    if len(words) > 12:
        return False

    if _GOODBYE_EN_PATTERN.search(normalized):
        return True
    if any(phrase in normalized for phrase in _GOODBYE_INDIC_PHRASES):
        return True
    return is_negative_followup(cleaned, history=history)


def is_followup_ack_only(text, history=None):
    """True when the customer only said Okay / Thank you / Yes / Hmm (Rule 4: don't end, ask if anything else)."""
    cleaned = (text or "").strip()
    if not cleaned or "?" in cleaned or is_goodbye_intent(cleaned, history=history):
        return False
    if is_affirmative_continuation(cleaned, history=history):
        return False
    normalized = _normalize_utterance(cleaned)
    if not normalized:
        return False
    tokens = normalized.split()
    if len(tokens) > 5:
        return False
    return all(tok in _ACK_ONLY_TOKENS for tok in tokens)


def build_followup_ack_message(lang_key):
    """Ask if there is anything else we can help with today."""
    return FOLLOWUP_ACK_PROMPTS.get(lang_key, FOLLOWUP_ACK_PROMPTS["en"])


def build_affirmative_continuation_message(lang_key):
    """Respond naturally when the customer says 'Yes' after being asked if anything else is needed."""
    return AFFIRMATIVE_CONTINUATION_PROMPTS.get(lang_key, AFFIRMATIVE_CONTINUATION_PROMPTS["en"])


def append_followup_prompt(answer, lang_key):
    """Append 'Is there anything else I can help you with today?' naturally after an answered question."""
    base = (answer or "").strip()
    if not base:
        return build_followup_ack_message(lang_key)
    lower = base.lower()
    if any(marker in lower for marker in _ANYTHING_ELSE_MARKERS):
        return base
    prompt = build_followup_ack_message(lang_key)
    return f"{base} {prompt}"


def build_closing_message(lang_key, agent_config=None, declined_followup=False):
    """Return a polite closing message in the active language without asking another question."""
    if declined_followup:
        return DECLINED_FOLLOWUP_CLOSING_MESSAGES.get(
            lang_key, DECLINED_FOLLOWUP_CLOSING_MESSAGES["en"]
        )
    if agent_config is None:
        try:
            agent_config = database.get_agent_settings()
        except Exception:
            agent_config = {}
    company_name = (agent_config.get("company_name") or DEFAULT_COMPANY_NAME).strip()
    agent_name = (agent_config.get("agent_name") or DEFAULT_AGENT_NAME).strip()
    template = CLOSING_MESSAGES.get(lang_key, CLOSING_MESSAGES["en"])
    return _render_greeting_template(template, company_name, agent_name)


def build_silence_prompt(lang_key):
    """Return a gentle check-in prompt when a caller goes quiet."""
    return SILENCE_PROMPTS.get(lang_key, SILENCE_PROMPTS["en"])


EMPTY_CALL_SUMMARIES = {
    "en": "Brief call with welcome greeting only; no customer questions were asked.",
    "hi": "केवल स्वागत अभिवादन के साथ संक्षिप्त कॉल; ग्राहक ने कोई प्रश्न नहीं पूछा।",
    "gu": "ફક્ત સ્વાગત સંદેશ સાથે ટૂંકો કૉલ; ગ્રાહકે કોઈ પ્રશ્ન પૂછ્યો નથી.",
}


def summarize_conversation(messages, lang_key="en"):
    """
    Create a concise 1-2 sentence call summary from saved transcript messages.
    Never raises AIError so call-ending remains resilient even if the LLM is busy.
    """
    user_msgs = [m for m in (messages or []) if m.get("role") == "user" and (m.get("content") or "").strip()]
    if not user_msgs:
        return EMPTY_CALL_SUMMARIES.get(lang_key, EMPTY_CALL_SUMMARIES["en"])

    language = get_language(lang_key) or get_language(Config.DEFAULT_LANGUAGE)
    language_name = language["llm_name"]
    script_name = SCRIPT_NAMES.get(lang_key, language_name)

    transcript_lines = []
    for m in (messages or [])[-20:]:
        role = "Customer" if m.get("role") == "user" else "Agent"
        content = (m.get("content") or "").strip()
        if content:
            transcript_lines.append(f"{role}: {content}")
    transcript_text = "\n".join(transcript_lines)

    prompt_messages = [
        {
            "role": "system",
            "content": (
                f"Summarize this customer support conversation in 1 to 2 clear plain-text sentences in "
                f"{language_name} ({script_name}). Mention the main customer topic and outcome. No markdown."
            ),
        },
        {"role": "user", "content": transcript_text},
    ]
    try:
        summary, _ = _ask_llm(prompt_messages)
        return summary
    except AIError as exc:
        logger.warning("Call summary LLM generation failed (%s); using deterministic fallback.", exc.code)
        first_q = user_msgs[0]["content"].strip()
        if len(first_q) > 120:
            first_q = first_q[:120].rstrip() + "…"
        return f"Customer asked about: {first_q}"


# ---------- Terminal chat test: python ai_brain.py <language_key> ----------
if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python ai_brain.py <language_key: en|hi|gu>")

    lang = sys.argv[1]
    if get_language(lang) is None:
        raise SystemExit(f"Unsupported language '{lang}'.")

    print(f"VoiceMate AI terminal test ({lang}). Type 'exit' to stop.\n")
    chat_history = []

    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        try:
            result = generate_answer(question, chat_history, lang)
        except AIError as e:
            print(f"AI ERROR [{e.code}]: {e.message}\n")
            continue

        print("AI :", result["text"], "\n")
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": result["text"]})