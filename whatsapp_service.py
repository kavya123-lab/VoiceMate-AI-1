import logging
import re

import requests

import database
from config import Config

logger = logging.getLogger(__name__)


def is_whatsapp_configured():
    """True when Meta WhatsApp Cloud API access token and test Phone Number ID are set."""
    return bool((Config.WHATSAPP_ACCESS_TOKEN or "").strip() and (Config.WHATSAPP_PHONE_NUMBER_ID or "").strip())


def format_followup_message(customer_name, summary="", lang_key="en", agent_settings=None):
    """Build a friendly, localized post-call WhatsApp follow-up message."""
    settings = agent_settings or database.get_agent_settings()
    company_name = (settings.get("company_name") or "VoiceMate").strip()
    agent_name = (settings.get("agent_name") or "VoiceMate AI").strip()
    name = (customer_name or "there").strip()
    clean_summary = (summary or "").strip()

    if lang_key == "hi":
        lines = [f"नमस्ते {name}, {company_name} से {agent_name} के साथ बात करने के लिए धन्यवाद!"]
        if clean_summary:
            lines.append(f"कॉल सारांश: {clean_summary}")
        lines.append("यदि आपको आगे किसी सहायता की आवश्यकता हो, तो कृपया इस संदेश का उत्तर दें।")
        return "\n\n".join(lines)

    if lang_key == "gu":
        lines = [f"નમસ્તે {name}, {company_name} ના {agent_name} સાથે વાત કરવા બદલ આભાર!"]
        if clean_summary:
            lines.append(f"કૉલ સારાંશ: {clean_summary}")
        lines.append("જો તમને વધુ મદદની જરૂર હોય, તો કૃપા કરીને આ સંદેશનો જવાબ આપો.")
        return "\n\n".join(lines)

    lines = [f"Hi {name}, thank you for speaking with {agent_name} from {company_name} today!"]
    if clean_summary:
        lines.append(f"Call Summary: {clean_summary}")
    lines.append("If you need anything else, feel free to reply to this message.")
    return "\n\n".join(lines)


def _to_meta_recipient(e164_number):
    """Meta Cloud API expects digits with country code and no leading '+'."""
    return re.sub(r"\D+", "", e164_number or "")


def _extract_meta_error(response):
    try:
        data = response.json()
    except ValueError:
        return response.text[:240]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("error_user_msg") or str(err)
            code = err.get("code")
            return f"Meta API ({code}): {msg}" if code else msg
    return str(data)[:240]


def send_whatsapp_text(recipient_e164, body_text):
    """
    Send a WhatsApp message via Meta Cloud API using the configured test phone number ID.
    Returns {"ok": bool, "provider_msg_id": str, "error": str}.
    Never raises so call completion is never disrupted.
    """
    if not is_whatsapp_configured():
        return {
            "ok": False,
            "provider_msg_id": "",
            "error": "Meta WhatsApp Cloud API credentials (WHATSAPP_ACCESS_TOKEN / WHATSAPP_PHONE_NUMBER_ID) are not configured.",
        }

    to_digits = _to_meta_recipient(recipient_e164)
    if len(to_digits) < 8:
        return {
            "ok": False,
            "provider_msg_id": "",
            "error": "Customer WhatsApp number is invalid.",
        }

    url = (
        f"https://graph.facebook.com/{Config.WHATSAPP_API_VERSION}/"
        f"{Config.WHATSAPP_PHONE_NUMBER_ID.strip()}/messages"
    )
    headers = {
        "Authorization": f"Bearer {Config.WHATSAPP_ACCESS_TOKEN.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to_digits,
        "type": "text",
        "text": {
            "preview_url": False,
            "body": body_text,
        },
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=Config.WHATSAPP_TIMEOUT)
    except requests.Timeout:
        return {"ok": False, "provider_msg_id": "", "error": "Meta WhatsApp API request timed out."}
    except requests.ConnectionError:
        return {"ok": False, "provider_msg_id": "", "error": "Could not reach Meta WhatsApp Cloud API."}
    except Exception as exc:
        return {"ok": False, "provider_msg_id": "", "error": f"Unexpected WhatsApp error: {exc}"}

    if resp.status_code in (200, 201):
        try:
            data = resp.json()
        except ValueError:
            data = {}
        msgs = data.get("messages") if isinstance(data, dict) else None
        msg_id = msgs[0].get("id", "") if isinstance(msgs, list) and msgs else ""
        return {"ok": True, "provider_msg_id": msg_id, "error": ""}

    err_text = _extract_meta_error(resp)
    logger.warning("Meta WhatsApp API returned %s: %s", resp.status_code, err_text)
    return {"ok": False, "provider_msg_id": "", "error": err_text}


def send_call_followup(conversation, allow_retry_failed=False):
    """
    Send a deduplicated post-call WhatsApp follow-up message for a completed conversation.
    Saves status/errors in whatsapp_logs and returns a frontend-safe summary dict (no secrets).
    """
    if not conversation or not (conversation.get("customer_whatsapp") or "").strip():
        return {"status": "skipped", "duplicate": False, "error": "", "recipient": ""}

    conv_id = conversation["id"]
    recipient = conversation["customer_whatsapp"].strip()
    lang = conversation.get("language") or Config.DEFAULT_LANGUAGE
    body = format_followup_message(
        customer_name=conversation.get("customer_name"),
        summary=conversation.get("summary"),
        lang_key=lang,
    )

    log_row, should_send = database.claim_whatsapp_log(
        conv_id,
        recipient,
        body,
        message_type="followup",
        allow_retry_failed=allow_retry_failed,
    )
    if not should_send:
        return {
            "status": log_row["status"],
            "duplicate": log_row["status"] == "sent",
            "error": log_row.get("error_message", ""),
            "recipient": recipient,
            "provider_msg_id": log_row.get("provider_msg_id", ""),
        }

    result = send_whatsapp_text(recipient, body)
    if result["ok"]:
        updated = database.update_whatsapp_log(
            log_row["id"],
            status="sent",
            provider_msg_id=result["provider_msg_id"],
            error_message="",
        )
        return {
            "status": "sent",
            "duplicate": False,
            "error": "",
            "recipient": recipient,
            "provider_msg_id": (updated or {}).get("provider_msg_id", ""),
        }

    database.update_whatsapp_log(
        log_row["id"],
        status="failed",
        provider_msg_id="",
        error_message=result["error"],
    )
    return {
        "status": "failed",
        "duplicate": False,
        "error": result["error"],
        "recipient": recipient,
        "provider_msg_id": "",
    }
