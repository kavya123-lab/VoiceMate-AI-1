import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from config import Config, get_tts_voice

DEFAULT_TITLE = "New conversation"
TITLE_MAX_CHARS = 40
MAX_RECORDINGS_PER_CLIENT = 20   # only the newest voice recordings are kept

DEFAULT_AGENT_SETTINGS = {
    "company_name": "VoiceMate",
    "agent_name": "VoiceMate AI",
    "system_prompt": (
        "Be professional, warm, friendly, and conversational. "
        "Keep responses clear and concise for natural voice conversation."
    ),
    "welcome_message": "Hello! Welcome to {company_name}. I'm {agent_name}. How can I help you today?",
    "fallback_message": "Sorry, I don't have that information. Could you please ask something else?",
    "default_language": "en",
}


class ConversationNotFound(Exception):
    """Raised when a conversation does not exist or belongs to another client."""


def _now():
    """Current UTC time as text, e.g. 2026-11-07T12:30:00+00:00"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_db():
    """Open a connection, save changes if all went well, undo them if not, always close."""
    conn = sqlite3.connect(Config.DATABASE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row          # lets us read columns by name
    conn.execute("PRAGMA foreign_keys = ON")  # makes deleting a conversation delete its messages
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create the tables if they do not exist yet. Safe to call on every start."""
    with get_db() as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("PRAGMA synchronous = NORMAL")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                client_id         TEXT    NOT NULL,
                title             TEXT    NOT NULL DEFAULT 'New conversation',
                language          TEXT    NOT NULL DEFAULT 'en',
                session_type      TEXT    NOT NULL DEFAULT 'chat',
                session_id        TEXT    NOT NULL DEFAULT '',
                call_status       TEXT    NOT NULL DEFAULT 'active',
                customer_name     TEXT    NOT NULL DEFAULT '',
                customer_whatsapp TEXT    NOT NULL DEFAULT '',
                tts_voice         TEXT    NOT NULL DEFAULT '',
                started_at        TEXT,
                ended_at          TEXT,
                summary           TEXT    NOT NULL DEFAULT '',
                created_at        TEXT    NOT NULL,
                updated_at        TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role            TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
                content         TEXT    NOT NULL,
                language        TEXT    NOT NULL DEFAULT 'en',
                input_type      TEXT    NOT NULL DEFAULT 'text' CHECK (input_type IN ('text', 'voice')),
                created_at      TEXT    NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS recordings (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                client_id       TEXT    NOT NULL,
                conversation_id INTEGER,
                message_id      INTEGER,
                audio           BLOB    NOT NULL,
                duration        REAL    NOT NULL DEFAULT 0,
                language        TEXT    NOT NULL DEFAULT 'en',
                created_at      TEXT    NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS kb_documents (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                filename           TEXT    NOT NULL,
                stored_path        TEXT    NOT NULL,
                file_hash          TEXT    NOT NULL,
                file_size          INTEGER NOT NULL DEFAULT 0,
                page_count         INTEGER NOT NULL DEFAULT 0,
                chunk_count        INTEGER NOT NULL DEFAULT 0,
                extraction_methods TEXT    NOT NULL DEFAULT 'pymupdf',
                crawl_stats        TEXT    NOT NULL DEFAULT '',
                created_at         TEXT    NOT NULL,
                updated_at         TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_settings (
                id               INTEGER PRIMARY KEY CHECK (id = 1),
                company_name     TEXT    NOT NULL,
                agent_name       TEXT    NOT NULL,
                system_prompt    TEXT    NOT NULL,
                welcome_message  TEXT    NOT NULL,
                fallback_message TEXT    NOT NULL,
                default_language TEXT    NOT NULL DEFAULT 'en',
                updated_at       TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS whatsapp_logs (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id   INTEGER NOT NULL,
                recipient_number  TEXT    NOT NULL,
                message_type      TEXT    NOT NULL DEFAULT 'followup',
                message_body      TEXT    NOT NULL,
                status            TEXT    NOT NULL CHECK (status IN ('pending', 'sent', 'failed')),
                provider_msg_id   TEXT    NOT NULL DEFAULT '',
                error_message     TEXT    NOT NULL DEFAULT '',
                created_at        TEXT    NOT NULL,
                updated_at        TEXT    NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_conversations_client
                ON conversations (client_id, updated_at);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages (conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_recordings_client
                ON recordings (client_id, id);
            CREATE INDEX IF NOT EXISTS idx_kb_documents_filename
                ON kb_documents (filename);
            CREATE INDEX IF NOT EXISTS idx_kb_documents_hash
                ON kb_documents (file_hash);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_whatsapp_conv_type
                ON whatsapp_logs (conversation_id, message_type);

            CREATE TABLE IF NOT EXISTS handoffs (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id   INTEGER NOT NULL,
                client_id         TEXT    NOT NULL,
                customer_name     TEXT    NOT NULL DEFAULT '',
                customer_whatsapp TEXT    NOT NULL DEFAULT '',
                status            TEXT    NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'accepted', 'resolved', 'cancelled')),
                reason            TEXT    NOT NULL DEFAULT 'kb_unavailable',
                question          TEXT    NOT NULL DEFAULT '',
                details           TEXT    NOT NULL DEFAULT '',
                manager_name      TEXT    NOT NULL DEFAULT '',
                manager_client_id TEXT    NOT NULL DEFAULT '',
                created_at        TEXT    NOT NULL,
                accepted_at       TEXT,
                resolved_at       TEXT,
                updated_at        TEXT    NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS handoff_signals (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                handoff_id  INTEGER NOT NULL,
                sender_role TEXT    NOT NULL CHECK (sender_role IN ('customer', 'manager')),
                signal_type TEXT    NOT NULL CHECK (signal_type IN ('offer', 'answer', 'ice', 'bye')),
                payload     TEXT    NOT NULL,
                created_at  TEXT    NOT NULL,
                FOREIGN KEY (handoff_id) REFERENCES handoffs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS handoff_audio (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                handoff_id  INTEGER NOT NULL,
                message_id  INTEGER,
                sender_role TEXT    NOT NULL CHECK (sender_role IN ('customer', 'manager')),
                audio       BLOB    NOT NULL,
                mime_type   TEXT    NOT NULL DEFAULT 'audio/wav',
                duration    REAL    NOT NULL DEFAULT 0,
                created_at  TEXT    NOT NULL,
                FOREIGN KEY (handoff_id) REFERENCES handoffs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversation_audio (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                client_id       TEXT    NOT NULL,
                conversation_id INTEGER NOT NULL,
                message_id      INTEGER NOT NULL UNIQUE,
                role            TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
                audio           BLOB    NOT NULL,
                duration        REAL    NOT NULL DEFAULT 0,
                language        TEXT    NOT NULL DEFAULT 'en',
                created_at      TEXT    NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_handoffs_status
                ON handoffs (status, created_at);
            CREATE INDEX IF NOT EXISTS idx_handoffs_conv
                ON handoffs (conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_handoff_signals_lookup
                ON handoff_signals (handoff_id, id);
            CREATE INDEX IF NOT EXISTS idx_handoff_audio_lookup
                ON handoff_audio (handoff_id, id);
            CREATE INDEX IF NOT EXISTS idx_conv_audio_conv
                ON conversation_audio (conversation_id, message_id);
            """
        )

        # Safe schema migration for existing voicemate.db databases
        cols = {
            row["name"]
            for row in db.execute("PRAGMA table_info(conversations)").fetchall()
        }
        migrations = {
            "session_type": "ALTER TABLE conversations ADD COLUMN session_type TEXT NOT NULL DEFAULT 'chat'",
            "session_id": "ALTER TABLE conversations ADD COLUMN session_id TEXT NOT NULL DEFAULT ''",
            "call_status": "ALTER TABLE conversations ADD COLUMN call_status TEXT NOT NULL DEFAULT 'active'",
            "customer_name": "ALTER TABLE conversations ADD COLUMN customer_name TEXT NOT NULL DEFAULT ''",
            "customer_whatsapp": "ALTER TABLE conversations ADD COLUMN customer_whatsapp TEXT NOT NULL DEFAULT ''",
            "tts_voice": "ALTER TABLE conversations ADD COLUMN tts_voice TEXT NOT NULL DEFAULT ''",
            "handoff_status": "ALTER TABLE conversations ADD COLUMN handoff_status TEXT NOT NULL DEFAULT 'none'",
            "ai_paused": "ALTER TABLE conversations ADD COLUMN ai_paused INTEGER NOT NULL DEFAULT 0",
            "assigned_manager": "ALTER TABLE conversations ADD COLUMN assigned_manager TEXT NOT NULL DEFAULT ''",
            "started_at": "ALTER TABLE conversations ADD COLUMN started_at TEXT",
            "ended_at": "ALTER TABLE conversations ADD COLUMN ended_at TEXT",
            "summary": "ALTER TABLE conversations ADD COLUMN summary TEXT NOT NULL DEFAULT ''",
        }
        for col_name, ddl in migrations.items():
            if col_name not in cols:
                db.execute(ddl)

        msg_cols = {
            row["name"]
            for row in db.execute("PRAGMA table_info(messages)").fetchall()
        }
        msg_migrations = {
            "sender_type": "ALTER TABLE messages ADD COLUMN sender_type TEXT NOT NULL DEFAULT 'ai'",
            "sender_name": "ALTER TABLE messages ADD COLUMN sender_name TEXT NOT NULL DEFAULT ''",
            "audio_id": "ALTER TABLE messages ADD COLUMN audio_id INTEGER",
        }
        for col_name, ddl in msg_migrations.items():
            if col_name not in msg_cols:
                db.execute(ddl)

        kb_cols = {
            row["name"]
            for row in db.execute("PRAGMA table_info(kb_documents)").fetchall()
        }
        if "crawl_stats" not in kb_cols:
            db.execute("ALTER TABLE kb_documents ADD COLUMN crawl_stats TEXT NOT NULL DEFAULT ''")


def create_conversation(
    client_id,
    language="en",
    session_type="chat",
    customer_name="",
    customer_whatsapp="",
    session_id="",
    tts_voice="",
):
    """Start a new, empty conversation or voice call for this client with an auto-generated session ID and TTS voice."""
    now = _now()
    session_type = "call" if session_type == "call" else "chat"
    title = "Voice call" if session_type == "call" else DEFAULT_TITLE
    started_at = now if session_type == "call" else None
    gen_session_id = (session_id or "").strip() or f"{session_type}-{uuid.uuid4().hex[:12]}"
    selected_voice = (tts_voice or "").strip() or get_tts_voice(language)
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO conversations "
            "(client_id, title, language, session_type, session_id, call_status, customer_name, customer_whatsapp, tts_voice, started_at, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)",
            (
                client_id,
                title,
                language,
                session_type,
                gen_session_id,
                (customer_name or "").strip(),
                (customer_whatsapp or "").strip(),
                selected_voice,
                started_at,
                now,
                now,
            ),
        )
        conv_id = cur.lastrowid
    return get_conversation(client_id, conv_id)


def update_conversation_language_voice(client_id, conv_id, language, tts_voice=""):
    """Lock/update a conversation's active language and corresponding configured TTS voice."""
    selected_voice = (tts_voice or "").strip() or get_tts_voice(language)
    now = _now()
    with get_db() as db:
        db.execute(
            "UPDATE conversations SET language = ?, tts_voice = ?, updated_at = ? WHERE id = ? AND client_id = ?",
            (language, selected_voice, now, conv_id, client_id),
        )
    return get_conversation(client_id, conv_id)


def _conv_row_to_dict(row):
    """Convert a conversations row into a dict with computed call duration_seconds."""
    if not row:
        return None
    d = dict(row)
    d["ai_paused"] = bool(d.get("ai_paused", 0))
    if "handoff_status" not in d:
        d["handoff_status"] = "none"
    if "assigned_manager" not in d:
        d["assigned_manager"] = ""
    started = d.get("started_at")
    ended = d.get("ended_at")
    duration = None
    if started and ended:
        try:
            t0 = datetime.fromisoformat(started)
            t1 = datetime.fromisoformat(ended)
            duration = max(0, int((t1 - t0).total_seconds()))
        except ValueError:
            duration = None
    d["duration_seconds"] = duration
    return d


def get_conversation(client_id, conv_id):
    """Return one conversation as a dict, or None if it is not this client's."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, title, language, session_type, session_id, call_status, customer_name, customer_whatsapp, "
            "tts_voice, handoff_status, ai_paused, assigned_manager, "
            "started_at, ended_at, summary, created_at, updated_at FROM conversations "
            "WHERE id = ? AND client_id = ?",
            (conv_id, client_id),
        ).fetchone()
    return _conv_row_to_dict(row)


def get_conversation_global(conv_id):
    """Internal/manager lookup for a conversation across browser clients (includes client_id)."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, client_id, title, language, session_type, session_id, call_status, customer_name, customer_whatsapp, "
            "tts_voice, handoff_status, ai_paused, assigned_manager, "
            "started_at, ended_at, summary, created_at, updated_at FROM conversations "
            "WHERE id = ?",
            (conv_id,),
        ).fetchone()
    return _conv_row_to_dict(row)


def list_conversations(client_id, limit=50):
    """This client's conversations, newest first, for the history/saved recordings view."""
    with get_db() as db:
        rows = db.execute(
            "SELECT c.id, c.title, c.language, c.session_type, c.session_id, c.call_status, "
            "       c.customer_name, c.customer_whatsapp, c.tts_voice, "
            "       c.handoff_status, c.ai_paused, c.assigned_manager, "
            "       c.started_at, c.ended_at, c.summary, c.created_at, c.updated_at, "
            "       COUNT(m.id) AS message_count, "
            "       COALESCE(ca.audio_count, r.recording_count, 0) AS recording_count, "
            "       COALESCE(ca.audio_duration, r.recording_duration, 0) AS recording_duration "
            "FROM conversations c "
            "LEFT JOIN messages m ON m.conversation_id = c.id "
            "LEFT JOIN ("
            "   SELECT conversation_id, COUNT(*) AS audio_count, COALESCE(SUM(duration), 0) AS audio_duration "
            "   FROM conversation_audio GROUP BY conversation_id"
            ") ca ON ca.conversation_id = c.id "
            "LEFT JOIN ("
            "   SELECT conversation_id, COUNT(*) AS recording_count, COALESCE(SUM(duration), 0) AS recording_duration "
            "   FROM recordings WHERE message_id IS NOT NULL GROUP BY conversation_id"
            ") r ON r.conversation_id = c.id "
            "WHERE c.client_id = ? "
            "GROUP BY c.id "
            "ORDER BY c.updated_at DESC, c.id DESC "
            "LIMIT ?",
            (client_id, limit),
        ).fetchall()
    return [_conv_row_to_dict(r) for r in rows]


def end_call_conversation(client_id, conv_id, summary="", call_status="ended"):
    """Mark a voice call conversation as ended and save timestamps + summary."""
    if get_conversation(client_id, conv_id) is None:
        raise ConversationNotFound()
    now = _now()
    with get_db() as db:
        db.execute(
            "UPDATE conversations SET call_status = ?, ended_at = ?, summary = ?, updated_at = ? "
            "WHERE id = ? AND client_id = ?",
            (call_status, now, summary or "", now, conv_id, client_id),
        )
    return get_conversation(client_id, conv_id)


def update_conversation_summary(client_id, conv_id, summary):
    """Save or update a conversation summary without altering call timestamps."""
    if get_conversation(client_id, conv_id) is None:
        raise ConversationNotFound()
    now = _now()
    with get_db() as db:
        db.execute(
            "UPDATE conversations SET summary = ?, updated_at = ? WHERE id = ? AND client_id = ?",
            (summary or "", now, conv_id, client_id),
        )
    return get_conversation(client_id, conv_id)


def get_messages(client_id, conv_id):
    """All messages of a conversation in order. Raises ConversationNotFound if not owned."""
    if get_conversation(client_id, conv_id) is None:
        raise ConversationNotFound()
    with get_db() as db:
        rows = db.execute(
            "SELECT id, role, content, language, input_type, sender_type, sender_name, audio_id, created_at "
            "FROM messages WHERE conversation_id = ? ORDER BY id",
            (conv_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_messages_global(conv_id, after_id=0):
    """Fetch conversation messages across clients (for live handoff/manager sync)."""
    with get_db() as db:
        rows = db.execute(
            "SELECT id, role, content, language, input_type, sender_type, sender_name, audio_id, created_at "
            "FROM messages WHERE conversation_id = ? AND id > ? ORDER BY id",
            (conv_id, int(after_id or 0)),
        ).fetchall()
    return [dict(r) for r in rows]


def add_message(
    client_id,
    conv_id,
    role,
    content,
    language="en",
    input_type="text",
    sender_type=None,
    sender_name="",
    audio_id=None,
):
    """Save one message. The first user message also becomes the conversation title."""
    if get_conversation(client_id, conv_id) is None:
        raise ConversationNotFound()

    if sender_type is None:
        sender_type = "user" if role == "user" else "ai"
    now = _now()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO messages (conversation_id, role, content, language, input_type, sender_type, sender_name, audio_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (conv_id, role, content, language, input_type, sender_type, (sender_name or "").strip(), audio_id, now),
        )
        message_id = cur.lastrowid

        # Use the first question as the conversation title
        if role == "user":
            title = " ".join(content.split())
            if len(title) > TITLE_MAX_CHARS:
                title = title[:TITLE_MAX_CHARS].rstrip() + "…"
            db.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND title IN (?, 'Voice call')",
                (title, conv_id, DEFAULT_TITLE),
            )

        db.execute(
            "UPDATE conversations SET updated_at = ?, language = ? WHERE id = ?",
            (now, language, conv_id),
        )
    return {
        "id": message_id,
        "role": role,
        "content": content,
        "language": language,
        "input_type": input_type,
        "sender_type": sender_type,
        "sender_name": (sender_name or "").strip(),
        "audio_id": audio_id,
        "created_at": now,
    }


def get_history_for_llm(client_id, conv_id, limit=None):
    """The last few messages in the exact shape ai_brain.py expects."""
    limit = limit or Config.MAX_HISTORY_MESSAGES
    if get_conversation(client_id, conv_id) is None:
        raise ConversationNotFound()
    with get_db() as db:
        rows = db.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (conv_id, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def delete_conversation(client_id, conv_id):
    """Delete a conversation, its messages and its voice recordings. True if something was deleted."""
    with get_db() as db:
        cur = db.execute(
            "DELETE FROM conversations WHERE id = ? AND client_id = ?",
            (conv_id, client_id),
        )
        return cur.rowcount > 0


def get_stats(client_id):
    """Real numbers for the dashboard cards."""
    with get_db() as db:
        conversations = db.execute(
            "SELECT COUNT(*) FROM conversations WHERE client_id = ?", (client_id,)
        ).fetchone()[0]
        row = db.execute(
            "SELECT "
            "  SUM(CASE WHEN m.role = 'user' THEN 1 ELSE 0 END), "
            "  SUM(CASE WHEN m.role = 'user' AND m.input_type = 'voice' THEN 1 ELSE 0 END) "
            "FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE c.client_id = ?",
            (client_id,),
        ).fetchone()
    return {
        "conversations": conversations,
        "questions": row[0] or 0,
        "voice_questions": row[1] or 0,
    }


# =====================================================================
# Voice recordings ("Recent voice sessions")
# Flow: /api/transcribe saves the audio -> /api/chat links it to the question.
# =====================================================================
def save_recording(client_id, audio, duration, language):
    """Store a voice question. Keeps only the newest MAX_RECORDINGS_PER_CLIENT per client."""
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO recordings (client_id, audio, duration, language, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (client_id, audio, duration, language, _now()),
        )
        rec_id = cur.lastrowid
        # Remove older recordings that never got attached to a question (for example, the AI failed)
        db.execute(
            "DELETE FROM recordings WHERE client_id = ? AND message_id IS NULL AND id < ?",
            (client_id, rec_id),
        )
        # Keep only the newest ones
        db.execute(
            "DELETE FROM recordings WHERE client_id = ? AND id NOT IN "
            "(SELECT id FROM recordings WHERE client_id = ? ORDER BY id DESC LIMIT ?)",
            (client_id, client_id, MAX_RECORDINGS_PER_CLIENT),
        )
    return rec_id


def attach_recording(client_id, recording_id, conv_id, message_id):
    """Link a saved recording to the question it was transcribed into."""
    with get_db() as db:
        db.execute(
            "UPDATE recordings SET conversation_id = ?, message_id = ? "
            "WHERE id = ? AND client_id = ? AND message_id IS NULL",
            (conv_id, message_id, recording_id, client_id),
        )


def list_recordings(client_id, limit=MAX_RECORDINGS_PER_CLIENT):
    """Recent voice sessions for the dashboard, newest first. Only recordings linked to a question."""
    with get_db() as db:
        rows = db.execute(
            "SELECT r.id, r.conversation_id, r.duration, r.language, r.created_at, m.content AS text "
            "FROM recordings r JOIN messages m ON m.id = r.message_id "
            "WHERE r.client_id = ? ORDER BY r.id DESC LIMIT ?",
            (client_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_recording_audio(client_id, rec_id):
    """The WAV bytes of one recording, or None if it is not this client's (or not linked yet)."""
    with get_db() as db:
        row = db.execute(
            "SELECT audio FROM recordings WHERE id = ? AND client_id = ? AND message_id IS NOT NULL",
            (rec_id, client_id),
        ).fetchone()
    return bytes(row["audio"]) if row else None
def delete_recording(client_id, rec_id):
    """Delete one voice recording (the question text stays in the conversation). True if deleted."""
    with get_db() as db:
        cur = db.execute(
            "DELETE FROM recordings WHERE id = ? AND client_id = ?",
            (rec_id, client_id),
        )
        return cur.rowcount > 0


def get_conversation_recordings(client_id, conv_id):
    """Return ordered WAV clips saved for a conversation."""
    with get_db() as db:
        rows = db.execute(
            "SELECT id, audio, duration, language FROM recordings "
            "WHERE client_id = ? AND conversation_id = ? AND message_id IS NOT NULL ORDER BY id ASC",
            (client_id, conv_id),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "audio": bytes(r["audio"]),
            "duration": r["duration"],
            "language": r["language"],
        }
        for r in rows
    ]


def save_conversation_recording(client_id, conv_id, message_id, audio, duration, language):
    """Save and immediately link a recording to a conversation/message."""
    rec_id = save_recording(client_id, audio, duration, language)
    attach_recording(client_id, rec_id, conv_id, message_id)
    return rec_id


def save_message_audio(client_id, conv_id, message_id, role, audio, duration=0.0, language="en"):
    """Persist WAV audio for any message (user or assistant) without pruning older conversations."""
    if not audio or message_id is None or conv_id is None:
        return None
    if role not in ("user", "assistant"):
        role = "assistant"
    now = _now()
    with get_db() as db:
        conv_row = db.execute(
            "SELECT id FROM conversations WHERE id = ? AND client_id = ?",
            (conv_id, client_id),
        ).fetchone()
        if conv_row is None:
            return None
        db.execute(
            "INSERT INTO conversation_audio (client_id, conversation_id, message_id, role, audio, duration, language, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(message_id) DO UPDATE SET audio = excluded.audio, duration = excluded.duration, language = excluded.language",
            (client_id, conv_id, message_id, role, audio, float(duration or 0.0), language or "en", now),
        )
        row = db.execute(
            "SELECT id FROM conversation_audio WHERE message_id = ?",
            (message_id,),
        ).fetchone()
        return row["id"] if row else None


def get_conversation_audio_map(client_id, conv_id):
    """Return {message_id: audio_bytes} combining conversation_audio, legacy recordings, and handoff_audio."""
    audio_map = {}
    with get_db() as db:
        for row in db.execute(
            "SELECT message_id, audio FROM conversation_audio "
            "WHERE client_id = ? AND conversation_id = ? ORDER BY message_id ASC",
            (client_id, conv_id),
        ).fetchall():
            audio_map[row["message_id"]] = bytes(row["audio"])

        for row in db.execute(
            "SELECT message_id, audio FROM recordings "
            "WHERE client_id = ? AND conversation_id = ? AND message_id IS NOT NULL ORDER BY id ASC",
            (client_id, conv_id),
        ).fetchall():
            if row["message_id"] not in audio_map:
                audio_map[row["message_id"]] = bytes(row["audio"])

        for row in db.execute(
            "SELECT m.id AS message_id, ha.audio, ha.mime_type "
            "FROM messages m JOIN handoff_audio ha ON ha.id = m.audio_id "
            "WHERE m.conversation_id = ? AND m.audio_id IS NOT NULL",
            (conv_id,),
        ).fetchall():
            if row["message_id"] not in audio_map and (row["mime_type"] or "audio/wav") == "audio/wav":
                audio_map[row["message_id"]] = bytes(row["audio"])
    return audio_map


# =====================================================================
# Company Knowledge Base documents (global across all browser sessions)
# =====================================================================
def _kb_row_to_dict(row):
    """Convert a kb_documents row to a clean API-safe dict."""
    if not row:
        return None
    d = dict(row)
    methods = d.get("extraction_methods") or "pymupdf"
    d["extraction_methods"] = [m.strip() for m in methods.split(",") if m.strip()]
    raw_stats = d.get("crawl_stats")
    if isinstance(raw_stats, str) and raw_stats.strip():
        try:
            parsed = json.loads(raw_stats)
            d["crawl_stats"] = parsed if isinstance(parsed, dict) else None
        except Exception:
            d["crawl_stats"] = None
    elif not isinstance(raw_stats, dict):
        d["crawl_stats"] = None
    return d


def create_kb_document(
    filename,
    stored_path,
    file_hash,
    file_size,
    page_count,
    chunk_count,
    extraction_methods,
    crawl_stats=None,
):
    """Persist metadata for an uploaded company PDF or crawled website document."""
    now = _now()
    methods_str = ",".join(extraction_methods or ["pymupdf"])
    stats_str = json.dumps(crawl_stats) if isinstance(crawl_stats, dict) else ""
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO kb_documents "
            "(filename, stored_path, file_hash, file_size, page_count, chunk_count, extraction_methods, crawl_stats, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (filename, stored_path, file_hash, file_size, page_count, chunk_count, methods_str, stats_str, now, now),
        )
        doc_id = cur.lastrowid
    return get_kb_document(doc_id)


def update_kb_document(
    doc_id,
    filename,
    stored_path,
    file_hash,
    file_size,
    page_count,
    chunk_count,
    extraction_methods,
    crawl_stats=None,
):
    """Update an existing KB document record when replacing a PDF or re-crawling a website."""
    now = _now()
    methods_str = ",".join(extraction_methods or ["pymupdf"])
    stats_str = json.dumps(crawl_stats) if isinstance(crawl_stats, dict) else ""
    with get_db() as db:
        cur = db.execute(
            "UPDATE kb_documents SET "
            "filename = ?, stored_path = ?, file_hash = ?, file_size = ?, "
            "page_count = ?, chunk_count = ?, extraction_methods = ?, crawl_stats = ?, updated_at = ? "
            "WHERE id = ?",
            (filename, stored_path, file_hash, file_size, page_count, chunk_count, methods_str, stats_str, now, doc_id),
        )
        if cur.rowcount == 0:
            return None
    return get_kb_document(doc_id)


def get_kb_document(doc_id):
    """Return one global KB document by id, or None."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, filename, stored_path, file_hash, file_size, page_count, "
            "chunk_count, extraction_methods, crawl_stats, created_at, updated_at "
            "FROM kb_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
    return _kb_row_to_dict(row)


def get_kb_document_by_filename(filename):
    """Find a global KB document matching filename (case-insensitive)."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, filename, stored_path, file_hash, file_size, page_count, "
            "chunk_count, extraction_methods, crawl_stats, created_at, updated_at "
            "FROM kb_documents WHERE LOWER(filename) = LOWER(?) ORDER BY id DESC LIMIT 1",
            (filename,),
        ).fetchone()
    return _kb_row_to_dict(row)


def get_kb_document_by_hash(file_hash):
    """Find an existing global KB document with the exact same SHA-256 content hash."""
    if not file_hash:
        return None
    with get_db() as db:
        row = db.execute(
            "SELECT id, filename, stored_path, file_hash, file_size, page_count, "
            "chunk_count, extraction_methods, crawl_stats, created_at, updated_at "
            "FROM kb_documents WHERE file_hash = ? ORDER BY id DESC LIMIT 1",
            (file_hash,),
        ).fetchone()
    return _kb_row_to_dict(row)


def list_kb_documents():
    """Return all global company KB documents, newest updated first."""
    with get_db() as db:
        rows = db.execute(
            "SELECT id, filename, stored_path, file_hash, file_size, page_count, "
            "chunk_count, extraction_methods, crawl_stats, created_at, updated_at "
            "FROM kb_documents ORDER BY updated_at DESC, id DESC"
        ).fetchall()
    return [_kb_row_to_dict(r) for r in rows]


def delete_kb_document(doc_id):
    """Delete a global KB document record. Returns the deleted doc dict or None."""
    doc = get_kb_document(doc_id)
    if doc is None:
        return None
    with get_db() as db:
        db.execute("DELETE FROM kb_documents WHERE id = ?", (doc_id,))
    return doc


def get_kb_stats():
    """Return aggregate Knowledge Base counts."""
    with get_db() as db:
        row = db.execute(
            "SELECT COUNT(*) AS doc_count, COALESCE(SUM(chunk_count), 0) AS total_chunks, "
            "COALESCE(SUM(page_count), 0) AS total_pages "
            "FROM kb_documents"
        ).fetchone()
    return {
        "documents": row["doc_count"] or 0,
        "chunks": row["total_chunks"] or 0,
        "pages": row["total_pages"] or 0,
    }


# =====================================================================
# Global Agent Settings (shared across all browser sessions)
# =====================================================================
def _ensure_agent_settings(db):
    row = db.execute(
        "SELECT company_name, agent_name, system_prompt, welcome_message, "
        "fallback_message, default_language, updated_at "
        "FROM agent_settings WHERE id = 1"
    ).fetchone()
    if row is not None:
        return dict(row)

    now = _now()
    db.execute(
        "INSERT INTO agent_settings "
        "(id, company_name, agent_name, system_prompt, welcome_message, fallback_message, default_language, updated_at) "
        "VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
        (
            DEFAULT_AGENT_SETTINGS["company_name"],
            DEFAULT_AGENT_SETTINGS["agent_name"],
            DEFAULT_AGENT_SETTINGS["system_prompt"],
            DEFAULT_AGENT_SETTINGS["welcome_message"],
            DEFAULT_AGENT_SETTINGS["fallback_message"],
            DEFAULT_AGENT_SETTINGS["default_language"],
            now,
        ),
    )
    return {**DEFAULT_AGENT_SETTINGS, "updated_at": now}


def get_agent_settings():
    """Return global company/agent configuration, creating defaults on first read."""
    with get_db() as db:
        return _ensure_agent_settings(db)


def update_agent_settings(updates):
    """Update global agent settings in SQLite and return the saved configuration."""
    with get_db() as db:
        current = _ensure_agent_settings(db)
        merged = {
            "company_name": str(updates.get("company_name", current["company_name"])).strip() or DEFAULT_AGENT_SETTINGS["company_name"],
            "agent_name": str(updates.get("agent_name", current["agent_name"])).strip() or DEFAULT_AGENT_SETTINGS["agent_name"],
            "system_prompt": str(updates.get("system_prompt", current["system_prompt"])).strip(),
            "welcome_message": str(updates.get("welcome_message", current["welcome_message"])).strip() or DEFAULT_AGENT_SETTINGS["welcome_message"],
            "fallback_message": str(updates.get("fallback_message", current["fallback_message"])).strip() or DEFAULT_AGENT_SETTINGS["fallback_message"],
            "default_language": str(updates.get("default_language", current["default_language"])).strip() or DEFAULT_AGENT_SETTINGS["default_language"],
        }
        now = _now()
        db.execute(
            "UPDATE agent_settings SET "
            "company_name = ?, agent_name = ?, system_prompt = ?, "
            "welcome_message = ?, fallback_message = ?, default_language = ?, updated_at = ? "
            "WHERE id = 1",
            (
                merged["company_name"],
                merged["agent_name"],
                merged["system_prompt"],
                merged["welcome_message"],
                merged["fallback_message"],
                merged["default_language"],
                now,
            ),
        )
        return {**merged, "updated_at": now}


def reset_agent_settings():
    """Restore default global agent settings."""
    return update_agent_settings(DEFAULT_AGENT_SETTINGS)


# =====================================================================
# WhatsApp follow-up delivery logs (deduplicated per conversation)
# =====================================================================
def claim_whatsapp_log(conversation_id, recipient_number, message_body, message_type="followup", allow_retry_failed=False):
    """
    Atomically reserve a WhatsApp send slot for (conversation_id, message_type) to prevent duplicates.
    Returns (log_dict, should_send_bool).
    """
    now = _now()
    with get_db() as db:
        row = db.execute(
            "SELECT id, conversation_id, recipient_number, message_type, message_body, "
            "status, provider_msg_id, error_message, created_at, updated_at "
            "FROM whatsapp_logs WHERE conversation_id = ? AND message_type = ?",
            (conversation_id, message_type),
        ).fetchone()
        if row is not None:
            existing = dict(row)
            if existing["status"] == "sent" or existing["status"] == "pending":
                return existing, False
            if existing["status"] == "failed" and not allow_retry_failed:
                return existing, False
            db.execute(
                "UPDATE whatsapp_logs SET recipient_number = ?, message_body = ?, "
                "status = 'pending', error_message = '', updated_at = ? WHERE id = ?",
                (recipient_number, message_body, now, existing["id"]),
            )
            updated = db.execute(
                "SELECT id, conversation_id, recipient_number, message_type, message_body, "
                "status, provider_msg_id, error_message, created_at, updated_at "
                "FROM whatsapp_logs WHERE id = ?",
                (existing["id"],),
            ).fetchone()
            return dict(updated), True

        cur = db.execute(
            "INSERT INTO whatsapp_logs "
            "(conversation_id, recipient_number, message_type, message_body, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
            (conversation_id, recipient_number, message_type, message_body, now, now),
        )
        created = db.execute(
            "SELECT id, conversation_id, recipient_number, message_type, message_body, "
            "status, provider_msg_id, error_message, created_at, updated_at "
            "FROM whatsapp_logs WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return dict(created), True


def update_whatsapp_log(log_id, status, provider_msg_id="", error_message=""):
    """Record final delivery result ('sent' or 'failed') for a WhatsApp log entry."""
    now = _now()
    with get_db() as db:
        db.execute(
            "UPDATE whatsapp_logs SET status = ?, provider_msg_id = ?, error_message = ?, updated_at = ? "
            "WHERE id = ?",
            (status, provider_msg_id or "", error_message or "", now, log_id),
        )
        row = db.execute(
            "SELECT id, conversation_id, recipient_number, message_type, message_body, "
            "status, provider_msg_id, error_message, created_at, updated_at "
            "FROM whatsapp_logs WHERE id = ?",
            (log_id,),
        ).fetchone()
    return dict(row) if row else None


def get_whatsapp_log(conversation_id, message_type="followup"):
    """Fetch the WhatsApp delivery log for a conversation, or None."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, conversation_id, recipient_number, message_type, message_body, "
            "status, provider_msg_id, error_message, created_at, updated_at "
            "FROM whatsapp_logs WHERE conversation_id = ? AND message_type = ?",
            (conversation_id, message_type),
        ).fetchone()
    return dict(row) if row else None


# =====================================================================
# Manager Handoffs, Browser-to-Browser Audio & WebRTC Signaling
# =====================================================================
def _handoff_row_to_dict(row):
    if not row:
        return None
    d = dict(row)
    if "ai_paused" in d:
        d["ai_paused"] = bool(d["ai_paused"])
    return d


def get_handoff(handoff_id):
    """Return one handoff record with joined conversation status, or None."""
    with get_db() as db:
        row = db.execute(
            "SELECT h.id, h.conversation_id, h.customer_name, h.customer_whatsapp, "
            "       h.status, h.reason, h.question, h.details, h.manager_name, "
            "       h.created_at, h.accepted_at, h.resolved_at, h.updated_at, "
            "       c.title AS conversation_title, c.session_type, c.call_status, "
            "       c.language, c.ai_paused, c.handoff_status "
            "FROM handoffs h "
            "JOIN conversations c ON c.id = h.conversation_id "
            "WHERE h.id = ?",
            (handoff_id,),
        ).fetchone()
    return _handoff_row_to_dict(row)


def get_active_handoff_for_conversation(conv_id):
    """Return latest pending/accepted handoff for a conversation, or latest handoff if any."""
    with get_db() as db:
        row = db.execute(
            "SELECT id FROM handoffs WHERE conversation_id = ? "
            "ORDER BY CASE status WHEN 'accepted' THEN 0 WHEN 'pending' THEN 1 ELSE 2 END, id DESC LIMIT 1",
            (conv_id,),
        ).fetchone()
    return get_handoff(row["id"]) if row else None


def create_handoff(
    client_id,
    conv_id,
    question,
    reason="kb_unavailable",
    details="",
    customer_name="",
    customer_whatsapp="",
):
    """
    Create a pending manager handoff request for a conversation, or reuse an active one
    to avoid flooding the manager dashboard with duplicate pending cards.
    Returns (handoff_dict, created_bool).
    """
    conv = get_conversation(client_id, conv_id)
    if conv is None:
        raise ConversationNotFound()

    cust_name = (customer_name or conv.get("customer_name") or "").strip()
    cust_wa = (customer_whatsapp or conv.get("customer_whatsapp") or "").strip()
    now = _now()

    with get_db() as db:
        existing = db.execute(
            "SELECT id, status FROM handoffs "
            "WHERE conversation_id = ? AND status IN ('pending', 'accepted') "
            "ORDER BY id DESC LIMIT 1",
            (conv_id,),
        ).fetchone()
        if existing:
            if existing["status"] == "pending":
                db.execute(
                    "UPDATE handoffs SET question = ?, details = ?, reason = ?, updated_at = ? WHERE id = ?",
                    ((question or "").strip(), (details or "").strip(), reason, now, existing["id"]),
                )
            return get_handoff(existing["id"]), False

        cur = db.execute(
            "INSERT INTO handoffs "
            "(conversation_id, client_id, customer_name, customer_whatsapp, status, reason, question, details, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)",
            (
                conv_id,
                client_id,
                cust_name,
                cust_wa,
                reason,
                (question or "").strip(),
                (details or "").strip(),
                now,
                now,
            ),
        )
        handoff_id = cur.lastrowid
        db.execute(
            "UPDATE conversations SET handoff_status = 'pending', updated_at = ? WHERE id = ?",
            (now, conv_id),
        )
    return get_handoff(handoff_id), True


def list_handoffs(status=None, limit=100):
    """List handoffs globally for the Manager Dashboard (pending/accepted first)."""
    params = []
    where = ""
    if status and status != "all":
        where = "WHERE h.status = ? "
        params.append(status)
    params.append(int(limit))

    with get_db() as db:
        rows = db.execute(
            "SELECT h.id, h.conversation_id, h.customer_name, h.customer_whatsapp, "
            "       h.status, h.reason, h.question, h.details, h.manager_name, "
            "       h.created_at, h.accepted_at, h.resolved_at, h.updated_at, "
            "       c.title AS conversation_title, c.session_type, c.call_status, "
            "       c.language, c.ai_paused, c.handoff_status "
            "FROM handoffs h "
            "JOIN conversations c ON c.id = h.conversation_id "
            f"{where}"
            "ORDER BY CASE h.status WHEN 'pending' THEN 0 WHEN 'accepted' THEN 1 ELSE 2 END, h.updated_at DESC, h.id DESC "
            "LIMIT ?",
            tuple(params),
        ).fetchall()
    return [_handoff_row_to_dict(r) for r in rows]


def accept_handoff(handoff_id, manager_name="Manager", manager_client_id=""):
    """Accept a handoff request and immediately pause AI responses on the conversation."""
    handoff = get_handoff(handoff_id)
    if handoff is None:
        return None
    if handoff["status"] in ("resolved", "cancelled"):
        return handoff

    mgr = (manager_name or "Manager").strip() or "Manager"
    now = _now()
    with get_db() as db:
        db.execute(
            "UPDATE handoffs SET status = 'accepted', manager_name = ?, manager_client_id = ?, "
            "accepted_at = COALESCE(accepted_at, ?), updated_at = ? WHERE id = ?",
            (mgr, manager_client_id or "", now, now, handoff_id),
        )
        db.execute(
            "UPDATE conversations SET handoff_status = 'accepted', ai_paused = 1, "
            "assigned_manager = ?, updated_at = ? WHERE id = ?",
            (mgr, now, handoff["conversation_id"]),
        )
    return get_handoff(handoff_id)


def resolve_handoff(handoff_id, end_call=True):
    """Mark a handoff resolved and clear active AI pause."""
    handoff = get_handoff(handoff_id)
    if handoff is None:
        return None
    now = _now()
    with get_db() as db:
        db.execute(
            "UPDATE handoffs SET status = 'resolved', resolved_at = COALESCE(resolved_at, ?), updated_at = ? "
            "WHERE id = ?",
            (now, now, handoff_id),
        )
        db.execute(
            "UPDATE conversations SET handoff_status = 'resolved', ai_paused = 0, updated_at = ? WHERE id = ?",
            (now, handoff["conversation_id"]),
        )
    return get_handoff(handoff_id)


MANAGER_UNAVAILABLE_MESSAGES = {
    "en": "Manager is not available right now. You can continue chatting with me or end the call.",
    "hi": "अभी कोई मैनेजर उपलब्ध नहीं है। आप मुझसे बात जारी रख सकते हैं या कॉल समाप्त कर सकते हैं।",
    "gu": "હાલમાં કોઈ મેનેજર ઉપલબ્ધ નથી. તમે મારી સાથે વાતચીત ચાલુ રાખી શકો છો અથવા કૉલ સમાપ્ત કરી શકો છો.",
}


def delete_handoff(handoff_id):
    """
    Delete a handoff request from the Manager Dashboard.
    If deleted while still pending (without accepting), mark the conversation
    as 'unavailable' and post a localized notice so the customer sees the manager is unavailable.
    """
    handoff = get_handoff(handoff_id)
    if handoff is None:
        return None

    conv = get_conversation_global(handoff["conversation_id"])
    was_pending = handoff["status"] == "pending"
    was_accepted = handoff["status"] == "accepted"
    now = _now()

    with get_db() as db:
        db.execute("DELETE FROM handoffs WHERE id = ?", (handoff_id,))
        if conv is not None:
            if was_pending:
                db.execute(
                    "UPDATE conversations SET handoff_status = 'unavailable', ai_paused = 0, "
                    "assigned_manager = '', updated_at = ? WHERE id = ?",
                    (now, conv["id"]),
                )
            elif was_accepted:
                db.execute(
                    "UPDATE conversations SET handoff_status = 'none', ai_paused = 0, "
                    "assigned_manager = '', updated_at = ? WHERE id = ?",
                    (now, conv["id"]),
                )

    notice_msg = None
    if was_pending and conv is not None:
        lang = conv.get("language") or Config.DEFAULT_LANGUAGE
        notice_text = MANAGER_UNAVAILABLE_MESSAGES.get(lang, MANAGER_UNAVAILABLE_MESSAGES["en"])
        notice_msg = add_message(
            conv["client_id"],
            conv["id"],
            "assistant",
            notice_text,
            language=lang,
            input_type="text",
            sender_type="system",
            sender_name="System",
        )

    return {
        "deleted_id": handoff_id,
        "conversation_id": handoff["conversation_id"],
        "was_pending": was_pending,
        "manager_unavailable": was_pending,
        "notice_message": notice_msg,
    }


def add_handoff_message(
    handoff_id,
    role,
    content,
    language="en",
    input_type="text",
    sender_type="manager",
    sender_name="",
    audio_id=None,
):
    """Insert a message into a conversation via handoff_id (works across customer/manager browsers)."""
    handoff = get_handoff(handoff_id)
    if handoff is None:
        return None
    conv = get_conversation_global(handoff["conversation_id"])
    if conv is None:
        return None
    return add_message(
        conv["client_id"],
        conv["id"],
        role,
        content,
        language=language,
        input_type=input_type,
        sender_type=sender_type,
        sender_name=sender_name,
        audio_id=audio_id,
    )


def save_handoff_audio(handoff_id, sender_role, audio_bytes, mime_type="audio/wav", duration=0.0, message_id=None):
    """Persist a live voice clip sent between customer and manager browsers."""
    now = _now()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO handoff_audio (handoff_id, message_id, sender_role, audio, mime_type, duration, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (handoff_id, message_id, sender_role, audio_bytes, mime_type or "audio/wav", float(duration or 0.0), now),
        )
        return cur.lastrowid


def attach_handoff_audio_message(audio_id, message_id):
    """Link a saved handoff_audio row with its transcript message_id."""
    with get_db() as db:
        db.execute(
            "UPDATE handoff_audio SET message_id = ? WHERE id = ?",
            (message_id, audio_id),
        )
        db.execute(
            "UPDATE messages SET audio_id = ? WHERE id = ?",
            (audio_id, message_id),
        )


def get_handoff_audio(handoff_id, audio_id):
    """Fetch audio bytes & mime type for a handoff voice clip."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, handoff_id, message_id, sender_role, audio, mime_type, duration, created_at "
            "FROM handoff_audio WHERE id = ? AND handoff_id = ?",
            (audio_id, handoff_id),
        ).fetchone()
    return dict(row) if row else None


def add_handoff_signal(handoff_id, sender_role, signal_type, payload_json):
    """Store a WebRTC SDP or ICE signal for browser-to-browser audio negotiation."""
    now = _now()
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO handoff_signals (handoff_id, sender_role, signal_type, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (handoff_id, sender_role, signal_type, payload_json, now),
        )
        return {
            "id": cur.lastrowid,
            "handoff_id": handoff_id,
            "sender_role": sender_role,
            "signal_type": signal_type,
            "payload": payload_json,
            "created_at": now,
        }


def get_handoff_signals(handoff_id, recipient_role, after_id=0):
    """Return peer signaling messages intended for recipient_role (sent by the other role)."""
    other_role = "manager" if recipient_role == "customer" else "customer"
    with get_db() as db:
        rows = db.execute(
            "SELECT id, handoff_id, sender_role, signal_type, payload, created_at "
            "FROM handoff_signals WHERE handoff_id = ? AND sender_role = ? AND id > ? ORDER BY id",
            (handoff_id, other_role, int(after_id or 0)),
        ).fetchall()
    return [dict(r) for r in rows]

# ---------- Self-test: python database.py (uses a temporary database, not your real one) ----------
if __name__ == "__main__":
    import os
    import shutil
    import sys
    import tempfile

    sys.stdout.reconfigure(encoding="utf-8")

    tmp_dir = tempfile.mkdtemp()
    Config.DATABASE_PATH = os.path.join(tmp_dir, "test.db")   # only for this test run
    init_db()
    init_db()   # calling it twice must be harmless
    print("1. Database created")

    conv = create_conversation("client-A", "en")
    assert conv["title"] == DEFAULT_TITLE
    print("2. Conversation created:", conv["id"])

    add_message("client-A", conv["id"], "user", "What is photosynthesis? " * 5, "en", "voice")
    add_message("client-A", conv["id"], "assistant", "Plants make food from sunlight.", "en")
    add_message("client-A", conv["id"], "user", "પ્રકાશસંશ્લેષણ શું છે?", "gu", "text")
    print("3. Three messages saved (including Gujarati)")

    conv_after = get_conversation("client-A", conv["id"])
    assert conv_after["title"].startswith("What is photosynthesis?"), conv_after["title"]
    assert conv_after["title"].endswith("…") and len(conv_after["title"]) <= TITLE_MAX_CHARS + 1
    print("4. Title taken from first question:", conv_after["title"])

    messages = get_messages("client-A", conv["id"])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[2]["content"] == "પ્રકાશસંશ્લેષણ શું છે?"
    print("5. Messages read back in order, Gujarati intact")

    history = get_history_for_llm("client-A", conv["id"], limit=2)
    assert [m["role"] for m in history] == ["assistant", "user"]
    print("6. LLM history gives the last 2 messages in order")

    listing = list_conversations("client-A")
    assert len(listing) == 1 and listing[0]["message_count"] == 3
    print("7. Sidebar list OK:", listing[0]["title"], "-", listing[0]["message_count"], "messages")

    stats = get_stats("client-A")
    assert stats == {"conversations": 1, "questions": 2, "voice_questions": 1}, stats
    print("8. Stats OK:", stats)

    # Privacy: another client must not see or touch client-A's data
    assert get_conversation("client-B", conv["id"]) is None
    assert list_conversations("client-B") == []
    try:
        get_messages("client-B", conv["id"])
        raise AssertionError("client-B could read client-A's messages!")
    except ConversationNotFound:
        pass
    assert delete_conversation("client-B", conv["id"]) is False
    print("9. Privacy OK: client-B cannot see or delete client-A's data")

    assert delete_conversation("client-A", conv["id"]) is True
    assert list_conversations("client-A") == []
    assert get_stats("client-A")["questions"] == 0   # messages were deleted too
    print("10. Delete OK (messages deleted with the conversation)")

    # ---------------- Voice recordings ----------------
    conv2 = create_conversation("client-A", "en")
    m1 = add_message("client-A", conv2["id"], "user", "hello voice", "en", "voice")

    fake_wav = b"RIFF-fake-wav-bytes"
    r1 = save_recording("client-A", fake_wav, 2.5, "en")
    assert get_recording_audio("client-A", r1) is None          # not linked to a question yet
    attach_recording("client-A", r1, conv2["id"], m1["id"])
    sessions = list_recordings("client-A")
    assert len(sessions) == 1 and sessions[0]["text"] == "hello voice" and sessions[0]["duration"] == 2.5
    assert get_recording_audio("client-A", r1) == fake_wav
    print("11. Recording saved, linked to its question, and read back")

    # A recording that never got linked is hidden, and removed by the next save
    r2 = save_recording("client-A", b"orphan", 1.0, "en")
    assert get_recording_audio("client-A", r2) is None
    assert len(list_recordings("client-A")) == 1
    r3 = save_recording("client-A", b"next", 1.0, "en")
    with get_db() as db:
        assert db.execute("SELECT COUNT(*) FROM recordings WHERE id = ?", (r2,)).fetchone()[0] == 0
    print("12. Unlinked recordings are hidden and cleaned up")

    # Privacy for recordings
    assert list_recordings("client-B") == []
    assert get_recording_audio("client-B", r1) is None
    attach_recording("client-B", r3, conv2["id"], m1["id"])       # wrong client: must change nothing
    assert get_recording_audio("client-A", r3) is None
    print("13. Privacy OK: client-B cannot hear or link client-A's recordings")

    # Only the newest MAX_RECORDINGS_PER_CLIENT are kept
    for i in range(25):
        msg = add_message("client-A", conv2["id"], "user", f"question {i}", "en", "voice")
        rid = save_recording("client-A", b"x" * 10, 1.0, "en")
        attach_recording("client-A", rid, conv2["id"], msg["id"])
    kept = list_recordings("client-A", limit=100)
    assert len(kept) == MAX_RECORDINGS_PER_CLIENT, len(kept)
    assert kept[0]["text"] == "question 24"                       # newest first
    print(f"14. Limit OK: only the newest {MAX_RECORDINGS_PER_CLIENT} recordings are kept")

    # Deleting a conversation deletes its recordings
    assert delete_conversation("client-A", conv2["id"]) is True
    assert list_recordings("client-A", limit=100) == []
    with get_db() as db:
        assert db.execute("SELECT COUNT(*) FROM recordings WHERE client_id = 'client-A'").fetchone()[0] == 0
    print("15. Delete OK (recordings deleted with the conversation)")
        # Deleting ONE recording keeps the conversation and its messages
    conv3 = create_conversation("client-A", "en")
    m3 = add_message("client-A", conv3["id"], "user", "to delete", "en", "voice")
    r4 = save_recording("client-A", b"bye", 1.0, "en")
    attach_recording("client-A", r4, conv3["id"], m3["id"])
    assert delete_recording("client-B", r4) is False          # another client cannot delete it
    assert get_recording_audio("client-A", r4) == b"bye"
    assert delete_recording("client-A", r4) is True
    assert get_recording_audio("client-A", r4) is None
    assert delete_recording("client-A", r4) is False          # already gone
    assert any(m["content"] == "to delete" for m in get_messages("client-A", conv3["id"]))
    print("16. Delete one recording OK (the question text stays in the conversation)")

    # ---------------- Global Knowledge Base documents ----------------
    doc = create_kb_document(
        "company_policy.pdf", "/tmp/company_policy.pdf", "abc123", 1024, 3, 12, ["pymupdf", "mistral_ocr"]
    )
    assert doc["filename"] == "company_policy.pdf" and doc["extraction_methods"] == ["pymupdf", "mistral_ocr"]
    assert get_kb_document_by_filename("COMPANY_POLICY.PDF")["id"] == doc["id"]
    assert get_kb_stats() == {"documents": 1, "chunks": 12, "pages": 3}
    doc_updated = update_kb_document(
        doc["id"], "company_policy.pdf", "/tmp/company_policy_v2.pdf", "def456", 2048, 4, 15, ["pymupdf"]
    )
    assert doc_updated["chunk_count"] == 15 and get_kb_stats()["chunks"] == 15
    deleted_doc = delete_kb_document(doc["id"])
    assert deleted_doc["id"] == doc["id"] and list_kb_documents() == []
    print("17. Global KB document CRUD and stats OK")

    # ---------------- Global Agent Settings ----------------
    cfg = get_agent_settings()
    assert cfg["company_name"] == DEFAULT_AGENT_SETTINGS["company_name"]
    updated_cfg = update_agent_settings({
        "company_name": "NovaTech",
        "agent_name": "Aria",
        "system_prompt": "Always be concise and polite.",
        "welcome_message": "Hi! Welcome to {company_name}, I am {agent_name}.",
        "fallback_message": "Sorry, I don't have that information. Could you please ask something else?",
        "default_language": "hi",
    })
    assert updated_cfg["company_name"] == "NovaTech" and get_agent_settings()["default_language"] == "hi"
    reset_cfg = reset_agent_settings()
    assert reset_cfg["company_name"] == DEFAULT_AGENT_SETTINGS["company_name"]
    print("18. Global Agent Settings get/update/reset OK")

    # ---------------- Call customer details ----------------
    call_conv = create_conversation(
        "client-A", "en", session_type="call", customer_name="Aarav Patel", customer_whatsapp="+919876543210"
    )
    assert call_conv["customer_name"] == "Aarav Patel"
    assert call_conv["customer_whatsapp"] == "+919876543210"
    assert call_conv["session_type"] == "call"
    print("19. Call customer details stored with conversation OK")

    # ---------------- WhatsApp deduplicated logs ----------------
    wlog, should_send = claim_whatsapp_log(call_conv["id"], "+919876543210", "Thanks for calling!")
    assert should_send is True and wlog["status"] == "pending"
    wlog2 = update_whatsapp_log(wlog["id"], "sent", provider_msg_id="wamid.123")
    assert wlog2["status"] == "sent" and wlog2["provider_msg_id"] == "wamid.123"
    wlog_dup, should_send_dup = claim_whatsapp_log(call_conv["id"], "+919876543210", "Duplicate!")
    assert should_send_dup is False and wlog_dup["id"] == wlog["id"]
    print("20. WhatsApp deduplicated logging OK")

    # ---------------- Manager handoffs & WebRTC signals ----------------
    h1, created1 = create_handoff("client-A", call_conv["id"], "What is your SLA guarantee?", reason="kb_unavailable")
    assert created1 is True and h1["status"] == "pending"
    h1_dup, created2 = create_handoff("client-A", call_conv["id"], "Updated SLA question", reason="kb_unavailable")
    assert created2 is False and h1_dup["id"] == h1["id"]
    h1_acc = accept_handoff(h1["id"], manager_name="Alex", manager_client_id="mgr-B")
    assert h1_acc["status"] == "accepted" and h1_acc["ai_paused"] is True
    mgr_msg = add_handoff_message(h1["id"], "assistant", "Hi, Alex here! Our SLA is 99.9%.", sender_type="manager", sender_name="Alex")
    assert mgr_msg["sender_type"] == "manager" and mgr_msg["sender_name"] == "Alex"
    sig = add_handoff_signal(h1["id"], "manager", "offer", '{"type":"offer","sdp":"v=0"}')
    cust_sigs = get_handoff_signals(h1["id"], "customer", after_id=0)
    assert len(cust_sigs) == 1 and cust_sigs[0]["id"] == sig["id"]
    aid = save_handoff_audio(h1["id"], "manager", b"RIFFfakewav", mime_type="audio/wav", duration=1.0, message_id=mgr_msg["id"])
    assert get_handoff_audio(h1["id"], aid)["audio"] == b"RIFFfakewav"
    h1_res = resolve_handoff(h1["id"], end_call=True)
    assert h1_res["status"] == "resolved"
    print("21. Manager handoffs, signals, and audio storage OK")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\nALL DATABASE TESTS PASSED")