"""Lightweight SQLite persistence for MonsterMatchup email signups and per-game fan chat."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "data" / "monstermatchup.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

# Lightweight profanity masking for public fan chat
_BLOCKED_WORDS = [
    "fuck", "shit", "bitch", "asshole", "cunt", "dick", "bastard", "slut", "whore",
]
_PROFANITY_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _BLOCKED_WORDS) + r")\w*\b",
    re.IGNORECASE,
)


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subscribers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                name TEXT DEFAULT '',
                favorite_team TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_id TEXT NOT NULL,
                username TEXT NOT NULL,
                team_flair TEXT DEFAULT '',
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_room ON chat_messages (room_id, id DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sponsor_inquiries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                company TEXT DEFAULT '',
                email TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def clean_chat_text(text: str) -> str:
    text = " ".join(text.strip().split())[:280]
    return _PROFANITY_RE.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), text)


def add_subscriber(email: str, name: str = "", favorite_team: str = "") -> dict[str, Any]:
    email_clean = email.strip().lower()
    if not EMAIL_RE.match(email_clean):
        raise ValueError("Please enter a valid email address.")

    name_clean = " ".join(name.strip().split())[:60]
    team_clean = favorite_team.strip().upper()[:4]
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        existing = conn.execute(
            "SELECT id, email, favorite_team FROM subscribers WHERE email = ?",
            (email_clean,),
        ).fetchone()
        if existing:
            # Update favorite team/name if provided
            if team_clean or name_clean:
                conn.execute(
                    "UPDATE subscribers SET name = COALESCE(NULLIF(?, ''), name), "
                    "favorite_team = COALESCE(NULLIF(?, ''), favorite_team) WHERE email = ?",
                    (name_clean, team_clean, email_clean),
                )
                conn.commit()
            total = conn.execute("SELECT COUNT(*) FROM subscribers").fetchone()[0]
            return {"status": "already_subscribed", "email": email_clean, "subscriber_count": int(total)}

        conn.execute(
            "INSERT INTO subscribers (email, name, favorite_team, created_at) VALUES (?, ?, ?, ?)",
            (email_clean, name_clean, team_clean, now),
        )
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM subscribers").fetchone()[0]
        return {"status": "subscribed", "email": email_clean, "subscriber_count": int(total)}


def get_subscriber_count() -> int:
    with _get_conn() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM subscribers").fetchone()[0])


def add_chat_message(room_id: str, username: str, message: str, team_flair: str = "") -> dict[str, Any]:
    room_clean = re.sub(r"[^A-Z0-9_]", "", room_id.upper())[:24]
    user_clean = " ".join(username.strip().split())[:24] or "NFL Fan"
    flair_clean = re.sub(r"[^A-Z]", "", team_flair.upper())[:4]
    msg_clean = clean_chat_text(message)
    if not msg_clean:
        raise ValueError("Message cannot be empty.")

    now = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO chat_messages (room_id, username, team_flair, message, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (room_clean, user_clean, flair_clean, msg_clean, now),
        )
        conn.commit()
        return {
            "id": int(cur.lastrowid),
            "room_id": room_clean,
            "username": user_clean,
            "team_flair": flair_clean,
            "message": msg_clean,
            "created_at": now,
        }


def get_chat_messages(room_id: str, limit: int = 60) -> list[dict[str, Any]]:
    room_clean = re.sub(r"[^A-Z0-9_]", "", room_id.upper())[:24]
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, room_id, username, team_flair, message, created_at "
            "FROM chat_messages WHERE room_id = ? ORDER BY id DESC LIMIT ?",
            (room_clean, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def add_sponsor_inquiry(name: str, company: str, email: str, message: str) -> dict[str, Any]:
    email_clean = email.strip().lower()
    if not EMAIL_RE.match(email_clean):
        raise ValueError("Please enter a valid email address.")
    name_clean = " ".join(name.strip().split())[:80]
    company_clean = " ".join(company.strip().split())[:80]
    msg_clean = " ".join(message.strip().split())[:1000]
    if not name_clean or not msg_clean:
        raise ValueError("Name and message are required.")

    now = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO sponsor_inquiries (name, company, email, message, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (name_clean, company_clean, email_clean, msg_clean, now),
        )
        conn.commit()
        return {"id": int(cur.lastrowid), "status": "received", "created_at": now}


# Ensure tables exist on import
init_db()
