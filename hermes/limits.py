import os
from contextlib import closing
from datetime import date

from hermes.store import _connect

DAILY_LIMIT = int(os.environ.get("DAILY_MESSAGE_LIMIT", "20"))


def _ensure(conn):
    conn.execute(
        "CREATE TABLE IF NOT EXISTS usage ("
        "chat_id INTEGER NOT NULL, day TEXT NOT NULL, "
        "messages INTEGER NOT NULL DEFAULT 0, "
        "chars_in INTEGER NOT NULL DEFAULT 0, "
        "chars_out INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY (chat_id, day))"
    )


def used_today(chat_id):
    with closing(_connect()) as conn, conn:
        _ensure(conn)
        row = conn.execute(
            "SELECT messages FROM usage WHERE chat_id = ? AND day = ?",
            (chat_id, date.today().isoformat()),
        ).fetchone()
    return row[0] if row else 0


def record(chat_id, chars_in, chars_out):
    with closing(_connect()) as conn, conn:
        _ensure(conn)
        conn.execute(
            "INSERT INTO usage (chat_id, day, messages, chars_in, chars_out) "
            "VALUES (?, ?, 1, ?, ?) "
            "ON CONFLICT(chat_id, day) DO UPDATE SET "
            "messages = messages + 1, "
            "chars_in = chars_in + excluded.chars_in, "
            "chars_out = chars_out + excluded.chars_out",
            (chat_id, date.today().isoformat(), chars_in, chars_out),
        )