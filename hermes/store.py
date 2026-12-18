import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

DB_PATH = Path(os.environ.get("HERMES_DATA_DIR") or Path(__file__).resolve().parent.parent / "hermes_data") / "hermes.sqlite"


def _connect():
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS messages ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, "
        "role TEXT NOT NULL, content TEXT NOT NULL, ts REAL NOT NULL)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages (chat_id, id)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS seen_updates ("
        "update_id INTEGER PRIMARY KEY, ts REAL NOT NULL)"
    )
    return conn


def first_time_seeing(update_id):
    """True the first time an update_id is seen, False for a repeat."""
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO seen_updates (update_id, ts) VALUES (?, ?)",
            (update_id, time.time()),
        )
        return cur.rowcount == 1


def add_message(chat_id, role, content):
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, ts) VALUES (?, ?, ?, ?)",
            (chat_id, role, content, time.time()),
        )


def last_turns(chat_id, n=6):
    """The last n messages of one chat, oldest first, as (role, content)."""
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, n),
        ).fetchall()
    return list(reversed(rows))