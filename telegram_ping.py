import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

SEEN_FILE = Path(__file__).resolve().parent.parent / "hermes_data" / "scout_seen.json"
MAX_PER_RUN = 5


def send_telegram(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram ping skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing in .env")
        return False
    try:
        r = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "link_preview_options": {"is_disabled": True}},
            timeout=30,
        )
    except httpx.HTTPError as e:
        # print only the error type: the message of some errors contains the URL, and the URL contains the token
        print(f"Telegram ping failed: {type(e).__name__}")
        return False
    if r.status_code != 200:
        try:
            why = r.json().get("description", "")
        except ValueError:
            why = ""
        print(f"Telegram ping failed: HTTP {r.status_code} {why}")
        return False
    return True


def load_seen() -> set:
    try:
        return set(json.loads(SEEN_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def save_seen(seen: set) -> None:
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEEN_FILE.write_text(json.dumps(sorted(seen), indent=2), encoding="utf-8")


def notify_new_listings(company: str, listings: list, remember: bool = True) -> int:
    """Send one Telegram message per listing not sent before. Returns how many were sent."""
    seen = load_seen()
    fresh = [x for x in listings if x.get("url") and x["url"] not in seen]
    if not fresh:
        print("Telegram ping: nothing new to report")
        return 0
    sent = 0
    for x in fresh[:MAX_PER_RUN]:
        text = f"New at {company}: {x['title']}\nLocation: {x.get('location') or 'not listed'}\n{x['url']}"
        if not send_telegram(text):
            break
        sent += 1
        seen.add(x["url"])
        time.sleep(1)
    if sent == MAX_PER_RUN and len(fresh) > MAX_PER_RUN:
        send_telegram(f"{len(fresh) - MAX_PER_RUN} more new listings at {company} were not sent. They will be sent on the next run.")
    if remember:
        save_seen(seen)
    print(f"Telegram ping: sent {sent} message(s)")
    return sent