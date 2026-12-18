import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

os.environ["ANONYMIZED_TELEMETRY"] = "false"

from dotenv import load_dotenv

load_dotenv()

from browser_use import Agent, Browser, ChatGoogle  # noqa: E402
from pydantic import BaseModel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telegram_ping import notify_new_listings  # noqa: E402

TRANSIENT = ("429", "502", "503", "unavailable", "resource_exhausted", "overloaded", "timeout", "timed out")
FAILURE_WORDS = ("incomplete", "session was lost", "session lost", "browser session", "could not complete",
                 "unable to", "failed to", "crashed", "did not finish")

TASK = (
    "You are on a company careers page: {url}\n"
    "Goal: find every job listing for students and early-career people, meaning titles that contain "
    "intern, internship, new grad, graduate, university, campus, apprentice, fellow or resident.\n"
    "Method: the page lists many jobs and may load more as you scroll, or have a Show more button. "
    "Use the page's own search box or filters, and search each of these words one at a time: "
    "intern, new grad, graduate, university, fellow, resident. Do not stop after the first screen of jobs.\n"
    "For each matching listing return its title, its full URL, and its location.\n"
    "In the notes field, say in one short paragraph what you searched for and roughly how many jobs "
    "you looked at, so your work can be checked.\n"
    "Set complete to true ONLY if you searched every one of the six words and are confident the list is "
    "final. Set complete to false if the browser failed, a page would not load, or you could not finish.\n"
    "Rules: stay on this website, do not sign in, do not fill in any application form, do not apply to "
    "anything. If after searching you find none, return an empty list and say in the notes what you tried."
)


class Listing(BaseModel):
    title: str
    url: str
    location: str = ""


class Listings(BaseModel):
    listings: list[Listing]
    notes: str = ""
    complete: bool = False  # the agent's own claim that it finished the whole search


def safe(fn):
    try:
        return fn()
    except Exception:
        return None


def judge(result):
    """(trusted, reason). 'completed' only means the loop stopped, not that the job was finished."""
    status = str(getattr(result, "status", "?"))
    structured = getattr(result, "structured_output", None)
    if status != "completed":
        return False, f"status is {status}"
    if structured is None:
        return False, "no structured answer"
    if not structured.complete:
        return False, "the agent says it did not finish"
    if any(w in (structured.notes or "").lower() for w in FAILURE_WORDS):
        return False, "the notes mention a failure"
    if getattr(result, "success", None) is False:
        return False, "the agent reported the task unfinished"
    return True, "ok"


def usage_of(result):
    u = getattr(result, "usage", None)
    if isinstance(u, dict):
        return {k: int(u.get(k, 0) or 0) for k in ("input", "output", "requests")}
    return {"input": 0, "output": 0, "requests": 0}


def run_once(url, model, key, workspace, max_steps, timeout, headless):
    host = urlparse(url).hostname
    agent = Agent(
        task=TASK.format(url=url),
        llm=ChatGoogle(model=model, api_key=key),
        browser=Browser("chromium", headless=True if headless else None, allowed_domains=[host]),
        use_vision=False,
        output_model_schema=Listings,
        workspace=str(workspace.resolve()),
    )
    return asyncio.run(agent.run(max_steps=max_steps, timeout=timeout))


def main():
    ap = argparse.ArgumentParser(description="Find intern / new grad listings on a careers page with Browser Use")
    ap.add_argument("--company", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--headless", action="store_true", help="no visible browser window")
    ap.add_argument("--notify", action="store_true", help="send new listings to Telegram (only if the result is trusted)")
    args = ap.parse_args()

    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        print("GOOGLE_API_KEY is missing from .env")
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("runs") / f"{args.company.lower().replace(' ', '-')}-{stamp}"
    t0 = time.perf_counter()
    result, trusted, reason, attempt_log = None, False, "", []

    for attempt in range(1, args.attempts + 1):
        workspace = run_dir / f"attempt-{attempt}"
        workspace.mkdir(parents=True, exist_ok=True)
        print(f"attempt {attempt}/{args.attempts}: {args.company} -> {args.url}")
        result = run_once(args.url, args.model, key, workspace, args.max_steps, args.timeout, args.headless)
        trusted, reason = judge(result)
        structured = getattr(result, "structured_output", None)
        attempt_log.append({
            "attempt": attempt, "status": str(getattr(result, "status", "?")), "trusted": trusted,
            "reason": reason, "steps": safe(lambda: result.number_of_steps()),
            "seconds": safe(lambda: round(result.total_duration_seconds(), 1)),
            "usage": usage_of(result), "listings": len(structured.listings) if structured else 0,
        })
        a = attempt_log[-1]
        print(f"  -> trusted: {trusted} ({reason}) | listings: {a['listings']} | steps: {a['steps']} | "
              f"seconds: {a['seconds']} | tokens in/out: {a['usage']['input']}/{a['usage']['output']}")
        error = str(getattr(result, "error", "") or "")
        if trusted:
            break
        if str(getattr(result, "status", "")) == "error" and not any(t in error.lower() for t in TRANSIENT):
            break  # a real error, not a busy server: retrying will not help
        if attempt < args.attempts:
            wait = 20 * 2 ** (attempt - 1)  # 20 s, 40 s, 80 s
            print(f"  waiting {wait} s before the next attempt")
            time.sleep(wait)

    structured = getattr(result, "structured_output", None)
    listings = [x.model_dump() for x in structured.listings] if structured else []
    total = {k: sum(a["usage"][k] for a in attempt_log) for k in ("input", "output", "requests")}
    out = {
        "company": args.company, "url": args.url, "source": "browser", "model": args.model,
        "trustworthy": trusted, "reason": reason, "attempts": len(attempt_log), "attempt_log": attempt_log,
        "usage_total": total, "seconds_total": round(time.perf_counter() - t0, 1),
        "cost_usd_last_attempt": getattr(result, "cost_usd", None),
        "listings": listings, "notes": structured.notes if structured else "",
        "error": str(getattr(result, "error", "") or ""),
    }
    (run_dir / "result.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    print(f"\nattempts: {len(attempt_log)} | seconds total: {out['seconds_total']} | "
          f"tokens total: {total['input']} in, {total['output']} out, {total['requests']} requests")
    if trusted:
        print(f"RESULT TRUSTED: {len(listings)} listing(s)")
        for x in listings:
            print(f"   - {x['title']} | {x['location'] or 'no location'} | {x['url']}")
    else:
        print(f"RESULT NOT TRUSTED ({reason}). Treat the listing count as UNKNOWN, not zero.")
        for x in listings:
            print(f"   (unverified) {x['title']} | {x['url']}")
    print("agent notes:", (out["notes"] or "(none)")[:500])
    print(f"saved to {run_dir / 'result.json'}")

    if args.notify:
        if trusted:
            notify_new_listings(args.company, listings)
        else:
            print("Telegram ping skipped: the result is not trusted")


if __name__ == "__main__":
    main()