import argparse
import html as htmllib
import json
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx

from llm_toolkit.tool_loop import fetch_url
from scout.ats import HEADERS, TIMEOUT, find_postings
from scout.crew_graph import run_crew
from scout.crew_llm import with_retry
from scout.extractor import extract_jd, extract_resume
from scout.postings import JobPosting

TITLE_BONUS = re.compile(r"\b(machine learning|ml|ai|research|data|nlp)\b", re.IGNORECASE)
PHD_WORDS = re.compile(r"\b(ph\.?d\.?|doctoral|postdoc\w*)", re.IGNORECASE)
MASTERS_WORDS = re.compile(r"\b(master'?s|masters|msc|mba)\b", re.IGNORECASE)
PURSUING = re.compile(
    r"\b(pursuing|enrolled\s+in|working\s+toward|candidate\s+for)\b[^.]{0,60}\b(ph\.?d|master'?s|masters|doctoral)",
    re.IGNORECASE)


def html_to_text(s):
    s = htmllib.unescape(s or "")
    s = re.sub(r"<(br|/p|/li|/h\d|/div)[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    s = htmllib.unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def description_for(p, slug):
    """Plain-text job description: from the API when it has one, else from the posting page."""
    if p.description:
        return p.description
    try:
        if p.source == "greenhouse" and slug and p.job_id:
            r = httpx.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{p.job_id}",
                          headers=HEADERS, timeout=TIMEOUT)
            time.sleep(0.3)
            if r.status_code == 200:
                return html_to_text(r.json().get("content", ""))
        return fetch_url(p.url)
    except Exception:
        return ""  # for example a page that needs JavaScript


def score(p, text, skills):
    hay = f"{p.title}\n{text}".lower()
    hits = [s.strip() for s in skills if len(s.strip()) > 2
            and re.search(rf"(?<![a-z0-9]){re.escape(s.strip().lower())}(?![a-z0-9])", hay)]
    bonus = 3 if TITLE_BONUS.search(p.title) else 0
    return len(hits) + bonus, hits


def eligibility_note(title, text, degree):
    """Warn when a posting seems to need a degree beyond yours. A heuristic on the title and the
    description: always read the posting itself."""
    if PHD_WORDS.search(title):
        return "the title asks for a PhD"
    if degree == "bachelor" and MASTERS_WORDS.search(title):
        return "the title asks for a Master's"
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        low = sentence.lower()
        m = PURSUING.search(sentence)
        if not m or "bachelor" in low or "undergrad" in low:
            continue
        phd = bool(PHD_WORDS.search(m.group(2)))
        if phd or degree == "bachelor":
            return ("the description mentions pursuing a PhD" if phd
                    else "the description mentions pursuing a Master's")
    return ""


def run_browser_worker(company, url):
    """Run the browser agent in its own isolated environment and read the result file it saves."""
    bad = {"trusted": False, "listings": [], "usage": {}, "seconds": None}
    if not re.match(r"^https?://[^\s/]+\.[^\s/]+", url or ""):
        return {**bad, "reason": f"'{url}' is not a web address"}
    if "qtvc=" in url:
        return {**bad, "reason": "the URL contains qtvc=, which IBM's robots.txt disallows: remove that part"}
    uv = shutil.which("uv")
    if not uv:
        return {**bad, "reason": "uv was not found on PATH"}
    cmd = [uv, "run", "--no-project", "--with", "browser-use", "python", "browser_agent/listings.py",
           "--company", company, "--url", url, "--headless"]
    print(f"  starting the browser agent for {company} (usually 2 to 8 minutes) ...")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=1800)
    except subprocess.TimeoutExpired:
        return {**bad, "reason": "the worker took longer than 30 minutes"}
    found = re.findall(r"saved to (\S+result\.json)", (proc.stdout or "") + (proc.stderr or ""))
    if not found:
        return {**bad, "reason": f"the worker saved no result file (exit code {proc.returncode})"}
    data = json.loads(Path(found[-1]).read_text(encoding="utf-8"))
    return {"trusted": bool(data.get("trustworthy")), "reason": data.get("reason", ""),
            "listings": data.get("listings", []), "usage": data.get("usage_total", {}),
            "seconds": data.get("seconds_total")}


def draft_letters(pool, resume, out_dir):
    """Run the Week 9 crew on each posting and save the letter as a DRAFT with its status on top."""
    (out_dir / "letters").mkdir(parents=True, exist_ok=True)
    results = []
    for n, x in enumerate(pool, 1):
        company = x["company"].title()
        print(f"\nletter {n}/{len(pool)}: {company} | {x['title']}")
        try:
            jd = with_retry(lambda: extract_jd(x["_text"]))
            res = run_crew(resume, jd, company)
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}")
            results.append({"company": company, "job": x["title"], "status": f"failed: {type(e).__name__}"})
            continue
        verdict = res["verdict"]
        approved = bool(verdict and verdict.approved)
        status = "approved" if approved else "NOT APPROVED"
        open_fixes = [] if approved or not verdict else [f"sentence {r.line_number}: {r.issue}" for r in verdict.revisions]
        name = re.sub(r"[^A-Za-z0-9]+", "-", f"{n:02d}-{company}-{x['title']}").strip("-")[:90]
        header = (f"JOB: {x['title']} at {company}\nURL: {x['url']}\nLOCATION: {x['location'] or 'not listed'}\n"
                  f"STATUS: {status}\n" + "".join(f"OPEN FIX: {f}\n" for f in open_fixes)
                  + "DRAFT ONLY: read it, check every claim against your resume, and check the posting's "
                    "eligibility before using it.\n\n")
        (out_dir / "letters" / f"{name}.txt").write_text(header + res["letter"], encoding="utf-8")
        u = res["usage"]
        print(f"  {status} | revision rounds: {res['revision_rounds']} | model calls: {u.calls} | tokens: {u.total_tokens}")
        results.append({"company": company, "job": x["title"], "url": x["url"], "status": status,
                        "rounds": res["revision_rounds"], "calls": u.calls, "tokens": u.total_tokens,
                        "file": f"{name}.txt"})
    return results


def main():
    ap = argparse.ArgumentParser(description="Scout pipeline, dry run: find postings, rank them, draft letters")
    ap.add_argument("companies", nargs="+", help="company names; write name=slug to give the ATS slug yourself")
    ap.add_argument("--careers", action="append", default=[],
                    help="NAME=URL careers page, used by the browser agent when the company has no ATS API")
    ap.add_argument("--resume", default="test_data/Lalithya.resumee.pdf")
    ap.add_argument("--degree", choices=["bachelor", "master"], default="bachelor",
                    help="your degree level: postings asking for more get a CHECK tag")
    ap.add_argument("--top", type=int, default=10, help="how many ranked postings to print")
    ap.add_argument("--letters", type=int, default=0, help="draft letters for the top N postings without a warning")
    ap.add_argument("--max-describe", type=int, default=40, help="most descriptions to fetch per company")
    args = ap.parse_args()

    careers = {}
    for item in args.careers:
        name, _, url = item.partition("=")
        careers[name.strip().lower()] = url.strip()

    out_dir = Path("pipeline_outputs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("reading the resume ...")
    resume = with_retry(lambda: extract_resume(args.resume))
    skills = list(resume.skills)

    summary, collected = [], []
    for item in args.companies:
        name, _, slug_arg = item.partition("=")
        print(f"\n{name}:")
        r = find_postings(name, slug_arg or None, early_only=True)
        if r["source"] != "browser":
            print(f"  {r['source']} API: {len(r['postings'])} intern / new grad postings of {r['total_jobs']} "
                  f"jobs, {r['seconds']:.1f} s, 0 tokens")
            summary.append({"company": name, "source": r["source"], "found": len(r["postings"]),
                            "status": "ok", "seconds": round(r["seconds"], 1), "tokens": 0})
            collected += [(p, r["slug"]) for p in r["postings"][: args.max_describe]]
            continue
        url = careers.get(name.lower())
        if not url:
            print(f"  no Greenhouse, Lever or Ashby board found. Give its careers page with --careers {name}=URL")
            summary.append({"company": name, "source": "browser", "found": None,
                            "status": "needs --careers URL", "seconds": None, "tokens": 0})
            continue
        w = run_browser_worker(name, url)
        tokens = (w["usage"].get("input", 0) or 0) + (w["usage"].get("output", 0) or 0)
        if w["trusted"]:
            print(f"  browser agent: {len(w['listings'])} postings, {w['seconds']} s, {tokens} tokens")
        else:
            print(f"  browser agent result NOT TRUSTED ({w['reason']}). The count is UNKNOWN, not zero.")
        summary.append({"company": name, "source": "browser",
                        "found": len(w["listings"]) if w["trusted"] else None,
                        "status": "ok" if w["trusted"] else f"UNKNOWN: {w['reason']}",
                        "seconds": w["seconds"], "tokens": tokens})
        if w["trusted"]:
            for x in w["listings"]:
                collected.append((JobPosting(company=name, title=x["title"], url=x["url"],
                                             location=x.get("location", ""), source="browser"), None))

    print(f"\nreading {len(collected)} job descriptions and ranking them ...")
    ranked = []
    for p, slug in collected:
        text = description_for(p, slug)
        sc, hits = score(p, text, skills)
        warn = eligibility_note(p.title, text, args.degree)
        ranked.append({"score": sc, "skills_found": hits, "eligibility_warning": warn,
                       "description_chars": len(text), "_text": text,
                       **p.model_dump(exclude={"description"})})
    ranked.sort(key=lambda x: (bool(x["eligibility_warning"]), -x["score"]))  # postings with a warning go last

    print("\n" + "=" * 70 + "\nRANKED POSTINGS (keyword score; CHECK means it may ask for a degree you lack)\n" + "=" * 70)
    for i, x in enumerate(ranked[: args.top], 1):
        notes = []
        if x["eligibility_warning"]:
            notes.append("CHECK: " + x["eligibility_warning"])
        if not x["description_chars"]:
            notes.append("description not readable")
        tag = f" [{'; '.join(notes)}]" if notes else ""
        print(f"{i}. [{x['score']}] {x['company']} | {x['title']} | {x['location'] or 'no location'}{tag}")
        print(f"     {x['url']}")
        print(f"     skills found: {', '.join(x['skills_found'][:6]) or 'none'}")

    letters = []
    if args.letters:
        pool = [x for x in ranked if not x["eligibility_warning"] and x["description_chars"] > 300][: args.letters]
        if not pool:
            print("\nno posting without a warning and with a readable description: no letters drafted")
        else:
            letters = draft_letters(pool, resume, out_dir)

    print("\n" + "=" * 70 + "\nSOURCES\n" + "=" * 70)
    for s in summary:
        print(f"{s['company']:<14} {s['source']:<11} found: {s['found']} | {s['status']} | "
              f"seconds: {s['seconds']} | tokens: {s['tokens']}")
    if letters:
        print("\n" + "=" * 70 + "\nLETTERS (drafts)\n" + "=" * 70)
        for l in letters:
            print(f"{l['company']:<12} {l['job'][:46]:<46} {l['status']} | tokens: {l.get('tokens', '-')}")
        print(f"letters are in {out_dir / 'letters'}")
    print("\nDRY RUN: nothing was submitted, and this tool has no code that applies to anything.")
    print("Check every posting's location and eligibility (country, work authorization, degree) before using it.")

    for x in ranked:
        x.pop("_text", None)
    (out_dir / "ranked.json").write_text(json.dumps({"sources": summary, "ranked": ranked, "letters": letters},
                                                    indent=2), encoding="utf-8")
    print(f"saved to {out_dir / 'ranked.json'}")


if __name__ == "__main__":
    main()