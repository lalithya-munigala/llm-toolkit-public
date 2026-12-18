import argparse
import re
import time
from datetime import datetime, timezone

import httpx

from scout.postings import JobPosting, dedupe, is_early_career

HEADERS = {"User-Agent": "scout-job-finder/0.1 (student project)"}
TIMEOUT = 20
PAUSE = 0.3  # seconds between requests, to stay polite


def _get_json(url, params=None):
    """GET a URL and return parsed JSON, or None when it is a 404, not JSON, or empty."""
    r = httpx.get(url, params=params, headers=HEADERS, timeout=TIMEOUT, follow_redirects=True)
    time.sleep(PAUSE)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    if "json" not in r.headers.get("content-type", ""):
        return None  # Lever sometimes answers with HTML
    try:
        return r.json()
    except ValueError:
        return None


def greenhouse_listings(slug, company):
    data = _get_json(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs")
    if not isinstance(data, dict) or "jobs" not in data:
        return None
    return [
        JobPosting(
            company=company, title=j.get("title", ""), url=j.get("absolute_url", ""),
            location=(j.get("location") or {}).get("name", ""), posted_at=j.get("updated_at"),
            source="greenhouse", job_id=str(j.get("id", "")),
        )
        for j in data["jobs"]
    ]


def lever_listings(slug, company):
    for base in ("https://api.lever.co", "https://api.eu.lever.co"):  # EU accounts live on the second host
        data = _get_json(f"{base}/v0/postings/{slug}", {"mode": "json"})
        if isinstance(data, list) and data:
            out = []
            for p in data:
                created = p.get("createdAt")
                posted = (datetime.fromtimestamp(created / 1000, tz=timezone.utc).date().isoformat()
                          if isinstance(created, (int, float)) else None)
                out.append(JobPosting(
                    company=company, title=p.get("text", ""), url=p.get("hostedUrl", ""),
                    location=(p.get("categories") or {}).get("location", "") or "",
                    posted_at=posted, source="lever", job_id=str(p.get("id", "")),
                    description=p.get("descriptionPlain", "") or "",
                ))
            return out
    return None


def ashby_listings(slug, company):
    data = _get_json(f"https://api.ashbyhq.com/posting-api/job-board/{slug}")
    if not isinstance(data, dict) or "jobs" not in data:
        return None
    return [
        JobPosting(
            company=company, title=j.get("title", ""), url=j.get("jobUrl", ""),
            location=j.get("location", "") or "", posted_at=j.get("publishedAt"),
            source="ashby", job_id=str(j.get("id", "")), description=j.get("descriptionPlain", "") or "",
        )
        for j in data["jobs"]
        if j.get("isListed", True)
    ]


ADAPTERS = [("greenhouse", greenhouse_listings), ("lever", lever_listings), ("ashby", ashby_listings)]


def guess_slugs(company):
    """'Acme Labs' -> ['acmelabs', 'acme-labs']"""
    low = company.lower().strip()
    return list(dict.fromkeys([re.sub(r"[^a-z0-9]+", "", low), re.sub(r"[^a-z0-9]+", "-", low).strip("-")]))


def find_postings(company, slug=None, early_only=True):
    """Ask every ATS API and keep the board with the most jobs (a stale board with one job
    must not win just because it answered first). If none answers, the company needs the browser."""
    t0 = time.perf_counter()
    tried, calls, boards = [], 0, []
    best = None  # (number of jobs, source, slug, postings)
    for s in ([slug] if slug else guess_slugs(company)):
        for name, adapter in ADAPTERS:
            calls += 1
            tried.append(f"{name}/{s}")
            try:
                found = adapter(s, company)
            except httpx.HTTPError as e:
                print(f"  ({name}/{s}: {type(e).__name__})")
                continue
            if found is None:
                continue
            boards.append({"source": name, "slug": s, "jobs": len(found)})
            if best is None or len(found) > best[0]:
                best = (len(found), name, s, found)
    if best is None:
        return {"company": company, "source": "browser", "slug": None, "total_jobs": 0, "postings": [],
                "seconds": time.perf_counter() - t0, "api_calls": calls, "llm_tokens": 0,
                "tried": tried, "boards": boards}
    _, name, s, found = best
    postings = dedupe(found)
    total = len(postings)
    if early_only:
        postings = [p for p in postings if is_early_career(p.title)]
    return {"company": company, "source": name, "slug": s, "total_jobs": total, "postings": postings,
            "seconds": time.perf_counter() - t0, "api_calls": calls, "llm_tokens": 0,
            "tried": tried, "boards": boards}


def main():
    ap = argparse.ArgumentParser(description="Find intern / new grad postings through public ATS APIs")
    ap.add_argument("companies", nargs="+", help="company names; write name=slug to give the ATS slug yourself")
    ap.add_argument("--all", action="store_true", help="show every posting, not only intern / new grad")
    ap.add_argument("--show", type=int, default=5, help="how many postings to print per company")
    args = ap.parse_args()

    for item in args.companies:
        name, _, slug = item.partition("=")
        r = find_postings(name, slug or None, early_only=not args.all)
        if r["source"] == "browser":
            print(f"\n{name}: no Greenhouse, Lever or Ashby board found (tried {', '.join(r['tried'])}). "
                  f"This company needs the browser path. [{r['seconds']:.1f} s, {r['api_calls']} API calls]")
            continue
        label = "postings" if args.all else "intern / new grad postings"
        print(f"\n{name}: {r['source']} (slug '{r['slug']}') | {r['total_jobs']} jobs in total | "
              f"{len(r['postings'])} {label} | {r['seconds']:.1f} s | {r['api_calls']} API calls | 0 LLM tokens")
        others = [b for b in r["boards"] if not (b["source"] == r["source"] and b["slug"] == r["slug"])]
        if others:
            print("   other boards that answered: "
                  + ", ".join(f"{b['source']}/{b['slug']} ({b['jobs']} jobs)" for b in others))
        for p in r["postings"][: args.show]:
            print(f"   - {p.title} | {p.location or 'no location'} | {p.url}")


if __name__ == "__main__":
    main()