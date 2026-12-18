import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

from llm_toolkit.tool_loop import fetch_url
from scout.analyzer import _format_resume_context
from scout.crew_graph import build_crew_graph
from scout.crew_llm import Usage, with_retry
from scout.editor import code_checks, copy_checks, date_checks
from scout.extractor import extract_jd, extract_resume
from scout.writer import brief_text

ROOT = Path(__file__).parent.parent
RESUME = ROOT / "test_data" / "Lalithya.resumee.pdf"

# kind "real": a real company and posting.
# kind "made-up": an invented company, to test the "nothing found, so no company claims" path.
CASES = [
    {"name": "Accenture AI/ML Engineer", "kind": "real", "company": "Accenture",
     "jd": "https://www.accenture.com/in-en/careers/jobdetails?id=ATCI-5682575-S2059547_en"},
    {"name": "ML Research Intern (good fit)", "kind": "made-up", "company": "Qwertyflux Analytics",
     "jd": "test_data/jd_good_fit.txt"},
    {"name": "Senior Backend Engineer (mixed fit)", "kind": "made-up", "company": "Zorbex Dynamics",
     "jd": "test_data/jd.txt"},
    {"name": "Senior DevOps Engineer (bad fit)", "kind": "made-up", "company": "Plinthwood Labs",
     "jd": "test_data/jd_bad_fit.txt"},
]
ANNOUNCE = re.compile(
    r"\b(launched|announced|acquired|acquisition|partnered|partnership|invested|released)\b", re.IGNORECASE)


def load_jd(case):
    spec = case["jd"]
    text = fetch_url(spec) if spec.startswith("http") else (ROOT / spec).read_text(encoding="utf-8")
    return with_retry(lambda: extract_jd(text))


def run_case(case, resume):
    jd = load_jd(case)
    usage = Usage()
    state = build_crew_graph().invoke(
        {"resume": resume, "jd": jd, "company": case["company"], "brief": None, "draft": "",
         "verdict": None, "revision_round": 0, "hops": 0, "usage": usage, "events": []},
        {"recursion_limit": 60},
    )
    letter = state.get("draft", "")
    brief = state.get("brief")
    brief_str = brief_text(brief) if brief else ""
    has_facts = bool(brief and (brief.recent_news or brief.hiring_signals or brief.mission))
    resume_text = _format_resume_context(resume)

    missing = [s for s in jd.required_skills if s.lower() not in resume_text.lower()]
    claimed = [s for s in missing if len(s) > 2 and re.search(rf"\b{re.escape(s.lower())}\b", letter.lower())]

    checks = {
        "education sentence": "expected to graduate" in letter.lower(),
        "code rules clean": not code_checks(letter),
        "dates only from sources": not date_checks(letter, resume_text, brief_str, case["company"]),
        "own words": (not copy_checks(letter, resume_text, "resume", 12)
                      and not copy_checks(letter, brief_str, "company brief", 10)),
        "no skills the resume lacks": not claimed,
    }
    if not has_facts:
        checks["no company claims without facts"] = not ANNOUNCE.search(letter)

    verdict = state.get("verdict")
    return {
        "case": case["name"], "kind": case["kind"], "company": case["company"],
        "approved": bool(verdict and verdict.approved), "stop_reason": state.get("stop_reason", "?"),
        "revision_rounds": state.get("revision_round", 0), "model_calls": usage.calls,
        "tokens": usage.total_tokens, "words": len(letter.split()),
        "company_facts_found": has_facts, "checks": checks,
        "skills_claimed_but_missing": claimed, "letter": letter,
    }


def main():
    ap = argparse.ArgumentParser(description="Run the Scout crew on a small set of cases and check each letter")
    ap.add_argument("--pause", type=float, default=10.0, help="seconds to wait between cases")
    ap.add_argument("--only", type=int, help="run only case number N (1-based)")
    args = ap.parse_args()

    resume = with_retry(lambda: extract_resume(str(RESUME)))
    cases = CASES if not args.only else [CASES[args.only - 1]]
    rows = []

    for n, case in enumerate(cases, 1):
        print(f"\n=== case {n}/{len(cases)}: {case['name']} ({case['kind']} company: {case['company']}) ===")
        try:
            row = run_case(case, resume)
            print(f"\n{row['letter']}\n")
            print("checks: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in row["checks"].items()))
        except Exception as e:  # one failed case must not stop the others
            print(f"ERROR: {type(e).__name__}: {e}")
            row = {"case": case["name"], "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        time.sleep(args.pause)

    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    total_pass = total_checks = 0
    for r in rows:
        if "error" in r:
            print(f"{r['case']}: ERROR")
            continue
        passed, total = sum(r["checks"].values()), len(r["checks"])
        total_pass += passed
        total_checks += total
        print(f"{r['case']:<38} checks {passed}/{total} | approved {r['approved']} | "
              f"rounds {r['revision_rounds']} | calls {r['model_calls']} | tokens {r['tokens']}")
        for name, ok in r["checks"].items():
            if not ok:
                print(f"    FAILED: {name}")
        if r["skills_claimed_but_missing"]:
            print(f"    skills named that the resume lacks: {r['skills_claimed_but_missing']}")
    print(f"\nOVERALL: {total_pass}/{total_checks} checks passed")

    out = ROOT / "evals" / "crew_results.json"
    out.write_text(json.dumps({"when": datetime.now().isoformat(timespec="seconds"), "rows": rows},
                              indent=2), encoding="utf-8")
    print(f"saved to {out.name}")


if __name__ == "__main__":
    main()