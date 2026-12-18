import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from llm_toolkit.tool_loop import fetch_url
from scout.crew_graph import TOKEN_BUDGET, build_crew_graph, run_crew
from scout.crew_llm import with_retry
from scout.extractor import extract_jd, extract_resume

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "crew_outputs"


def draw():
    drawing = build_crew_graph().get_graph()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "crew_graph.mmd").write_text(drawing.draw_mermaid(), encoding="utf-8")
    try:
        (out / "crew_graph.png").write_bytes(drawing.draw_mermaid_png())
        print("wrote docs/crew_graph.png and docs/crew_graph.mmd")
    except Exception as e:
        print(f"PNG failed ({type(e).__name__}). Paste docs/crew_graph.mmd into https://mermaid.live instead.")


def main():
    ap = argparse.ArgumentParser(description="Scout crew: Researcher, Writer and Editor, led by a supervisor")
    ap.add_argument("--resume", help="path to your resume PDF")
    ap.add_argument("--jd", help="path to a job description text file")
    ap.add_argument("--jd-url", help="URL of a job posting")
    ap.add_argument("--company", help="company name, if the posting does not name it")
    ap.add_argument("--seed-draft", help="start from this letter file instead of the Writer's first draft "
                                         "(a test of the revision loop)")
    ap.add_argument("--draw", action="store_true", help="write docs/crew_graph.png and exit")
    args = ap.parse_args()

    if args.draw:
        draw()
        return
    if not args.resume or not (args.jd or args.jd_url):
        ap.error("--resume and one of --jd / --jd-url are required")

    print("reading the resume and the job...")
    resume = with_retry(lambda: extract_resume(args.resume))
    if args.jd_url:
        try:
            jd_text = fetch_url(args.jd_url)
        except Exception as e:
            print(f"Could not fetch the page: {e}")
            return
    else:
        jd_text = Path(args.jd).read_text(encoding="utf-8")
    jd = with_retry(lambda: extract_jd(jd_text))

    company = args.company or jd.company
    if not company or company.lower().startswith("not specified"):
        print("The job description does not name the company. Run again with --company NAME.")
        return
    print(f"job: {jd.title} | company: {company}\n")

    seed = Path(args.seed_draft).read_text(encoding="utf-8") if args.seed_draft else ""
    result = run_crew(resume, jd, company, seed)

    letter = result["letter"]
    words = len(letter.split())
    verdict = result["verdict"]
    approved = bool(verdict and verdict.approved)

    print(f"\n{'=' * 60}\nCOVER LETTER ({words} words)\n{'=' * 60}")
    print(letter or "(no letter was written)")
    print(f"\nresult: {result['stop_reason']} | approved: {approved} | "
          f"revision rounds: {result['revision_rounds']} | supervisor hops: {result['hops']}")
    if not approved and verdict:
        print("\nNOT APPROVED. The Editor's open fixes:")
        for r in verdict.revisions:
            print(f"- sentence {r.line_number}: {r.issue} Fix: {r.suggestion}")

    u = result["usage"]
    print(f"\nmodel calls: {u.calls} | tokens: {u.total_tokens} of {TOKEN_BUDGET} "
          f"(in {u.input_tokens}, out {u.output_tokens})")
    print("(the 2 calls that read the resume and the job are not counted)")

    OUT_DIR.mkdir(exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9]+", "-", company).strip("-")
    out = OUT_DIR / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.txt"
    out.write_text(letter, encoding="utf-8")
    with open(OUT_DIR / "runs.jsonl", "a", encoding="utf-8") as f:  # one line per run: the spend log
        f.write(json.dumps({
            "time": datetime.now().isoformat(timespec="seconds"), "company": company, "job": jd.title,
            "stop_reason": result["stop_reason"], "approved": approved,
            "revision_rounds": result["revision_rounds"], "model_calls": u.calls,
            "total_tokens": u.total_tokens, "words": words,
        }) + "\n")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()