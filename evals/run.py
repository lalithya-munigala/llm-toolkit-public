import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "athena"))  # so we can import answer.py, lc_athena.py, research_agent.py

CASES_FILE = HERE / "athena_v1.jsonl"
REFUSAL_TEXT = "i don't see this covered in your notes"


def run_handrolled(question, allow_web):
    """Week 4 Athena: my own retrieve + agent_loop."""
    from answer import answer_question

    r = answer_question(question, allow_web=allow_web)
    return {"answer": r["answer"], "source": r["source"], "tool_calls": len(r["trace"])}


def run_langchain(question, allow_web):
    """Week 5 Athena: the LCEL chain + LangChain agent."""
    from lc_athena import athena_with_memory

    session = f"eval-{time.time_ns()}"  # fresh memory for every question
    r = athena_with_memory.invoke(
        {"question": question, "allow_web": allow_web},
        config={"configurable": {"session_id": session}},
    )
    return {"answer": r["answer"], "source": r["source"], "tool_calls": r["tool_calls"]}


def run_research(question, allow_web, use_reflect=True):
    """Week 7 Athena: plan -> act -> observe -> reflect agent."""
    from research_agent import research_agent

    r = research_agent(question, allow_web=allow_web, use_reflect=use_reflect, verbose=False)
    return {
        "answer": r["answer"], "source": r["source"],
        "tool_calls": r["tool_calls"], "iterations": r["iterations"],
    }


def run_graph_version(question, allow_web):
    """Week 8 Athena: the LangGraph version, with the approval step answered automatically."""
    from graph_agent import run_graph

    r = run_graph(question, allow_web=allow_web)
    return {
        "answer": r["answer"], "source": r["source"],
        "tool_calls": r["tool_calls"], "iterations": r["iterations"],
    }


VERSIONS = {
    "handrolled": run_handrolled,
    "langchain": run_langchain,
    "research": run_research,
    "research-noreflect": lambda q, w: run_research(q, w, use_reflect=False),
    "graph": run_graph_version,
}


def check(case, out):
    """Return a list of (check_name, passed). Same checks for every version."""
    low = (out["answer"] or "").lower()
    cat = case["category"]
    checks = []
    if cat == "notes":
        checks.append(("answered from notes", out["source"] == "notes"))
        checks.append(("has expected text", case["expected_substring"].lower() in low))
        checks.append(("cites a right PDF", any(s.lower() in low for s in case["expected_sources"])))
    elif cat == "refuse":
        checks.append(("refused", out["source"] == "none" and REFUSAL_TEXT in low))
    elif cat == "web":
        checks.append(("used the web", out["source"] == "web"))
        checks.append(("lists a URL", "http" in low))
    elif cat == "tool":
        checks.append(("has expected number", case["expected_substring"].lower() in low))
    elif cat == "multi":
        checks.append(("used the web", out["source"] == "web"))
        checks.append(("lists a URL", "http" in low))
        checks.append(("covers every part", all(t.lower() in low for t in case["expected_terms"])))
        checks.append(("searched more than once", out["tool_calls"] >= 2))
        if case.get("expected_sources"):
            checks.append(("cites a right PDF", any(s.lower() in low for s in case["expected_sources"])))
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=list(VERSIONS), required=True)
    ap.add_argument("--runs", type=int, default=1, help="repeat the whole set N times")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds to wait between questions")
    ap.add_argument("--category", help="run only the cases in this category, e.g. multi")
    args = ap.parse_args()

    run_fn = VERSIONS[args.version]
    cases = [json.loads(l) for l in open(CASES_FILE, encoding="utf-8") if l.strip()]
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if not cases:
        print("No cases match that category.")
        return
    rows = []

    for run in range(1, args.runs + 1):
        for case in cases:
            try:
                out = run_fn(case["question"], case["allow_web"])
            except Exception as e:  # a crash or rate limit counts as a failed case
                out = {"answer": f"ERROR: {type(e).__name__}: {e}", "source": "error", "tool_calls": 0}

            checks = check(case, out)
            passed = all(ok for _, ok in checks)
            rows.append({
                "run": run, "id": case["id"], "category": case["category"],
                "passed": passed, "failed_checks": [n for n, ok in checks if not ok],
                **out,
            })

            extra = f", iterations={out['iterations']}" if "iterations" in out else ""
            print(f"[run {run}] {case['id']:<3} {case['category']:<7} {'PASS' if passed else 'FAIL'}"
                  f"  (source={out['source']}, tool calls={out['tool_calls']}{extra})")
            if not passed:
                print(f"     failed: {', '.join(n for n, ok in checks if not ok)}")
                print(f"     answer: {(out['answer'] or '')[:160]!r}")
            time.sleep(args.pause)

    print(f"\n=== {args.version}: {len(cases)} cases x {args.runs} run(s) ===")
    by_cat = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], [0, 0])
        c[0] += r["passed"]
        c[1] += 1
    for cat, (ok, total) in by_cat.items():
        print(f"{cat:<8} {ok}/{total}  ({100 * ok / total:.0f}%)")
    ok_all = sum(r["passed"] for r in rows)
    print(f"{'OVERALL':<8} {ok_all}/{len(rows)}  ({100 * ok_all / len(rows):.0f}%)")

    iters = [r["iterations"] for r in rows if "iterations" in r]
    if iters:
        print(f"iterations: average {sum(iters) / len(iters):.1f}, max {max(iters)}")

    suffix = f"_{args.category}" if args.category else ""
    out_file = HERE / f"results_{args.version}{suffix}.json"
    out_file.write_text(
        json.dumps({"version": args.version, "when": datetime.now().isoformat(), "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"saved to {out_file.name}")


if __name__ == "__main__":
    main()