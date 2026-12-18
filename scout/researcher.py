import argparse
import json
import re
from datetime import date

from pydantic import BaseModel, Field

from llm_toolkit.tool_loop import web_search
from scout.crew_llm import Usage, structured_call
from scout.crew_schemas import CompanyBrief

MAX_SEARCHES = 3  # hard cap: 3 searches per company


class SearchPlan(BaseModel):
    queries: list[str] = Field(
        description="3 web search queries about the part of the company that does the work of the job title. "
                    "Every query must contain the company name."
    )


QUERY_SYSTEM = (
    "You write web search queries for a researcher who is helping someone write a cover letter for a "
    "specific job. Given a company and a job title, write 3 queries about the part of the company that does "
    "that kind of work: 1) the products or platforms that team builds, 2) recent projects, launches or "
    "announcements in that area, 3) the technologies or methods the team uses. "
    "Do NOT write queries about the company's earnings, revenue, share price, leadership or unrelated "
    "business units. Every query must contain the company name. "
    "Do not put a year in a query unless it is the current year from today's date, because older years "
    "return old news."
)

EXTRACT_SYSTEM = (
    "You extract facts about a company from web search results, for use in a cover letter for a specific job. "
    "Use ONLY facts stated in the results. Never use what you already know about the company. "
    "If the results do not contain something, leave that field empty. "
    "Prefer facts about the area of the job title: the products, platforms, projects and technologies of the "
    "team that does that work. Skip earnings and financial results, share price, executive appointments, and "
    "news about business units unrelated to the job title. "
    "Write every news or hiring fact as one full sentence that says who built, launched or uses what; "
    "skip anything shorter than a sentence. "
    "hiring_signals must be things the company's teams build or use, as stated by a result. "
    "Do not copy wording from job postings (role descriptions, 'must have skills', requirements), "
    "because the cover letter already has the job description. "
    "Prefer the company's own website, its newsroom and news outlets. Ignore job-listing and "
    "company-directory pages. Prefer news from the last year; do not state a date you cannot see in a result. "
    "In sources, list only URLs that appear in the results and that you actually used."
)


def today():
    return f"{date.today():%B %d, %Y}"


def run_searches(queries):
    """Run the searches in code. Returns (result blocks, set of URLs seen, list of errors)."""
    blocks, seen, errors = [], set(), []
    for q in queries[:MAX_SEARCHES]:
        try:
            text = web_search(q, 5)
        except Exception as e:  # one failed search should not stop the others
            errors.append(f"{q!r}: {type(e).__name__}: {e}")
            continue
        blocks.append(f"SEARCH: {q}\n{text}")
        seen.update(re.findall(r"^(https?://\S+)$", text, flags=re.MULTILINE))
    return blocks, seen, errors


def research_company(company, role="", usage=None):
    """Returns (CompanyBrief, info). Facts come only from search results."""
    plan = structured_call(
        f"Today's date: {today()}\nCompany: {company}\nJob title: {role or '(not given)'}",
        QUERY_SYSTEM, SearchPlan, "research_queries", usage,
    )
    queries = [q if company.lower() in q.lower() else f"{company} {q}" for q in plan.queries if q.strip()]
    queries = queries[:MAX_SEARCHES] or [f"{company} {role} team projects"]

    blocks, seen, errors = run_searches(queries)
    if not blocks:
        # every search failed: return an empty brief, never an invented one
        brief = CompanyBrief(name=company, mission="")
        return brief, {"queries": queries, "urls_seen": 0, "dropped_sources": 0, "errors": errors}

    brief = structured_call(
        f"Today's date: {today()}\nCompany: {company}\nJob title: {role or '(not given)'}\n\n"
        "Search results:\n\n" + "\n\n".join(blocks),
        EXTRACT_SYSTEM, CompanyBrief, "research_brief", usage,
    )
    oldest = date.today().year - 1  # drop facts that state a year older than last year

    def fresh(fact):
        years = [int(y) for y in re.findall(r"\b(20\d\d)\b", fact)]
        return len(fact.split()) >= 6 and all(y >= oldest for y in years)

    brief.recent_news = [f for f in brief.recent_news if fresh(f)]
    brief.hiring_signals = [f for f in brief.hiring_signals if fresh(f)]
    kept = [u for u in brief.sources if u in seen]  # drop any URL the model made 
    dropped = len(brief.sources) - len(kept)
    brief = brief.model_copy(update={"name": company, "sources": kept})
    return brief, {"queries": queries, "urls_seen": len(seen), "dropped_sources": dropped, "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("company")
    ap.add_argument("role", nargs="?", default="")
    args = ap.parse_args()

    usage = Usage()
    brief, info = research_company(args.company, args.role, usage)

    print("queries:")
    for q in info["queries"]:
        print("  -", q)
    print(json.dumps(brief.model_dump(), indent=2))
    print(f"urls seen: {info['urls_seen']} | sources dropped (not in results): {info['dropped_sources']}")
    if info["errors"]:
        print("search errors:", info["errors"])
    print(f"model calls: {usage.calls} | tokens: {usage.total_tokens} "
          f"(in {usage.input_tokens}, out {usage.output_tokens})")


if __name__ == "__main__":
    main()