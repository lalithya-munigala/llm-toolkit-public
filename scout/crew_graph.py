import operator
from datetime import datetime
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from scout.crew_llm import Usage
from scout.crew_schemas import CompanyBrief, EditorVerdict
from scout.editor import edit_letter
from scout.researcher import research_company
from scout.schemas import JobDescription, Resume
from scout.writer import write_letter

MAX_REVISIONS = 2        # the Writer may be sent back at most twice
TOKEN_BUDGET = 50_000    # stop when the crew has used this many tokens
MAX_HOPS = 12            # safety: the supervisor may route at most this many times


class CrewState(TypedDict, total=False):
    resume: Resume
    jd: JobDescription
    company: str
    brief: CompanyBrief | None
    draft: str
    verdict: EditorVerdict | None
    revision_round: int
    hops: int
    route_to: str
    stop_reason: str
    usage: Usage
    events: Annotated[list, operator.add]  # nodes ADD to this list; every other key is replaced


def event(kind, **data):
    return {"event": kind, "time": datetime.now().isoformat(timespec="seconds"), **data}


# ---------- the supervisor: plain code, no model call ----------

def supervisor(state):
    usage = state["usage"]
    hops = state.get("hops", 0) + 1
    verdict = state.get("verdict")
    why = ""

    if hops > MAX_HOPS:
        nxt, why = "done", "hop limit reached"
    elif usage.total_tokens >= TOKEN_BUDGET:
        nxt, why = "done", "token budget reached"
    elif state.get("brief") is None:
        nxt = "researcher"
    elif not state.get("draft"):
        nxt = "writer"
    elif verdict is None:
        nxt = "editor"
    elif verdict.approved:
        nxt, why = "done", "approved"
    elif state.get("revision_round", 0) < MAX_REVISIONS:
        nxt = "writer"
    else:
        nxt, why = "done", "revision limit reached"

    print(f"supervisor -> {nxt}" + (f" ({why})" if why else ""))
    update = {"route_to": nxt, "hops": hops, "events": [event("supervisor", route=nxt, why=why)]}
    if nxt == "done":
        update["stop_reason"] = why
    return update


def route(state):
    return state["route_to"]


# ---------- the workers: each does one job and returns to the supervisor ----------

def researcher_node(state):
    brief, info = research_company(state["company"], state["jd"].title, state["usage"])
    print(f"researcher: {len(brief.recent_news)} news, {len(brief.hiring_signals)} team facts, "
          f"{len(brief.sources)} sources")
    return {"brief": brief, "events": [event(
        "researcher", queries=info["queries"], sources=len(brief.sources), dropped=info["dropped_sources"])]}


def writer_node(state):
    verdict = state.get("verdict")
    revising = bool(state.get("draft")) and verdict is not None and not verdict.approved
    round_no = state.get("revision_round", 0) + (1 if revising else 0)
    print("writer: " + (f"revision round {round_no}" if revising else "first draft"))
    letter = write_letter(
        state["resume"], state["jd"], state["brief"], state["usage"],
        previous=state["draft"] if revising else None,
        revisions=verdict.revisions if revising else None,
    )
    return {"draft": letter.letter, "verdict": None, "revision_round": round_no,
            "events": [event("writer", revision_round=round_no, words=len(letter.letter.split()))]}


def editor_node(state):
    verdict = edit_letter(state["draft"], state["resume"], state["jd"], state["brief"], state["usage"])
    print("editor: " + ("approved" if verdict.approved else f"{len(verdict.revisions)} fixes asked"))
    for r in verdict.revisions:
        print(f"    - sentence {r.line_number}: {r.issue}")
    return {"verdict": verdict, "events": [event(
        "editor", approved=verdict.approved, fixes=[r.issue for r in verdict.revisions])]}


def build_crew_graph():
    g = StateGraph(CrewState)
    g.add_node("supervisor", supervisor)
    g.add_node("researcher_node", researcher_node)
    g.add_node("writer_node", writer_node)
    g.add_node("editor_node", editor_node)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, {
        "researcher": "researcher_node",
        "writer": "writer_node",
        "editor": "editor_node",
        "done": END,
    })
    for worker in ("researcher_node", "writer_node", "editor_node"):
        g.add_edge(worker, "supervisor")
    return g.compile()


def run_crew(resume, jd, company, seed_draft=""):
    usage = Usage()
    state = build_crew_graph().invoke(
        {
            "resume": resume, "jd": jd, "company": company,
            "brief": None, "draft": seed_draft, "verdict": None,
            "revision_round": 0, "hops": 0, "usage": usage, "events": [],
        },
        {"recursion_limit": 60},
    )
    return {
        "letter": state.get("draft", ""),
        "stop_reason": state.get("stop_reason", "unknown"),
        "revision_rounds": state.get("revision_round", 0),
        "verdict": state.get("verdict"),
        "hops": state.get("hops", 0),
        "usage": usage,
        "events": state.get("events", []),
    }