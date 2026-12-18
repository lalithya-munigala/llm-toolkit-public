import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from answer import SIMILARITY_THRESHOLD  # same "weak match" cutoff as the rest of Athena
from llm_toolkit import ask
from llm_toolkit.tool_loop import web_search

MODEL = "gemini-3.5-flash-lite"  # always pass this: ask() defaults to a different, rate-limited model
REFUSAL = "I don't see this covered in your notes."
LOG_DIR = Path(__file__).parent.parent / "trajectories"


# ---------- schemas: the shapes the model must answer in ----------

class Plan(BaseModel):
    steps: list[str] = Field(
        description="1 to 4 short steps, in order. Each says what to look up and which tool to use "
                    "(search_notes or web_search)."
    )
    rationale: str = Field(description="One sentence on why this plan answers the question.")


class ActionDecision(BaseModel):
    tool: Literal["search_notes", "web_search", "done"] = Field(
        description="The next tool to use. Use 'done' only when the notes already hold enough to write the final answer."
    )
    query: str = Field(description="The search query for the tool. An empty string if the tool is 'done'.")
    reasoning: str = Field(description="One sentence on why this is the next step.")


class ReflectDecision(BaseModel):
    decision: Literal["continue", "replan", "done"] = Field(
        description="'continue' = the plan is still right, do the next step. "
                    "'replan' = the plan is wrong or stuck, write a new one. "
                    "'done' = there is enough information to answer."
    )
    reasoning: str = Field(description="One sentence on why.")


class Trajectory(BaseModel):
    question: str
    plan: Plan | None = None
    notes: str = ""                                          # running summary of what has been learned
    observations: list[str] = Field(default_factory=list)    # only the last 1-2 raw tool results
    actions: list[str] = Field(default_factory=list)         # "tool: query" for every action taken
    best_distance: float | None = None                       # best course-notes match seen so far
    iteration: int = 0


# ---------- model calls, with a retry for the free tier's rate limit ----------

def _retry(fn):
    for attempt in range(1, 4):
        try:
            return fn()
        except Exception as e:
            rate_limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if rate_limited and attempt < 3:
                print(f"  (rate limit, waiting 30s, attempt {attempt}/3)")
                time.sleep(30)
                continue
            raise


def call_llm(prompt, system, response_model, operation):
    """One structured model call: the answer is validated against a Pydantic schema."""
    return _retry(lambda: ask(
        prompt=prompt, system=system, provider="gemini", model=MODEL,
        response_model=response_model, operation=operation,
    ).data)


def call_text(prompt, system):
    """One plain-text model call."""
    return _retry(lambda: ask(prompt, provider="gemini", model=MODEL, system=system).text)


# ---------- plan ----------

def plan(question: str, trajectory: Trajectory | None = None, allow_web: bool = True) -> Plan:
    if allow_web:
        tools = ("two tools: search_notes (the user's own Theory of Computation lecture slides) "
                 "and web_search (the live web)")
        extra = ("If it needs outside facts, include web searches, one search per separate thing "
                 "to look up.")
    else:
        tools = "one tool: search_notes (the user's own Theory of Computation lecture slides)"
        extra = "Only plan notes searches."
    system = (
        f"You are the planning step of a research agent. It has {tools}. "
        "Write a short ordered plan of 1 to 4 steps. "
        "If the question is only about the user's course material, plan only a notes search. " + extra
    )
    context = f"Question: {question}"
    if trajectory and trajectory.notes:
        context += (
            f"\n\nWhat has been learned so far:\n{trajectory.notes}"
            "\n\nThe earlier plan did not work out. Write a new one."
        )
    return call_llm(context, system, Plan, "plan")


# ---------- the tools ----------

def run_search_notes(query: str):
    """Returns (text, best_distance). Identical slides repeated across lectures are merged."""
    from retrieve import retrieve

    chunks = retrieve(query, k=5)
    if not chunks:
        return "No matching chunks in the notes.", None

    groups = {}
    for c in chunks:
        g = groups.setdefault(c["text"], {"where": [], "best": c["distance"]})
        g["where"].append(f"{c['source']} p.{c['page']}")
        g["best"] = min(g["best"], c["distance"])

    parts = []
    for text, g in groups.items():
        weak = " - WEAK MATCH" if g["best"] > SIMILARITY_THRESHOLD else ""
        parts.append(f"[NOTES: {'; '.join(g['where'])} | distance {g['best']:.2f}{weak}]\n{text}")
    return "\n\n".join(parts), min(g["best"] for g in groups.values())


def run_tool(action: ActionDecision):
    """Run the chosen tool. Errors come back as text, so the agent can see what failed."""
    query = action.query.strip()
    try:
        if action.tool == "search_notes":
            return run_search_notes(query)
        return web_search(query), None
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}", None


# ---------- act ----------

def act(the_plan: Plan, trajectory: Trajectory, allow_web: bool = True) -> ActionDecision:
    if allow_web:
        tools = ("search_notes (the user's own Theory of Computation lecture slides), "
                 "web_search (the live web) and done")
    else:
        tools = "search_notes (the user's own Theory of Computation lecture slides) and done"
    system = (
        f"You are the action step of a research agent. Tools: {tools}. "
        "Pick the single next action that follows the plan. Write a specific search query, "
        "not the whole question. Never repeat a query that was already used. Choose done only "
        "when the notes already contain enough to answer every part of the question."
    )
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(the_plan.steps, 1))
    taken = "\n".join(trajectory.actions) or "(none)"
    prompt = (
        f"Question: {trajectory.question}\n\nPlan:\n{steps}\n\n"
        f"Actions already taken:\n{taken}\n\nNotes so far:\n{trajectory.notes or '(none yet)'}"
    )
    decision = call_llm(prompt, system, ActionDecision, "act")

    # guards that don't depend on the model behaving
    if decision.tool == "web_search" and not allow_web:
        decision.tool = "search_notes"
    if decision.tool == "done" and not trajectory.notes.strip():
        decision = ActionDecision(
            tool="search_notes", query=trajectory.question,
            reasoning="Nothing has been learned yet, so search before finishing.",
        )
    elif decision.tool != "done" and not decision.query.strip():
        decision.query = trajectory.question
    if f"{decision.tool}: {decision.query}" in trajectory.actions:
        decision = ActionDecision(
            tool="done", query="", reasoning="That exact search was already done, so stopping.",
        )
    return decision


# ---------- observe ----------

SUMMARISE_SYSTEM = (
    "You keep the research notes for a question. You are given the current notes and a new tool "
    "result. Return the UPDATED notes: a short bullet list of facts that help answer the question, "
    "each ending with its source tag copied exactly from the result: [NOTES: file p.N] for course "
    "notes, or [WEB: full url] for a web page. Merge duplicates, drop anything irrelevant, keep at "
    "most 12 bullets and about 250 words. Use only facts stated in the result and never add facts "
    "from memory. Only when a course-notes result is marked WEAK MATCH, add one bullet saying the "
    "user's course notes do not cover that topic (name the topic). Otherwise never write bullets "
    "about what is missing."
)


def observe(action: ActionDecision, trajectory: Trajectory) -> Trajectory:
    raw, best = run_tool(action)
    if best is not None:
        trajectory.best_distance = best if trajectory.best_distance is None else min(trajectory.best_distance, best)
    trajectory.actions.append(f"{action.tool}: {action.query}")
    trajectory.observations = (
        trajectory.observations + [f"{action.tool}({action.query!r}) ->\n{raw[:2500]}"]
    )[-2:]  # keep only the last 2 raw results

    if raw.startswith("ERROR:"):
        # record the failure directly: no model call, so nothing gets invented
        trajectory.notes += f"\n- (tool failed for {action.tool} {action.query!r}: {raw[:150]})"
        return trajectory

    prompt = (
        f"Question: {trajectory.question}\n\n"
        f"Current notes:\n{trajectory.notes or '(none yet)'}\n\n"
        f"New result from {action.tool} for the query {action.query!r}:\n{raw[:6000]}"
    )
    trajectory.notes = call_text(prompt, SUMMARISE_SYSTEM)
    return trajectory


# ---------- reflect ----------

REFLECT_SYSTEM = (
    "You are the reflection step of a research agent. Judge its progress from the question, the plan, "
    "the actions taken and the notes so far. "
    "Answer 'done' if the notes already hold what is needed to answer every part of the question. "
    "Answer 'continue' if the plan is still sound and at least one planned lookup has not been done yet. "
    "Answer 'replan' only if the plan is not working, for example a search found nothing useful or "
    "the notes show the plan is looking in the wrong place. "
    "Never answer 'done' while part of the question is still missing from the notes."
)


def reflect(the_plan: Plan, trajectory: Trajectory, max_steps: int) -> ReflectDecision:
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(the_plan.steps, 1))
    taken = "\n".join(trajectory.actions) or "(none)"
    prompt = (
        f"Question: {trajectory.question}\n\nPlan:\n{steps}\n\n"
        f"Actions taken so far (iteration {trajectory.iteration} of at most {max_steps}):\n{taken}\n\n"
        f"Notes so far:\n{trajectory.notes}"
    )
    return call_llm(prompt, REFLECT_SYSTEM, ReflectDecision, "reflect")


# ---------- the final cited brief ----------

BRIEF_SYSTEM = (
    "You write the final answer of a research agent, using ONLY the research notes provided. "
    "Write a short cited brief of at most 150 words, in plain text with no headings. "
    "Keep each source tag exactly as written in the notes, right after the claim it supports: "
    "[NOTES: file p.N] marks the user's own course notes, [WEB: url] marks a web page. "
    "Make clear which claims come from the user's notes and which come from the web. "
    "If part of the question is not covered, say so plainly. If a tool failed, mention it. "
    "Never add facts that are not in the notes."
)


# ---------- the driver ----------

def research_agent(question, max_steps=8, use_reflect=True, allow_web=True, verbose=True):
    events = []

    def log(kind, **data):
        events.append({"event": kind, "time": datetime.now().isoformat(timespec="seconds"), **data})

    def say(message):
        if verbose:
            print(message)

    traj = Trajectory(question=question)
    traj.plan = plan(question, allow_web=allow_web)
    log("plan", steps=traj.plan.steps, rationale=traj.plan.rationale)
    say(f"QUESTION: {question}")
    for i, step in enumerate(traj.plan.steps, 1):
        say(f"  plan {i}. {step}")

    stop_reason = "step_budget"
    for step in range(1, max_steps + 1):
        traj.iteration = step
        action = act(traj.plan, traj, allow_web)
        log("act", step=step, tool=action.tool, query=action.query, reasoning=action.reasoning)
        say(f"[{step}] act: {action.tool}({action.query!r})")
        if action.tool == "done":
            stop_reason = "act_done"
            break

        traj = observe(action, traj)
        log("observe", step=step, notes=traj.notes)

        if use_reflect:
            verdict = reflect(traj.plan, traj, max_steps)
            if verdict.decision == "done" and not traj.notes.strip():
                verdict.decision = "continue"
            log("reflect", step=step, decision=verdict.decision, reasoning=verdict.reasoning)
            say(f"[{step}] reflect: {verdict.decision} ({verdict.reasoning})")
            if verdict.decision == "done":
                stop_reason = "reflect_done"
                break
            if verdict.decision == "replan":
                traj.plan = plan(question, traj, allow_web)
                log("replan", steps=traj.plan.steps, rationale=traj.plan.rationale)
                say(f"[{step}] new plan: {traj.plan.steps}")

    notes_strong = traj.best_distance is not None and traj.best_distance <= SIMILARITY_THRESHOLD
    used_web = any(a.startswith("web_search") for a in traj.actions)

    if not allow_web and not notes_strong:
        # same rule as Week 3: with the web off, a weak notes match means refuse
        answer, source, refused = REFUSAL, "none", True
    elif not traj.notes.strip():
        answer = "The research tools returned nothing usable, so I can't answer this."
        source, refused = "none", True
    else:
        answer = call_text(f"Question: {question}\n\nResearch notes:\n{traj.notes}", BRIEF_SYSTEM)
        source, refused = ("web" if used_web else "notes"), False

    if stop_reason == "step_budget":
        say(f"(step budget of {max_steps} reached; answering from what was found)")

    log("final", answer=answer, source=source, iterations=traj.iteration,
        stop_reason=stop_reason, tool_calls=len(traj.actions))
    LOG_DIR.mkdir(exist_ok=True)
    log_file = LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
    with open(log_file, "w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    return {
        "answer": answer, "source": source, "refused": refused,
        "iterations": traj.iteration, "stop_reason": stop_reason,
        "tool_calls": len(traj.actions), "notes": traj.notes, "log_file": str(log_file),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--no-reflect", action="store_true", help="switch the reflect step off")
    ap.add_argument("--no-web", action="store_true", help="notes only, refuse on a weak match")
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args()

    question = " ".join(args.question) or "Compare the ReAct paper's main claim with the Reflexion paper's."
    result = research_agent(
        question, max_steps=args.max_steps, use_reflect=not args.no_reflect, allow_web=not args.no_web
    )

    print(f"\n{'=' * 60}\nANSWER (source: {result['source']})\n{'=' * 60}")
    print(result["answer"])
    print(f"\niterations: {result['iterations']} | stopped by: {result['stop_reason']} "
          f"| tool calls: {result['tool_calls']}")
    print(f"log: {result['log_file']}")


if __name__ == "__main__":
    main()