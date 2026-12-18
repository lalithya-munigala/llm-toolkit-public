import argparse
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from answer import SIMILARITY_THRESHOLD
from graph_state import AthenaState
from research_agent import (
    BRIEF_SYSTEM,
    REFUSAL,
    ActionDecision,
    Plan,
    Trajectory,
    act,
    call_text,
    observe,
    plan,
    reflect,
)

ROOT = Path(__file__).parent.parent
DB_PATH = ROOT / "checkpoints.sqlite"
MAX_STEPS = 8


def to_trajectory(state):
    """Rebuild the Week 7 Trajectory object from the plain-data graph state."""
    return Trajectory(
        question=state["question"],
        plan=Plan(**state["plan"]) if state.get("plan") else None,
        notes=state.get("notes", ""),
        observations=state.get("observations", []),
        actions=state.get("actions", []),
        best_distance=state.get("best_distance"),
        iteration=state.get("iteration", 0),
    )


def event(kind, **data):
    return {"event": kind, "time": datetime.now().isoformat(timespec="seconds"), **data}


# ---------- nodes: each takes the state and returns only what it changes ----------

def plan_node(state):
    new_plan = plan(state["question"], to_trajectory(state), state.get("allow_web", True))
    print(f"plan: {new_plan.steps}")
    return {
        "plan": new_plan.model_dump(),
        "events": [event("plan", steps=new_plan.steps, rationale=new_plan.rationale)],
    }


def act_node(state):
    traj = to_trajectory(state)
    step = state.get("iteration", 0) + 1
    traj.iteration = step
    action = act(traj.plan, traj, state.get("allow_web", True))
    print(f"[{step}] act: {action.tool}({action.query!r})")
    return {
        "iteration": step,
        "next_action": action.model_dump(),
        "events": [event("act", step=step, tool=action.tool, query=action.query, reasoning=action.reasoning)],
    }


def observe_node(state):
    traj = observe(ActionDecision(**state["next_action"]), to_trajectory(state))
    return {
        "notes": traj.notes,
        "observations": traj.observations,
        "actions": traj.actions,
        "best_distance": traj.best_distance,
        "events": [event("observe", step=state["iteration"], notes=traj.notes)],
    }


def reflect_node(state):
    traj = to_trajectory(state)
    verdict = reflect(traj.plan, traj, state.get("max_steps", MAX_STEPS))
    decision = verdict.decision
    if decision == "done" and not traj.notes.strip():
        decision = "continue"
    print(f"[{state['iteration']}] reflect: {decision} ({verdict.reasoning})")
    return {
        "decision": decision,
        "events": [event("reflect", step=state["iteration"], decision=decision, reasoning=verdict.reasoning)],
    }


def draft_node(state):
    """Write the cited brief. The graph pauses after this, so a human can read it before it is final."""
    traj = to_trajectory(state)
    allow_web = state.get("allow_web", True)
    notes_strong = traj.best_distance is not None and traj.best_distance <= SIMILARITY_THRESHOLD
    used_web = any(a.startswith("web_search") for a in traj.actions)

    if not allow_web and not notes_strong:
        draft, source, refused = REFUSAL, "none", True  # same rule as Week 3 and Week 7
    elif not traj.notes.strip():
        draft, source, refused = "The research tools returned nothing usable, so I can't answer this.", "none", True
    else:
        draft = call_text(f"Question: {state['question']}\n\nResearch notes:\n{traj.notes}", BRIEF_SYSTEM)
        source, refused = ("web" if used_web else "notes"), False

    return {"draft": draft, "source": source, "refused": refused, "events": [event("draft", source=source)]}


def finalize_node(state):
    return {
        "answer": state["draft"],
        "events": [event("final", source=state["source"], iterations=state.get("iteration", 0))],
    }


# ---------- routing: these functions choose the next node ----------

def after_act(state) -> Literal["observe_node", "draft_node"]:
    return "draft_node" if state["next_action"]["tool"] == "done" else "observe_node"


def after_reflect(state) -> Literal["act_node", "plan_node", "draft_node"]:
    if state["decision"] == "done":
        return "draft_node"
    if state.get("iteration", 0) >= state.get("max_steps", MAX_STEPS):
        return "draft_node"  # step budget reached: answer from what was found
    if state["decision"] == "replan":
        return "plan_node"
    return "act_node"


def build_graph(checkpointer):
    g = StateGraph(AthenaState)
    g.add_node("plan_node", plan_node)
    g.add_node("act_node", act_node)
    g.add_node("observe_node", observe_node)
    g.add_node("reflect_node", reflect_node)
    g.add_node("draft_node", draft_node)
    g.add_node("finalize_node", finalize_node)

    g.add_edge(START, "plan_node")
    g.add_edge("plan_node", "act_node")
    g.add_conditional_edges("act_node", after_act, ["observe_node", "draft_node"])
    g.add_edge("observe_node", "reflect_node")
    g.add_conditional_edges("reflect_node", after_reflect, ["act_node", "plan_node", "draft_node"])
    g.add_edge("draft_node", "finalize_node")
    g.add_edge("finalize_node", END)
    # the graph stops just before finalize_node and waits for a human
    return g.compile(checkpointer=checkpointer, interrupt_before=["finalize_node"])


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _graph = build_graph(SqliteSaver(conn))
    return _graph


def make_config(thread_id):
    # the thread_id names a saved run; recursion_limit is high because each loop uses 3 graph steps
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}


def initial_state(question, allow_web=True, max_steps=MAX_STEPS):
    return {
        "question": question, "allow_web": allow_web, "max_steps": max_steps,
        "iteration": 0, "notes": "", "observations": [], "actions": [],
        "best_distance": None, "events": [],
    }


def finish(graph, config):
    """Resume from the pause so finalize_node runs. If the graph pauses again at the same
    point (this can happen after a state edit in some versions), resume once more."""
    graph.invoke(None, config)
    if "finalize_node" in graph.get_state(config).next:
        graph.invoke(None, config)


def run_graph(question, allow_web=True, max_steps=MAX_STEPS, thread_id=None):
    """Run to the end with automatic approval. The eval uses this."""
    graph = get_graph()
    config = make_config(thread_id or f"eval-{time.time_ns()}")
    graph.invoke(initial_state(question, allow_web, max_steps), config)
    finish(graph, config)  # approve the draft
    v = graph.get_state(config).values
    return {
        "answer": v.get("answer", ""), "source": v.get("source", "none"),
        "refused": v.get("refused", False), "iterations": v.get("iteration", 0),
        "tool_calls": len(v.get("actions", [])),
    }


def approve_and_finish(graph, config, auto):
    state = graph.get_state(config)
    if "finalize_node" not in state.next:
        answer = state.values.get("answer")
        print(f"\nFINAL ANSWER (already finished):\n{answer}" if answer else "Nothing is waiting for approval.")
        return

    v = state.values
    print(f"\n{'=' * 60}\nDRAFT (source: {v.get('source')}, iterations: {v.get('iteration')})\n{'=' * 60}")
    print(v.get("draft", ""))

    if not auto:
        choice = input("\nEnter = approve, e = edit the draft, q = stop here: ").strip().lower()
        if choice == "q":
            print("Paused. Continue later with: --resume --thread <name>")
            return
        if choice == "e":
            edited = input("Type the new draft on one line: ").strip()
            if edited:
                graph.update_state(config, {"draft": edited}, as_node="draft_node")

    finish(graph, config)
    print(f"\n{'=' * 60}\nFINAL ANSWER\n{'=' * 60}\n{graph.get_state(config).values.get('answer')}")


def draw():
    drawing = get_graph().get_graph()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "graph.mmd").write_text(drawing.draw_mermaid(), encoding="utf-8")
    try:
        (out / "graph.png").write_bytes(drawing.draw_mermaid_png())
        print("wrote docs/graph.png and docs/graph.mmd")
    except Exception as e:
        print(f"PNG failed ({type(e).__name__}). Paste docs/graph.mmd into https://mermaid.live instead.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--thread", help="name for this run; reuse it with --resume")
    ap.add_argument("--resume", action="store_true", help="continue a saved run from its last checkpoint")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--auto", action="store_true", help="approve the draft without asking")
    ap.add_argument("--draw", action="store_true", help="write docs/graph.mmd and docs/graph.png")
    args = ap.parse_args()

    if args.draw:
        draw()
        return

    graph = get_graph()

    if args.resume:
        if not args.thread:
            print("--resume needs --thread <name>")
            return
        config = make_config(args.thread)
        state = graph.get_state(config)
        if not state.values:
            print(f"No saved run called '{args.thread}'.")
            return
        print(f"Resuming '{args.thread}' (next: {state.next or 'finished'})")
        if state.next and "finalize_node" not in state.next:
            graph.invoke(None, config)  # carry on from the last saved step
        approve_and_finish(graph, config, args.auto)
        return

    question = " ".join(args.question) or "Compare the ReAct paper's main claim with the Reflexion paper's."
    thread = args.thread or f"run-{datetime.now():%Y%m%d-%H%M%S}"
    config = make_config(thread)
    if graph.get_state(config).values:
        print(f"Thread '{thread}' already exists. Use --resume --thread {thread}, or pick a new name.")
        return

    print(f"thread: {thread}\nquestion: {question}")
    graph.invoke(initial_state(question, not args.no_web), config)
    approve_and_finish(graph, config, args.auto)


if __name__ == "__main__":
    main()