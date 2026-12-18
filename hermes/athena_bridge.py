import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Athena's files import each other by plain name (from answer import ...),
# so its folder has to be on the import path, as when you run it as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "athena"))

from graph_agent import run_graph  # noqa: E402
from llm_toolkit import ask  # noqa: E402

# One worker thread: the graph and its SQLite checkpoint stay on one thread,
# and the free Gemini tier is not hit by several questions at once.
POOL = ThreadPoolExecutor(max_workers=1)


def standalone_question(text, history):
    """Turn a follow-up like 'give an example' into a question that stands alone."""
    if not history:
        return text
    convo = "\n".join(f"{role}: {content[:400]}" for role, content in history)
    prompt = f"Conversation so far:\n{convo}\n\nNew message: {text}"
    system = (
        "Rewrite the new message as one standalone question that makes sense "
        "without the conversation. Keep names, terms and numbers. If it is "
        "already standalone, return it unchanged. Output only the question."
    )
    response = ask(prompt, provider="gemini", system=system)
    return response.text.strip() or text


def answer_question(text, history):
    question = standalone_question(text, history)
    result = run_graph(question, thread_id=f"hermes-{time.time_ns()}")
    answer = (result.get("answer") or "").strip()
    return answer or "I could not produce an answer for that."