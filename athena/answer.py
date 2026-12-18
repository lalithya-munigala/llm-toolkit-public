import sys
from pathlib import Path

# Add project root to path so we can import llm_toolkit
sys.path.insert(0, str(Path(__file__).parent.parent))

from llm_toolkit import ask
from llm_toolkit.tool_loop import agent_loop, web_search_tool, calculator_tool
from retrieve import retrieve

SIMILARITY_THRESHOLD = 0.5  # distance above this means the notes don't cover the question

NOTES_SYSTEM = (
    "You are a study assistant. Answer the user's question using ONLY the "
    "provided note excerpts below. Every claim must be backed by the excerpts. "
    "Cite the source like this: [filename, page X]. "
    "If the excerpts don't actually answer the question, say so honestly instead of guessing."
)

WEB_SYSTEM = (
    "You are a study assistant. The user's own notes did not cover this question, "
    "so use the web_search tool to find the answer, and the calculator tool for any arithmetic. "
    "Base every claim on search results you actually received, and name the source with its URL. "
    "If a tool fails or returns nothing useful, say so plainly. Never present facts from memory "
    "as if they were search results. If sources disagree, mention that. "
    "Write plain text only, with no LaTeX or dollar-sign maths. "
    "Keep the answer under 150 words, with no headings. "
    "End with a 'Sources:' list that gives each citation number and its full URL."
)


def _result(answer, chunks, source, refused=False, trace=None, steps=0):
    return {
        "answer": answer,
        "chunks": chunks,
        "source": source,      # "notes", "web" or "none"
        "refused": refused,
        "trace": trace or [],  # tool calls made by the agent loop
        "steps": steps,
    }


def answer_question(query: str, k: int = 5, allow_web: bool = True) -> dict:
    """Answer from notes when they match well; otherwise fall back to the web agent, or refuse."""
    chunks = retrieve(query, k=k)
    weak_match = not chunks or chunks[0]["distance"] > SIMILARITY_THRESHOLD

    if weak_match:
        if not allow_web:
            return _result("I don't see this covered in your notes.", chunks, "none", refused=True)

        try:
            agent = agent_loop(
                query,
                tools=[web_search_tool, calculator_tool],
                system=WEB_SYSTEM,
                max_steps=6,
            )
        except Exception as e:  # e.g. a Gemini rate limit: show a message instead of crashing the page
            return _result(f"Web fallback failed: {type(e).__name__}: {e}", chunks, "none", refused=True)

        return _result(agent.text, chunks, "web", trace=agent.trace, steps=agent.steps)

    # good match: answer only from the retrieved chunks
    context = "\n\n---\n\n".join(
        f"[{c['source']}, page {c['page']}]\n{c['text']}" for c in chunks
    )
    prompt = f"Note excerpts:\n\n{context}\n\nQuestion: {query}"
    response = ask(prompt, provider="gemini", model="gemini-3.5-flash-lite", system=NOTES_SYSTEM)
    return _result(response.text, chunks, "notes")


if __name__ == "__main__":
    query = input("Ask a question about your notes: ")
    result = answer_question(query)

    print(f"\n{'=' * 60}\nANSWER (source: {result['source']})\n{'=' * 60}")
    print(result["answer"])

    if result["trace"]:
        print(f"\nTool calls ({result['steps']} steps):")
        for t in result["trace"]:
            print(f"  step {t['step']}: {t['tool']}({t['args']})")

    print(f"\n{'=' * 60}\nCLOSEST CHUNKS IN YOUR NOTES\n{'=' * 60}")
    for c in result["chunks"][:3]:
        print(f"- [{c['source']}, page {c['page']}] (distance: {c['distance']:.4f})")