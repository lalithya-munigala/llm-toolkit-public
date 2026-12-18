from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.tools import tool
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

from answer import NOTES_SYSTEM, SIMILARITY_THRESHOLD, WEB_SYSTEM  # same prompts and threshold as Week 4
from llm_toolkit.tool_loop import calculate, web_search as _web_search
from retrieve import retrieve

REFUSAL = "I don't see this covered in your notes."
MAX_TURNS = 6  # keep the last 6 question/answer pairs

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# ---------- tools: LangChain wrappers around the Week 4 functions ----------
# I catch errors myself and return them as text, so the model can see what failed.
# (Same rule as Week 4. I'm not sure what this framework does by default with a
# crashing tool in this version, so I don't rely on it.)

@tool
def web_search(query: str, top_k: int = 5) -> str:
    """Search the web for current information or facts that are not in the user's notes."""
    try:
        return _web_search(query, top_k)
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '12 * (3 + 4)'. Use it for any maths instead of calculating yourself."""
    try:
        return calculate(expression)
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


# The framework's own tool loop, replacing agent_loop() from Week 4
web_agent = create_agent(
    model,
    tools=[web_search, calculator],
    system_prompt=WEB_SYSTEM,
    middleware=[ToolCallLimitMiddleware(run_limit=6)],  # cap on tool calls per run
)


def run_web_agent(question):
    """Run the agent. Returns (answer, number_of_tool_calls)."""
    try:
        result = web_agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            {"recursion_limit": 25},
        )
    except Exception as e:  # e.g. a rate limit: report it instead of crashing
        return f"Web fallback failed: {type(e).__name__}: {e}", 0

    messages = result["messages"]
    n_calls = sum(len(getattr(m, "tool_calls", None) or []) for m in messages)
    return str(messages[-1].text), n_calls


# ---------- prompts ----------

notes_prompt = ChatPromptTemplate.from_messages([
    ("system", NOTES_SYSTEM),
    MessagesPlaceholder("chat_history"),
    ("human", "Note excerpts:\n\n{context}\n\nQuestion: {question}"),
])

condense_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question as a standalone question, using the chat history "
     "to resolve words like 'it' or 'that'. If it is already standalone, return it unchanged. "
     "Return only the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
condense_chain = condense_prompt | model | StrOutputParser()


def standalone_question(x):
    if not x["chat_history"]:       # first turn: nothing to resolve, skip the extra model call
        return x["question"]
    return condense_chain.invoke(x)


def format_chunks(chunks):
    return "\n\n---\n\n".join(
        f"[{c['source']}, page {c['page']}]\n{c['text']}" for c in chunks
    )


def route(x):
    """Good match: answer from the notes. Weak match: web agent, or refuse if the web is off."""
    chunks = x["chunks"]
    searched = x["standalone"]
    weak = not chunks or chunks[0]["distance"] > SIMILARITY_THRESHOLD

    def pack(answer, refused, source, n_calls=0):
        return {
            "answer": answer, "chunks": chunks, "refused": refused,
            "standalone": searched, "source": source, "tool_calls": n_calls,
        }

    if weak and not x.get("allow_web", True):
        return RunnableLambda(lambda _: pack(REFUSAL, True, "none"))

    if weak:
        def web_branch(_):
            answer, n_calls = run_web_agent(searched)
            return pack(answer, False, "web", n_calls)
        return RunnableLambda(web_branch)

    return (
        notes_prompt
        | model
        | StrOutputParser()
        | RunnableLambda(lambda text: pack(text, False, "notes"))
    )


# trim history -> rewrite question -> retrieve -> build context -> pick a branch
athena_core = (
    RunnablePassthrough.assign(
        chat_history=RunnableLambda(lambda x: x["chat_history"][-2 * MAX_TURNS:])
    )
    | RunnablePassthrough.assign(standalone=RunnableLambda(standalone_question))
    | RunnablePassthrough.assign(chunks=RunnableLambda(lambda x: retrieve(x["standalone"])))
    | RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_chunks(x["chunks"])))
    | RunnableLambda(route)
)

# Memory: one history object per session id, kept in RAM
_store = {}


def get_session_history(session_id: str):
    if session_id not in _store:
        _store[session_id] = InMemoryChatMessageHistory()
    return _store[session_id]


athena_with_memory = RunnableWithMessageHistory(
    athena_core,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
    output_messages_key="answer",
)


if __name__ == "__main__":
    print("Chat with your notes. Press Enter on an empty line to quit.")
    config = {"configurable": {"session_id": "demo"}}

    while True:
        question = input("\nYou: ").strip()
        if not question:
            break

        result = athena_with_memory.invoke({"question": question, "allow_web": True}, config=config)

        print(f"\n(searched for: {result['standalone']})")
        print(f"Athena [{result['source']}, tool calls: {result['tool_calls']}]: {result['answer']}")
        for c in result["chunks"][:3]:
            print(f"  - [{c['source']}, page {c['page']}] (distance: {c['distance']:.4f})")