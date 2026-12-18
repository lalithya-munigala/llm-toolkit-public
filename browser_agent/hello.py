import asyncio
import os
import sys
from pathlib import Path

os.environ["ANONYMIZED_TELEMETRY"] = "false"

from dotenv import load_dotenv

load_dotenv()

from browser_use import Agent, Browser, ChatGoogle  # noqa: E402

MODEL = "gemini-3.5-flash-lite"
TASK = ("Open https://en.wikipedia.org/wiki/Python_(programming_language) and tell me in which year "
        "Python was first released. Reply with just the year.")


def safe(fn, default="not available"):
    try:
        return fn()
    except Exception as e:
        return f"{default} ({type(e).__name__})"


def main():
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        print("GOOGLE_API_KEY is missing from .env")
        return
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL
    workspace = Path("runs") / "hello"
    workspace.mkdir(parents=True, exist_ok=True)

    agent = Agent(
        task=TASK,
        llm=ChatGoogle(model=model, api_key=key),  # our own model, not the Browser Use gateway
        browser=Browser("chromium"),               # a local browser; the 1.x default is a paid cloud browser
        use_vision=False,                          # no screenshots are sent to the model
        workspace=str(workspace.resolve()),        # where the agent saves page text and screenshots
    )
    result = asyncio.run(agent.run(max_steps=8))

    print("\nstatus:", safe(lambda: result.status))
    print("final result:", safe(result.final_result))
    print("error:", safe(lambda: result.error))
    print("steps:", safe(result.number_of_steps))
    print("seconds:", safe(lambda: round(result.total_duration_seconds(), 1)))
    print("usage:", safe(lambda: result.usage))
    print("cost_usd:", safe(lambda: result.cost_usd))
    print("workspace files:", safe(lambda: sorted(p.name for p in workspace.iterdir())))


if __name__ == "__main__":
    main()