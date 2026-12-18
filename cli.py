import argparse
from client import ask, ask_stream, cost_cents


def run_one(prompt: str, provider: str, stream: bool = False, system: str | None = None):
    print(f"\n--- {provider.upper()} ---")
    try:
        if stream:
            response_stream = ask_stream(prompt, provider=provider, system=system)
            for chunk in response_stream:
                print(chunk, end="", flush=True)
            print()
            print(f"[cost: {cost_cents(response_stream):.4f} cents]")
        else:
            response = ask(prompt, provider=provider, system=system)
            print(response.text)
            print(f"[cost: {cost_cents(response):.4f} cents]")
    except Exception as e:
        print(f"(skipped — {e})")


def main():
    parser = argparse.ArgumentParser(description="Ask an LLM a question.")
    parser.add_argument("prompt", help="The question to ask")
    parser.add_argument("--provider", default="gemini", help="claude, gemini, or openai")
    parser.add_argument("--all", action="store_true", help="Ask all providers")
    parser.add_argument("--stream", action="store_true", help="Stream response tokens in real-time")
    parser.add_argument("--system", default=None, help="Optional system prompt/instruction")
    args = parser.parse_args()

    if args.all:
        for provider in ["claude", "gemini", "openai"]:
            run_one(args.prompt, provider, stream=args.stream, system=args.system)
    else:
        run_one(args.prompt, args.provider, stream=args.stream, system=args.system)


if __name__ == "__main__":
    main()