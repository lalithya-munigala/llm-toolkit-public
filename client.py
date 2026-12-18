import os
from llm_toolkit.client import (
    Response,
    StreamResponse,
    StructuredResponse,
    ToolCall,
    ask,
    ask_stream,
    cost_cents,
    PRICES,
    anthropic_client,
    gemini_client,
    openai_client,
    RETRY_LOG_FILE,
    get_retry_logger,
)

__all__ = [
    "Response",
    "StreamResponse",
    "StructuredResponse",
    "ToolCall",
    "ask",
    "ask_stream",
    "cost_cents",
    "PRICES",
    "anthropic_client",
    "gemini_client",
    "openai_client",
    "RETRY_LOG_FILE",
    "get_retry_logger",
]


if __name__ == "__main__":
    def get_weather(location: str) -> str:
        """Get the current weather for a location."""
        return f"72°F and clear in {location}"

    print("=== Testing Tool Calling (Gemini) ===")
    response = ask(
        "What is the weather in Tokyo?",
        provider="gemini",
        tools=[get_weather],
    )
    if response.tool_calls:
        print(f"Tool call requested: {response.tool_calls[0].name}({response.tool_calls[0].args})")
    else:
        print(f"Gemini says: {response.text}")
    print(f"Cost: {cost_cents(response):.4f} cents\n")

    print("=== Testing Tool Auto-Execution (Gemini) ===")
    response_auto = ask(
        "What is the weather in Tokyo? Give a friendly 1-sentence answer using the tool.",
        provider="gemini",
        tools=[get_weather],
        execute_tools=True,
    )
    print(f"Gemini says: {response_auto.text}")
    print(f"Cost: {cost_cents(response_auto):.4f} cents")