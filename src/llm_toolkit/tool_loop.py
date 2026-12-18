import ast
import json
import operator
import os
import sys
from dataclasses import dataclass, field
from typing import Callable

import httpx
import trafilatura
from google.genai import types

from llm_toolkit.client import (
    Response,
    ToolCall,
    _get_anthropic_client,
    _get_gemini_client,
    _get_openai_client,
    cost_cents,
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"


@dataclass
class Tool:
    name: str
    description: str          # write this as a use-case sentence, it is prompt text
    input_schema: dict        # JSON Schema for the arguments
    run: Callable[..., str]   # the actual Python function


@dataclass
class Turn:
    """One model reply, in the same shape for every provider."""
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class AgentResult:
    text: str
    steps: int
    stop_reason: str          # "natural" or "step_budget"
    trace: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = DEFAULT_MODEL

    @property
    def cost_cents(self) -> float:
        return cost_cents(Response(self.text, self.input_tokens, self.output_tokens, self.model))


# ---------- provider adapters ----------
# Each adapter has the same three methods: add_user, generate, add_tool_results.
# The loop below never needs to know which provider it is talking to.

class GeminiAdapter:
    default_model = "gemini-3.5-flash-lite"

    def __init__(self, model, system, tools):
        self.client = _get_gemini_client()
        self.model = model
        self.config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t.name, description=t.description, parameters=t.input_schema)
                for t in tools
            ])],
            # we run the loop ourselves, so switch Gemini's built-in auto-execution off
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        self.contents = []

    def add_user(self, prompt):
        self.contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))

    def generate(self):
        response = self.client.models.generate_content(
            model=self.model, contents=self.contents, config=self.config
        )
        # keep the model's turn exactly as returned, so the next call has full context
        self.contents.append(response.candidates[0].content)
        calls = [
            ToolCall(name=fc.name, args=dict(fc.args or {}), id=fc.id)
            for fc in (response.function_calls or [])
        ]
        usage = response.usage_metadata
        return Turn(
            text="" if calls else (response.text or ""),
            tool_calls=calls,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )

    def add_tool_results(self, calls, outputs):
        parts = [
            types.Part.from_function_response(name=c.name, response=o)
            for c, o in zip(calls, outputs)
        ]
        self.contents.append(types.Content(role="user", parts=parts))


class AnthropicAdapter:
    default_model = "claude-sonnet-4-6"

    def __init__(self, model, system, tools):
        self.client = _get_anthropic_client()
        self.model = model
        self.system = system
        self.tools = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ]
        self.messages = []

    def add_user(self, prompt):
        self.messages.append({"role": "user", "content": prompt})

    def generate(self):
        kwargs = dict(model=self.model, max_tokens=2048, messages=self.messages, tools=self.tools)
        if self.system:
            kwargs["system"] = self.system
        response = self.client.messages.create(**kwargs)
        # the assistant turn goes back in as-is: text blocks and tool_use blocks together
        self.messages.append({"role": "assistant", "content": response.content})
        calls = [
            ToolCall(name=b.name, args=dict(b.input or {}), id=b.id)
            for b in response.content if b.type == "tool_use"
        ]
        text = "".join(b.text for b in response.content if b.type == "text")
        return Turn(text, calls, response.usage.input_tokens, response.usage.output_tokens)

    def add_tool_results(self, calls, outputs):
        blocks = [
            {
                "type": "tool_result",
                "tool_use_id": c.id,
                "content": json.dumps(o),
                "is_error": "error" in o,
            }
            for c, o in zip(calls, outputs)
        ]
        self.messages.append({"role": "user", "content": blocks})


class OpenAIAdapter:
    default_model = "gpt-4o"

    def __init__(self, model, system, tools):
        self.client = _get_openai_client()
        self.model = model
        self.tools = [
            {"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in tools
        ]
        self.messages = [{"role": "system", "content": system}] if system else []

    def add_user(self, prompt):
        self.messages.append({"role": "user", "content": prompt})

    def generate(self):
        response = self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=self.tools
        )
        msg = response.choices[0].message
        assistant = {"role": "assistant", "content": msg.content}
        calls = []
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")  # OpenAI sends a JSON string
                except json.JSONDecodeError:
                    args = {}
                calls.append(ToolCall(name=tc.function.name, args=args, id=tc.id))
        self.messages.append(assistant)
        usage = response.usage
        return Turn(
            text=msg.content or "",
            tool_calls=calls,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    def add_tool_results(self, calls, outputs):
        for c, o in zip(calls, outputs):
            self.messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(o)})


ADAPTERS = {"gemini": GeminiAdapter, "claude": AnthropicAdapter, "openai": OpenAIAdapter}


# ---------- the loop itself ----------

def _run_tool(tool_map: dict, call: ToolCall) -> dict:
    """Run one tool. Errors go back to the model as data, they never crash the loop."""
    tool = tool_map.get(call.name)
    if tool is None:
        return {"error": f"unknown tool '{call.name}'"}
    try:
        return {"result": tool.run(**call.args)}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def agent_loop(
    prompt: str,
    tools: list[Tool],
    system: str | None = None,
    provider: str = "gemini",
    model: str | None = None,
    max_steps: int = 8,
) -> AgentResult:
    """Parse -> execute -> feed back, repeated until the model stops asking for tools."""
    if provider not in ADAPTERS:
        raise ValueError(f"Unknown provider '{provider}'. Use gemini, claude or openai.")

    adapter_cls = ADAPTERS[provider]
    model = model or adapter_cls.default_model
    adapter = adapter_cls(model, system, tools)
    adapter.add_user(prompt)

    tool_map = {t.name: t for t in tools}
    result = AgentResult(text="", steps=0, stop_reason="step_budget", model=model)

    for step in range(1, max_steps + 1):
        turn = adapter.generate()
        result.steps = step
        result.input_tokens += turn.input_tokens
        result.output_tokens += turn.output_tokens

        if not turn.tool_calls:                      # natural stop: the model is done
            result.text = turn.text
            result.stop_reason = "natural"
            print(f"[step {step}] no tool call -> final answer")
            return result

        outputs = []
        for call in turn.tool_calls:
            output = _run_tool(tool_map, call)
            outputs.append(output)
            print(f"[step {step}] {call.name}({call.args}) -> {str(output)[:150]}")
            result.trace.append({"step": step, "tool": call.name, "args": call.args, "output": output})

        adapter.add_tool_results(turn.tool_calls, outputs)

    result.text = "Stopped: step budget reached before the model finished."
    print(f"[step {max_steps}] step budget hit")
    return result


# ---------- calculator tool ----------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % are allowed")


def calculate(expression: str) -> str:
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


calculator_tool = Tool(
    name="calculator",
    description="Evaluate an arithmetic expression like '12 * (3 + 4)'. Use it for any maths instead of calculating yourself.",
    input_schema={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "The arithmetic expression to evaluate"}},
        "required": ["expression"],
    },
    run=calculate,
)


# ---------- web search tool ----------

def web_search(query: str, top_k: int = 5) -> str:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set in .env")

    resp = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "max_results": top_k},
        timeout=10,
    )
    resp.raise_for_status()

    results = resp.json().get("results", [])
    if not results:
        return "No results found. Try a broader query."

    # trim each snippet so a long search doesn't bloat the next prompt
    return "\n\n".join(
        f"[{i}] {r['title']}\n{r['url']}\n{r['content'][:500]}"
        for i, r in enumerate(results, start=1)
    )


web_search_tool = Tool(
    name="web_search",
    description="Search the web for current information or facts that are not in the user's notes.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for"},
            "top_k": {"type": "integer", "description": "How many results to return, default 5"},
        },
        "required": ["query"],
    },
    run=web_search,
)


# ---------- fetch_url tool ----------

def fetch_url(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    resp = httpx.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; ScoutBot/0.1)"},
        timeout=10,
        follow_redirects=True,
    )
    resp.raise_for_status()

    text = trafilatura.extract(resp.text, include_comments=False)
    if not text or len(text) < 300 or text.lstrip().startswith(("{", "[")):
        raise ValueError(
            "No readable job text found. The page probably loads its content with JavaScript."
        )
    return text[:15000]  # cap the size so one page can't flood the prompt


fetch_url_tool = Tool(
    name="fetch_url",
    description="Fetch a web page, such as a job posting, and return its readable text. Use it when the user gives a URL instead of pasting the text.",
    input_schema={
        "type": "object",
        "properties": {"url": {"type": "string", "description": "Full http(s) URL of the page"}},
        "required": ["url"],
    },
    run=fetch_url,
)


if __name__ == "__main__":
    provider = sys.argv[1] if len(sys.argv) > 1 else "gemini"
    try:
        out = agent_loop(
            "What is 1234 * 5678, and then what is that result plus 99?",
            tools=[calculator_tool],
            provider=provider,
        )
        print(f"\nAnswer: {out.text}")
        print(f"Steps: {out.steps} | stopped by: {out.stop_reason} | cost: {out.cost_cents:.4f} cents")
    except Exception as e:
        print(f"({provider} skipped — {e})")