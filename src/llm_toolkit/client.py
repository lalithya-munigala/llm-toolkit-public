import os
import json
import inspect
import logging
import contextvars
from pathlib import Path
from dataclasses import dataclass, field
from typing import Generator, Any, Callable, get_type_hints, Generic, TypeVar
from dotenv import load_dotenv
import anthropic
from google import genai
from google.genai import types
from openai import OpenAI
import instructor
from pydantic import BaseModel

load_dotenv()

# Prices are dollars per million tokens: {"in": input_price, "out": output_price}
PRICES = {
    "claude-sonnet-4-6": {"in": 3.0, "out": 15.0},
    "gemini-3.6-flash": {"in": 0.075, "out": 0.30},
    "gemini-3.5-flash": {"in": 0.075, "out": 0.30},
    "gemini-3.5-flash-lite": {"in": 0.0375, "out": 0.15},
    "gpt-4o": {"in": 2.50, "out": 10.0},
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
}


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass
class Response:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)


T = TypeVar("T", bound=BaseModel)


@dataclass
class StructuredResponse(Generic[T]):
    """Holds a validated Pydantic model instance alongside token usage and cost data."""

    data: T
    input_tokens: int
    output_tokens: int
    model: str

    @property
    def cost_cents(self) -> float:
        """Calculate and return the cost of this structured response in cents."""
        return cost_cents(self)


class StreamResponse:
    """An iterable wrapper around streaming LLM responses.

    Yields chunks of text as they arrive.
    Once iteration is complete, `self.response` contains the populated `Response` object,
    including total tokens, model, final text, and any tool calls.
    """

    def __init__(
        self,
        generator: Generator[tuple[str | None, Response | None], None, None],
        model: str,
    ):
        self._generator = generator
        self.model = model
        self.response: Response | None = None
        self._accumulated_text: list[str] = []

    def __iter__(self) -> Generator[str, None, None]:
        for chunk, final_resp in self._generator:
            if chunk:
                self._accumulated_text.append(chunk)
                yield chunk
            if final_resp:
                self.response = final_resp

        if not self.response:
            self.response = Response(
                text="".join(self._accumulated_text),
                input_tokens=0,
                output_tokens=0,
                model=self.model,
            )

    def collect(self) -> Response:
        """Consume the entire stream if not already consumed and return the final Response."""
        if not self.response:
            for _ in self:
                pass
        return self.response

    @property
    def text(self) -> str:
        """Return the accumulated response text."""
        if self.response:
            return self.response.text
        return "".join(self._accumulated_text)

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Return any tool calls made during the stream."""
        if self.response:
            return self.response.tool_calls
        return []

    @property
    def cost_cents(self) -> float:
        """Calculate and return the cost of this response in cents."""
        return cost_cents(self.response) if self.response else 0.0


def cost_cents(
    response: Response | StreamResponse | StructuredResponse | None,
) -> float:
    """Calculate the estimated cost in cents for a given Response, StreamResponse, or StructuredResponse."""
    if response is None:
        return 0.0
    if isinstance(response, StreamResponse):
        response = response.response
    if not response:
        return 0.0
    prices = PRICES.get(response.model)
    if not prices:
        return 0.0
    dollars = (response.input_tokens / 1_000_000) * prices["in"] + (
        response.output_tokens / 1_000_000
    ) * prices["out"]
    return dollars * 100


# Tool conversion helpers
def _callable_to_schema(func: Callable) -> dict[str, Any]:
    """Extract name, description, and JSON schema properties from a Python function."""
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or f"Execute {func.__name__}"
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    type_mapping = {
        int: "integer",
        float: "number",
        bool: "boolean",
        str: "string",
        list: "array",
        dict: "object",
    }

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        param_type = hints.get(param_name, param.annotation)
        json_type = type_mapping.get(param_type, "string")
        properties[param_name] = {"type": json_type}
        if param.default == inspect.Parameter.empty:
            required.append(param_name)

    return {
        "name": func.__name__,
        "description": doc,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _normalize_tool(tool: Any) -> dict[str, Any]:
    """Normalize a callable or provider-specific tool dict into a standard schema dict."""
    if callable(tool):
        return _callable_to_schema(tool)
    if isinstance(tool, dict):
        if "type" in tool and tool.get("type") == "function" and "function" in tool:
            fn = tool["function"]
            return {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        elif "input_schema" in tool:
            return {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            }
        elif "name" in tool:
            return {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
            }
    raise ValueError(f"Unsupported tool format: {tool}")


def _format_openai_tools(tools: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in [_normalize_tool(tool) for tool in tools]
    ]


def _format_claude_tools(tools: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in [_normalize_tool(tool) for tool in tools]
    ]


def _format_gemini_tools(tools: list[Any]) -> list[Any]:
    gemini_tools = []
    for tool in tools:
        if callable(tool):
            gemini_tools.append(tool)
        else:
            norm = _normalize_tool(tool)
            gemini_tools.append(
                types.FunctionDeclaration(
                    name=norm["name"],
                    description=norm["description"],
                    parameters=norm["parameters"],
                )
            )
    return gemini_tools


# Provider client helpers
def _get_anthropic_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=api_key)


def _get_gemini_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY")
    return genai.Client(api_key=api_key)


def _get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_API_KEY")
    return OpenAI(api_key=api_key)


# Convenience module-level instances
anthropic_client = _get_anthropic_client()
gemini_client = _get_gemini_client()
openai_client = _get_openai_client()

# Retry logging configuration and context tracking
RETRY_LOG_FILE = Path("scout.log")
_retry_logger: logging.Logger | None = None

current_operation: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_operation", default="structured_ask"
)
current_provider: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_provider", default="unknown"
)
current_model: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_model", default="unknown"
)
current_schema: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_schema", default="unknown"
)


def get_retry_logger() -> logging.Logger:
    """Get or initialize the file logger for Instructor retries."""
    global _retry_logger
    if _retry_logger is None:
        logger = logging.getLogger("scout.retries")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.FileHandler(RETRY_LOG_FILE, encoding="utf-8")
            formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        _retry_logger = logger
    return _retry_logger


def _on_parse_error(error: Exception, **kwargs: Any) -> None:
    """Hook callback for Pydantic validation/parse errors during Instructor retries."""
    logger = get_retry_logger()
    logger.warning(
        f"[RETRY:PARSE_ERROR] operation={current_operation.get()} "
        f"provider={current_provider.get()} model={current_model.get()} "
        f"schema={current_schema.get()} error={type(error).__name__}: {error}"
    )


def _on_completion_error(
    error: Exception,
    *,
    attempt_number: int = 1,
    max_attempts: int | None = None,
    is_last_attempt: bool = False,
) -> None:
    """Hook callback for API/network completion errors during Instructor retries."""
    logger = get_retry_logger()
    logger.warning(
        f"[RETRY:COMPLETION_ERROR] operation={current_operation.get()} "
        f"provider={current_provider.get()} model={current_model.get()} "
        f"schema={current_schema.get()} attempt={attempt_number}/{max_attempts or '?'} "
        f"last_attempt={is_last_attempt} error={type(error).__name__}: {error}"
    )


_instructor_clients: dict[str, Any] = {}


def _get_instructor_client(provider: str) -> Any:
    """Get or initialize cached Instructor client with retry logging hooks for the given provider."""
    provider = provider.lower()
    if provider not in _instructor_clients:
        if provider == "gemini":
            ic = instructor.from_genai(_get_gemini_client())
        elif provider == "claude":
            ic = instructor.from_anthropic(_get_anthropic_client())
        elif provider == "openai":
            ic = instructor.from_openai(_get_openai_client())
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'claude', 'gemini', or 'openai'.")

        ic.on("parse:error", _on_parse_error)
        ic.on("completion:error", _on_completion_error)
        _instructor_clients[provider] = ic
    return _instructor_clients[provider]


def _extract_usage_tokens(raw: Any) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from various provider response objects."""
    if hasattr(raw, "usage_metadata") and raw.usage_metadata:
        in_tok = getattr(raw.usage_metadata, "prompt_token_count", 0) or 0
        out_tok = getattr(raw.usage_metadata, "candidates_token_count", 0) or 0
        return int(in_tok), int(out_tok)
    if hasattr(raw, "usage") and raw.usage:
        usage = raw.usage
        in_tok = getattr(usage, "prompt_tokens", None)
        if in_tok is None:
            in_tok = getattr(usage, "input_tokens", 0) or 0
        out_tok = getattr(usage, "completion_tokens", None)
        if out_tok is None:
            out_tok = getattr(usage, "output_tokens", 0) or 0
        return int(in_tok), int(out_tok)
    return 0, 0


def _format_chat_messages(prompt: str | list[dict]) -> list[dict]:
    """Normalize prompt string or list of dicts to standard chat messages format."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return list(prompt)


def _format_gemini_contents(prompt: str | list[dict]) -> Any:
    """Format prompt into Gemini contents structure."""
    if isinstance(prompt, str):
        return prompt
    formatted = []
    for msg in prompt:
        role = "model" if msg.get("role") in ("assistant", "model") else "user"
        formatted.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
    return formatted


# Streaming generators per provider
def _stream_claude(
    prompt: str | list[dict],
    model: str,
    system: str | None = None,
    temperature: float | None = None,
    tools: list[Any] | None = None,
) -> Generator[tuple[str | None, Response | None], None, None]:
    client = _get_anthropic_client()
    messages = _format_chat_messages(prompt)
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": 1024,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system
    if temperature is not None:
        kwargs["temperature"] = temperature
    if tools:
        kwargs["tools"] = _format_claude_tools(tools)

    full_text: list[str] = []
    with client.messages.stream(**kwargs) as stream:
        for text in stream.text_stream:
            full_text.append(text)
            yield (text, None)
        final_msg = stream.get_final_message()
        input_tokens = final_msg.usage.input_tokens
        output_tokens = final_msg.usage.output_tokens

        tool_calls = [
            ToolCall(id=b.id, name=b.name, args=dict(b.input or {}))
            for b in final_msg.content
            if b.type == "tool_use"
        ]

    final_resp = Response(
        text="".join(full_text),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
        tool_calls=tool_calls,
    )
    yield (None, final_resp)


def _stream_gemini(
    prompt: str | list[dict],
    model: str,
    system: str | None = None,
    temperature: float | None = None,
    tools: list[Any] | None = None,
) -> Generator[tuple[str | None, Response | None], None, None]:
    client = _get_gemini_client()
    config_kwargs: dict[str, Any] = {}
    if system:
        config_kwargs["system_instruction"] = system
    if temperature is not None:
        config_kwargs["temperature"] = temperature
    if tools:
        config_kwargs["tools"] = _format_gemini_tools(tools)
        config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)

    config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
    contents = _format_gemini_contents(prompt)
    stream = client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=config,
    )

    full_text: list[str] = []
    input_tokens = 0
    output_tokens = 0
    tool_calls: list[ToolCall] = []

    for chunk in stream:
        if chunk.text:
            full_text.append(chunk.text)
            yield (chunk.text, None)
        if chunk.function_calls:
            for fc in chunk.function_calls:
                tool_calls.append(
                    ToolCall(id=fc.id, name=fc.name, args=dict(fc.args or {}))
                )
        if chunk.usage_metadata:
            input_tokens = chunk.usage_metadata.prompt_token_count or input_tokens
            output_tokens = chunk.usage_metadata.candidates_token_count or output_tokens

    final_resp = Response(
        text="".join(full_text),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
        tool_calls=tool_calls,
    )
    yield (None, final_resp)


def _stream_openai(
    prompt: str | list[dict],
    model: str,
    system: str | None = None,
    temperature: float | None = None,
    tools: list[Any] | None = None,
) -> Generator[tuple[str | None, Response | None], None, None]:
    client = _get_openai_client()
    messages = _format_chat_messages(prompt)
    if system:
        messages = [{"role": "system", "content": system}] + messages

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if tools:
        kwargs["tools"] = _format_openai_tools(tools)

    response_stream = client.chat.completions.create(**kwargs)
    full_text: list[str] = []
    input_tokens = 0
    output_tokens = 0
    tool_calls_dict: dict[int, dict[str, Any]] = {}

    for chunk in response_stream:
        if chunk.choices and chunk.choices[0].delta:
            delta = chunk.choices[0].delta
            if delta.content:
                full_text.append(delta.content)
                yield (delta.content, None)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_dict:
                        tool_calls_dict[idx] = {
                            "id": tc.id or "",
                            "name": tc.function.name if tc.function and tc.function.name else "",
                            "arguments": tc.function.arguments if tc.function and tc.function.arguments else "",
                        }
                    else:
                        if tc.id:
                            tool_calls_dict[idx]["id"] += tc.id
                        if tc.function and tc.function.name:
                            tool_calls_dict[idx]["name"] += tc.function.name
                        if tc.function and tc.function.arguments:
                            tool_calls_dict[idx]["arguments"] += tc.function.arguments

        if chunk.usage:
            input_tokens = chunk.usage.prompt_tokens or input_tokens
            output_tokens = chunk.usage.completion_tokens or output_tokens

    tool_calls: list[ToolCall] = []
    for tc in tool_calls_dict.values():
        try:
            args = json.loads(tc["arguments"])
        except Exception:
            args = {}
        tool_calls.append(ToolCall(id=tc["id"], name=tc["name"], args=args))

    final_resp = Response(
        text="".join(full_text),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
        tool_calls=tool_calls,
    )
    yield (None, final_resp)


def ask_stream(
    prompt: str | list[dict],
    provider: str = "gemini",
    model: str | None = None,
    system: str | None = None,
    temperature: float | None = None,
    tools: list[Any] | None = None,
) -> StreamResponse:
    """Stream response tokens from the chosen provider with optional tool calling."""
    provider = provider.lower()
    if provider == "claude":
        model = model or "claude-sonnet-4-6"
        return StreamResponse(
            _stream_claude(prompt, model=model, system=system, temperature=temperature, tools=tools),
            model=model,
        )
    elif provider == "gemini":
        model = model or "gemini-3.6-flash"
        return StreamResponse(
            _stream_gemini(prompt, model=model, system=system, temperature=temperature, tools=tools),
            model=model,
        )
    elif provider == "openai":
        model = model or "gpt-4o"
        return StreamResponse(
            _stream_openai(prompt, model=model, system=system, temperature=temperature, tools=tools),
            model=model,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'claude', 'gemini', or 'openai'.")


def ask(
    prompt: str | list[dict],
    provider: str = "gemini",
    model: str | None = None,
    system: str | None = None,
    temperature: float | None = None,
    tools: list[Any] | None = None,
    execute_tools: bool = False,
    stream: bool = False,
    response_model: type[T] | None = None,
    max_retries: int = 2,
    operation: str | None = None,
) -> Response | StreamResponse | StructuredResponse[T]:
    """Send a prompt to the specified provider and return Response, StreamResponse, or StructuredResponse."""
    if stream:
        if response_model is not None:
            raise ValueError("Streaming is not supported when response_model is specified.")
        return ask_stream(
            prompt,
            provider=provider,
            model=model,
            system=system,
            temperature=temperature,
            tools=tools,
        )

    provider = provider.lower()

    if response_model is not None:
        instr_client = _get_instructor_client(provider)
        if provider == "claude":
            resolved_model = model or "claude-sonnet-4-6"
        elif provider == "gemini":
            resolved_model = model or "gemini-3.6-flash"
        elif provider == "openai":
            resolved_model = model or "gpt-4o"
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'claude', 'gemini', or 'openai'.")

        # Set execution context for Instructor retry logging
        schema_name = getattr(response_model, "__name__", str(response_model))
        current_provider.set(provider)
        current_model.set(resolved_model)
        current_schema.set(schema_name)
        current_operation.set(operation or f"structured_ask[{schema_name}]")

        messages = _format_chat_messages(prompt)
        if system:
            messages = [{"role": "system", "content": system}] + messages

        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "response_model": response_model,
            "max_retries": max_retries,
        }
        if provider == "claude":
            kwargs["max_tokens"] = 4096
        if temperature is not None:
            kwargs["temperature"] = temperature

        data, raw = instr_client.create_with_completion(**kwargs)
        in_tok, out_tok = _extract_usage_tokens(raw)
        return StructuredResponse(
            data=data,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=resolved_model,
        )

    callable_map = {f.__name__: f for f in (tools or []) if callable(f)}

    if provider == "claude":
        client = _get_anthropic_client()
        model = model or "claude-sonnet-4-6"
        messages = _format_chat_messages(prompt)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": 1024,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = _format_claude_tools(tools)

        result = client.messages.create(**kwargs)
        tool_calls = [
            ToolCall(id=b.id, name=b.name, args=dict(b.input or {}))
            for b in result.content
            if b.type == "tool_use"
        ]
        text_parts = [b.text for b in result.content if hasattr(b, "text")]

        total_in = result.usage.input_tokens
        total_out = result.usage.output_tokens

        # Automatic tool execution if requested
        if execute_tools and tool_calls and callable_map:
            tool_results = []
            for tc in tool_calls:
                fn = callable_map.get(tc.name)
                output = fn(**tc.args) if fn else f"Error: Tool {tc.name} not found"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tc.id,
                    "content": str(output),
                })
            messages.append({"role": "assistant", "content": result.content})
            messages.append({"role": "user", "content": tool_results})
            kwargs["messages"] = messages
            follow_up = client.messages.create(**kwargs)
            total_in += follow_up.usage.input_tokens
            total_out += follow_up.usage.output_tokens
            follow_up_text = [b.text for b in follow_up.content if hasattr(b, "text")]
            return Response(
                text="".join(follow_up_text),
                input_tokens=total_in,
                output_tokens=total_out,
                model=model,
                tool_calls=tool_calls,
            )

        return Response(
            text="".join(text_parts),
            input_tokens=total_in,
            output_tokens=total_out,
            model=model,
            tool_calls=tool_calls,
        )

    elif provider == "gemini":
        client = _get_gemini_client()
        model = model or "gemini-3.6-flash"
        config_kwargs: dict[str, Any] = {}
        if system:
            config_kwargs["system_instruction"] = system
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if tools:
            config_kwargs["tools"] = _format_gemini_tools(tools)
            if not execute_tools:
                config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        contents = _format_gemini_contents(prompt)
        result = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        usage = result.usage_metadata
        tool_calls = []
        if result.function_calls:
            for fc in result.function_calls:
                tool_calls.append(
                    ToolCall(id=fc.id, name=fc.name, args=dict(fc.args or {}))
                )

        return Response(
            text=result.text or "",
            input_tokens=usage.prompt_token_count if usage else 0,
            output_tokens=usage.candidates_token_count if usage else 0,
            model=model,
            tool_calls=tool_calls,
        )

    elif provider == "openai":
        client = _get_openai_client()
        model = model or "gpt-4o"
        messages = _format_chat_messages(prompt)
        if system:
            messages = [{"role": "system", "content": system}] + messages
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = _format_openai_tools(tools)

        result = client.chat.completions.create(**kwargs)
        choice = result.choices[0]
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except Exception:
                    args = {}
                tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))

        total_in = result.usage.prompt_tokens if result.usage else 0
        total_out = result.usage.completion_tokens if result.usage else 0

        # Automatic tool execution if requested
        if execute_tools and tool_calls and callable_map:
            messages.append(choice.message)
            for tc in tool_calls:
                fn = callable_map.get(tc.name)
                output = fn(**tc.args) if fn else f"Error: Tool {tc.name} not found"
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(output),
                })
            kwargs["messages"] = messages
            follow_up = client.chat.completions.create(**kwargs)
            if follow_up.usage:
                total_in += follow_up.usage.prompt_tokens
                total_out += follow_up.usage.completion_tokens
            return Response(
                text=follow_up.choices[0].message.content or "",
                input_tokens=total_in,
                output_tokens=total_out,
                model=model,
                tool_calls=tool_calls,
            )

        return Response(
            text=choice.message.content or "",
            input_tokens=total_in,
            output_tokens=total_out,
            model=model,
            tool_calls=tool_calls,
        )

    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'claude', 'gemini', or 'openai'.")
