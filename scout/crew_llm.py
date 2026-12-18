import time
from dataclasses import dataclass

from llm_toolkit import ask

MODEL = "gemini-3.5-flash-lite"  # always pass this: ask() defaults to a different, rate-limited model

# error text that means "the model is busy or you are over the free limit: wait and try again"
BUSY_MARKERS = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")


@dataclass
class Usage:
    """Running total of model calls and tokens for one crew run."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens


def with_retry(fn, tries=5, wait=20):
    """Call fn(). If the model is busy or rate limited, wait and try again."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            busy = any(marker in str(e) for marker in BUSY_MARKERS)
            if busy and attempt < tries:
                print(f"  (model busy, waiting {wait}s, attempt {attempt}/{tries})")
                time.sleep(wait)
                continue
            raise


def structured_call(prompt, system, response_model, operation, usage=None):
    """One model call whose answer must fit a Pydantic schema. Retries when the model is busy."""
    def once():
        r = ask(
            prompt=prompt, system=system, provider="gemini", model=MODEL,
            response_model=response_model, operation=operation,
        )
        if usage is not None:  # only counted when the call succeeds
            usage.calls += 1
            usage.input_tokens += r.input_tokens
            usage.output_tokens += r.output_tokens
        return r.data

    return with_retry(once)