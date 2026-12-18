import operator
from typing import Annotated, TypedDict


class AthenaState(TypedDict, total=False):
    # inputs
    question: str
    allow_web: bool
    max_steps: int
    # research memory: plain data only, so the checkpointer can save it to SQLite
    plan: dict            # Plan.model_dump()
    next_action: dict     # ActionDecision.model_dump()
    notes: str
    observations: list
    actions: list
    best_distance: float | None
    iteration: int
    decision: str         # last reflect decision: continue / replan / done
    # output
    draft: str
    source: str
    refused: bool
    answer: str
    # reducer: nodes ADD to this list. Every other key is simply replaced.
    events: Annotated[list, operator.add]