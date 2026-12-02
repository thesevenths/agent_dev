"""LLM-driven Research Director.

NOT a workflow engine: the Director asks the LLM to choose ONE action from the
16-action space each round, given retrieved memory, evidence, capabilities and
remaining budget. The runtime then validates and executes that exact action.
"""
from .research_director import (
    DecisionContext,
    DirectorOutcome,
    MockGenerate,
    ResearchDirector,
    parse_decision,
)
from .action_runtime import ActionResult, ActionRuntime
from .action_handlers import (
    DEFAULT_HANDLERS,
    ActionUnavailableError,
    HandlerContext,
)

__all__ = [
    "ResearchDirector", "DecisionContext", "DirectorOutcome",
    "parse_decision", "MockGenerate",
    "ActionRuntime", "ActionResult",
    "DEFAULT_HANDLERS", "ActionUnavailableError", "HandlerContext",
]
