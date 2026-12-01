"""Unified autonomous research loop.

run_autonomous_research(prompt, budget, options) -> AutonomousResearchResult

A single while-budget loop: retrieve -> decide -> execute -> record evidence ->
analyze -> update memory/state -> decide again. No fixed research-stage
transitions are imposed by the runtime.
"""
from .loop import (
    AutonomousResearchResult,
    ResearchMemory,
    ResearchState,
    run_autonomous_research,
)

__all__ = [
    "run_autonomous_research", "AutonomousResearchResult",
    "ResearchMemory", "ResearchState",
]
