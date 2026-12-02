"""Unified autonomous research loop.

run_autonomous_research(prompt, budget, options) -> AutonomousResearchResult

Single while-budget loop using ONE ResearchMemoryStore, real Scientific
Analysis artifacts and per-reference evidence resolution.
"""
from .loop import (
    AutonomousResearchResult,
    EvidenceIssue,
    LegacyMemoryReader,
    ResearchState,
    resolve_evidence_references,
    run_autonomous_research,
)

__all__ = [
    "run_autonomous_research", "AutonomousResearchResult",
    "ResearchState", "LegacyMemoryReader", "EvidenceIssue",
    "resolve_evidence_references",
]
