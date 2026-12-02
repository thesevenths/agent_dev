"""Real scientific discovery: question discovery, hypothesis, competing theories.

NOT just saving LLM text. Each stage:
  * gathers context from literature/memory/theory/results
  * generates MULTIPLE candidates via LLM
  * deduplicates and detects conflicts against existing knowledge
  * ranks on falsifiability/feasibility/value/EIG
  * persists a complete report (not a bare question string)

Gate: without literature or memory capability, DISCOVER_QUESTION returns
ACTION_UNAVAILABLE -- the system cannot claim a "literature gap" it never saw.
"""
from .question_discovery import (
    DiscoveredQuestion,
    QuestionDiscoveryReport,
    discover_questions,
)
from .hypothesis import HypothesisSpec, build_hypotheses
from .competing_theories import (
    CompetingTheory,
    DiscriminatingExperiment,
    build_competing_theories,
)
from .handlers import DISCOVERY_HANDLERS
from .context import DiscoveryContext

__all__ = [
    "DiscoveredQuestion", "QuestionDiscoveryReport", "discover_questions",
    "HypothesisSpec", "build_hypotheses",
    "CompetingTheory", "DiscriminatingExperiment", "build_competing_theories",
    "DISCOVERY_HANDLERS", "DiscoveryContext",
]
