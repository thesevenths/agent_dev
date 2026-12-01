"""ARR autonomous research protocols.

Engine-agnostic, LLM-facing data contracts for the autonomous scientific
research loop. These are NEW files; existing runtime modules are untouched.

Boundary
--------
* ``objective_spec``  -- user prompt -> frozen ObjectiveSpec, revisions keep history
* ``research_decision`` -- LLM action space + validated ResearchDecision

Design rules inherited from ``research_runtime.schemas``:
* No framework-specific Literals for domains/engines -- plain strings.
* Evaluation contract is frozen: LLM can propose a revision but can never
  modify it through a research action.
* Every decision carries evidence/memory references so the runtime can verify
  the LLM actually used retrieved context instead of inventing it.
"""
from .objective_spec import (
    EvaluationContract,
    ObjectiveRevisionProposal,
    ObjectiveSpec,
    ResourceBudget,
    SensitivityPolicy,
    objective_from_prompt,
)
from .research_decision import (
    ACTIONS,
    DecisionValidationError,
    ResearchAction,
    ResearchDecision,
    validate_decision,
)

__all__ = [
    "ObjectiveSpec", "EvaluationContract", "ResourceBudget",
    "SensitivityPolicy", "ObjectiveRevisionProposal", "objective_from_prompt",
    "ResearchAction", "ResearchDecision", "ACTIONS",
    "validate_decision", "DecisionValidationError",
]
