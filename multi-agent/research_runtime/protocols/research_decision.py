"""ResearchDecision: the LLM's action space for autonomous research.

These 16 actions are CAPABILITIES the LLM may choose from, not a workflow.
The LLM may pick the same action repeatedly, skip stages, abandon a hypothesis
after a counterexample, or redefine the question. The runtime enforces
preconditions, budget and permissions -- it never substitutes a fixed pipeline
for the chosen action.

An unavailable action is reported as ACTION_UNAVAILABLE by the runtime; it is
never silently swapped for a different action and never reported as success.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ResearchAction(str, Enum):
    DISCOVER_QUESTION = "DISCOVER_QUESTION"
    REVIEW_LITERATURE = "REVIEW_LITERATURE"
    FORM_HYPOTHESIS = "FORM_HYPOTHESIS"
    FORM_COMPETING_THEORIES = "FORM_COMPETING_THEORIES"
    DESIGN_EXPERIMENT = "DESIGN_EXPERIMENT"
    RUN_EXPERIMENT = "RUN_EXPERIMENT"
    ANALYZE_RESULTS = "ANALYZE_RESULTS"
    SEARCH_COUNTEREXAMPLE = "SEARCH_COUNTEREXAMPLE"
    ANALYZE_CONFOUNDERS = "ANALYZE_CONFOUNDERS"
    REVISE_THEORY = "REVISE_THEORY"
    DISCOVER_NEW_THEORY = "DISCOVER_NEW_THEORY"
    VERIFY_FINDING = "VERIFY_FINDING"
    TRANSFER_TO_NEW_DOMAIN = "TRANSFER_TO_NEW_DOMAIN"
    IMPROVE_RESEARCH_METHOD = "IMPROVE_RESEARCH_METHOD"
    REVISE_OBJECTIVE = "REVISE_OBJECTIVE"
    STOP_RESEARCH = "STOP_RESEARCH"

    # Deliberate alias: the directive spells this action ANALYZE_RESULTS.
    # Accept both spellings so a lowercase typo does not silently drop a step.
    @classmethod
    def _missing_(cls, value: object) -> "ResearchAction | None":
        if isinstance(value, str):
            for member in cls:
                if member.value.upper() == value.upper():
                    return member
        return None


ACTIONS: tuple[str, ...] = tuple(a.value for a in ResearchAction)


# Runtime-owned metadata. LLM chooses the action; it cannot grant itself a
# capability, bypass a precondition, or lower a cost.
ACTION_REQUIREMENTS: dict[ResearchAction, dict[str, Any]] = {
    ResearchAction.DISCOVER_QUESTION: {
        "min_evidence": 0, "cost": {"actions": 1}, "writes": "research_question",
    },
    ResearchAction.REVIEW_LITERATURE: {
        "min_evidence": 0, "cost": {"actions": 1, "tokens": 1500},
        "writes": "citation", "requires_capability": "literature",
    },
    ResearchAction.FORM_HYPOTHESIS: {
        "min_evidence": 0, "cost": {"actions": 1}, "writes": "hypothesis",
    },
    ResearchAction.FORM_COMPETING_THEORIES: {
        "min_evidence": 1, "cost": {"actions": 1}, "writes": "theory",
    },
    ResearchAction.DESIGN_EXPERIMENT: {
        "min_evidence": 1, "cost": {"actions": 1}, "writes": "experiment_plan",
    },
    ResearchAction.RUN_EXPERIMENT: {
        "min_evidence": 1, "cost": {"actions": 1, "experiments": 1},
        "writes": "experiment_result", "requires_capability": "engine",
        "requires_approved_plan": True,
    },
    ResearchAction.ANALYZE_RESULTS: {
        "min_evidence": 1, "cost": {"actions": 1}, "writes": "analysis",
    },
    ResearchAction.SEARCH_COUNTEREXAMPLE: {
        "min_evidence": 1, "cost": {"actions": 1, "tokens": 1200},
        "writes": "counterexample", "requires_capability": "llm",
    },
    ResearchAction.ANALYZE_CONFOUNDERS: {
        "min_evidence": 1, "cost": {"actions": 1}, "writes": "confounder_analysis",
    },
    ResearchAction.REVISE_THEORY: {
        "min_evidence": 2, "cost": {"actions": 1}, "writes": "theory_revision",
    },
    ResearchAction.DISCOVER_NEW_THEORY: {
        "min_evidence": 2, "cost": {"actions": 1}, "writes": "theory",
    },
    ResearchAction.VERIFY_FINDING: {
        "min_evidence": 2, "cost": {"actions": 1, "experiments": 1},
        "writes": "verification", "requires_capability": "engine",
    },
    ResearchAction.TRANSFER_TO_NEW_DOMAIN: {
        "min_evidence": 2, "cost": {"actions": 1}, "writes": "transfer_hypothesis",
    },
    ResearchAction.IMPROVE_RESEARCH_METHOD: {
        "min_evidence": 1, "cost": {"actions": 1, "tokens": 2000},
        "writes": "harness_candidate", "requires_capability": "harness",
    },
    ResearchAction.REVISE_OBJECTIVE: {
        "min_evidence": 1, "cost": {"actions": 1},
        "writes": "objective_revision_proposal",
        "proposal_only": True,
    },
    ResearchAction.STOP_RESEARCH: {
        "min_evidence": 0, "cost": {"actions": 0}, "writes": "stop_decision",
    },
}


class DecisionValidationError(ValueError):
    """Raised when an LLM decision violates protocol or runtime policy."""


class ResearchDecision(BaseModel):
    """One LLM decision. `reasoning` is recorded verbatim but is NOT evidence."""
    decision_id: str = Field(min_length=1)
    selected_action: ResearchAction
    target_question: str = ""
    hypothesis_id: str = ""
    reasoning: str = ""
    expected_observation: str = ""
    falsification_condition: str = ""
    required_tools: tuple[str, ...] = Field(default_factory=tuple)
    input_artifacts: tuple[str, ...] = Field(default_factory=tuple)
    proposed_changes: dict[str, Any] = Field(default_factory=dict)
    expected_cost: dict[str, float] = Field(default_factory=dict)
    expected_information_gain: float = Field(default=0.0, ge=0.0, le=1.0)
    stop_conditions: tuple[str, ...] = Field(default_factory=tuple)
    memory_references: tuple[str, ...] = Field(default_factory=tuple)
    evidence_references: tuple[str, ...] = Field(default_factory=tuple)
    # Runtime-owned, never trusted from LLM output. Ignored on parse.
    execution_status: Literal[
        "PENDING", "EXECUTED", "REJECTED", "ACTION_UNAVAILABLE", "FAILED"
    ] = "PENDING"
    runtime_rejection_reason: str = ""

    @field_validator("selected_action", mode="before")
    @classmethod
    def _coerce_action(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip()
        return v

    @model_validator(mode="after")
    def _no_evidence_fabrication(self) -> "ResearchDecision":
        # References are claims; runtime verifies they resolve to real records.
        # Here we only reject syntactically empty ids.
        for ref in self.evidence_references + self.memory_references:
            if not ref.strip():
                raise ValueError("empty evidence/memory reference id")
        return self


def validate_decision(
    decision: ResearchDecision,
    *,
    remaining_budget: dict[str, float | int],
    available_capabilities: frozenset[str] | set[str],
    resolved_evidence_count: int,
    frozen_contract_sha: str,
    contract_sha_claim: str | None = None,
) -> ResearchDecision:
    """Runtime gate. Returns the decision unchanged on success; raises otherwise.

    A rejected decision is recorded verbatim with the reason -- it is never
    disguised as an executed experiment or research completion.
    """
    spec = ACTION_REQUIREMENTS[decision.selected_action]

    if resolved_evidence_count < spec["min_evidence"]:
        raise DecisionValidationError(
            f"{decision.selected_action.value}: requires ≥{spec['min_evidence']} "
            f"resolvable evidence records, got {resolved_evidence_count}")

    cap = spec.get("requires_capability")
    if cap and cap not in available_capabilities:
        raise DecisionValidationError(
            f"{decision.selected_action.value}: capability {cap!r} unavailable")

    for key, amount in spec["cost"].items():
        left = remaining_budget.get(key)
        if left is None:
            continue  # e.g. tokens not tracked in this budget
        if left < amount:
            raise DecisionValidationError(
                f"{decision.selected_action.value}: budget {key} needs {amount}, "
                f"remaining {left}")

    # The scoreboard is runtime-owned. An LLM that tries to rewrite it fails.
    if contract_sha_claim is not None and contract_sha_claim != frozen_contract_sha:
        raise DecisionValidationError(
            "decision attempts to alter the frozen evaluation contract")

    # Recursively reject ANY nested attempt to modify the scoreboard. Checking
    # only top-level keys lets `{"obj": {"thresholds": ...}}` slip through.
    forbidden_keys = {
        "evaluation_contract", "evaluation_contract_version",
        "hidden_test_case_ids", "thresholds", "primary_metrics",
        "secondary_metrics", "independent_evaluator", "evaluation_contract_sha",
        # contract_sha_claim is a DECLARATION the runtime verifies, not a
        # mutation request -- do not forbid it, otherwise the claim-based
        # guard in validate_decision is unreachable dead code.
    }

    def _scan(value: Any, depth: int = 0) -> str | None:
        if depth > 12:
            return "nested too deeply"
        if isinstance(value, dict):
            for k, v in value.items():
                if str(k).lower() in {f.lower() for f in forbidden_keys}:
                    return str(k)
                hit = _scan(v, depth + 1)
                if hit:
                    return hit
        elif isinstance(value, (list, tuple)):
            for item in value:
                hit = _scan(item, depth + 1)
                if hit:
                    return hit
        return None

    nested_hit = _scan(decision.proposed_changes)
    if nested_hit:
        raise DecisionValidationError(
            f"decision proposes changes to frozen evaluation rules "
            f"({nested_hit})")

    if decision.selected_action is ResearchAction.REVISE_OBJECTIVE \
            and not spec.get("proposal_only"):
        raise DecisionValidationError("objective revision must be proposal-only")

    return decision
