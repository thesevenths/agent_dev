"""ObjectiveSpec: natural-language research commission -> structured contract.

The user supplies ONLY a prompt (plus optional budget/options). The runtime
parses it into an ObjectiveSpec; the LLM may later propose revisions, but a
revision is a separate immutable record and never overwrites the original.

The EvaluationContract is FROZEN at creation time. An LLM research action can
reference it, quote it, or propose a revision to the *objective*, but it can
never rewrite thresholds through a normal research action -- this is the
"LLM cannot modify its own scoreboard" invariant.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SensitivityPolicy(BaseModel):
    """Data sensitivity and experimental-safety envelope (runtime-enforced)."""
    allow_new_code: bool = False
    allow_human_subjects: bool = False
    allow_external_network: bool = False
    max_compute_units: float = 1.0
    forbidden_actions: tuple[str, ...] = ()


class ResourceBudget(BaseModel):
    """Cumulative budget shared by every research action."""
    max_actions: int = Field(default=50, gt=0)
    max_experiments: int = Field(default=20, ge=0)
    max_wall_clock_minutes: float = Field(default=120.0, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    used_actions: int = Field(default=0, ge=0)
    used_experiments: int = Field(default=0, ge=0)
    used_wall_clock_minutes: float = Field(default=0.0, ge=0)
    used_tokens: int = Field(default=0, ge=0)

    def remaining(self) -> dict[str, float | int]:
        return {
            "actions": self.max_actions - self.used_actions,
            "experiments": self.max_experiments - self.used_experiments,
            "wall_clock_minutes": round(
                self.max_wall_clock_minutes - self.used_wall_clock_minutes, 3),
            "tokens": (None if self.max_tokens is None
                       else self.max_tokens - self.used_tokens),
        }

    def exhausted(self) -> bool:
        """Hard budget exhaustion only.

        ``max_experiments=0`` means "this commission forbids experiments", NOT
        "budget is exhausted" -- non-experiment actions (hypothesis, critique,
        stop) must still run. Experiment quota is enforced per-action by the
        runtime gate (validate_decision), not as a global loop stop.
        """
        r = self.remaining()
        if r["actions"] <= 0 or r["wall_clock_minutes"] <= 0:
            return True
        return r["tokens"] is not None and r["tokens"] <= 0


class EvaluationContract(BaseModel):
    """Frozen evaluation rules. Hash is the identity of the scoreboard.

    Immutable by construction: any attempt to mutate a field raises. The
    runtime re-verifies the SHA at every evaluation entry point.
    """
    model_config = ConfigDict(frozen=True)

    version: str = "eval_contract_v1"
    primary_metrics: tuple[str, ...] = Field(default_factory=tuple)
    secondary_metrics: tuple[str, ...] = Field(default_factory=tuple)
    thresholds: dict[str, float] = Field(default_factory=dict)
    hidden_test_case_ids: tuple[str, ...] = Field(default_factory=tuple)
    independent_evaluator: str = "frozen_comparator"
    notes: str = ""

    @property
    def sha256(self) -> str:
        return _sha256(self.model_dump())

    def assert_same(self, other: "EvaluationContract") -> None:
        if self.sha256 != other.sha256:
            raise ValueError("EvaluationContract changed; frozen scoreboard violated")


class ObjectiveSpec(BaseModel):
    """Structured research commission derived from a natural-language prompt."""
    objective_id: str
    original_prompt: str = Field(min_length=1)
    research_domain: str = ""
    research_intent: str = ""
    initial_scope: tuple[str, ...] = Field(default_factory=tuple)
    constraints: tuple[str, ...] = Field(default_factory=tuple)
    resource_budget: ResourceBudget = Field(default_factory=ResourceBudget)
    available_data: tuple[str, ...] = Field(default_factory=tuple)
    available_tools: tuple[str, ...] = Field(default_factory=tuple)
    evaluation_metrics: tuple[str, ...] = Field(default_factory=tuple)
    evaluation_contract: EvaluationContract = Field(default_factory=EvaluationContract)
    allowed_objective_expansion: bool = True
    safety_policy: SensitivityPolicy = Field(default_factory=SensitivityPolicy)
    created_at: str = Field(default_factory=_utc_now)
    version: int = 1
    # Append-only revision lineage. Original prompt is never mutated.
    revision_history: tuple["ObjectiveRevisionProposal", ...] = Field(default_factory=tuple)

    @field_validator("objective_id")
    @classmethod
    def _nonempty_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("objective_id must not be blank")
        return v

    @property
    def spec_sha256(self) -> str:
        # Revision history is excluded: identity is the frozen original commission.
        payload = self.model_dump(exclude={"revision_history"})
        return _sha256(payload)


class ObjectiveRevisionProposal(BaseModel):
    """LLM-proposed change to the research objective -- NEVER auto-applied."""
    proposal_id: str
    original_objective_id: str
    original_prompt: str
    proposed_prompt: str = Field(min_length=1)
    rationale: str = ""
    supporting_evidence_ids: tuple[str, ...] = Field(default_factory=tuple)
    expected_impact: str = ""
    parent_version: int = 1
    proposed_version: int = 2
    status: Literal["PROPOSED", "ACCEPTED", "REJECTED"] = "PROPOSED"
    decided_by: Literal["HUMAN", "RUNTIME", "NONE"] = "NONE"
    created_at: str = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def _version_forward(self) -> "ObjectiveRevisionProposal":
        if self.proposed_version <= self.parent_version:
            raise ValueError("proposed_version must be greater than parent_version")
        return self


ObjectiveSpec.model_rebuild()


def objective_from_prompt(
    prompt: str,
    *,
    objective_id: str,
    domain: str = "",
    tools: tuple[str, ...] = (),
    budget: ResourceBudget | None = None,
    metrics: tuple[str, ...] = (),
    thresholds: dict[str, float] | None = None,
) -> ObjectiveSpec:
    """Deterministic prompt -> ObjectiveSpec. No LLM required at this boundary.

    The LLM's job starts AFTER this parse: it discovers questions, hypotheses,
    actions. The *commission* and its frozen contract are a runtime concern.
    """
    contract = EvaluationContract(
        primary_metrics=metrics,
        thresholds=dict(thresholds or {}),
    )
    return ObjectiveSpec(
        objective_id=objective_id,
        original_prompt=prompt.strip(),
        research_domain=domain,
        research_intent="",  # filled by the Director, as a proposal, later
        available_tools=tools,
        resource_budget=budget or ResourceBudget(),
        evaluation_metrics=metrics,
        evaluation_contract=contract,
    )
