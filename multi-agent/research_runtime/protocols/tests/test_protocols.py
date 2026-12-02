"""Protocol-layer tests: objective commission and LLM action space.

These tests use NO network and NO LLM: the protocol boundary must be verifiable
deterministically before any real research run is attempted.
"""
from __future__ import annotations

import pytest

from research_runtime.protocols import (
    ACTIONS,
    DecisionValidationError,
    EvaluationContract,
    ObjectiveRevisionProposal,
    ResourceBudget,
    ResearchAction,
    ResearchDecision,
    objective_from_prompt,
    validate_decision,
)


def _decision(action: ResearchAction, **kw) -> ResearchDecision:
    base = dict(
        decision_id="d1",
        selected_action=action,
        reasoning="test reasoning",
    )
    base.update(kw)
    return ResearchDecision(**base)


class TestObjectiveSpec:
    def test_prompt_to_spec_no_params_required(self):
        spec = objective_from_prompt(
            "Study whether JEPA world models improve long-horizon prediction "
            "in robot manipulation; search literature, form hypotheses, find "
            "counterexamples and verify across tasks.",
            objective_id="obj_1",
            domain="world_models",
            tools=("scinet", "llm"),
        )
        assert spec.objective_id == "obj_1"
        assert "JEPA" in spec.original_prompt
        assert spec.research_domain == "world_models"
        assert spec.available_tools == ("scinet", "llm")
        assert spec.evaluation_contract.sha256
        assert spec.spec_sha256

    def test_frozen_contract_identity(self):
        a = EvaluationContract(primary_metrics=("mse",), thresholds={"mse": 0.1})
        b = EvaluationContract(primary_metrics=("mse",), thresholds={"mse": 0.1})
        assert a.sha256 == b.sha256
        a.assert_same(b)
        c = EvaluationContract(primary_metrics=("mse",), thresholds={"mse": 0.05})
        with pytest.raises(ValueError, match="frozen"):
            a.assert_same(c)

    def test_revision_never_overwrites_original(self):
        spec = objective_from_prompt("original question", objective_id="obj_2")
        original_sha = spec.spec_sha256
        rev = ObjectiveRevisionProposal(
            proposal_id="rev_1",
            original_objective_id="obj_2",
            original_prompt="original question",
            proposed_prompt="revised question",
            rationale="counterexample found",
            parent_version=1,
            proposed_version=2,
        )
        amended = spec.model_copy(update={"revision_history": (rev,)})
        assert amended.original_prompt == "original question"
        assert amended.spec_sha256 == original_sha  # history excluded from identity
        assert amended.revision_history[0].proposed_prompt == "revised question"
        assert rev.status == "PROPOSED"  # never auto-accepted

    def test_revision_version_must_advance(self):
        with pytest.raises(ValueError, match="proposed_version"):
            ObjectiveRevisionProposal(
                proposal_id="rev_bad",
                original_objective_id="obj",
                original_prompt="x",
                proposed_prompt="y",
                parent_version=2,
                proposed_version=2,
            )


class TestResearchDecision:
    def test_all_16_actions_exist(self):
        assert len(ACTIONS) == 16
        for name in ("DISCOVER_QUESTION", "REVIEW_LITERATURE", "FORM_HYPOTHESIS",
                     "FORM_COMPETING_THEORIES", "DESIGN_EXPERIMENT", "RUN_EXPERIMENT",
                     "ANALYZE_RESULTS", "SEARCH_COUNTEREXAMPLE", "ANALYZE_CONFOUNDERS",
                     "REVISE_THEORY", "DISCOVER_NEW_THEORY", "VERIFY_FINDING",
                     "TRANSFER_TO_NEW_DOMAIN", "IMPROVE_RESEARCH_METHOD",
                     "REVISE_OBJECTIVE", "STOP_RESEARCH"):
            assert name in ACTIONS

    def test_action_case_insensitive_alias(self):
        d = _decision("run_experiment")  # type: ignore[arg-type]
        assert d.selected_action is ResearchAction.RUN_EXPERIMENT

    def test_reasoning_is_not_evidence(self):
        d = _decision(ResearchAction.FORM_HYPOTHESIS,
                      reasoning="I am very confident this is true")
        assert d.evidence_references == ()  # no evidence claimed by reasoning

    def test_empty_reference_rejected(self):
        with pytest.raises(ValueError):
            _decision(ResearchAction.ANALYZE_RESULTS,
                      evidence_references=("  ",))


class TestDecisionValidation:
    def setup_method(self):
        self.budget = {"actions": 10, "experiments": 5, "tokens": 99999}
        self.caps = {"llm", "engine", "harness"}
        self.contract_sha = "frozen_sha_123"

    def test_valid_decision_passes(self):
        d = _decision(ResearchAction.FORM_HYPOTHESIS)
        out = validate_decision(
            d, remaining_budget=self.budget,
            available_capabilities=self.caps,
            resolved_evidence_count=0,
            frozen_contract_sha=self.contract_sha,
        )
        assert out is d

    def test_missing_evidence_rejected(self):
        d = _decision(ResearchAction.RUN_EXPERIMENT, evidence_references=("e1",))
        with pytest.raises(DecisionValidationError, match="resolvable evidence"):
            validate_decision(
                d, remaining_budget=self.budget, available_capabilities=self.caps,
                resolved_evidence_count=0, frozen_contract_sha=self.contract_sha)

    def test_budget_exhaustion_rejected(self):
        d = _decision(ResearchAction.RUN_EXPERIMENT)
        with pytest.raises(DecisionValidationError, match="budget experiments"):
            validate_decision(
                d, remaining_budget={"actions": 10, "experiments": 0},
                available_capabilities=self.caps,
                resolved_evidence_count=5, frozen_contract_sha=self.contract_sha)

    def test_unavailable_capability_rejected(self):
        d = _decision(ResearchAction.REVIEW_LITERATURE)
        with pytest.raises(DecisionValidationError, match="literature"):
            validate_decision(
                d, remaining_budget=self.budget, available_capabilities=set(),
                resolved_evidence_count=0, frozen_contract_sha=self.contract_sha)

    def test_llm_cannot_rewrite_scoreboard(self):
        d = _decision(ResearchAction.FORM_HYPOTHESIS,
                      proposed_changes={"thresholds": {"mse": 0.0}})
        with pytest.raises(DecisionValidationError, match="frozen evaluation"):
            validate_decision(
                d, remaining_budget=self.budget, available_capabilities=self.caps,
                resolved_evidence_count=0, frozen_contract_sha=self.contract_sha)

    def test_contract_sha_claim_mismatch_rejected(self):
        d = _decision(ResearchAction.STOP_RESEARCH)
        with pytest.raises(DecisionValidationError, match="frozen evaluation contract"):
            validate_decision(
                d, remaining_budget=self.budget, available_capabilities=self.caps,
                resolved_evidence_count=0, frozen_contract_sha=self.contract_sha,
                contract_sha_claim="attacker_sha")

    def test_objective_revision_is_proposal_only(self):
        d = _decision(ResearchAction.REVISE_OBJECTIVE,
                      proposed_changes={"original_prompt": "hijacked"})
        # Allowed to propose (writes a proposal record), but never mutates the spec.
        out = validate_decision(
            d, remaining_budget=self.budget, available_capabilities=self.caps,
            resolved_evidence_count=1, frozen_contract_sha=self.contract_sha)
        assert out.selected_action is ResearchAction.REVISE_OBJECTIVE


class TestBudget:
    def test_remaining_and_exhausted(self):
        b = ResourceBudget(max_actions=2, max_experiments=1)
        assert b.remaining()["actions"] == 2
        assert not b.exhausted()
        b.used_actions = 2
        b.used_experiments = 1
        assert b.exhausted()


class TestFrozenContractHardening:
    def test_contract_is_immutable(self):
        from pydantic import ValidationError
        c = EvaluationContract(primary_metrics=("mse",), thresholds={"mse": 0.1})
        with pytest.raises((ValidationError, TypeError)):
            c.thresholds = {"mse": 0.0}  # type: ignore[misc]

    def test_nested_proposed_changes_cannot_alter_scoreboard(self):
        d = _decision(
            ResearchAction.FORM_HYPOTHESIS,
            proposed_changes={"harmless": {"nested": {"thresholds": {"mse": 0.0}}}},
        )
        from research_runtime.protocols import DecisionValidationError
        with pytest.raises(DecisionValidationError, match="frozen evaluation"):
            validate_decision(
                d, remaining_budget={"actions": 10},
                available_capabilities=frozenset(),
                resolved_evidence_count=0,
                frozen_contract_sha="sha")

    def test_nested_hidden_test_ids_rejected(self):
        d = _decision(
            ResearchAction.FORM_HYPOTHESIS,
            proposed_changes={"x": [{"hidden_test_case_ids": ["h1"]}]},
        )
        from research_runtime.protocols import DecisionValidationError
        with pytest.raises(DecisionValidationError, match="frozen evaluation"):
            validate_decision(
                d, remaining_budget={"actions": 10},
                available_capabilities=frozenset(),
                resolved_evidence_count=0,
                frozen_contract_sha="sha")
