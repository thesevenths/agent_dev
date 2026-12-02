"""Discovery flow tests: real multi-candidate, dedup, falsifiability, discrimination."""
from __future__ import annotations

import json

import pytest

from research_runtime.discovery_engine import (
    build_competing_theories,
    build_hypotheses,
    discover_questions,
)
from research_runtime.discovery_engine.question_discovery import DiscoveredQuestion


def gen(payload):
    return lambda prompt: json.dumps(payload)


class TestQuestionDiscovery:
    def _ctx(self):
        return dict(
            original_prompt="find gaps in world models",
            objective_id="obj1",
            literature=[{"id": "ref1", "claim": "JEPA helps short horizon"}],
            memory_context=[{"id": "mem1", "claim": "seed variance matters"}],
            existing_questions=["Does JEPA improve accuracy?"],
            theory_claims=["more capacity helps"],
            conflicting_evidence=[{"claim_a": "A", "claim_b": "not A",
                                   "evidence_a": "ref1", "evidence_b": "mem1"}],
        )

    def test_multiple_candidates_dedup_and_rank(self):
        g = gen({"questions": [
            {"question": "Does JEPA improve accuracy?", "research_gap": "none",
             "scientific_value": 0.9, "falsifiability": 0.9,
             "feasibility": 0.9, "expected_information_gain": 0.9},
            {"question": "Does latent prediction help long horizon control?",
             "research_gap": "long horizon untested", "prior_work_refs": ["ref1"],
             "scientific_value": 0.8, "falsifiability": 0.8,
             "feasibility": 0.7, "expected_information_gain": 0.8},
            {"question": "Can seed variance explain JEPA gains?",
             "research_gap": "confound", "prior_work_refs": ["mem1"],
             "scientific_value": 0.7, "falsifiability": 0.8,
             "feasibility": 0.8, "expected_information_gain": 0.7},
        ]})
        r = discover_questions(**self._ctx(), generate=g)
        assert len(r.candidates) == 2
        assert r.duplicates_rejected  # existing near-duplicate removed
        assert r.conflicts_detected
        assert len(r.selected_question_ids) == 2
        assert "ref1" in r.candidates[0].prior_work_refs or \
               any("ref1" in c.prior_work_refs for c in r.candidates)
        assert r.context_snapshot_sha

    def test_no_context_raises(self):
        with pytest.raises(ValueError, match="literature or memory"):
            discover_questions(
                original_prompt="x", objective_id="o",
                literature=[], memory_context=[], existing_questions=[],
                theory_claims=[], conflicting_evidence=[], generate=gen({}))

    def test_invented_refs_filtered(self):
        g = gen({"questions": [
            {"question": "Question one about JEPA?", "prior_work_refs": ["FAKE"],
             "scientific_value": 0.8, "falsifiability": 0.8,
             "feasibility": 0.8, "expected_information_gain": 0.8},
            {"question": "Question two about seeds?", "prior_work_refs": ["ref1"],
             "scientific_value": 0.8, "falsifiability": 0.8,
             "feasibility": 0.8, "expected_information_gain": 0.8},
        ]})
        r = discover_questions(**self._ctx(), generate=g)
        assert all("FAKE" not in c.prior_work_refs for c in r.candidates)


class TestHypothesis:
    def test_unfalsifiable_hypothesis_rejected(self):
        g = gen({"hypotheses": [{
            "claim": "the universe isTable mysterious",
            "dependent_variables": ["mystery"],
            "predicted_relationship": "", "expected_observation": "",
            "falsification_condition": "", "measurable_threshold": "",
        }]})
        with pytest.raises(ValueError, match="testable hypotheses"):
            build_hypotheses(question_id="q1", question="q?", context={},
                             generate=g)

    def test_structured_hypothesis_accepted(self):
        g = gen({"hypotheses": [{
            "claim": "more capacity improves long-horizon MSE",
            "independent_variables": ["width"],
            "dependent_variables": ["latent_mse"],
            "predicted_relationship": "negative",
            "expected_observation": "MSE decreases as width grows",
            "falsification_condition": "MSE does not change with width",
            "measurable_threshold": "delta >= 0.05",
            "assumptions": ["fixed data"], "applicability_scope": ["pendulum"],
            "evidence_refs": ["ref1"],
        }]})
        specs = build_hypotheses(question_id="q1", question="q?", context={},
                                 generate=g)
        assert len(specs) == 1
        assert specs[0].is_testable()
        assert specs[0].measurable_threshold == "delta >= 0.05"


class TestCompetingTheories:
    def test_identical_predictions_rejected(self):
        def p(direction):
            return [{"name": "T", "mechanism": "m", "variables": ["x"],
                     "applicability_scope": ["s"],
                     "predictions": [{"condition": "c1", "variable": "x",
                                      "direction": direction, "magnitude": "big"}],
                     "evidence_refs": []}]
        g = gen({"theories": p("increase") + p("increase")})
        with pytest.raises(ValueError, match="not distinguishable"):
            build_competing_theories(question_id="q", question="q?", context={},
                                     generate=g)

    def test_distinct_predictions_produce_discriminating_experiment(self):
        def t(name, direction):
            return {"name": name, "mechanism": "m_" + name, "variables": ["x"],
                    "applicability_scope": ["s"],
                    "predictions": [{"condition": "c1", "variable": "x",
                                     "direction": direction, "magnitude": "big"}],
                    "evidence_refs": []}
        g = gen({"theories": [t("A", "increase"), t("B", "decrease")],
                 "discriminating_experiment": {"condition": "c1", "variable": "x",
                                               "rationale": "opposite directions"}})
        theories, disc = build_competing_theories(
            question_id="q", question="q?", context={}, generate=g)
        assert len(theories) == 2
        assert disc.is_discriminating()
        assert set(disc.competing_predictions.values()) == {"increase", "decrease"}
