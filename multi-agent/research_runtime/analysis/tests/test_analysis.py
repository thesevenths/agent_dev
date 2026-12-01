"""Scientific analysis tests: critique must change decisions, not just prose."""
from __future__ import annotations

import json

from research_runtime.analysis import (
    CONFOUNDER_TYPES,
    TheoryRegistry,
    analyze_confounders,
    generate_counterexample,
    revise_theory,
)


def gen_with(payload: dict):
    return lambda prompt: json.dumps(payload)


class TestCounterexample:
    def test_executable_counterexample_parsed(self):
        c = generate_counterexample(
            claim="more epochs improves generalization",
            evidence=("ev1",),
            generate=gen_with({
                "scenario": "same epochs, different capacity",
                "minimal_experiment": "train two models with identical epochs but different width",
                "falsification_condition": "if gains persist at fixed epochs, claim holds",
                "expected_observation": "gain disappears",
                "decision_impact": "REVISE_THEORY",
                "evidence_refs": ["ev1"],
            }),
        )
        assert c is not None
        assert c.minimal_experiment
        assert c.decision_impact == "REVISE_THEORY"

    def test_prose_only_critique_rejected(self):
        c = generate_counterexample(
            claim="X", evidence=(),
            generate=gen_with({"scenario": "maybe there is an issue"}),
        )
        assert c is None  # no executable experiment -> not a counterexample

    def test_invalid_output_rejected(self):
        c = generate_counterexample(
            claim="X", evidence=(), generate=lambda p: "not json")
        assert c is None


class TestConfounders:
    def test_only_known_types_accepted(self):
        out = analyze_confounders(
            experiment_plan="compare A vs B",
            generate=gen_with({"confounders": [
                {"type": "data_leakage", "description": "test set in train",
                 "remedy_experiment": "re-split with holdout", "severity": "HIGH"},
                {"type": "made_up_type", "description": "x", "remedy_experiment": "y"},
            ]}),
        )
        assert len(out) == 1
        assert out[0]["type"] == "data_leakage"
        assert out[0]["remedy_experiment"]

    def test_all_11_types_declared(self):
        assert len(CONFOUNDER_TYPES) == 11
        assert "multiple_comparisons" in CONFOUNDER_TYPES
        assert "random_seed_bias" in CONFOUNDER_TYPES


class TestTheoryRevision:
    def test_versions_never_overwrite(self, tmp_path):
        reg = TheoryRegistry(tmp_path / "theories.jsonl")
        c = generate_counterexample(
            claim="X", evidence=("ev1",),
            generate=gen_with({"minimal_experiment": "run control",
                               "decision_impact": "REVISE_THEORY"}),
        )
        v1 = revise_theory(
            registry=reg, counterexample=c,
            generate=gen_with({"new_theory": "X only under condition Y",
                               "reason": "counterexample", "scope": "small seed"}),
        )
        assert v1.version == 1
        v2 = revise_theory(
            registry=reg, counterexample=c,
            generate=gen_with({"new_theory": "X only under Z", "reason": "new evidence"}),
        )
        assert v2.version == 2
        assert v2.parent_version == 1
        assert len(reg.versions) == 2
        assert reg.versions[0].theory == "X only under condition Y"

    def test_invalid_revision_not_persisted(self, tmp_path):
        reg = TheoryRegistry(tmp_path / "theories.jsonl")
        c = generate_counterexample(
            claim="X", evidence=(),
            generate=gen_with({"minimal_experiment": "run control"}),
        )
        out = revise_theory(
            registry=reg, counterexample=c,
            generate=gen_with({"reason": "no actual new theory"}),
        )
        assert out is None
        assert len(reg.versions) == 0
