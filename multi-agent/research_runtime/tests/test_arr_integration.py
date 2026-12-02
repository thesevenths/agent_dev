"""End-to-end integration of the 8 new autonomous-research modules.

Mock LLM + no engine: verifies the WIRING and invariants, not scientific claims.
Real LLM/engine E2E is a separate, explicitly-gated test (see README).
"""
from __future__ import annotations

import json

from research_runtime.analysis import TheoryRegistry, generate_counterexample, revise_theory
from research_runtime.autonomous import run_autonomous_research
from research_runtime.director import MockGenerate
from research_runtime.evaluation import (
    build_capability_report,
    evaluate_capability,
)
from research_runtime.memory import (
    EvidenceProvenance,
    KnowledgeItem,
    ResearchMemoryStore,
)
from research_runtime.models import ModelModule, ModelSpec, validate_architecture
from research_runtime.protocols import ResourceBudget
from research_runtime.rsi import CampaignConfig, run_recursive_harness_rsi_campaign


def _act(action: str, **kw):
    return json.dumps({"selected_action": action, "reasoning": "mock", **kw})


class TestAutonomousResearchIntegration:
    def test_full_chain_with_mock_llm(self, tmp_path):
        from research_runtime.evidence_hash import canonical_bytes, seal_with_hash
        ev_dir = tmp_path / "run" / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        rec = seal_with_hash(
            {"decision_id": "prior", "writes": "experiment_result",
             "result": {"metrics": {"mse": 0.1}}})
        (ev_dir / "ev_prior.json").write_bytes(canonical_bytes(rec))

        gen = MockGenerate([
            _act("DISCOVER_QUESTION", target_question="does structure matter?"),
            _act("FORM_HYPOTHESIS", target_question="more capacity helps",
                 falsification_condition="control at fixed epochs shows no gain"),
            _act("SEARCH_COUNTEREXAMPLE", target_question="capacity helps",
                 evidence_references=["ev_prior"]),
            json.dumps({"scenario": "fixed-epoch control",
                        "minimal_experiment": "width sweep at fixed epochs",
                        "decision_impact": "REVISE_THEORY"}),
            _act("STOP_RESEARCH"),
        ])
        result = run_autonomous_research(
            "Investigate capacity effects in world models",
            generate=gen, workdir=tmp_path / "run",
            budget=ResourceBudget(max_actions=10),
            options={"objective_id": "integ_1", "handler_overrides": {},
                     "capabilities": {"engine": lambda d: {
                         "status": "COMPLETED", "run_id": "ce_i",
                         "baseline": 0.9, "primary_metric": "mse",
                         "metric_direction": "lower", "metrics": {"mse": 0.95}}}},
        )
        assert result.stopped_by_llm
        assert result.state.current_question == "does structure matter?"
        assert result.state.hypotheses == ["more capacity helps"]
        assert result.state.counterexamples == ["fixed-epoch control"]
        assert result.evaluation["verdict"] == "INCONCLUSIVE"

    def test_counterexample_feeds_theory_revision(self, tmp_path):
        reg = TheoryRegistry(tmp_path / "theories.jsonl")
        c = generate_counterexample(
            claim="capacity helps", evidence=("ev1",),
            generate=lambda p: json.dumps({
                "minimal_experiment": "fixed-epoch width sweep",
                "decision_impact": "REVISE_THEORY", "evidence_refs": ["ev1"]}),
        )
        v = revise_theory(
            registry=reg, counterexample=c,
            generate=lambda p: json.dumps({
                "new_theory": "capacity helps only at fixed compute",
                "reason": "counterexample ev1"}),
        )
        assert v.version == 1
        assert "fixed compute" in v.theory


class TestMemoryAndEvaluationIntegration:
    def test_memory_provenance_gates_report(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        prov = EvidenceProvenance(
            evidence_id="ev1", experiment_id="exp1",
            raw_data_hash="h", configuration_hash="c", evaluation_version="v1")
        store.add(KnowledgeItem(
            item_id="f1", entity_kind="ScientificFinding",
            claim="method works", origin="EXPERIMENT",
            state="SUPPORTED", provenance=prov,
            validator_evidence_sha="c" * 64,
            validation_receipt={
                "item_id": "f1", "target_state": "SUPPORTED",
                "manifest_sha256": "a" * 64, "validation_rule_sha256": "b" * 64,
                "verifier_id": "EvidenceValidator", "fact_sha256": "c" * 64,
            }))
        assert store.retrieve()[0].state == "SUPPORTED"

        # Even with grounded memory, no independent review -> science stays INCONCLUSIVE
        report = build_capability_report([
            evaluate_capability("ENGINEERING_COMPLETE", verdict="PASS",
                                evidence_refs=("pytest",)),
        ], output_dir=tmp_path)
        assert report["summary"]["ENGINEERING_COMPLETE"] == "PASS"
        assert report["summary"]["RESEARCH_MEMORY_VALIDATED"] == "INCONCLUSIVE"


class TestModelSpecIntegration:
    def test_llm_composed_structure_passes_schema_not_science(self):
        spec = ModelSpec(
            modules=(
                ModelModule(module_id="enc", kind="Encoder",
                            params={"hidden_dim": 32}),
                ModelModule(module_id="pred", kind="JEPAPredictor",
                            params={"hidden_dim": 16}),
            ),
            connections=({"from_module": "enc", "to_module": "pred"},),
        )
        report = validate_architecture(spec)
        assert report["architecturally_legal"]
        assert report["verdict"] == "NOT_EVALUATED"


class TestRSIIntegration:
    def test_campaign_feeds_honest_report(self, tmp_path):
        rsi = run_recursive_harness_rsi_campaign(
            root=tmp_path,
            config=CampaignConfig(generations=3, seeds=(1, 2, 3)),
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}],
            promotion_tasks=[{"id": "p1"}],
            hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}],
            evaluator=lambda tasks, h, seed: h.get("score", 0.5),
            improver=None,
        )
        report = build_capability_report([
            evaluate_capability(
                "RECURSIVE_HARNESS_IMPROVEMENT_VALIDATED",
                verdict="INCONCLUSIVE",
                reason="engineering RSI campaign ran; no independent science review"),
        ], output_dir=tmp_path)
        assert rsi.verdicts["SCIENTIFIC_FINDING"] == "INCONCLUSIVE"
        assert report["summary"]["RECURSIVE_HARNESS_IMPROVEMENT_VALIDATED"] == "INCONCLUSIVE"
