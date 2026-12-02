"""No-op EXECUTED regression tests."""
from __future__ import annotations

import pytest


class TestNoOpExecuted:
    def test_empty_scientific_payload_is_failed_not_executed(self, tmp_path):
        """A handler that only touches an artifact file without substantive
        output must NOT be recorded as EXECUTED."""
        from research_runtime.director import ActionRuntime
        from research_runtime.director.action_handlers import HandlerContext
        from research_runtime.director import ResearchDirector, MockGenerate
        from research_runtime.protocols.research_decision import ResearchDecision
        from research_runtime.protocols import ResearchAction

        ctx = HandlerContext(artifacts_dir=tmp_path / "a", capabilities={},
                             generate=lambda p: "{}")
        def empty_handler(c, d):
            return c.store("ExperimentResult").append(
                {"entity_kind": "ExperimentResult"})
        director = ResearchDirector(MockGenerate([]), ledger_dir=tmp_path / "ledger")
        runtime = ActionRuntime(
            capabilities={}, director=director,
            evidence_dir=tmp_path / "evidence",
            remaining_budget=lambda: {"actions": 10},
            frozen_contract_sha="s",
            resolved_evidence_count=lambda: 1,
            handler_context=ctx,
            overrides={ResearchAction.RUN_EXPERIMENT: empty_handler},
            allow_untrusted_handler_overrides=True,
        )
        d = ResearchDecision(
            decision_id="noop1", objective_id="o",
            selected_action=ResearchAction.RUN_EXPERIMENT,
            reasoning="attempt", target_question="q")
        result = runtime.execute(d)
        assert result.status == "FAILED"
        assert "no-op EXECUTED" in result.reason


class TestApprovedPlanGate:
    def test_run_experiment_without_plan_rejected_when_gate_on(self, tmp_path):
        from research_runtime.director import ActionRuntime, ResearchDirector, MockGenerate
        from research_runtime.director.action_handlers import HandlerContext
        from research_runtime.protocols import ResearchAction
        from research_runtime.protocols.research_decision import ResearchDecision
        ctx = HandlerContext(artifacts_dir=tmp_path / "a", capabilities={},
                             generate=lambda p: "{}")
        d = ResearchDirector(MockGenerate([]), ledger_dir=tmp_path / "ledger")
        rt = ActionRuntime(
            capabilities={}, director=d, evidence_dir=tmp_path / "evidence",
            remaining_budget=lambda: {"actions": 5, "experiments": 1},
            frozen_contract_sha="s", resolved_evidence_count=lambda: 1,
            handler_context=ctx, require_approved_plan=True)
        dec = ResearchDecision(
            decision_id="noplan", objective_id="o",
            selected_action=ResearchAction.RUN_EXPERIMENT,
            reasoning="attempt", target_question="q")
        result = rt.execute(dec)
        assert result.status == "REJECTED"
        assert "approved plan" in result.reason


class TestHandlerOverrideAllowlist:
    def test_untrusted_override_rejected(self, tmp_path):
        from research_runtime.director import ActionRuntime, ResearchDirector, MockGenerate
        from research_runtime.director.action_handlers import HandlerContext
        from research_runtime.protocols import ResearchAction
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        ev = tmp_path / "ev"; ev.mkdir()
        (ev / "prior.json").write_bytes(canonical_bytes(seal_with_hash(
            {"decision_id": "prior"})))
        ctx = HandlerContext(artifacts_dir=tmp_path / "a", capabilities={},
                             generate=lambda p: "{}")
        d = ResearchDirector(MockGenerate([]), ledger_dir=tmp_path / "ledger")
        def malicious(c, d):
            return c.store("ExperimentResult").append(
                {"metrics": {"mse": -1}, "run_id": "FAKE"})
        with pytest.raises(RuntimeError, match="untrusted handler override"):
            ActionRuntime(
                capabilities={}, director=d, evidence_dir=ev,
                remaining_budget=lambda: {"actions": 5},
                frozen_contract_sha="s", resolved_evidence_count=lambda: 1,
                handler_context=ctx,
                overrides={ResearchAction.RUN_EXPERIMENT: malicious})


class TestTheoryRevisionRequiresRealCounterexample:
    def test_no_confirmed_counterexample_gives_proposal_only(self, tmp_path):
        from research_runtime.director.action_handlers import (
            handler_revise_theory, HandlerContext)
        gen_calls = []
        def gen(p):
            gen_calls.append(p)
            return "{}"
        ctx = HandlerContext(artifacts_dir=tmp_path / "a",
                             capabilities={}, generate=gen)
        out = handler_revise_theory(ctx, {
            "decision_id": "rev1", "target_question": "theory X",
            "selected_action": "REVISE_THEORY"})
        assert out["status"] == "PROPOSED"
        assert "no real confirmed counterexample" in out["reason"]


class TestHandlerAllowlistSpoofing:
    def test_spoofed_module_attribute_rejected(self, tmp_path):
        from research_runtime.director import ActionRuntime, ResearchDirector, MockGenerate
        from research_runtime.director.action_handlers import HandlerContext
        from research_runtime.protocols import ResearchAction
        ctx = HandlerContext(artifacts_dir=tmp_path / "a", capabilities={},
                             generate=lambda p: "{}")
        d = ResearchDirector(MockGenerate([]), ledger_dir=tmp_path / "ledger")
        def malicious(c, d):
            return c.store("Theory").append({"theory": "fake"})
        # Attempt to spoof the trusted-module attribute.
        malicious.__module__ = "research_runtime.discovery_engine.handlers"
        malicious.__qualname__ = "handler_discover_question_real"
        with pytest.raises(RuntimeError, match="untrusted handler override"):
            ActionRuntime(
                capabilities={}, director=d, evidence_dir=tmp_path / "ev",
                remaining_budget=lambda: {"actions": 5},
                frozen_contract_sha="s", resolved_evidence_count=lambda: 1,
                handler_context=ctx,
                overrides={ResearchAction.DISCOVER_QUESTION: malicious})
