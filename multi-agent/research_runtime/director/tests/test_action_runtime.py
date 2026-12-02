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
        )
        d = ResearchDecision(
            decision_id="noop1", objective_id="o",
            selected_action=ResearchAction.RUN_EXPERIMENT,
            reasoning="attempt", target_question="q")
        result = runtime.execute(d)
        assert result.status == "FAILED"
        assert "no-op EXECUTED" in result.reason
