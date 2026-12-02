"""Director tests: no-op success is forbidden; real artifacts only."""
from __future__ import annotations

import json

import pytest

from research_runtime.director import (
    ActionResult,
    ActionRuntime,
    DecisionContext,
    MockGenerate,
    ResearchDirector,
    parse_decision,
)
from research_runtime.director.action_handlers import (
    DEFAULT_HANDLERS,
    ActionUnavailableError,
    HandlerContext,
)
from research_runtime.protocols import ResearchAction


def _ctx(**kw) -> DecisionContext:
    base = dict(
        objective_id="obj_1",
        original_prompt="Study JEPA world models",
        available_capabilities=("llm", "engine", "harness", "literature",
                                "experiment_design", "analysis", "target_engine"),
        remaining_budget={"actions": 20, "experiments": 5, "tokens": 50000},
        frozen_contract_sha="frozen_sha",
    )
    base.update(kw)
    return DecisionContext(**base)


def _decision_json(action: str, **kw) -> str:
    return json.dumps({"selected_action": action, "reasoning": "llm chose this", **kw})


class TestDecisionParsing:
    def test_valid_decision_parsed(self):
        out = parse_decision(
            _decision_json("SEARCH_COUNTEREXAMPLE", evidence_references=["e1"]),
            decision_id="d1")
        assert out.parse_ok
        assert out.decision.selected_action.value == "SEARCH_COUNTEREXAMPLE"

    def test_invalid_json_becomes_rejected_stop_not_executed(self):
        out = parse_decision("not json at all", decision_id="d2")
        assert not out.parse_ok
        assert out.decision.execution_status == "REJECTED"
        assert out.decision.runtime_rejection_reason == "invalid_json"

    def test_unknown_action_rejected_not_defaulted(self):
        out = parse_decision(_decision_json("DO_SOMETHING_ELSE"), decision_id="d3")
        assert not out.parse_ok
        assert out.decision.execution_status == "REJECTED"

    def test_prompt_includes_retrieved_context(self):
        mock = MockGenerate([_decision_json("FORM_HYPOTHESIS")])
        d = ResearchDirector(mock, ledger_dir="/tmp/arr_director_test_prompt")
        d.decide(_ctx(memory_excerpts=("mem_single_seed",),
                      evidence_excerpts=("ev_123",)), decision_id="d4")
        assert "mem_single_seed" in mock.prompts[0]
        assert "ev_123" in mock.prompts[0]


class TestHandlerCompleteness:
    """§3.1: every action has a REAL handler; no None fallback."""

    def test_all_16_actions_have_handlers(self):
        assert len(DEFAULT_HANDLERS) == 16
        for a in ResearchAction:
            assert a in DEFAULT_HANDLERS, f"no handler for {a.value}"

    def test_runtime_rejects_missing_handler_map(self, tmp_path):
        mock = MockGenerate([])
        d = ResearchDirector(mock, ledger_dir=tmp_path / "ledger")
        with pytest.raises(RuntimeError, match="no real handler"):
            ActionRuntime(
                capabilities={}, director=d,
                evidence_dir=tmp_path / "evidence",
                remaining_budget=lambda: {"actions": 10},
                frozen_contract_sha="s",
                resolved_evidence_count=lambda: 0,
                overrides={ResearchAction.STOP_RESEARCH: None},  # type: ignore[dict-item]
            )


class TestActionRuntime:
    def setup_method(self):
        self.calls: list[str] = []

        def engine(payload):
            self.calls.append("engine")
            return {"run_id": "r1", "metrics": {"mse": 0.1}}

        def literature(payload):
            self.calls.append("literature")
            return {"citations": [{"id": "ref1"}], "query": "jepa"}

        def analysis(payload):
            self.calls.append("analysis")
            return {"summary": "ok", "supported": True, "limitations": ["n=1"]}

        def harness(payload):
            self.calls.append("harness")
            return {"candidate_sha256": "cand_123"}

        def design(payload):
            self.calls.append("design")
            return {"experiment_spec": {"model": "m1"}}

        self.caps = {"engine": engine, "literature": literature,
                     "analysis": analysis, "harness": harness,
                     "experiment_design": design}
        self.mock = MockGenerate([])

    def _runtime(self, tmp_path, *, capabilities=None,
                 budget=lambda: {"actions": 10, "experiments": 3, "tokens": 99999},
                 evidence_count=lambda: 5, generate=None):
        d = ResearchDirector(self.mock, ledger_dir=tmp_path / "ledger")
        ctx = HandlerContext(
            artifacts_dir=tmp_path / "evidence" / "artifacts",
            capabilities=capabilities if capabilities is not None else self.caps,
            generate=generate,
        )
        return ActionRuntime(
            capabilities=capabilities if capabilities is not None else self.caps,
            director=d, evidence_dir=tmp_path / "evidence",
            remaining_budget=budget, frozen_contract_sha="frozen_sha",
            resolved_evidence_count=evidence_count, handler_context=ctx,
        )

    def test_discover_question_executes_with_real_artifact(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(
            _decision_json("DISCOVER_QUESTION", target_question="new question"),
            decision_id="dq1").decision
        result = rt.execute(d)
        assert result.status == "EXECUTED"
        assert result.payload["result"]["artifact_path"]

    def test_form_hypothesis_without_falsification_is_unavailable(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(
            _decision_json("FORM_HYPOTHESIS", target_question="h"),
            decision_id="fh1").decision
        result = rt.execute(d)
        assert result.status == "ACTION_UNAVAILABLE"
        assert "falsification_condition" in result.reason

    def test_form_hypothesis_with_falsification_executes(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(
            _decision_json("FORM_HYPOTHESIS", target_question="h",
                           falsification_condition="if X then false"),
            decision_id="fh2").decision
        assert rt.execute(d).status == "EXECUTED"

    def test_literature_executes_real_handler(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(_decision_json("REVIEW_LITERATURE"), decision_id="rl1").decision
        result = rt.execute(d)
        assert result.status == "EXECUTED"
        assert self.calls == ["literature"]

    def test_run_experiment_executes_engine(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(_decision_json("RUN_EXPERIMENT"), decision_id="re1").decision
        result = rt.execute(d)
        assert result.status == "EXECUTED"
        assert self.calls == ["engine"]

    def test_analyze_results_requires_structured_analysis(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(_decision_json("ANALYZE_RESULTS"), decision_id="ar1").decision
        assert rt.execute(d).status == "EXECUTED"
        assert self.calls == ["analysis"]

    def test_missing_capability_is_unavailable_not_substituted(self, tmp_path):
        rt = self._runtime(tmp_path, capabilities={})
        d = parse_decision(_decision_json("RUN_EXPERIMENT"), decision_id="d7").decision
        result = rt.execute(d)
        assert result.status == "ACTION_UNAVAILABLE"
        assert "engine" in result.reason
        assert self.calls == []

    def test_no_op_action_cannot_be_executed(self, tmp_path):
        """Directive: a no-op handler must never report EXECUTED."""
        def noop(ctx, decision):
            return {"writes": "hypothesis", "selected_action": "FORM_HYPOTHESIS"}

        d = ResearchDirector(self.mock, ledger_dir=tmp_path / "ledger")
        rt = ActionRuntime(
            capabilities=self.caps, director=d,
            evidence_dir=tmp_path / "evidence",
            remaining_budget=lambda: {"actions": 10, "experiments": 3},
            frozen_contract_sha="frozen_sha", resolved_evidence_count=lambda: 5,
            overrides={ResearchAction.FORM_HYPOTHESIS: noop},
            allow_untrusted_handler_overrides=True,
        )
        dec = parse_decision(
            _decision_json("FORM_HYPOTHESIS", target_question="h",
                           falsification_condition="f"),
            decision_id="noop1").decision
        result = rt.execute(dec)
        assert result.status == "FAILED"  # no artifact path -> FAILED, never EXECUTED

    def test_budget_refusal_recorded_not_disguised(self, tmp_path):
        rt = self._runtime(tmp_path, budget=lambda: {"actions": 10, "experiments": 0})
        d = parse_decision(_decision_json("RUN_EXPERIMENT"), decision_id="d8").decision
        result = rt.execute(d)
        assert result.status == "REJECTED"
        assert "budget" in result.reason

    def test_ledger_records_execution(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(
            _decision_json("FORM_HYPOTHESIS", target_question="h",
                           falsification_condition="f"),
            decision_id="d9").decision
        rt.execute(d)
        lines = (tmp_path / "ledger" / "action_ledger.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        events = [json.loads(x) for x in lines]
        assert any(e["event"] == "execution" and e["status"] == "EXECUTED"
                   for e in events)

    def test_reasoning_is_audit_only_not_data(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(
            _decision_json("DISCOVER_QUESTION", target_question="q",
                           reasoning="trust me"),
            decision_id="d10").decision
        result = rt.execute(d)
        assert "trust me" in result.payload["reasoning_audit_only"]
        assert "trust me" not in json.dumps(result.payload["result"])
