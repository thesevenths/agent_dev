"""Director tests: the LLM chooses actions; runtime executes exactly that action.

No network. Mock LLM scripts prove there is no hidden fixed-stage substitution.
"""
from __future__ import annotations

import json

import pytest

from research_runtime.director import (
    ActionRuntime,
    DecisionContext,
    MockGenerate,
    ResearchDirector,
    parse_decision,
)


def _ctx(**kw) -> DecisionContext:
    base = dict(
        objective_id="obj_1",
        original_prompt="Study JEPA world models for robot manipulation",
        available_capabilities=("llm", "engine", "harness", "literature", "experiment_design"),
        remaining_budget={"actions": 20, "experiments": 5, "tokens": 50000},
        frozen_contract_sha="frozen_sha",
    )
    base.update(kw)
    return DecisionContext(**base)


def _decision_json(action: str, **kw) -> str:
    d = {"selected_action": action, "reasoning": "llm chose this", **kw}
    return json.dumps(d)


class TestDecisionParsing:
    def test_valid_decision_parsed(self):
        out = parse_decision(
            _decision_json("SEARCH_COUNTEREXAMPLE",
                           evidence_references=["e1"],
                           falsification_condition="if X holds, theory fails"),
            decision_id="d1")
        assert out.parse_ok
        assert out.decision.selected_action.value == "SEARCH_COUNTEREXAMPLE"
        assert out.decision.evidence_references == ("e1",)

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
        prompt = mock.prompts[0]
        assert "mem_single_seed" in prompt
        assert "ev_123" in prompt
        assert "frozen_evaluation_contract_sha" in prompt


class TestActionRuntime:
    def setup_method(self):
        self.calls: list[str] = []

        def engine(payload):
            self.calls.append("engine")
            return {"run_id": "r1", "metrics": {"mse": 0.1}}

        def llm(payload):
            self.calls.append("llm")
            return {"counterexample": "case X"}

        self.caps = {"engine": engine, "llm": llm}
        self.mock = MockGenerate([])

    def _runtime(self, tmp_path, *, capabilities=None, budget=lambda: {"actions": 10, "experiments": 3, "tokens": 99999}, evidence_count=lambda: 5):
        d = ResearchDirector(self.mock, ledger_dir=tmp_path / "ledger")
        return ActionRuntime(
            capabilities=capabilities if capabilities is not None else self.caps,
            director=d,
            evidence_dir=tmp_path / "evidence",
            remaining_budget=budget,
            frozen_contract_sha="frozen_sha",
            resolved_evidence_count=evidence_count,
        )

    def test_executes_llm_chosen_engine_action(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(_decision_json("RUN_EXPERIMENT"), decision_id="d5").decision
        result = rt.execute(d)
        assert result.status == "EXECUTED"
        assert self.calls == ["engine"]
        assert result.payload["result"]["run_id"] == "r1"

    def test_executes_llm_chosen_counterexample_action(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(_decision_json("SEARCH_COUNTEREXAMPLE"), decision_id="d6").decision
        result = rt.execute(d)
        assert result.status == "EXECUTED"
        assert self.calls == ["llm"]

    def test_missing_capability_is_unavailable_not_substituted(self, tmp_path):
        rt = self._runtime(tmp_path, capabilities={})
        d = parse_decision(_decision_json("RUN_EXPERIMENT"), decision_id="d7").decision
        result = rt.execute(d)
        assert result.status == "ACTION_UNAVAILABLE"
        assert "engine" in result.reason
        assert self.calls == []  # no hidden fallback to a different action

    def test_budget_refusal_recorded_not_disguised(self, tmp_path):
        rt = self._runtime(tmp_path, budget=lambda: {"actions": 10, "experiments": 0})
        d = parse_decision(_decision_json("RUN_EXPERIMENT"), decision_id="d8").decision
        result = rt.execute(d)
        assert result.status == "REJECTED"
        assert "budget" in result.reason
        assert self.calls == []

    def test_ledger_records_decision_and_execution(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(_decision_json("FORM_HYPOTHESIS"), decision_id="d9").decision
        rt.execute(d)
        lines = (tmp_path / "ledger" / "action_ledger.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        events = [json.loads(x) for x in lines]
        assert any(e["event"] == "execution" and e["status"] == "EXECUTED" for e in events)

    def test_reasoning_never_becomes_evidence_data(self, tmp_path):
        rt = self._runtime(tmp_path)
        d = parse_decision(
            _decision_json("FORM_HYPOTHESIS", reasoning="I believe it is true; trust me"),
            decision_id="d10").decision
        result = rt.execute(d)
        assert "trust me" in result.payload["reasoning_audit_only"]
        assert result.payload["writes"] == "hypothesis"
        assert "I believe" not in json.dumps(result.payload["result"])
