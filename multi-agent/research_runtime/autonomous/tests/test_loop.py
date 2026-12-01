"""Autonomous loop tests: no fixed stage pipeline; LLM chooses every action."""
from __future__ import annotations

import json

from research_runtime.autonomous import ResearchMemory, run_autonomous_research
from research_runtime.director import MockGenerate
from research_runtime.protocols import ResourceBudget


def act(action: str, **kw) -> str:
    return json.dumps({"selected_action": action, "reasoning": "llm chose", **kw})


def test_llm_can_repeat_same_action(tmp_path):
    gen = MockGenerate([
        act("FORM_HYPOTHESIS", target_question="h1"),
        act("FORM_HYPOTHESIS", target_question="h2"),
        act("STOP_RESEARCH"),
    ])
    r = run_autonomous_research(
        "Explore JEPA world models", generate=gen, workdir=tmp_path,
        budget=ResourceBudget(max_actions=10, max_experiments=0),
    )
    assert r.stopped_by_llm
    assert r.state.hypotheses == ["h1", "h2"]  # repeated action, not forced to next stage
    assert r.turns == 3
    assert len(gen.prompts) == 3  # decide called each turn


def test_llm_can_skip_straight_to_stop(tmp_path):
    gen = MockGenerate([act("STOP_RESEARCH")])
    r = run_autonomous_research(
        "Do nothing", generate=gen, workdir=tmp_path,
        budget=ResourceBudget(max_actions=10),
    )
    assert r.stopped_by_llm
    assert r.turns == 1
    assert r.state.decision_history == ["t1:STOP_RESEARCH"]


def test_llm_can_abandon_after_counterexample(tmp_path):
    gen = MockGenerate([
        act("FORM_HYPOTHESIS", target_question="initial theory"),
        act("SEARCH_COUNTEREXAMPLE", expected_observation="find one",
            falsification_condition="X contradicts theory"),
        act("REVISE_THEORY", target_question="revised theory"),
        act("STOP_RESEARCH"),
    ])
    caps = {"llm": lambda p: {"counterexample": "case X"}}
    r = run_autonomous_research(
        "Test theory with counterexample", generate=gen, workdir=tmp_path,
        budget=ResourceBudget(max_actions=10), options={"capabilities": caps},
    )
    assert r.stopped_by_llm
    assert "case X" in str(r.state.counterexamples)
    assert r.state.theories == ["revised theory"]


def test_budget_exhaustion_stops_loop(tmp_path):
    gen = MockGenerate([act("FORM_HYPOTHESIS") for _ in range(5)])
    r = run_autonomous_research(
        "Run until budget out", generate=gen, workdir=tmp_path,
        budget=ResourceBudget(max_actions=2, max_experiments=0),
    )
    assert r.budget_exhausted
    assert r.turns == 2
    assert not r.stopped_by_llm  # budget stopped it, not an LLM verdict


def test_evidence_and_memory_persist_to_disk(tmp_path):
    gen = MockGenerate([
        act("FORM_HYPOTHESIS", target_question="h1"),
        act("STOP_RESEARCH"),
    ])
    r = run_autonomous_research("keep records", generate=gen, workdir=tmp_path)
    assert (tmp_path / "memory.jsonl").exists()
    assert (tmp_path / "ledger" / "action_ledger.jsonl").exists()
    assert len(list((tmp_path / "evidence").glob("*.json"))) >= 1
    assert r.evaluation["verdict"] == "INCONCLUSIVE"  # no fake science pass


def test_invalid_llm_output_recorded_not_executed(tmp_path):
    gen = MockGenerate(["this is not json", act("STOP_RESEARCH")])
    r = run_autonomous_research(
        "bad output", generate=gen, workdir=tmp_path,
        budget=ResourceBudget(max_actions=5),
    )
    assert r.stopped_by_llm
    ledger = (tmp_path / "ledger" / "action_ledger.jsonl").read_text(
        encoding="utf-8")
    assert "invalid_json" in ledger or "REJECTED" in ledger
