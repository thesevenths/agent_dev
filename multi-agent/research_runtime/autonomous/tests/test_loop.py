"""Autonomous loop tests: LLM chooses actions; no-op never succeeded."""
from __future__ import annotations

import json

from research_runtime.autonomous import (
    LegacyMemoryReader,
    resolve_evidence_references,
    run_autonomous_research,
)
from research_runtime.director import MockGenerate
from research_runtime.memory import ResearchMemoryStore
from research_runtime.protocols import ResourceBudget


def act(action: str, **kw) -> str:
    return json.dumps({"selected_action": action, "reasoning": "llm chose", **kw})


def _hyp(q: str) -> str:
    return act("FORM_HYPOTHESIS", target_question=q,
               falsification_condition="if control shows no gain, refuted")


class TestActionChoice:
    def test_llm_can_repeat_same_action(self, tmp_path):
        gen = MockGenerate([_hyp("h1"), _hyp("h2"), act("STOP_RESEARCH")])
        r = run_autonomous_research(
            "Explore JEPA world models", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=10, max_experiments=0),
        )
        assert r.stopped_by_llm
        assert r.state.hypotheses == ["h1", "h2"]
        assert r.turns == 3
        assert len(gen.prompts) == 3

    def test_llm_can_skip_straight_to_stop(self, tmp_path):
        gen = MockGenerate([act("STOP_RESEARCH")])
        r = run_autonomous_research(
            "Do nothing", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=10),
        )
        assert r.stopped_by_llm
        assert r.turns == 1
        assert r.state.decision_history == ["t1:STOP_RESEARCH:EXECUTED"]

    def test_budget_exhaustion_stops_loop(self, tmp_path):
        gen = MockGenerate([_hyp("h") for _ in range(5)])
        r = run_autonomous_research(
            "Run until budget out", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=2, max_experiments=0),
        )
        assert r.budget_exhausted
        assert r.turns == 2
        assert not r.stopped_by_llm

    def test_invalid_llm_output_recorded_not_executed(self, tmp_path):
        gen = MockGenerate(["this is not json", act("STOP_RESEARCH")])
        r = run_autonomous_research(
            "bad output", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
        )
        assert r.stopped_by_llm
        ledger = (tmp_path / "ledger" / "action_ledger.jsonl").read_text(
            encoding="utf-8")
        assert "invalid_json" in ledger or "REJECTED" in ledger


class TestRealExecutionAndMemory:
    def test_noop_hypothesis_not_recorded_in_state(self, tmp_path):
        gen = MockGenerate([
            act("FORM_HYPOTHESIS", target_question="h"),  # missing falsification
            act("STOP_RESEARCH"),
        ])
        r = run_autonomous_research(
            "unfalsifiable", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
        )
        assert r.state.hypotheses == []
        assert any("ACTION_UNAVAILABLE" in f for f in r.state.failures)

    def test_scientific_analysis_feeds_next_decision(self, tmp_path):
        # Provide a real, resolvable evidence record first (counterexample
        # requires evidence; file count alone is not resolution).
        ev = tmp_path / "evidence" / "ev_prior.json"
        ev.parent.mkdir(parents=True, exist_ok=True)
        rec = {"decision_id": "prior", "writes": "experiment_result",
               "result": {"metrics": {"mse": 0.1}}}
        from research_runtime.evidence_hash import seal_with_hash
        rec = seal_with_hash(rec)
        ev.write_text(json.dumps(rec), encoding="utf-8")

        gen = MockGenerate([
            act("SEARCH_COUNTEREXAMPLE", target_question="theory X",
                evidence_references=["ev_prior"]),
            json.dumps({
                "scenario": "fixed-epoch control",
                "minimal_experiment": "run control at fixed epochs",
                "falsification_condition": "if gain persists, refuted",
                "decision_impact": "REVISE_THEORY",
            }),
            act("STOP_RESEARCH"),
        ])
        r = run_autonomous_research(
            "counterexample test", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
        )
        assert r.stopped_by_llm
        assert r.state.counterexamples
        assert any(x["kind"] == "counterexample" for x in r.state.analysis_results)
        # The NEXT decision prompt must contain the real analysis result.
        assert any("scientific_analysis" in p and "fixed-epoch control" in p
                   for p in gen.prompts)

    def test_research_memory_store_is_single_writer(self, tmp_path):
        gen = MockGenerate([_hyp("h1"), act("STOP_RESEARCH")])
        r = run_autonomous_research(
            "memory", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
        )
        assert r.stopped_by_llm
        mem = ResearchMemoryStore(tmp_path / "research_memory.jsonl")
        assert len(mem.all()) >= 1
        assert not (tmp_path / "memory.jsonl").exists()  # no parallel writer

    def test_evidence_and_budget_persist(self, tmp_path):
        gen = MockGenerate([_hyp("h1"), act("STOP_RESEARCH")])
        r = run_autonomous_research("keep records", generate=gen, workdir=tmp_path)
        assert (tmp_path / "evidence").exists()
        assert (tmp_path / "ledger" / "action_ledger.jsonl").exists()
        assert (tmp_path / "budget_ledger.jsonl").exists()
        assert len(r.budget_ledger) == 2
        assert r.evaluation["verdict"] == "INCONCLUSIVE"


class TestEvidenceResolution:
    def test_missing_ref_is_unresolved(self, tmp_path):
        resolved, issues = resolve_evidence_references(
            ("nonexistent",), evidence_dir=tmp_path)
        assert resolved == []
        assert issues and issues[0].reason == "evidence file does not exist"

    def test_hash_mismatch_detected(self, tmp_path):
        p = tmp_path / "ev1.json"
        p.write_text(json.dumps({"decision_id": "d1",
                                 "evidence_sha256": "wrong"}),
                     encoding="utf-8")
        resolved, issues = resolve_evidence_references(("ev1",), evidence_dir=tmp_path)
        assert resolved == []
        assert "hash mismatch" in issues[0].reason

    def test_valid_evidence_resolved(self, tmp_path):
        rec = {"decision_id": "d1", "writes": "experiment_result",
               "result": {"metrics": {"mse": 0.1}}}
        from research_runtime.evidence_hash import seal_with_hash
        rec = seal_with_hash(rec)
        (tmp_path / "ev2.json").write_text(json.dumps(rec), encoding="utf-8")
        resolved, issues = resolve_evidence_references(("ev2",), evidence_dir=tmp_path)
        assert len(resolved) == 1
        assert issues == []


class TestEvidenceHashClosedLoop:
    def test_runtime_written_evidence_is_verifiable(self, tmp_path):
        """Writer and reader must agree on the hash; no silent skip."""
        from research_runtime.director import MockGenerate, ResearchDirector, parse_decision, ActionRuntime
        from research_runtime.director.action_handlers import HandlerContext

        mock = MockGenerate([])
        d = ResearchDirector(mock, ledger_dir=tmp_path / "ledger")
        ev_dir = tmp_path / "evidence"
        engines = {"engine": lambda p: {"run_id": "r1",
                                        "metrics": {"mse": 0.1}}}
        rt = ActionRuntime(
            capabilities=engines, director=d, evidence_dir=ev_dir,
            remaining_budget=lambda: {"actions": 10, "experiments": 3},
            frozen_contract_sha="s", resolved_evidence_count=lambda: 1,
            handler_context=HandlerContext(artifacts_dir=ev_dir / "artifacts",
                                           capabilities=engines),
        )
        dec = parse_decision(
            act("RUN_EXPERIMENT", target_question="real experiment"),
            decision_id="loop_dq1").decision
        result = rt.execute(dec)
        assert result.status == "EXECUTED"

        # Read back from DISK (not the in-memory dict) and resolve by id.
        raw = (ev_dir / "loop_dq1.json").read_text(encoding="utf-8")
        from research_runtime.evidence_hash import HASH_FIELD
        assert HASH_FIELD in raw  # the hash must be persisted
        resolved, issues = resolve_evidence_references(("loop_dq1",),
                                                       evidence_dir=ev_dir)
        assert len(resolved) == 1
        assert issues == []

    def test_tampered_evidence_is_rejected(self, tmp_path):
        from research_runtime.evidence_hash import seal_with_hash
        rec = seal_with_hash({"decision_id": "d1",
                              "writes": "experiment_result",
                              "result": {"metrics": {"mse": 0.1}}})
        rec["result"]["x"] = 999  # tamper after sealing
        (tmp_path / "ev.json").write_text(json.dumps(rec), encoding="utf-8")
        resolved, issues = resolve_evidence_references(("ev",), evidence_dir=tmp_path)
        assert resolved == []
        assert any("hash mismatch" in i.reason for i in issues)


class TestThirdRoundBugRegressions:
    def test_invalid_llm_output_is_not_executed_as_stop(self, tmp_path):
        gen = MockGenerate(["THIS IS NOT JSON",
                            act("FORM_HYPOTHESIS", target_question="h",
                                falsification_condition="f"),
                            act("STOP_RESEARCH")])
        r = run_autonomous_research(
            "bad output", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5))
        # The rejected fallback must NOT become an executed STOP.
        assert r.turns == 3
        assert r.state.decision_history[0] == "t1:STOP_RESEARCH:REJECTED"
        assert r.state.decision_history[1].startswith("t2:FORM_HYPOTHESIS:")
        assert r.stopped_by_llm  # eventual legitimate STOP

    def test_resume_does_not_overwrite_sealed_evidence(self, tmp_path):
        def gen_factory(q):
            return MockGenerate([act("DISCOVER_QUESTION", target_question=q),
                                 act("STOP_RESEARCH")])
        from research_runtime.evidence_hash import HASH_FIELD
        r1 = run_autonomous_research(
            "first", generate=gen_factory("FIRST_RUN"),
            workdir=tmp_path, budget=ResourceBudget(max_actions=5))
        assert r1.stopped_by_llm
        first = (tmp_path / "evidence" / "dec_0000.json").read_text(
            encoding="utf-8")
        # Simulate resume by appending a ledger row with turn=2 but no new budget.
        ledger = tmp_path / "budget_ledger.jsonl"
        import json as _json
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(_json.dumps({"turn": 2, "used_actions": 0,
                                  "used_experiments": 0}) + "\n")
        r2 = run_autonomous_research(
            "first", generate=gen_factory("SECOND_RUN_OVERWRITE"),
            workdir=tmp_path, budget=ResourceBudget(max_actions=5))
        # Global decision ids continue (dec_0002+), so dec_0000 is untouched.
        assert (tmp_path / "evidence" / "dec_0002.json").exists()
        after = (tmp_path / "evidence" / "dec_0000.json").read_text(
            encoding="utf-8")
        assert first == after  # original sealed evidence untouched
