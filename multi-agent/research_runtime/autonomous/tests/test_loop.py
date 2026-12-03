"""Autonomous loop tests: LLM chooses actions; no-op never succeeded."""
from __future__ import annotations

import json

from research_runtime.autonomous.loop import _sha

import pytest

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
            options={"handler_overrides": {}},  # loop-semantics test, not discovery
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
            options={"capabilities": {"engine": lambda d: {
                "status": "COMPLETED", "run_id": "ce1", "baseline": 0.9,
                "primary_metric": "mse", "metric_direction": "lower",
                "metrics": {"mse": 0.95}}}},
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
            workdir=tmp_path, budget=ResourceBudget(max_actions=5),
            options={"handler_overrides": {}})
        assert r1.stopped_by_llm
        first = (tmp_path / "evidence" / "dec_0000.json").read_text(
            encoding="utf-8")
        # Resume with the intact sealed ledger from run #1 (no manual edit:
        # uns ealed rows are now correctly rejected as tampering).
        r2 = run_autonomous_research(
            "first", generate=gen_factory("SECOND_RUN_OVERWRITE"),
            workdir=tmp_path, budget=ResourceBudget(max_actions=5),
            options={"handler_overrides": {}})
        # Global decision ids continue (dec_0002+), so dec_0000 is untouched.
        assert (tmp_path / "evidence" / "dec_0002.json").exists()
        after = (tmp_path / "evidence" / "dec_0000.json").read_text(
            encoding="utf-8")
        assert first == after  # original sealed evidence untouched


class TestDiscoveryWiredIntoLoop:
    def test_discover_question_uses_real_flow_in_production(self, tmp_path):
        """DISCOVER_QUESTION must produce a full report, not save LLM text."""
        questions_payload = json.dumps({"questions": [
            {"question": "Does latent prediction improve long horizon control?",
             "research_gap": "untested long horizon",
             "scientific_value": 0.8, "falsifiability": 0.8,
             "feasibility": 0.8, "expected_information_gain": 0.8},
            {"question": "Can seed variance explain JEPA gains?",
             "research_gap": "confounder", "scientific_value": 0.7,
             "falsifiability": 0.7, "feasibility": 0.7,
             "expected_information_gain": 0.7},
        ]})
        gen = MockGenerate([
            act("DISCOVER_QUESTION", target_question="find gaps"),
            questions_payload,
            act("STOP_RESEARCH"),
        ])
        lit = {"literature": lambda d: {"citations": [
            {"id": "ref1", "claim": "JEPA helps short horizon"}]}}
        r = run_autonomous_research(
            "find gaps", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"capabilities": lit, "disable_plan_gate": True, "objective_id": "disc_obj"},
        )
        assert r.stopped_by_llm
        artifacts = list((tmp_path / "evidence" / "artifacts").glob(
            "questiondiscoveryreport.jsonl"))
        assert artifacts, "no QuestionDiscoveryReport produced"
        line = json.loads(artifacts[0].read_text(encoding="utf-8").strip())
        assert len(line["report"]["candidates"]) == 2
        assert line["report"]["context_sources"] == ["literature"]

    def test_no_context_discover_is_unavailable(self, tmp_path):
        gen = MockGenerate([act("DISCOVER_QUESTION", target_question="x"),
                            act("STOP_RESEARCH")])
        r = run_autonomous_research(
            "x", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"disable_plan_gate": True, "objective_id": "noctx"},
        )
        assert r.stopped_by_llm
        assert any("ACTION_UNAVAILABLE" in f for f in r.state.failures)
        assert not list((tmp_path / "evidence" / "artifacts").glob(
            "questiondiscoveryreport.jsonl"))


class TestEvidenceMemoryWiredIntoLoop:
    def test_experiment_fact_enters_memory(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_EXECUTION_HMAC_KEY", "test-execution-key-0123456789abcdef")
        """RUN_EXPERIMENT with complete provenance must store ExperimentFact."""
        import hashlib as _h
        engine_payload = {
            "run_id": "real_run_1", "metrics": {"mse": 0.1},
            "raw_observations": {"predictions": [0.1], "targets": [0.0]}, "domain": "generic",
            "raw_data_hash": "h1", "code_commit": "c1", "dataset_version": "ds1",
            "configuration_hash": "cfg1", "engine_version": "e1",
            "evaluation_version": "ev1", "random_seeds": [1, 2],
            "seed_run_ids": {1: "run1", 2: "run2"}, "run_id": "run1",
            "uncertainty": {"mse": 0.01},
        }
        def engine(d):
            return engine_payload
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        ev_dir = tmp_path / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        rec = seal_with_hash({"decision_id": "prior", "writes": "experiment_result",
                              "result": {"metrics": {"mse": 0.2}}})
        (ev_dir / "prior.json").write_bytes(canonical_bytes(rec))
        gen = MockGenerate([
            act("RUN_EXPERIMENT", target_question="run it",
                evidence_references=["prior"]),
            act("STOP_RESEARCH"),
        ])
        r = run_autonomous_research(
            "exp", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"capabilities": {"engine": engine},
                     "disable_plan_gate": True, "objective_id": "em_obj", "handler_overrides": {}},
        )
        assert r.stopped_by_llm
        from research_runtime.memory import ResearchMemoryStore
        store = ResearchMemoryStore(tmp_path / "research_memory.jsonl")
        facts = [x for x in store.all() if x.entity_kind == "ExperimentResult"]
        assert facts, "no experiment fact written to memory"
        assert facts[0].state == "UNDER_TEST"  # not auto-PROPOSED/VERIFIED
        assert facts[0].provenance.metrics["mse"] == 0.1

    def test_incomplete_experiment_is_failure_experience(self, tmp_path):
        def engine(d):
            return {"run_id": "r1", "metrics": {"mse": 0.1}}  # no provenance
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        ev_dir = tmp_path / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        rec = seal_with_hash({"decision_id": "prior", "writes": "experiment_result",
                              "result": {"metrics": {"mse": 0.2}}})
        (ev_dir / "prior.json").write_bytes(canonical_bytes(rec))
        gen = MockGenerate([
            act("RUN_EXPERIMENT", target_question="run it",
                evidence_references=["prior"]),
            act("STOP_RESEARCH"),
        ])
        r = run_autonomous_research(
            "exp", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"capabilities": {"engine": engine},
                     "disable_plan_gate": True, "objective_id": "em_bad", "handler_overrides": {}},
        )
        from research_runtime.memory import ResearchMemoryStore
        store = ResearchMemoryStore(tmp_path / "research_memory.jsonl")
        failures = [x for x in store.all() if x.entity_kind == "FailureExperience"]
        assert failures
        assert not [x for x in store.all() if x.entity_kind == "ExperimentResult"]


class TestFullStateRecovery:
    def test_research_state_restored_not_just_budget(self, tmp_path):
        def g(q):
            return MockGenerate([
                act("DISCOVER_QUESTION", target_question=q),
                json.dumps({"questions": [
                    {"question": "Q1 about latent?", "scientific_value": 0.8,
                     "falsifiability": 0.8, "feasibility": 0.8,
                     "expected_information_gain": 0.8},
                    {"question": "Q2 about seeds?", "scientific_value": 0.7,
                     "falsifiability": 0.7, "feasibility": 0.7,
                     "expected_information_gain": 0.7}]}),
                act("STOP_RESEARCH"),
            ])
        lit = {"literature": lambda d: {"citations": [{"id": "r1"}]}}
        r1 = run_autonomous_research(
            "recover", generate=g("FIRST"), workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"capabilities": lit, "disable_plan_gate": True, "objective_id": "rec_obj"})
        assert (tmp_path / "research_state.json").exists()
        saved = json.loads((tmp_path / "research_state.json").read_text(encoding="utf-8"))
        assert saved["objective_id"] == "rec_obj"
        assert saved["decision_history"]

        # Resume with only a STOP response: restored state must be present.
        r2 = run_autonomous_research(
            "recover", generate=MockGenerate([act("STOP_RESEARCH")]),
            workdir=tmp_path, budget=ResourceBudget(max_actions=5),
            options={"capabilities": lit, "disable_plan_gate": True, "objective_id": "rec_obj"})
        assert r2.state.current_question == r1.state.current_question
        assert r2.state.decision_history[:len(r1.state.decision_history)] == \
               r1.state.decision_history


class TestCounterexampleRealExecution:
    def _ctx(self, tmp_path, engine=None):
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        from research_runtime.director import HandlerContext
        from research_runtime.director.action_handlers import ArtifactStore
        ev = tmp_path / "evidence"; ev.mkdir(exist_ok=True)
        rec = seal_with_hash({"decision_id": "prior", "writes": "analysis",
                              "result": {"analysis": {"summary": "s"}}})
        (ev / "prior.json").write_bytes(canonical_bytes(rec))
        caps = {}
        if engine:
            caps["engine"] = engine
        caps["literature"] = lambda d: {"citations": [{"id": "ref1"}]}
        from research_runtime.discovery_engine import DiscoveryContext
        return HandlerContext(
            artifacts_dir=tmp_path / "artifacts",
            capabilities=caps,
            generate=lambda p: json.dumps({
                "scenario": "fixed epoch", "minimal_experiment": "run control",
                "falsification_condition": "no gain", "expected_observation": "mse",
                "decision_impact": "REVISE_THEORY", "evidence_refs": ["prior"]}),
            discovery_context=DiscoveryContext(literature=caps["literature"]),
            evidence_dir=ev,
        )

    def test_no_engine_refuses_to_store_counterexample(self, tmp_path):
        from research_runtime.director.action_handlers import (
            handler_search_counterexample, ActionUnavailableError)
        d = {"decision_id": "ce1", "target_question": "claim X",
             "selected_action": "SEARCH_COUNTEREXAMPLE",
             "evidence_references": ["prior"]}
        with pytest.raises(ActionUnavailableError, match="no real engine"):
            handler_search_counterexample(self._ctx(tmp_path), d)

    def test_engine_execution_produces_verdict(self, tmp_path):
        from research_runtime.director.action_handlers import handler_search_counterexample
        def engine(spec):
            return {"status": "COMPLETED", "run_id": "ce_run", "baseline": 0.9,
                    "primary_metric": "mse", "metric_direction": "lower",
                    "metrics": {"mse": 0.95}}
        d = {"decision_id": "ce2", "target_question": "claim X",
             "selected_action": "SEARCH_COUNTEREXAMPLE",
             "evidence_references": ["prior"]}
        out = handler_search_counterexample(self._ctx(tmp_path, engine), d)
        assert out["verdict"] == "CONFIRMED"
        assert out["execution"]["evidence_id"] == "ce_run"
        assert out["next_action"] == "REVISE_THEORY"


class TestEvidenceChainPromotion:
    def test_real_experiment_can_promote_supported(self, tmp_path, monkeypatch):
        """A real engine run with complete provenance must reach SUPPORTED
        through EvidenceValidator -- not stay UNDER_TEST forever."""
        monkeypatch.setenv("ARR_EXECUTION_HMAC_KEY", "test-execution-key-0123456789abcdef")
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        eng = {
            "run_id": "real_run", "metrics": {"mse": 0.01},
            "raw_observations": {"predictions": [0.1], "targets": [0.0]}, "domain": "generic",
            "raw_data_hash": "declared_wrong_hash",  # audit hint, NOT authoritative
            "code_commit": "c1", "dataset_version": "ds1",
            "configuration_hash": "cfg1", "engine_version": "e1",
            "evaluation_version": "ev1", "random_seeds": [1, 2, 3],
            "seed_run_ids": {1: "run1", 2: "run2", 3: "run3"}, "run_id": "run1",
            "uncertainty": {"mse": 0.01}, "split_hash": "split1",
            "hypothesis_id": "h1", "question_id": "q1",
        }
        def engine(d): return eng
        ev_dir = tmp_path / "evidence"; ev_dir.mkdir(parents=True, exist_ok=True)
        rec = seal_with_hash({"decision_id": "prior", "writes": "analysis",
                              "result": {"analysis": {"summary": "s"}}})
        (ev_dir / "prior.json").write_bytes(canonical_bytes(rec))
        gen = MockGenerate([
            act("RUN_EXPERIMENT", target_question="run",
                evidence_references=["prior"]),
            act("STOP_RESEARCH"),
        ])
        # P0-1: provision the out-of-band HMAC key so EvidenceValidator can
        # sign a real receipt; no key = fail-closed promotion.
        monkeypatch.setenv("ARR_RECEIPT_HMAC_KEY",
                           "test-key-promotion-0123456789abcdef")
        run_autonomous_research(
            "promotion", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"capabilities": {"engine": engine},
                     "disable_plan_gate": True, "objective_id": "prom_obj", "handler_overrides": {}},
        )
        from research_runtime.memory import ResearchMemoryStore
        store = ResearchMemoryStore(tmp_path / "research_memory.jsonl")
        states = [x.state for x in store.all()
                  if x.entity_kind == "ExperimentResult"]
        assert "SUPPORTED" in states, states
        supported = [x for x in store.all() if x.state == "SUPPORTED"][0]
        assert supported.validator_evidence_sha
        assert supported.provenance.raw_data_hash.startswith(("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"))
        assert len(supported.provenance.raw_data_hash) == 64  # real sha256, not "declared_wrong_hash"


class TestFakeEvidenceRefRejected:
    def test_fake_ref_never_confirms_counterexample(self, tmp_path):
        from research_runtime.director.action_handlers import (
            handler_search_counterexample, ActionUnavailableError)
        from research_runtime.director import HandlerContext
        from research_runtime.director.action_handlers import ArtifactStore
        from research_runtime.discovery_engine import DiscoveryContext
        # No evidence files at all -> every ref is fake
        caps = {"engine": lambda d: {"status": "COMPLETED", "run_id": "r",
                                     "baseline": 0.9, "primary_metric": "mse",
                                     "metric_direction": "lower",
                                     "metrics": {"mse": 0.95}}}
        ctx = HandlerContext(
            artifacts_dir=tmp_path / "a", capabilities=caps,
            generate=lambda p: json.dumps({
                "scenario": "s", "minimal_experiment": "run",
                "falsification_condition": "f", "expected_observation": "mse"}),
            discovery_context=DiscoveryContext(),
            evidence_dir=tmp_path / "empty_evidence",
        )
        d = {"decision_id": "fake", "target_question": "claim",
             "selected_action": "SEARCH_COUNTEREXAMPLE",
             "evidence_references": ["TOTALLY_FAKE_REF"]}
        out = handler_search_counterexample(ctx, d)
        assert out["verdict"] == "INCONCLUSIVE"
        assert "do not exist" in out["verdict_reason"]


class TestP0IBudgetIntegrity:
    def test_tampered_budget_ledger_refuses_resume(self, tmp_path):
        gen = MockGenerate([act("DISCOVER_QUESTION", target_question="q"),
                            act("STOP_RESEARCH")])
        run_autonomous_research(
            "tamper", generate=gen, workdir=tmp_path,
            budget=ResourceBudget(max_actions=5),
            options={"objective_id": "tamper_obj", "handler_overrides": {}})
        ledger = tmp_path / "budget_ledger.jsonl"
        rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines()]
        assert rows and rows[0].get("row_sha")
        rows[-1]["used_actions"] = 0  # tamper
        ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                          encoding="utf-8")
        with pytest.raises(RuntimeError, match="budget ledger"):
            run_autonomous_research(
                "tamper", generate=MockGenerate([act("STOP_RESEARCH")]),
                workdir=tmp_path, budget=ResourceBudget(max_actions=5),
                options={"objective_id": "tamper_obj", "handler_overrides": {}})


class TestP1ResumeContinuityAndIsolation:
    def _run(self, workdir, prompt, objective_id, **kw):
        gen = MockGenerate([act("DISCOVER_QUESTION", target_question=prompt),
                            act("STOP_RESEARCH")] * 2)
        options = {"objective_id": objective_id, "handler_overrides": {},
                   "disable_plan_gate": True}
        options.update(kw)
        return run_autonomous_research(
            prompt, generate=gen, workdir=workdir,
            budget=ResourceBudget(max_actions=5), options=options)

    def test_multi_restart_budget_chain_continuous(self, tmp_path):
        for i in range(3):
            self._run(tmp_path, "persistent objective", "obj_a")
            rows = [json.loads(l) for l in
                    (tmp_path / "budget_ledger.jsonl").read_text(
                        encoding="utf-8").splitlines()]
            prev = ""
            for r in rows:
                assert r["prev_row_sha"] == prev
                payload = dict(r); payload.pop("row_sha")
                assert r["row_sha"] == _sha(payload)
                assert r["objective_id"] == "obj_a"
                prev = r["row_sha"]
            assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))

    def test_different_objective_does_not_inherit_state(self, tmp_path):
        self._run(tmp_path, "objective A question", "obj_a")
        a_rows = (tmp_path / "budget_ledger.jsonl").read_text(encoding="utf-8")
        self._run(tmp_path, "objective B question", "obj_b")
        b_rows = [json.loads(l) for l in
                  (tmp_path / "budget_ledger.jsonl").read_text(
                      encoding="utf-8").splitlines()]
        assert all(r["objective_id"] == "obj_b" for r in b_rows)
        assert all("obj_a" not in json.dumps(r) for r in b_rows)
        assert (tmp_path / "budget_ledger.jsonl.other_objective.bak").exists()

    def test_corrupt_state_blocks_resume(self, tmp_path):
        self._run(tmp_path, "state objective", "obj_state")
        sp = tmp_path / "research_state.json"
        original = sp.read_text(encoding="utf-8")
        sp.write_text(original[:len(original)//2], encoding="utf-8")  # truncate
        with pytest.raises(RuntimeError, match="RESUME_BLOCKED.*CORRUPT"):
            self._run(tmp_path, "state objective", "obj_state")
        assert sp.read_text(encoding="utf-8") == original[:len(original)//2]

    def test_same_id_different_spec_blocks_resume(self, tmp_path):
        self._run(tmp_path, "original prompt", "obj_same")
        with pytest.raises(RuntimeError, match="automatic resume BLOCKED"):
            self._run(tmp_path, "CHANGED prompt", "obj_same")
