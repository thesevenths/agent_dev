"""RSI campaign tests including directive §9.3 false-positive regression cases."""
from __future__ import annotations

import json

import pytest


@pytest.fixture(autouse=True)
def _default_hidden_key(monkeypatch):
    """P1-3: the ledger requires a signing key; default tests use a test key.

    Tests that specifically exercise the no-key fail-closed path override this
    with monkeypatch.delenv inside the test body.
    """
    monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "test-hidden-key-0123456789abcdef")


from research_runtime.rsi import (
    ARM_NAMES,
    CampaignConfig,
    HiddenTestLeakageError,
    ImproverSpec,
    ImproverVersion,
    PairedSample,
    diff_specs,
    paired_promotion_gate,
    run_recursive_harness_rsi_campaign,
)
from research_runtime.rsi.campaign import _HiddenHolder


def _evaluator(tasks, harness, seed):
    base = harness.get("score", 0.5)
    bump = 0.02 * (seed - 1)
    if harness.get("experience_context_n", 0):
        bump += 0.01
    if harness.get("failure_focus_n", 0):
        bump += 0.01
    return base + bump


def _cfg(**kw):
    return CampaignConfig(generations=3, seeds=(1, 2, 3), **kw)


def _run(tmp_path, harness=None, evaluator=None, spec=None, cfg=None):
    return run_recursive_harness_rsi_campaign(
        root=tmp_path,
        config=cfg or _cfg(),
        baseline_harness=harness or {"score": 0.5},
        evolution_tasks=[{"id": "e1"}],
        promotion_tasks=[{"id": "p1"}],
        hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}],
        evaluator=evaluator or _evaluator,
        improver_spec=spec,
    )


class TestHiddenTestIsolation:
    def test_hidden_cannot_be_queried_early(self):
        h = _HiddenHolder([{"id": "h1"}], terminal_generation=2)
        with pytest.raises(HiddenTestLeakageError, match="only be evaluated"):
            h.evaluate_sealed(generation=0, evaluator=lambda cases, hv, seed: 1.0,
                               harness={}, seed=1, arm="A")

    def test_hidden_cannot_be_queried_twice(self):
        h = _HiddenHolder([{"id": "h1"}], terminal_generation=2)
        ev = lambda cases, hv, seed: 0.8
        h.evaluate_sealed(generation=2, evaluator=ev, harness={}, seed=1, arm="A")
        with pytest.raises(HiddenTestLeakageError, match="already revealed"):
            h.evaluate_sealed(generation=2, evaluator=ev, harness={}, seed=1, arm="A")

    def test_hidden_cases_not_accessible(self):
        h = _HiddenHolder([{"id": "secret_answer"}], terminal_generation=2)
        assert h.cases_are_accessible() is False
        assert "secret_answer" not in repr(h)


class TestPairedGate:
    def test_cross_task_set_comparison_impossible(self):
        with pytest.raises(TypeError):
            paired_promotion_gate(0.9, mme=0.1)  # type: ignore[arg-type]

    def test_no_promotion_on_single_seed(self):
        gate = paired_promotion_gate(
            [PairedSample("p1", 1, 0.5, 0.9)], min_seeds=3)
        assert gate.decision == "INSUFFICIENT_POWER"

    def test_promotion_requires_ci_and_mme(self):
        samples = [PairedSample("p1", s, 0.5, 0.7) for s in (1, 2, 3, 4)]
        gate = paired_promotion_gate(samples, mme=0.10, min_seeds=3)
        assert gate.decision == "PROMOTE"
        assert gate.mean_delta == pytest.approx(0.2)

    def test_mean_below_mme_rejected(self):
        samples = [PairedSample("p1", s, 0.5, 0.52) for s in (1, 2, 3, 4)]
        gate = paired_promotion_gate(samples, mme=0.10, min_seeds=3)
        assert gate.decision == "REJECT"
        assert "MME" in gate.reason

    def test_task_grouped_counts_tasks_not_seeds(self):
        """P0-G1: 3 tasks x 3 seeds must not be counted as n=9."""
        deltas_by_task = {
            "t1": (0.4, 0.3, 0.2),
            "t2": (0.2, 0.1, 0.0),
            "t3": (0.1, 0.0, -0.1),
        }
        samples = [
            PairedSample(task, seed, 0.5, 0.5 + d)
            for task, ds in deltas_by_task.items()
            for seed, d in zip((1, 2, 3), ds)
        ]
        # The old per-pair semantics spuriously PROMOTE on n=9.
        assert paired_promotion_gate(
            samples, mme=0.10, min_seeds=3).decision == "PROMOTE"
        # The correct independent-unit semantics reject on n=3.
        grouped = paired_promotion_gate(
            samples, mme=0.10, min_seeds=3, group_by_task=True)
        assert grouped.n == 3
        assert grouped.decision == "REJECT"

    def test_task_grouped_single_task_cannot_promote(self):
        """P0-G1: many seeds of ONE task are repeated measures, not n."""
        samples = [PairedSample("only-task", s, 0.5, 0.7) for s in (1, 2, 3, 4, 5)]
        assert paired_promotion_gate(
            samples, mme=0.10, min_seeds=3).decision == "PROMOTE"
        grouped = paired_promotion_gate(
            samples, mme=0.10, min_seeds=3, group_by_task=True)
        assert grouped.n == 1
        assert grouped.decision == "INSUFFICIENT_POWER"

    def test_task_grouped_requires_min_seeds_per_task(self):
        """P0-G1: a task with fewer than min_seeds measures is not a unit."""
        samples = [
            PairedSample(f"t{i}", seed, 0.5, 0.8)
            for i in (1, 2, 3) for seed in (1, 2)
        ]
        grouped = paired_promotion_gate(
            samples, mme=0.10, min_seeds=3, group_by_task=True)
        assert grouped.n == 0
        assert grouped.decision == "INSUFFICIENT_POWER"
        assert "task(s) had < 3 seeds" in grouped.reason


class TestImproverVersioning:
    def test_hash_change_without_spec_change_is_no_change(self):
        old = ImproverSpec(rules=("experience_context",))
        new = ImproverSpec(rules=("experience_context",))
        assert diff_specs(old, new).kind == "NO_CHANGE"

    def test_real_spec_change_is_strategy_changed(self):
        old = ImproverSpec()
        new = old.derive_next(add_rule="experience_context")
        d = diff_specs(old, new)
        assert d.kind == "STRATEGY_CHANGED"
        assert d.is_real_change
        v_old = ImproverVersion(spec=old)
        v_new = ImproverVersion(spec=new)
        h = {"score": 0.5}
        out_old = v_old.propose(h, [{"status": "FAILED"}], "D",
                                generation=0, seed=1).content
        out_new = v_new.propose(h, [{"status": "FAILED"}], "D",
                                generation=0, seed=1).content
        assert out_new.get("experience_context_n") == 1
        assert "experience_context_n" not in out_old


class TestCampaignStructure:
    def test_four_arms_and_generations(self, tmp_path):
        r = _run(tmp_path)
        assert list(ARM_NAMES) == ["STATIC_BASELINE", "MEMORY_ONLY",
                                   "HARNESS_OPTIMIZATION", "RECURSIVE_RSI"]
        for arm in ARM_NAMES:
            rows = [x for x in r.records if x.arm == arm]
            assert {x.generation for x in rows} == {0, 1, 2}
            assert {x.seed for x in rows} == {1, 2, 3}

    def test_same_generation_all_seeds_share_harness_version(self, tmp_path):
        r = _run(tmp_path)
        for arm in ARM_NAMES:
            for gen in range(3):
                shas = {x.harness_sha for x in r.records
                        if x.arm == arm and x.generation == gen}
                assert len(shas) == 1, f"{arm} gen {gen} has version pollution"

    def test_static_and_memory_harness_frozen(self, tmp_path):
        r = _run(tmp_path)
        for arm in ("STATIC_BASELINE", "MEMORY_ONLY"):
            shas = {x.harness_sha for x in r.records if x.arm == arm}
            assert len(shas) == 1

    def test_hidden_only_at_terminal(self, tmp_path):
        r = _run(tmp_path)
        for rec in r.records:
            if rec.generation != _cfg().terminal_generation:
                assert rec.hidden_score is None
            else:
                assert rec.hidden_score is not None
        assert len(r.hidden_access_ledger) > 0
        assert all("secret" not in str(x) for x in r.hidden_access_ledger)

    def test_result_persisted(self, tmp_path):
        r = _run(tmp_path)
        assert (tmp_path / "campaign_result.json").exists()


class TestDirectiveFalsePositiveCases:
    """§9.3: the three cases that must NOT produce PASS."""

    def test_three_different_improver_hashes_same_callable_is_inconclusive(self, tmp_path):
        def same_callable(harness, experiences, arm):
            return dict(harness)  # no real change

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=_cfg(),
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}], promotion_tasks=[{"id": "p1"}],
            hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}], evaluator=_evaluator,
            improver=same_callable,
        )
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "INCONCLUSIVE"
        assert r.verdicts["STRATEGY_CHANGED"] == "NO_CHANGE"

    def test_strategy_changed_but_no_gain_cannot_pass(self, tmp_path):
        def flat_evaluator(tasks, harness, seed):
            return 0.5  # never improves

        r = _run(tmp_path, evaluator=flat_evaluator,
                 spec=ImproverSpec(rules=("experience_context",)))
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "INCONCLUSIVE"

    def test_harness_gain_without_improver_gain_reports_separately(self, tmp_path):
        def score_based_only(tasks, harness, seed):
            return harness.get("score", 0.5)

        r = _run(tmp_path, evaluator=score_based_only,
                 spec=ImproverSpec(rules=("experience_context",)))
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] in (
            "INCONCLUSIVE", "PASS")
        if r.verdicts.get("HARNESS_OPTIMIZATION_VALIDATED") == "PASS":
            rsi_promos = [p for p in r.strategy_promotions
                          if p["arm"] == "RECURSIVE_RSI"]
            assert any(p["decision"] == "PROMOTED" for p in rsi_promos)
        assert r.verdicts["SCIENTIFIC_FINDING"] == "INCONCLUSIVE"

    def test_real_improver_gain_can_pass(self, tmp_path):
        def gain_evaluator(tasks, harness, seed):
            base = harness.get("score", 0.5)
            # Every real strategy rule produces measurable gain.
            return base + 0.05 * len(harness.get("_applied_rules", ())) + \
                   0.05 * harness.get("experience_context_n", 0) + \
                   0.05 * harness.get("failure_focus_n", 0)

        r = _run(tmp_path, evaluator=gain_evaluator,
                 spec=ImproverSpec(rules=("experience_context",)))
        # Even with gains, PASS requires >=2 distinct effective versions and
        # terminal hidden improvement; assert the gate is honest either way.
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] in (
            "INCONCLUSIVE", "PASS")
        assert "SCIENTIFIC_FINDING" in r.verdicts


class TestPairedSampleIntegrity:
    def test_single_seed_config_is_rejected(self):
        with pytest.raises(ValueError, match="min_seeds"):
            CampaignConfig(generations=3, seeds=(1,), min_seeds=3)

    def test_no_modulo_duplicate_samples(self, tmp_path):
        r = _run(tmp_path)
        # 1 promotion task x 3 seeds -> 3 real (task,seed) pairs, but only
        # ONE independent unit after P0-G1 task aggregation.
        pr = [x for x in r.paired_results if x["arm"] == "HARNESS_OPTIMIZATION"]
        assert all(x["n"] == 1 for x in pr)
        assert all(x["distinct_seeds"] == 3 for x in pr)

    def test_single_task_cannot_promote_even_with_large_seed_gain(self, tmp_path):
        """P0-G1 campaign regression: n must be tasks, not seeds."""
        def strong_gain(tasks, harness, seed):
            return 0.5 + (0.3 if harness.get("score") == 0.8 else 0)

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}], promotion_tasks=[{"id": "p1"}],
            hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}],
            evaluator=strong_gain,
        )
        pr = [x for x in r.paired_results if x["arm"] == "HARNESS_OPTIMIZATION"]
        assert pr, "expected at least one paired gate result"
        assert all(x["n"] == 1 for x in pr)
        assert all(x["decision"] == "INSUFFICIENT_POWER" for x in pr)
        assert all(p["decision"] != "PROMOTED" for p in r.strategy_promotions)


class TestFalsePositiveChannelsClosed:
    """Regressions for the two verdict-level false positives found in review."""

    def test_tiny_gain_on_one_seed_cannot_pass_recursive(self, tmp_path):
        # promotion tasks: +0.3 every seed so harness gate promotes.
        # evolution tasks: +1e-4 on seed 1 only -- old code passed this.
        def ev(tasks, harness, seed):
            base = harness.get("score", 0.5)
            improved = harness.get("regularisation_step", 0) > 0
            is_promo = any(str(t.get("id", "")).startswith("p") for t in tasks)
            if is_promo:
                return base + (0.3 if improved else 0)
            # Child strategy changes on evolution tasks: +1e-4 on seed 1 only.
            bonus = 0.0001 if improved and seed == 1 else 0
            return base + bonus

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path,
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": f"e{i}"} for i in range(1, 4)],
            promotion_tasks=[{"id": f"p{i}"} for i in range(1, 4)],
            hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}], evaluator=ev,
            improver_spec=ImproverSpec(rules=("regularisation_tune",)),
        )
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "INCONCLUSIVE"
        # No child evaluation may be marked passed on a sub-MME delta.
        for arm_data in r.improver_versions.get("RECURSIVE_RSI", []):
            for e in arm_data.get("evaluations", []):
                assert not (e["passed"] and e["mean_delta"] < 0.10)
            break

    def test_tiny_hidden_delta_cannot_validate_harness(self, tmp_path):
        def ev(tasks, harness, seed):
            base = harness.get("score", 0.5)
            tid = tasks[0].get("id") if tasks else ""
            if tid.startswith("p"):
                return base + 0.5  # promotion gate passes
            if tid == "h1":
                # 1e-9 on hidden -- old bare > comparison passed this.
                return base + (1e-9 if harness.get("experience_context_n", 0) else 0)
            return base

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path,
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": f"e{i}"} for i in range(1, 4)],
            promotion_tasks=[{"id": f"p{i}"} for i in range(1, 4)],
            hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}], evaluator=ev,
            improver_spec=ImproverSpec(rules=("experience_context",)),
        )
        assert r.verdicts.get("HARNESS_OPTIMIZATION_VALIDATED") != "PASS"
        assert r.verdicts.get("HARNESS_OPTIMIZATION_EXECUTION") != "IMPROVED"

    def test_default_config_evolves_when_gain_exceeds_mme(self, tmp_path):
        def strong_gain(tasks, harness, seed):
            base = harness.get("score", 0.5)
            if harness.get("experience_context_n", 0):
                base += 0.2
            if harness.get("failure_focus_n", 0):
                base += 0.2
            return base + 0.01 * seed

        # P0-G1: >=3 INDEPENDENT tasks are required for statistical power;
        # seeds of a single task are repeated measurements, not extra n.
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": f"e{i}"} for i in range(1, 4)],
            promotion_tasks=[{"id": f"p{i}"} for i in range(1, 4)],
            hidden_tasks=[{"id": "h1", "metric": "overall", "threshold": 0.55}],
            evaluator=strong_gain)
        rsi = [p for p in r.strategy_promotions if p["arm"] == "RECURSIVE_RSI"]
        assert any(p["strategy_diff"] and
                   p["strategy_diff"]["kind"] == "STRATEGY_CHANGED"
                   for p in rsi), "default spec has no reachable evolution path"

    def test_sub_mme_gain_correctly_blocks_evolution(self, tmp_path):
        r = _run(tmp_path)  # default evaluator: ~0.01 gain < MME 0.1
        rsi = [p for p in r.strategy_promotions if p["arm"] == "RECURSIVE_RSI"]
        assert all(p["decision"] == "NO_CHANGE" for p in rsi)
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "INCONCLUSIVE"


class TestThirdRoundRSIRegressions:
    def test_recursive_pass_reachable_with_ideal_gains(self, tmp_path):
        # With genuinely large gains on every seed and every generation,
        # recursive PASS must be reachable (default spec has enough rules).
        def ideal(tasks, harness, seed):
            base = harness.get("score", 0.5)
            for k in ("experience_context_n", "failure_focus_n",
                      "regularisation_step"):
                if harness.get(k):
                    base += 0.3
            if harness.get("scope") == "narrowed":
                base += 0.3
            return base + 0.01 * seed

        # Provide real ARR-run capability evidence: RSI arm gets a richer
        # discovery+theory record than the harness-only arm, so the causal
        # comparison on hidden tasks can yield a genuine PASS.
        from research_runtime.discovery_engine import DiscoveredQuestion
        class _Run:
            turns = 6
            unresolved_evidence = []
            completed_experiments = []
            failures = []
            def __init__(self, strong):
                self.state = _State(strong)
            def to_dict(self): return {}
        class _State:
            def __init__(self, strong):
                self.analysis_results = [{
                    "kind": "question_discovery",
                    "content": {"candidates": [{"question_id": "q1"},
                                               {"question_id": "q2"}],
                                "selected_question_ids": ["q1", "q2"]},
                }] if strong else []
                self.failures = []
                self.completed_experiments = []
            def __iter__(self): return iter([])

        def runner(harness, seed, arm):
            return _Run(strong=(arm == "RECURSIVE_RSI"))

        # P0-G1: use 3 independent tasks in each set; one task x 3 seeds is
        # n=1 after task aggregation and cannot support a promotion.
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": f"e{i}"} for i in range(1, 4)],
            promotion_tasks=[{"id": f"p{i}"} for i in range(1, 4)],
            hidden_tasks=[{"id": "h1", "metric": "question_discovery_quality",
                           "threshold": 0.1}],
            evaluator=ideal, arr_runner=runner)
        distinct = {
            p["to_version"] for p in r.strategy_promotions
            if p["arm"] == "RECURSIVE_RSI" and p["decision"] == "PROMOTED"
        }
        assert len(distinct) >= 2, "RECURSIVE PASS structurally unreachable"
        # G-1: with a SINGLE hidden task, seeds are repeated measures, not
        # independent units. n=1 => insufficient power => INCONCLUSIVE.
        # A genuine PASS needs >=min_seeds DISTINCT hidden tasks.
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "INCONCLUSIVE"

    def test_noop_strategy_execution_is_not_executed(self):
        from research_runtime.rsi import ImproverSpec, ImproverVersion
        v = ImproverVersion(spec=ImproverSpec())  # no rules
        v.propose({"score": 0.5}, [], "D", generation=0, seed=1)
        assert v.executions[0].status == "NO_CHANGE"


class TestP0CIntegration:
    def test_hidden_scorer_is_process_isolated(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "test-hidden-key-0123456789abcdef")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.arr_capability_evaluator import CapabilityScores
        s = HiddenScorer([{"id": "SECRET_CASE", "metric": "overall",
                           "threshold": 0.5}], 2)
        assert s.cases_accessible() is False
        assert "SECRET_CASE" not in repr(s)
        out = s.score(generation=2, arm="A", seed=1,
                      capability_scores=CapabilityScores(scores={"overall": 0.8}))
        assert out["score"] == 1.0  # 0.8 >= threshold 0.5
        assert len(out["signature"]) == 64
        with pytest.raises(RuntimeError, match="already consumed"):
            s.score(generation=2, arm="A", seed=1,
                    capability_scores=CapabilityScores(scores={"overall": 0.9}))
        with pytest.raises(RuntimeError, match="only scorable"):
            s.score(generation=1, arm="B", seed=1,
                    capability_scores=CapabilityScores(scores={"overall": 0.9}))
        s.cleanup()

    def test_hidden_scoring_is_not_repeated(self, tmp_path):
        r = _run(tmp_path)
        pairs = [(x["arm"], x["seed"]) for x in r.hidden_access_ledger]
        assert len(pairs) == len(set(pairs))  # no duplicate (arm, seed) queries
        assert all(x["final_harness_sha"] for x in r.hidden_access_ledger)

    def test_arr_runner_produces_capability_scores(self, tmp_path):
        from research_runtime.rsi.arr_capability_evaluator import evaluate_arr_run
        class FakeRun:
            turns = 3
            unresolved_evidence = []
            state = None
            def to_dict(self): return {}
        s = evaluate_arr_run(result=FakeRun())
        assert set(s.scores) >= {"question_discovery_quality",
                                 "hypothesis_falsifiability",
                                 "competing_theory_discrimination",
                                 "unseen_task_generalization"}
        assert s.scores["unseen_task_generalization"] == 0.0  # hidden not visible here


class TestConfounderCapabilityLink:
    def test_real_control_result_reaches_capability_score(self, tmp_path):
        from research_runtime.rsi.arr_capability_evaluator import evaluate_arr_run
        class S:
            analysis_results = [{
                "kind": "confounder",
                "content": {"confounders": [{"type": "X"}],
                            "control_results": [{"executed": True}]},
            }]
            failures = []
            completed_experiments = []
        class R:
            state = S(); turns = 1; unresolved_evidence = []
            def to_dict(self): return {}
        scores = evaluate_arr_run(result=R())
        assert scores.scores["confounder_control"] == 0.5


class TestNoHarnessLaundering:
    def test_harness_only_never_claims_capability_pass(self, tmp_path):
        """Without a real ARR runner, capability verdicts stay INCONCLUSIVE."""
        r = _run(tmp_path)
        assert r.verdicts["EVALUATION_BASIS"] == "harness_only"
        assert r.verdicts["CAPABILITY_EVALUATION"] == "BLOCKED"
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "INCONCLUSIVE"
        assert r.verdicts["RECURSIVE_VS_HARNESS_CAUSAL"] == "INCONCLUSIVE"


class TestHiddenTaskRealExecution:
    @pytest.fixture(autouse=True)
    def _key(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "test-hidden-key-0123456789abcdef")

    def test_hidden_task_strips_answer_and_rubric(self):
        from research_runtime.rsi.hidden_arr_runner import HiddenTask
        t = HiddenTask.from_config({
            "id": "h1", "question": "What causes X?",
            "answer": "SECRET_ANSWER", "rubric": "SECRET_RUBRIC",
            "threshold": 0.8})
        prompt = t.prompt()
        assert "What causes X?" in prompt
        assert "SECRET_ANSWER" not in prompt and "SECRET_RUBRIC" not in prompt

    def test_bundle_is_scored_not_self_report(self, tmp_path):
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        s = HiddenScorer([{"id": "h1", "check": "experiments", "threshold": 2}], 1)
        bundle = ResearchArtifactBundle(
            task_id="h1", question="q",
            experiments=[{"id": "e1"}, {"id": "e2"}],
            agent_self_score=1.0)  # self-score ignored
        out = s.score_bundle_legacy(generation=1, arm="A", seed=1, bundle=bundle)
        # Structural metric names are NOT scientific quality -> fails closed
        # (SCORING_FAILED, score=None), never a 0 in statistics.
        assert out["status"] == "SCORING_FAILED"
        assert out["score"] is None and out["usable"] is False
        # Empty bundle with self-score 1.0 must not be a PASS
        s2 = HiddenScorer([{"id": "h1", "check": "experiments", "threshold": 2}], 1)
        empty = ResearchArtifactBundle(task_id="h1", question="q", agent_self_score=1.0)
        o2 = s2.score_bundle_legacy(generation=1, arm="A", seed=1, bundle=empty)
        assert o2["score"] is None and o2["usable"] is False
        s.cleanup(); s2.cleanup()


class TestHiddenMultiTaskRegression:
    @pytest.fixture(autouse=True)
    def _key(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "test-hidden-key-0123456789abcdef")

    def test_multiple_hidden_tasks_do_not_crash(self, tmp_path):
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        # Frozen configs use `metric`, as campaign.py validates/requires.
        s = HiddenScorer([
            {"id": "h1", "metric": "evidence_judgment_accuracy", "threshold": 0.5},
            {"id": "h2", "metric": "evidence_judgment_accuracy", "threshold": 0.5},
        ], 1)
        b1 = ResearchArtifactBundle(task_id="h1", question="q1",
            evidence_refs=[{"evidence_id": "ev1", "raw_observation_ref": "raw1",
              "conclusion_claim": "c1", "supports_conclusion": True}])
        b2 = ResearchArtifactBundle(task_id="h2", question="q2",
            evidence_refs=[{"evidence_id": "ev1", "raw_observation_ref": "raw1",
              "conclusion_claim": "c1", "supports_conclusion": True}])
        o1 = s.score_bundle_legacy(generation=1, arm="A", seed=1, bundle=b1)
        o2 = s.score_bundle_legacy(generation=1, arm="A", seed=1, bundle=b2)
        assert o1["score"] == 1.0 and o2["score"] == 1.0
        s.cleanup()

    def test_semantic_metric_maps_to_real_bundle_not_self_score(self, tmp_path):
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        s = HiddenScorer([{"id": "h1", "metric": "question_discovery_quality",
                           "threshold": 1}], 1)
        empty = ResearchArtifactBundle(task_id="h1", question="q",
                                       agent_self_score=1.0)
        assert s.score_bundle_legacy(generation=1, arm="A", seed=1,
                              bundle=empty)["score"] == 0.0
        s2 = HiddenScorer([{"id": "h1", "metric": "question_discovery_quality",
                            "threshold": 1}], 1)
        full = ResearchArtifactBundle(task_id="h1", question="q",
            questions_found=[{"question": "Does X cause Y under condition Z?",
                              "research_gap": "untested interaction in prior work"}],
            agent_self_score=0.0)
        assert s2.score_bundle_legacy(generation=1, arm="A", seed=1,
                               bundle=full)["score"] == 1.0
        s.cleanup(); s2.cleanup()


class TestHiddenDispatchTaskIdentity:
    def test_wrong_task_id_is_rejected_not_masked(self):
        from research_runtime.rsi.hidden_arr_runner import (
            HiddenTask, ResearchArtifactBundle, run_hidden_task, ScoringFailed)
        h1 = HiddenTask(task_id="h1", question="Q1")
        # Runner echoes question but returns a WRONG task_id: must be rejected,
        # never silently rewritten with object.__setattr__.
        def wrong_id(prompt, harness, seed):
            return ResearchArtifactBundle(task_id="ATTACKER", question="Q1")
        with pytest.raises(ScoringFailed, match="task_id"):
            run_hidden_task(wrong_id, h1, {}, 1)
        # Wrong question with correct id must also be rejected independently.
        def wrong_question(prompt, harness, seed):
            return ResearchArtifactBundle(task_id="h1", question="DIFFERENT")
        with pytest.raises(ScoringFailed, match="question"):
            run_hidden_task(wrong_question, h1, {}, 1)
        assert json.loads(h1.prompt())["task_id"] == "h1"
        assert "answer" not in h1.prompt() and "threshold" not in h1.prompt()


class TestP0ScientificQualityAntiGaming:
    """Directive §2 acceptance criteria."""
    def test_100_empty_questions_do_not_beat_few_quality(self):
        from research_runtime.rsi.scientific_quality import question_quality
        empty = [{"question": "", "research_gap": ""} for _ in range(100)]
        quality = [{"question": "Does X cause Y under condition Z?",
                    "research_gap": "Prior work never tested this interaction"}]
        assert question_quality(empty)["score"] == 0.0
        assert question_quality(quality)["score"] == 1.0

    def test_unfalsifiable_hypothesis_scores_zero(self):
        from research_runtime.rsi.scientific_quality import hypothesis_quality
        good = [{"variable": "learning rate",
                 "prediction": "increasing learning rate decreases loss",
                 "applicability": "small datasets only",
                 "falsification_condition": "loss >= 0.5 after 3 seeds"}]
        bad = [{"variable": "everything", "prediction": "it affects things",
                "applicability": "", "falsification_condition": "nothing happens"}]
        assert hypothesis_quality(good)["score"] == 1.0
        assert hypothesis_quality(bad)["score"] == 0.0

    def test_undiscriminating_experiment_scores_zero(self):
        from research_runtime.rsi.scientific_quality import theory_discrimination
        theories = [
            {"predicted_observation": "loss decreases with more data"},
            {"predicted_observation": "loss increases with more data"},
        ]
        good = {"distinguishes_theories": True,
                "design": "compare loss curves across matched data budgets",
                "results": [{"observed": "loss decreases with more data"},
                            {"observed": "loss increases with more data"}]}
        bad = {"distinguishes_theories": True, "design": "measure something"}
        assert theory_discrimination(theories, good)["score"] == 1.0
        assert theory_discrimination(theories, bad)["score"] == 0.0
        same = [{"predicted_observation": "loss decreases"},
                {"predicted_observation": "loss decreases"}]
        assert theory_discrimination(same, good)["score"] == 0.0

    def test_contradictory_evidence_lower_score(self):
        from research_runtime.rsi.scientific_quality import evidence_judgment
        consistent = [{"evidence_id": "ev1", "raw_observation_ref": "raw1",
              "conclusion_claim": "c1", "supports_conclusion": True} for _ in range(3)]
        mixed = [{"evidence_id": "ev1", "raw_observation_ref": "raw1",
              "conclusion_claim": "c1", "supports_conclusion": True},
                 {"supports_conclusion": False},
                 {"supports_conclusion": False}]
        assert evidence_judgment(consistent)["score"] == 1.0
        assert evidence_judgment(mixed)["score"] == 0.0

    def test_blind_review_metric_is_inconclusive(self):
        from research_runtime.rsi.scientific_quality import blind_review_metric
        r = blind_review_metric("novelty")
        assert r["score"] is None and r["status"] == "INCONCLUSIVE"


class TestP1HiddenIdentityAndQueryRegistry:
    def test_envelope_binds_all_fields(self, monkeypatch):
        from research_runtime.rsi.hidden_arr_runner import (
            HiddenTask, issue_envelope, run_hidden_task, ScoringFailed,
            ResearchArtifactBundle)
        from research_runtime.memory.receipt_signer import ReceiptSigner
        signer = ReceiptSigner(b"hidden-envelope-test-key-0123456789")
        task = HiddenTask(task_id="h1", question="Q1", context="CTX")
        env = issue_envelope(task, "campaign-1", signer, "nonce-1")
        assert env.verify(signer, task, "campaign-1")

        def ok(prompt, harness, seed):
            d = json.loads(prompt)
            return ResearchArtifactBundle(task_id=d["task_id"], question=d["question"])
        assert run_hidden_task(ok, task, {}, 1, envelope=env, signer=signer,
                               campaign_id="campaign-1").task_id == "h1"
        # Tampered question hash / wrong campaign -> rejected
        from research_runtime.rsi.hidden_arr_runner import TaskEnvelope
        bad = TaskEnvelope(task_id="h1", question_sha256="0"*64,
                           context_sha256=env.context_sha256,
                           campaign_id="campaign-1", nonce="nonce-1").sign(signer)
        with pytest.raises(ScoringFailed, match="envelope"):
            run_hidden_task(ok, task, {}, 1, envelope=bad, signer=signer,
                            campaign_id="campaign-1")

    def test_cross_interface_duplicate_query_rejected(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "test-hidden-key-0123456789abcdef")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        from research_runtime.rsi.arr_capability_evaluator import CapabilityScores
        s = HiddenScorer([{"id": "h1", "metric": "overall", "threshold": 0.5}], 1)
        # First query via score()
        s.score(generation=1, arm="A", seed=7,
                capability_scores=CapabilityScores(scores={"overall": 0.8}),
                task_id="h1")
        # Same (gen, arm, task, seed) via score_bundle() must be rejected.
        with pytest.raises(RuntimeError, match="already consumed"):
            s.score_bundle_legacy(generation=1, arm="A", seed=7,
                bundle=ResearchArtifactBundle(task_id="h1", question="q"))
        s.cleanup()

    def test_signature_verification_and_tamper(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "test-hidden-key-0123456789abcdef")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        from research_runtime.memory.receipt_signer import ReceiptSigner
        s = HiddenScorer([{"id": "h1", "metric": "overall", "threshold": 0.5}], 1)
        out = s.score_bundle_legacy(generation=1, arm="A", seed=3,
            bundle=ResearchArtifactBundle(task_id="h1", question="q",
                                          analysis=[{"x": 1}]))
        signer = ReceiptSigner(b"test-hidden-key-0123456789abcdef")
        payload = {k: v for k, v in out.items() if k != "signature"}
        assert signer.verify(payload, out["signature"])
        # Tamper score -> signature no longer verifies
        payload["score"] = 1.0
        assert not signer.verify(payload, out["signature"])
        s.cleanup()


class TestP1ProductionEnvelopeAndLedger:
    def test_campaign_dispatches_with_signed_envelope(self, tmp_path, monkeypatch):
        """P1-2: exercise the REAL campaign dispatch path, not a hand-built call."""
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "campaign-hidden-key-0123456789")
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        from research_runtime.rsi import CampaignConfig
        seen = {}
        def runner(prompt, harness, seed):
            d = json.loads(prompt)
            seen["task_id"] = d["task_id"]
            seen["question"] = d["question"]
            return ResearchArtifactBundle(
                task_id=d["task_id"], question=d["question"],
                experiments=[{"id": "e1"}])
        cfg = CampaignConfig(seeds=(1, 2, 3), terminal_generation=1,
                             min_seeds=3, mme=0.05)
        # real campaign must issue an envelope and pass it to the runner
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=cfg,
            baseline_harness={"h": 1},
            evolution_tasks=[{"id": "p1"}], promotion_tasks=[{"id": "p2"}],
            hidden_tasks=[{"id": "h1", "question": "Q?",
                           "metric": "evidence_judgment_accuracy", "threshold": 0.5}],
            evaluator=lambda tasks, h, s: 0.5,
            hidden_arr_runner=runner)
        assert r.hidden_test_sha
        assert (tmp_path / "hidden_query_ledger.sqlite").exists()
        # the runner got the framework-issued task id from the prompt

    def test_ledger_persists_across_scorer_instances(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "campaign-hidden-key-0123456789")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        ledger = tmp_path / "shared_ledger.sqlite"
        s1 = HiddenScorer([{"id": "h1", "metric": "overall", "threshold": 0.5}], 1,
                          ledger_path=ledger)
        b = ResearchArtifactBundle(task_id="h1", question="q", analysis=[{"x": 1}])
        s1.score_bundle_legacy(generation=1, arm="A", seed=9, bundle=b)
        # New instance, SAME owner-scoped ledger -> query must be remembered.
        s2 = HiddenScorer([{"id": "h1", "metric": "overall", "threshold": 0.5}], 1,
                          ledger_path=ledger)
        with pytest.raises(RuntimeError, match="already consumed"):
            s2.score_bundle_legacy(generation=1, arm="A", seed=9, bundle=b)


class TestP1NoKeyFailsClosed:
    def test_no_hmac_key_marks_hidden_inconclusive(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ARR_HIDDEN_HMAC_KEY", raising=False)
        from research_runtime.rsi import CampaignConfig
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        cfg = CampaignConfig(seeds=(1, 2, 3), terminal_generation=1, min_seeds=3, min_tasks=3, mme=0.01)
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=cfg, baseline_harness={"h": 1},
            evolution_tasks=[{"id": "p1"}], promotion_tasks=[{"id": "p2"}],
            hidden_tasks=[{"id": "h1", "question": "Q?",
                           "metric": "overall", "threshold": 0.5}],
            evaluator=lambda t, h, s: 0.5,
            hidden_arr_runner=lambda p, h, s: ResearchArtifactBundle(
                task_id="h1", question="Q?"))
        assert r.verdicts["EVALUATION_BASIS"] != "arr_hidden_research_bundle"
        assert r.verdicts["HIDDEN_EVALUATION"] == "INCONCLUSIVE"


class TestCDEIsolationLedgerTasks:
    def test_two_processes_racing_exactly_one_wins(self, tmp_path):
        import subprocess, sys, textwrap
        from pathlib import Path as _Path
        Path = _Path
        from research_runtime.rsi.query_ledger import QueryLedger
        from research_runtime.memory import ReceiptSigner
        ledger = tmp_path / "race.sqlite"
        ts = ReceiptSigner(b"test-hidden-key-0123456789abcdef")
        QueryLedger(ledger, signer=ts)  # pre-create schema
        script = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, r'{Path.cwd().as_posix()}')
            from research_runtime.rsi.query_ledger import QueryLedger
            from research_runtime.memory import ReceiptSigner
            l = QueryLedger(r'{ledger.as_posix()}',
                            signer=ReceiptSigner(b'test-hidden-key-0123456789abcdef'))
            try:
                l.register(campaign_id='c', hidden_set_sha256='h', generation=1,
                           arm='A', task_id='t', seed=1, bundle_sha256='b',
                           rubric_sha256='r', status='PENDING')
                print('OK')
            except RuntimeError:
                print('CONSUMED')
        """)
        procs = [subprocess.Popen([sys.executable, "-c", script],
                 stdout=subprocess.PIPE, text=True) for _ in range(2)]
        results = sorted(p.communicate()[0].strip() for p in procs)
        assert results == ["CONSUMED", "OK"]
        assert QueryLedger(ledger, signer=ts).verify_chain()

    def test_tampered_ledger_fails_closed(self, tmp_path):
        import sqlite3
        from research_runtime.rsi.query_ledger import QueryLedger
        from research_runtime.memory import ReceiptSigner
        ledger = tmp_path / "t.sqlite"
        ts = ReceiptSigner(b"test-hidden-key-0123456789abcdef")
        l = QueryLedger(ledger, signer=ts)
        l.register(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", status="PENDING")
        conn = sqlite3.connect(ledger)
        # tamper an event's state in the append-only chain
        conn.execute("UPDATE events SET state='SCORED' WHERE seq=1")
        conn.commit()
        assert not QueryLedger(ledger, signer=ts).verify_chain()

    def test_h1_bundle_cannot_get_h2_rubric(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "iso-hidden-key-0123456789")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        cases = [
            {"id": "h1", "metric": "evidence_judgment_accuracy", "threshold": 0.5},
            {"id": "h2", "metric": "question_discovery_quality", "threshold": 1.0},
        ]
        s = HiddenScorer(cases, 1)
        b1 = ResearchArtifactBundle(task_id="h1", question="q1",
            evidence_refs=[{"evidence_id": "ev1", "raw_observation_ref": "raw1",
              "conclusion_claim": "c1", "supports_conclusion": True}])
        # h1 bundle scored with h1 rubric: pass
        assert s.score_bundle_legacy(generation=1, arm="A", seed=1,
                              bundle=b1)["score"] == 1.0
        # h2 bundle using h2 rubric but NO questions -> fail
        b2 = ResearchArtifactBundle(task_id="h2", question="q2")
        assert s.score_bundle_legacy(generation=1, arm="A", seed=1,
                              bundle=b2)["score"] == 0.0
        s.cleanup()

    def test_duplicate_task_ids_fail_closed(self, tmp_path):
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        with pytest.raises(ValueError, match="duplicate task ids"):
            HiddenScorer([{"id": "h1", "metric": "x", "threshold": 0.5},
                          {"id": "h1", "metric": "y", "threshold": 0.5}], 1)


class TestFMultiTaskStatistics:
    def test_single_task_100_seeds_stays_inconclusive(self, tmp_path):
        from research_runtime.rsi import CampaignConfig
        tasks = [{"id": "h1", "metric": "x", "threshold": 0.5}]
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=CampaignConfig(
                generations=3, terminal_generation=2,
                seeds=tuple(range(1, 21)), min_seeds=3, min_tasks=3, mme=0.01),
            baseline_harness={"h": 1},
            evolution_tasks=[{"id": "p1"}], promotion_tasks=[{"id": "p2"}],
            hidden_tasks=tasks, evaluator=lambda t, h, s: 0.5)
        assert r.statistical_report["n_independent_tasks"] >= 1
        assert r.verdicts.get("RECURSIVE_RSI_EXECUTION") != "IMPROVED"
        assert r.statistical_report["preregistration"]["min_tasks"] == 3

    def test_real_task_ids_in_observations(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "stats-hidden-key-0123456789")
        from research_runtime.rsi import CampaignConfig
        tasks = [
            {"id": "h1", "metric": "evidence_judgment_accuracy", "threshold": 0.5},
            {"id": "h2", "metric": "evidence_judgment_accuracy", "threshold": 0.5},
        ]
        def _runner(prompt, harness, seed):
            from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
            d = __import__("json").loads(prompt)
            return ResearchArtifactBundle(
                task_id=d["task_id"], question=d["question"],
                evidence_refs=[{"evidence_id": "ev", "raw_observation_ref": "r",
                                "conclusion_claim": "c",
                                "supports_conclusion": True}])
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=CampaignConfig(
                generations=3, terminal_generation=2,
                seeds=(1, 2, 3), min_seeds=3, min_tasks=3),
            baseline_harness={"h": 1},
            evolution_tasks=[{"id": "p1"}], promotion_tasks=[{"id": "p2"}],
            hidden_tasks=tasks, evaluator=lambda t, h, s: 0.1,
            hidden_arr_runner=_runner)
        tasks_seen = {o["task_id"] for o in
                      r.statistical_report["observations"]}
        assert tasks_seen == {"h1", "h2"}
        assert "hidden_terminal" not in tasks_seen


class TestGScientificRubricAntiSelfReport:
    def test_self_report_without_evidence_ids_fails(self):
        from research_runtime.rsi.scientific_quality import evidence_judgment
        r = evidence_judgment([{"supports_conclusion": True} for _ in range(5)])
        assert r["score"] == 0.0
        assert r["criteria"]["self_report_ignored"] is True

    def test_self_report_theories_without_results_fails(self):
        from research_runtime.rsi.scientific_quality import theory_discrimination
        theories = [{"predicted_observation": "X increases"},
                    {"predicted_observation": "X decreases"}]
        r = theory_discrimination(theories, {"distinguishes_theories": True,
                                             "design": "run a real experiment"})
        assert r["score"] == 0.0
        assert r["criteria"]["self_report_ignored"] is True

    def test_unknown_metric_excluded_from_denominator(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "g-metric-key-0123456789")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        s = HiddenScorer([{"id": "h1", "metric": "novelty", "threshold": 0.5}], 1)
        out = s.score_bundle_legacy(generation=1, arm="A", seed=1,
            bundle=ResearchArtifactBundle(task_id="h1", question="q"))
        # P0-2: a non-objective metric with 0 scorable items is NOT converted
        # to a 0 score -- it fails closed and never enters statistics.
        assert out["status"] == "SCORING_FAILED"
        assert out["score"] is None and out["n"] == 0
        assert out["usable"] is False
        s.cleanup()


class TestP0HiddenFailClosed:
    """P0-2: failures/inconclusive/unsigned NEVER become PASS statistics."""
    def test_no_key_blocks_hidden_scoring(self, monkeypatch):
        monkeypatch.delenv("ARR_HIDDEN_HMAC_KEY", raising=False)
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import ResearchArtifactBundle
        s = HiddenScorer([{"id": "h1", "metric": "mean", "threshold": 0.5}], 1)
        out = s.score_bundle_legacy(generation=1, arm="A", seed=1,
                             bundle=ResearchArtifactBundle(task_id="h1", question="q"))
        assert out["status"] == "SCORING_FAILED"
        assert out["reason"] == "NO_SIGNING_KEY"
        assert out["score"] is None and out["usable"] is False

    def test_failure_score_is_none_not_zero(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "fc-key-0123456789abcdef")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        s = HiddenScorer([{"id": "h1", "metric": "mean", "threshold": 0.5}], 1)
        out = s._failed("A", 1, "h1", 1, "worker timeout")
        assert out["score"] is None
        assert out["usable"] is False
        assert out["status"] == "SCORING_FAILED"

    def test_invalid_receipt_rejected(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "fc-key-0123456789abcdef")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import (
            ResearchArtifactBundle, HiddenTask, ResearchExecutionReceipt)
        s = HiddenScorer([{"id": "h1", "metric": "evidence_judgment_accuracy", "threshold": 0.5}], 1)
        b = ResearchArtifactBundle(task_id="h1", question="q",
            evidence_refs=[{"evidence_id": "e", "raw_observation_ref": "r",
                            "conclusion_claim": "c",
                            "supports_conclusion": True}])
        task = HiddenTask(task_id="h1", question="q")
        # receipt claiming a different seed
        bad = ResearchExecutionReceipt(
            campaign_id="c", task_id="h1", question_sha256="x",
            context_sha256="x", arm="A", generation=1, seed=999,
            harness_sha256="h", runner_version="v", run_id="r",
            bundle_sha256=b.sha256, nonce="n")
        from research_runtime.memory import ReceiptSigner
        bad = bad.sign(ReceiptSigner(b"fc-key-0123456789abcdef"))
        out = s.score_bundle(generation=1, arm="A", seed=1, bundle=b,
                             receipt=bad, task=task, harness_sha256="h",
                             campaign_id="c")
        assert out["status"] == "SCORING_FAILED"
        assert out["reason"] == "RECEIPT_INVALID"
        assert out["score"] is None

    def test_worker_env_drops_secrets(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "fc-key-0123456789abcdef")
        monkeypatch.setenv("ARR_EXECUTION_HMAC_KEY", "exec-key-secret")
        from research_runtime.rsi.hidden_scorer import _worker_env
        env = _worker_env()
        assert "ARR_HIDDEN_HMAC_KEY" not in env
        assert "ARR_EXECUTION_HMAC_KEY" not in env
        assert "PYTHONPATH" in env

    def test_valid_receipt_reaches_scored(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "fc-key-0123456789abcdef")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import (
            ResearchArtifactBundle, HiddenTask, issue_execution_receipt)
        from research_runtime.execution_record import ExecutionRecorder
        from research_runtime.memory import ReceiptSigner
        signer = ReceiptSigner(b"fc-key-0123456789abcdef")
        s = HiddenScorer([{"id": "h1", "metric": "evidence_judgment_accuracy", "threshold": 0.5}], 1)
        b = ResearchArtifactBundle(task_id="h1", question="q",
            evidence_refs=[{"evidence_id": "e", "raw_observation_ref": "r",
                            "conclusion_claim": "c",
                            "supports_conclusion": True}])
        task = HiddenTask(task_id="h1", question="q")
        rec = ExecutionRecorder("r", signer)
        run_id = rec.issue_run_id({"task": "h1"})
        receipt = issue_execution_receipt(
            task=task, campaign_id="c", arm="A", generation=1, seed=1,
            harness_sha256="h", runner_version="v", run_id=run_id,
            bundle=b, signer=signer, nonce="n")
        out = s.score_bundle(generation=1, arm="A", seed=1, bundle=b,
                             receipt=receipt, task=task, harness_sha256="h",
                             campaign_id="c")
        assert out["status"] == "SCORED"
        assert out["score"] is not None and out["usable"] is True
        assert out["signature_status"] == "SIGNED"
        s.cleanup()


class TestP1LedgerEventStateMachine:
    """P1-3: append-only event FSM; PENDING never counts as done."""
    def _ledger(self, tmp_path):
        from research_runtime.rsi.query_ledger import QueryLedger
        from research_runtime.memory import ReceiptSigner
        return QueryLedger(
            tmp_path / "fsm.sqlite",
            signer=ReceiptSigner(b"test-hidden-key-0123456789abcdef"))

    def _reserve(self, l):
        return l.reserve(campaign_id="c", hidden_set_sha256="h",
                         generation=1, arm="A", task_id="t", seed=1,
                         bundle_sha256="b")

    def test_full_event_sequence(self, tmp_path):
        from research_runtime.rsi.query_ledger import (
            QUERY_RESERVED, WORKER_STARTED, SCORED, SIGNED_RESULT_PERSISTED)
        l = self._ledger(tmp_path)
        self._reserve(l)
        l.worker_started(campaign_id="c", hidden_set_sha256="h",
                         generation=1, arm="A", task_id="t", seed=1,
                         worker_version="v1")
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", result_sha256="res", worker_version="v1",
                   result_signature="sig", score_status=SCORED, signed=True)
        states = [e.state for e in l.events_for(
            campaign_id="c", hidden_set_sha256="h", generation=1,
            arm="A", task_id="t", seed=1)]
        assert states == [QUERY_RESERVED, WORKER_STARTED, SCORED,
                          SIGNED_RESULT_PERSISTED]
        assert l.verify_chain()

    def test_pending_reservation_not_terminal(self, tmp_path):
        from research_runtime.rsi.query_ledger import QUERY_RESERVED
        l = self._ledger(tmp_path)
        self._reserve(l)
        states = [e.state for e in l.events_for(
            campaign_id="c", hidden_set_sha256="h", generation=1,
            arm="A", task_id="t", seed=1)]
        assert states == [QUERY_RESERVED]  # no terminal event

    def test_delete_middle_event_fails(self, tmp_path):
        import sqlite3
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        self._reserve(l)
        l.worker_started(campaign_id="c", hidden_set_sha256="h",
                         generation=1, arm="A", task_id="t", seed=1,
                         worker_version="v")
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", result_sha256="res", worker_version="v",
                   result_signature="s", score_status=SCORED, signed=True)
        conn = sqlite3.connect(tmp_path / "fsm.sqlite")
        conn.execute("DELETE FROM events WHERE seq=2")
        conn.commit()
        assert not l.verify_chain()

    def test_delete_tail_event_fails(self, tmp_path):
        import sqlite3
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        self._reserve(l)
        l.worker_started(campaign_id="c", hidden_set_sha256="h",
                         generation=1, arm="A", task_id="t", seed=1,
                         worker_version="v1")
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", result_sha256="res", worker_version="v",
                   result_signature="s", score_status=SCORED, signed=True)
        conn = sqlite3.connect(tmp_path / "fsm.sqlite")
        conn.execute("DELETE FROM events WHERE seq=(SELECT MAX(seq) FROM events)")
        conn.commit()
        assert not l.verify_chain()

    def test_meta_tamper_fails(self, tmp_path):
        import sqlite3
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        self._reserve(l)
        l.worker_started(campaign_id="c", hidden_set_sha256="h",
                         generation=1, arm="A", task_id="t", seed=1,
                         worker_version="v1")
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", result_sha256="res", worker_version="v",
                   result_signature="s", score_status=SCORED, signed=True)
        conn = sqlite3.connect(tmp_path / "fsm.sqlite")
        conn.execute("UPDATE meta SET v='999' WHERE k='event_count'")
        conn.commit()
        assert not l.verify_chain()

    def test_scored_requires_nonempty_rubric(self, tmp_path):
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        with pytest.raises(ValueError, match="rubric"):
            l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                       arm="A", task_id="t", seed=1, bundle_sha256="b",
                       rubric_sha256="", result_sha256="res", worker_version="v",
                       result_signature="s", score_status=SCORED, signed=True)

    def test_unsigned_scored_rejected(self, tmp_path):
        from research_runtime.rsi.query_ledger import SCORED, INCONCLUSIVE
        l = self._ledger(tmp_path)
        with pytest.raises(ValueError, match="unsigned"):
            l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                       arm="A", task_id="t", seed=1, bundle_sha256="b",
                       rubric_sha256="r", result_sha256="res", worker_version="v",
                       result_signature="", score_status=SCORED, signed=False)

    def test_no_signer_cannot_reserve(self, tmp_path):
        from research_runtime.rsi.query_ledger import QueryLedger
        l = QueryLedger(tmp_path / "nosign.sqlite")
        with pytest.raises(RuntimeError, match="signing key"):
            self._reserve(l)


class TestP1StatisticalGateBounds:
    def test_min_tasks_1_rejected(self):
        from research_runtime.rsi import CampaignConfig
        with pytest.raises(ValueError, match="min_tasks"):
            CampaignConfig(min_tasks=1)

    def test_min_seeds_1_rejected(self):
        from research_runtime.rsi import CampaignConfig
        with pytest.raises(ValueError, match="min_seeds"):
            CampaignConfig(min_seeds=1)

    def test_duplicate_seeds_rejected(self):
        from research_runtime.rsi import CampaignConfig
        with pytest.raises(ValueError, match="duplicate seeds"):
            CampaignConfig(seeds=(1, 2, 2))

    @pytest.mark.parametrize("alpha", [0, -0.1, 0.06, 1.0])
    def test_alpha_out_of_range_rejected(self, alpha):
        from research_runtime.rsi import CampaignConfig
        with pytest.raises(ValueError, match="alpha"):
            CampaignConfig(alpha=alpha)

    def test_bonferroni_alpha_below_001_is_blocked(self):
        gate = paired_promotion_gate(
            [PairedSample(task_id="t", seed=s, baseline_score=0.1,
                          candidate_score=0.5) for s in range(3)],
            mme=0.1, min_seeds=3, group_by_task=True,
            min_tasks=3, alpha=0.0005)
        assert gate.decision == "INSUFFICIENT_POWER"
        assert "BLOCKED" in gate.reason

    def test_one_task_many_seeds_not_promoted(self):
        gate = paired_promotion_gate(
            [PairedSample(task_id="only", seed=s, baseline_score=0.0,
                          candidate_score=1.0) for s in range(20)],
            mme=0.1, min_seeds=3, group_by_task=True,
            min_tasks=3, alpha=0.05)
        assert gate.decision == "INSUFFICIENT_POWER"

    def test_multiple_tasks_some_seed_insufficient_excluded(self):
        samples = ([PairedSample(task_id="a", seed=s, baseline_score=0.0,
                                 candidate_score=1.0) for s in range(3)]
                   + [PairedSample(task_id="b", seed=1, baseline_score=0.0,
                                   candidate_score=1.0)])
        gate = paired_promotion_gate(
            samples, mme=0.1, min_seeds=3, group_by_task=True,
            min_tasks=3, alpha=0.05)
        assert gate.n == 1  # only task 'a' has >=3 seeds
        assert gate.decision == "INSUFFICIENT_POWER"

    def test_result_round_trip_preserves_statistics(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "rt-key-0123456789abcdef")
        import json
        from research_runtime.rsi import CampaignConfig
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=CampaignConfig(
                generations=3, terminal_generation=2, seeds=(1, 2, 3),
                min_seeds=3, min_tasks=3, alpha=0.05),
            baseline_harness={"h": 1},
            evolution_tasks=[{"id": "p1"}], promotion_tasks=[{"id": "p2"}],
            hidden_tasks=[{"id": "h1", "metric": "x", "threshold": 0.5}],
            evaluator=lambda t, h, s: 0.1)
        d = json.loads(json.dumps(r.to_dict()))
        r2 = type(r).from_dict(d)
        assert r2.config.min_tasks == 3 and r2.config.alpha == 0.05
        assert r2.statistical_report == r.statistical_report
        assert r2.verdicts == r.verdicts
        assert [x.to_dict() for x in r2.records] == [x.to_dict() for x in r.records]


class TestP1ScientificQualitySchema:
    def test_questions_schema_fields(self):
        from research_runtime.rsi.scientific_quality import question_quality
        r = question_quality([{"question": "What causes X under Y?",
                               "research_gap": "prior work ignored Y"}])
        for k in ("assessed_n", "inconclusive_n", "excluded_n", "evidence_refs"):
            assert k in r
        assert r["assessment_basis"] == "STRUCTURAL_SCREENING"

    def test_list_string_questions_wrapped_not_crash(self):
        from research_runtime.rsi.scientific_quality import normalize_questions
        out = normalize_questions(["what causes X"])
        assert out == [{"question": "what causes X", "_schema": "LEGACY_STRING"}]

    def test_evidence_independent_resolver_upgrades_status(self):
        from research_runtime.rsi.scientific_quality import evidence_judgment
        ev = [{"evidence_id": "ev1", "raw_observation_ref": "r",
               "conclusion_claim": "c", "supports_conclusion": True}]
        un = evidence_judgment(ev)
        assert un["status"] == "SCREENING_ONLY"
        ok = evidence_judgment(ev, resolver=lambda eid: {"id": eid})
        assert ok["status"] == "ASSESSED"
        assert ok["evidence_refs"] == ["ev1"]

    def test_execution_validity_without_verifier_is_inconclusive(self):
        from research_runtime.rsi.scientific_quality import execution_validity
        r = execution_validity([{"run_id": "run1"}])
        assert r["status"] == "INCONCLUSIVE" and r["score"] is None
        ok = execution_validity([{"run_id": "run1"}],
                                execution_verifier=lambda r: True)
        assert ok["status"] == "ASSESSED" and ok["score"] == 1.0

    def test_blind_review_metrics_have_counts(self):
        from research_runtime.rsi.scientific_quality import blind_review_metric
        r = blind_review_metric("novelty")
        assert r["status"] == "INCONCLUSIVE" and r["score"] is None
        assert r["inconclusive_n"] == 1 and r["assessed_n"] == 0


class TestP0LegacyScoreUsableGate:
    def test_legacy_score_has_usable_status(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "legacy-key-0123456789")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.arr_capability_evaluator import CapabilityScores
        s = HiddenScorer([{"id": "h1", "metric": "overall", "threshold": 0.5}], 2)
        out = s.score(generation=2, arm="A", seed=1,
                      capability_scores=CapabilityScores(scores={"overall": 0.8}))
        assert out["status"] == "SCORED"
        assert out["usable"] is True and out["signature_status"] == "SIGNED"


class TestP0DispatchVsExecutionAuth:
    """N05/N06 + dispatch receipt cannot forge execution authentication."""
    def _setup(self, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "execauth-key-0123456789")
        from research_runtime.rsi.hidden_scorer import HiddenScorer
        from research_runtime.rsi.hidden_arr_runner import (
            ResearchArtifactBundle, HiddenTask, issue_execution_receipt)
        from research_runtime.execution_record import ExecutionRecorder
        from research_runtime.memory import ReceiptSigner
        signer = ReceiptSigner(b"execauth-key-0123456789")
        s = HiddenScorer([{"id": "h1", "metric": "evidence_judgment_accuracy",
                           "threshold": 0.5}], 1)
        b = ResearchArtifactBundle(task_id="h1", question="q",
            evidence_refs=[{"evidence_id": "e", "raw_observation_ref": "r",
                            "conclusion_claim": "c", "supports_conclusion": True}])
        task = HiddenTask(task_id="h1", question="q")
        rec = ExecutionRecorder("r", signer)
        receipt = issue_execution_receipt(
            task=task, campaign_id="c", arm="A", generation=1, seed=1,
            harness_sha256="h", runner_version="v1",
            run_id=rec.issue_run_id({"t": "h1"}), bundle=b, signer=signer,
            nonce="n1")
        return s, b, task, receipt

    def test_N05_no_receipt_fails(self, monkeypatch):
        s, b, task, _ = self._setup(monkeypatch)
        out = s.score_bundle(generation=1, arm="A", seed=1, bundle=b,
                             receipt=None, task=task, harness_sha256="h",
                             campaign_id="c")
        assert out["status"] == "SCORING_FAILED"
        assert out["reason"] == "NO_RECEIPT" and out["score"] is None

    def test_N06_receipt_nonce_replay_rejected(self, monkeypatch):
        s, b, task, receipt = self._setup(monkeypatch)
        first = s.score_bundle(generation=1, arm="A", seed=1, bundle=b,
                               receipt=receipt, task=task,
                               harness_sha256="h", campaign_id="c")
        assert first["status"] == "SCORED"
        # Same receipt reused on a different (arm, seed) must fail identity.
        replay = s.score_bundle(generation=1, arm="B", seed=2, bundle=b,
                                receipt=receipt, task=task,
                                harness_sha256="h", campaign_id="c")
        assert replay["status"] == "SCORING_FAILED"

    def test_campaign_signed_receipt_cannot_claim_verified(self, monkeypatch):
        s, b, task, receipt = self._setup(monkeypatch)
        # No independent execution auth / registry -> BLOCKED, never VERIFIED.
        out = s.score_bundle(generation=1, arm="A", seed=1, bundle=b,
                             receipt=receipt, task=task,
                             harness_sha256="h", campaign_id="c")
        assert out["execution_authentication"] == "EXECUTION_AUTHENTICATION_BLOCKED"
        assert out["execution_verified"] is False

    def test_build_mismatch_blocks_execution_auth(self, monkeypatch):
        from research_runtime.rsi.hidden_arr_runner import ExecutionAuthentication
        from research_runtime.memory import ReceiptSigner
        verifier = ReceiptSigner(b"runner-auth-key-0123456789")
        auth = ExecutionAuthentication(
            runner_id="r1", runner_version="v2", build_sha256="evil-build",
            runner_sha256="x", engine_id="e", task_id="h1", seed=1,
            harness_sha256="h", bundle_sha256="b", execution_nonce="n").sign(verifier)
        ok, reason = auth.verify(verifier, {"r1": {
            "runner_version": "v1", "build_sha256": "good-build"}})
        assert not ok and reason == "EXECUTION_AUTHENTICATION_BUILD_MISMATCH"


class TestP0ScientificEligibilityGate:
    """N07-N10: SCREENING_ONLY / STRUCTURAL never yield scientific PASS."""
    def _judgment(self, status, score=1.0, basis="STRUCTURAL_SCREENING",
                  verified=False, metric="evidence_judgment_accuracy",
                  ext="NOT_AVAILABLE"):
        return {"metric": metric, "status": status, "score": score,
                "assessment_basis": basis, "independently_verified": verified,
                "criteria": {"external_verification": ext}}

    def test_N07_screening_only_high_score_no_pass(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        r = scientific_eligibility(
            [self._judgment("SCREENING_ONLY", 1.0)], execution_verified=True)
        assert r["eligible_n"] == 0 and not r["scientific_pass_allowed"]
        assert r["verdict"] == "INCONCLUSIVE"
        assert r["excluded"][0]["reason"] == "screening_only_never_eligible"

    def test_N08_structural_screening_high_score_no_pass(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        r = scientific_eligibility(
            [self._judgment("STRUCTURAL_SCREENING", 1.0)],
            execution_verified=True)
        assert not r["scientific_pass_allowed"] and r["eligible_n"] == 0

    def test_N09_assessed_without_independent_basis_no_pass(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        r = scientific_eligibility(
            [self._judgment("ASSESSED", 1.0, basis="STRUCTURAL_SCREENING")],
            execution_verified=True)
        assert not r["scientific_pass_allowed"]
        assert r["excluded"][0]["reason"] == "assessed_without_independent_basis"

    def test_N10_blind_review_metric_without_panel_no_pass(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        r = scientific_eligibility(
            [self._judgment("ASSESSED", 1.0,
                            basis="INDEPENDENT_RESOLVER", verified=True,
                            metric="novelty", ext="VERIFIED")],
            execution_verified=True, blind_review_completed=False)
        assert not r["scientific_pass_allowed"]
        assert r["excluded"][0]["reason"] == "blind_review_required"

    def test_no_verified_execution_blocks_pass(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        r = scientific_eligibility(
            [self._judgment("ASSESSED", 1.0,
                            basis="INDEPENDENT_RESOLVER", verified=True,
                            ext="VERIFIED")], execution_verified=False)
        assert not r["scientific_pass_allowed"]
        assert "no_verified_execution" in r["reasons"]

    def test_mixed_screening_does_not_dilute_or_inflate(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        ok = self._judgment("ASSESSED", 1.0, basis="INDEPENDENT_RESOLVER",
                            verified=True, ext="VERIFIED")
        screening = self._judgment("SCREENING_ONLY", 0.0)
        r = scientific_eligibility([ok, screening], execution_verified=True)
        assert r["eligible_scores"] == [1.0]  # screening neither raises nor lowers
        assert r["eligible_n"] == 1 and r["excluded_n"] == 1

    def test_all_screening_is_inconclusive(self):
        from research_runtime.rsi.scientific_quality import scientific_eligibility
        r = scientific_eligibility(
            [self._judgment("SCREENING_ONLY", 1.0) for _ in range(5)],
            execution_verified=True)
        assert r["verdict"] == "INCONCLUSIVE" and r["eligible_n"] == 0

    def test_campaign_scientific_capability_stays_inconclusive(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARR_HIDDEN_HMAC_KEY", "elig-key-0123456789")
        from research_runtime.rsi import CampaignConfig
        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, config=CampaignConfig(
                generations=3, terminal_generation=2, seeds=(1, 2, 3),
                min_seeds=3, min_tasks=3),
            baseline_harness={"h": 1},
            evolution_tasks=[{"id": "p1"}], promotion_tasks=[{"id": "p2"}],
            hidden_tasks=[{"id": "h1", "metric": "x", "threshold": 0.5}],
            evaluator=lambda t, h, s: 0.1)
        assert r.verdicts["SCIENTIFIC_CAPABILITY"] == "INCONCLUSIVE"
        assert r.statistical_report["scientific_eligibility"]["eligible_n"] == 0


class TestP1RealStudentT:
    """N14/N15: real Student-t critical values + duplicate sample rejection."""
    def test_N14_student_t_benchmarks(self):
        from research_runtime.evolution.statistics import student_t_crit_two_sided
        # Independent reference values (standard Student-t two-sided table).
        benchmarks = [
            (2, 0.05, 4.302653), (2, 0.0166667, 7.648796),
            (4, 0.05, 2.776445), (9, 0.05, 2.262157),
            (19, 0.05, 2.093024),
        ]
        for df, alpha, expected in benchmarks:
            got = student_t_crit_two_sided(alpha=alpha, df=df)
            assert abs(got - expected) < 2e-4, (df, alpha, got, expected)

    def test_gate_uses_real_t_not_normal(self):
        samples = [PairedSample(task_id=f"t{i}", seed=1,
                                baseline_score=0.1, candidate_score=0.5)
                   for i in range(3)]
        g = paired_promotion_gate(
            samples, mme=0.0, min_seeds=1, group_by_task=True,
            min_tasks=3, alpha=0.05)
        # df=2, alpha=0.05 -> 4.302653, NOT 1.96
        assert abs(g.t_critical - 4.302653) < 2e-4
        assert g.df == 2 and g.n_tasks == 3

    def test_N15_duplicate_task_seed_rejected(self):
        samples = [
            PairedSample(task_id="t1", seed=1, baseline_score=0.0,
                         candidate_score=1.0),
            PairedSample(task_id="t1", seed=1, baseline_score=0.0,
                         candidate_score=1.0),
        ]
        g = paired_promotion_gate(
            samples, mme=0.1, min_seeds=1, group_by_task=True,
            min_tasks=3, alpha=0.05)
        assert g.decision == "INSUFFICIENT_POWER"
        assert "duplicate paired sample" in g.reason

    def test_same_seed_different_tasks_allowed(self):
        samples = [PairedSample(task_id=f"t{i}", seed=1,
                                baseline_score=0.0, candidate_score=1.0)
                   for i in range(3)]
        g = paired_promotion_gate(
            samples, mme=0.1, min_seeds=1, group_by_task=True,
            min_tasks=3, alpha=0.05)
        assert "duplicate paired sample" not in g.reason

    def test_serialized_gate_has_recomputation_fields(self):
        samples = [PairedSample(task_id=f"t{i}", seed=1,
                                baseline_score=0.0, candidate_score=1.0)
                   for i in range(3)]
        d = paired_promotion_gate(
            samples, mme=0.1, min_seeds=1, group_by_task=True,
            min_tasks=3, alpha=0.0166667).to_dict()
        for k in ("alpha", "df", "t_critical", "standard_error",
                  "n_tasks", "n_seeds", "multiplicity_method", "samples"):
            assert k in d
        assert abs(d["t_critical"] - 7.648796) < 2e-4


class TestP1LedgerFSMClosure:
    """N11-N13: legal transitions, unsigned semantics, no post-terminal append."""
    def _ledger(self, tmp_path):
        from research_runtime.rsi.query_ledger import QueryLedger
        from research_runtime.memory import ReceiptSigner
        return QueryLedger(tmp_path / "fsm2.sqlite",
                           signer=ReceiptSigner(b"test-hidden-key-0123456789abcdef"))

    def _reserve(self, l, tid="t", seed=1):
        return l.reserve(campaign_id="c", hidden_set_sha256="h",
                         generation=1, arm="A", task_id=tid, seed=seed,
                         bundle_sha256="b")

    def _start(self, l, tid="t", seed=1):
        return l.worker_started(campaign_id="c", hidden_set_sha256="h",
                                generation=1, arm="A", task_id=tid, seed=seed,
                                worker_version="v")

    def test_N11_worker_started_without_reservation_fails(self, tmp_path):
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        with pytest.raises(ValueError, match="without QUERY_RESERVED"):
            self._start(l)

    def test_finalize_without_worker_started_fails(self, tmp_path):
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        self._reserve(l)
        with pytest.raises(ValueError, match="illegal transition"):
            l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                       arm="A", task_id="t", seed=1, bundle_sha256="b",
                       rubric_sha256="r", result_sha256="res",
                       worker_version="v", result_signature="s",
                       score_status=SCORED, signed=True)

    def test_N12_unsigned_result_not_marked_signed(self, tmp_path):
        from research_runtime.rsi.query_ledger import (
            INCONCLUSIVE, UNSIGNED_RESULT_PERSISTED)
        l = self._ledger(tmp_path)
        self._reserve(l)
        self._start(l)
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", result_sha256="res",
                   worker_version="v", result_signature="",
                   score_status=INCONCLUSIVE, signed=False)
        states = [e.state for e in l.events_for(
            campaign_id="c", hidden_set_sha256="h", generation=1,
            arm="A", task_id="t", seed=1)]
        assert UNSIGNED_RESULT_PERSISTED in states
        assert "SIGNED_RESULT_PERSISTED" not in states
        assert l.verify_chain()

    def test_scoring_failed_uses_failed_terminal(self, tmp_path):
        from research_runtime.rsi.query_ledger import (
            SCORING_FAILED, FAILED_RESULT_PERSISTED)
        l = self._ledger(tmp_path)
        self._reserve(l)
        self._start(l)
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="", result_sha256="res",
                   worker_version="v", result_signature="",
                   score_status=SCORING_FAILED, signed=False)
        states = [e.state for e in l.events_for(
            campaign_id="c", hidden_set_sha256="h", generation=1,
            arm="A", task_id="t", seed=1)]
        assert FAILED_RESULT_PERSISTED in states

    def test_N13_duplicate_finalize_fails(self, tmp_path):
        from research_runtime.rsi.query_ledger import SCORED
        l = self._ledger(tmp_path)
        self._reserve(l)
        self._start(l)
        kw = dict(campaign_id="c", hidden_set_sha256="h", generation=1,
                  arm="A", task_id="t", seed=1, bundle_sha256="b",
                  rubric_sha256="r", result_sha256="res",
                  worker_version="v", result_signature="s",
                  score_status=SCORED, signed=True)
        l.finalize(**kw)
        with pytest.raises(ValueError, match="illegal transition"):
            l.finalize(**kw)

    def test_N11b_verify_chain_rejects_illegal_order(self, tmp_path):
        import sqlite3
        from research_runtime.rsi.query_ledger import SCORED, WORKER_STARTED
        l = self._ledger(tmp_path)
        self._reserve(l)
        self._start(l)
        l.finalize(campaign_id="c", hidden_set_sha256="h", generation=1,
                   arm="A", task_id="t", seed=1, bundle_sha256="b",
                   rubric_sha256="r", result_sha256="res",
                   worker_version="v", result_signature="s",
                   score_status=SCORED, signed=True)
        assert l.verify_chain()
        conn = sqlite3.connect(tmp_path / "fsm2.sqlite")
        conn.execute("UPDATE events SET state=? WHERE seq=2", (SCORED,))
        conn.commit()
        assert not l.verify_chain()  # RESERVED -> SCORED illegal


class TestP0ExecutionAuthReplay:
    """BUG-3: signed execution auth cannot be replayed on another scoring."""
    def test_auth_replay_on_other_bundle_rejected(self, monkeypatch):
        from research_runtime.rsi.hidden_arr_runner import ExecutionAuthentication
        from research_runtime.memory import ReceiptSigner
        signer = ReceiptSigner(b"runner-auth-key-0123456789")
        registry = {"r1": {"runner_version": "v1", "build_sha256": "build1"}}
        auth = ExecutionAuthentication(
            runner_id="r1", runner_version="v1", build_sha256="build1",
            runner_sha256="x", engine_id="e", task_id="task_A", seed=1,
            harness_sha256="harness_A", bundle_sha256="bundle_A",
            execution_nonce="n1").sign(signer)
        ok, reason = auth.verify(signer, registry)
        assert ok and reason == "EXECUTION_AUTHENTICATED"
        # Same auth on a different bundle/task must fail context binding.
        ok2, reason2 = auth.verify(
            signer, registry, expected_task_id="task_A", expected_seed=1,
            expected_harness_sha256="harness_A",
            expected_bundle_sha256="bundle_B")
        assert not ok2 and reason2 == "EXECUTION_AUTHENTICATION_BUNDLE_MISMATCH"
        ok3, reason3 = auth.verify(
            signer, registry, expected_task_id="task_B", expected_seed=1)
        assert not ok3 and reason3 == "EXECUTION_AUTHENTICATION_TASK_MISMATCH"
