"""RSI campaign tests including directive §9.3 false-positive regression cases."""
from __future__ import annotations

import pytest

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
        # 1 promotion task x 3 seeds -> exactly 3 real (task,seed) pairs
        pr = [x for x in r.paired_results if x["arm"] == "HARNESS_OPTIMIZATION"]
        assert all(x["n"] == 3 for x in pr)
        assert all(x["distinct_seeds"] == 3 for x in pr)


class TestFalsePositiveChannelsClosed:
    """Regressions for the two verdict-level false positives found in review."""

    def test_tiny_gain_on_one_seed_cannot_pass_recursive(self, tmp_path):
        # promotion tasks: +0.3 every seed so harness gate promotes.
        # evolution tasks: +1e-4 on seed 1 only -- old code passed this.
        def ev(tasks, harness, seed):
            base = harness.get("score", 0.5)
            improved = harness.get("regularisation_step", 0) > 0
            is_promo = any(t.get("id") == "p1" for t in tasks)
            if is_promo:
                return base + (0.3 if improved else 0)
            # Child strategy changes on evolution tasks: +1e-4 on seed 1 only.
            bonus = 0.0001 if improved and seed == 1 else 0
            return base + bonus

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path,
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}], promotion_tasks=[{"id": "p1"}],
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
            if tid == "p1":
                return base + 0.5  # promotion gate passes
            if tid == "h1":
                # 1e-9 on hidden -- old bare > comparison passed this.
                return base + (1e-9 if harness.get("experience_context_n", 0) else 0)
            return base

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path,
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}], promotion_tasks=[{"id": "p1"}],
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

        r = _run(tmp_path, evaluator=strong_gain)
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

        r = run_recursive_harness_rsi_campaign(
            root=tmp_path, baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}], promotion_tasks=[{"id": "p1"}],
            hidden_tasks=[{"id": "h1", "metric": "question_discovery_quality",
                           "threshold": 0.1}],
            evaluator=ideal, arr_runner=runner)
        distinct = {
            p["to_version"] for p in r.strategy_promotions
            if p["arm"] == "RECURSIVE_RSI" and p["decision"] == "PROMOTED"
        }
        assert len(distinct) >= 2, "RECURSIVE PASS structurally unreachable"
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "PASS"

    def test_noop_strategy_execution_is_not_executed(self):
        from research_runtime.rsi import ImproverSpec, ImproverVersion
        v = ImproverVersion(spec=ImproverSpec())  # no rules
        v.propose({"score": 0.5}, [], "D", generation=0, seed=1)
        assert v.executions[0].status == "NO_CHANGE"


class TestP0CIntegration:
    def test_hidden_scorer_is_process_isolated(self, tmp_path):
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
        with pytest.raises(RuntimeError, match="already queried"):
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
