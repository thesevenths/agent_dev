"""RSI campaign tests: arm isolation, hidden test isolation, honest verdicts."""
from __future__ import annotations

import pytest

from research_runtime.rsi import (
    ARM_NAMES,
    CampaignConfig,
    HiddenTestLeakageError,
    run_recursive_harness_rsi_campaign,
)
from research_runtime.rsi.campaign import HiddenTestSet


def _evaluator(tasks, harness):
    # Test double: promotion set scores higher than evolution set so the
    # promotion gate can actually fire. A real campaign injects the
    # adaptive_runtime gate instead of this stub.
    base = harness.get("score", 0.5)
    if tasks and tasks[0].get("id") == "p1":
        return base + 0.2
    return base


def _improver(harness, experiences, arm):
    return {**harness, "score": harness.get("score", 0.5) + 0.1}


class TestHiddenTestIsolation:
    def test_hidden_cannot_be_queried_early(self):
        hidden = HiddenTestSet([{"id": "h1"}], terminal_generation=2)
        with pytest.raises(HiddenTestLeakageError, match="only be evaluated"):
            hidden.evaluate(generation=0, evaluator=lambda cases, g: 1.0)

    def test_hidden_can_be_evaluated_at_terminal(self):
        hidden = HiddenTestSet([{"id": "h1"}], terminal_generation=2)
        v = hidden.evaluate(generation=2, evaluator=lambda cases, g: 0.8)
        assert v == 0.8
        assert hidden.accessed_at == 2


class TestCampaign:
    def setup_method(self):
        self.cfg = CampaignConfig(generations=3, seeds=(1, 2), budget_per_generation=10)
        self.kwargs = dict(
            config=self.cfg,
            baseline_harness={"score": 0.5},
            evolution_tasks=[{"id": "e1"}],
            promotion_tasks=[{"id": "p1"}],
            hidden_tasks=[{"id": "h1"}],
            evaluator=_evaluator,
            improver=_improver,
        )

    def test_four_arms_declared(self):
        assert list(ARM_NAMES) == ["STATIC_BASELINE", "MEMORY_ONLY",
                                   "HARNESS_OPTIMIZATION", "RECURSIVE_RSI"]

    def test_all_arms_run_same_generations_and_seeds(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        assert len(r.records) == 4 * 3 * 2  # 4 arms x 3 gens x 2 seeds
        for arm in ARM_NAMES:
            arm_records = [x for x in r.records if x.arm == arm]
            assert {x.generation for x in arm_records} == {0, 1, 2}
            assert {x.seed for x in arm_records} == {1, 2}

    def test_static_baseline_harness_never_changes(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        static = [x for x in r.records if x.arm == "STATIC_BASELINE"]
        assert len({x.harness_sha for x in static}) == 1
        assert all(x.decision == "NOT_RUN" for x in static)

    def test_memory_only_harness_never_changes(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        mem = [x for x in r.records if x.arm == "MEMORY_ONLY"]
        assert len({x.harness_sha for x in mem}) == 1

    def test_harness_optimization_changes_harness(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        opt = [x for x in r.records if x.arm == "HARNESS_OPTIMIZATION"]
        assert len({x.harness_sha for x in opt}) > 1

    def test_hidden_only_at_terminal_generation(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        for rec in r.records:
            if rec.generation != self.cfg.terminal_generation:
                assert rec.hidden_score is None
            else:
                assert rec.hidden_score is not None

    def test_campaign_never_claims_scientific_finding(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        assert r.verdicts["SCIENTIFIC_FINDING"] == "INCONCLUSIVE"

    def test_recursive_improver_not_confused_with_execution_gain(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        assert r.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] == "PASS"
        # Even though harness scores improved, this is NOT a science claim.
        assert r.verdicts["SCIENTIFIC_FINDING"] == "INCONCLUSIVE"

    def test_result_persisted_to_disk(self, tmp_path):
        r = run_recursive_harness_rsi_campaign(root=tmp_path, **self.kwargs)
        assert (tmp_path / "campaign_result.json").exists()
        assert r.hidden_test_sha

    def test_less_than_3_generations_rejected(self):
        with pytest.raises(ValueError, match=">=3 generations"):
            CampaignConfig(generations=2)
