"""P1 tests: task-family leakage and transfer baseline requirements."""
from __future__ import annotations

import pytest

from research_runtime.generalization import (
    build_frozen_split,
    evaluate_transfer,
)


class TestTaskSplit:
    def test_split_is_frozen_and_deterministic(self):
        tasks = [{"id": f"t{i}", "question": f"question {i} about topic{i}"}
                 for i in range(20)]
        a = build_frozen_split(tasks, seed=42)
        b = build_frozen_split(tasks, seed=42)
        assert a.split_sha256 == b.split_sha256
        assert a.is_frozen()
        assert sum(len(x) for x in (a.train, a.method_evolution,
                                    a.validation, a.hidden_unseen)) == 20

    def test_near_duplicate_cannot_cross_splits(self):
        tasks = [
            {"id": "t1", "question": "Does JEPA improve accuracy?"},
            {"id": "t2", "question": "Does JEPA improve accuracy"},  # near dup
            {"id": "t3", "question": "Can seed variance explain gains?"},
            {"id": "t4", "question": "seed variance explain gains"},  # near dup
        ]
        split = build_frozen_split(tasks)
        assert split.rejected_leaks
        all_ids = [t["id"] for g in (split.train, split.method_evolution,
                                     split.validation, split.hidden_unseen) for t in g]
        assert len(all_ids) == len(set(all_ids))


class TestTransfer:
    def test_no_baseline_cannot_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=None,
            transferred_method="m", target_metrics={"mse": 0.1},
            applicability_match=True, metric_direction="lower", metric_name="mse")
        assert r.verdict == "BLOCKED"
        assert "baseline" in r.failure_reason

    def test_below_baseline_cannot_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.9},
            applicability_match=True, metric_direction="lower", metric_name="mse")
        assert r.verdict == "FAIL"
        assert r.transfer_gain < 0

    def test_applicability_mismatch_blocks(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.1},
            applicability_match=False)
        assert r.verdict != "PASS"

    def test_real_gain_can_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.3},
            applicability_match=True, metric_direction="lower", metric_name="mse")
        assert r.verdict == "PASS"
        assert r.transfer_gain == pytest.approx(0.2)
