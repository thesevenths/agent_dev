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


EVIDENCE = ({"evidence_ref": "artifact:domain-matrix#r1",
            "condition": "target domain matches validated source precondition",
            "matched": True},)


def _seed_records(values, *, metric="mse", seeds=(1, 2, 3)):
    return tuple({"seed": s, "metrics": {metric: float(v)}}
                 for s, v in zip(seeds, values))


class TestTransfer:
    def test_no_baseline_cannot_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=None,
            transferred_method="m", target_metrics={"mse": 0.1},
            seed_records=_seed_records((0.1, 0.1, 0.1)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "BLOCKED"
        assert "baseline" in r.failure_reason

    def test_below_baseline_cannot_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.9},
            seed_records=_seed_records((0.9, 0.9, 0.9)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "FAIL"
        assert r.transfer_gain < 0

    def test_applicability_mismatch_blocks(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.1},
            seed_records=_seed_records((0.1, 0.1, 0.1)),
            applicability_match=False)
        assert r.verdict != "PASS"

    def test_real_gain_can_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.3},
            seed_records=_seed_records((0.3, 0.3, 0.3)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "PASS"
        assert r.transfer_gain == pytest.approx(0.2)

    # ---- P0-H1 reverse tests: fake execution paths must not PASS ----
    def test_default_seed_array_is_banned(self):
        with pytest.raises(TypeError, match="unexpected keyword argument 'seeds'"):
            evaluate_transfer(
                source_domain="physics", source_theory="t", source_evidence=("e1",),
                target_domain="finance", target_baseline=0.5,
                transferred_method="m", target_metrics={"mse": 0.1},
                applicability_match=True, applicability_evidence=EVIDENCE,
                metric_direction="lower", metric_name="mse", seeds=(1, 2, 3))

    def test_missing_seed_records_blocks(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.1},
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "BLOCKED"
        assert "per-seed" in r.failure_reason

    def test_two_seed_records_blocks(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.1},
            seed_records=_seed_records((0.1, 0.1)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "BLOCKED"

    def test_self_declared_metrics_cannot_fabricate_pass(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.0},
            seed_records=_seed_records((0.9, 0.9, 0.9)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "FAIL"
        assert r.target_metrics["mse"] == pytest.approx(0.9)

    def test_duplicate_seed_records_blocked(self):
        rec = {"seed": 1, "metrics": {"mse": 0.1}}
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.1},
            seed_records=(rec, dict(rec), dict(rec)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "BLOCKED"
        assert "duplicate" in r.failure_reason


    # ---- P0-H2 reverse tests: a boolean is not applicability evidence ----
    def test_applicability_bool_alone_is_insufficient(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.3},
            seed_records=_seed_records((0.3, 0.3, 0.3)),
            applicability_match=True, metric_direction="lower", metric_name="mse")
        assert r.verdict == "INCONCLUSIVE"
        assert "boolean alone" in r.failure_reason

    def test_applicability_evidence_needs_real_ref_and_match(self):
        for evidence in (
            ({"evidence_ref": "", "condition": "domain match", "matched": True},),
            ({"evidence_ref": "artifact:1", "condition": "", "matched": True},),
            ({"evidence_ref": "artifact:1", "condition": "domain match",
              "matched": False},),
        ):
            r = evaluate_transfer(
                source_domain="physics", source_theory="t", source_evidence=("e1",),
                target_domain="finance", target_baseline=0.5,
                transferred_method="m", target_metrics={"mse": 0.3},
                seed_records=_seed_records((0.3, 0.3, 0.3)),
                applicability_match=True, applicability_evidence=evidence,
                metric_direction="lower", metric_name="mse")
            assert r.verdict == "INCONCLUSIVE"

    def test_valid_applicability_evidence_is_recorded(self):
        r = evaluate_transfer(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", target_metrics={"mse": 0.3},
            seed_records=_seed_records((0.3, 0.3, 0.3)),
            applicability_match=True, applicability_evidence=EVIDENCE,
            metric_direction="lower", metric_name="mse")
        assert r.verdict == "PASS"
        assert "artifact:domain-matrix#r1" in r.applicability_conditions[0]


class TestH2EvidenceRefResolution:
    def test_fake_evidence_ref_rejected_by_resolver(self):
        from research_runtime.generalization import evaluate_transfer
        real = {"e1"}
        base = dict(
            source_domain="physics", source_theory="t", source_evidence=("e1",),
            target_domain="finance", target_baseline=0.5,
            transferred_method="m", applicability_match=True,
            metric_name="mse", metric_direction="lower",
            seed_records=tuple({"seed": s, "metrics": {"mse": 0.3}}
                               for s in (1, 2, 3)),
        )
        ok = evaluate_transfer(**base, applicability_evidence=(
            {"evidence_ref": "e1", "condition": "covariate shift", "matched": True},),
            evidence_resolver=lambda r: r in real)
        assert ok.verdict == "PASS"
        bad = evaluate_transfer(**base, applicability_evidence=(
            {"evidence_ref": "TOTALLY_FAKE", "condition": "x", "matched": True},),
            evidence_resolver=lambda r: r in real)
        assert bad.verdict == "INCONCLUSIVE"
