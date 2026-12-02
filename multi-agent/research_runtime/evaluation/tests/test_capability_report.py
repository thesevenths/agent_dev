"""Capability evaluation tests: no engineering PASS laundering."""
from __future__ import annotations

import pytest

from research_runtime.evaluation import (
    CAPABILITY_CLAIMS,
    build_capability_report,
    evaluate_capability,
)


class TestCapabilityVerdicts:
    def test_11_claims_declared(self):
        assert len(CAPABILITY_CLAIMS) == 11
        assert "EXTERNAL_VALIDATION" in CAPABILITY_CLAIMS
        assert "RECURSIVE_HARNESS_IMPROVEMENT_VALIDATED" in CAPABILITY_CLAIMS

    def test_science_boolean_flag_never_passes(self):
        # A boolean + ref strings are CLAIMS, not evidence.
        v = evaluate_capability(
            "SCIENTIFIC_JUDGMENT_VALIDATED", verdict="PASS",
            evidence_refs=("ev1",), independent_review=True)
        assert v.verdict == "INCONCLUSIVE"
        assert v.verification["downgraded"]

    def test_science_pass_allowed_with_verified_evidence_and_review(self):
        def ev(ref, claim):
            return (ref in ("ev1", "ev2") and claim == "RESEARCH_MEMORY_VALIDATED",
                    "verified" if ref in ("ev1", "ev2") else "unknown ref")
        def rev(claim, refs):
            return True, "independent run r2, evaluator_id=e2"
        v = evaluate_capability(
            "RESEARCH_MEMORY_VALIDATED", verdict="PASS",
            evidence_refs=("ev1", "ev2"), independent_review=True,
            evidence_verifier=ev, review_verifier=rev,
            reason="4-arm ablation on 30 scenarios")
        assert v.verdict == "PASS"
        assert all(x["ok"] for x in v.verification["evidence"])

    def test_bad_evidence_ref_downgrades_to_inconclusive(self):
        def ev(ref, claim):
            return False, "ref does not exist"
        def rev(claim, refs):
            return True, "ok"
        v = evaluate_capability(
            "SCIENTIFIC_JUDGMENT_VALIDATED", verdict="PASS",
            evidence_refs=("FAKE",), independent_review=True,
            evidence_verifier=ev, review_verifier=rev)
        assert v.verdict == "INCONCLUSIVE"
        assert "FAKE" in v.reason

    def test_fake_independent_boolean_cannot_pass(self):
        def ev(ref, claim):
            return True, "ok"
        def rev(claim, refs):
            return False, "no independent execution record"
        v = evaluate_capability(
            "SCIENTIFIC_JUDGMENT_VALIDATED", verdict="PASS",
            evidence_refs=("ev1",), independent_review=True,
            evidence_verifier=ev, review_verifier=rev)
        assert v.verdict == "INCONCLUSIVE"
        assert "no independent execution record" in v.reason

    def test_engineering_pass_needs_only_tests(self):
        v = evaluate_capability(
            "ENGINEERING_COMPLETE", verdict="PASS",
            evidence_refs=("pytest:201 passed",))
        assert v.verdict == "PASS"

    def test_unknown_claim_rejected(self):
        with pytest.raises(ValueError, match="unknown"):
            evaluate_capability("EVERYTHING_WORKS", verdict="PASS")


class TestReport:
    def test_missing_claims_are_inconclusive(self, tmp_path):
        report = build_capability_report(
            [evaluate_capability("ENGINEERING_COMPLETE", verdict="PASS",
                                 evidence_refs=("pytest",))],
            output_dir=tmp_path)
        assert len(report["claims"]) == 11
        assert report["summary"]["ENGINEERING_COMPLETE"] == "PASS"
        assert report["summary"]["SCIENTIFIC_JUDGMENT_VALIDATED"] == "INCONCLUSIVE"
        assert report["summary"]["EXTERNAL_VALIDATION"] == "INCONCLUSIVE"

    def test_engineering_pass_does_not_cover_science(self, tmp_path):
        report = build_capability_report(
            [evaluate_capability("ENGINEERING_COMPLETE", verdict="PASS",
                                 evidence_refs=("pytest",))],
            output_dir=tmp_path)
        science = [c for c in report["claims"]
                   if c["claim"] not in ("ENGINEERING_COMPLETE",
                                         "RESEARCH_WORKFLOW_OPERATIONAL")]
        assert all(c["verdict"] != "PASS" for c in science)

    def test_report_persisted_with_hash(self, tmp_path):
        report = build_capability_report([], output_dir=tmp_path)
        assert (tmp_path / "capability_report.json").exists()
        assert report["sha256"]


class TestContractIntegrity:
    def test_assert_frozen_contract_passes(self):
        from research_runtime.protocols import EvaluationContract
        from research_runtime.evaluation import assert_frozen_contract
        c = EvaluationContract(thresholds={"mse": 0.1})
        assert_frozen_contract(c, c.sha256)

    def test_assert_frozen_contract_detects_swap(self):
        from research_runtime.protocols import EvaluationContract
        from research_runtime.evaluation import (
            ContractViolationError, assert_frozen_contract)
        c = EvaluationContract(thresholds={"mse": 0.1})
        with pytest.raises(ContractViolationError, match="contract changed"):
            assert_frozen_contract(c, "different_sha")
