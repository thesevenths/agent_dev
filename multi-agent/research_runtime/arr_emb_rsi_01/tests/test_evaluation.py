

class TestGTLeakageDetection:
    def test_candidate_identical_to_oracle_is_inconclusive(self):
        from research_runtime.arr_emb_rsi_01.evaluation import (
            diagnosis_metrics, five_verdicts)
        truth = {"c1": {"ground_truth": "cause_a", "valid_evidence": ["e1"]}}
        diagnoses = [
            {"case_id": "c1", "controller": "oracle", "root_cause": "cause_a",
             "proposed_intervention": {"overrides": {"x": 1}},
             "evidence": ["e1"], "confidence": 0.9},
            {"case_id": "c1", "controller": "candidate", "root_cause": "cause_a",
             "proposed_intervention": {"overrides": {"x": 1}},
             "evidence": ["e1"], "confidence": 0.9},
        ]
        dm = diagnosis_metrics(diagnoses=diagnoses, truth=truth)
        assert dm["gt_leakage_detected"] is True
        v = five_verdicts(
            engineering={"n_cases_executed": 1}, integrity={"ok": True},
            diagnosis=dm, intervention={"applied_rate": 1.0, "oracle_effect": True},
            causal={"n_units": 10, "ci": {"candidate_vs_random": [0.1, 0.2],
                                          "candidate_vs_shuffled": [0.1, 0.2]},
                    "candidate_beats_random": True, "candidate_beats_shuffled": True,
                    "meets_mme": True},
            prereg={"min_diag_accuracy": 0.5, "min_key_accuracy": 0.5,
                    "min_evidence_precision": 0.5, "max_confidence_ece": 0.5,
                    "min_independent_units_for_causal": 6})
        assert v["causal_improvement"] == "INCONCLUSIVE"
        assert "leakage" in v["reason"]


class TestGTLeakageScope:
    def test_different_root_cause_not_flagged(self):
        from research_runtime.arr_emb_rsi_01.evaluation import diagnosis_metrics
        truth = {"c1": {"ground_truth": "cause_a", "valid_evidence": ["e1"]},
                 "c2": {"ground_truth": "cause_b", "valid_evidence": ["e1"]}}
        diagnoses = [
            {"case_id": "c1", "controller": "oracle", "root_cause": "cause_a",
             "proposed_intervention": {"overrides": {"x": 1}},
             "evidence": ["e1"], "confidence": 0.9},
            {"case_id": "c1", "controller": "candidate", "root_cause": "cause_b",
             "proposed_intervention": {"overrides": {"x": 1}},
             "evidence": ["e1"], "confidence": 0.9},
        ]
        dm = diagnosis_metrics(diagnoses=diagnoses, truth=truth)
        assert dm["gt_leakage_detected"] is False
