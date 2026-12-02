"""P0-D tests: counterexample/confounder/theory only confirmed by real runs."""
from __future__ import annotations

import pytest

from research_runtime.scientific_validation import (
    CounterexampleCandidate,
    CounterexampleState,
    decide_next_action,
    execute_counterexperiment,
)


def _candidate():
    return CounterexampleCandidate(
        candidate_id="c1", claim="more data improves accuracy",
        scenario="fixed-epoch control", predicted_observation="accuracy",
        evidence_refs=("ev1",),
    )


class TestCounterexamplePipeline:
    def test_unknown_evidence_never_confirmed(self):
        ex = execute_counterexperiment(_candidate(), engine=lambda s: {"metrics": {"a": -1}},
                                       available_evidence=set())
        assert ex.state == CounterexampleState.INCONCLUSIVE
        assert "do not exist" in ex.verdict_reason

    def test_no_engine_never_confirmed(self):
        ex = execute_counterexperiment(_candidate(), engine=None,
                                       available_evidence={"ev1"})
        assert ex.state == CounterexampleState.INCONCLUSIVE
        assert "no real engine" in ex.verdict_reason

    def test_confirmed_only_after_real_run_contradicts_claim(self):
        def engine(spec):
            assert spec["condition"] == "fixed-epoch control"
            return {"status": "COMPLETED", "run_id": "r1", "baseline": 0.8,
                    "primary_metric": "accuracy", "metric_direction": "higher",
                    "metrics": {"accuracy": 0.7}}
        ex = execute_counterexperiment(_candidate(), engine=engine,
                                       available_evidence={"ev1"})
        assert ex.state == CounterexampleState.CONFIRMED
        assert ex.evidence_id == "r1"
        assert decide_next_action(ex.state) == "REVISE_THEORY"

    def test_claim_held_is_not_confirmed(self):
        def engine(spec):
            return {"status": "COMPLETED", "baseline": 0.7,
                    "primary_metric": "accuracy", "metric_direction": "higher",
                    "metrics": {"accuracy": 0.9}}
        ex = execute_counterexperiment(_candidate(), engine=engine,
                                       available_evidence={"ev1"})
        assert ex.state == CounterexampleState.NOT_CONFIRMED
        assert decide_next_action(ex.state) == "SEARCH_COUNTEREXAMPLE"

    def test_engine_failure_is_inconclusive_not_confirmed(self):
        def engine(spec):
            raise RuntimeError("crash")
        ex = execute_counterexperiment(_candidate(), engine=engine,
                                       available_evidence={"ev1"})
        assert ex.state == CounterexampleState.INCONCLUSIVE
        assert "engine failure" in ex.verdict_reason

    def test_empty_metrics_rejected(self):
        ex = execute_counterexperiment(
            _candidate(), engine=lambda s: {"status": "COMPLETED", "metrics": {}},
            available_evidence={"ev1"})
        assert ex.state == CounterexampleState.INCONCLUSIVE
