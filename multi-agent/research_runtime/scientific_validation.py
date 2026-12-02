"""P0-D: counterexamples, confounders and theory validation that RUN experiments.

A counterexample is only CONFIRMED after a REAL engine execution and a
deterministic verdict. Text-only candidates never get promoted.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class CounterexampleState(str, Enum):
    CANDIDATE = "CANDIDATE"
    EXPERIMENT_DESIGNED = "EXPERIMENT_DESIGNED"
    EXECUTED = "EXECUTED"
    CONFIRMED = "CONFIRMED"
    NOT_CONFIRMED = "NOT_CONFIRMED"
    INCONCLUSIVE = "INCONCLUSIVE"


class TheoryState(str, Enum):
    CANDIDATE = "THEORY_CANDIDATE"
    UNDER_TEST = "THEORY_UNDER_TEST"
    SUPPORTED = "THEORY_SUPPORTED"
    REPLICATED = "THEORY_REPLICATED"
    WEAKENED = "THEORY_WEAKENED"
    REFUTED = "THEORY_REFUTED"
    INCONCLUSIVE = "THEORY_INCONCLUSIVE"


class CounterexampleCandidate(BaseModel):
    candidate_id: str
    claim: str
    scenario: str
    predicted_observation: str
    evidence_refs: tuple[str, ...] = ()
    state: CounterexampleState = CounterexampleState.CANDIDATE


class ExperimentSpecV3(BaseModel):
    experiment_id: str
    question_id: str = ""
    claim: str
    condition: str
    variable: str
    expected_direction: str  # increase | decrease | no_change
    baseline_metric: str = "metric"
    control_group: str = "control"
    treatment_group: str = "treatment"
    dataset_id: str = ""
    dataset_version: str = ""
    random_seeds: tuple[int, ...] = (1, 2, 3)
    budget: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ValidationExecution:
    spec: ExperimentSpecV3
    state: CounterexampleState
    metrics: dict[str, float] = field(default_factory=dict)
    raw_evidence: dict[str, Any] = field(default_factory=dict)
    verdict_reason: str = ""
    duration_seconds: float = 0.0
    evidence_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.model_dump(mode="json"),
            "state": self.state.value, "metrics": self.metrics,
            "raw_evidence": self.raw_evidence,
            "verdict_reason": self.verdict_reason,
            "duration_seconds": self.duration_seconds,
            "evidence_id": self.evidence_id,
        }


def candidate_to_experiment(
    candidate: CounterexampleCandidate, *, dataset_id: str = "",
    dataset_version: str = "",
) -> ExperimentSpecV3:
    """Transform a structured candidate into a concrete, runnable spec."""
    return ExperimentSpecV3(
        experiment_id=f"ce_{candidate.candidate_id}_{_sha(candidate.scenario)[:8]}",
        claim=candidate.claim,
        condition=candidate.scenario,
        variable=candidate.predicted_observation,
        expected_direction="no_change",  # counterexample expects claim to fail
        dataset_id=dataset_id, dataset_version=dataset_version,
    )


def execute_counterexperiment(
    candidate: CounterexampleCandidate,
    *,
    engine: Callable[[dict[str, Any]], dict[str, Any]] | None,
    available_evidence: set[str] | None = None,
    dataset_id: str = "", dataset_version: str = "",
) -> ValidationExecution:
    """Full pipeline: validate refs -> design -> REAL execution -> verdict."""
    known = available_evidence or set()
    unknown = [r for r in candidate.evidence_refs if r not in known]
    if unknown:
        return ValidationExecution(
            spec=ExperimentSpecV3(experiment_id="invalid", claim=candidate.claim,
                                  condition="", variable="",
                                  expected_direction="no_change"),
            state=CounterexampleState.INCONCLUSIVE,
            verdict_reason=f"evidence refs do not exist: {unknown}")
    if engine is None:
        return ValidationExecution(
            spec=ExperimentSpecV3(experiment_id="unavailable", claim=candidate.claim,
                                  condition="", variable="",
                                  expected_direction="no_change"),
            state=CounterexampleState.INCONCLUSIVE,
            verdict_reason="no real engine configured; cannot confirm counterexample")

    spec = candidate_to_experiment(
        candidate, dataset_id=dataset_id, dataset_version=dataset_version)
    started = time.monotonic()
    try:
        result = engine(spec.model_dump(mode="json"))
    except Exception as exc:
        return ValidationExecution(
            spec=spec, state=CounterexampleState.INCONCLUSIVE,
            verdict_reason=f"engine failure: {type(exc).__name__}: {exc}")
    duration = time.monotonic() - started
    if not isinstance(result, dict) or result.get("status") in ("FAILED", "ERROR"):
        return ValidationExecution(spec=spec, state=CounterexampleState.INCONCLUSIVE,
                                   verdict_reason="engine did not return a valid run",
                                   raw_evidence=result if isinstance(result, dict) else {})
    metrics = {k: float(v) for k, v in (result.get("metrics", {}) or {}).items()
               if isinstance(v, (int, float))}
    if not metrics:
        return ValidationExecution(spec=spec, state=CounterexampleState.INCONCLUSIVE,
                                   verdict_reason="engine returned no metrics",
                                   raw_evidence=result)
    # Deterministic verdict, independent of dict insertion order: the engine
    # must name the primary metric explicitly. No LLM in this path.
    primary_name = str(result.get("primary_metric", ""))
    if not primary_name or primary_name not in metrics:
        return ValidationExecution(
            spec=spec, state=CounterexampleState.INCONCLUSIVE,
            metrics=metrics, raw_evidence=result,
            verdict_reason="engine did not report primary_metric in metrics")
    # A missing baseline is NOT zero -- treating it as zero makes any
    # positive metric a fake CONFIRMED counterexample.
    if "baseline" not in result or result["baseline"] is None:
        return ValidationExecution(
            spec=spec, state=CounterexampleState.INCONCLUSIVE,
            metrics=metrics, raw_evidence=result,
            verdict_reason="engine did not report baseline; cannot judge")
    baseline = float(result["baseline"])
    treatment = float(metrics[primary_name])
    direction = str(result.get("metric_direction", "lower")).lower()
    # Counterexample confirms when the treatment FAILS to beat baseline in
    # the claimed direction. Support both higher/lower and maximize/minimize.
    if direction in ("lower", "minimize"):
        confirmed = treatment >= baseline
    elif direction in ("higher", "maximize"):
        confirmed = treatment <= baseline
    else:
        return ValidationExecution(
            spec=spec, state=CounterexampleState.INCONCLUSIVE,
            metrics=metrics, raw_evidence=result,
            verdict_reason=f"unknown metric_direction {direction!r}")
    return ValidationExecution(
        spec=spec,
        state=(CounterexampleState.CONFIRMED if confirmed
               else CounterexampleState.NOT_CONFIRMED),
        metrics=metrics, raw_evidence=result,
        verdict_reason=(f"treatment={treatment} baseline={baseline}; "
                        + ("claim contradicted" if confirmed else "claim held")),
        duration_seconds=duration,
        evidence_id=str(result.get("run_id") or _sha(result)),
    )


def decide_next_action(verdict: CounterexampleState) -> str:
    """P0-D 4.4: verdict must change the next Director decision."""
    return {
        CounterexampleState.CONFIRMED: "REVISE_THEORY",
        CounterexampleState.NOT_CONFIRMED: "SEARCH_COUNTEREXAMPLE",
        CounterexampleState.INCONCLUSIVE: "RETEST",
        CounterexampleState.EXECUTED: "ANALYZE_RESULTS",
        CounterexampleState.EXPERIMENT_DESIGNED: "RUN_EXPERIMENT",
        CounterexampleState.CANDIDATE: "SEARCH_COUNTEREXAMPLE",
    }[verdict]
