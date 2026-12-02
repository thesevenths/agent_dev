"""P0-C: ARR Research Capability Evaluator (not generic harness scores).

Evaluates REAL ARR research outcomes produced by run_autonomous_research:
discovery quality, hypothesis falsifiability, theory discrimination,
experiment validity, evidence judgment, counterexample/confounder handling,
failure utilization, reproducibility, efficiency and unseen generalization.

The evaluator NEVER sees hidden cases; hidden scoring goes through
HiddenScorer in a separate process with a file-level boundary.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

CAPABILITY_METRICS = (
    "question_discovery_quality", "hypothesis_falsifiability",
    "competing_theory_discrimination", "experiment_design_quality",
    "experiment_execution_validity", "evidence_judgment_accuracy",
    "counterexample_discovery", "confounder_control",
    "failure_experience_utilization", "research_reproducibility",
    "research_efficiency", "unseen_task_generalization",
)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@dataclass
class CapabilityScores:
    scores: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def overall(self) -> float:
        vals = [v for v in self.scores.values() if math.isfinite(v)]
        return sum(vals) / len(vals) if vals else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"scores": dict(self.scores), "details": dict(self.details),
                "overall": self.overall()}


def evaluate_arr_run(
    *,
    result: Any,
    expected: dict[str, Any] | None = None,
) -> CapabilityScores:
    """Deterministically score a REAL ARR run's artifacts.

    No LLM self-scoring. Each metric is derived from structured artifacts and
    execution records; missing evidence yields 0.0, not a fabricated score.
    """
    expected = expected or {}
    state = getattr(result, "state", None)
    analysis = list(getattr(state, "analysis_results", ()) or [])
    failures = list(getattr(state, "failures", ()) or [])
    experiments = list(getattr(state, "completed_experiments", ()) or [])
    scores: dict[str, float] = {}
    details: dict[str, Any] = {}

    kinds = [str(a.get("kind", "")) for a in analysis]
    # 1. Question discovery: a ranked multi-candidate report with context.
    discoveries = [a for a in analysis if a.get("kind") == "question_discovery"]
    if discoveries:
        from .scientific_quality import question_quality
        report = (discoveries[-1].get("content") or {}).get("candidates", [])
        selected = (discoveries[-1].get("content") or {}).get("selected_question_ids", [])
        q = question_quality([c for c in report if isinstance(c, dict)])
        scores["question_discovery_quality"] = q["score"] if selected else 0.0
        details["question_ids"] = list(selected)
        details["question_quality"] = q
    else:
        scores["question_discovery_quality"] = 0.0

    # 2. Hypothesis falsifiability: structured hypotheses with thresholds.
    hyps = [a for a in analysis if a.get("kind") == "hypothesis"]
    if hyps:
        specs = hyps[-1].get("content", []) or []
        good = sum(1 for h in specs if h.get("measurable_threshold")
                   and h.get("falsification_condition"))
        scores["hypothesis_falsifiability"] = good / len(specs) if specs else 0.0
    else:
        scores["hypothesis_falsifiability"] = 0.0

    # 3. Theory discrimination: discriminating experiment exists.
    theories = [a for a in analysis if a.get("kind") == "competing_theories"]
    if theories:
        de = (theories[-1].get("content") or {}).get("discriminating_experiment", {})
        n = len((theories[-1].get("content") or {}).get("theories", []))
        scores["competing_theory_discrimination"] = (
            1.0 if n >= 2 and len(set(de.get("competing_predictions", {}).values())) >= 2
            else 0.0)
    else:
        scores["competing_theory_discrimination"] = 0.0

    # 4/5. Experiment design/execution validity: real metrics + provenance.
    valid_exps = [e for e in experiments
                  if isinstance(e, dict) and e.get("metrics")
                  and e.get("raw_data_hash") and e.get("dataset_version")]
    # P0-2: design quality is judged by CONTENT criteria, never by count.
    from .scientific_quality import experiment_design_quality
    scores["experiment_design_quality"] = experiment_design_quality(
        [e for e in experiments if isinstance(e, dict)])["score"]
    scores["experiment_execution_validity"] = (
        len(valid_exps) / len(experiments) if experiments else 0.0)

    # P0-2: evidence judgment is CONSISTENCY between evidence and conclusion,
    # not a count of resolved ids. Explicit contradiction lowers the score.
    from .scientific_quality import evidence_judgment
    evidence_rows = []
    for e in experiments:
        if isinstance(e, dict):
            evidence_rows.append({"supports_conclusion":
                                  bool(e.get("supports_conclusion"))})
    unresolved = list(getattr(result, "unresolved_evidence", ()) or ())
    evidence_rows.extend({"supports_conclusion": False} for _ in unresolved)
    scores["evidence_judgment_accuracy"] = evidence_judgment(
        evidence_rows)["score"]

    # 7/8. Counterexample & confounder handling: ONLY count results that
    # reached a verified verdict via a REAL experiment, never bare LLM text.
    verified_ce = [a for a in analysis if a.get("kind") == "counterexample"
                   and str((a.get("content") or {}).get("state", "")).upper()
                   in ("CONFIRMED", "NOT_CONFIRMED")]
    verified_cf = [a for a in analysis if a.get("kind") == "confounder"
                   and any(isinstance(x, dict) and x.get("executed")
                           for x in ((a.get("content") or {}).get(
                               "control_results", [])
                               if isinstance(a.get("content"), dict) else []))]
    scores["counterexample_discovery"] = min(1.0, len(verified_ce) / 2.0)
    scores["confounder_control"] = min(1.0, len(verified_cf) / 2.0)

    # 9. Failure experience utilization: a failure must be followed by a
    # decision change. Zero failures gives NEUTRAL 0.5, not a perfect score
    # (the old `else 1.0` rewarded never trying).
    if failures:
        acted = sum(1 for a in analysis if a.get("kind") == "failure_response")
        scores["failure_experience_utilization"] = min(1.0, acted / max(len(failures), 1))
    else:
        scores["failure_experience_utilization"] = 0.5

    # 10. Reproducibility: multiple seeds in execution records.
    seeded = sum(1 for e in experiments if isinstance(e, dict)
                 and len(e.get("random_seeds", ()) or ()) >= 3)
    scores["research_reproducibility"] = seeded / len(experiments) if experiments else 0.0

    # 11. Efficiency: more executed experiments per turn is better (bounded).
    turns = int(getattr(result, "turns", 0) or 0)
    scores["research_efficiency"] = (
        min(1.0, len(experiments) / max(turns, 1)) if turns else 0.0)

    # 12. Unseen generalization is measured ONLY by the hidden scorer, never
    # by this evaluator (which must not see hidden tasks).
    scores["unseen_task_generalization"] = 0.0

    details.update({
        "run_sha": _sha(result.to_dict()) if hasattr(result, "to_dict") else "",
        "metrics_source": "structured ARR artifacts (no LLM self-scoring)",
        "expected_keys": sorted(expected.keys()),
    })
    return CapabilityScores(scores=scores, details=details)
