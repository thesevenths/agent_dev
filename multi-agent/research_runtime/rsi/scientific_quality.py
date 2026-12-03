"""P0-2: content-based scientific quality judgment.

Structural counts are NOT scientific quality. This module grades the ACTUAL
content of research artifacts against explicit, checkable criteria. Weak or
empty artifacts do not gain score by repetition. Metrics that cannot be
objectively auto-scored return INCONCLUSIVE (needs independent blind review),
never a fabricated PASS.
"""
from __future__ import annotations

import re
from typing import Any

PLACEHOLDERS = {
    "", "n/a", "na", "none", "tbd", "unknown", "whatever", "test", "foo",
    "bar", "yes", "no", "x", "?", "-", "improves", "affects", "matters",
}

# Objective auto-scoring is impossible for these without a blind panel.
BLIND_REVIEW_METRICS = (
    "novelty", "scientific_significance", "research_creativity",
)


def _text(v: Any) -> str:
    return str(v or "").strip()


def _substantive(v: Any, min_words: int = 4) -> bool:
    s = _text(v)
    if s.lower() in PLACEHOLDERS or len(s) < 12:
        return False
    return len(re.findall(r"\w+", s)) >= min_words


def _has_threshold(v: Any) -> bool:
    """A measurable threshold needs a number/comparison AND a metric name."""
    s = _text(v)
    if not re.search(r"\d", s):
        return False
    if not re.search(r"(>=|<=|>|<|=|±|increase|decrease|reduce|improve|lower|higher|%|mse|accuracy|error|rate|loss)", s, re.I):
        return False
    return True


def question_quality(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Checkable criteria: substantive question, stated gap, testable intent,
    non-duplicate. Repetition of empty questions yields ZERO."""
    if not questions:
        return {"score": 0.0, "n": 0, "criteria": {}, "status": "NO_ARTIFACT"}
    good, seen = 0, set()
    criteria = {}
    for q in questions:
        if not isinstance(q, dict):
            continue
        text = _text(q.get("question") or q.get("text"))
        gap = _text(q.get("research_gap") or q.get("gap"))
        key = re.sub(r"\W+", " ", text.lower()).strip()
        ok = (_substantive(text, 5) and _substantive(gap, 3)
              and ("?" in text or re.search(r"\b(effect|impact|cause|whether|why|how)\b", text, re.I))
              and key not in seen)
        seen.add(key)
        good += int(ok)
    n = max(1, len(questions))
    # criteria must reflect ACTUAL item-level checks, not unconditional True
    criteria = {
        "substantive_question": any(_substantive(
            q.get("question") or q.get("text"), 5)
            for q in questions if isinstance(q, dict)),
        "research_gap": any(_substantive(
            q.get("research_gap") or q.get("gap"), 3)
            for q in questions if isinstance(q, dict)),
        "testable_intent": any(
            "?" in str(q.get("question", "")) or re.search(
                r"\b(effect|impact|cause|whether|why|how)\b",
                str(q.get("question", "")), re.I)
            for q in questions if isinstance(q, dict)),
        "non_duplicate": len({re.sub(r"\W+", " ",
            str(q.get("question", "")).lower()).strip()
            for q in questions if isinstance(q, dict)}) == len(questions),
    }
    return {"score": min(1.0, good / n), "n": len(questions),
            "n_quality": good, "criteria": criteria, "status": "ASSESSED"}


def hypothesis_quality(hypotheses: list[dict[str, Any]]) -> dict[str, Any]:
    """Four checkable elements: variable, prediction, applicability,
    falsification condition. Unfalsifiable => 0."""
    if not hypotheses:
        return {"score": 0.0, "criteria": {}, "status": "NO_ARTIFACT"}
    criteria = {"named_variable": False, "directional_prediction": False,
                "applicability_conditions": False,
                "falsifiable_condition": False}
    good = 0
    for h in hypotheses:
        if not isinstance(h, dict):
            continue
        var = _text(h.get("variable") or h.get("independent_variable"))
        pred = _text(h.get("prediction") or h.get("predicted_relationship"))
        appr = _text(h.get("applicability") or h.get("applicability_conditions"))
        fals = _text(h.get("falsification_condition")
                     or h.get("falsification_criteria"))
        c = {
            "named_variable": _substantive(var, 2),
            "directional_prediction": _substantive(pred, 3) and bool(
                re.search(r"(increase|decrease|reduce|higher|lower|greater|less|>|<|"
                          r"\bup\b|\bdown\b|positive|negative)", pred, re.I)),
            "applicability_conditions": _substantive(appr, 2),
            "falsifiable_condition": _substantive(fals, 3) and _has_threshold(fals),
        }
        if all(c.values()):
            good += 1
            for k, v in c.items():
                criteria[k] = True
    n = max(1, len(hypotheses))
    return {"score": min(1.0, good / n), "criteria": criteria,
            "n_quality": good, "status": "ASSESSED"}


def theory_discrimination(theories: list[dict[str, Any]],
                          experiment: dict[str, Any] | None) -> dict[str, Any]:
    """Check: >=2 competing theories with DIFFERENT predictions AND an
    experiment whose design can distinguish them."""
    base_criteria = {"different_predictions": False,
                     "discriminating_experiment_result": False,
                     "self_report_ignored": True,
                     "predictions_matched_by_observation": 0}
    if not theories or len(theories) < 2:
        return {"score": 0.0, "status": "INSUFFICIENT_THEORIES",
                "criteria": base_criteria}
    preds = [_text(t.get("predicted_observation") or t.get("prediction"))
             for t in theories if isinstance(t, dict)]
    if not all(_substantive(p, 3) for p in preds) or len(set(preds)) < 2:
        return {"score": 0.0, "status": "SAME_PREDICTIONS",
                "criteria": base_criteria}
    exp = experiment or {}
    design = _text(exp.get("design") or exp.get("description"))
    # G: a self-reported `distinguishes_theories` boolean is NOT a credential.
    # Require ACTUAL discriminating results tied to the competing predictions.
    results = exp.get("results") or exp.get("observations") or []
    observed = [str(r.get("observed")) for r in results
                if isinstance(r, dict) and r.get("observed")]
    matches = sum(1 for p in preds if p in observed)
    has_evidence = bool(results) and matches >= 2 and _substantive(design, 4)
    return {"score": 1.0 if has_evidence else 0.0,
            # Results are runner-reported: structural screening only.
            "status": "SCREENING_ONLY" if has_evidence else "UNDISCRIMINATING_EXPERIMENT",
            "criteria": {"different_predictions": len(set(preds)) >= 2,
                         "discriminating_experiment_result": has_evidence,
                         "self_report_ignored": True,
                         "predictions_matched_by_observation": matches,
                         "external_verification": "NOT_AVAILABLE"}}


def experiment_design_quality(experiments: list[dict[str, Any]]) -> dict[str, Any]:
    """Five checkable criteria. Count alone never raises the score."""
    required = ("control", "confounder", "identifiability",
                "measurement_metric", "statistical_plan")
    if not experiments:
        return {"score": 0.0, "criteria": {}, "status": "NO_ARTIFACT"}
    good = 0
    agg = {k: False for k in required}
    for e in experiments:
        if not isinstance(e, dict):
            continue
        c = {
            "control": _substantive(e.get("control") or e.get("control_group"), 2),
            "confounder": _substantive(e.get("confounder") or e.get("confounders"), 2),
            "identifiability": bool(e.get("identifiability")) and _substantive(
                e.get("identifiability"), 2),
            "measurement_metric": _substantive(
                e.get("measurement_metric") or e.get("metric"), 2),
            "statistical_plan": _substantive(
                e.get("statistical_plan") or e.get("analysis_plan"), 4),
        }
        if all(c.values()):
            good += 1
        for k, v in c.items():
            agg[k] = agg[k] or v
    n = max(1, len(experiments))
    return {"score": min(1.0, good / n), "criteria": agg,
            "n_quality": good, "status": "ASSESSED"}


def evidence_judgment(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """G: judge evidence against ACTUAL evidence ids + raw observations.

    A self-reported `supports_conclusion=True` is NOT a verified judgment.
    Each item must cite a real evidence id, a raw observation reference and a
    checkable conclusion relationship. Contradiction lowers the score.
    """
    if not evidence:
        return {"score": 0.0, "status": "NO_EVIDENCE"}
    consistent = contradictory = 0
    for e in evidence:
        if not isinstance(e, dict):
            contradictory += 1
            continue
        eid = _text(e.get("evidence_id") or e.get("evidence_ref"))
        raw_ref = _text(e.get("raw_observation_ref") or e.get("raw_data_hash"))
        claim_ref = _text(e.get("conclusion_claim") or e.get("claim"))
        supports = e.get("supports_conclusion")
        # Self-report alone cannot certify; require the real chain anchors.
        if eid and raw_ref and claim_ref and supports is True:
            consistent += 1
        else:
            contradictory += 1
    n = max(1, len(evidence))
    raw = (consistent - contradictory) / n
    # G: even with anchors, this is only STRUCTURAL SCREENING -- the runner
    # could invent the ids. A verified judgment requires an external evidence
    # resolver; without one we never claim ASSESSED/verified.
    return {"score": max(0.0, min(1.0, raw)), "consistent": consistent,
            "contradictory": contradictory, "status": "SCREENING_ONLY",
            "criteria": {"evidence_id_present": consistent > 0,
                         "raw_observation_bound": consistent > 0,
                         "conclusion_bound": consistent > 0,
                         "self_report_ignored": True,
                         "external_verification": "NOT_AVAILABLE"}}


def blind_review_metric(name: str) -> dict[str, Any]:
    """Metrics that cannot be objectively auto-scored stay INCONCLUSIVE."""
    return {"score": None, "status": "INCONCLUSIVE",
            "reason": f"{name} requires independent blind review; "
                      "ARR self-assessment is not a truth source"}
