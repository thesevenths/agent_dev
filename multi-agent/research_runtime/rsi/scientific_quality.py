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
    criteria = {"substantive_question": True, "research_gap": True,
                "testable_intent": True, "non_duplicate": True}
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
    if not theories or len(theories) < 2:
        return {"score": 0.0, "status": "INSUFFICIENT_THEORIES"}
    preds = [_text(t.get("predicted_observation") or t.get("prediction"))
             for t in theories if isinstance(t, dict)]
    if not all(_substantive(p, 3) for p in preds) or len(set(preds)) < 2:
        return {"score": 0.0, "status": "SAME_PREDICTIONS"}
    exp = experiment or {}
    design = _text(exp.get("design") or exp.get("description"))
    distinct = bool(exp.get("distinguishes_theories")) and _substantive(design, 4)
    return {"score": 1.0 if distinct else 0.0,
            "status": "ASSESSED" if distinct else "UNDISCRIMINATING_EXPERIMENT",
            "criteria": {"different_predictions": True,
                         "discriminating_experiment": distinct}}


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
    """Score by consistency between the cited evidence and the conclusion.
    Contradiction lowers the score; quantity alone never raises it."""
    if not evidence:
        return {"score": 0.0, "status": "NO_EVIDENCE"}
    consistent = contradictory = 0
    for e in evidence:
        if not isinstance(e, dict):
            contradictory += 1
            continue
        supports = e.get("supports_conclusion")
        if supports is True:
            consistent += 1
        elif supports is False:
            contradictory += 1
        else:
            # No explicit verdict -> cannot be objectively scored as support.
            contradictory += 1
    n = max(1, len(evidence))
    raw = (consistent - contradictory) / n
    return {"score": max(0.0, min(1.0, raw)), "consistent": consistent,
            "contradictory": contradictory, "status": "ASSESSED"}


def blind_review_metric(name: str) -> dict[str, Any]:
    """Metrics that cannot be objectively auto-scored stay INCONCLUSIVE."""
    return {"score": None, "status": "INCONCLUSIVE",
            "reason": f"{name} requires independent blind review; "
                      "ARR self-assessment is not a truth source"}
