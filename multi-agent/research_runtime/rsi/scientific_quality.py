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

# P1-6: only these states may contribute to an OFFICIAL scientific score.
# Pure text heuristics are SCREENING_ONLY until an independent resolver /
# execution verifier confirms the cited anchors.
ASSESSED = "ASSESSED"
SCREENING_ONLY = "SCREENING_ONLY"
INCONCLUSIVE = "INCONCLUSIVE"


def normalize_questions(questions: Any) -> list[dict[str, Any]]:
    """P1-6: unified schema. list[str] is NOT silently accepted by a
    dict-only scorer; non-dict items are rejected rather than coerced."""
    if questions is None:
        return []
    if not isinstance(questions, (list, tuple)):
        raise ValueError("questions_found must be a list of structured dicts")
    out: list[dict[str, Any]] = []
    for q in questions:
        if isinstance(q, dict):
            out.append(q)
        elif isinstance(q, str):
            # Legacy free-text question cannot be graded against the dict
            # schema; wrap it but mark it explicitly as ungradable.
            out.append({"question": q, "_schema": "LEGACY_STRING"})
        else:
            raise ValueError("questions_found items must be dict or str")
    return out


def _counts(items: list[dict[str, Any]], status: str) -> dict[str, int]:
    """P1-6: per-metric assessed/inconclusive/excluded counts."""
    n = len(items)
    if status == ASSESSED:
        return {"assessed_n": n, "inconclusive_n": 0, "excluded_n": 0}
    if status == INCONCLUSIVE:
        return {"assessed_n": 0, "inconclusive_n": n, "excluded_n": 0}
    return {"assessed_n": 0, "inconclusive_n": 0, "excluded_n": n}


def evaluate_evidence_refs(
    refs: list[Any], resolver: Any | None = None,
) -> dict[str, Any]:
    """P1-6: evidence refs must cite real evidence_id/raw/claim and be
    confirmed by an INDEPENDENT resolver. Without a resolver -> SCREENING_ONLY.
    """
    valid_ids: list[str] = []
    malformed = 0
    for e in refs or []:
        if not isinstance(e, dict):
            malformed += 1
            continue
        eid = _text(e.get("evidence_id") or e.get("evidence_ref"))
        raw = _text(e.get("raw_observation_ref") or e.get("raw_data_hash"))
        claim = _text(e.get("conclusion_claim") or e.get("claim"))
        if not (eid and raw and claim):
            malformed += 1
            continue
        valid_ids.append(eid)
    verdict = "UNVERIFIED"
    if resolver is not None and valid_ids:
        try:
            verdict = "VERIFIED" if all(
                bool(resolver(eid)) for eid in valid_ids) else "REJECTED"
        except Exception:
            verdict = "UNVERIFIED"
    return {"ids": valid_ids, "malformed": malformed, "verdict": verdict,
            "independently_verified": verdict == "VERIFIED"}


def execution_validity(
    experiments: list[dict[str, Any]],
    execution_verifier: Any | None = None,
) -> dict[str, Any]:
    """P1-6: experiment_execution_validity checks REAL execution records,
    NOT experiment design text. Without a verifier -> INCONCLUSIVE.
    """
    records = [e for e in (experiments or []) if isinstance(e, dict)]
    run_ids = [_text(e.get("run_id") or e.get("execution_id")) for e in records]
    run_ids = [r for r in run_ids if r]
    if not run_ids:
        return {"score": None, "status": INCONCLUSIVE,
                "reason": "no real execution records",
                "evidence_refs": [], **_counts([], INCONCLUSIVE)}
    if execution_verifier is None:
        return {"score": None, "status": INCONCLUSIVE,
                "reason": "no independent execution verifier",
                "evidence_refs": run_ids, **_counts(records, INCONCLUSIVE)}
    try:
        verified = [r for r in run_ids if bool(execution_verifier(r))]
    except Exception:
        verified = []
    ok = bool(verified) and len(verified) == len(run_ids)
    return {"score": (1.0 if ok else 0.0),
            "status": ASSESSED if ok else SCREENING_ONLY,
            "evidence_refs": run_ids,
            "verified_run_ids": verified,
            **_counts(records, ASSESSED if ok else SCREENING_ONLY)}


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
    questions = normalize_questions(questions)
    if not questions:
        return {"score": 0.0, "n": 0, "criteria": {}, "status": "NO_ARTIFACT",
                "assessment_basis": "STRUCTURAL_SCREENING",
                "assessed_n": 0, "inconclusive_n": 0, "excluded_n": 0,
                "evidence_refs": []}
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
            "n_quality": good, "criteria": criteria, "status": "ASSESSED",
            "assessment_basis": "STRUCTURAL_SCREENING",
            "assessed_n": good, "inconclusive_n": 0,
            "excluded_n": len(questions) - good, "evidence_refs": []}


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
            "n_quality": good, "status": "ASSESSED",
            "assessment_basis": "STRUCTURAL_SCREENING",
            "assessed_n": good, "inconclusive_n": 0,
            "excluded_n": len(hypotheses) - good, "evidence_refs": []}


def theory_discrimination(theories: list[dict[str, Any]],
                          experiment: dict[str, Any] | None) -> dict[str, Any]:
    """Check: >=2 competing theories with DIFFERENT predictions AND an
    experiment whose design can distinguish them."""
    base_criteria = {"different_predictions": False,
                     "discriminating_experiment_result": False,
                     "self_report_ignored": True,
                     "predictions_matched_by_observation": 0}
    base_counts = {"assessed_n": 0, "inconclusive_n": 0, "excluded_n": 0,
                   "evidence_refs": [], "assessment_basis": "STRUCTURAL_SCREENING"}
    if not theories or len(theories) < 2:
        return {"score": 0.0, "status": "INSUFFICIENT_THEORIES",
                "criteria": base_criteria, **base_counts}
    preds = [_text(t.get("predicted_observation") or t.get("prediction"))
             for t in theories if isinstance(t, dict)]
    if not all(_substantive(p, 3) for p in preds) or len(set(preds)) < 2:
        return {"score": 0.0, "status": "SAME_PREDICTIONS",
                "criteria": base_criteria, **base_counts}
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
                         "external_verification": "NOT_AVAILABLE"},
            "assessed_n": 0, "inconclusive_n": 0,
            "excluded_n": len(preds) if not has_evidence else 0,
            "evidence_refs": [], "assessment_basis": "STRUCTURAL_SCREENING"}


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
            "n_quality": good, "status": "ASSESSED",
            "assessment_basis": "STRUCTURAL_SCREENING",
            "assessed_n": good, "inconclusive_n": 0,
            "excluded_n": len(experiments) - good, "evidence_refs": []}


def evidence_judgment(
    evidence: list[dict[str, Any]], resolver: Any | None = None,
) -> dict[str, Any]:
    """G: judge evidence against ACTUAL evidence ids + raw observations.

    A self-reported `supports_conclusion=True` is NOT a verified judgment.
    Each item must cite a real evidence id, a raw observation reference and a
    checkable conclusion relationship. Contradiction lowers the score.
    """
    if not evidence:
        return {"score": 0.0, "status": "NO_EVIDENCE",
                "assessment_basis": "STRUCTURAL_SCREENING",
                "assessed_n": 0, "inconclusive_n": 0, "excluded_n": 0,
                "evidence_refs": []}
    # P1-6: independently validate the cited anchors when a resolver exists.
    resolved = evaluate_evidence_refs(evidence, resolver=resolver)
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
    independently_verified = resolved["independently_verified"]
    return {"score": max(0.0, min(1.0, raw)), "consistent": consistent,
            "contradictory": contradictory,
            # P1-6: only with an independent resolver can this be ASSESSED.
            "status": ASSESSED if independently_verified else SCREENING_ONLY,
            "assessment_basis": ("INDEPENDENT_RESOLVER" if independently_verified
                                 else "STRUCTURAL_SCREENING"),
            "assessed_n": consistent if independently_verified else 0,
            "inconclusive_n": 0,
            "excluded_n": contradictory + (0 if independently_verified else consistent),
            "evidence_refs": resolved["ids"],
            "criteria": {"evidence_id_present": consistent > 0,
                         "raw_observation_bound": consistent > 0,
                         "conclusion_bound": consistent > 0,
                         "self_report_ignored": True,
                         "external_verification": resolved["verdict"]}}


def blind_review_metric(name: str) -> dict[str, Any]:
    """Metrics that cannot be objectively auto-scored stay INCONCLUSIVE."""
    return {"score": None, "status": "INCONCLUSIVE",
            "reason": f"{name} requires independent blind review; "
                      "ARR self-assessment is not a truth source",
            "assessment_basis": "BLIND_REVIEW_REQUIRED",
            "assessed_n": 0, "inconclusive_n": 1, "excluded_n": 0,
            "evidence_refs": []}


def scientific_eligibility(
    judgments: list[dict[str, Any]], *,
    execution_verified: bool = False,
    blind_review_completed: bool = False,
) -> dict[str, Any]:
    """P0-3: the SINGLE, non-bypassable gate for scientific capability.

    Invariants:
      * SCREENING_ONLY / STRUCTURAL_SCREENING (even score=1.0) NEVER eligible.
      * ASSESSED is eligible ONLY with independent evidence verification.
      * INCONCLUSIVE / SCORING_FAILED are excluded, never counted as 0.
      * No independently verified execution => no scientific capability.
      * Blind-review metrics require a completed independent blind review.
    """
    eligible: list[float] = []
    excluded: list[dict[str, Any]] = []
    reasons: list[str] = []
    for j in judgments or []:
        if not isinstance(j, dict):
            excluded.append({"metric": "", "reason": "malformed_judgment"})
            continue
        metric = str(j.get("metric", ""))
        status = str(j.get("status", ""))
        basis = str(j.get("assessment_basis", ""))
        ind_ver = j.get("independently_verified")
        ev_verdict = str((j.get("criteria") or {}).get(
            "external_verification", ""))
        rec = j.get("score")
        reason = ""
        if status in ("SCREENING_ONLY", "STRUCTURAL_SCREENING"):
            reason = "screening_only_never_eligible"
        elif status == "INCONCLUSIVE" or rec is None:
            reason = "inconclusive_or_no_score"
        elif status == "ASSESSED":
            if basis not in ("INDEPENDENT_RESOLVER", "INDEPENDENT_BLIND_REVIEW"):
                reason = "assessed_without_independent_basis"
            elif ind_ver is not True and ev_verdict != "VERIFIED":
                reason = "assessed_without_independent_verification"
            elif metric in BLIND_REVIEW_METRICS and not blind_review_completed:
                reason = "blind_review_required"
            elif not isinstance(rec, (int, float)):
                reason = "non_numeric_score"
            else:
                eligible.append(float(rec))
        else:
            reason = "unrecognized_status"
        if reason:
            excluded.append({"metric": metric, "reason": reason, "score": rec})
    if not execution_verified:
        reasons.append("no_verified_execution")
    if not eligible:
        reasons.append("no_eligible_judgments")
    return {
        "eligible_n": len(eligible),
        "excluded_n": len(excluded),
        "eligible_scores": eligible,
        "eligible_mean": (sum(eligible) / len(eligible)) if eligible else None,
        "excluded": excluded,
        "reasons": reasons,
        "scientific_pass_allowed": bool(eligible) and execution_verified
        and not reasons,
        "verdict": "ASSESSED" if (eligible and execution_verified and not reasons)
        else "INCONCLUSIVE",
    }
