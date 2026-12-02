"""Structured, falsifiable hypothesis formation (directive §2.2)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class HypothesisSpec(BaseModel):
    hypothesis_id: str
    question_id: str = ""
    claim: str = Field(min_length=1)
    independent_variables: tuple[str, ...] = ()
    dependent_variables: tuple[str, ...] = ()
    predicted_relationship: str = ""
    expected_observation: str = ""
    falsification_condition: str = ""
    measurable_threshold: str = ""
    assumptions: tuple[str, ...] = ()
    applicability_scope: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    @field_validator("claim")
    @classmethod
    def _nonblank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("claim must not be blank")
        return v

    def is_testable(self) -> bool:
        """Testable requires: independent AND dependent variables, a
        directional prediction, observable outcome, a QUANTIFIED threshold
        (number + unit or comparison), a falsification condition, and a claim
        with substance (>=12 chars, not a placeholder)."""
        import re
        text_fields = (self.predicted_relationship, self.expected_observation,
                       self.falsification_condition)
        if not all(f.strip() for f in text_fields):
            return False
        if not self.independent_variables or not self.dependent_variables:
            return False
        if not self.claim.strip() or len(self.claim.strip()) < 12:
            return False
        placeholders = {"something", "some relationship", "threshold", "otherwise",
                        "tbd", "n/a", "some"}
        if any(f.strip().lower() in placeholders for f in text_fields):
            return False
        threshold = self.measurable_threshold.strip().lower()
        if not threshold:
            return False
        # Quantified threshold: a number or an explicit comparison operator.
        if not re.search(r"\d|>=|<=|>|<|\d+\s*%", threshold):
            return False
        return True


def build_hypotheses(
    *,
    question_id: str,
    question: str,
    context: dict[str, Any],
    generate: Callable[[str], str],
    min_hypotheses: int = 1,
) -> list[HypothesisSpec]:
    # Evidence ids actually available from context -- LLM may only cite these.
    available_refs: set[str] = set()
    for group in (context.get("literature", ()), context.get("memory", ()),
                  context.get("results", ())):
        for item in group or ():
            if isinstance(item, dict):
                for k in ("id", "evidence_id", "citation_id", "question_id"):
                    if item.get(k):
                        available_refs.add(str(item[k]))
    prompt = json.dumps({
        "task": "form_falsifiable_hypotheses",
        "question_id": question_id,
        "question": question,
        "context": context,
        "rules": [
            "separate the question from the hypothesis claim",
            "state independent AND dependent variables",
            "state a measurable threshold and an observable prediction",
            "state what observation would falsify the claim",
            "cite only evidence ids present in the context",
        ],
        "output_format": {"hypotheses": [{
            "claim": "str", "independent_variables": ["str"],
            "dependent_variables": ["str"], "predicted_relationship": "str",
            "expected_observation": "str", "falsification_condition": "str",
            "measurable_threshold": "str", "assumptions": ["str"],
            "applicability_scope": ["str"], "evidence_refs": ["ids"],
        }]},
    }, ensure_ascii=False, sort_keys=True)
    raw = generate(prompt)
    try:
        payload = json.loads(raw)
        items = payload.get("hypotheses", []) if isinstance(payload, dict) else []
    except (ValueError, TypeError):
        items = []
    if not isinstance(items, list):
        items = []

    specs: list[HypothesisSpec] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        try:
            spec = HypothesisSpec(
                hypothesis_id=f"h_{question_id}_{idx}_{_sha(item)[:8]}",
                question_id=question_id,
                claim=str(item.get("claim", "")),
                independent_variables=tuple(item.get("independent_variables", ()) or ()),
                dependent_variables=tuple(item.get("dependent_variables", ()) or ()),
                predicted_relationship=str(item.get("predicted_relationship", "")),
                expected_observation=str(item.get("expected_observation", "")),
                falsification_condition=str(item.get("falsification_condition", "")),
                measurable_threshold=str(item.get("measurable_threshold", "")),
                assumptions=tuple(item.get("assumptions", ()) or ()),
                applicability_scope=tuple(item.get("applicability_scope", ()) or ()),
                evidence_refs=tuple(r for r in (item.get("evidence_refs", ()) or ())
                                    if str(r) in available_refs),
            )
        except Exception:
            continue
        if spec.claim.strip().lower() == question.strip().lower():
            continue  # a hypothesis is not just a restated question
        if not spec.is_testable():
            continue  # unfalsifiable claims are rejected, never stored
        specs.append(spec)
    if len(specs) < min_hypotheses:
        raise ValueError(
            f"only {len(specs)} testable hypotheses produced; "
            f"need >= {min_hypotheses}")
    return specs
