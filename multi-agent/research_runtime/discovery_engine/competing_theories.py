"""Competing theories with structured, distinguishable predictions (§2.3)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _available_refs(context: dict[str, Any]) -> set[str]:
    refs: set[str] = set()
    for group in (context.get("literature", ()), context.get("memory", ()),
                  context.get("theories", ())):
        for item in group or ():
            if isinstance(item, dict):
                for k in ("id", "evidence_id", "citation_id", "theory_id"):
                    if item.get(k):
                        refs.add(str(item[k]))
    return refs


def _pair_distinguishable(a: "CompetingTheory", b: "CompetingTheory") -> bool:
    shared_conditions = ({p.signature[0] for p in a.predictions} &
                         {p.signature[0] for p in b.predictions})
    shared_vars = ({p.signature[1] for p in a.predictions} &
                   {p.signature[1] for p in b.predictions})
    for c in shared_conditions:
        for v in shared_vars:
            va = a.prediction_vector([c], v)[0]
            vb = b.prediction_vector([c], v)[0]
            if va != "unspecified" and vb != "unspecified" and va != vb:
                return True
    return False


class StructuredPrediction(BaseModel):
    condition: str = Field(min_length=1)       # the experimental condition
    variable: str = Field(min_length=1)        # the measured variable
    direction: str = Field(min_length=1)       # increase | decrease | no_change
    magnitude: str = ""                        # qualitative or numeric band

    @field_validator("direction")
    @classmethod
    def _normalize_direction(cls, v: str) -> str:
        d = v.strip().lower()
        if d in ("increase", "increased", "up", "positive"):
            return "increase"
        if d in ("decrease", "decreased", "down", "negative"):
            return "decrease"
        if d in ("no_change", "no change", "unchanged", "flat", "none"):
            return "no_change"
        raise ValueError(f"invalid direction {v!r}")

    @property
    def signature(self) -> tuple[str, str, str]:
        return (self.condition.strip().lower(), self.variable.strip().lower(),
                self.direction.strip().lower())


class CompetingTheory(BaseModel):
    theory_id: str
    name: str
    mechanism: str
    variables: tuple[str, ...]
    applicability_scope: tuple[str, ...]
    predictions: tuple[StructuredPrediction, ...]
    evidence_refs: tuple[str, ...] = ()

    def prediction_vector(self, conditions: list[str], variable: str) -> tuple[str, ...]:
        pmap = {p.signature[0]: p.direction for p in self.predictions
                if p.signature[1] == variable.lower()}
        return tuple(pmap.get(c.lower(), "unspecified") for c in conditions)


class DiscriminatingExperiment(BaseModel):
    experiment_id: str
    condition: str
    variable: str
    competing_predictions: dict[str, str]  # theory_id -> direction
    rationale: str

    def is_discriminating(self) -> bool:
        vals = list(self.competing_predictions.values())
        return len(set(vals)) >= 2 and "unspecified" not in vals


def build_competing_theories(
    *,
    question_id: str,
    question: str,
    context: dict[str, Any],
    generate: Callable[[str], str],
    min_theories: int = 2,
) -> tuple[list[CompetingTheory], DiscriminatingExperiment]:
    """Generate genuinely competing theories with a discriminating experiment.

    Raises if predictions do not differ -- theories with the same observable
    prediction are merged/unusable and must not be reported as competing.
    """
    prompt = json.dumps({
        "task": "form_competing_theories",
        "question_id": question_id, "question": question, "context": context,
        "rules": [
            "give at least 2 theories with DIFFERENT mechanisms",
            "each prediction must specify condition, variable, direction and magnitude",
            "predictions must differ under at least one shared condition",
        ],
        "output_format": {"theories": [{
            "name": "str", "mechanism": "str", "variables": ["str"],
            "applicability_scope": ["str"],
            "predictions": [{"condition": "str", "variable": "str",
                             "direction": "increase|decrease|no_change",
                             "magnitude": "str"}],
            "evidence_refs": ["ids"],
        }], "discriminating_experiment": {
            "condition": "str", "variable": "str", "rationale": "str",
        }},
    }, ensure_ascii=False, sort_keys=True)
    raw = generate(prompt)
    try:
        payload = json.loads(raw)
        items = payload.get("theories", []) if isinstance(payload, dict) else []
    except (ValueError, TypeError):
        items = []
    if not isinstance(items, list) or len(items) < min_theories:
        raise ValueError("need >=2 theories with structured predictions")

    theories: list[CompetingTheory] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        preds = []
        for p in item.get("predictions", ()) or ():
            if not isinstance(p, dict):
                continue
            try:
                preds.append(StructuredPrediction(
                    condition=str(p.get("condition", "")),
                    variable=str(p.get("variable", "")),
                    direction=str(p.get("direction", "")),
                    magnitude=str(p.get("magnitude", "")),
                ))
            except Exception:
                continue
        if not preds:
            continue
        mechanism = str(item.get("mechanism", "")).strip()
        variables = tuple(str(v) for v in (item.get("variables", ()) or ()) if str(v).strip())
        # A theory without a mechanism or variables is not a real theory.
        if not mechanism or not variables:
            continue
        theories.append(CompetingTheory(
            theory_id=f"t_{question_id}_{idx}_{_sha(item)[:8]}",
            name=str(item.get("name", f"theory_{idx}")),
            mechanism=mechanism,
            variables=variables,
            applicability_scope=tuple(
                str(s) for s in (item.get("applicability_scope", ()) or ()) if str(s).strip()),
            predictions=tuple(preds),
            evidence_refs=tuple(r for r in (item.get("evidence_refs", ()) or ())
                                if str(r) in _available_refs(context)),
        ))
    if len(theories) < min_theories:
        raise ValueError("not enough valid theories with mechanism/variables/predictions")

    # Pairwise check: EVERY pair of theories must be distinguishable under
    # some shared condition. Merging indistinguishable theories is the
    # caller's job; here we refuse to call them competing.
    for i, a in enumerate(theories):
        for b in theories[i + 1:]:
            if not _pair_distinguishable(a, b):
                raise ValueError(
                    f"theories {a.theory_id} and {b.theory_id} are not "
                    "distinguishable; merge them (INCONCLUSIVE)")

    # Find a condition+variable where predictions genuinely differ.
    conds = sorted({p.signature[0] for t in theories for p in t.predictions})
    variables = sorted({p.signature[1] for t in theories for p in t.predictions})
    disc = None
    for c in conds:
        for v in variables:
            vectors = {t.theory_id: t.prediction_vector([c], v)[0]
                       for t in theories}
            if len(set(vectors.values())) >= 2 and "unspecified" not in vectors.values():
                de = payload.get("discriminating_experiment", {}) if isinstance(payload, dict) else {}
                disc = DiscriminatingExperiment(
                    experiment_id=f"disc_{question_id}_{_sha(vectors)[:8]}",
                    condition=c, variable=v,
                    competing_predictions=vectors,
                    rationale=str(de.get("rationale", "distinguishing condition"))
                              if isinstance(de, dict) else "distinguishing condition",
                )
                break
        if disc:
            break
    if disc is None or not disc.is_discriminating():
        raise ValueError(
            "theories make identical predictions under all conditions; "
            "cannot form a discriminating experiment (INCONCLUSIVE)")
    return theories, disc
