"""Adversarial critique / confounder analysis / theory revision.

Directive 6: "验收不是看它有没有生成一段 Critique 文本，而是看它能否发现
错误、设计实验并改变后续研究决策。"

So each function returns a STRUCTURED artifact with:
  - a concrete falsification experiment (not just a claim "this may be wrong")
  - a decision_impact field that the Director reads on the next turn
  - evidence references it actually used (never invented)

Theory revisions are append-only versions; history is never overwritten.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

CONFOUNDER_TYPES: tuple[str, ...] = (
    "confounding_variable", "data_leakage", "train_test_contamination",
    "selection_bias", "measurement_error", "spurious_correlation",
    "unfair_baseline", "random_seed_bias", "hyperparameter_search_bias",
    "multiple_comparisons", "insufficient_metric",
)


def _parse_json(text: str) -> dict[str, Any] | None:
    t = (text or "").strip()
    if t.startswith("```"):
        t = "\n".join(x for x in t.splitlines()
                      if not x.strip().startswith("```")).strip()
    if t.lower().startswith("json\n"):
        t = t[5:].strip()
    try:
        d = json.loads(t)
        return d if isinstance(d, dict) else None
    except (ValueError, TypeError):
        return None


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@dataclass
class Counterexample:
    claim: str
    scenario: str
    minimal_experiment: str
    falsification_condition: str
    expected_observation: str
    evidence_refs: tuple[str, ...]
    decision_impact: str = "RETEST"  # RETEST | REVISE_THEORY | ABANDON
    raw_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim, "scenario": self.scenario,
            "minimal_experiment": self.minimal_experiment,
            "falsification_condition": self.falsification_condition,
            "expected_observation": self.expected_observation,
            "evidence_refs": list(self.evidence_refs),
            "decision_impact": self.decision_impact,
            "raw_sha256": self.raw_sha256,
        }


def generate_counterexample(
    *, claim: str, evidence: tuple[str, ...], generate: Callable[[str], str],
) -> Counterexample | None:
    """Ask the LLM for an EXECUTABLE counterexample experiment.

    Returns None if the LLM output is invalid or lacks a concrete experiment --
    an invalid critique is never promoted to a finding.
    """
    prompt = json.dumps({
        "task": "find_minimal_counterexample",
        "claim": claim,
        "evidence": list(evidence),
        "rules": [
            "propose a concrete, runnable experiment that would refute the claim",
            "state the falsification condition and expected observation",
            "do not just write prose about 'possible issues'",
        ],
        "output_format": {
            "scenario": "str", "minimal_experiment": "str",
            "falsification_condition": "str", "expected_observation": "str",
            "decision_impact": "RETEST | REVISE_THEORY | ABANDON",
            "evidence_refs": ["ids actually used"],
        },
    }, ensure_ascii=False, sort_keys=True)
    raw = generate(prompt)
    d = _parse_json(raw)
    if d is None or not str(d.get("minimal_experiment", "")).strip():
        return None
    impact = str(d.get("decision_impact", "RETEST")).upper()
    if impact not in ("RETEST", "REVISE_THEORY", "ABANDON"):
        impact = "RETEST"
    return Counterexample(
        claim=claim,
        scenario=str(d.get("scenario", "")),
        minimal_experiment=str(d["minimal_experiment"]),
        falsification_condition=str(d.get("falsification_condition", "")),
        expected_observation=str(d.get("expected_observation", "")),
        evidence_refs=tuple(d.get("evidence_refs", ()) or ()),
        decision_impact=impact,
        raw_sha256=_sha(raw),
    )


def analyze_confounders(
    *, experiment_plan: str, generate: Callable[[str], str],
) -> list[dict[str, Any]]:
    """Identify confounders with a concrete remedy for each."""
    prompt = json.dumps({
        "task": "confounder_analysis",
        "experiment_plan": experiment_plan,
        "check_types": list(CONFOUNDER_TYPES),
        "output_format": {
            "confounders": [
                {"type": "one of check_types", "description": "str",
                 "remedy_experiment": "str", "severity": "LOW|MEDIUM|HIGH"}
            ]
        },
        "rules": ["only report confounders that apply to THIS plan",
                  "each remedy must be a runnable control experiment"],
    }, ensure_ascii=False, sort_keys=True)
    d = _parse_json(generate(prompt))
    if d is None:
        return []
    out = []
    for item in d.get("confounders", ()) or ():
        if not isinstance(item, dict):
            continue
        ctype = str(item.get("type", ""))
        if ctype not in CONFOUNDER_TYPES:
            continue
        out.append({
            "type": ctype,
            "description": str(item.get("description", "")),
            "remedy_experiment": str(item.get("remedy_experiment", "")),
            "severity": str(item.get("severity", "MEDIUM")),
        })
    return out


@dataclass
class TheoryVersion:
    version: int
    theory: str
    parent_version: int | None
    change_reason: str
    evidence_refs: tuple[str, ...]
    scope: str = ""
    sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version, "theory": self.theory,
            "parent_version": self.parent_version,
            "change_reason": self.change_reason,
            "evidence_refs": list(self.evidence_refs),
            "scope": self.scope, "sha256": self.sha256,
        }


class TheoryRegistry:
    """Append-only theory versions. No overwrite, no silent promotion."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.versions: list[TheoryVersion] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.versions.append(TheoryVersion(**d))

    def latest(self) -> TheoryVersion | None:
        return self.versions[-1] if self.versions else None

    def revise(self, *, new_theory: str, reason: str,
               evidence_refs: tuple[str, ...], scope: str = "") -> TheoryVersion:
        parent = self.latest()
        v = TheoryVersion(
            version=(parent.version + 1) if parent else 1,
            theory=new_theory,
            parent_version=parent.version if parent else None,
            change_reason=reason,
            evidence_refs=evidence_refs,
            scope=scope,
        )
        v.sha256 = _sha(v.to_dict())
        self.versions.append(v)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(v.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        return v


def revise_theory(
    *, registry: TheoryRegistry, counterexample: Counterexample,
    generate: Callable[[str], str],
) -> TheoryVersion | None:
    """LLM proposes a revised theory; registry keeps every version."""
    prompt = json.dumps({
        "task": "revise_theory",
        "current": registry.latest().to_dict() if registry.latest() else None,
        "counterexample": counterexample.to_dict(),
        "options": [
            "keep theory and explain conflict", "lower confidence",
            "narrow scope", "modify theory", "propose competing theory",
            "abandon theory", "design discriminating experiment",
        ],
        "output_format": {
            "new_theory": "str", "reason": "str", "scope": "str",
            "decision_impact": "RETEST | REVISE_THEORY | ABANDON",
        },
        "rules": ["cite the counterexample; do not ignore it",
                  "state the narrowed applicability conditions"],
    }, ensure_ascii=False, sort_keys=True)
    d = _parse_json(generate(prompt))
    if d is None or not str(d.get("new_theory", "")).strip():
        return None
    return registry.revise(
        new_theory=str(d["new_theory"]),
        reason=str(d.get("reason", ""))[:800],
        evidence_refs=counterexample.evidence_refs,
        scope=str(d.get("scope", "")),
    )
