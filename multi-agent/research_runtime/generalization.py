"""P1: task-family isolation and cross-domain transfer with real baselines."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class TaskFamily(str):
    TRAIN = "TRAIN"
    METHOD_EVOLUTION = "METHOD_EVOLUTION"
    VALIDATION = "VALIDATION"
    HIDDEN_UNSEEN = "HIDDEN_UNSEEN"


def _sig(task: dict[str, Any]) -> str:
    """Structural signature to catch near-duplicate tasks across splits."""
    text = " ".join(str(task.get(k, "")) for k in
                    ("question", "prompt", "claim", "dataset_id"))
    words = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"the", "a", "an", "does", "can", "of", "in", "on"}
    return " ".join(w for w in words if w not in stop and len(w) > 2)


@dataclass
class TaskSplit:
    train: list[dict[str, Any]] = field(default_factory=list)
    method_evolution: list[dict[str, Any]] = field(default_factory=list)
    validation: list[dict[str, Any]] = field(default_factory=list)
    hidden_unseen: list[dict[str, Any]] = field(default_factory=list)
    split_sha256: str = ""
    rejected_leaks: list[dict[str, str]] = field(default_factory=list)

    def is_frozen(self) -> bool:
        return bool(self.split_sha256)


def build_frozen_split(tasks: list[dict[str, Any]],
                       ratios: tuple[float, float, float, float] = (0.4, 0.2, 0.2, 0.2),
                       seed: int = 42) -> TaskSplit:
    """Deterministic split with near-duplicate leakage rejection."""
    ordered = sorted(tasks, key=lambda t: str(t.get("id", _sha(t))))
    idx = 0
    out = TaskSplit()
    groups: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    seen: dict[str, str] = {}
    for t in ordered:
        sig = _sig(t)
        group = idx % 4  # deterministic round-robin by sorted id
        if sig in seen and seen[sig] != group:
            out.rejected_leaks.append({
                "task_id": str(t.get("id", "")),
                "near_duplicate_of": seen[sig],
                "reason": "near-duplicate crosses task-family split",
            })
            idx += 1
            continue
        seen[sig] = group
        groups[group].append(t)
        idx += 1
    out.train, out.method_evolution, out.validation, out.hidden_unseen = groups
    out.split_sha256 = _sha({
        "train": [t.get("id") for t in out.train],
        "method_evolution": [t.get("id") for t in out.method_evolution],
        "validation": [t.get("id") for t in out.validation],
        "hidden_unseen": [t.get("id") for t in out.hidden_unseen],
        "seed": seed,
    })
    return out


class TransferResult(BaseModel):
    source_domain: str
    source_theory: str
    source_evidence: tuple[str, ...]
    target_domain: str
    target_baseline: float | None
    transferred_method: str
    target_metrics: dict[str, float] = Field(default_factory=dict)
    transfer_gain: float | None = None
    applicability_conditions: tuple[str, ...] = ()
    applicability_evidence: tuple[dict[str, Any], ...] = ()
    failure_reason: str = ""
    verdict: str = "INCONCLUSIVE"

    @field_validator("verdict")
    @classmethod
    def _valid_verdict(cls, v: str) -> str:
        if v not in {"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"}:
            raise ValueError(f"invalid transfer verdict {v!r}")
        return v


def _applicability_conditions(
        evidence: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        evidence_resolver: Any | None = None,
) -> tuple[str, ...] | None:
    """Validate real applicability evidence and return matched conditions.

    P0-H2: a bare ``applicability_match=True`` boolean is an assertion, not
    evidence. Each record must cite a real ref, name the matched condition and
    carry an explicit positive match result.
    """
    if not isinstance(evidence, (tuple, list)) or not evidence:
        return None
    conditions: list[str] = []
    for rec in evidence:
        if not isinstance(rec, dict):
            return None
        ref = rec.get("evidence_ref") or rec.get("source_ref") or rec.get("ref")
        condition = rec.get("condition")
        if not isinstance(ref, str) or not ref.strip():
            return None
        # H2 residual: a non-empty string is NOT a real evidence reference.
        # Production passes a resolver bound to the sealed evidence store;
        # without one, only structural checks are possible (marked as such).
        if evidence_resolver is not None:
            try:
                if not evidence_resolver(ref.strip()):
                    return None
            except Exception:
                return None
        if not isinstance(condition, str) or not condition.strip():
            return None
        if rec.get("matched") is not True:
            return None
        conditions.append(f"{condition.strip()} [{ref.strip()}]")
    return tuple(conditions)


def evaluate_transfer(
    *, source_domain: str, source_theory: str, source_evidence: tuple[str, ...],
    target_domain: str, target_baseline: float | None,
    transferred_method: str, target_metrics: dict[str, float] | None = None,
    applicability_match: bool, mme: float = 0.10,
    metric_direction: str = "higher", metric_name: str = "",
    seed_records: tuple[dict[str, Any], ...] = (),
    applicability_evidence: tuple[dict[str, Any], ...] = (),
    evidence_resolver: Any | None = None,
) -> TransferResult:
    """A transfer only PASSES with real per-seed execution records.

    P0-H1: ``seeds=(1, 2, 3)`` was a parameter list that could stand in for
    real execution and let any caller-declared dict PASS. Callers must now
    supply >=3 actual per-seed records, each ``{"seed": int, "metrics": {...}}``
    with distinct seeds and numeric values for the declared metric. The
    evaluated metric is derived from those records, never from a self-declared
    ``target_metrics`` dict.
    """
    result = TransferResult(
        source_domain=source_domain, source_theory=source_theory,
        source_evidence=source_evidence, target_domain=target_domain,
        target_baseline=target_baseline, transferred_method=transferred_method,
        target_metrics=dict(target_metrics or {}),
        applicability_conditions=(target_domain,),
    )
    # P0-H2: the boolean alone is never sufficient. Require real evidence
    # records with a citation, a named condition and an explicit match.
    conditions = _applicability_conditions(
        applicability_evidence, evidence_resolver)
    if not applicability_match or conditions is None:
        result.failure_reason = (
            "applicability_match boolean alone is not evidence; require "
            "applicability_evidence records with evidence_ref, condition "
            "and matched=True")
        result.verdict = "INCONCLUSIVE"
        return result
    result.applicability_conditions = conditions
    # P0-H1: a default seed list is NOT execution evidence.
    if not isinstance(seed_records, (tuple, list)) or len(seed_records) < 3:
        result.failure_reason = (
            "requires >=3 real per-seed execution records "
            "(seed_records: tuple of {seed, metrics}); "
            "a default seed array is not evidence")
        result.verdict = "BLOCKED"
        return result
    metrics_by_seed: list[dict[str, Any]] = []
    distinct_seeds: set[int] = set()
    for rec in seed_records:
        if not isinstance(rec, dict):
            result.failure_reason = "each seed record must be a dict"
            result.verdict = "BLOCKED"
            return result
        seed = rec.get("seed")
        metrics = rec.get("metrics")
        if (not isinstance(seed, int) or isinstance(seed, bool)
                or not isinstance(metrics, dict)):
            result.failure_reason = (
                "each seed record must contain an integer seed and a metrics dict")
            result.verdict = "BLOCKED"
            return result
        if seed in distinct_seeds:
            result.failure_reason = f"duplicate seed record: {seed}"
            result.verdict = "BLOCKED"
            return result
        distinct_seeds.add(seed)
        metrics_by_seed.append(metrics)
    if not metric_name or not all(
            isinstance(m.get(metric_name), (int, float))
            and not isinstance(m.get(metric_name), bool)
            for m in metrics_by_seed):
        result.failure_reason = (
            f"metric {metric_name!r} must be numeric in every seed record")
        result.verdict = "INCONCLUSIVE"
        return result
    # Derive the evaluated metric from real per-seed measurements only.
    derived: dict[str, float] = {}
    for key in set().union(*(set(m) for m in metrics_by_seed)):
        values = [float(m[key]) for m in metrics_by_seed
                  if isinstance(m.get(key), (int, float))
                  and not isinstance(m.get(key), bool)]
        if values:
            derived[key] = sum(values) / len(values)
    result.target_metrics = derived
    if not derived:
        result.failure_reason = "no real target-domain execution metrics in seed records"
        result.verdict = "BLOCKED"
        return result
    if target_baseline is None:
        result.failure_reason = "no target-domain baseline; cannot claim transfer gain"
        result.verdict = "BLOCKED"
        return result
    direction = metric_direction.lower()
    if direction not in ("higher", "lower"):
        result.failure_reason = f"unknown metric_direction {metric_direction!r}"
        result.verdict = "INCONCLUSIVE"
        return result
    primary = derived[metric_name]
    gain = ((target_baseline - primary) if direction == "lower"
            else (primary - target_baseline))
    result.transfer_gain = gain
    result.verdict = "PASS" if gain >= mme else "FAIL"
    if result.verdict == "FAIL":
        result.failure_reason = f"transfer gain {gain:.4f} < MME {mme}"
    return result
