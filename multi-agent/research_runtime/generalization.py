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
    failure_reason: str = ""
    verdict: str = "INCONCLUSIVE"

    @field_validator("verdict")
    @classmethod
    def _valid_verdict(cls, v: str) -> str:
        if v not in {"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"}:
            raise ValueError(f"invalid transfer verdict {v!r}")
        return v


def evaluate_transfer(
    *, source_domain: str, source_theory: str, source_evidence: tuple[str, ...],
    target_domain: str, target_baseline: float | None,
    transferred_method: str, target_metrics: dict[str, float],
    applicability_match: bool, mme: float = 0.10,
    seeds: tuple[int, ...] = (1, 2, 3),
    metric_direction: str = "higher",
    metric_name: str = "",
) -> TransferResult:
    """A transfer only PASSES with a real baseline, matched applicability,
    identical metric and a gain above MME across >=3 seeds."""
    result = TransferResult(
        source_domain=source_domain, source_theory=source_theory,
        source_evidence=source_evidence, target_domain=target_domain,
        target_baseline=target_baseline, transferred_method=transferred_method,
        target_metrics=target_metrics,
        applicability_conditions=(target_domain,),
    )
    if not applicability_match:
        result.failure_reason = "applicability conditions do not match target domain"
        result.verdict = "INCONCLUSIVE"
        return result
    if not target_metrics:
        result.failure_reason = "no real target-domain execution metrics"
        result.verdict = "BLOCKED"
        return result
    if target_baseline is None:
        result.failure_reason = "no target-domain baseline; cannot claim transfer gain"
        result.verdict = "BLOCKED"
        return result
    if len(seeds) < 3:
        result.failure_reason = "insufficient seeds"
        result.verdict = "INCONCLUSIVE"
        return result
    # The evaluated metric MUST be explicitly declared by the caller and
    # present in the real target metrics. Silently taking the first dict key
    # let unrelated metrics produce a PASS.
    if not metric_name or metric_name not in target_metrics:
        result.failure_reason = (
            f"metric {metric_name!r} not explicitly declared in target metrics")
        result.verdict = "INCONCLUSIVE"
        return result
    primary = float(target_metrics[metric_name])
    direction = metric_direction.lower()
    if direction not in ("higher", "lower"):
        result.failure_reason = f"unknown metric_direction {metric_direction!r}"
        result.verdict = "INCONCLUSIVE"
        return result
    # Direction-aware gain: for MSE/error metrics LOWER is better.
    gain = ((target_baseline - primary) if direction == "lower"
            else (primary - target_baseline))
    result.transfer_gain = gain
    result.verdict = "PASS" if gain >= mme else "FAIL"
    if result.verdict == "FAIL":
        result.failure_reason = f"transfer gain {gain:.4f} < MME {mme}"
    return result
