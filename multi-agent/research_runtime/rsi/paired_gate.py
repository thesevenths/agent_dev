"""Paired promotion gate: compare H_t and H_t+1 on the SAME tasks and seeds.

The old code compared `promo_score > evo_score` -- two DIFFERENT task sets --
which is scientifically invalid. This module implements the directive's
paired protocol:
  1. freeze H_t and H_t+1
  2. run both on identical promotion tasks with identical seeds
  3. compute paired differences
  4. mean, confidence interval, preregistered minimum material effect
  5. regression check
  6. one promote/reject decision (never per-seed)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

GateDecision = Literal["PROMOTE", "REJECT", "INSUFFICIENT_POWER"]


@dataclass(frozen=True)
class PairedSample:
    """One paired observation: same task instance, same seed, two harnesses."""
    task_id: str
    seed: int
    baseline_score: float
    candidate_score: float

    @property
    def delta(self) -> float:
        return self.candidate_score - self.baseline_score


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _sample_std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# Two-sided t critical values (small-sample, alpha=0.05). Kept as a small
# table to avoid a scipy dependency in the pure-Python path; falls back to
# 1.96 for n>=30.
_T_CRITICAL = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
}


def _t_critical(n: int) -> float:
    return _T_CRITICAL.get(n - 1, 1.96)


@dataclass
class PairedResult:
    n: int
    mean_delta: float
    ci95_low: float
    ci95_high: float
    mme: float
    min_seeds: int
    regressions: int
    decision: GateDecision
    reason: str = ""
    # P1-5: enough evidence to RE-DERIVE the decision independently.
    alpha: float = 0.05
    df: int = 0
    t_critical: float = 0.0
    standard_error: float = 0.0
    n_tasks: int = 0
    n_seeds: int = 0
    multiplicity_method: str = ""
    samples: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n, "mean_delta": self.mean_delta,
            "ci95_low": self.ci95_low, "ci95_high": self.ci95_high,
            "mme": self.mme, "min_seeds": self.min_seeds,
            "regressions": self.regressions,
            "decision": self.decision, "reason": self.reason,
            "alpha": self.alpha, "df": self.df,
            "t_critical": self.t_critical,
            "standard_error": self.standard_error,
            "n_tasks": self.n_tasks, "n_seeds": self.n_seeds,
            "multiplicity_method": self.multiplicity_method,
            "samples": list(self.samples),
        }


def paired_promotion_gate(
    samples: list[PairedSample], *, mme: float = 0.10,
    min_seeds: int = 3, group_by_task: bool = False,
    alpha: float = 0.05, min_tasks: int | None = None,
) -> PairedResult:
    """One decision from paired evidence. No single-seed promotion.

    ``group_by_task=True`` enforces the independent-unit rule: seeds are
    repeated measurements of the SAME task, so per-task deltas are averaged
    first and ``n`` is the number of independent tasks, never the number of
    (task, seed) pairs. A task measured on fewer than ``min_seeds`` seeds is
    not a valid unit and is excluded.

    P1-4: ``alpha`` is strictly validated; a Bonferroni-corrected alpha below
    0.001 is OUT OF IMPLEMENTATION SUPPORT and yields an explicit
    INSUFFICIENT_POWER (BLOCKED) result -- never a widened threshold.
    ``min_tasks`` is an independent-task lower bound (never seeds).
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
            or not (0 < float(alpha) <= 0.05):
        raise ValueError("alpha must be in (0, 0.05]; no silent clamp")
    if alpha < 0.001:
        return PairedResult(
            n=0, mean_delta=0.0, ci95_low=0.0, ci95_high=0.0,
            mme=mme, min_seeds=min_seeds, regressions=0,
            decision="INSUFFICIENT_POWER",
            reason=(f"corrected alpha={alpha:.6g} < 0.001 is outside the "
                    "supported critical-value range; statistical gate BLOCKED"))
    # P1-4 (N15): the PUBLIC API rejects duplicate (task_id, seed) itself,
    # even when a caller already de-duplicated upstream.
    seen_keys: set[tuple[str, int]] = set()
    for s in samples:
        key = (str(s.task_id), int(s.seed))
        if key in seen_keys:
            return PairedResult(
                n=0, mean_delta=0.0, ci95_low=0.0, ci95_high=0.0,
                mme=mme, min_seeds=min_seeds, regressions=0,
                decision="INSUFFICIENT_POWER",
                reason=f"duplicate paired sample (task_id, seed)={key}",
                alpha=float(alpha), samples=tuple(
                    {"task_id": str(x.task_id), "seed": int(x.seed),
                     "baseline_score": x.baseline_score,
                     "candidate_score": x.candidate_score} for x in samples))
        seen_keys.add(key)

    if group_by_task:
        per_task: dict[str, list[float]] = {}
        for s in samples:
            per_task.setdefault(str(s.task_id), []).append(s.delta)
        deltas = [_mean(ds) for ds in per_task.values()
                  if len(ds) >= min_seeds]
        dropped = len(per_task) - len(deltas)
    else:
        deltas = [s.delta for s in samples]
        dropped = 0
    n = len(deltas)
    n_tasks = len({str(s.task_id) for s in samples})
    n_seeds = len({int(s.seed) for s in samples})
    sample_evidence = tuple(
        {"task_id": str(x.task_id), "seed": int(x.seed),
         "baseline_score": x.baseline_score,
         "candidate_score": x.candidate_score, "delta": x.delta}
        for s in samples for x in [s])

    def mk(mean: float, low: float, high: float, regs: int,
           decision: GateDecision, reason: str,
           t_crit: float = 0.0, se: float = 0.0) -> PairedResult:
        return PairedResult(
            n=n, mean_delta=mean, ci95_low=low, ci95_high=high,
            mme=mme, min_seeds=min_seeds, regressions=regs,
            decision=decision, reason=reason,
            alpha=float(alpha), df=max(0, n - 1), t_critical=t_crit,
            standard_error=se, n_tasks=n_tasks, n_seeds=n_seeds,
            multiplicity_method="bonferroni" if alpha < 0.05 else "none",
            samples=sample_evidence)

    # P1-4: the unit-count lower bound is TASKS (independent units), never
    # seeds. min_seeds is applied per-task above, not to n here.
    required_units = min_tasks if (group_by_task and min_tasks is not None) \
        else min_seeds
    if n < required_units:
        extra = (f" ({dropped} task(s) had < {min_seeds} seeds)"
                 if dropped else "")
        return mk(_mean(deltas), 0.0, 0.0, 0, "INSUFFICIENT_POWER",
                  f"n={n} independent units < required={required_units}{extra}")

    mean = _mean(deltas)
    std = _sample_std(deltas)
    se = std / math.sqrt(n) if n > 0 else 0.0
    # P1-4: REAL Student-t critical value with df = n-1 and the ACTUAL
    # (corrected) alpha. Reuses the project's tested incomplete-beta based
    # implementation -- no normal approximation / fixed 95% fudge factor.
    from ..evolution.statistics import student_t_crit_two_sided
    t_crit = student_t_crit_two_sided(alpha=float(alpha), df=n - 1)
    margin = t_crit * se
    low, high = mean - margin, mean + margin
    regressions = sum(1 for d in deltas if d < 0)

    # Promotion requires: positive lower CI (significant), mean >= MME,
    # and no more than a minority of paired regressions.
    if low <= 0:
        return mk(mean, low, high, regressions, "REJECT",
                  "CI includes zero: effect not significant", t_crit, se)
    if mean < mme:
        return mk(mean, low, high, regressions, "REJECT",
                  f"mean delta {mean:.4f} < MME {mme}", t_crit, se)
    if regressions > n // 3:
        return mk(mean, low, high, regressions, "REJECT",
                  f"too many regressions: {regressions}/{n}", t_crit, se)
    return mk(mean, low, high, regressions, "PROMOTE",
              "paired gate passed", t_crit, se)
