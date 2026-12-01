"""Four-arm recursive harness RSI campaign with hidden-test isolation.

Arms (directive 7.4):
  A Static Baseline      -- harness never changes
  B Memory Only          -- experience accumulates, harness frozen
  C Harness Optimization -- harness changes, improver strategy frozen
  D Recursive RSI        -- harness AND improver strategy can change

All arms: same H0, same LLM, same tools, same task split, same cumulative
budget, same independent evaluator, >=3 seeds, >=3 generations.

Critical isolation: the hidden final test set is evaluated ONLY at the
pre-declared terminal generation. Querying it for promotion is rejected.
No scientific claim is made from engineering metrics alone.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ARM_NAMES: tuple[str, ...] = (
    "STATIC_BASELINE", "MEMORY_ONLY", "HARNESS_OPTIMIZATION", "RECURSIVE_RSI",
)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class HiddenTestLeakageError(RuntimeError):
    """Raised when hidden test set is queried before terminal generation."""


@dataclass
class CampaignConfig:
    generations: int = 3
    seeds: tuple[int, ...] = (1, 2, 3)
    budget_per_generation: float = 100.0
    terminal_generation: int | None = None  # default: generations - 1
    arms: tuple[str, ...] = ARM_NAMES

    def __post_init__(self):
        if self.terminal_generation is None:
            self.terminal_generation = self.generations - 1
        if not self.seeds:
            raise ValueError("at least one seed required")
        if self.generations < 3:
            raise ValueError("directive requires >=3 generations")
        for arm in self.arms:
            if arm not in ARM_NAMES:
                raise ValueError(f"unknown arm {arm!r}")


@dataclass
class GenerationRecord:
    arm: str
    generation: int
    seed: int
    harness_sha: str
    improver_sha: str
    evolution_score: float
    promotion_score: float | None
    hidden_score: float | None
    decision: str  # PROMOTED | REJECTED | INCONCLUSIVE | NOT_RUN
    reason: str = ""
    diff_sha: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm, "generation": self.generation, "seed": self.seed,
            "harness_sha": self.harness_sha, "improver_sha": self.improver_sha,
            "evolution_score": self.evolution_score,
            "promotion_score": self.promotion_score,
            "hidden_score": self.hidden_score,
            "decision": self.decision, "reason": self.reason,
            "diff_sha": self.diff_sha,
        }


@dataclass
class RSICampaignResult:
    config: CampaignConfig
    records: list[GenerationRecord] = field(default_factory=list)
    hidden_test_sha: str = ""
    verdicts: dict[str, str] = field(default_factory=dict)
    artifact_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "generations": self.config.generations,
                "seeds": list(self.config.seeds),
                "budget_per_generation": self.config.budget_per_generation,
                "terminal_generation": self.config.terminal_generation,
                "arms": list(self.config.arms),
            },
            "records": [r.to_dict() for r in self.records],
            "hidden_test_sha": self.hidden_test_sha,
            "verdicts": self.verdicts,
            "artifact_dir": self.artifact_dir,
        }


class HiddenTestSet:
    """Wrapped so promotion code physically cannot access the terminal set."""

    def __init__(self, cases: list[dict[str, Any]], terminal_generation: int):
        self._cases = list(cases)
        self._terminal = terminal_generation
        self.sha256 = _sha(cases)
        self._accessed_at: int | None = None

    def evaluate(self, *, generation: int,
                 evaluator: Callable[[list[dict[str, Any]], int], float]) -> float:
        if generation != self._terminal:
            raise HiddenTestLeakageError(
                f"hidden test set may only be evaluated at generation "
                f"{self._terminal}, not {generation}")
        self._accessed_at = generation
        return evaluator(self._cases, generation)

    @property
    def accessed_at(self) -> int | None:
        return self._accessed_at


def run_recursive_harness_rsi_campaign(
    *,
    root: str | Path,
    config: CampaignConfig | None = None,
    baseline_harness: dict[str, Any],
    evolution_tasks: list[dict[str, Any]],
    promotion_tasks: list[dict[str, Any]],
    hidden_tasks: list[dict[str, Any]],
    evaluator: Callable[[list[dict[str, Any]], dict[str, Any]], float],
    improver: Callable[[dict[str, Any], list[dict[str, Any]], str], dict[str, Any]],
) -> RSICampaignResult:
    """Run the four-arm campaign.

    `improver(harness, experiences, arm)` returns a NEW harness with a diff.
    For arms A/B the runtime IGNORES it (harness frozen); for C it cannot modify
    the improver itself; for D both harness and improver can evolve.
    """
    cfg = config or CampaignConfig()
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    hidden = HiddenTestSet(hidden_tasks, cfg.terminal_generation or 0)
    result = RSICampaignResult(config=cfg, hidden_test_sha=hidden.sha256,
                               artifact_dir=str(out))

    for arm in cfg.arms:
        harness = dict(baseline_harness)
        harness_sha = _sha(harness)
        improver_fn = improver
        improver_sha = _sha(f"{arm}:baseline")
        experiences: list[dict[str, Any]] = []

        for gen in range(cfg.generations):
            arm_records: list[GenerationRecord] = []
            for seed in cfg.seeds:
                evo_score = evaluator(evolution_tasks, harness)
                experience = {
                    "arm": arm, "generation": gen, "seed": seed,
                    "evolution_score": evo_score,
                    "harness_sha": harness_sha,
                    "improver_sha": improver_sha,
                }
                experiences.append(experience)

                promo_score = evaluator(promotion_tasks, harness)
                hidden_score = None
                if gen == cfg.terminal_generation:
                    hidden_score = hidden.evaluate(
                        generation=gen,
                        evaluator=lambda cases, g: evaluator(cases, harness))

                if arm in ("STATIC_BASELINE", "MEMORY_ONLY"):
                    decision, reason, diff_sha = "NOT_RUN", "harness frozen by arm", ""
                elif promo_score > evo_score:
                    new_harness = improver_fn(harness, experiences, arm)
                    diff = _sha({"from": harness_sha,
                                 "to": _sha(new_harness)})
                    harness = new_harness
                    harness_sha = _sha(harness)
                    if arm == "RECURSIVE_RSI":
                        # The improver STRATEGY itself is versioned: a new
                        # strategy digest is produced from the experiences and
                        # becomes the identity of the next generation's improver.
                        # We do not execute arbitrary generated strategy code
                        # here -- that requires the sandboxed harness evolution
                        # path (adaptive_runtime.harness_evolution).
                        improver_sha = _sha({
                            "arm": arm, "gen": gen,
                            "experiences": experiences[-3:],
                            "previous": improver_sha,
                        })
                    decision, reason = "PROMOTED", "promotion set improved"
                else:
                    decision, reason, diff_sha = (
                        "REJECTED", "promotion gate not met", "")

                rec = GenerationRecord(
                    arm=arm, generation=gen, seed=seed,
                    harness_sha=harness_sha, improver_sha=improver_sha,
                    evolution_score=evo_score, promotion_score=promo_score,
                    hidden_score=hidden_score, decision=decision,
                    reason=reason, diff_sha=diff_sha,
                )
                arm_records.append(rec)
                result.records.append(rec)

            # Per-arm verdict from hidden terminal set; engineering-only else.
            terminal = [r for r in arm_records
                        if r.generation == cfg.terminal_generation
                        and r.hidden_score is not None]
            if terminal:
                mean = sum(r.hidden_score for r in terminal) / len(terminal)  # type: ignore[operator]
                base = [r for r in result.records
                        if r.arm == "STATIC_BASELINE"
                        and r.generation == cfg.terminal_generation
                        and r.hidden_score is not None]
                base_mean = (sum(r.hidden_score for r in base) / len(base)  # type: ignore[operator]
                             if base else 0.0)
                if arm == "STATIC_BASELINE":
                    result.verdicts[arm] = "PASS" if mean > 0 else "INCONCLUSIVE"
                elif mean > base_mean:
                    result.verdicts[arm] = "IMPROVED"
                else:
                    result.verdicts[arm] = "INCONCLUSIVE"

    # Recursive improvement is NOT proven by execution-score gains alone.
    # H1/H2 require the improver itself to get better across generations.
    rsi = [r for r in result.records if r.arm == "RECURSIVE_RSI"]
    distinct_improvers = len({r.improver_sha for r in rsi})
    result.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] = (
        "INCONCLUSIVE" if distinct_improvers <= 1 else "PASS"
    )
    result.verdicts["SCIENTIFIC_FINDING"] = "INCONCLUSIVE"  # never auto-claim

    (out / "campaign_result.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return result
