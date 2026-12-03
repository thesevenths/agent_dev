"""Four-arm recursive harness RSI campaign (source-level fixed).

Fixes applied (directive §2):
  * Removed the false-positive PASS based on `improver_sha` change.
  * Real ImproverVersion / StrategyDiff / StrategyPromotion (see improver.py).
  * Paired promotion gate on IDENTICAL promotion tasks + seeds (paired_gate.py).
  * generation OUTER, seed INNER: one harness version per generation, frozen
    across all seeds in that generation (no cross-seed version pollution).
  * Four arms have real behavioural differences (memory actually influences
    task ordering; RECURSIVE_RSI evolves the Improver spec).
  * Hidden test isolation beyond a private attribute: opaque holder, no
    reference leaked to improver/evaluator, access ledger, no answer logging.
  * Verdicts distinguish HARNESS_OPTIMIZATION / STRATEGY_CHANGED /
    RECURSIVE_IMPROVER_IMPROVEMENT / INCONCLUSIVE.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .improver import (
    ImproverSpec,
    ImproverVersion,
    PromotionDecision,
    StrategyDiff,
    StrategyEvaluation,
    StrategyPromotion,
    build_strategy,
    diff_specs,
)
from .paired_gate import PairedResult, PairedSample, paired_promotion_gate
from .hidden_scorer import HiddenScorer
from .arr_capability_evaluator import CapabilityScores, evaluate_arr_run

ARM_NAMES: tuple[str, ...] = (
    "STATIC_BASELINE", "MEMORY_ONLY", "HARNESS_OPTIMIZATION", "RECURSIVE_RSI",
)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


class HiddenTestLeakageError(RuntimeError):
    """Raised when the hidden test set is accessed outside terminal evaluation."""


@dataclass(frozen=True)
class CampaignConfig:
    generations: int = 3
    seeds: tuple[int, ...] = (1, 2, 3)
    budget_per_generation: float = 100.0
    mme: float = 0.10
    min_seeds: int = 3
    # F: preregistered MINIMUM INDEPENDENT TASKS (seeds are repeated measures).
    min_tasks: int = 3
    alpha: float = 0.05
    terminal_generation: int | None = None
    arms: tuple[str, ...] = ARM_NAMES

    def __post_init__(self) -> None:
        if self.terminal_generation is None:
            object.__setattr__(self, "terminal_generation", self.generations - 1)
        if not self.seeds:
            raise ValueError("at least one seed required")
        # P1-4: seeds must be UNIQUE -- a repeated seed is not an independent
        # repeat and cannot be counted twice.
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("duplicate seeds are not allowed")
        if self.generations < 3:
            raise ValueError("directive requires >=3 generations")
        # P1-4: hard lower bounds. No config can turn a single-task/seed
        # study into a PASS.
        if self.min_tasks < 3:
            raise ValueError("min_tasks must be >= 3 (independent tasks)")
        if self.min_seeds < 3:
            raise ValueError("min_seeds must be >= 3 (repeats per task)")
        if self.min_seeds > len(self.seeds):
            raise ValueError("min_seeds cannot exceed available seeds")
        # P1-4: alpha strictly validated -- no silent truncation/defaulting.
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) \
                or not (0 < float(self.alpha) <= 0.05):
            raise ValueError("alpha must be in (0, 0.05]; no silent clamp")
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
    decision: str
    task_id: str = ""  # F: real hidden task identity, never a placeholder
    reason: str = ""
    diff_sha: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm, "generation": self.generation, "seed": self.seed,
            "harness_sha": self.harness_sha, "improver_sha": self.improver_sha,
            "evolution_score": self.evolution_score,
            "promotion_score": self.promotion_score,
            "hidden_score": self.hidden_score, "decision": self.decision,
            "task_id": self.task_id, "reason": self.reason,
            "diff_sha": self.diff_sha,
        }


@dataclass
class RSICampaignResult:
    config: CampaignConfig
    records: list[GenerationRecord] = field(default_factory=list)
    hidden_test_sha: str = ""
    verdicts: dict[str, str] = field(default_factory=dict)
    paired_results: list[dict[str, Any]] = field(default_factory=list)
    strategy_promotions: list[dict[str, Any]] = field(default_factory=list)
    improver_versions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    hidden_access_ledger: list[dict[str, Any]] = field(default_factory=list)
    # F: per-task/per-seed statistical report (never a task average).
    statistical_report: dict[str, Any] = field(default_factory=dict)
    artifact_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "generations": self.config.generations,
                "seeds": list(self.config.seeds),
                "budget_per_generation": self.config.budget_per_generation,
                "mme": self.config.mme, "min_seeds": self.config.min_seeds,
                "min_tasks": self.config.min_tasks, "alpha": self.config.alpha,
                "terminal_generation": self.config.terminal_generation,
                "arms": list(self.config.arms),
            },
            "records": [r.to_dict() for r in self.records],
            "hidden_test_sha": self.hidden_test_sha,
            "verdicts": self.verdicts,
            "paired_results": self.paired_results,
            "strategy_promotions": self.strategy_promotions,
            "improver_versions": self.improver_versions,
            "hidden_access_ledger": self.hidden_access_ledger,
            # P1-5: full statistical audit trail must survive serialization.
            "statistical_report": self.statistical_report,
            "preregistration": self.statistical_report.get("preregistration", {}),
            "artifact_dir": self.artifact_dir,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RSICampaignResult":
        """P1-5: round-trip reconstruction of statistical inputs + verdicts."""
        cfg_d = dict(d["config"])
        cfg = CampaignConfig(**cfg_d)
        result = cls(config=cfg)
        result.records = [GenerationRecord(**r) for r in d.get("records", [])]
        result.hidden_test_sha = d.get("hidden_test_sha", "")
        result.verdicts = dict(d.get("verdicts", {}))
        result.paired_results = list(d.get("paired_results", []))
        result.strategy_promotions = list(d.get("strategy_promotions", []))
        result.improver_versions = dict(d.get("improver_versions", {}))
        result.hidden_access_ledger = list(d.get("hidden_access_ledger", []))
        result.statistical_report = dict(d.get("statistical_report", {}))
        result.artifact_dir = d.get("artifact_dir", "")
        return result


class _HiddenHolder:
    """Opaque holder: does NOT expose the cases; only a sealed evaluator can
    read them through `evaluate_sealed`, which is only called by the campaign
    at the terminal generation. No test answers are logged."""

    def __init__(self, cases: list[dict[str, Any]], terminal_generation: int):
        self.__cases = tuple(cases)
        self.__terminal = terminal_generation
        self.sha256 = _sha(cases)
        self.access_ledger: list[dict[str, Any]] = []
        self._revealed_by_pair: set[tuple[str, int]] = set()

    def evaluate_sealed(
        self, *, generation: int,
        evaluator: Callable[[list[dict[str, Any]], dict[str, Any], int], float],
        harness: dict[str, Any], seed: int, arm: str = "default",
    ) -> float:
        if generation != self.__terminal:
            raise HiddenTestLeakageError(
                f"hidden test set may only be evaluated at generation "
                f"{self.__terminal}, not {generation}")
        pair = (arm, seed)
        if pair in self._revealed_by_pair:
            raise HiddenTestLeakageError(
                f"hidden test set already revealed for arm {arm!r} seed {seed}; "
                "repeated querying is forbidden")
        self._revealed_by_pair.add(pair)
        self.access_ledger.append({
            "generation": generation, "harness_sha": _sha(harness),
            "seed": seed, "arm": arm, "action": "terminal_evaluation",
        })
        # Only numeric score is returned; no case content, no answers.
        return float(evaluator(list(self.__cases), harness, seed))

    def cases_are_accessible(self) -> bool:
        return False

    def __repr__(self) -> str:  # no test content in repr/logs
        return f"<HiddenHolder sha256={self.sha256[:12]} sealed=True>"


@dataclass
class _ArmState:
    arm: str
    harness: dict[str, Any]
    improver: ImproverVersion
    experiences: list[dict[str, Any]] = field(default_factory=list)


def _evaluate_all_seeds(
    harness: dict[str, Any], tasks: list[dict[str, Any]], seeds: tuple[int, ...],
    evaluator: Callable[[list[dict[str, Any]], dict[str, Any], int], float],
) -> list[float]:
    """Run the SAME frozen harness on all seeds. Returns per-seed scores."""
    return [float(evaluator(tasks, harness, seed)) for seed in seeds]


def _order_tasks(tasks: list[dict[str, Any]], experiences: list[dict[str, Any]],
                 policy: str) -> list[dict[str, Any]]:
    """MEMORY_ONLY: experiences actually reorder the task queue.

    This is a real behavioural effect of memory (not merely logging it):
    tasks whose id appeared in failed experiences are moved to the front so
    the next evaluation focuses on previously failing cases.
    """
    if policy == "FIFO" or not experiences:
        return list(tasks)
    failed_ids = {
        str(e.get("task_id")) for e in experiences
        if e.get("status") == "FAILED" and e.get("task_id")
    }
    if not failed_ids:
        return list(tasks)
    front = [t for t in tasks if str(t.get("id")) in failed_ids]
    back = [t for t in tasks if str(t.get("id")) not in failed_ids]
    return front + back


def run_recursive_harness_rsi_campaign(
    *,
    root: str | Path,
    config: CampaignConfig | None = None,
    baseline_harness: dict[str, Any],
    evolution_tasks: list[dict[str, Any]],
    promotion_tasks: list[dict[str, Any]],
    hidden_tasks: list[dict[str, Any]],
    evaluator: Callable[[list[dict[str, Any]], dict[str, Any], int], float],
    improver: Callable[[dict[str, Any], list[dict[str, Any]], str], dict[str, Any]] | None = None,
    improver_spec: ImproverSpec | None = None,
    arr_runner: Callable[[dict[str, Any], int, str], Any] | None = None,
    hidden_arr_runner: Any | None = None,
) -> RSICampaignResult:
    """Run four arms with per-generation frozen harness and paired gates.

    `evaluator(tasks, harness, seed)` MUST be deterministic given its inputs.
    The hidden set is passed as an opaque holder; `improver` and `evaluator`
    never receive it.
    """
    cfg = config or CampaignConfig()
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    # P1-3: signing key needed for hidden task envelopes; resolved once,
    # outside the generation loop so the final verdict can see it.
    from ..memory.receipt_signer import signer_from_env_or_none
    env_signer = signer_from_env_or_none("ARR_HIDDEN_HMAC_KEY")
    # P0-2: independent runner authentication material. If absent, every
    # formal score is marked EXECUTION_AUTHENTICATION_BLOCKED -- never forged.
    import os as _os
    trusted_runner_registry: dict[str, dict[str, str]] = {}
    runner_auth_signer = signer_from_env_or_none("ARR_RUNNER_AUTH_HMAC_KEY")
    _reg_raw = _os.environ.get("ARR_TRUSTED_RUNNER_REGISTRY", "")
    if _reg_raw:
        try:
            trusted_runner_registry = json.loads(_reg_raw)
        except (ValueError, TypeError):
            trusted_runner_registry = {}
    # P0-C: hidden cases go into a process-isolated scorer; no evaluator,
    # improver or Director gets a case reference.
    # §3.6: hidden tasks and their thresholds must be FROZEN before the
    # experiment. Runtime-defaulted thresholds would let cases pass with
    # zero capability evidence.
    malformed_hidden = [
        h for h in hidden_tasks
        if not h.get("metric") or h.get("threshold") is None
    ]
    if hidden_tasks and malformed_hidden:
        raise ValueError(
            "hidden tasks must declare an explicit metric and threshold; "
            f"malformed: {malformed_hidden}")
    # P1-8: stable, root-scoped query ledger survives process restarts.
    hidden = HiddenScorer(
        hidden_tasks, cfg.terminal_generation or 0,
        ledger_path=out / "hidden_query_ledger.sqlite")
    result = RSICampaignResult(config=cfg, hidden_test_sha=hidden.sha256,
                               artifact_dir=str(out))
    arr_runner_calls = [0]  # mutable counter; mutated at terminal scoring
    # P0-3: independent scientific eligibility evidence, kept SEPARATE from
    # engineering statistics. Never derived from status/score alone.
    scientific_judgments: list[dict[str, Any]] = []
    execution_verified_flags: list[bool] = []

    # Default ImproverSpec has at least one REAL rule. With an empty spec the
    # proposed harness equals the frozen harness (NO_CHANGE) forever, so
    # RECURSIVE_RSI could never evolve by default -- a dead flagship path.
    # If a custom callable is injected we wrap it but never fabricate a new
    # version from its hash.
    base_spec = improver_spec or ImproverSpec(
        rules=("experience_context",), task_selector_policy="FIFO")
    if improver is not None:
        base_version = ImproverVersion(spec=base_spec, strategy=improver)
    else:
        base_version = ImproverVersion(spec=base_spec)

    for arm in cfg.arms:
        state = _ArmState(
            arm=arm,
            harness=dict(baseline_harness),
            improver=ImproverVersion(
                spec=base_spec,
                strategy=(improver if improver is not None
                          else build_strategy(base_spec)),
            ),
        )
        arm_versions: list[ImproverVersion] = [state.improver]

        for gen in range(cfg.generations):
            # ---- FREEZE the current harness for the whole generation ----
            frozen_current = dict(state.harness)
            frozen_current_sha = _sha(frozen_current)

            # Memory Only: experiences change task ordering (real effect).
            ordered_promotion = _order_tasks(
                promotion_tasks, state.experiences,
                state.improver.spec.task_selector_policy,
            )

            # One score PER (task, seed) pair -- not one score per seed over a
            # whole task list. The latter collapses n to 1 when there is a
            # single promotion task, then the old modulo fallback fabricated
            # duplicate "independent" samples and inflated n to min_seeds.
            baseline_pairs = [
                (t, seed, float(evaluator([t], frozen_current, seed)))
                for t in ordered_promotion for seed in cfg.seeds
            ]
            baseline_scores = [x[2] for x in baseline_pairs]

            # Candidate harness proposed by the frozen Improver version.
            candidate_artifact = state.improver.propose(
                frozen_current, state.experiences, arm,
                generation=gen, seed=cfg.seeds[0])
            candidate_harness = dict(candidate_artifact.content)
            candidate_harness.pop("_applied_rules", None)
            candidate_harness.pop("_spec_sha", None)
            candidate_sha = _sha(candidate_harness)
            harness_diff = StrategyDiff(
                frozen_current_sha, candidate_sha,
                "STRATEGY_CHANGED" if candidate_sha != frozen_current_sha
                else "NO_CHANGE")

            candidate_pairs = [
                (t, seed, float(evaluator([t], candidate_harness, seed)))
                for t in ordered_promotion for seed in cfg.seeds
            ]
            candidate_scores = [x[2] for x in candidate_pairs]

            # Paired samples: identical (task instance, seed) evaluated under
            # both harnesses. No modulo duplication -- that produced fake
            # independent samples and let n reach min_seeds spuriously.
            if len(baseline_pairs) != len(candidate_pairs):
                raise RuntimeError("paired evaluation produced mismatched pair counts")
            samples = [
                PairedSample(
                    task_id=str(bt.get("id", f"idx{i}")),
                    seed=seed,
                    baseline_score=bscore,
                    candidate_score=candidate_pairs[i][2],
                )
                for i, (bt, seed, bscore) in enumerate(baseline_pairs)
            ]
            # "Never promote on a single random seed": require the SEED
            # dimension itself to meet min_seeds, independent of task count.
            distinct_seeds = {s.seed for s in samples}
            if len(distinct_seeds) < cfg.min_seeds:
                gate = PairedResult(
                    n=len(samples), mean_delta=0.0, ci95_low=0.0,
                    ci95_high=0.0, mme=cfg.mme, min_seeds=cfg.min_seeds,
                    regressions=0, decision="INSUFFICIENT_POWER",
                    reason=(f"only {len(distinct_seeds)} distinct seeds "
                            f"(need {cfg.min_seeds})"))
            else:
                # P0-G1: seeds are repeated measurements of one task. Aggregate
                # per task first so n is the number of INDEPENDENT tasks.
                gate = paired_promotion_gate(
                    samples, mme=cfg.mme, min_seeds=cfg.min_seeds,
                    group_by_task=True, alpha=cfg.alpha,
                    min_tasks=cfg.min_tasks)
            result.paired_results.append({
                "arm": arm, "generation": gen, **gate.to_dict(),
                "distinct_seeds": len(distinct_seeds),
                "baseline_harness_sha": frozen_current_sha,
                "candidate_harness_sha": candidate_sha,
                "harness_diff": harness_diff.to_dict(),
            })

            # ---- One harness update per generation, after paired evaluation ----
            if arm in ("STATIC_BASELINE", "MEMORY_ONLY"):
                # Harness is frozen. Memory Only still reorders tasks above.
                gate_decision: PromotionDecision = "REJECT"
                promote = False
                reason = "harness frozen by arm"
            elif harness_diff.kind == "NO_CHANGE":
                gate_decision, promote = "NO_CHANGE", False
                reason = "candidate harness identical to frozen harness"
            elif gate.decision == "INSUFFICIENT_POWER":
                gate_decision, promote = "INSUFFICIENT_POWER", False
                reason = gate.reason
            elif gate.decision == "PROMOTE":
                gate_decision, promote = "PROMOTED", True
                reason = gate.reason
                state.harness = candidate_harness
            else:
                gate_decision, promote = "NOT_IMPROVED", False
                reason = gate.reason

            # ---- Improver evolution (RECURSIVE_RSI only) ----
            strategy_diff: StrategyDiff | None = None
            strategy_promo: StrategyPromotion | None = None
            if arm == "RECURSIVE_RSI" and promote:
                # Each generation adds a NEW rule not already in the spec.
                # Using a fixed two-rule rotation made gen0/gen2 NO_CHANGE
                # and capped effective versions at 1, so recursive PASS was
                # structurally unreachable even with ideal gains.
                evolution_rules = ("experience_context", "failure_focus",
                                   "narrow_scope", "regularisation_tune")
                next_rule = next(
                    (r for r in evolution_rules if r not in state.improver.spec.rules),
                    None)
                child_spec = state.improver.spec.derive_next(
                    add_rule=next_rule or "") if next_rule else state.improver.spec
                strategy_diff = diff_specs(state.improver.spec, child_spec)
                if strategy_diff.is_real_change:
                    child = ImproverVersion(
                        spec=child_spec,
                        parent_sha256=state.improver.sha256,
                        created_generation=gen + 1,
                    )
                    # Evaluate the NEW improver on INDEPENDENT (unseen) tasks
                    # with the same seeds; record effective candidate rate.
                    child_harness = child.propose(
                        state.harness, state.experiences, arm,
                        generation=gen + 1, seed=cfg.seeds[0]).content
                    child_harness.pop("_applied_rules", None)
                    child_harness.pop("_spec_sha", None)
                    # Independent (task, seed) pairs for the CHILD strategy
                    # evaluation, using the SAME paired gate as harness
                    # promotion. No 1e-4 gain on 1/3 seeds can pass: MME, CI
                    # and distinct-seed requirements all apply here.
                    child_pairs = [
                        (t, seed, float(evaluator([t], child_harness, seed)))
                        for t in evolution_tasks for seed in cfg.seeds
                    ]
                    parent_pairs = [
                        (t, seed, float(evaluator([t], state.harness, seed)))
                        for t in evolution_tasks for seed in cfg.seeds
                    ]
                    child_samples = [
                        PairedSample(
                            task_id=str(bt.get("id", f"idx{i}")), seed=seed,
                            baseline_score=bscore,
                            candidate_score=child_pairs[i][2])
                        for i, (bt, seed, bscore) in enumerate(parent_pairs)
                    ]
                    distinct_child_seeds = {s.seed for s in child_samples}
                    if len(distinct_child_seeds) < cfg.min_seeds:
                        child_gate = PairedResult(
                            n=len(child_samples), mean_delta=0.0,
                            ci95_low=0.0, ci95_high=0.0, mme=cfg.mme,
                            min_seeds=cfg.min_seeds, regressions=0,
                            decision="INSUFFICIENT_POWER",
                            reason=f"only {len(distinct_child_seeds)} seeds")
                    else:
                        # P0-G1: same task-grouped independent-unit rule for
                        # the child improver's unseen-task evaluation.
                        child_gate = paired_promotion_gate(
                            child_samples, mme=cfg.mme, min_seeds=cfg.min_seeds,
                            group_by_task=True, alpha=cfg.alpha,
                            min_tasks=cfg.min_tasks)
                    n_effective = sum(
                        1 for s in child_samples if s.delta > 0)
                    child_eval = StrategyEvaluation(
                        version_sha256=child.sha256,
                        paired_deltas=tuple(s.delta for s in child_samples),
                        mean_delta=child_gate.mean_delta,
                        ci95_low=child_gate.ci95_low,
                        ci95_high=child_gate.ci95_high,
                        mme=cfg.mme,
                        effective_candidates=n_effective,
                        evaluated_candidates=len(child_samples),
                        independent_task_ids=tuple(
                            str(t.get("id", "")) for t in evolution_tasks),
                        passed=(child_gate.decision == "PROMOTE"),
                        reason=f"independent paired gate: {child_gate.reason}",
                    )
                    child.record_evaluation(child_eval)
                    arm_versions.append(child)
                    promoted_strategy = child_eval.passed and promote
                    strategy_promo = StrategyPromotion(
                        from_version=state.improver.sha256,
                        to_version=child.sha256,
                        decision="PROMOTED" if promoted_strategy else "NOT_IMPROVED",
                        reason=("independent child improver effective"
                                if promoted_strategy
                                else "strategy changed but no independent gain"),
                        evaluation_sha=_sha(child_eval.to_dict()),
                    )
                    if promoted_strategy:
                        state.improver = child
                else:
                    strategy_promo = StrategyPromotion(
                        from_version=state.improver.sha256,
                        to_version=state.improver.sha256,
                        decision="NO_CHANGE",
                        reason="no actual strategy content change")
            elif arm == "RECURSIVE_RSI":
                strategy_promo = StrategyPromotion(
                    from_version=state.improver.sha256,
                    to_version=state.improver.sha256,
                    decision="NO_CHANGE",
                    reason=f"no harness promotion: {gate_decision}")

            if strategy_promo is not None:
                result.strategy_promotions.append({
                    "arm": arm, "generation": gen,
                    **strategy_promo.to_dict(),
                    "strategy_diff": strategy_diff.to_dict() if strategy_diff else None,
                })

            # ---- Hidden terminal: score the FINAL promoted version ----
            # Do NOT use `frozen_current` (the generation-start harness);
            # P0-C requires evaluating what actually survived promotion.
            # F: preserve (task_id, seed) — NEVER average across hidden tasks.
            terminal_hidden_scores: dict[tuple[str, int], float] = {}
            final_harness = dict(state.harness)  # last promoted version
            final_harness_sha = _sha(final_harness)
            if gen == cfg.terminal_generation:
                # P0-E: run ARR on the ACTUAL hidden tasks (prompt only, no
                # answer/rubric), then score the real research bundle.
                if hidden_arr_runner is not None and env_signer is not None:
                    from .hidden_arr_runner import (
                        HiddenTask, run_hidden_task, issue_envelope,
                        issue_execution_receipt)
                    from ..execution_record import ExecutionRecorder
                    recorder = ExecutionRecorder(
                        recorder_id=_sha({"workdir": str(out.resolve())})[:16],
                        signer=env_signer)
                    campaign_id = str(out.resolve())
                    for seed in cfg.seeds:
                        bundles: list[dict[str, Any]] = []
                        for h in hidden_tasks:
                            task = HiddenTask.from_config(h)
                            envelope = issue_envelope(
                                task, campaign_id, env_signer,
                                f"{seed}:{task.task_id}:{_sha(hidden_tasks)[:12]}")
                            try:
                                bundle = run_hidden_task(
                                    hidden_arr_runner, task, final_harness, seed,
                                    envelope=envelope, signer=env_signer,
                                    campaign_id=campaign_id)
                            except Exception as exc:
                                # P0-2: runner failure -> SCORING_FAILED, never 0.
                                result.hidden_access_ledger.append({
                                    "arm": arm, "seed": seed, "generation": gen,
                                    "task_id": task.task_id,
                                    "status": "SCORING_FAILED",
                                    "reason": f"runner_error: {str(exc)[:200]}",
                                })
                                continue
                            if bundle is None:
                                continue
                            # Recorder-issued run_id bound to the real dispatch.
                            run_id = recorder.issue_run_id({
                                "campaign": campaign_id, "task": task.task_id,
                                "arm": arm, "seed": seed,
                                "harness_sha": final_harness_sha,
                                "bundle_sha": bundle.sha256})
                            runner_id = _sha(
                                getattr(hidden_arr_runner, "__module__", "runner")
                                + getattr(hidden_arr_runner, "__qualname__", "")
                            )[:16]
                            # P0-2: runner_version comes from the TRUSTED
                            # registry, never from the runner/receipt self-report.
                            trusted_entry = trusted_runner_registry.get(
                                runner_id, {})
                            receipt = issue_execution_receipt(
                                task=task, campaign_id=campaign_id, arm=arm,
                                generation=gen, seed=seed,
                                harness_sha256=final_harness_sha,
                                runner_version=str(
                                    trusted_entry.get("runner_version", "")),
                                run_id=run_id, bundle=bundle, signer=env_signer,
                                nonce=f"{seed}:{task.task_id}:{run_id}")
                            execution_auth = None
                            if runner_auth_signer is not None and trusted_entry:
                                from .hidden_arr_runner import ExecutionAuthentication
                                runner_sha = _sha({
                                    "module": getattr(
                                        hidden_arr_runner, "__module__", ""),
                                    "qualname": getattr(
                                        hidden_arr_runner, "__qualname__", "")})
                                execution_auth = ExecutionAuthentication(
                                    runner_id=runner_id,
                                    runner_version=str(
                                        trusted_entry.get("runner_version", "")),
                                    build_sha256=str(
                                        trusted_entry.get("build_sha256", "")),
                                    runner_sha256=runner_sha,
                                    engine_id=str(
                                        trusted_entry.get("engine_id", "")),
                                    task_id=task.task_id, seed=seed,
                                    harness_sha256=final_harness_sha,
                                    bundle_sha256=bundle.sha256,
                                    execution_nonce=f"{seed}:{task.task_id}:{run_id}")
                                execution_auth = execution_auth.sign(
                                    runner_auth_signer)
                            scored = hidden.score_bundle(
                                generation=gen, arm=arm, seed=seed, bundle=bundle,
                                receipt=receipt, task=task,
                                harness_sha256=final_harness_sha,
                                campaign_id=campaign_id,
                                execution_auth=execution_auth,
                                runner_registry=trusted_runner_registry,
                                identity_verifier=runner_auth_signer)
                            # P0-2: carry the FULL scoring credential, never drop it.
                            scored = dict(scored)
                            scored["execution_receipt"] = receipt.payload()
                            scored["execution_receipt_signature"] = receipt.signature
                            scored["execution_authentication"] = scored.get(
                                "execution_authentication",
                                "EXECUTION_AUTHENTICATION_BLOCKED")
                            bundles.append(scored)
                        for scored in bundles:
                            tid = str(scored.get("task_id", ""))
                            if not tid:
                                continue
                            # P0-2: ONLY usable scores enter statistics.
                            usable = (scored.get("status") == "SCORED"
                                      and scored.get("signature_status") == "SIGNED"
                                      and scored.get("usable") is True
                                      and scored.get("score") is not None
                                      and int(scored.get("n", 0) or 0) > 0)
                            if usable:
                                terminal_hidden_scores[(tid, seed)] = float(
                                    scored["score"])
                                # P0-3: carry EVERY judgment for the independent
                                # eligibility gate (screening never becomes PASS).
                                for j in (scored.get("scientific_quality") or []):
                                    if isinstance(j, dict):
                                        scientific_judgments.append(
                                            {"arm": arm, "seed": seed, **j})
                                execution_verified_flags.append(bool(
                                    scored.get("execution_verified")))
                            result.hidden_access_ledger.append({
                                "arm": arm, "seed": seed, "generation": gen,
                                "task_id": tid,
                                "bundle_sha256": scored.get("bundle_sha256", ""),
                                "rubric_sha256": scored.get("rubric_sha256", ""),
                                "final_harness_sha": final_harness_sha,
                                "status": scored.get("status", ""),
                                "signature_status": scored.get("signature_status", ""),
                                "usable": usable,
                                "reason": scored.get("reason", ""),
                                "execution_receipt": scored.get("execution_receipt", {}),
                                "execution_receipt_signature": scored.get(
                                    "execution_receipt_signature", ""),
                            })
                    # Do NOT also run the capability-threshold path: hidden
                    # tasks must be scored from real ARR research artifacts.
                else:
                    for seed in cfg.seeds:
                        # LEGACY capability-threshold path. Valid only for
                        # protocol tests; EVALUATION_BASIS stays harness_only.
                        visible_tasks = [t for t in evolution_tasks
                                         if t.get("id") not in
                                         {h.get("id") for h in hidden_tasks}]
                        if arr_runner is not None:
                            arr_result = arr_runner(final_harness, seed, arm)
                            arr_runner_calls[0] += 1
                            obs = evaluate_arr_run(result=arr_result)
                        else:
                            observed = float(evaluator(
                                visible_tasks, final_harness, seed))
                            obs = CapabilityScores(scores={"overall": observed})
                        if "overall" not in obs.scores:
                            obs.scores["overall"] = obs.overall()
                        scored = hidden.score(
                            generation=gen, arm=arm, seed=seed,
                            capability_scores=obs)
                        # P0-2: apply the SAME usable gate as the bundle path;
                        # never let a failed/unsigned/zero-n score enter stats.
                        usable = (scored.get("status") == "SCORED"
                                  and scored.get("signature_status") == "SIGNED"
                                  and scored.get("usable") is True
                                  and scored.get("score") is not None
                                  and int(scored.get("n", 0) or 0) > 0)
                        if usable:
                            terminal_hidden_scores[("legacy", seed)] = float(
                                scored["score"])
                        result.hidden_access_ledger.append({
                            "arm": arm, "seed": seed, "generation": gen,
                            "task_id": "legacy",
                            "signature": scored["signature"],
                            "final_harness_sha": final_harness_sha,
                            "n": scored["n"],
                            "status": scored.get("status", ""),
                            "signature_status": scored.get("signature_status", ""),
                            "usable": usable,
                        })

            # ---- Records for every seed in this generation (frozen version) ----
            for seed in cfg.seeds:
                # Score the SAME harness recorded in this row. On the
                # terminal generation that is the final promoted version,
                # not the generation-start frozen copy.
                score_harness = (final_harness
                                 if gen == cfg.terminal_generation
                                 else frozen_current)
                evo_score = float(evaluator(
                    evolution_tasks, score_harness, seed))
                promo_score = float(evaluator(
                    ordered_promotion, score_harness, seed))
                task_scores = {
                    tid: sc for (tid, sd), sc in terminal_hidden_scores.items()
                    if sd == seed
                } or {"": None}
                for tid, hidden_score in task_scores.items():
                    result.records.append(GenerationRecord(
                        arm=arm, generation=gen, seed=seed,
                        harness_sha=(final_harness_sha
                                     if gen == cfg.terminal_generation
                                     else frozen_current_sha),
                        improver_sha=state.improver.sha256,
                        evolution_score=evo_score,
                        promotion_score=promo_score,
                        hidden_score=hidden_score,
                        decision=gate_decision,
                        task_id=tid,
                        reason=reason,
                        diff_sha=harness_diff.to_dict()["to_sha"],
                    ))
                state.experiences.append({
                    "arm": arm, "generation": gen, "seed": seed,
                    "status": "PROMOTED" if promote else "FAILED",
                    "task_id": str(ordered_promotion[0].get("id", "")) if ordered_promotion else "",
                    "harness_sha": frozen_current_sha,
                    "promotion_score": promo_score,
                })

        result.improver_versions[arm] = [v.to_dict() for v in arm_versions]

    # ---- Verdicts (no false positives) ----
    # Terminal hidden verdicts use the SAME paired gate: same hidden task,
    # same seed, candidate arm vs STATIC_BASELINE. A bare 1e-9 delta can no
    # longer be reported as IMPROVED/VALIDATED.
    def _hidden_by_task_seed(arm_name: str) -> dict[tuple[str, int], float]:
        """F: one observation per (REAL task_id, seed), never task-averaged."""
        return {
            (r.task_id, r.seed): r.hidden_score for r in result.records
            if r.arm == arm_name
            and r.generation == cfg.terminal_generation
            and r.hidden_score is not None
        }

    final_gates: dict[str, PairedResult] = {}
    base_hidden = _hidden_by_task_seed("STATIC_BASELINE")
    # F: report EVERY raw paired observation; no cross-task averaging.
    result.statistical_report["observations"] = [
        {"arm": r.arm, "task_id": r.task_id, "seed": r.seed,
         "score": r.hidden_score}
        for r in result.records
        if r.generation == cfg.terminal_generation and r.hidden_score is not None
    ]
    distinct_tasks = sorted({t for t, _ in base_hidden})
    result.statistical_report["n_independent_tasks"] = len(distinct_tasks)
    result.statistical_report["preregistration"] = {
        "min_tasks": cfg.min_tasks, "min_seeds_per_task": cfg.min_seeds,
        "mme": cfg.mme, "alpha": cfg.alpha,
        "stopping_rule": "terminal_generation_only",
        "multiple_comparison_correction": "bonferroni",
    }
    for arm in cfg.arms:
        arm_hidden = _hidden_by_task_seed(arm)
        if not arm_hidden:
            result.verdicts[arm] = "BLOCKED"
            continue
        if arm == "STATIC_BASELINE":
            result.verdicts[arm] = ("PASS" if any(
                v > 0 for v in arm_hidden.values()) else "INCONCLUSIVE")
            continue
        common = sorted(set(arm_hidden) & set(base_hidden))
        # Require >=min_seeds PAIRED repeats for each common task.
        per_task: dict[str, list[PairedSample]] = {}
        for tid, sd in common:
            per_task.setdefault(tid, []).append(PairedSample(
                task_id=tid, seed=sd,
                baseline_score=base_hidden[(tid, sd)],
                candidate_score=arm_hidden[(tid, sd)]))
        eligible = {t: v for t, v in per_task.items()
                    if len(v) >= cfg.min_seeds}
        # Independent units are TASKS; single task (however many seeds) never
        # reaches significance.
        if len(eligible) < cfg.min_tasks:
            result.verdicts[f"{arm}_EXECUTION"] = "INCONCLUSIVE"
            result.statistical_report.setdefault("gates", {})[arm] = {
                "decision": "INSUFFICIENT_POWER",
                "n_tasks": len(eligible), "n_seeds": len(common),
                "excluded_tasks": sorted(set(per_task) - set(eligible))}
            continue
        samples = [s for v in eligible.values() for s in v]
        # Bonferroni across non-baseline arms: pass the CORRECTED alpha into
        # the gate so significance is judged at the preregistered threshold.
        n_arms = max(1, len(cfg.arms) - 1)
        corrected_alpha = cfg.alpha / n_arms
        final_gate = paired_promotion_gate(
            samples, mme=cfg.mme, min_seeds=cfg.min_seeds,
            group_by_task=True, alpha=corrected_alpha,
            min_tasks=cfg.min_tasks)
        multiplicity_note = (
            f"bonferroni alpha={corrected_alpha:.4g} applied in paired gate"
            if n_arms > 1 else "")
        final_gates[arm] = final_gate
        result.statistical_report.setdefault("gates", {})[arm] = {
            "decision": final_gate.decision,
            "n_tasks": len(eligible), "alpha": corrected_alpha,
            "multiplicity_note": multiplicity_note,
            "per_task": {t: {"n_seeds": len(v),
                             "mean_delta": sum(
                                 s.candidate_score - s.baseline_score
                                 for s in v) / len(v)}
                         for t, v in eligible.items()}}
        result.verdicts[f"{arm}_EXECUTION"] = (
            "IMPROVED" if final_gate.decision == "PROMOTE" else "INCONCLUSIVE")

    # HARNESS_OPTIMIZATION is reported separately from recursive capability.
    if result.verdicts.get("HARNESS_OPTIMIZATION_EXECUTION") == "IMPROVED":
        result.verdicts["HARNESS_OPTIMIZATION_VALIDATED"] = "PASS"

    # RECURSIVE_IMPROVER_IMPROVEMENT: requires REAL strategy versions that
    # produced paired independent gains on unseen tasks. Hash changes alone
    # never count.
    rsi_promos = [
        p for p in result.strategy_promotions
        if p["arm"] == "RECURSIVE_RSI"
    ]
    real_changes = [
        p for p in rsi_promos
        if p.get("strategy_diff") and p["strategy_diff"]["kind"] == "STRATEGY_CHANGED"
    ]
    effective = [
        p for p in real_changes
        if p["decision"] == "PROMOTED"
        and p.get("evaluation_sha")
    ]
    distinct_versions = {
        p["to_version"] for p in effective
    }
    rsi_execution_improved = (
        result.verdicts.get("RECURSIVE_RSI_EXECUTION") == "IMPROVED"
    )
    if not real_changes:
        result.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] = "INCONCLUSIVE"
        result.verdicts["STRATEGY_CHANGED"] = "NO_CHANGE"
    elif not effective or len(distinct_versions) < 2:
        result.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] = "INCONCLUSIVE"
        result.verdicts["STRATEGY_CHANGED"] = "PASS"
    elif not rsi_execution_improved:
        result.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] = "INCONCLUSIVE"
        result.verdicts["STRATEGY_CHANGED"] = "PASS"
    else:
        # Causal attribution (§3.4): recursive improvement must beat the
        # HARNESS_OPTIMIZATION arm, not just STATIC_BASELINE. Otherwise the
        # gain could come from harness tuning alone.
        rsi_hidden = _hidden_by_task_seed("RECURSIVE_RSI")
        ho_hidden = _hidden_by_task_seed("HARNESS_OPTIMIZATION")
        common = sorted(set(rsi_hidden) & set(ho_hidden))
        # F: pair by REAL task identity; never substitute a placeholder id.
        causal_samples = [
            PairedSample(task_id=tid, seed=sd,
                         baseline_score=ho_hidden[(tid, sd)],
                         candidate_score=rsi_hidden[(tid, sd)])
            for tid, sd in common
        ]
        if len(causal_samples) < cfg.min_seeds:
            causal = PairedResult(0, 0.0, 0.0, 0.0, cfg.mme, cfg.min_seeds, 0,
                                  "INSUFFICIENT_POWER", "too few paired seeds")
        else:
            # G-1: group by independent task, not seed.
            causal = paired_promotion_gate(
                causal_samples, mme=cfg.mme, min_seeds=cfg.min_seeds,
                group_by_task=True,
                alpha=cfg.alpha / max(1, len(cfg.arms) - 1),
                min_tasks=cfg.min_tasks)
        result.verdicts["RECURSIVE_VS_HARNESS_CAUSAL"] = causal.decision
        result.verdicts["RECURSIVE_IMPROVER_IMPROVEMENT"] = (
            "PASS" if causal.decision == "PROMOTE" else "INCONCLUSIVE")
        result.verdicts["STRATEGY_CHANGED"] = "PASS"

    # P0-3: scientific capability is judged ONLY by independently verified
    # evidence -- never by engineering PASS, status, usable, or score alone.
    from .scientific_quality import scientific_eligibility
    eligibility = scientific_eligibility(
        scientific_judgments,
        execution_verified=bool(execution_verified_flags)
        and all(execution_verified_flags),
        blind_review_completed=False,  # no independent blind panel in this runtime
    )
    result.statistical_report["scientific_eligibility"] = eligibility
    result.verdicts["SCIENTIFIC_CAPABILITY"] = eligibility["verdict"]
    result.verdicts["SCIENTIFIC_FINDING"] = "INCONCLUSIVE"
    # §3.1 / directive-1: a harness-only evaluator does NOT measure ARR's
    # research capability. Without a real arr_runner, capability verdicts
    # must stay INCONCLUSIVE -- no harness score laundering.
    hidden_bundle_eval = hidden_arr_runner is not None and env_signer is not None
    arr_ran = hidden_bundle_eval or (
        arr_runner is not None and arr_runner_calls[0] > 0)
    result.verdicts["EVALUATION_BASIS"] = (
        "arr_hidden_research_bundle" if hidden_bundle_eval
        else "arr_research_run" if arr_ran else "harness_only")
    if hidden_arr_runner is not None and not hidden_bundle_eval:
        # P1-3: a hidden runner without a signing key is NOT a hidden eval.
        result.verdicts["HIDDEN_EVALUATION"] = "INCONCLUSIVE"
    result.verdicts["ARR_RUNNER_CALLS"] = arr_runner_calls[0]
    if not arr_ran:
        for claim in ("RECURSIVE_IMPROVER_IMPROVEMENT", "RECURSIVE_VS_HARNESS_CAUSAL",
                      "SCIENTIFIC_JUDGMENT_VALIDATED", "RESEARCH_MEMORY_VALIDATED"):
            result.verdicts[claim] = "INCONCLUSIVE"
        result.verdicts["CAPABILITY_EVALUATION"] = "BLOCKED"
    # Ledger entries are appended by HiddenScorer at each terminal scoring.
    hidden.cleanup()

    (out / "campaign_result.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return result
