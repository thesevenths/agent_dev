"""Real Improver versioning for recursive harness RSI.

The previous implementation derived `improver_sha` from generation metadata
and treated "hash changed" as "capability improved". That is a false positive:
a hash is an identity, not evidence of improvement.

This module separates:
  * ImproverSpec       -- serializable strategy content (the real change)
  * ImproverVersion    -- an executable strategy built from that spec
  * StrategyArtifact   -- the concrete artifact a version produced
  * StrategyDiff       -- NO_CHANGE vs STRATEGY_CHANGED (content-based)
  * StrategyExecution  -- a recorded execution of a version
  * StrategyEvaluation -- paired evidence about that version's effectiveness
  * StrategyPromotion  -- PROMOTED / REJECTED / NO_CHANGE / NOT_IMPROVED

A version's identity hash is derived ONLY from its normative spec content.
External labels cannot fabricate a "new strategy".
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal

StrategyChange = Literal["NO_CHANGE", "STRATEGY_CHANGED"]
PromotionDecision = Literal[
    "PROMOTED", "REJECTED", "NO_CHANGE", "NOT_IMPROVED", "INSUFFICIENT_POWER"
]


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ImproverSpec:
    """Normative, serializable strategy content.

    Only these fields define identity. Changing a label outside this spec is
    NOT a strategy change.
    """
    rules: tuple[str, ...] = ()
    prompt_template: str = ""
    code_patch_ref: str = ""  # reference to a reviewed, sandboxed patch
    task_selector_policy: str = "FIFO"

    @property
    def content_sha256(self) -> str:
        return _sha({
            "rules": sorted(self.rules),
            "prompt_template": self.prompt_template,
            "code_patch_ref": self.code_patch_ref,
            "task_selector_policy": self.task_selector_policy,
        })

    def derive_next(self, *, add_rule: str = "", prompt_template: str | None = None,
                    task_selector_policy: str | None = None) -> "ImproverSpec":
        """Produce a child spec. Returns a NEW spec; never mutates self."""
        rules = tuple(sorted(set(self.rules) | ({add_rule} if add_rule else set())))
        return ImproverSpec(
            rules=rules,
            prompt_template=(self.prompt_template if prompt_template is None
                             else prompt_template),
            code_patch_ref=self.code_patch_ref,
            task_selector_policy=(self.task_selector_policy
                                  if task_selector_policy is None
                                  else task_selector_policy),
        )


def build_strategy(spec: ImproverSpec) -> Callable[[dict[str, Any], list[dict[str, Any]], str], dict[str, Any]]:
    """Build a REAL executable strategy from a spec.

    Every rule has a concrete, deterministic effect on the proposed harness.
    Two specs with the same content produce behaviourally identical callables;
    two specs with different content produce genuinely different behaviour.
    """
    def strategy(harness: dict[str, Any], experiences: list[dict[str, Any]],
                 arm: str) -> dict[str, Any]:
        proposed = dict(harness)
        applied: list[str] = []
        if "experience_context" in spec.rules:
            proposed["experience_context_n"] = len(experiences)
            applied.append("experience_context")
        if "failure_focus" in spec.rules:
            failures = [e for e in experiences if e.get("status") == "FAILED"]
            proposed["failure_focus_n"] = len(failures)
            applied.append("failure_focus")
        if "narrow_scope" in spec.rules:
            proposed["scope"] = "narrowed"
            applied.append("narrow_scope")
        if "regularisation_tune" in spec.rules:
            proposed["regularisation_step"] = proposed.get("regularisation_step", 0) + 1
            applied.append("regularisation_tune")
        if spec.prompt_template:
            proposed["strategy_prompt_sha"] = _sha(spec.prompt_template)
            applied.append("prompt")
        if spec.code_patch_ref:
            # A patch is only a REFERENCE. Execution requires the sandboxed
            # harness evolution path; here we only record the intent.
            proposed["code_patch_ref"] = spec.code_patch_ref
            applied.append("code_patch_ref")
        proposed["_applied_rules"] = tuple(applied)
        proposed["_spec_sha"] = spec.content_sha256
        return proposed
    return strategy


@dataclass
class StrategyArtifact:
    """What a version actually produced (not just a hash)."""
    artifact_id: str
    version_sha256: str
    generation: int
    harness_sha256: str
    applied_rules: tuple[str, ...]
    content: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "version_sha256": self.version_sha256,
            "generation": self.generation,
            "harness_sha256": self.harness_sha256,
            "applied_rules": list(self.applied_rules),
            "content": self.content,
        }


@dataclass
class StrategyExecution:
    version_sha256: str
    generation: int
    seed: int
    status: str  # EXECUTED | FAILED | NO_CHANGE
    artifact_id: str = ""
    reason: str = ""
    executed_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_sha256": self.version_sha256, "generation": self.generation,
            "seed": self.seed, "status": self.status, "artifact_id": self.artifact_id,
            "reason": self.reason, "executed_at": self.executed_at,
        }


@dataclass
class StrategyEvaluation:
    """Paired, independent evidence about a version's effectiveness."""
    version_sha256: str
    paired_deltas: tuple[float, ...]
    mean_delta: float
    ci95_low: float
    ci95_high: float
    mme: float
    effective_candidates: int
    evaluated_candidates: int
    independent_task_ids: tuple[str, ...]
    passed: bool
    reason: str = ""

    @property
    def effective_rate(self) -> float:
        return (self.effective_candidates / self.evaluated_candidates
                if self.evaluated_candidates else 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_sha256": self.version_sha256,
            "paired_deltas": list(self.paired_deltas),
            "mean_delta": self.mean_delta,
            "ci95_low": self.ci95_low, "ci95_high": self.ci95_high,
            "mme": self.mme, "effective_candidates": self.effective_candidates,
            "evaluated_candidates": self.evaluated_candidates,
            "effective_rate": self.effective_rate,
            "independent_task_ids": list(self.independent_task_ids),
            "passed": self.passed, "reason": self.reason,
        }


@dataclass
class StrategyPromotion:
    from_version: str
    to_version: str
    decision: PromotionDecision
    reason: str
    evaluation_sha: str = ""
    promoted_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_version": self.from_version, "to_version": self.to_version,
            "decision": self.decision, "reason": self.reason,
            "evaluation_sha": self.evaluation_sha, "promoted_at": self.promoted_at,
        }


@dataclass
class StrategyDiff:
    from_sha: str
    to_sha: str
    kind: StrategyChange
    changed_fields: tuple[str, ...] = ()

    @property
    def is_real_change(self) -> bool:
        return self.kind == "STRATEGY_CHANGED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_sha": self.from_sha, "to_sha": self.to_sha,
            "kind": self.kind, "changed_fields": list(self.changed_fields),
        }


def diff_specs(old: ImproverSpec, new: ImproverSpec) -> StrategyDiff:
    """Content-based diff. Hash equality is the definitive NO_CHANGE test."""
    if old.content_sha256 == new.content_sha256:
        return StrategyDiff(old.content_sha256, new.content_sha256, "NO_CHANGE")
    changed = []
    if old.rules != new.rules:
        changed.append("rules")
    if old.prompt_template != new.prompt_template:
        changed.append("prompt_template")
    if old.code_patch_ref != new.code_patch_ref:
        changed.append("code_patch_ref")
    if old.task_selector_policy != new.task_selector_policy:
        changed.append("task_selector_policy")
    return StrategyDiff(old.content_sha256, new.content_sha256,
                        "STRATEGY_CHANGED", tuple(changed))


@dataclass
class ImproverVersion:
    """An executable Improver version with its evidence ledger."""
    spec: ImproverSpec
    parent_sha256: str = ""
    created_generation: int = 0
    strategy: Callable[[dict[str, Any], list[dict[str, Any]], str], dict[str, Any]] | None = None

    executions: list[StrategyExecution] = field(default_factory=list)
    evaluations: list[StrategyEvaluation] = field(default_factory=list)
    artifacts: list[StrategyArtifact] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.strategy is None:
            self.strategy = build_strategy(self.spec)

    @property
    def sha256(self) -> str:
        return self.spec.content_sha256

    def propose(self, harness: dict[str, Any], experiences: list[dict[str, Any]],
                arm: str, *, generation: int, seed: int) -> StrategyArtifact:
        assert self.strategy is not None
        proposed = self.strategy(harness, experiences, arm)
        artifact = StrategyArtifact(
            artifact_id=_sha({"v": self.sha256, "g": generation,
                              "s": seed, "h": _sha(harness)}),
            version_sha256=self.sha256,
            generation=generation,
            harness_sha256=_sha(proposed),
            applied_rules=tuple(proposed.get("_applied_rules", ())),
            content=proposed,
        )
        self.artifacts.append(artifact)
        # An empty strategy (or one that applies no rules) changed nothing.
        # Don't record a no-op as a real execution.
        applied = tuple(proposed.get("_applied_rules", ()))
        status = "EXECUTED" if applied else "NO_CHANGE"
        self.executions.append(StrategyExecution(
            version_sha256=self.sha256, generation=generation, seed=seed,
            status=status, artifact_id=artifact.artifact_id,
            reason="" if applied else "no strategy rule applied"))
        return artifact

    def record_evaluation(self, evaluation: StrategyEvaluation) -> None:
        self.evaluations.append(evaluation)

    @property
    def best_effective_rate(self) -> float:
        return max((e.effective_rate for e in self.evaluations), default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "parent_sha256": self.parent_sha256,
            "spec": {
                "rules": list(self.spec.rules),
                "prompt_template": self.spec.prompt_template,
                "code_patch_ref": self.spec.code_patch_ref,
                "task_selector_policy": self.spec.task_selector_policy,
            },
            "created_generation": self.created_generation,
            "executions": [e.to_dict() for e in self.executions],
            "evaluations": [e.to_dict() for e in self.evaluations],
            "artifacts": [a.to_dict() for a in self.artifacts],
            "best_effective_rate": self.best_effective_rate,
        }
