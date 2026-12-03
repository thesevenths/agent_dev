"""P0-E: controlled ARR runner for hidden research tasks.

The runner receives ONLY the task prompt (question/context), never the answer,
rubric or threshold. It performs the full ARR research loop and returns a
signed research artifact bundle. An independent scorer reads the bundle.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@dataclass
class HiddenTask:
    """What ARR is allowed to see -- answer/rubric are STRIPPED."""
    task_id: str
    question: str
    context: str = ""
    metric: str = "overall"
    threshold: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "HiddenTask":
        # Explicitly do NOT copy answer/rubric/solution fields into the prompt.
        return cls(
            task_id=str(cfg.get("id", "")),
            question=str(cfg.get("question", cfg.get("prompt", ""))),
            context=str(cfg.get("context", "")),
            metric=str(cfg.get("metric", "overall")),
            threshold=float(cfg.get("threshold", 0.0)),
        )

    def prompt(self) -> str:
        """The ONLY content delivered to the ARR runner.

        task_id IS included: the runner must echo it in the result bundle so
        the scorer can distinguish multiple hidden tasks. It carries no answer,
        rubric, metric or threshold information.
        """
        return json.dumps({"task_id": self.task_id, "question": self.question,
                           "context": self.context},
                          ensure_ascii=False, sort_keys=True)


@dataclass
class ResearchArtifactBundle:
    """Full ARR research trace on the hidden task, independently scoreable."""
    task_id: str
    question: str
    questions_found: list[str] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    theories: list[dict[str, Any]] = field(default_factory=list)
    experiments: list[dict[str, Any]] = field(default_factory=list)
    analysis: list[dict[str, Any]] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    memory_updates: list[dict[str, Any]] = field(default_factory=list)
    agent_self_score: float | None = None  # NEVER used by scorer

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "question": self.question,
            "questions_found": self.questions_found,
            "hypotheses": self.hypotheses, "theories": self.theories,
            "experiments": self.experiments, "analysis": self.analysis,
            "evidence_refs": self.evidence_refs,
            "memory_updates": self.memory_updates,
        }

    @property
    def sha256(self) -> str:
        return _sha(self.to_dict())


@dataclass(frozen=True)
class TaskEnvelope:
    """P1-3: framework-issued binding for a hidden task dispatch."""
    task_id: str
    question_sha256: str
    context_sha256: str
    campaign_id: str
    nonce: str
    signature: str = ""

    def payload(self) -> dict[str, Any]:
        return {"task_id": self.task_id,
                "question_sha256": self.question_sha256,
                "context_sha256": self.context_sha256,
                "campaign_id": self.campaign_id, "nonce": self.nonce}

    def sign(self, signer: Any) -> "TaskEnvelope":
        object.__setattr__(self, "signature", signer.sign(self.payload()))
        return self

    def verify(self, signer: Any, task: HiddenTask, campaign_id: str) -> bool:
        return (bool(self.signature) and signer.verify(self.payload(), self.signature)
                and self.task_id == task.task_id
                and self.question_sha256 == _sha(task.question)
                and self.context_sha256 == _sha(task.context)
                and self.campaign_id == campaign_id)


def issue_envelope(
    task: HiddenTask, campaign_id: str, signer: Any, nonce: str,
) -> TaskEnvelope:
    return TaskEnvelope(
        task_id=task.task_id, question_sha256=_sha(task.question),
        context_sha256=_sha(task.context), campaign_id=campaign_id,
        nonce=nonce).sign(signer)


@dataclass(frozen=True)
class ResearchExecutionReceipt:
    """P0-2: proof that a SPECIFIC bundle came from a SPECIFIC dispatch.

    Binds campaign/task/question/context/arm/generation/seed/harness/runner/
    run/bundle identity + a nonce. Without a valid, signed receipt the bundle
    is NOT scoreable: a self-issued bundle cannot claim independent execution.
    """
    campaign_id: str
    task_id: str
    question_sha256: str
    context_sha256: str
    arm: str
    generation: int
    seed: int
    harness_sha256: str
    runner_version: str
    run_id: str
    bundle_sha256: str
    nonce: str
    signature: str = ""

    def payload(self) -> dict[str, Any]:
        return {"campaign_id": self.campaign_id, "task_id": self.task_id,
                "question_sha256": self.question_sha256,
                "context_sha256": self.context_sha256, "arm": self.arm,
                "generation": self.generation, "seed": self.seed,
                "harness_sha256": self.harness_sha256,
                "runner_version": self.runner_version, "run_id": self.run_id,
                "bundle_sha256": self.bundle_sha256, "nonce": self.nonce}

    def sign(self, signer: Any) -> "ResearchExecutionReceipt":
        object.__setattr__(self, "signature", signer.sign(self.payload()))
        return self

    def verify(
        self, signer: Any, *, task: HiddenTask, campaign_id: str,
        arm: str, generation: int, seed: int, harness_sha256: str,
        bundle_sha256: str,
    ) -> bool:
        if not self.signature or not signer.verify(self.payload(), self.signature):
            return False
        return (self.campaign_id == campaign_id
                and self.task_id == task.task_id
                and self.question_sha256 == _sha(task.question)
                and self.context_sha256 == _sha(task.context)
                and self.arm == arm and self.generation == generation
                and self.seed == seed
                and self.harness_sha256 == harness_sha256
                and self.bundle_sha256 == bundle_sha256
                and bool(self.run_id) and bool(self.nonce))


def issue_execution_receipt(
    *, task: HiddenTask, campaign_id: str, arm: str, generation: int,
    seed: int, harness_sha256: str, runner_version: str, run_id: str,
    bundle: ResearchArtifactBundle, signer: Any,
    nonce: str,
) -> ResearchExecutionReceipt:
    """Issue a receipt AFTER a successful dispatch. The run_id must be the
    recorder-issued identity supplied by the caller (never engine-generated)."""
    if not run_id:
        raise ValueError("execution receipt requires a recorder-issued run_id")
    return ResearchExecutionReceipt(
        campaign_id=campaign_id, task_id=task.task_id,
        question_sha256=_sha(task.question), context_sha256=_sha(task.context),
        arm=arm, generation=generation, seed=seed,
        harness_sha256=harness_sha256, runner_version=runner_version,
        run_id=run_id, bundle_sha256=bundle.sha256, nonce=nonce).sign(signer)


@dataclass(frozen=True)
class ExecutionAuthentication:
    """P0-2: independent proof of WHICH runner really executed.

    Distinct from ResearchExecutionReceipt: a receipt is campaign-signed and
    only proves dispatch binding. This authentication must be signed by an
    INDEPENDENT verifier and checked against a trusted runner registry.
    """
    runner_id: str
    runner_version: str
    build_sha256: str
    runner_sha256: str
    engine_id: str
    task_id: str
    seed: int
    harness_sha256: str
    bundle_sha256: str
    execution_nonce: str
    identity_signature: str = ""

    def payload(self) -> dict[str, Any]:
        return {"runner_id": self.runner_id,
                "runner_version": self.runner_version,
                "build_sha256": self.build_sha256,
                "runner_sha256": self.runner_sha256,
                "engine_id": self.engine_id, "task_id": self.task_id,
                "seed": self.seed, "harness_sha256": self.harness_sha256,
                "bundle_sha256": self.bundle_sha256,
                "execution_nonce": self.execution_nonce}

    def sign(self, signer: Any) -> "ExecutionAuthentication":
        object.__setattr__(self, "identity_signature", signer.sign(self.payload()))
        return self

    def verify(
        self, signer: Any, registry: Any, *,
        expected_task_id: str = "", expected_seed: int | None = None,
        expected_harness_sha256: str = "",
        expected_bundle_sha256: str = "",
    ) -> tuple[bool, str]:
        """Verify signature, trusted registry AND per-scoring context binding.

        P0-2 (BUG-3): a signed authentication for one bundle/task/seed must
        NEVER be replayable on another. All provided expected values are
        checked against the SIGNED payload on every verification.
        """
        if signer is None or registry is None:
            return False, "EXECUTION_AUTHENTICATION_BLOCKED"
        if not self.identity_signature or \
                not signer.verify(self.payload(), self.identity_signature):
            return False, "EXECUTION_AUTHENTICATION_INVALID_SIGNATURE"
        entry = registry.get(self.runner_id)
        if entry is None:
            return False, "EXECUTION_AUTHENTICATION_UNKNOWN_RUNNER"
        if str(entry.get("runner_version", "")) != self.runner_version or \
                str(entry.get("build_sha256", "")) != self.build_sha256:
            return False, "EXECUTION_AUTHENTICATION_BUILD_MISMATCH"
        # Context binding: prevent replay across tasks/seeds/harness/bundles.
        if expected_task_id and str(self.task_id) != str(expected_task_id):
            return False, "EXECUTION_AUTHENTICATION_TASK_MISMATCH"
        if expected_seed is not None and int(self.seed) != int(expected_seed):
            return False, "EXECUTION_AUTHENTICATION_SEED_MISMATCH"
        if expected_harness_sha256 and \
                str(self.harness_sha256) != str(expected_harness_sha256):
            return False, "EXECUTION_AUTHENTICATION_HARNESS_MISMATCH"
        if expected_bundle_sha256 and \
                str(self.bundle_sha256) != str(expected_bundle_sha256):
            return False, "EXECUTION_AUTHENTICATION_BUNDLE_MISMATCH"
        return True, "EXECUTION_AUTHENTICATED"


HiddenARRRunner = Callable[[str, dict[str, Any], int], ResearchArtifactBundle]
# signature: (task_prompt, harness, seed) -> bundle; answer/rubric NOT passed


class ScoringFailed(RuntimeError):
    """P1-7: worker/envelope failure -> SCORING_FAILED, never a silent retry."""


def run_hidden_task(
    runner: HiddenARRRunner | None,
    task: HiddenTask,
    harness: dict[str, Any],
    seed: int,
    *, envelope: TaskEnvelope | None = None,
    signer: Any | None = None,
    campaign_id: str = "",
) -> ResearchArtifactBundle | None:
    """Run a hidden task with strict identity verification.

    P1-1/2: task_id AND question must BOTH match exactly. No
    object.__setattr__ mask -- a runner that returns a wrong identity is a
    SCORING_FAILED, not a silently corrected bundle.
    """
    if runner is None:
        return None
    if envelope is not None and signer is not None:
        if not envelope.verify(signer, task, campaign_id):
            raise ScoringFailed("task envelope invalid (task/question/context/campaign)")
    try:
        bundle = runner(task.prompt(), harness, seed)
    except Exception as exc:
        raise ScoringFailed(f"hidden runner failed: {exc}") from exc
    if not isinstance(bundle, ResearchArtifactBundle):
        raise ScoringFailed("hidden ARR runner must return ResearchArtifactBundle")
    # BOTH fields must be exact. Substring containment allowed a wrong id.
    if bundle.task_id != task.task_id:
        raise ScoringFailed(
            f"bundle task_id {bundle.task_id!r} != dispatched {task.task_id!r}")
    if bundle.question != task.question:
        raise ScoringFailed("bundle question != dispatched question")
    return bundle
