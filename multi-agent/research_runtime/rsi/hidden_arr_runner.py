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


HiddenARRRunner = Callable[[str, dict[str, Any], int], ResearchArtifactBundle]
# signature: (task_prompt, harness, seed) -> bundle; answer/rubric NOT passed


def run_hidden_task(
    runner: HiddenARRRunner | None,
    task: HiddenTask,
    harness: dict[str, Any],
    seed: int,
) -> ResearchArtifactBundle | None:
    """Run a hidden task. No runner -> BLOCKED (None), never a fabricated score."""
    if runner is None:
        return None
    bundle = runner(task.prompt(), harness, seed)
    if not isinstance(bundle, ResearchArtifactBundle):
        raise ValueError("hidden ARR runner must return ResearchArtifactBundle")
    # Ensure the runner did not echo the answer/rubric back into the prompt field.
    if task.question not in bundle.question and task.task_id != bundle.task_id:
        raise ValueError("bundle does not correspond to the dispatched task")
    # The FRAMEWORK owns task identity; a runner cannot lose or forge it.
    # Without this, every multi-task campaign collided on an empty task_id.
    object.__setattr__(bundle, "task_id", task.task_id)
    return bundle
