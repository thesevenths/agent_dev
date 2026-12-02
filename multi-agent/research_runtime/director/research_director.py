"""Research Director: LLM chooses the next action, Runtime executes it.

The key invariant from the implementation directive:
    "Runtime 不应根据当前状态强制 LLM 进入固定的下一阶段。"

So `decide()` never encodes a state machine. It builds a prompt from the
current objective/state/memory/evidence/capabilities/budget and asks the LLM
for a ResearchDecision JSON. The returned decision is parsed strictly; invalid
output is recorded verbatim and converted to a REJECTED decision, never
silently repaired into a "safe" default action.

`reasoning` is stored for audit but is NOT treated as scientific evidence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..protocols.research_decision import (
    ACTIONS,
    ResearchAction,
    ResearchDecision,
)


def _parse_json(text: str) -> dict[str, Any] | None:
    t = (text or "").strip()
    if t.startswith("```"):
        t = "\n".join(line for line in t.splitlines()
                      if not line.strip().startswith("```")).strip()
    if t.lower().startswith("json\n"):
        t = t[5:].strip()
    try:
        d = json.loads(t)
        return d if isinstance(d, dict) else None
    except (ValueError, TypeError):
        return None


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass
class DecisionContext:
    """Everything the LLM sees at decision time."""
    objective_id: str
    original_prompt: str
    current_question: str = ""
    hypotheses: tuple[str, ...] = ()
    theories: tuple[str, ...] = ()
    completed_experiments: tuple[dict[str, Any], ...] = ()
    counterexamples: tuple[str, ...] = ()
    confounders: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()
    memory_excerpts: tuple[str, ...] = ()
    evidence_excerpts: tuple[str, ...] = ()
    available_capabilities: tuple[str, ...] = ()
    remaining_budget: dict[str, float | int] = field(default_factory=dict)
    harness_version: str = ""
    decision_history: tuple[str, ...] = ()
    frozen_contract_sha: str = ""
    # Structured Scientific Analysis results from prior turns (directive §3.3).
    # NOT prose strings -- the Director must see real analysis artifacts.
    analysis_results: tuple[dict[str, Any], ...] = ()
    theory_changes: tuple[str, ...] = ()
    knowledge_conflicts: tuple[dict[str, Any], ...] = ()
    evidence_gaps: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "original_prompt": self.original_prompt,
            "current_question": self.current_question,
            "hypotheses": list(self.hypotheses),
            "theories": list(self.theories),
            "completed_experiments": list(self.completed_experiments),
            "counterexamples": list(self.counterexamples),
            "confounders": list(self.confounders),
            "failures": list(self.failures),
            "memory_excerpts": list(self.memory_excerpts),
            "evidence_excerpts": list(self.evidence_excerpts),
            "available_capabilities": list(self.available_capabilities),
            "remaining_budget": dict(self.remaining_budget),
            "harness_version": self.harness_version,
            "recent_decisions": list(self.decision_history[-8:]),
            "frozen_evaluation_contract_sha": self.frozen_contract_sha,
            "scientific_analysis": [dict(x) for x in self.analysis_results],
            "theory_changes": list(self.theory_changes),
            "knowledge_conflicts": [dict(x) for x in self.knowledge_conflicts],
            "evidence_gaps": list(self.evidence_gaps),
        }


@dataclass
class DirectorOutcome:
    decision: ResearchDecision
    prompt_sha256: str
    raw_response: str
    parse_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.model_dump(mode="json"),
            "prompt_sha256": self.prompt_sha256,
            "raw_response": self.raw_response[:2000],
            "parse_ok": self.parse_ok,
        }


def parse_decision(raw: str, *, decision_id: str,
                   rejected_reason: str = "") -> DirectorOutcome:
    """Strict parse. Never invents an action for malformed LLM output."""
    payload = _parse_json(raw)
    if payload is None:
        fallback = ResearchDecision(
            decision_id=decision_id,
            selected_action=ResearchAction.STOP_RESEARCH,
            reasoning="LLM output was not valid JSON; runtime refuses to act",
            execution_status="REJECTED",
            runtime_rejection_reason="invalid_json",
        )
        return DirectorOutcome(fallback, _sha(raw or ""), raw or "", False)

    try:
        decision = ResearchDecision(
            decision_id=decision_id,
            selected_action=payload.get("selected_action", ""),
            target_question=str(payload.get("target_question", "")),
            hypothesis_id=str(payload.get("hypothesis_id", "")),
            reasoning=str(payload.get("reasoning", "")),
            expected_observation=str(payload.get("expected_observation", "")),
            falsification_condition=str(payload.get("falsification_condition", "")),
            required_tools=tuple(payload.get("required_tools", ()) or ()),
            input_artifacts=tuple(payload.get("input_artifacts", ()) or ()),
            proposed_changes=dict(payload.get("proposed_changes", {}) or {}),
            expected_cost=dict(payload.get("expected_cost", {}) or {}),
            expected_information_gain=float(
                payload.get("expected_information_gain", 0.0)),
            stop_conditions=tuple(payload.get("stop_conditions", ()) or ()),
            memory_references=tuple(payload.get("memory_references", ()) or ()),
            evidence_references=tuple(payload.get("evidence_references", ()) or ()),
        )
    except Exception as exc:  # pydantic ValidationError or bad types
        fallback = ResearchDecision(
            decision_id=decision_id,
            selected_action=ResearchAction.STOP_RESEARCH,
            reasoning="LLM decision failed protocol validation",
            execution_status="REJECTED",
            runtime_rejection_reason=f"protocol_validation:{type(exc).__name__}",
        )
        return DirectorOutcome(fallback, _sha(raw), raw, False)

    return DirectorOutcome(decision, _sha(raw), raw, True)


class MockGenerate:
    """Deterministic scripted generator for protocol/state-machine tests.

    Usage: MockGenerate(['{"selected_action":"FORM_HYPOTHESIS",...}', ...])
    It records every prompt so tests can assert the LLM really saw the
    retrieved memory/evidence and that no fixed stage was injected.
    """
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise RuntimeError("MockGenerate exhausted: no scripted response")
        return self.responses.pop(0)


class ResearchDirector:
    """LLM-backed decision maker. Holds no scientific verdict authority."""

    def __init__(self, generate: Callable[[str], str], *, ledger_dir: str | Path):
        self._generate = generate
        self.ledger_dir = Path(ledger_dir)
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = self.ledger_dir / "action_ledger.jsonl"
        self.n_calls = 0

    def decide(self, context: DecisionContext, *, decision_id: str) -> DirectorOutcome:
        self.n_calls += 1
        payload = context.to_payload()
        prompt = json.dumps({
            "role": "research_director",
            "task": (
                "Choose the single NEXT research action. Actions are capabilities, "
                "not a fixed pipeline. You may repeat an action, skip stages, "
                "abandon a hypothesis after a counterexample, redefine the "
                "question, or stop. You may NOT change the frozen evaluation "
                "contract or its hidden tests."
            ),
            "state": payload,
            "available_actions": list(ACTIONS),
            "output_format": {
                "selected_action": "one of available_actions",
                "target_question": "str",
                "hypothesis_id": "str",
                "reasoning": "str (audit only, not evidence)",
                "expected_observation": "str",
                "falsification_condition": "str",
                "required_tools": ["str"],
                "input_artifacts": ["str"],
                "proposed_changes": {},
                "expected_cost": {"actions": 1},
                "expected_information_gain": 0.0,
                "stop_conditions": ["str"],
                "memory_references": ["evidence/memory ids you actually used"],
                "evidence_references": ["evidence ids you actually used"],
            },
            "rules": [
                "quote retrieved evidence ids you rely on; do not invent ids",
                "do not propose changes to thresholds or hidden tests",
                "an unavailable capability will be refused by the runtime",
            ],
        }, ensure_ascii=False, sort_keys=True)

        raw = self._generate(prompt)
        outcome = parse_decision(raw, decision_id=decision_id)
        self._append_ledger({
            "event": "decision",
            "decision_id": decision_id,
            "prompt_sha256": outcome.prompt_sha256,
            "parse_ok": outcome.parse_ok,
            "selected_action": outcome.decision.selected_action.value,
            "execution_status": outcome.decision.execution_status,
            "reasoning": outcome.decision.reasoning[:1000],
        })
        return outcome

    def record_execution(self, decision_id: str, *, status: str,
                         reason: str = "", result_ref: str = "") -> None:
        self._append_ledger({
            "event": "execution",
            "decision_id": decision_id,
            "status": status,
            "reason": reason[:500],
            "result_ref": result_ref,
        })

    def _append_ledger(self, record: dict[str, Any]) -> None:
        with self.ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
