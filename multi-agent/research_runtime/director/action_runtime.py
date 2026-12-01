"""Runtime action executor: execute the LLM's chosen action, or refuse it.

Capabilities are injected as callables so this module stays engine-agnostic.
A missing capability returns ACTION_UNAVAILABLE -- it is NEVER silently replaced
by a different action or reported as a successful experiment.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..protocols.research_decision import (
    ACTION_REQUIREMENTS,
    ResearchAction,
    ResearchDecision,
    validate_decision,
)
from .research_director import ResearchDirector


@dataclass
class ActionResult:
    decision_id: str
    action: ResearchAction
    status: str  # EXECUTED | ACTION_UNAVAILABLE | REJECTED | FAILED
    reason: str = ""
    artifact_ref: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "action": self.action.value,
            "status": self.status,
            "reason": self.reason,
            "artifact_ref": self.artifact_ref,
            "payload": self.payload,
        }


def _sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ActionRuntime:
    """Validates then executes a ResearchDecision against injected capabilities."""

    def __init__(
        self,
        *,
        capabilities: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        director: ResearchDirector,
        evidence_dir: str | Path,
        remaining_budget: Callable[[], dict[str, float | int]],
        frozen_contract_sha: str,
        resolved_evidence_count: Callable[[], int],
    ):
        self.capabilities = dict(capabilities)
        self.director = director
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._remaining = remaining_budget
        self._contract_sha = frozen_contract_sha
        self._evidence_count = resolved_evidence_count

    # action -> capability key; actions with no injected handler are local no-ops
    # that still write a provenance record (they change research state, not data).
    _HANDLER_KEY: dict[ResearchAction, str | None] = {
        ResearchAction.DISCOVER_QUESTION: None,
        ResearchAction.REVIEW_LITERATURE: "literature",
        ResearchAction.FORM_HYPOTHESIS: None,
        ResearchAction.FORM_COMPETING_THEORIES: None,
        ResearchAction.DESIGN_EXPERIMENT: "experiment_design",
        ResearchAction.RUN_EXPERIMENT: "engine",
        ResearchAction.ANALYZE_RESULTS: None,
        ResearchAction.SEARCH_COUNTEREXAMPLE: "llm",
        ResearchAction.ANALYZE_CONFOUNDERS: None,
        ResearchAction.REVISE_THEORY: None,
        ResearchAction.DISCOVER_NEW_THEORY: None,
        ResearchAction.VERIFY_FINDING: "engine",
        ResearchAction.TRANSFER_TO_NEW_DOMAIN: None,
        ResearchAction.IMPROVE_RESEARCH_METHOD: "harness",
        ResearchAction.REVISE_OBJECTIVE: None,
        ResearchAction.STOP_RESEARCH: None,
    }

    def execute(self, decision: ResearchDecision) -> ActionResult:
        # 1. Protocol/policy gate. Rejection is recorded, never disguised.
        # Capability existence is a *protocol-level* fact (the action kind is
        # known); whether a handler is actually injected is a *runtime* fact,
        # checked below and reported as ACTION_UNAVAILABLE. Keeping them
        # separate prevents a missing handler from being mislabelled REJECTED.
        protocol_capabilities = frozenset(
            spec.get("requires_capability", "") for spec in ACTION_REQUIREMENTS.values()
            if spec.get("requires_capability")
        )
        try:
            validate_decision(
                decision,
                remaining_budget=self._remaining(),
                available_capabilities=protocol_capabilities,
                resolved_evidence_count=self._evidence_count(),
                frozen_contract_sha=self._contract_sha,
            )
        except Exception as exc:
            decision.execution_status = "REJECTED"
            decision.runtime_rejection_reason = str(exc)
            self.director.record_execution(
                decision.decision_id, status="REJECTED", reason=str(exc))
            return ActionResult(
                decision.decision_id, decision.selected_action,
                "REJECTED", reason=str(exc))

        spec = ACTION_REQUIREMENTS[decision.selected_action]
        handler_key = self._HANDLER_KEY[decision.selected_action]

        # 2. Capability check: missing capability is explicit, not a fallback.
        payload: dict[str, Any] = {}
        if handler_key is not None:
            handler = self.capabilities.get(handler_key)
            if handler is None:
                decision.execution_status = "ACTION_UNAVAILABLE"
                reason = f"capability {handler_key!r} not registered"
                self.director.record_execution(
                    decision.decision_id, status="ACTION_UNAVAILABLE", reason=reason)
                return ActionResult(
                    decision.decision_id, decision.selected_action,
                    "ACTION_UNAVAILABLE", reason=reason)

            try:
                payload = handler(decision.model_dump(mode="json"))
            except Exception as exc:
                decision.execution_status = "FAILED"
                reason = f"{type(exc).__name__}: {exc}"
                self.director.record_execution(
                    decision.decision_id, status="FAILED", reason=reason)
                return ActionResult(
                    decision.decision_id, decision.selected_action,
                    "FAILED", reason=reason)
        else:
            # LLM reasoning is audit metadata only -- it must NEVER appear in
            # the result payload that downstream research treats as data.
            payload = {
                "writes": spec["writes"],
                "selected_action": decision.selected_action.value,
                "target_question": decision.target_question,
                "falsification_condition": decision.falsification_condition,
            }

        # 3. Record raw evidence with provenance. LLM prose never becomes data.
        record = {
            "decision_id": decision.decision_id,
            "action": decision.selected_action.value,
            "status": "EXECUTED",
            "writes": spec["writes"],
            "reasoning_audit_only": decision.reasoning[:1000],
            "evidence_refs": list(decision.evidence_references),
            "memory_refs": list(decision.memory_references),
            "result": payload,
        }
        raw = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        artifact = self.evidence_dir / f"{decision.decision_id}.json"
        artifact.write_text(raw, encoding="utf-8")
        record["evidence_sha256"] = _sha(raw)
        decision.execution_status = "EXECUTED"
        self.director.record_execution(
            decision.decision_id, status="EXECUTED",
            result_ref=str(artifact.name))
        return ActionResult(
            decision.decision_id, decision.selected_action, "EXECUTED",
            artifact_ref=str(artifact), payload=record)
