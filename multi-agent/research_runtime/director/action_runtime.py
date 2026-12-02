"""Runtime action executor: execute the LLM's chosen action, or refuse it.

Directive §3: NO no-op success. Every one of the 16 actions has a real handler
(see action_handlers.py). If a handler cannot genuinely execute it raises
ActionUnavailableError -> ACTION_UNAVAILABLE; failures are FAILED; policy
violations are REJECTED. EXECUTED is reserved for a persisted real artifact.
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
from .action_handlers import (
    DEFAULT_HANDLERS,
    ActionUnavailableError,
    HandlerContext,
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
            "decision_id": self.decision_id, "action": self.action.value,
            "status": self.status, "reason": self.reason,
            "artifact_ref": self.artifact_ref, "payload": self.payload,
        }


def _sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ActionRuntime:
    """Validates then executes a ResearchDecision against REAL handlers."""

    def __init__(
        self,
        *,
        capabilities: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        director: ResearchDirector,
        evidence_dir: str | Path,
        remaining_budget: Callable[[], dict[str, float | int]],
        frozen_contract_sha: str,
        resolved_evidence_count: Callable[[], int],
        handler_context: HandlerContext | None = None,
        overrides: dict[ResearchAction,
                        Callable[[HandlerContext, dict[str, Any]], dict[str, Any]]] | None = None,
    ):
        self.capabilities = dict(capabilities)
        self.director = director
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._remaining = remaining_budget
        self._contract_sha = frozen_contract_sha
        self._evidence_count = resolved_evidence_count
        self.ctx = handler_context or HandlerContext(
            artifacts_dir=self.evidence_dir / "artifacts",
            capabilities=self.capabilities,
        )
        self.handlers: dict[ResearchAction,
                            Callable[[HandlerContext, dict[str, Any]], dict[str, Any]]] = \
            dict(DEFAULT_HANDLERS)
        if overrides:
            self.handlers.update(overrides)

        # Fail fast at construction: every action must have a CALLABLE handler.
        # A None/placeholder value is forbidden -- that was the no-op loophole.
        missing = [
            a.value for a in ResearchAction
            if not callable(self.handlers.get(a))
        ]
        if missing:
            raise RuntimeError(
                f"no real handler for actions: {missing}; no-op success is forbidden")

    def execute(self, decision: ResearchDecision) -> ActionResult:
        # 0. A decision already marked REJECTED by the parser (invalid JSON /
        # protocol failure) must NEVER be executed. Previously the fallback
        # STOP_RESEARCH satisfied all gates and was silently promoted to
        # EXECUTED, terminating research on garbage LLM output.
        if decision.execution_status == "REJECTED":
            reason = (decision.runtime_rejection_reason
                      or "decision was rejected before execution")
            self.director.record_execution(
                decision.decision_id, status="REJECTED", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "REJECTED", reason=reason)

        # 1. Protocol/policy gate.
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
                contract_sha_claim=decision.proposed_changes.get(
                    "contract_sha_claim"),
            )
        except Exception as exc:
            decision.execution_status = "REJECTED"
            decision.runtime_rejection_reason = str(exc)
            self.director.record_execution(
                decision.decision_id, status="REJECTED", reason=str(exc))
            return ActionResult(decision.decision_id, decision.selected_action,
                                "REJECTED", reason=str(exc))

        # 2. Real handler execution -- no generic payload, no None fallback.
        # P0-8: idempotency check MUST precede the handler. Otherwise a
        # resumed run re-executes the engine before discovering the id exists.
        if (self.evidence_dir / f"{decision.decision_id}.json").exists():
            decision.execution_status = "FAILED"
            reason = (f"decision {decision.decision_id!r} already executed; "
                      "refusing to repeat external side effects")
            self.director.record_execution(
                decision.decision_id, status="FAILED", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "FAILED", reason=reason)

        handler = self.handlers[decision.selected_action]
        decision_payload = decision.model_dump(mode="json")
        try:
            payload = handler(self.ctx, decision_payload)
        except ActionUnavailableError as exc:
            decision.execution_status = "ACTION_UNAVAILABLE"
            reason = str(exc)
            self.director.record_execution(
                decision.decision_id, status="ACTION_UNAVAILABLE", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "ACTION_UNAVAILABLE", reason=reason)
        except Exception as exc:
            decision.execution_status = "FAILED"
            reason = f"{type(exc).__name__}: {exc}"
            self.director.record_execution(
                decision.decision_id, status="FAILED", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "FAILED", reason=reason)

        # EXECUTED requires BOTH a persisted artifact AND substantive output.
        # A bare artifact path (e.g. an empty StopDecision) must not be
        # counted as a scientific result.
        artifact_ref = str(payload.get("artifact_path", "") or "")
        if not artifact_ref or not Path(artifact_ref).exists():
            decision.execution_status = "FAILED"
            reason = "handler returned EXECUTED without a persisted artifact"
            self.director.record_execution(
                decision.decision_id, status="FAILED", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "FAILED", reason=reason)
        writes = ACTION_REQUIREMENTS[decision.selected_action]["writes"]
        required_any = {
            "research_question": ("report", "question"),
            "hypothesis": ("hypotheses", "hypothesis"),
            "theory": ("theories", "theory", "theory_version"),
            "counterexample": ("counterexample",),
            "confounder_analysis": ("confounders",),
            "analysis": ("analysis", "summary"),
            "experiment_plan": ("experiment_spec",),
            "citation": ("citation", "citations"),
            "theory_revision": ("theory_version",),
            "transfer_hypothesis": ("transfer", "metrics"),
            "harness_candidate": ("candidate_sha256",),
        }.get(writes, ())
        # Experiment results are the highest no-op risk: BOTH real metrics
        # and a run_id are mandatory. Other scientific writes require at
        # least one substantive field; decision records are exempt.
        substantive_ok = True
        if writes == "experiment_result":
            substantive_ok = all(
                payload.get(k) not in (None, "", {}, ())
                for k in ("metrics", "run_id"))
        elif required_any:
            substantive_ok = any(
                payload.get(k) not in (None, "", {}, ()) for k in required_any)
        if not substantive_ok:
            decision.execution_status = "FAILED"
            reason = (
                f"handler wrote {writes!r} artifact without substantive "
                "output -- no-op EXECUTED")
            self.director.record_execution(
                decision.decision_id, status="FAILED", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "FAILED", reason=reason)

        # 3. Record raw evidence with provenance. LLM prose never becomes data.
        record = {
            "decision_id": decision.decision_id,
            "action": decision.selected_action.value,
            "status": "EXECUTED",
            "writes": ACTION_REQUIREMENTS[decision.selected_action]["writes"],
            "reasoning_audit_only": decision.reasoning[:1000],
            "evidence_refs": list(decision.evidence_references),
            "memory_refs": list(decision.memory_references),
            "result": payload,
            "artifact_ref": artifact_ref,
        }
        # Seal BEFORE writing: the hash must be inside the file on disk.
        # Previously the file was written first and the hash added only to the
        # in-memory dict, so readers could never verify integrity.
        from ..evidence_hash import seal_with_hash, canonical_bytes
        sealed = seal_with_hash(record)
        artifact = self.evidence_dir / f"{decision.decision_id}.json"
        if artifact.exists():
            # Append-only: never overwrite a previously sealed evidence file.
            decision.execution_status = "FAILED"
            reason = f"evidence id {decision.decision_id!r} already exists"
            self.director.record_execution(
                decision.decision_id, status="FAILED", reason=reason)
            return ActionResult(decision.decision_id, decision.selected_action,
                                "FAILED", reason=reason)
        artifact.write_bytes(canonical_bytes(sealed))
        record = sealed
        decision.execution_status = "EXECUTED"
        self.director.record_execution(
            decision.decision_id, status="EXECUTED", result_ref=artifact.name)
        return ActionResult(decision.decision_id, decision.selected_action,
                            "EXECUTED", artifact_ref=str(artifact),
                            payload=record)
