"""Independent capability verdicts (directive 9).

Engineering Complete must NOT cover up unverified scientific capability.
Each of the 11 claims gets PASS / FAIL / INCONCLUSIVE / BLOCKED independently,
and a verdict requires real evidence references -- not LLM self-report.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

Verdict = Literal["PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"]


class ContractViolationError(RuntimeError):
    """Raised when an evaluation runs against a changed frozen contract."""


def assert_frozen_contract(contract: Any, expected_sha: str) -> None:
    """Re-verify the scoreboard identity at EVERY evaluation entry point.

    The contract is immutable by construction, but the caller must also prove
    it is the same contract the commission froze -- otherwise a different
    contract object could be swapped in.
    """
    actual = getattr(contract, "sha256", None)
    if actual is None:
        actual = hashlib.sha256(json.dumps(
            contract.model_dump() if hasattr(contract, "model_dump") else contract,
            sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    if str(actual) != str(expected_sha):
        raise ContractViolationError(
            f"evaluation contract changed: expected {expected_sha}, got {actual}")

CAPABILITY_CLAIMS: tuple[str, ...] = (
    "ENGINEERING_COMPLETE",
    "RESEARCH_WORKFLOW_OPERATIONAL",
    "SCIENTIFIC_JUDGMENT_VALIDATED",
    "RESEARCH_MEMORY_VALIDATED",
    "ADVERSARIAL_ANALYSIS_VALIDATED",
    "NEW_QUESTION_DISCOVERY_VALIDATED",
    "NEW_THEORY_DISCOVERY_VALIDATED",
    "RECURSIVE_HARNESS_IMPROVEMENT_VALIDATED",
    "CROSS_TASK_GENERALIZATION_VALIDATED",
    "CROSS_DOMAIN_TRANSFER_VALIDATED",
    "EXTERNAL_VALIDATION",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CapabilityVerdict:
    claim: str
    verdict: Verdict
    evidence_refs: tuple[str, ...] = ()
    reason: str = ""
    independent_review: bool = False
    evaluated_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim, "verdict": self.verdict,
            "evidence_refs": list(self.evidence_refs), "reason": self.reason,
            "independent_review": self.independent_review,
            "evaluated_at": self.evaluated_at,
        }


def evaluate_capability(
    claim: str,
    *,
    verdict: Verdict,
    evidence_refs: tuple[str, ...] = (),
    reason: str = "",
    independent_review: bool = False,
) -> CapabilityVerdict:
    if claim not in CAPABILITY_CLAIMS:
        raise ValueError(f"unknown capability claim {claim!r}")
    # A PASS on any scientific capability requires BOTH real evidence and
    # independent review. Engineering claims may pass with test evidence only.
    scientific = claim not in ("ENGINEERING_COMPLETE", "RESEARCH_WORKFLOW_OPERATIONAL")
    if verdict == "PASS" and scientific:
        if not evidence_refs or not independent_review:
            raise ValueError(
                f"{claim}: PASS requires evidence_refs AND independent review")
    return CapabilityVerdict(
        claim=claim, verdict=verdict, evidence_refs=evidence_refs,
        reason=reason, independent_review=independent_review)


def build_capability_report(
    verdicts: list[CapabilityVerdict], *, output_dir: str | Path,
) -> dict[str, Any]:
    """All 11 claims must appear; missing = INCONCLUSIVE, never silently PASS."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_claim = {v.claim: v for v in verdicts}
    rows = []
    for claim in CAPABILITY_CLAIMS:
        v = by_claim.get(claim)
        if v is None:
            v = CapabilityVerdict(
                claim=claim, verdict="INCONCLUSIVE",
                reason="not evaluated; absence is not a pass")
        rows.append(v.to_dict())

    report = {
        "version": "arr_capability_report_v2",
        "evaluated_at": _now(),
        "claims": rows,
        "summary": {
            v["claim"]: v["verdict"] for v in rows
        },
        "rule": (
            "Engineering PASS never covers unverified science. Scientific PASS "
            "requires real evidence references and independent review."
        ),
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    report["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    (out / "capability_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")
    return report
