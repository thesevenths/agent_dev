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
    verification: dict[str, Any] = field(default_factory=dict)
    evaluated_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim, "verdict": self.verdict,
            "evidence_refs": list(self.evidence_refs), "reason": self.reason,
            "independent_review": self.independent_review,
            "verification": dict(self.verification),
            "evaluated_at": self.evaluated_at,
        }


def evaluate_capability(
    claim: str,
    *,
    verdict: Verdict,
    evidence_refs: tuple[str, ...] = (),
    reason: str = "",
    independent_review: bool = False,
    evidence_verifier: Any | None = None,
    review_verifier: Any | None = None,
) -> CapabilityVerdict:
    """Evaluate a capability claim with REAL verification.

    §5.5: `independent_review=True` and non-empty evidence_refs are only
    CLAIMS, never credentials. A scientific PASS requires:
      - every evidence ref verified by an injected `evidence_verifier`
        (exists, belongs to this capability, not PROPOSED, has raw data,
        metrics recomputable);
      - an injected `review_verifier` that validates an INDEPENDENT review
        artifact (identity, version, code hash, independent run) -- not a
        boolean.
    Without verifiers, scientific PASS is DOWNGRADED to INCONCLUSIVE
    (never a fabricated PASS, never an exception-based bypass).
    """
    if claim not in CAPABILITY_CLAIMS:
        raise ValueError(f"unknown capability claim {claim!r}")
    scientific = claim not in ("ENGINEERING_COMPLETE", "RESEARCH_WORKFLOW_OPERATIONAL")
    verification: dict[str, Any] = {}
    if verdict == "PASS" and scientific:
        if evidence_verifier is None or review_verifier is None:
            return CapabilityVerdict(
                claim=claim, verdict="INCONCLUSIVE", evidence_refs=evidence_refs,
                reason=("scientific PASS requires evidence_verifier + "
                        "review_verifier; booleans are not evidence"),
                independent_review=independent_review,
                verification={"downgraded": True})
        failures: list[str] = []
        checked: list[dict[str, Any]] = []
        for ref in evidence_refs:
            try:
                ok, detail = evidence_verifier(ref, claim)
            except Exception as exc:
                ok, detail = False, f"verifier error: {exc}"
            if not ok:
                failures.append(f"{ref}: {detail}")
            checked.append({"ref": ref, "ok": bool(ok), "detail": str(detail)})
        try:
            rev_ok, rev_detail = review_verifier(claim, evidence_refs)
        except Exception as exc:
            rev_ok, rev_detail = False, f"review verifier error: {exc}"
        verification = {
            "evidence": checked,
            "review": {"ok": bool(rev_ok), "detail": str(rev_detail)},
        }
        if not evidence_refs:
            failures.append("no evidence refs")
        if not rev_ok:
            failures.append(f"independent review: {rev_detail}")
        if failures:
            return CapabilityVerdict(
                claim=claim, verdict="INCONCLUSIVE", evidence_refs=evidence_refs,
                reason="; ".join(failures), independent_review=independent_review,
                verification=verification)
    return CapabilityVerdict(
        claim=claim, verdict=verdict, evidence_refs=evidence_refs,
        reason=reason, independent_review=independent_review,
        verification=verification)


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
