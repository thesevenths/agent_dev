"""Unified Research Memory with full evidence provenance.

Directive 5:
  - never mark VERIFIED from LLM self-report or confidence weighting
  - store positive AND negative evidence
  - any finding must be traceable to experiment/data/code/evaluation
  - knowledge conflicts must be detected, not silently overwritten

Append-only JSONL; no ORM, no vector DB (consistent with M4 audit conclusion).
"""
from __future__ import annotations

import hashlib
import os
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

KNOWLEDGE_STATES: tuple[str, ...] = (
    "PROPOSED", "UNDER_TEST", "SUPPORTED", "REPLICATED",
    "REFUTED", "WEAKENED", "INCONCLUSIVE", "SUPERSEDED",
)

EVIDENCE_ENTITY_KINDS: tuple[str, ...] = (
    "ResearchQuestion", "Hypothesis", "Theory", "Experiment",
    "ExperimentResult", "Evidence", "ScientificFinding", "ResearchMethod",
    "FailureExperience", "Domain", "Citation", "MemoryRevision",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class EvidenceProvenance(BaseModel):
    """Every Finding must carry these or it cannot be promoted past SUPPORTED."""
    evidence_id: str
    hypothesis_id: str = ""
    experiment_id: str = ""
    raw_data_hash: str = ""
    code_commit: str = ""
    dataset_version: str = ""
    configuration_hash: str = ""
    random_seeds: tuple[int, ...] = ()
    engine_version: str = ""
    evaluation_version: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    uncertainty: dict[str, float] = Field(default_factory=dict)
    replication_status: Literal[
        "NOT_REPLICATED", "REPLICATED", "FAILED_REPLICATION"
    ] = "NOT_REPLICATED"
    counterexamples: tuple[str, ...] = ()
    applicability_conditions: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        """A provenance chain is complete only with raw data + config + eval."""
        return bool(self.raw_data_hash and self.configuration_hash
                    and self.evaluation_version and self.experiment_id)

    @property
    def sha256(self) -> str:
        return _sha(self.model_dump())


class KnowledgeItem(BaseModel):
    item_id: str
    entity_kind: str
    claim: str
    domain: str = "generic"
    state: str = "PROPOSED"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    provenance: EvidenceProvenance | None = None
    applicability: tuple[str, ...] = ()
    counterevidence: tuple[str, ...] = ()
    version: int = 1
    parent_id: str = ""
    origin: str = "LLM"  # LLM | EXPERIMENT | HUMAN | EVALUATOR
    created_at: str = Field(default_factory=_now)
    note: str = ""
    # Structured claim for conflict detection (not free-text negation).
    claim_structure: dict[str, Any] = Field(default_factory=dict)
    # e.g. {"variable": "mse", "direction": "decrease", "population": "pendulum"}
    # Set ONLY by EvidenceValidator after artifact verification. An origin
    # string ("EXPERIMENT"/"LLM") is never a promotion credential.
    validator_evidence_sha: str = ""
    # P0-B: bound receipt (serialized ValidationReceipt). A bare string is
    # NOT a credential; SUPPORTED/REPLICATED require a well-formed bound receipt.
    validation_receipt: dict[str, Any] = Field(default_factory=dict)
    # P0-B2: append-only integrity chain.
    row_sha256: str = ""
    prev_row_sha256: str = ""

    @field_validator("entity_kind")
    @classmethod
    def _valid_kind(cls, v: str) -> str:
        if v not in EVIDENCE_ENTITY_KINDS:
            raise ValueError(f"unknown entity kind {v!r}")
        return v

    @field_validator("state")
    @classmethod
    def _valid_state(cls, v: str) -> str:
        if v not in KNOWLEDGE_STATES:
            raise ValueError(f"unknown knowledge state {v!r}")
        return v


class ResearchMemoryStore:
    """Append-only memory. Every state transition is a new record."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A.5: stable store identity derived from its canonical path. The
        # receipt binds it; a receipt from another store cannot be replayed.
        self.store_id = _sha({"store_path": str(self.path.resolve())})[:32]
        self._items: list[KnowledgeItem] = []
        self._receipt_nonces: set[str] = set()
        self.integrity_ok = True
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = KnowledgeItem(**json.loads(line))
                    self._items.append(item)
                    # Restore used receipt nonces so replay is blocked across
                    # process restarts, not only within one in-memory store.
                    nonce = (item.validation_receipt or {}).get("nonce")
                    if nonce:
                        self._receipt_nonces.add(str(nonce))
            # P0-B2: a broken/tampered chain is NOT silently trusted.
            self.integrity_ok = self.verify_integrity()
            if not self.integrity_ok:
                raise ValueError(
                    f"research memory integrity chain broken at {self.path}; "
                    "refusing to load tampered history")

    def add(self, item: KnowledgeItem) -> KnowledgeItem:
        # P0-1: ordinary add() may NEVER commit a promoted state. Only the
        # dedicated commit_promoted() path (which validates an HMAC receipt
        # against a real manifest) may do so.
        if item.state in ("SUPPORTED", "REPLICATED"):
            raise ValueError(
                f"{item.state} cannot be written via add(); use "
                "EvidenceMemory.promote() with a signed receipt")
        return self._append(item)

    def commit_promoted(
        self, item: KnowledgeItem, *, signer: Any,
        manifest_resolver: Any | None = None,
    ) -> KnowledgeItem:
        """A: THE ONLY promoted-state path.

        A.1/A.2: the receipt is taken ONLY from `item.validation_receipt` --
        no detached argument can be substituted for the committed payload.
        """
        from .evidence_memory import ValidationReceipt
        from .receipt_signer import _canonical_digest, StoreLock
        if item.state not in ("SUPPORTED", "REPLICATED"):
            return self._append(item)
        embedded = item.validation_receipt
        if not embedded:
            raise ValueError("promoted item has no embedded receipt")
        vr = (ValidationReceipt(**embedded) if isinstance(embedded, dict)
              else embedded)
        if vr.target_state != item.state or vr.item_id != item.item_id:
            raise ValueError("receipt does not bind this item/state")
        if vr.fact_sha256 != item.validator_evidence_sha:
            raise ValueError("receipt.fact_sha256 mismatch")
        if not vr.is_signed_by(signer):
            raise ValueError("receipt HMAC signature invalid")
        # A.3/A.4: bind the COMPLETE promoted item content.
        if _canonical_digest(ValidationReceipt.item_payload(item)) != \
                vr.promoted_item_sha256:
            raise ValueError("promoted_item_sha256 mismatch: item was changed")
        # A.5: cross-store replay blocked.
        if vr.store_id != self.store_id:
            raise ValueError("receipt belongs to a different memory store")
        if vr.nonce in self._receipt_nonces:
            raise ValueError("receipt nonce replayed")
        if manifest_resolver is None:
            raise ValueError("no manifest_resolver; receipt cannot be verified")
        manifest = manifest_resolver(vr.manifest_sha256)
        if manifest is None:
            raise ValueError("receipt manifest cannot be resolved")
        if _canonical_digest(manifest) != vr.manifest_sha256:
            raise ValueError("manifest content does not match receipt")
        # A.6/A.7/A.8: serialize; append durably FIRST, then update memory and
        # register the nonce. A failed write consumes neither nonce nor state.
        with StoreLock(self.path):
            # A.6/A.8: check nonce against DURABLE state, not just this
            # instance's memory -- another process may have used it.
            if vr.nonce in self._receipt_nonces or \
                    self._nonce_on_disk(vr.nonce):
                raise ValueError("receipt nonce replayed")
            written = self._append_locked(item)
            self._receipt_nonces.add(vr.nonce)
        return written

    def _nonce_on_disk(self, nonce: str) -> bool:
        if not nonce or not self.path.exists():
            return False
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                if (json.loads(line).get("validation_receipt") or {}).get(
                        "nonce") == nonce:
                    return True
            except (ValueError, TypeError):
                continue
        return False

    def _append(self, item: KnowledgeItem) -> KnowledgeItem:
        from .receipt_signer import StoreLock
        with StoreLock(self.path):
            return self._append_locked(item)

    def _append_locked(self, item: KnowledgeItem) -> KnowledgeItem:
        # Caller holds StoreLock. A.8: derive prev from the DURABLE last row
        # on disk, never from a possibly stale per-instance in-memory list.
        # Multiple process/thread writers then extend the SAME chain.
        # P1-7: re-verify the FULL durable chain INSIDE the lock before
        # extending it; a corrupt chain must never be appended to.
        disk_items = self._disk_items()
        if not self._chain_valid(disk_items):
            raise ValueError("memory chain corrupt; refusing append")
        prev = disk_items[-1].row_sha256 if disk_items else ""
        item = item.model_copy(update={"prev_row_sha256": prev})
        payload = item.model_dump(mode="json")
        payload.pop("row_sha256", None)
        item = item.model_copy(update={"row_sha256": _sha(payload)})
        line = (json.dumps(item.model_dump(mode="json"), ensure_ascii=False,
                           sort_keys=True) + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)  # durable append before in-memory mutation
        finally:
            os.close(fd)
        self._items.append(item)
        return item

    def _disk_items(self) -> list[KnowledgeItem]:
        """Read ALL rows fresh from disk (P1-7: no stale in-memory view)."""
        items: list[KnowledgeItem] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(KnowledgeItem(**json.loads(line)))
        return items

    def refresh_from_disk(self) -> None:
        """P1-7: reload durable state so another process's writes are visible."""
        items = self._disk_items()
        # Verify before adopting; never silently accept a broken chain.
        if not self._chain_valid(items):
            raise ValueError(
                f"research memory integrity chain broken at {self.path}; "
                "refusing refresh")
        self._items = items
        nonces: set[str] = set()
        for item in items:
            nonce = (item.validation_receipt or {}).get("nonce")
            if nonce:
                nonces.add(str(nonce))
        self._receipt_nonces = nonces
        self.integrity_ok = True

    @staticmethod
    def _chain_valid(items: list[KnowledgeItem]) -> bool:
        prev = ""
        for item in items:
            if item.prev_row_sha256 != prev:
                return False
            payload = item.model_dump(mode="json")
            row_sha = payload.pop("row_sha256", "")
            if row_sha != _sha(payload):
                return False
            prev = row_sha
        return True

    def verify_integrity(self) -> bool:
        """P1-7: verify the DURABLE full chain (disk), not instance memory."""
        return self._chain_valid(self._disk_items())

    def latest(self, item_id: str) -> KnowledgeItem | None:
        # P1-7: see writes from other processes.
        try:
            self.refresh_from_disk()
        except ValueError:
            pass  # corrupt chain: caller sees prior state; verify_integrity fails
        for item in reversed(self._items):
            if item.item_id == item_id:
                return item
        return None

    def all(self) -> list[KnowledgeItem]:
        # P1-7: another process may have appended since this instance loaded.
        try:
            self.refresh_from_disk()
        except ValueError:
            pass
        return list(self._items)

    def retrieve(
        self, *, domain: str | None = None, question: str = "",
        theory: str = "", include_counterevidence: bool = True,
        states: tuple[str, ...] | None = None,
    ) -> list[KnowledgeItem]:
        """Structured + lexical retrieval; positive and negative evidence both."""
        terms = {w.lower() for w in (question + " " + theory).split() if len(w) > 3}
        out = []
        for item in self._items:
            if domain and item.domain not in (domain, "generic"):
                continue
            if states and item.state not in states:
                continue
            text = (item.claim + " " + " ".join(item.applicability)).lower()
            if not terms or any(t in text for t in terms):
                out.append(item)
        if not include_counterevidence:
            out = [x for x in out if not x.counterevidence]
        return out

    def detect_conflicts(self) -> list[dict[str, Any]]:
        """Structured conflict detection (§6.4).

        Two supported claims conflict when they share variable + population
        + applicability but predict OPPOSITE directions. Free-text "not"
        prefixes are NOT used -- they produce false positives/negatives.
        Items lacking structure fall back to exact claim equality only (they
        cannot be judged semantically and are reported as unresolved).
        """
        conflicts: list[dict[str, Any]] = []
        supported = [x for x in self._items if x.state in ("SUPPORTED", "REPLICATED")]
        opposite = {"increase": "decrease", "decrease": "increase",
                    "positive": "negative", "negative": "positive"}
        for i, a in enumerate(supported):
            for b in supported[i + 1:]:
                if a.domain != b.domain or a.item_id == b.item_id:
                    continue
                sa, sb = a.claim_structure, b.claim_structure
                if sa and sb:
                    va, vb = sa.get("variable"), sb.get("variable")
                    pa, pb = sa.get("population"), sb.get("population")
                    da, db = str(sa.get("direction", "")).lower(), str(sb.get("direction", "")).lower()
                    if va and va == vb and pa == pb and db == opposite.get(da):
                        conflicts.append({
                            "a": a.item_id, "b": b.item_id,
                            "domain": a.domain, "variable": va,
                            "direction_a": da, "direction_b": db,
                            "basis": "structured",
                            "resolution": "WEAKENED_BOTH",
                        })
                elif a.claim.strip().lower() == b.claim.strip().lower():
                    conflicts.append({
                        "a": a.item_id, "b": b.item_id, "domain": a.domain,
                        "basis": "exact_claim_equality_unresolved",
                        "resolution": "INCONCLUSIVE",
                    })
        return conflicts

    def weaken(self, item_id: str, *, reason: str,
               counterevidence_id: str) -> KnowledgeItem | None:
        """Refutation creates a NEW version; history is never overwritten."""
        cur = self.latest(item_id)
        if cur is None:
            return None
        new = cur.model_copy(update={
            "version": cur.version + 1,
            "state": "WEAKENED",
            "parent_id": item_id,
            "counterevidence": cur.counterevidence + (counterevidence_id,),
            "note": reason[:500],
        })
        return self.add(new)

    def cross_domain_transfer_candidates(
        self, *, from_domain: str, threshold_confidence: float = 0.6,
    ) -> list[KnowledgeItem]:
        """REPLICATED knowledge from another domain is eligible for transfer."""
        return [
            x for x in self._items
            if x.domain not in (from_domain, "generic")
            and x.state == "REPLICATED"
            and x.confidence >= threshold_confidence
            and x.applicability
        ]
