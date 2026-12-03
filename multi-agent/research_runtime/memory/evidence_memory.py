"""Evidence-grounded memory: real experiment facts + trusted state machine.

Directive §6: the loop currently stores mostly PROPOSED question text. This
module makes experiment facts first-class and puts promotion behind a real
EvidenceValidator (never LLM self-report or an `origin` string).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from .research_memory import EvidenceProvenance, KnowledgeItem, ResearchMemoryStore

_ALLOWED_TRANSITIONS = {
    "PROPOSED": {"UNDER_TEST", "REFUTED", "INCONCLUSIVE"},
    "UNDER_TEST": {"SUPPORTED", "REFUTED", "WEAKENED", "INCONCLUSIVE"},
    "SUPPORTED": {"REPLICATED", "WEAKENED", "REFUTED", "SUPERSEDED"},
    "REPLICATED": {"WEAKENED", "REFUTED", "SUPERSEDED"},
    "WEAKENED": {"INCONCLUSIVE", "REFUTED", "SUPERSEDED"},
    "REFUTED": {"SUPERSEDED"},
    "INCONCLUSIVE": {"UNDER_TEST", "SUPERSEDED"},
    "SUPERSEDED": set(),
}


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class ExperimentFact(BaseModel):
    """A complete, verifiable experiment record in memory (§6.2)."""
    experiment_id: str
    hypothesis_id: str = ""
    theory_id: str = ""
    question_id: str = ""
    raw_data_hash: str = ""
    code_commit: str = ""
    dataset_version: str = ""
    configuration_hash: str = ""
    engine_version: str = ""
    evaluation_version: str = ""
    random_seeds: tuple[int, ...] = ()
    # P1-7: each seed must bind to an INDEPENDENT execution record. Multiple
    # seeds sharing one run_id is not replication and is rejected.
    run_id: str = ""
    seed_run_ids: dict[int, str] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    uncertainty: dict[str, float] = Field(default_factory=dict)
    failures: tuple[str, ...] = ()
    counterexamples: tuple[str, ...] = ()
    applicability_conditions: tuple[str, ...] = ()
    evidence_sha256: str = ""  # manifest evidence_id (for chain verifier)
    manifest_sha256: str = ""  # canonical digest of REAL manifest (for receipt)
    verification_record: dict[str, Any] = Field(default_factory=dict)

    def is_complete(self) -> bool:
        # §6.2: all identity/provenance fields must be present. Shallow
        # non-empty checks were how fake facts got promoted.
        return bool(self.raw_data_hash and self.configuration_hash
                    and self.dataset_version and self.engine_version
                    and self.evaluation_version and self.experiment_id
                    and self.code_commit and self.random_seeds and self.uncertainty)

    def to_provenance(self) -> EvidenceProvenance:
        rep_status = "REPLICATED" if self.verification_record.get(
            "independent", False) else "NOT_REPLICATED"
        return EvidenceProvenance(
            evidence_id=self.evidence_sha256 or self.experiment_id,
            replication_status=rep_status,
            hypothesis_id=self.hypothesis_id,
            experiment_id=self.experiment_id,
            raw_data_hash=self.raw_data_hash,
            code_commit=self.code_commit,
            dataset_version=self.dataset_version,
            configuration_hash=self.configuration_hash,
            random_seeds=self.random_seeds,
            engine_version=self.engine_version,
            evaluation_version=self.evaluation_version,
            metrics=self.metrics,
            uncertainty=self.uncertainty,
            counterexamples=self.counterexamples,
            applicability_conditions=self.applicability_conditions,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass
class ValidationResult:
    allowed: bool
    target_state: str
    reason: str
    fact_sha256: str = ""


class ValidationReceipt(BaseModel):
    """P0-B: a bound, verifiable credential for a state promotion.

    NOT a free-form string. Binds the exact knowledge item, the verified
    evidence manifest, the validation rule version and the validator identity.
    Reusable across neither records nor experiments.
    """
    item_id: str
    target_state: str
    manifest_sha256: str
    validation_rule_sha256: str
    validation_policy_sha256: str
    verifier_id: str
    fact_sha256: str
    promoted_item_sha256: str  # binds the COMPLETE promoted item payload
    store_id: str  # binds the memory store; blocks cross-store replay
    nonce: str  # unique, prevents replay
    created_at: str = ""
    signature: str = ""  # HMAC-SHA256 over all other fields

    @staticmethod
    def item_payload(item: Any) -> dict[str, Any]:
        """A.3: exact fields bound by the receipt. No free-form/volatile data."""
        return {
            "item_id": item.item_id,
            "target_state": item.state,
            "claim": item.claim,
            "entity_kind": item.entity_kind,
            "provenance": (item.provenance.model_dump(mode="json")
                           if item.provenance is not None else None),
            "applicability": list(item.applicability or ()),
            "counterevidence": list(item.counterevidence or ()),
            "version": item.version,
            "domain": item.domain,
            "objective_id": item.domain,  # objective/domain namespace
            # Bind the remaining mutable payload fields too, so no post-sign
            # mutation of the committed item can change what was certified.
            "confidence": item.confidence,
            "origin": item.origin,
            "note": item.note,
            "claim_structure": item.claim_structure,
            "created_at": item.created_at,
            "parent_id": item.parent_id,
        }

    @field_validator("manifest_sha256", "validation_rule_sha256",
                     "validation_policy_sha256", "fact_sha256",
                     "promoted_item_sha256")
    @classmethod
    def _is_sha256(cls, v: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", v or ""):
            raise ValueError("must be a 64-hex sha256")
        return v

    def signing_payload(self) -> dict[str, Any]:
        return self.model_dump(exclude={"signature"})

    def sign(self, signer: Any) -> "ValidationReceipt":
        object.__setattr__(self, "signature", signer.sign(self.signing_payload()))
        return self

    def is_signed_by(self, signer: Any) -> bool:
        return bool(self.signature) and signer.verify(
            self.signing_payload(), self.signature)

    def binds(self, item_id: str, state: str, manifest_sha256: str) -> bool:
        return (self.item_id == item_id and self.target_state == state
                and self.manifest_sha256 == manifest_sha256)

    @property
    def sha256(self) -> str:
        return _sha(self.model_dump())


class EvidenceValidator:
    """The ONLY component allowed to promote knowledge states.

    FAIL-CLOSED: without an injected `artifact_verifier`, NO promotion is
    allowed. Non-empty strings, `origin` and LLM claims are never credentials.
    The verifier must check raw_data_hash against a real artifact, code_commit
    existence, config hash, and (for REPLICATED) an independent verification
    experiment with a distinct id and matching result hash.
    """

    def __init__(
        self,
        artifact_verifier: Callable[[ExperimentFact, str], tuple[bool, str]] | None = None,
        replication_resolver: Callable[[str, dict[str, Any]], tuple[bool, str]] | None = None,
        signer: Any | None = None,
        manifest_resolver: Callable[[str], dict[str, Any] | None] | None = None,
    ):
        self.artifact_verifier = artifact_verifier
        # P0-C: resolver(verification_experiment_id, verification_record)
        # MUST verify a SECOND independent chain exists with its own raw data
        # and recomputed result_hash. Without one, REPLICATED is unreachable.
        self.replication_resolver = replication_resolver
        # P0-1: HMAC signer. No key -> no signed receipt -> no promotion.
        self.signer = signer
        # P0-1-6: re-verify the REAL manifest at receipt validation time.
        self.manifest_resolver = manifest_resolver

    def validate(
        self, *, current: KnowledgeItem, fact: ExperimentFact,
        target_state: str,
    ) -> ValidationResult:
        if target_state not in _ALLOWED_TRANSITIONS.get(current.state, set()):
            return ValidationResult(
                False, current.state,
                f"illegal transition {current.state} -> {target_state}")
        if fact.failures:
            return ValidationResult(False, current.state,
                                    "experiment recorded failures; promotion denied")
        if not fact.is_complete():
            return ValidationResult(
                False, current.state,
                "incomplete experiment provenance; promotion denied")
        if not fact.metrics:
            return ValidationResult(False, current.state,
                                    "no metrics; promotion denied")
        if any(not math.isfinite(v) for v in fact.metrics.values()):
            return ValidationResult(False, current.state,
                                    "non-finite metrics; promotion denied")
        # Ownership check: the fact must belong to the claim being promoted.
        if current.provenance is not None and current.provenance.experiment_id \
                and current.provenance.experiment_id != fact.experiment_id:
            return ValidationResult(
                False, current.state,
                "fact belongs to a different experiment than the claim")
        if target_state == "REPLICATED":
            vr = fact.verification_record
            required = ("verification_experiment_id", "evaluator_id",
                        "result_hash", "independent_dataset")
            if not all(vr.get(k) for k in required):
                return ValidationResult(
                    False, current.state,
                    f"REPLICATED needs verification_record with {required}")
            if not vr.get("independent", False):
                return ValidationResult(False, current.state,
                                        "REPLICATED needs independent flag")
            if str(vr["verification_experiment_id"]) == fact.experiment_id:
                return ValidationResult(
                    False, current.state,
                    "verification experiment must differ from source")
            # P0-C1: a boolean/string is NOT a second chain. Require a real
            # independent execution record resolvable on disk.
            if self.replication_resolver is None:
                return ValidationResult(
                    False, current.state,
                    "no replication_resolver; REPLICATED is fail-closed")
            try:
                ok, reason = self.replication_resolver(
                    str(vr["verification_experiment_id"]), vr)
            except Exception as exc:
                ok, reason = False, f"replication resolver error: {exc}"
            if not ok:
                return ValidationResult(
                    False, current.state,
                    f"independent replication chain not verified: {reason}")
            if str(vr.get("verification_experiment_id")) == fact.experiment_id:
                return ValidationResult(
                    False, current.state,
                    "verification experiment must differ from source experiment")
        # P0-C4: promotion requires statistical power, not just field presence.
        if len(fact.random_seeds) < 3 or not fact.uncertainty:
            return ValidationResult(
                False, current.state,
                "insufficient power: need >=3 random_seeds and uncertainty "
                "estimates for SUPPORTED/REPLICATED")
        if self.artifact_verifier is None:
            return ValidationResult(
                False, current.state,
                "no artifact verifier configured; promotion is fail-closed")
        try:
            ok, reason = self.artifact_verifier(fact, target_state)
        except Exception as exc:
            return ValidationResult(False, current.state,
                                    f"artifact verifier error: {exc}")
        if not ok:
            return ValidationResult(False, current.state,
                                    f"artifact verification failed: {reason}")
        # P0-1: no HMAC key -> no signed receipt can be issued -> fail closed.
        if self.signer is None:
            return ValidationResult(
                False, current.state,
                "no receipt HMAC signer configured; promotion is fail-closed")
        return ValidationResult(True, target_state,
                                "evidence validator approved", _sha(fact.to_dict()))


class EvidenceMemory:
    """Writes complete experiment facts into the unified ResearchMemoryStore."""

    def __init__(self, store: ResearchMemoryStore, validator: EvidenceValidator | None = None,
                 execution_verifier: Any | None = None):
        self.store = store
        self.validator = validator or EvidenceValidator()
        # P1-7: verifier(run_id) -> real execution record dict or None.
        # Without it, seed_run_ids are UNVERIFIED and no memory can be
        # promoted to a verified state on their strength alone.
        self.execution_verifier = execution_verifier

    def verify_seed_execution(
        self, fact: ExperimentFact,
    ) -> dict[str, Any]:
        """P1-7: EVERY seed_run_id must resolve to a REAL, matching execution.

        Verifies run existence, seed/experiment/raw-hash/engine identity,
        attestation validity and raw-data re-verifiability. No partial
        evidence may yield VERIFIED.
        """
        result: dict[str, Any] = {
            "verified": False, "checked": 0,
            "status": "NOT_AVAILABLE", "per_seed": {}, "reasons": []}
        if self.execution_verifier is None or not fact.seed_run_ids:
            result["reasons"].append("no independent execution verifier / seed bindings")
            return result
        for seed in fact.random_seeds:
            run_id = str(fact.seed_run_ids.get(seed, ""))
            if not run_id:
                result["reasons"].append(f"seed {seed}: no run_id binding")
                continue
            try:
                record = self.execution_verifier(run_id)
            except Exception as exc:
                record = None
                result["reasons"].append(f"seed {seed}: verifier error {str(exc)[:80]}")
            result["checked"] += 1
            if not isinstance(record, dict):
                result["reasons"].append(f"seed {seed}: run_id {run_id} not found")
                continue
            ok = (
                str(record.get("seed", "")) == str(seed)
                and str(record.get("experiment_id", "")) == str(fact.experiment_id)
                and str(record.get("raw_data_hash", "")) == str(fact.raw_data_hash)
                and (not fact.engine_version or
                     str(record.get("engine_version", "")) == str(fact.engine_version))
                and bool(record.get("execution_attestation_valid"))
                and bool(record.get("raw_reverifiable"))
            )
            result["per_seed"][str(seed)] = {"run_id": run_id, "ok": ok}
            if not ok:
                result["reasons"].append(f"seed {seed}: execution record mismatch")
        # VERIFIED requires ALL seeds bound and all checks passing.
        passed = (result["checked"] == len(fact.random_seeds)
                  and bool(result["per_seed"])
                  and all(x["ok"] for x in result["per_seed"].values())
                  and not result["reasons"])
        result["verified"] = passed
        result["status"] = "VERIFIED" if passed else "UNVERIFIED"
        return result

    @staticmethod
    def _validate_seed_bindings(fact: ExperimentFact) -> None:
        """P1-7: seeds unique; each bound to its OWN execution record.

        A fact claiming multiple seeds MUST provide a distinct run_id per
        seed. A single run_id shared across seeds is NOT replication and is
        rejected. This is enforced on the real record_experiment() path, not
        only in tests.
        """
        if len(set(fact.random_seeds)) != len(fact.random_seeds):
            raise ValueError("duplicate random seeds in ExperimentFact")
        if len(fact.random_seeds) <= 1:
            return
        if not fact.seed_run_ids:
            raise ValueError(
                "multiple seeds require explicit seed_run_ids binding "
                "(one independent run_id per seed); BLOCKED")
        missing = [s for s in fact.random_seeds if s not in fact.seed_run_ids]
        if missing:
            raise ValueError(
                f"seeds without independent execution records: {missing}")
        bound = [fact.seed_run_ids[s] for s in fact.random_seeds]
        if any(not str(r).strip() for r in bound):
            raise ValueError("empty run_id in seed_run_ids; BLOCKED")
        if len(set(bound)) != len(bound):
            raise ValueError(
                "multiple seeds share one run_id; not independent execution")

    def record_experiment(
        self, fact: ExperimentFact, *, origin: str = "EXPERIMENT",
    ) -> KnowledgeItem:
        """Always append a new version; never overwrite prior records."""
        if not fact.is_complete():
            raise ValueError("incomplete ExperimentFact cannot enter memory")
        self._validate_seed_bindings(fact)
        # P1-7: verify every seed's execution record. This does NOT upgrade
        # state by itself; it only records an independent, machine-checkable
        # verification result that the validator may require.
        seed_execution = self.verify_seed_execution(fact)
        prov = fact.to_provenance()
        if seed_execution["status"] != "NOT_AVAILABLE":
            object.__setattr__(
                prov, "verification_record",
                {**(prov.verification_record or {}),
                 "seed_execution_verification": seed_execution})
        item = KnowledgeItem(
            item_id=f"exp_{fact.experiment_id}_{_sha(fact.to_dict())[:8]}",
            entity_kind="ExperimentResult",
            claim=f"experiment {fact.experiment_id}: {json.dumps(fact.metrics, sort_keys=True)}",
            state="UNDER_TEST",
            confidence=0.0,
            provenance=prov,
            applicability=fact.applicability_conditions,
            counterevidence=fact.counterexamples,
            origin=origin,
            note=json.dumps(fact.to_dict(), ensure_ascii=False, sort_keys=True)[:2000],
        )
        return self.store.add(item)

    def promote(
        self, *, item_id: str, fact: ExperimentFact, target_state: str,
    ) -> KnowledgeItem:
        current = self.store.latest(item_id)
        if current is None:
            raise ValueError(f"unknown knowledge item {item_id}")
        result = self.validator.validate(current=current, fact=fact,
                                         target_state=target_state)
        if not result.allowed:
            raise ValueError(f"promotion denied: {result.reason}")
        from datetime import datetime, timezone
        prov = fact.to_provenance()
        audit_note = {
            "validator_sha": result.fact_sha256,
            "state": target_state,
            "verification_record": fact.verification_record,
            "fact_experiment_id": fact.experiment_id,
        }
        # P0-1: HMAC-signed receipt binding item/state/fact/manifest/policy/
        # validator + a fresh nonce. No bare self-hash can pass add() anymore.
        import hashlib
        import secrets
        # P0-1: the receipt binds the canonical digest of the REAL manifest,
        # NOT a self-declared id string. Separate from evidence_sha256 which
        # the chain verifier uses to locate the manifest.
        manifest_sha256 = str(getattr(fact, "manifest_sha256", "") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256):
            raise ValueError(
                "ExperimentFact.manifest_sha256 must be a 64-hex manifest digest")
        RULE_SHA = hashlib.sha256(
            b"validation_rule_v2:hmac_bound:item+state+fact+manifest+policy").hexdigest()
        POLICY_SHA = hashlib.sha256(
            json.dumps({
                "power_min_seeds": 3,
                "replication_requires_resolver": True,
                "artifact_verifier_required": True,
                "signature": "HMAC-SHA256",
            }, sort_keys=True).encode()).hexdigest()
        # A.2/A.3/A.4: build the EXACT promoted item first, then sign a hash
        # of its complete payload (claim/kind/provenance/applicability/
        # counterevidence/version/domain) and the store identity.
        promoted = current.model_copy(update={
            "version": current.version + 1,
            "state": target_state,
            "parent_id": item_id,
            "provenance": prov,
            "validator_evidence_sha": result.fact_sha256,
            # REPLICATED must support cross-domain transfer (>=0.6).
            "confidence": (0.9 if target_state == "REPLICATED"
                           else 0.7 if target_state == "SUPPORTED"
                           else min(1.0, current.confidence + 0.1)),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": json.dumps(
                audit_note, ensure_ascii=False, sort_keys=True)[:2000],
        })
        from .receipt_signer import _canonical_digest
        receipt = ValidationReceipt(
            item_id=item_id, target_state=target_state,
            manifest_sha256=manifest_sha256,
            validation_rule_sha256=RULE_SHA,
            validation_policy_sha256=POLICY_SHA,
            verifier_id="EvidenceValidator",
            fact_sha256=result.fact_sha256,
            promoted_item_sha256=_canonical_digest(
                ValidationReceipt.item_payload(promoted)),
            store_id=self.store.store_id,
            nonce=secrets.token_hex(16),
            created_at=datetime.now(timezone.utc).isoformat(),
        ).sign(self.validator.signer)
        # The receipt is embedded in the SAME item that is committed; no
        # detached receipt argument exists to be substituted.
        promoted = promoted.model_copy(update={
            "validation_receipt": receipt.model_dump(mode="json")})
        return self.store.commit_promoted(
            promoted, signer=self.validator.signer,
            manifest_resolver=self.validator.manifest_resolver)


def applicability_verdict(item: Any, context: str) -> dict[str, Any]:
    """H: structured applicability gate with an explicit, auditable verdict.

    A single shared token (e.g. "data") never authorizes transfer. Empty
    applicability is UNKNOWN, never universal. Out-of-range conditions and
    counterevidence veto the transfer.
    """
    conds = [str(c).strip() for c in (item.applicability or ()) if str(c).strip()]
    if not conds:
        return {"verdict": "UNKNOWN", "reason": "no applicability conditions",
                "matched": [], "state": item.state}
    ctx = _tokens(str(context or ""))
    reasons: list[str] = []
    matched: list[str] = []
    for c in conds:
        low = c.lower()
        # Out-of-range markers veto outright.
        if any(m in low for m in ("outside", "excluded", "not applicable",
                                  "out-of-range", "out of range")):
            return {"verdict": "OUT_OF_RANGE", "reason": c,
                    "matched": matched, "state": item.state}
        # A condition needs >=2 substantive context tokens to count.
        toks = [t for t in _tokens(c) if len(t) > 2 and t not in ("and", "the")]
        overlap = [t for t in toks if t in ctx]
        if len(overlap) >= 2:
            matched.append(c)
    # State-aware: only verified facts can be confirmed in a target domain.
    if item.state not in ("REPLICATED", "SUPPORTED"):
        return {"verdict": "NEEDS_TARGET_VERIFICATION",
                "reason": f"knowledge state {item.state} is not verified",
                "matched": matched, "state": item.state}
    if len(matched) < 2:
        reasons.append(
            f"only {len(matched)} condition(s) matched; need >=2 and no veto")
        return {"verdict": "NOT_APPLICABLE", "reason": "; ".join(reasons),
                "matched": matched, "state": item.state}
    if item.counterevidence:
        return {"verdict": "NEEDS_TARGET_VERIFICATION",
                "reason": "counterevidence present",
                "matched": matched, "state": item.state}
    return {"verdict": "APPLICABLE", "reason": "conditions matched",
            "matched": matched, "state": item.state}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """BM25-ranked structured retrieval over the unified memory store.

    Positive and negative evidence are both returned; applicability and
    domain filters are applied before scoring. No vector DB needed.
    """

    def __init__(self, store: ResearchMemoryStore, k1: float = 1.5, b: float = 0.75):
        self.store = store
        self.k1, self.b = k1, b

    def retrieve_with_verdict(
        self, *, query: str, context: str, domain: str | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """H: every retrieved item carries an applicability verdict + reason."""
        pairs = self.retrieve(
            query=query, domain=domain, applicability=context, **kwargs)
        return [{"item": item, "score": score,
                 "applicability": applicability_verdict(item, context)}
                for item, score in pairs]

    def retrieve(
        self, *, query: str, domain: str | None = None,
        require_empirical: bool = False, include_counterevidence: bool = True,
        states: tuple[str, ...] | None = None, limit: int = 8,
        applicability: str | None = None,
    ) -> list[tuple[KnowledgeItem, float]]:
        items = self.store.all()
        if domain:
            items = [i for i in items if i.domain in (domain, "generic")]
        if states:
            items = [i for i in items if i.state in states]
        if require_empirical:
            items = [i for i in items if i.provenance is not None
                     and i.provenance.complete]
        if not include_counterevidence:
            items = [i for i in items if not i.counterevidence]
        if applicability:
            # H: empty applicability is UNKNOWN, not universal. One-token
            # overlap is NOT a transfer credential. Use an explicit evaluator
            # that requires >=2 independent conditions matched AND no
            # out-of-range condition triggered.
            items = [i for i, v in (
                (x, applicability_verdict(x, applicability)) for x in items)
                if v["verdict"] == "APPLICABLE"]

        docs = [
            _tokens(f"{i.claim} {' '.join(i.applicability)} "
                    f"{' '.join(i.counterevidence)} {i.note[:300]} {i.entity_kind}")
            for i in items
        ]
        q = _tokens(query)
        if not q or not docs:
            return [(i, 0.0) for i in items[:limit]]
        avgdl = sum(len(d) for d in docs) / len(docs)
        df: dict[str, int] = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        n = len(docs)
        scored: list[tuple[KnowledgeItem, float]] = []
        for item, d in zip(items, docs):
            score = 0.0
            tf: dict[str, int] = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            dl = len(d)
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * (tf[t] * (self.k1 + 1)) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * dl / max(avgdl, 1)))
            # Structured boost: empirical + higher status rank higher.
            if item.provenance and item.provenance.complete:
                score += 0.5
            if item.state in ("SUPPORTED", "REPLICATED"):
                score += 0.5
            scored.append((item, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]
