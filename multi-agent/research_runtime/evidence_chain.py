"""P0-E: verifiable evidence chain from finding down to raw data.

This module is the REAL artifact verifier for EvidenceValidator. It persists
an EvidenceManifest bound to an actual execution record and raw data file,
and re-verifies every field from those artifacts -- NOT from caller claims.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evidence_hash import canonical_bytes, seal_with_hash

HASH_FIELD = "evidence_sha256"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class EvidenceManifest:
    evidence_id: str
    decision_id: str
    question_id: str = ""
    hypothesis_id: str = ""
    theory_id: str = ""
    experiment_id: str = ""
    run_id: str = ""
    raw_data_path: str = ""
    raw_data_hash: str = ""
    dataset_id: str = ""
    dataset_version: str = ""
    split_hash: str = ""
    configuration_hash: str = ""
    code_commit: str = ""
    engine_version: str = ""
    evaluation_version: str = ""
    # P1-4: INDEPENDENT contract identity -- NEVER conflated with version.
    evaluation_contract_sha256: str = ""
    # B: attested execution + domain-bound recomputation.
    domain: str = "generic"
    execution_attestation: dict[str, Any] = None  # type: ignore[assignment]
    raw_observations_sha256: str = ""
    random_seeds: tuple[int, ...] = ()
    metrics: dict[str, float] = None  # type: ignore[assignment]
    metric_recomputation_record: dict[str, Any] = None  # type: ignore[assignment]
    verification_record: dict[str, Any] = None  # type: ignore[assignment]
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.metrics is None:
            object.__setattr__(self, "metrics", {})
        if self.metric_recomputation_record is None:
            object.__setattr__(self, "metric_recomputation_record", {})
        if self.verification_record is None:
            object.__setattr__(self, "verification_record", {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id, "decision_id": self.decision_id,
            "question_id": self.question_id, "hypothesis_id": self.hypothesis_id,
            "theory_id": self.theory_id, "experiment_id": self.experiment_id,
            "run_id": self.run_id, "raw_data_path": self.raw_data_path,
            "raw_data_hash": self.raw_data_hash, "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version, "split_hash": self.split_hash,
            "configuration_hash": self.configuration_hash,
            "code_commit": self.code_commit, "engine_version": self.engine_version,
            "evaluation_version": self.evaluation_version,
            "evaluation_contract_sha256": self.evaluation_contract_sha256,
            "domain": self.domain,
            "execution_attestation": self.execution_attestation,
            "raw_observations_sha256": self.raw_observations_sha256,
            "random_seeds": list(self.random_seeds), "metrics": dict(self.metrics),
            "metric_recomputation_record": dict(self.metric_recomputation_record),
            "verification_record": dict(self.verification_record),
            "created_at": self.created_at,
        }


@dataclass
class ChainResult:
    valid: bool
    reason: str
    failed_checks: tuple[str, ...] = ()


class EvidenceChain:
    """Persist and verify evidence manifests against on-disk artifacts."""

    def __init__(
        self, root: str | Path, *, frozen_contract_sha: str,
        attestation_verifier: Any | None = None,
        collector_registry: Any | None = None,
        collector_identity_verifier: Any | None = None,
    ):
        # P1-4: contract SHA is MANDATORY and runtime-injected. No empty-string
        # default: an unbound chain cannot be constructed at all.
        if not re.fullmatch(r"[0-9a-f]{64}", str(frozen_contract_sha or "")):
            raise ValueError(
                "EvidenceChain requires a 64-hex frozen_contract_sha256; "
                "no default/empty contract is allowed")
        self.root = Path(root).resolve()
        self.manifests_dir = self.root / "manifests"
        self.raw_dir = self.root / "raw_data"
        self.runs_dir = self.root / "runs"
        for d in (self.manifests_dir, self.raw_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.frozen_contract_sha = frozen_contract_sha
        # B: injected verifier for recorder-signed attestations. Without one,
        # signature validity is not claimed (structural checks still apply).
        self.attestation_verifier = attestation_verifier
        # P0-1: independent collector trust boundary for VERIFIED_EXECUTION.
        self.collector_registry = collector_registry
        self.collector_identity_verifier = collector_identity_verifier

    @staticmethod
    def _safe_id(value: str, label: str) -> str:
        """P1-5: strict id validation + containment for all path components."""
        s = str(value or "")
        if not s or s in (".", ".."):
            raise ValueError(f"{label} is empty or traversal")
        if any(ch in s for ch in ("/", "\\", "\x00")):
            raise ValueError(f"{label} contains a path separator")
        if Path(s).is_absolute() or ".." in Path(s).parts:
            raise ValueError(f"{label} is absolute or traverses")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", s):
            raise ValueError(f"{label} has illegal characters")
        return s

    def _contained(self, path: Path, base: Path) -> Path:
        """Reject symlinks and any resolved path outside `base`."""
        resolved = path.resolve()
        if resolved != base.resolve() and base.resolve() not in resolved.parents:
            raise ValueError(f"path escapes evidence root: {path}")
        return resolved

    @staticmethod
    def _exclusive_write(path: Path, data: bytes) -> None:
        """P1-5: exclusive create + atomic replace so interrupted writes never
        leave a partial file that looks like complete evidence."""
        tmp = path.with_name(path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)  # atomic; path did not exist before
        finally:
            tmp.unlink(missing_ok=True)

    def store_raw_data(self, evidence_id: str, payload: dict[str, Any]) -> tuple[str, str]:
        eid = self._safe_id(evidence_id, "evidence_id")
        target = self._contained(self.raw_dir / f"{eid}.json", self.raw_dir)
        if target.exists() or target.is_symlink():
            raise ValueError(f"raw data for {eid} already exists; no overwrite")
        self._exclusive_write(target, canonical_bytes(payload))
        return str(target), _sha_bytes(target.read_bytes())

    def bind_engine_execution(
        self, *, decision_id: str, engine_output: dict[str, Any],
        raw_observations: dict[str, Any],
        recorder: Any, domain: str = "generic",
        question_id: str = "", hypothesis_id: str = "", theory_id: str = "",
        attestation: Any | None = None,
    ) -> EvidenceManifest:
        """Bind a REAL engine output into a verifiable evidence chain.

        All provenance fields are taken from the engine's execution record
        (`engine_output`), NEVER from a caller's claims. Raw data is the
        engine's own metrics/values, persisted and hashed; the run record is
        sealed. If required provenance is missing, raise -- no fabricated
        hashes, no defaulted versions.
        """
        if not isinstance(engine_output, dict) or not engine_output.get("metrics"):
            raise ValueError("engine output has no metrics; cannot bind chain")
        required = ("raw_data_hash", "configuration_hash", "dataset_version",
                    "engine_version", "evaluation_version", "code_commit",
                    "random_seeds")
        missing = [k for k in required if not engine_output.get(k)]
        if missing:
            raise ValueError(f"engine output lacks provenance: {missing}")
        safe_decision = self._safe_id(decision_id, "decision_id")
        # B: persist ONLY genuine raw observations -- NEVER engine.metrics.
        # The engine's declared metrics stay in the attestation for mismatch
        # detection, but cannot certify themselves.
        if not isinstance(raw_observations, dict) or not raw_observations:
            raise ValueError(
                "no raw observations; execution cannot be attested")
        from .execution_record import sha as _exec_sha
        declared = engine_output.get("metrics", {}) or {}
        if attestation is None:
            attestation = recorder.record(
                engine_output=engine_output, raw_observations=raw_observations,
                domain=domain, metrics=list(declared.keys()))
        else:
            # P0-2: an externally attested (possibly VERIFIED_EXECUTION)
            # record may be bound; it is still checked by verify() below.
            from .execution_record import ExecutionAttestation
            if not isinstance(attestation, ExecutionAttestation):
                raise ValueError("attestation must be an ExecutionAttestation")
        # P0-1: the RECORDER is the sole run_id issuer. The engine-supplied
        # run_id is only an audit hint and is NEVER used as authoritative
        # identity for manifest / run record / attestation.
        engine_run_id = str(engine_output.get("run_id") or "")
        if not getattr(recorder, "recorder_id", None):
            raise ValueError("recorder has no recorder_id; cannot attest")
        run_id = self._safe_id(str(attestation.run_id), "run_id")
        evidence_id = f"{safe_decision}_{run_id}"
        raw_payload = dict(raw_observations)
        raw_payload["run_id"] = run_id
        raw_payload["execution_attestation_sha256"] = _exec_sha(
            attestation.payload())
        raw_path, raw_hash = self.store_raw_data(evidence_id, raw_payload)
        # The AUTHORITATIVE raw_data_hash is the hash of the bytes we just
        # persisted from the engine's real output -- NOT any hash the caller
        # or engine declared. A declared hash is only an audit hint.
        declared_hash = str(engine_output.get("raw_data_hash", ""))
        self._declared_hash_mismatches: dict[str, str] = getattr(
            self, "_declared_hash_mismatches", {})
        if declared_hash and declared_hash != raw_hash:
            self._declared_hash_mismatches[evidence_id] = declared_hash
        self.record_run({
            "run_id": run_id,
            # P0-1: engine-claimed id kept ONLY as an audit hint, never used
            # as authority; divergence from recorder run_id is flagged.
            "engine_claimed_run_id": engine_run_id,
            "dataset_version": engine_output["dataset_version"],
            "split_hash": engine_output.get("split_hash", ""),
            "configuration_hash": engine_output["configuration_hash"],
            "code_commit": engine_output["code_commit"],
            "engine_version": engine_output["engine_version"],
            "evaluation_version": engine_output["evaluation_version"],
            # P1-4: Runtime-injected, NEVER from engine_output/LLM.
            "evaluation_contract_sha256": self.frozen_contract_sha,
            # B: recorder-generated identity + attestation, NOT engine-provided.
            "execution_attestation": attestation.payload(),
            "execution_attestation_signature": attestation.signature,
            # P0-1: the FULL collector proof is persisted in the SEALED run
            # record (not in the attestation payload, whose format is fixed).
            # verify() re-hashes it against att.collector_proof_sha256 and
            # independently re-validates identity/signature/build.
            "collector_execution_proof": attestation.collector_proof or {},
            "random_seeds": tuple(engine_output["random_seeds"]),
        })
        manifest = EvidenceManifest(
            evidence_id=evidence_id, decision_id=decision_id,
            question_id=question_id, hypothesis_id=hypothesis_id,
            theory_id=theory_id,
            experiment_id=run_id, run_id=run_id,
            raw_data_path=raw_path, raw_data_hash=raw_hash,
            dataset_id=str(engine_output.get("dataset_id", "")),
            dataset_version=str(engine_output["dataset_version"]),
            split_hash=str(engine_output.get("split_hash", "")),
            configuration_hash=str(engine_output["configuration_hash"]),
            code_commit=str(engine_output["code_commit"]),
            engine_version=str(engine_output["engine_version"]),
            evaluation_version=str(engine_output["evaluation_version"]),
            evaluation_contract_sha256=self.frozen_contract_sha,
            domain=domain,
            execution_attestation=attestation.payload(),
            raw_observations_sha256=attestation.raw_observations_sha256,
            random_seeds=tuple(engine_output["random_seeds"]),
            metrics={k: float(v) for k, v in declared.items()
                     if isinstance(v, (int, float))},
            verification_record=engine_output.get("verification_record", {}) or {},
            created_at=str(engine_output.get("created_at", "")),
        )
        self.persist_manifest(manifest)
        return manifest

    def record_run(self, run_record: dict[str, Any]) -> None:
        """Persist an engine execution record (immutable)."""
        rid = self._safe_id(run_record.get("run_id", ""), "run_id")
        path = self._contained(self.runs_dir / f"{rid}.json", self.runs_dir)
        if path.exists() or path.is_symlink():
            raise ValueError(f"run {rid} already recorded; no overwrite")
        self._exclusive_write(path, canonical_bytes(seal_with_hash(run_record)))

    def _run_record(self, run_id: str) -> dict[str, Any] | None:
        try:
            rid = self._safe_id(run_id, "run_id")
            path = self._contained(self.runs_dir / f"{rid}.json", self.runs_dir)
        except ValueError:
            return None
        if not path.exists() or path.is_symlink():
            return None
        try:
            return json.loads(path.read_bytes())
        except (ValueError, OSError):
            return None

    def persist_manifest(self, manifest: EvidenceManifest) -> Path:
        eid = self._safe_id(manifest.evidence_id, "evidence_id")
        path = self._contained(self.manifests_dir / f"{eid}.json", self.manifests_dir)
        if path.exists() or path.is_symlink():
            raise ValueError(f"manifest {eid} already exists")
        self._exclusive_write(path, canonical_bytes(seal_with_hash(manifest.to_dict())))
        return path

    def load_manifest(self, evidence_id: str) -> dict[str, Any] | None:
        try:
            eid = self._safe_id(evidence_id, "evidence_id")
            path = self._contained(self.manifests_dir / f"{eid}.json", self.manifests_dir)
        except ValueError:
            return None
        if not path.exists() or path.is_symlink():
            return None
        try:
            return json.loads(path.read_bytes())
        except (ValueError, OSError):
            return None

    @staticmethod
    def recompute_metrics(
        raw: dict[str, Any], domain: str = "generic",
        metrics: list[str] | None = None,
        descriptors: list[dict[str, str]] | None = None,
    ) -> dict[str, float]:
        """Recompute ONLY from raw observations via frozen recomputers.

        An engine-provided `metrics` dict is NEVER read here -- that would be
        self-attestation. When ``descriptors`` are supplied (from the signed
        attestation), each metric is recomputed with the EXACT historical
        recomputer version/source recorded at attestation time, so changing
        an implementation cannot rewrite old evidence. Missing recomputer ->
        no value (INCONCLUSIVE), never a fabricated score.
        """
        from .execution_record import REGISTRY, resolve_recomputer
        out: dict[str, float] = {}
        # If descriptors are given, they are the authority for both the metric
        # names and their implementations.
        if descriptors is not None:
            for desc in descriptors:
                m = str(desc.get("metric", ""))
                r = resolve_recomputer(desc)
                if r is None:
                    continue  # unresolvable version -> INCONCLUSIVE
                try:
                    v = r.compute(raw)
                    if math.isfinite(v):
                        out[m] = v
                except (TypeError, ValueError, KeyError, ZeroDivisionError):
                    continue
            return out
        names = metrics if metrics is not None else [
            m for (d, m) in REGISTRY if d == domain]
        for m in names:
            r = REGISTRY.get((domain, m))
            if r is None:
                continue
            try:
                v = r.compute(raw)
                if math.isfinite(v):
                    out[m] = v
            except (TypeError, ValueError, KeyError, ZeroDivisionError):
                continue
        return out

    def verify(self, evidence_id: str, *, manifest: EvidenceManifest | None = None,
               target_state: str = "SUPPORTED") -> ChainResult:
        """Verify ALL chain links from the persisted artifacts (not claims)."""
        rec = manifest.to_dict() if manifest else self.load_manifest(evidence_id)
        if not rec:
            return ChainResult(False, "manifest missing", ("manifest",))
        # FAIL-CLOSED: a manifest MUST be sealed. Missing hash is a failure,
        # never a skip -- otherwise any JSON file could pose as evidence.
        if HASH_FIELD not in rec:
            return ChainResult(False, "manifest not sealed", (HASH_FIELD,))
        if not self._verify_seal(rec):
            return ChainResult(False, "manifest hash mismatch", ("manifest_hash",))
        failed: list[str] = []

        # 1-2: raw data file exists, is INSIDE raw_dir, and hash matches.
        raw_path = Path(rec.get("raw_data_path", ""))
        if not raw_path.is_absolute():
            raw_path = self.root / rec.get("raw_data_path", "")
        raw_resolved = raw_path.resolve()
        if self.raw_dir.resolve() not in raw_resolved.parents:
            failed.append("raw_data_outside_store")
        if not raw_path.is_file():
            failed.append("raw_data_missing")
        else:
            actual = _sha_bytes(raw_path.read_bytes())
            if actual != rec.get("raw_data_hash"):
                failed.append("raw_data_hash_mismatch")

        # 3-4: execution record exists and run_id matches.
        run = self._run_record(str(rec.get("run_id", "")))
        if run is None:
            failed.append("run_record_missing")
        else:
            if str(run.get("run_id")) != str(rec.get("run_id")):
                failed.append("run_id_mismatch")
            # 5-10: compare run record fields against the manifest.
            for field, check in (
                ("dataset_version", "dataset_version_mismatch"),
                ("configuration_hash", "configuration_hash_mismatch"),
                ("code_commit", "code_commit_mismatch"),
                ("engine_version", "engine_version_mismatch"),
                ("evaluation_version", "evaluation_version_mismatch"),
                ("split_hash", "split_hash_mismatch"),
            ):
                # Both sides MUST be present and equal. Empty manifest fields
                # were a bypass of every comparison.
                mval, rval = rec.get(field), run.get(field)
                if not mval or not rval:
                    failed.append(f"missing_{field}")
                elif str(rval) != str(mval):
                    failed.append(check)
            # P1-4: contract identity is a SEPARATE field. evaluation_version
            # is descriptive metadata and must not be compared to a SHA.
            m_contract = str(rec.get("evaluation_contract_sha256") or "")
            r_contract = str(run.get("evaluation_contract_sha256") or "")
            if m_contract != self.frozen_contract_sha or \
                    r_contract != self.frozen_contract_sha:
                failed.append("evaluation_contract_mismatch")
            if not rec.get("evaluation_version"):
                failed.append("missing_evaluation_version")
            if not rec.get("random_seeds") or not run.get("random_seeds") or \
                    list(rec["random_seeds"]) != list(run["random_seeds"]):
                failed.append("seeds_mismatch")

        # B: independently attest the execution and recompute metrics from
        # raw observations using frozen recomputers (never engine.metrics).
        if raw_path.is_file():
            try:
                raw = json.loads(raw_path.read_bytes())
                from .execution_record import ExecutionAttestation, sha as _exec_sha
                att_payload = rec.get("execution_attestation") or {}
                att = ExecutionAttestation(**att_payload) if att_payload else None
                run_att = (run or {}).get("execution_attestation") or {}
                if att is None or not att_payload:
                    failed.append("execution_attestation_missing")
                else:
                    # P0-1: run_id must be IDENTICAL across manifest, run
                    # record and attestation. Engine-claimed ids never count.
                    m_run = str(rec.get("run_id", ""))
                    r_run = str((run or {}).get("run_id", ""))
                    if not (m_run == r_run == str(att.run_id)):
                        failed.append("run_id_triad_mismatch")
                    # engine-claimed id is stored ONLY as an audit hint; a
                    # divergence does NOT invalidate the chain because the
                    # recorder id is authoritative and the triad already
                    # matched above.
                    if run_att != att_payload:
                        failed.append("execution_attestation_run_mismatch")
                    # Framework-added envelope fields are NOT observations.
                    pure_raw = {k: v for k, v in raw.items()
                                if k not in ("run_id",
                                             "execution_attestation_sha256")}
                    if _exec_sha(pure_raw) != att.raw_observations_sha256 or \
                            rec.get("raw_observations_sha256") != \
                            att.raw_observations_sha256:
                        failed.append("raw_observations_mismatch")
                    # P0-1: provenance tier + recorder identity + collector proof.
                    from .execution_record import (
                        ATTESTED_INPUT, VERIFIED_EXECUTION, _PROVENANCE_TIERS)
                    if att.provenance_tier not in _PROVENANCE_TIERS:
                        failed.append("provenance_tier_invalid")
                    if att.provenance_tier == VERIFIED_EXECUTION:
                        if not att.collector_proof_sha256:
                            failed.append("verified_execution_missing_collector_proof")
                        # Proof lives in the SEALED run record, not in the
                        # attestation payload (fixed signature format).
                        proof = (run or {}).get("collector_execution_proof") or {}
                        if _exec_sha(proof) != att.collector_proof_sha256:
                            failed.append("collector_proof_sha_mismatch")
                        if self.collector_registry is None or \
                                self.collector_identity_verifier is None:
                            # No independent trust boundary -> cannot certify
                            # VERIFIED_EXECUTION. Fail closed.
                            failed.append("collector_trust_boundary_missing")
                        else:
                            from .execution_record import verify_collector_proof
                            if not verify_collector_proof(
                                proof=proof,
                                registry=self.collector_registry,
                                identity_signer=self.collector_identity_verifier,
                                attested_run_id=str(att.run_id),
                                raw=pure_raw,
                                configuration_hash=str(rec.get(
                                    "configuration_hash", "")),
                                seed=int((rec.get("random_seeds") or [0])[0]),
                            ):
                                failed.append("collector_proof_invalid")
                    # B: fail CLOSED when no verifier is injected -- a missing
                    # trust anchor is never treated as a valid signature.
                    if self.attestation_verifier is None:
                        failed.append("execution_attestation_verifier_missing")
                    elif not self.attestation_verifier(
                            att, (run or {}).get(
                                "execution_attestation_signature", "")):
                        failed.append("execution_attestation_signature_invalid")
                    # P0-1: recomputer descriptors must resolve to REAL frozen
                    # implementations with matching version + source SHA.
                    from .execution_record import resolve_recomputer
                    for d in att.recomputers:
                        if resolve_recomputer(d) is None:
                            failed.append(
                                "recomputer_descriptor_unresolved:"
                                f"{d.get('domain')}/{d.get('metric')}/"
                                f"{d.get('version')}")
                # Recompute from raw using the EXACT historical descriptors
                # recorded in the attestation (never engine.metrics).
                claimed = rec.get("metrics", {}) or {}
                desc = (att.recomputers if att is not None else None)
                recomputed = self.recompute_metrics(
                    raw, domain=str(rec.get("domain", "generic")),
                    metrics=list(claimed.keys()), descriptors=desc)
                for k, v in claimed.items():
                    if k not in recomputed:
                        failed.append(f"recomputer_missing:{k}")
                    elif not math.isclose(
                            float(v), float(recomputed[k]),
                            rel_tol=1e-6, abs_tol=1e-9):
                        failed.append(f"metric_mismatch:{k}")
            except (ValueError, OSError, TypeError, KeyError):
                failed.append("raw_data_unparseable")

        # 12: relation ids present.
        for field in ("decision_id", "experiment_id", "hypothesis_id"):
            if not rec.get(field):
                failed.append(f"missing_{field}")

        # 13: applicability gate for cross-task/domain use.
        if target_state == "REPLICATED":
            # SAME schema as EvidenceValidator -- no orphan required fields.
            vr = rec.get("verification_record", {}) or {}
            # MUST match EvidenceValidator's REPLICATED schema exactly.
            for key in ("independent", "evaluator_id", "verification_experiment_id",
                        "result_hash"):
                if not vr.get(key):
                    failed.append(f"missing_verification_{key}")
            if str(vr.get("verification_experiment_id", "")) == str(rec.get("experiment_id", "")):
                failed.append("verification_same_experiment")

        return ChainResult(
            not failed, "chain verified" if not failed else "chain failed",
            tuple(failed))

    @staticmethod
    def _verify_seal(rec: dict[str, Any]) -> bool:
        expected = rec.get(HASH_FIELD)
        clean = {k: v for k, v in rec.items() if k != HASH_FIELD}
        return bool(expected) and _sha_bytes(canonical_bytes(clean)) == expected

    def verifier(self):
        """Return a callable usable by EvidenceValidator (fail-closed)."""
        def _verify(fact: Any, target_state: str) -> tuple[bool, str]:
            # EvidenceFact has experiment_id; the manifest may be keyed by
            # evidence_id or by the fact's evidence_sha256.
            candidates = (
                str(getattr(fact, "evidence_sha256", "")),
                str(fact.experiment_id),
            )
            last = None
            for eid in candidates:
                if not eid or self.load_manifest(eid) is None:
                    continue
                last = self.verify(eid, target_state=target_state)
                if last.valid:
                    return True, last.reason
            reason = last.reason if last else "manifest missing"
            checks = last.failed_checks if last else ("manifest",)
            return False, f"{reason}: {','.join(checks)}"
        return _verify
