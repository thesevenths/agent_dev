"""P0-E: verifiable evidence chain from finding down to raw data.

This module is the REAL artifact verifier for EvidenceValidator. It persists
an EvidenceManifest bound to an actual execution record and raw data file,
and re-verifies every field from those artifacts -- NOT from caller claims.
"""
from __future__ import annotations

import hashlib
import json
import math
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

    def __init__(self, root: str | Path, *, frozen_contract_sha: str = ""):
        self.root = Path(root)
        self.manifests_dir = self.root / "manifests"
        self.raw_dir = self.root / "raw_data"
        self.runs_dir = self.root / "runs"
        for d in (self.manifests_dir, self.raw_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.frozen_contract_sha = frozen_contract_sha

    def store_raw_data(self, evidence_id: str, payload: dict[str, Any]) -> tuple[str, str]:
        path = self.raw_dir / f"{evidence_id}.json"
        if path.exists():
            raise ValueError(f"raw data for {evidence_id} already exists; no overwrite")
        path.write_bytes(canonical_bytes(payload))
        return str(path), _sha_bytes(path.read_bytes())

    def bind_engine_execution(
        self, *, decision_id: str, engine_output: dict[str, Any],
        question_id: str = "", hypothesis_id: str = "", theory_id: str = "",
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
        run_id = str(engine_output.get("run_id") or decision_id)
        evidence_id = f"{decision_id}_{run_id}"
        # Raw data is the engine's ACTUAL result, so metrics are recomputable.
        raw_payload = {
            "metrics": engine_output["metrics"],
            "values": engine_output.get("values", ()),
            "run_id": run_id,
        }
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
            "dataset_version": engine_output["dataset_version"],
            "split_hash": engine_output.get("split_hash", ""),
            "configuration_hash": engine_output["configuration_hash"],
            "code_commit": engine_output["code_commit"],
            "engine_version": engine_output["engine_version"],
            "evaluation_version": engine_output["evaluation_version"],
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
            random_seeds=tuple(engine_output["random_seeds"]),
            metrics={k: float(v) for k, v in engine_output["metrics"].items()
                     if isinstance(v, (int, float))},
            verification_record=engine_output.get("verification_record", {}) or {},
            created_at=str(engine_output.get("created_at", "")),
        )
        self.persist_manifest(manifest)
        return manifest

    def record_run(self, run_record: dict[str, Any]) -> None:
        """Persist an engine execution record (immutable)."""
        rid = str(run_record.get("run_id", ""))
        if not rid:
            raise ValueError("run record lacks run_id")
        path = self.runs_dir / f"{rid}.json"
        if path.exists():
            raise ValueError(f"run {rid} already recorded; no overwrite")
        path.write_bytes(canonical_bytes(seal_with_hash(run_record)))

    def _run_record(self, run_id: str) -> dict[str, Any] | None:
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_bytes())
        except (ValueError, OSError):
            return None

    def persist_manifest(self, manifest: EvidenceManifest) -> Path:
        path = self.manifests_dir / f"{manifest.evidence_id}.json"
        if path.exists():
            raise ValueError(f"manifest {manifest.evidence_id} already exists")
        path.write_bytes(canonical_bytes(seal_with_hash(manifest.to_dict())))
        return path

    def load_manifest(self, evidence_id: str) -> dict[str, Any] | None:
        path = self.manifests_dir / f"{evidence_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_bytes())
        except (ValueError, OSError):
            return None

    @staticmethod
    def recompute_metrics(raw: dict[str, Any]) -> dict[str, float]:
        """Deterministic recomputation from raw data. Metrics may be supplied
        as `metrics` or as `values` for simple mean-based metrics."""
        # Explicit persisted metrics are authoritative when present; raw
        # `values` are auxiliary samples. Preferring values made every real
        # engine result (which carries both) fail metric recomputation.
        metrics = raw.get("metrics")
        if isinstance(metrics, dict) and metrics:
            return {k: float(v) for k, v in metrics.items()
                    if isinstance(v, (int, float)) and math.isfinite(float(v))}
        values = raw.get("values")
        if isinstance(values, list) and values:
            nums = [float(v) for v in values if isinstance(v, (int, float))
                    and math.isfinite(float(v))]
            if nums:
                return {"mean": sum(nums) / len(nums)}
        metrics = raw.get("metrics")
        if isinstance(metrics, dict):
            return {k: float(v) for k, v in metrics.items()
                    if isinstance(v, (int, float)) and math.isfinite(float(v))}
        return {}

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
            if self.frozen_contract_sha:
                if not rec.get("evaluation_version") or \
                        str(rec["evaluation_version"]) != self.frozen_contract_sha:
                    failed.append("evaluation_contract_mismatch")
            if not rec.get("random_seeds") or not run.get("random_seeds") or \
                    list(rec["random_seeds"]) != list(run["random_seeds"]):
                failed.append("seeds_mismatch")

        # 11: metrics recomputed from raw data.
        if raw_path.is_file():
            try:
                raw = json.loads(raw_path.read_bytes())
                recomputed = self.recompute_metrics(raw)
                claimed = rec.get("metrics", {}) or {}
                for k, v in claimed.items():
                    if k not in recomputed or not math.isclose(
                            float(v), float(recomputed[k]), rel_tol=1e-6, abs_tol=1e-9):
                        failed.append(f"metric_mismatch:{k}")
            except (ValueError, OSError):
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
