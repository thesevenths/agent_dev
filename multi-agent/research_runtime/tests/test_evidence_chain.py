"""P0-E: evidence chain verification and tampering fail-closed tests."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from research_runtime.evidence_chain import EvidenceChain, EvidenceManifest


def _chain(tmp_path, contract="contract_v1"):
    return EvidenceChain(tmp_path / "chain", frozen_contract_sha=contract)


def _fixture(tmp_path):
    c = _chain(tmp_path)
    raw_path, raw_hash = c.store_raw_data("ev1", {"values": [1.0, 2.0, 3.0]})
    run = {
        "run_id": "run1", "dataset_version": "ds1", "configuration_hash": "cfg1",
        "code_commit": "abc", "engine_version": "eng1",
        "evaluation_version": "contract_v1", "split_hash": "split1",
        "random_seeds": [1, 2],
    }
    c.record_run(run)
    m = EvidenceManifest(
        evidence_id="ev1", decision_id="dec1", question_id="q1",
        hypothesis_id="h1", theory_id="t1", experiment_id="exp1", run_id="run1",
        raw_data_path=raw_path, raw_data_hash=raw_hash,
        dataset_id="ds", dataset_version="ds1", split_hash="split1",
        configuration_hash="cfg1", code_commit="abc", engine_version="eng1",
        evaluation_version="contract_v1", random_seeds=(1, 2),
        metrics={"mean": 2.0}, created_at="2026-01-01T00:00:00Z",
    )
    c.persist_manifest(m)
    return c, m


class TestEvidenceChain:
    def test_full_chain_verifies(self, tmp_path):
        c, m = _fixture(tmp_path)
        result = c.verify("ev1")
        assert result.valid, result.failed_checks
        assert c.recompute_metrics({"values": [1, 2, 3]}) == {"mean": 2.0}

    def test_missing_manifest_fails(self, tmp_path):
        c, _ = _fixture(tmp_path)
        assert not c.verify("missing").valid

    @pytest.mark.parametrize("field,bad", [
        ("dataset_version", "ds_TAMPERED"),
        ("configuration_hash", "cfg_TAMPERED"),
        ("code_commit", "commit_TAMPERED"),
        ("run_id", "run_TAMPERED"),
        ("evaluation_version", "contract_TAMPERED"),
    ])
    def test_manifest_tampering_fails_closed(self, tmp_path, field, bad):
        c, m = _fixture(tmp_path)
        altered = replace(m, **{field: bad})
        c.manifests_dir.joinpath("ev1.json").write_bytes(
            __import__("research_runtime.evidence_hash", fromlist=["canonical_bytes","seal_with_hash"]).canonical_bytes(
                __import__("research_runtime.evidence_hash", fromlist=["canonical_bytes","seal_with_hash"]).seal_with_hash(altered.to_dict())))
        result = c.verify("ev1")
        assert not result.valid
        assert any("mismatch" in f or "missing" in f for f in result.failed_checks)

    def test_raw_data_tampering_detected(self, tmp_path):
        c, m = _fixture(tmp_path)
        path = tmp_path / "chain" / "raw_data" / "ev1.json"
        path.write_text(json.dumps({"values": [9, 9, 9]}), encoding="utf-8")
        result = c.verify("ev1")
        assert not result.valid
        assert "raw_data_hash_mismatch" in result.failed_checks

    def test_metric_tampering_detected(self, tmp_path):
        c, m = _fixture(tmp_path)
        altered = replace(m, metrics={"mean": 99.0})
        c.manifests_dir.joinpath("ev1.json").write_bytes(
            __import__("research_runtime.evidence_hash", fromlist=["canonical_bytes","seal_with_hash"]).canonical_bytes(
                __import__("research_runtime.evidence_hash", fromlist=["canonical_bytes","seal_with_hash"]).seal_with_hash(altered.to_dict())))
        result = c.verify("ev1")
        assert not result.valid
        assert any("metric_mismatch" in f for f in result.failed_checks)

    def test_missing_run_record_fails(self, tmp_path):
        c, m = _fixture(tmp_path)
        (tmp_path / "chain" / "runs" / "run1.json").unlink()
        result = c.verify("ev1")
        assert not result.valid
        assert "run_record_missing" in result.failed_checks

    def test_broken_finding_link_fails(self, tmp_path):
        c, m = _fixture(tmp_path)
        altered = replace(m, hypothesis_id="")
        c.manifests_dir.joinpath("ev1.json").write_bytes(
            __import__("research_runtime.evidence_hash", fromlist=["canonical_bytes","seal_with_hash"]).canonical_bytes(
                __import__("research_runtime.evidence_hash", fromlist=["canonical_bytes","seal_with_hash"]).seal_with_hash(altered.to_dict())))
        result = c.verify("ev1")
        assert not result.valid
        assert "missing_hypothesis_id" in result.failed_checks

    def test_verifier_callable_integrates_with_validator(self, tmp_path):
        from research_runtime.memory import EvidenceValidator
        from research_runtime.memory.evidence_memory import ExperimentFact
        c, m = _fixture(tmp_path)
        validator = EvidenceValidator(c.verifier())
        fact = ExperimentFact(
            experiment_id="exp1", evidence_sha256="ev1",
            raw_data_hash=m.raw_data_hash,
            configuration_hash="cfg1", dataset_version="ds1",
            engine_version="eng1", evaluation_version="contract_v1",
            code_commit="abc", random_seeds=(1, 2), metrics={"mean": 2.0},
            uncertainty={"mean": 0.1},
        )
        ok, reason = c.verifier()(fact, "SUPPORTED")
        assert ok, reason
