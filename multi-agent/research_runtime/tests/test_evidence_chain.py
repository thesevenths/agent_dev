"""P0-E: evidence chain verification and tampering fail-closed tests."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from research_runtime.evidence_hash import canonical_bytes
from research_runtime.evidence_chain import EvidenceChain, EvidenceManifest


def _chain(tmp_path, contract="a" * 64, verifier=None):
    return EvidenceChain(tmp_path / "chain", frozen_contract_sha=contract,
                         attestation_verifier=verifier)


def _fixture(tmp_path):
    c = _chain(tmp_path)
    from research_runtime.execution_record import ExecutionRecorder, ExecutionAttestation, sha as esha
    from research_runtime.memory import ReceiptSigner
    rec = ExecutionRecorder("test_recorder", ReceiptSigner(b"test-execution-key-0123456789"))
    raw_obs = {"values": [1.0, 2.0, 3.0]}
    att = rec.record(engine_output={"metrics": {"mean": 2.0}},
                     raw_observations=raw_obs, domain="generic", metrics=["mean"])
    raw_payload = dict(raw_obs)
    raw_path, raw_hash = c.store_raw_data("ev1", raw_payload)
    authority_run_id = att.run_id  # recorder-issued authority
    run = {
        "run_id": authority_run_id, "engine_claimed_run_id": "",
        "dataset_version": "ds1", "configuration_hash": "cfg1",
        "code_commit": "abc", "engine_version": "eng1",
        "evaluation_version": "contract_v1", "split_hash": "split1",
        "evaluation_contract_sha256": "a" * 64,
        "execution_attestation": att.payload(),
        "execution_attestation_signature": att.signature,
        "random_seeds": [1, 2],
    }
    c.record_run(run)
    m = EvidenceManifest(
        evidence_id="ev1", decision_id="dec1", question_id="q1",
        hypothesis_id="h1", theory_id="t1", experiment_id=authority_run_id,
        run_id=authority_run_id,
        raw_data_path=raw_path, raw_data_hash=raw_hash,
        dataset_id="ds", dataset_version="ds1", split_hash="split1",
        configuration_hash="cfg1", code_commit="abc", engine_version="eng1",
        evaluation_version="contract_v1", random_seeds=(1, 2),
        evaluation_contract_sha256="a" * 64,
        domain="generic", execution_attestation=att.payload(),
        raw_observations_sha256=att.raw_observations_sha256,
        metrics={"mean": 2.0}, created_at="2026-01-01T00:00:00Z",
    )
    c.persist_manifest(m)
    c.attestation_verifier = lambda a, sig: rec.signer.verify(a.payload(), sig)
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
        # recorder-issued run id, not a hardcoded engine id
        (tmp_path / "chain" / "runs" / f"{m.run_id}.json").unlink()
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


class TestP1ContractBindingAndPathSafety:
    def test_contract_mismatch_rejects_old_evidence(self, tmp_path):
        c, m = _fixture(tmp_path)
        assert c.verify("ev1").valid
        # A DIFFERENT frozen contract must invalidate old evidence.
        c2 = EvidenceChain(tmp_path / "chain", frozen_contract_sha="b" * 64)
        r = c2.verify("ev1")
        assert not r.valid
        assert "evaluation_contract_mismatch" in r.failed_checks

    def test_missing_contract_sha_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="frozen_contract_sha256"):
            EvidenceChain(tmp_path / "chain", frozen_contract_sha="")
        with pytest.raises(ValueError, match="frozen_contract_sha256"):
            EvidenceChain(tmp_path / "chain", frozen_contract_sha="short")

    def test_path_traversal_ids_rejected(self, tmp_path):
        c, _ = _fixture(tmp_path)
        for bad in ("../../outside", "/etc/passwd", "a/b", "", "..", "a\\b"):
            with pytest.raises(ValueError):
                c.store_raw_data(bad, {"x": 1})
            assert c.load_manifest(bad) is None

    def test_no_overwrite_and_symlink_rejected(self, tmp_path):
        c, m = _fixture(tmp_path)
        with pytest.raises(ValueError, match="already exists"):
            c.store_raw_data("ev1", {"other": 1})
        outside = tmp_path / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        try:
            (c.raw_dir / "link.json").symlink_to(outside)
        except OSError:
            pytest.skip("symlink creation not permitted on this platform")
        with pytest.raises(ValueError, match="already exists"):
            c.store_raw_data("link", {"x": 1})

    def test_manifest_without_contract_field_rejected(self, tmp_path):
        c, m = _fixture(tmp_path)
        # Remove the contract field from the persisted manifest -> fail closed.
        p = c.manifests_dir / "ev1.json"
        raw = json.loads(p.read_bytes())
        raw["evaluation_contract_sha256"] = ""
        p.write_bytes(canonical_bytes(raw))
        assert not c.verify("ev1").valid


class TestBExecutionAttestation:
    """Directive B: real raw observations, frozen recomputers, attestation."""
    def _recorder(self):
        from research_runtime.execution_record import ExecutionRecorder
        from research_runtime.memory import ReceiptSigner
        return ExecutionRecorder(
            "test_rec", ReceiptSigner(b"test-exec-key-0123456789abcdef"))

    def test_altered_metric_with_same_raw_detected(self):
        from research_runtime.execution_record import ExecutionRecorder
        from research_runtime.memory import ReceiptSigner
        rec = self._recorder()
        raw = {"predictions": [0.1], "targets": [0.0]}  # mse = 0.01
        att = rec.record(engine_output={"metrics": {"mse": 0.01}},
                         raw_observations=raw, domain="generic", metrics=["mse"])
        assert rec.verify(att, raw)
        from dataclasses import replace as _replace
        tampered = _replace(att, engine_declared_metrics_sha256="0" * 64)
        assert not rec.verify(tampered, raw)

    def test_altered_raw_observations_detected(self):
        rec = self._recorder()
        raw = {"predictions": [0.1], "targets": [0.0]}
        att = rec.record(engine_output={"metrics": {"mse": 0.01}},
                         raw_observations=raw, domain="generic", metrics=["mse"])
        assert not rec.verify(att, {"predictions": [0.9], "targets": [0.0]})

    def test_forged_engine_dict_cannot_mint_attestation(self):
        from research_runtime.execution_record import ExecutionAttestation
        from research_runtime.memory import ReceiptSigner
        rec = self._recorder()
        # engine supplies its own run_id / signature -- must not verify
        forged = ExecutionAttestation(
            run_id="engine_choice", recorder_id="test_rec",
            raw_observations_sha256="0" * 64,
            engine_declared_metrics_sha256="0" * 64,
            recomputers=(), nonce="x")
        forged = forged.sign(ReceiptSigner(b"wrong-key-0123456789abcdef"))
        assert not rec.verify(forged, {"predictions": [0.1], "targets": [0.0]})

    def test_missing_recomputer_is_inconclusive(self):
        from research_runtime.execution_record import ExecutionRecorder
        rec = self._recorder()
        with pytest.raises(KeyError, match="recomputer"):
            rec.record(engine_output={"metrics": {"unknown_metric": 1.0}},
                       raw_observations={"values": [1.0]}, domain="generic",
                       metrics=["unknown_metric"])

    def test_recompute_ignores_engine_metrics_field(self):
        from research_runtime.evidence_chain import EvidenceChain
        # raw.metrics says 999 but the raw values say 2.0
        out = EvidenceChain.recompute_metrics(
            {"values": [1.0, 2.0, 3.0], "metrics": {"mean": 999.0}},
            domain="generic", metrics=["mean"])
        assert out["mean"] == 2.0
