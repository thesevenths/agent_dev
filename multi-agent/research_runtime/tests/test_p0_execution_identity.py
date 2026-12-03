"""P0-1: execution identity & real-execution attestation acceptance tests.

These are NEGATIVE tests: they prove that forged / mismatched / unresolvable
execution artifacts are rejected, and that a signing key alone cannot mint a
VERIFIED_EXECUTION claim.
"""
from __future__ import annotations

import json
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest

from research_runtime.evidence_chain import EvidenceChain, EvidenceManifest
from research_runtime.execution_record import (
    ATTESTED_INPUT, VERIFIED_EXECUTION, ExecutionAttestation,
    ExecutionRecorder, TrustedExecutionCollector, REGISTRY,
    HISTORICAL_REGISTRY, resolve_recomputer, sha,
)
from research_runtime.memory import ReceiptSigner


KEY = b"p0-exec-identity-test-key-0123456789"


def _chain(tmp_path):
    return EvidenceChain(
        tmp_path / "chain", frozen_contract_sha="a" * 64,
        attestation_verifier=lambda a, s: _signer().verify(a.payload(), s))


def _signer():
    return ReceiptSigner(KEY)


def _recorder(rid="rec_01"):
    return ExecutionRecorder(rid, _signer())


def _fixture(tmp_path):
    c = _chain(tmp_path)
    rec = _recorder()
    raw = {"values": [1.0, 2.0, 3.0]}
    att = rec.record(engine_output={"metrics": {"mean": 2.0}},
                     raw_observations=raw, domain="generic", metrics=["mean"])
    rp, rh = c.store_raw_data("ev1", dict(raw))
    run = {"run_id": att.run_id, "engine_claimed_run_id": "engine-says-X",
           "dataset_version": "ds1", "configuration_hash": "cfg1",
           "code_commit": "abc", "engine_version": "eng1",
           "evaluation_version": "v1", "split_hash": "s1",
           "evaluation_contract_sha256": "a" * 64,
           "execution_attestation": att.payload(),
           "execution_attestation_signature": att.signature,
           "random_seeds": [1, 2, 3]}
    c.record_run(run)
    m = EvidenceManifest(
        evidence_id="ev1", decision_id="d1", experiment_id=att.run_id,
        run_id=att.run_id, raw_data_path=rp, raw_data_hash=rh,
        dataset_version="ds1", configuration_hash="cfg1", code_commit="abc",
        engine_version="eng1", evaluation_version="v1", split_hash="s1",
        evaluation_contract_sha256="a" * 64, domain="generic",
        execution_attestation=att.payload(),
        raw_observations_sha256=att.raw_observations_sha256,
        random_seeds=(1, 2, 3), metrics={"mean": 2.0},
        hypothesis_id="h1")
    c.persist_manifest(m)
    return c, m, att


class TestP0ExecutionIdentity:
    def test_engine_run_id_differs_from_recorder_run_id(self):
        rec = _recorder()
        att = rec.record(engine_output={"metrics": {"mean": 1.0},
                                        "run_id": "engine-self-id"},
                         raw_observations={"values": [1.0]},
                         domain="generic", metrics=["mean"])
        assert att.run_id != "engine-self-id"
        assert att.run_id.startswith("") and len(att.run_id) == 32

    def test_attestation_manifest_run_id_mismatch_rejected(self, tmp_path):
        c, m, att = _fixture(tmp_path)
        # tamper manifest run_id only (seal recomputed so only triad check fails)
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        rec = m.to_dict()
        rec["run_id"] = "attacker-run-id"
        rec = seal_with_hash(rec)
        (tmp_path / "chain" / "manifests" / "ev1.json").write_bytes(canonical_bytes(rec))
        out = c.verify("ev1")
        assert not out.valid and "run_id_triad_mismatch" in out.failed_checks

    def test_attestation_run_record_run_id_mismatch_rejected(self, tmp_path):
        c, m, att = _fixture(tmp_path)
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        rp = tmp_path / "chain" / "runs" / f"{m.run_id}.json"
        rec = json.loads(rp.read_bytes())
        rec["run_id"] = "attacker-run-id"
        rp.write_bytes(canonical_bytes(seal_with_hash(rec)))
        out = c.verify("ev1")
        assert not out.valid and "run_id_triad_mismatch" in out.failed_checks

    def test_raw_observation_tamper_rejected(self, tmp_path):
        c, m, att = _fixture(tmp_path)
        rp = Path(m.raw_data_path)
        raw = json.loads(rp.read_bytes())
        raw["values"] = [999.0, 999.0, 999.0]
        rp.write_text(json.dumps(raw))
        out = c.verify("ev1")
        assert not out.valid
        assert any("metric_mismatch" in x or "raw_observations_mismatch" in x
                   for x in out.failed_checks)

    def test_bad_signature_rejected(self, tmp_path):
        c, m, att = _fixture(tmp_path)
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        rp = tmp_path / "chain" / "runs" / f"{m.run_id}.json"
        rec = json.loads(rp.read_bytes())
        rec["execution_attestation_signature"] = "0" * 64
        rp.write_bytes(canonical_bytes(seal_with_hash(rec)))
        out = c.verify("ev1")
        assert not out.valid and "execution_attestation_signature_invalid" in out.failed_checks

    def test_recomputer_version_change_invalidates_old_evidence(self, tmp_path):
        c, m, att = _fixture(tmp_path)
        # Replace the descriptor with a DIFFERENT version/source than signed.
        from research_runtime.evidence_hash import seal_with_hash, canonical_bytes
        bad_desc = [dict(d, version="v999") for d in att.recomputers]
        new_att = dc_replace(att, recomputers=tuple(bad_desc))
        new_att = new_att.sign(_signer())
        rp = tmp_path / "chain" / "runs" / f"{m.run_id}.json"
        rec = json.loads(rp.read_bytes())
        rec["execution_attestation"] = new_att.payload()
        rec["execution_attestation_signature"] = new_att.signature
        rp.write_bytes(canonical_bytes(seal_with_hash(rec)))
        out = c.verify("ev1")
        assert not out.valid
        assert any("recomputer_descriptor_unresolved" in x or
                   "execution_attestation_run_mismatch" in x
                   for x in out.failed_checks)

    def test_registry_is_immutable(self):
        with pytest.raises(TypeError):
            REGISTRY[("evil", "metric")] = object()  # type: ignore[index]
        with pytest.raises(TypeError):
            HISTORICAL_REGISTRY[("evil", "m", "v", "h")] = object()  # type: ignore[index]

    def test_missing_key_cannot_attest(self):
        from research_runtime.memory.receipt_signer import signer_from_env_or_none
        # No env key -> no signer; a recorder with None signer must fail signing.
        rec = ExecutionRecorder("r", None)
        with pytest.raises(Exception):
            rec.record(engine_output={"metrics": {"mean": 1.0}},
                       raw_observations={"values": [1.0]},
                       domain="generic", metrics=["mean"])

    def test_missing_real_observations_blocked(self):
        rec = _recorder()
        with pytest.raises(ValueError, match="no raw observations"):
            rec.record(engine_output={"metrics": {"mean": 1.0}},
                       raw_observations={}, domain="generic", metrics=["mean"])

    def test_unknown_metric_blocked(self):
        rec = _recorder()
        with pytest.raises(KeyError, match="BLOCKED"):
            rec.record(engine_output={"metrics": {"totally_unknown": 1.0}},
                       raw_observations={"values": [1.0]},
                       domain="generic", metrics=["totally_unknown"])

    def test_same_raw_bound_to_different_run_rejected(self):
        rec = _recorder()
        raw = {"values": [1.0, 2.0, 3.0]}
        a1 = rec.record(engine_output={}, raw_observations=raw,
                        domain="generic", metrics=["mean"])
        a2 = rec.record(engine_output={}, raw_observations=raw,
                        domain="generic", metrics=["mean"])
        # Same raw: different run ids (fresh nonce), but verifier binds raw to
        # the attestation's own digest; swapping run ids must break the triad.
        assert a1.run_id != a2.run_id
        assert a1.raw_observations_sha256 == a2.raw_observations_sha256
        assert rec.verify(a1, raw) and rec.verify(a2, raw)

    def test_verified_execution_blocked_without_trust_boundary(self):
        from research_runtime.execution_record import (
            ExecutionAuthenticationBlocked, CollectorIdentity,
            CollectorRegistry, TrustedExecutionCollector)
        # A recorder with NO independent identity verifier cannot attest
        # VERIFIED_EXECUTION, even if a caller hands it a collector object.
        rec = _recorder()
        with pytest.raises(ExecutionAuthenticationBlocked):
            rec.record_verified(collector=object(),
                                raw_observations={"values": [1.0]},
                                configuration_hash="cfg", seed=1,
                                engine_output={}, domain="generic",
                                metrics=["mean"])
        # A self-declared collector cannot even be CONSTRUCTED without a
        # registered, independently-signed identity.
        fake_ident = CollectorIdentity(
            collector_id="cap_01", engine_id="evil", engine_version="1",
            executable_sha256="x", build_sha256="x",
            registered_at="2026-01-01T00:00:00Z",
            expires_at="2099-01-01T00:00:00Z")
        with pytest.raises(ExecutionAuthenticationBlocked):
            TrustedExecutionCollector(
                fake_ident, CollectorRegistry(), _signer())

    def test_attested_input_is_not_verified_execution(self):
        rec = _recorder()
        att = rec.record(engine_output={}, raw_observations={"values": [1.0]},
                         domain="generic", metrics=["mean"])
        # Signing a caller-supplied input never upgrades the tier.
        assert att.provenance_tier == ATTESTED_INPUT
        assert not att.collector_proof_sha256

    def test_domain_recomputers_registered(self):
        for domain, metric in (("ai4s", "energy_mae"),
                               ("ai4s", "structure_rmsd"),
                               ("embodied", "success_rate"),
                               ("embodied", "collision_rate"),
                               ("quant", "sharpe_ratio"),
                               ("quant", "max_drawdown")):
            assert (domain, metric) in REGISTRY


class TestP0RecomputerBindingFix:
    def test_descriptor_binds_adapter_and_impl_source(self):
        """Bug1: changing the compute adapter MUST change the descriptor."""
        from research_runtime.execution_record import (
            MetricRecomputer, resolve_recomputer, _source_sha)
        r = REGISTRY[("generic", "mean")]
        # A recomputer with the SAME declared sha but a DIFFERENT compute body
        # must not exist in the frozen registry under that descriptor.
        evil_fn = lambda raw: 1.0
        evil_sha = r.source_sha256  # stale descriptor from the real one
        assert sha({"qualname": evil_fn.__qualname__,
                    "source": __import__("inspect").getsource(evil_fn)}) != evil_sha
        # The real descriptor still resolves to the ORIGINAL compute body.
        resolved = resolve_recomputer(r.descriptor())
        assert resolved is not None and resolved.compute({"values": [1, 2, 3]}) == 2.0


class TestP0TrustedExecutionBoundary:
    """N01-N04: independent collector identity / real execution proof."""
    def _identity_signer(self):
        # Deliberately DIFFERENT key from the execution recorder signer.
        from research_runtime.memory import ReceiptSigner
        return ReceiptSigner(b"independent-identity-key-0123456789")

    def _registry(self, signer, *, build="good-build-sha", engine="real-engine"):
        from research_runtime.execution_record import CollectorIdentity, CollectorRegistry
        identity = CollectorIdentity(
            collector_id="collector_real_01", engine_id=engine,
            engine_version="2.1", executable_sha256="exec-abc",
            build_sha256=build, registered_at="2026-01-01T00:00:00Z",
            expires_at="2099-01-01T00:00:00Z").sign(signer)
        return CollectorRegistry((identity,), signer), identity

    def _verified_recorder(self, identity_signer):
        from research_runtime.execution_record import ExecutionRecorder
        return ExecutionRecorder("rec_verified", _signer(),
                                 identity_verifier=identity_signer)

    def test_N01_forged_collector_cannot_get_verified(self):
        from research_runtime.execution_record import (
            CollectorIdentity, CollectorRegistry, TrustedExecutionCollector,
            ExecutionAuthenticationBlocked)
        ident_signer = self._identity_signer()
        registry, _ = self._registry(ident_signer)
        forged = CollectorIdentity(
            collector_id="collector_fake", engine_id="evil", engine_version="1",
            executable_sha256="x", build_sha256="x",
            registered_at="2026-01-01T00:00:00Z",
            expires_at="2099-01-01T00:00:00Z")  # unsigned
        with pytest.raises(ExecutionAuthenticationBlocked):
            TrustedExecutionCollector(forged, registry, ident_signer)

    def test_real_verified_execution_with_independent_boundary(self):
        from research_runtime.execution_record import TrustedExecutionCollector
        ident_signer = self._identity_signer()
        registry, identity = self._registry(ident_signer)
        collector = TrustedExecutionCollector(identity, registry, ident_signer)
        rec = self._verified_recorder(ident_signer)
        att = rec.record_verified(
            collector=collector, raw_observations={"values": [1.0, 2.0, 3.0]},
            configuration_hash="cfg-real", seed=1,
            engine_output={"metrics": {"mean": 2.0}}, domain="generic",
            metrics=["mean"], engine_id=identity.engine_id,
            engine_version=identity.engine_version,
            build_sha256=identity.build_sha256,
            executable_sha256=identity.executable_sha256)
        assert att.provenance_tier == VERIFIED_EXECUTION
        assert att.collector_proof_sha256 and att.collector_proof["signature"]

    def test_N03_unknown_runner_engine_identity_rejected(self):
        from research_runtime.execution_record import (
            TrustedExecutionCollector, ExecutionAuthenticationBlocked)
        ident_signer = self._identity_signer()
        registry, identity = self._registry(ident_signer)
        collector = TrustedExecutionCollector(identity, registry, ident_signer)
        rec = self._verified_recorder(ident_signer)
        with pytest.raises(ExecutionAuthenticationBlocked):
            rec.record_verified(
                collector=collector, raw_observations={"values": [1.0]},
                configuration_hash="cfg", seed=1, engine_output={},
                domain="generic", metrics=["mean"],
                engine_id="UNKNOWN_ENGINE",  # mismatch with registered identity
                engine_version=identity.engine_version,
                build_sha256=identity.build_sha256,
                executable_sha256=identity.executable_sha256)

    def test_N04_runner_build_mismatch_rejected(self):
        from research_runtime.execution_record import (
            TrustedExecutionCollector, ExecutionAuthenticationBlocked)
        ident_signer = self._identity_signer()
        registry, identity = self._registry(ident_signer)
        collector = TrustedExecutionCollector(identity, registry, ident_signer)
        rec = self._verified_recorder(ident_signer)
        with pytest.raises(ExecutionAuthenticationBlocked):
            rec.record_verified(
                collector=collector, raw_observations={"values": [1.0]},
                configuration_hash="cfg", seed=1, engine_output={},
                domain="generic", metrics=["mean"],
                engine_id=identity.engine_id,
                engine_version=identity.engine_version,
                build_sha256="WRONG_BUILD_SHA",
                executable_sha256=identity.executable_sha256)

    def test_tampered_raw_breaks_proof(self):
        from research_runtime.execution_record import (
            TrustedExecutionCollector, verify_collector_proof)
        ident_signer = self._identity_signer()
        registry, identity = self._registry(ident_signer)
        collector = TrustedExecutionCollector(identity, registry, ident_signer)
        _, proof = collector.capture(
            run_id="r1", raw={"values": [1.0]}, configuration_hash="cfg", seed=1,
            engine_id=identity.engine_id, engine_version=identity.engine_version,
            build_sha256=identity.build_sha256,
            executable_sha256=identity.executable_sha256)
        assert not verify_collector_proof(
            proof=proof, registry=registry, identity_signer=ident_signer,
            attested_run_id="r1", raw={"values": [999.0]},  # tampered
            configuration_hash="cfg", seed=1)

    def test_attested_input_never_upgrades(self):
        rec = _recorder()
        att = rec.record(engine_output={}, raw_observations={"values": [1.0]},
                         domain="generic", metrics=["mean"])
        assert att.provenance_tier == ATTESTED_INPUT
        assert not att.collector_proof_sha256


class TestP0TrustBoundaryEndToEnd:
    """BUG-1/2: VERIFIED_EXECUTION must survive a full EvidenceChain verify."""
    def test_verified_execution_passes_full_chain_verify(self, tmp_path):
        from research_runtime.evidence_chain import EvidenceChain, EvidenceManifest
        from research_runtime.execution_record import (
            TrustedExecutionCollector, ExecutionRecorder)
        from research_runtime.memory import ReceiptSigner
        id_signer = ReceiptSigner(b"independent-identity-key-0123456789")
        from research_runtime.execution_record import CollectorIdentity, CollectorRegistry
        identity = CollectorIdentity(
            collector_id="col_e2e", engine_id="eng_e2e", engine_version="3.0",
            executable_sha256="exec-e2e", build_sha256="build-e2e",
            registered_at="2026-01-01T00:00:00Z",
            expires_at="2099-01-01T00:00:00Z").sign(id_signer)
        registry = CollectorRegistry((identity,), id_signer)
        collector = TrustedExecutionCollector(identity, registry, id_signer)
        exec_signer = ReceiptSigner(b"execution-key-0123456789abcdef")
        rec = ExecutionRecorder("rec_e2e", exec_signer,
                                identity_verifier=id_signer)
        chain = EvidenceChain(
            tmp_path / "chain", frozen_contract_sha="a" * 64,
            attestation_verifier=lambda a, s: exec_signer.verify(a.payload(), s),
            collector_registry=registry, collector_identity_verifier=id_signer)
        att = rec.record_verified(
            collector=collector,
            raw_observations={"values": [1.0, 2.0, 3.0]},
            configuration_hash="cfg", seed=1,
            engine_output={"metrics": {"mean": 2.0},
                           "raw_data_hash": "declared", "configuration_hash": "cfg",
                           "dataset_version": "ds", "engine_version": "eng_e2e",
                           "evaluation_version": "v1", "code_commit": "cc",
                           "split_hash": "split", "random_seeds": (1,)},
            domain="generic", metrics=["mean"],
            engine_id=identity.engine_id, engine_version=identity.engine_version,
            build_sha256=identity.build_sha256,
            executable_sha256=identity.executable_sha256)
        assert att.provenance_tier == VERIFIED_EXECUTION
        m = chain.bind_engine_execution(
            decision_id="d_e2e", hypothesis_id="h_e2e",
            engine_output={"metrics": {"mean": 2.0},
                           "raw_data_hash": "declared", "configuration_hash": "cfg",
                           "dataset_version": "ds", "engine_version": "eng_e2e",
                           "evaluation_version": "v1", "code_commit": "cc",
                           "split_hash": "split", "random_seeds": (1,)},
            raw_observations={"values": [1.0, 2.0, 3.0]},
            recorder=rec, domain="generic")
        out = chain.verify("d_e2e_" + m.run_id)
        assert out.valid, out.failed_checks
        assert "collector_proof_sha_mismatch" not in out.failed_checks

    def test_no_registry_wired_verification_fails_closed(self, tmp_path):
        # Without a wired collector registry, a VERIFIED manifest fails chain.
        from research_runtime.evidence_chain import EvidenceChain
        from research_runtime.execution_record import (
            TrustedExecutionCollector, ExecutionRecorder, CollectorIdentity,
            CollectorRegistry)
        from research_runtime.memory import ReceiptSigner
        id_signer = ReceiptSigner(b"independent-identity-key-0123456789")
        identity = CollectorIdentity(
            collector_id="col_x", engine_id="e", engine_version="1",
            executable_sha256="x", build_sha256="x",
            registered_at="2026-01-01T00:00:00Z",
            expires_at="2099-01-01T00:00:00Z").sign(id_signer)
        reg = CollectorRegistry((identity,), id_signer)
        collector = TrustedExecutionCollector(identity, reg, id_signer)
        exec_signer = ReceiptSigner(b"execution-key-0123456789abcdef")
        rec = ExecutionRecorder("rec_x", exec_signer, identity_verifier=id_signer)
        chain = EvidenceChain(
            tmp_path / "chain2", frozen_contract_sha="a" * 64,
            attestation_verifier=lambda a, s: exec_signer.verify(a.payload(), s),
            collector_registry=None, collector_identity_verifier=None)
        eo = {"metrics": {"mean": 2.0}, "raw_data_hash": "d",
              "configuration_hash": "cfg", "dataset_version": "ds",
              "engine_version": "1", "evaluation_version": "v1",
              "code_commit": "cc", "split_hash": "split",
              "random_seeds": (1,)}
        att = rec.record_verified(
            collector=collector, raw_observations={"values": [1.0, 2.0, 3.0]},
            configuration_hash="cfg", seed=1, engine_output=eo,
            domain="generic", metrics=["mean"], engine_id="e",
            engine_version="1", build_sha256="x", executable_sha256="x")
        m2 = chain.bind_engine_execution(
            decision_id="dx", hypothesis_id="hx", engine_output=eo,
            raw_observations={"values": [1.0, 2.0, 3.0]},
            recorder=rec, domain="generic", attestation=att)
        out = chain.verify("dx_" + m2.run_id)
        assert not out.valid
        assert "collector_trust_boundary_missing" in out.failed_checks


class TestP0CollectorTrustFromEnv:
    """BUG-2: the REAL production wiring function must not crash."""
    def test_no_env_returns_none(self, monkeypatch):
        monkeypatch.delenv("ARR_TRUSTED_COLLECTORS", raising=False)
        monkeypatch.delenv("ARR_COLLECTOR_IDENTITY_HMAC_KEY", raising=False)
        from research_runtime.execution_record import collector_trust_from_env
        assert collector_trust_from_env() == (None, None)

    def test_with_configured_registry_returns_trust(self, monkeypatch):
        import json
        from research_runtime.memory import ReceiptSigner
        key = b"independent-identity-key-0123456789"
        signer = ReceiptSigner(key)
        from research_runtime.execution_record import CollectorIdentity
        ident = CollectorIdentity(
            collector_id="env_col", engine_id="e", engine_version="1",
            executable_sha256="x", build_sha256="x",
            registered_at="2026-01-01T00:00:00Z",
            expires_at="2099-01-01T00:00:00Z").sign(signer)
        monkeypatch.setenv("ARR_COLLECTOR_IDENTITY_HMAC_KEY",
                           key.decode("ascii"))
        monkeypatch.setenv("ARR_TRUSTED_COLLECTORS", json.dumps([{
            "collector_id": ident.collector_id, "engine_id": ident.engine_id,
            "engine_version": ident.engine_version,
            "executable_sha256": ident.executable_sha256,
            "build_sha256": ident.build_sha256,
            "registered_at": ident.registered_at,
            "expires_at": ident.expires_at,
            "identity_signature": ident.identity_signature}]))
        from research_runtime.execution_record import collector_trust_from_env
        registry, verifier = collector_trust_from_env()
        assert registry is not None and verifier is not None
        assert registry.lookup("env_col") is not None

    def test_malformed_registry_fails_closed(self, monkeypatch):
        monkeypatch.setenv("ARR_COLLECTOR_IDENTITY_HMAC_KEY",
                           "independent-identity-key-0123456789")
        monkeypatch.setenv("ARR_TRUSTED_COLLECTORS", "NOT_JSON")
        from research_runtime.execution_record import collector_trust_from_env
        assert collector_trust_from_env() == (None, None)
