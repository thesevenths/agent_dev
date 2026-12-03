"""Research memory tests: provenance gating, no fake VERIFIED, conflicts, versions."""
from __future__ import annotations

import json

from research_runtime.memory.tests._receipt_fixture import commit_supported, test_signer

import pytest

from research_runtime.memory.tests import _receipt_fixture as fx
from research_runtime.memory.receipt_signer import _canonical_digest
from research_runtime.memory import (
    EVIDENCE_ENTITY_KINDS,
    KNOWLEDGE_STATES,
    EvidenceProvenance,
    KnowledgeItem,
    ResearchMemoryStore,
)


def _prov(complete=True) -> EvidenceProvenance:
    return EvidenceProvenance(
        evidence_id="ev1", experiment_id="exp1",
        raw_data_hash="hash" if complete else "",
        configuration_hash="cfg" if complete else "",
        evaluation_version="eval_v1" if complete else "",
        random_seeds=(1, 2, 3),
        metrics={"mse": 0.1},
    )


def _receipt(item_id="k1", state="SUPPORTED"):
    """A well-formed bound ValidationReceipt fixture (64-hex fields)."""
    return {
        "item_id": item_id, "target_state": state,
        "manifest_sha256": "a" * 64, "validation_rule_sha256": "b" * 64,
        "verifier_id": "EvidenceValidator", "fact_sha256": "c" * 64,
    }


class TestProvenance:
    def test_complete_chain(self):
        assert _prov().complete
        assert not _prov(complete=False).complete

    def test_full_provenance_fields_declared(self):
        p = _prov()
        d = p.model_dump()
        for f in ("evidence_id", "hypothesis_id", "raw_data_hash",
                  "code_commit", "dataset_version", "configuration_hash",
                  "random_seeds", "engine_version", "evaluation_version",
                  "metrics", "uncertainty", "replication_status",
                  "counterexamples", "applicability_conditions"):
            assert f in d


class TestKnowledgeStatus:
    def test_no_verified_state_exists(self):
        assert "VERIFIED" not in KNOWLEDGE_STATES
        assert len(KNOWLEDGE_STATES) == 8

    def test_no_direct_promotion_without_bound_receipt(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "promote.jsonl")
        with pytest.raises(ValueError, match="cannot be written via add"):
            store.add(KnowledgeItem(
                item_id="k1", entity_kind="ScientificFinding",
                claim="X is true", origin="LLM", state="SUPPORTED"))

    def test_experiment_origin_can_support_with_full_provenance(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "exp.jsonl")
        item = commit_supported(store, KnowledgeItem(
            item_id="k2", entity_kind="ScientificFinding",
            claim="X improved MSE by 10%", origin="EXPERIMENT",
            state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k2", "SUPPORTED"), provenance=_prov(), confidence=0.8,
            applicability=("small dataset",)))
        assert item.state == "SUPPORTED"
        # P1-7: latest() reloads from disk, so compare durable content.
        assert store.latest("k2").model_dump() == item.model_dump()

    def test_all_12_entity_kinds(self):
        assert len(EVIDENCE_ENTITY_KINDS) == 12
        for kind in ("ResearchQuestion", "Theory", "Citation", "MemoryRevision"):
            assert kind in EVIDENCE_ENTITY_KINDS


class TestMemoryBehavior:
    def test_stores_counterevidence(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        commit_supported(store, KnowledgeItem(
            item_id="k3", entity_kind="ScientificFinding",
            claim="method works", origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k3", "SUPPORTED"),
            provenance=_prov(), counterevidence=("counterexample X",)))
        items = store.retrieve(domain="generic", include_counterevidence=True)
        assert items[0].counterevidence == ("counterexample X",)
        assert store.retrieve(include_counterevidence=False) == []

    def test_weaken_creates_new_version(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        commit_supported(store, KnowledgeItem(
            item_id="k4", entity_kind="Theory", claim="theory v1",
            origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k4", "SUPPORTED"), provenance=_prov()))
        v2 = store.weaken("k4", reason="counterexample found",
                          counterevidence_id="ce1")
        assert v2.version == 2
        assert v2.state == "WEAKENED"
        assert store.latest("k4").version == 2
        assert len([x for x in store.all() if x.item_id == "k4"]) == 2

    def test_conflict_detection(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        prov = _prov()
        commit_supported(store, KnowledgeItem(
            item_id="k5", entity_kind="ScientificFinding",
            claim="method improves accuracy", domain="world_models",
            origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k5", "SUPPORTED"), provenance=prov,
            claim_structure={"variable": "accuracy", "direction": "increase",
                             "population": "world_models"}))
        commit_supported(store, KnowledgeItem(
            item_id="k6", entity_kind="ScientificFinding",
            claim="method decreases accuracy", domain="world_models",
            origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k6", "SUPPORTED"), provenance=prov,
            claim_structure={"variable": "accuracy", "direction": "decrease",
                             "population": "world_models"}))
        conflicts = store.detect_conflicts()
        assert len(conflicts) == 1
        assert conflicts[0]["resolution"] == "WEAKENED_BOTH"
        assert conflicts[0]["basis"] == "structured"

    def test_cross_domain_transfer_requires_replication(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        p = _prov()
        p.replication_status = "REPLICATED"
        commit_supported(store, KnowledgeItem(
            item_id="k7", entity_kind="ScientificFinding", claim="seeds matter",
            domain="statistics", origin="EXPERIMENT", state="REPLICATED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k7", "REPLICATED"),
            provenance=p, confidence=0.9, applicability=("small samples",)))
        commit_supported(store, KnowledgeItem(
            item_id="k8", entity_kind="ScientificFinding", claim="unreplicated thing",
            domain="physics", origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k8", "SUPPORTED"),
            provenance=_prov(), confidence=0.9, applicability=("x",)))
        candidates = store.cross_domain_transfer_candidates(from_domain="statistics")
        assert all(x.state == "REPLICATED" for x in candidates)
        assert not any(x.item_id == "k8" for x in candidates)  # SUPPORTED is not enough
        assert any(x.item_id == "k7" for x in candidates) is False  # same domain excluded




class TestAReceiptIntegrity:
    """Directive A acceptance: full-item binding, store binding, atomic nonce."""
    def _item(self, item_id="k1", claim="original claim", **kw):
        return KnowledgeItem(
            item_id=item_id, entity_kind="ScientificFinding", claim=claim,
            domain="physics", state="SUPPORTED", version=1,
            validator_evidence_sha="c" * 64, **kw)

    def _commit(self, store, item, signer=None, manifest=None, nonce=None, **ov):
        from research_runtime.memory.tests._receipt_fixture import make_receipt
        manifest = manifest if manifest is not None else {"experiment_id": "k1"}
        signer = signer or __import__(
            "research_runtime.memory.tests._receipt_fixture",
            fromlist=["test_signer"]).test_signer()
        r = make_receipt(store, item, signer=signer, manifest=manifest,
                         nonce=nonce, **ov)
        item = item.model_copy(update={"validation_receipt": r.model_dump()})
        return store.commit_promoted(
            item, signer=signer,
            manifest_resolver=lambda s: manifest if s == _canonical_digest(manifest) else None)

    def test_valid_receipt_missing_item_receipt_fails(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        # receipt exists in the caller's hands, but item carries none
        with pytest.raises(ValueError, match="no embedded receipt"):
            store.commit_promoted(self._item(), signer=fx.test_signer())

    def test_changed_claim_fails(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        item = self._item()
        r = fx.make_receipt(store, item)
        # mutate claim AFTER signing, embed receipt
        changed = item.model_copy(update={
            "claim": "TAMPERED", "validation_receipt": r.model_dump()})
        with pytest.raises(ValueError, match="promoted_item_sha256 mismatch"):
            store.commit_promoted(changed, signer=fx.test_signer())

    def test_changed_provenance_fails(self, tmp_path):
        from research_runtime.memory import EvidenceProvenance
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        item = self._item()
        r = fx.make_receipt(store, item)
        changed = item.model_copy(update={
            "provenance": EvidenceProvenance(
                evidence_id="ev1", experiment_id="exp1",
                raw_data_hash="h", code_commit="c", evaluation_version="v"),
            "validation_receipt": r.model_dump()})
        with pytest.raises(ValueError, match="promoted_item_sha256 mismatch"):
            store.commit_promoted(changed, signer=fx.test_signer())

    def test_cross_store_replay_fails(self, tmp_path):
        s1 = ResearchMemoryStore(tmp_path / "a.jsonl")
        s2 = ResearchMemoryStore(tmp_path / "b.jsonl")
        item = self._item()
        r = fx.make_receipt(s1, item)  # bound to store A
        item = item.model_copy(update={"validation_receipt": r.model_dump()})
        with pytest.raises(ValueError, match="different memory store"):
            s2.commit_promoted(item, signer=fx.test_signer())

    def test_restart_replay_fails(self, tmp_path):
        path = tmp_path / "m.jsonl"
        s1 = ResearchMemoryStore(path)
        self._commit(s1, self._item(), nonce="a" * 32)
        s2 = ResearchMemoryStore(path)  # restart
        item = self._item()
        r = fx.make_receipt(s2, item, nonce="a" * 32)
        with pytest.raises(ValueError, match="replay"):
            self._commit(s2, item, nonce="a" * 32)

    def test_failed_write_keeps_nonce_and_state(self, tmp_path, monkeypatch):
        from research_runtime.memory.tests import _receipt_fixture as fx
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        item = self._item()
        r = fx.make_receipt(store, item, nonce="b" * 32)
        item = item.model_copy(update={"validation_receipt": r.model_dump()})
        manifest = {"experiment_id": "k1"}

        def fail_write(*a, **k):
            raise OSError("disk full")
        monkeypatch.setattr("os.write", fail_write)
        with pytest.raises(OSError):
            store.commit_promoted(
                item, signer=fx.test_signer(),
                manifest_resolver=lambda s: manifest)
        # nonce NOT consumed, in-memory state NOT advanced
        assert "b" * 32 not in store._receipt_nonces
        assert len(store.all()) == 0
        monkeypatch.undo()
        # retry succeeds with same receipt
        out = store.commit_promoted(
            item, signer=fx.test_signer(),
            manifest_resolver=lambda s: manifest)
        assert out.state == "SUPPORTED"

    def test_concurrent_append_never_forks_chain(self, tmp_path):
        import concurrent.futures
        from research_runtime.memory.tests import _receipt_fixture as fx
        path = tmp_path / "m.jsonl"
        store = ResearchMemoryStore(path)
        def worker(i):
            s = ResearchMemoryStore(path)  # independent writer instance
            item = KnowledgeItem(
                item_id=f"k{i}", entity_kind="ScientificFinding",
                claim=f"c{i}", state="SUPPORTED",
                validator_evidence_sha="c" * 64)
            r = fx.make_receipt(s, item, manifest={"experiment_id": f"k{i}"})
            item = item.model_copy(update={"validation_receipt": r.model_dump()})
            s.commit_promoted(item, signer=fx.test_signer(),
                manifest_resolver=lambda x: {"experiment_id": f"k{i}"})
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(worker, range(8)))
        # reload validates the whole chain once
        reloaded = ResearchMemoryStore(path)
        assert reloaded.verify_integrity()
        assert len(reloaded.all()) == 8


class TestHApplicabilitySafeMemory:
    def _item(self, applicability, state="REPLICATED", counterevidence=()):
        return KnowledgeItem(
            item_id="k", entity_kind="ScientificFinding", claim="c",
            domain="physics", state=state, applicability=applicability,
            counterevidence=counterevidence, validator_evidence_sha="c" * 64)

    def test_empty_applicability_never_auto_passes(self):
        from research_runtime.memory.evidence_memory import applicability_verdict
        v = applicability_verdict(self._item(()), "physics data")
        assert v["verdict"] == "UNKNOWN"

    def test_single_token_overlap_does_not_authorize(self):
        from research_runtime.memory.evidence_memory import applicability_verdict
        v = applicability_verdict(self._item(("data",)), "data science")
        assert v["verdict"] == "NOT_APPLICABLE"

    def test_out_of_range_rejected(self):
        from research_runtime.memory.evidence_memory import applicability_verdict
        v = applicability_verdict(self._item(("out of range", "physics data")),
                                  "physics data")
        assert v["verdict"] == "OUT_OF_RANGE"

    def test_two_matched_conditions_required(self):
        from research_runtime.memory.evidence_memory import applicability_verdict
        item = self._item(("physics data", "small samples"))
        assert applicability_verdict(
            item, "physics data small samples")["verdict"] == "APPLICABLE"
        assert applicability_verdict(item, "physics data")["verdict"] == "NOT_APPLICABLE"

    def test_replicated_still_needs_target_verification_with_counterevidence(self):
        from research_runtime.memory.evidence_memory import applicability_verdict
        item = self._item(("physics data", "small samples"),
                          counterevidence=("counterexample X",))
        v = applicability_verdict(item, "physics data small samples")
        assert v["verdict"] == "NEEDS_TARGET_VERIFICATION"


class TestP1MemoryConsistencyAndSeeds:
    def test_refresh_from_disk_sees_other_writer(self, tmp_path):
        import json
        path = tmp_path / "m.jsonl"
        s1 = ResearchMemoryStore(path)
        s2 = ResearchMemoryStore(path)
        s1.add(KnowledgeItem(item_id="w1", entity_kind="ScientificFinding",
                             claim="written by process 1"))
        # s2 did not write it; refresh must see it
        assert all(x.item_id != "w1" for x in s2._items)
        s2.refresh_from_disk()
        assert any(x.item_id == "w1" for x in s2.all())

    def test_verify_integrity_reads_disk_not_memory(self, tmp_path):
        path = tmp_path / "m.jsonl"
        s = ResearchMemoryStore(path)
        s.add(KnowledgeItem(item_id="a", entity_kind="ScientificFinding",
                            claim="original"))
        assert s.verify_integrity()
        # tamper the durable file directly
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["claim"] = "TAMPERED"
        path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
        assert not s.verify_integrity()  # in-memory copy is still valid

    def test_duplicate_seeds_rejected(self):
        from research_runtime.memory import ExperimentFact, EvidenceMemory
        fact = ExperimentFact(
            experiment_id="e", raw_data_hash="r", configuration_hash="c",
            dataset_version="d", engine_version="g", evaluation_version="v",
            code_commit="cc", random_seeds=(1, 2, 2), uncertainty={"mse": 0.1})
        with pytest.raises(ValueError, match="duplicate random seeds"):
            EvidenceMemory._validate_seed_bindings(fact)

    def test_three_seeds_same_run_id_rejected(self):
        from research_runtime.memory import ExperimentFact, EvidenceMemory
        fact = ExperimentFact(
            experiment_id="e", raw_data_hash="r", configuration_hash="c",
            dataset_version="d", engine_version="g", evaluation_version="v",
            code_commit="cc", random_seeds=(1, 2, 3), uncertainty={"mse": 0.1},
            seed_run_ids={1: "same", 2: "same", 3: "same"})
        with pytest.raises(ValueError, match="share one run_id"):
            EvidenceMemory._validate_seed_bindings(fact)

    def test_distinct_run_ids_accepted(self):
        from research_runtime.memory import ExperimentFact, EvidenceMemory
        fact = ExperimentFact(
            experiment_id="e", raw_data_hash="r", configuration_hash="c",
            dataset_version="d", engine_version="g", evaluation_version="v",
            code_commit="cc", random_seeds=(1, 2, 3), uncertainty={"mse": 0.1},
            seed_run_ids={1: "r1", 2: "r2", 3: "r3"})
        EvidenceMemory._validate_seed_bindings(fact)  # no raise


class TestP1SeedBindingRealPath:
    def test_multiseed_without_binding_rejected_on_real_path(self, tmp_path):
        from research_runtime.memory import ExperimentFact, EvidenceMemory, ResearchMemoryStore
        from research_runtime.memory import EvidenceValidator
        mem = EvidenceMemory(ResearchMemoryStore(tmp_path / "m.jsonl"),
                             EvidenceValidator())
        fact = ExperimentFact(
            experiment_id="e", raw_data_hash="r", configuration_hash="c",
            dataset_version="d", engine_version="g", evaluation_version="v",
            code_commit="cc", random_seeds=(1, 2, 3), uncertainty={"mse": 0.1})
        with pytest.raises(ValueError, match="seed_run_ids"):
            mem.record_experiment(fact)


class TestP1SeedExecutionVerification:
    """N16-N18: seed_run_id must map to a REAL, matching execution record."""
    def _fact(self, seed_run_ids=None):
        from research_runtime.memory import ExperimentFact
        return ExperimentFact(
            experiment_id="exp1", raw_data_hash="raw1", configuration_hash="c",
            dataset_version="d", engine_version="eng1", evaluation_version="v",
            code_commit="cc", random_seeds=(1, 2, 3),
            seed_run_ids=seed_run_ids or {1: "r1", 2: "r2", 3: "r3"},
            uncertainty={"mse": 0.1})

    def _memory(self, records, tmp_path):
        from research_runtime.memory import EvidenceMemory, EvidenceValidator, ResearchMemoryStore
        return EvidenceMemory(
            ResearchMemoryStore(tmp_path / "seedexec.jsonl"),
            EvidenceValidator(), execution_verifier=lambda rid: records.get(rid))

    def _record(self, seed, **overrides):
        r = {"seed": seed, "experiment_id": "exp1", "raw_data_hash": "raw1",
             "engine_version": "eng1", "execution_attestation_valid": True,
             "raw_reverifiable": True}
        r.update(overrides)
        return r

    def test_N16_fabricated_run_id_not_verified(self, tmp_path):
        mem = self._memory({}, tmp_path)  # verifier finds no run
        r = mem.verify_seed_execution(self._fact())
        assert not r["verified"] and r["status"] == "UNVERIFIED"

    def test_N17_seed_mismatch_not_verified(self, tmp_path):
        mem = self._memory({"r1": self._record(999), "r2": self._record(2),
                            "r3": self._record(3)}, tmp_path)
        r = mem.verify_seed_execution(self._fact())
        assert not r["verified"]
        assert any("seed 1" in x for x in r["reasons"])

    def test_N18_partial_seed_evidence_not_verified(self, tmp_path):
        mem = self._memory({"r1": self._record(1), "r2": self._record(2)},
                           tmp_path)  # r3 missing
        r = mem.verify_seed_execution(self._fact())
        assert not r["verified"]

    def test_raw_hash_mismatch_not_verified(self, tmp_path):
        mem = self._memory({"r1": self._record(1, raw_data_hash="WRONG"),
                            "r2": self._record(2), "r3": self._record(3)},
                           tmp_path)
        assert not mem.verify_seed_execution(self._fact())["verified"]

    def test_invalid_attestation_not_verified(self, tmp_path):
        mem = self._memory({"r1": self._record(1, execution_attestation_valid=False),
                            "r2": self._record(2), "r3": self._record(3)},
                           tmp_path)
        assert not mem.verify_seed_execution(self._fact())["verified"]

    def test_all_seeds_verified(self, tmp_path):
        mem = self._memory({f"r{i}": self._record(i) for i in (1, 2, 3)},
                           tmp_path)
        r = mem.verify_seed_execution(self._fact())
        assert r["verified"] and r["status"] == "VERIFIED"
        assert r["checked"] == 3
