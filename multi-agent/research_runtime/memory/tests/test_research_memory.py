"""Research memory tests: provenance gating, no fake VERIFIED, conflicts, versions."""
from __future__ import annotations

import json

import pytest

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
        with pytest.raises(ValueError, match="ValidationReceipt"):
            store.add(KnowledgeItem(
                item_id="k1", entity_kind="ScientificFinding",
                claim="X is true", origin="LLM", state="SUPPORTED"))

    def test_experiment_origin_can_support_with_full_provenance(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "exp.jsonl")
        item = store.add(KnowledgeItem(
            item_id="k2", entity_kind="ScientificFinding",
            claim="X improved MSE by 10%", origin="EXPERIMENT",
            state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k2", "SUPPORTED"), provenance=_prov(), confidence=0.8,
            applicability=("small dataset",)))
        assert item.state == "SUPPORTED"
        assert store.latest("k2") is item

    def test_all_12_entity_kinds(self):
        assert len(EVIDENCE_ENTITY_KINDS) == 12
        for kind in ("ResearchQuestion", "Theory", "Citation", "MemoryRevision"):
            assert kind in EVIDENCE_ENTITY_KINDS


class TestMemoryBehavior:
    def test_stores_counterevidence(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        store.add(KnowledgeItem(
            item_id="k3", entity_kind="ScientificFinding",
            claim="method works", origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k3", "SUPPORTED"),
            provenance=_prov(), counterevidence=("counterexample X",)))
        items = store.retrieve(domain="generic", include_counterevidence=True)
        assert items[0].counterevidence == ("counterexample X",)
        assert store.retrieve(include_counterevidence=False) == []

    def test_weaken_creates_new_version(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        store.add(KnowledgeItem(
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
        store.add(KnowledgeItem(
            item_id="k5", entity_kind="ScientificFinding",
            claim="method improves accuracy", domain="world_models",
            origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k5", "SUPPORTED"), provenance=prov,
            claim_structure={"variable": "accuracy", "direction": "increase",
                             "population": "world_models"}))
        store.add(KnowledgeItem(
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
        store.add(KnowledgeItem(
            item_id="k7", entity_kind="ScientificFinding", claim="seeds matter",
            domain="statistics", origin="EXPERIMENT", state="REPLICATED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k7", "REPLICATED"),
            provenance=p, confidence=0.9, applicability=("small samples",)))
        store.add(KnowledgeItem(
            item_id="k8", entity_kind="ScientificFinding", claim="unreplicated thing",
            domain="physics", origin="EXPERIMENT", state="SUPPORTED", validator_evidence_sha="c" * 64, validation_receipt=_receipt("k8", "SUPPORTED"),
            provenance=_prov(), confidence=0.9, applicability=("x",)))
        candidates = store.cross_domain_transfer_candidates(from_domain="statistics")
        assert all(x.state == "REPLICATED" for x in candidates)
        assert not any(x.item_id == "k8" for x in candidates)  # SUPPORTED is not enough
        assert any(x.item_id == "k7" for x in candidates) is False  # same domain excluded


class TestP0BAdversarial:
    def test_arbitrary_string_credential_rejected(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        with pytest.raises(ValueError, match="ValidationReceipt"):
            store.add(KnowledgeItem(
                item_id="fake", entity_kind="ScientificFinding",
                claim="fake", state="SUPPORTED",
                validator_evidence_sha="validated"))

    def test_cross_item_receipt_reuse_rejected(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        with pytest.raises(ValueError, match="does not bind"):
            store.add(KnowledgeItem(
                item_id="OTHER_ITEM", entity_kind="ScientificFinding",
                claim="fake", state="SUPPORTED",
                validator_evidence_sha="c" * 64,
                validation_receipt=_receipt("k1", "SUPPORTED")))

    def test_tampered_history_rejected_on_reload(self, tmp_path):
        path = tmp_path / "m.jsonl"
        store = ResearchMemoryStore(path)
        store.add(KnowledgeItem(
            item_id="k1", entity_kind="ScientificFinding", claim="true",
            state="PROPOSED", origin="LLM"))
        # tamper the persisted claim
        line = json.loads(path.read_text(encoding="utf-8").strip())
        line["claim"] = "TAMPERED"
        path.write_text(json.dumps(line) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="integrity chain broken"):
            ResearchMemoryStore(path)
