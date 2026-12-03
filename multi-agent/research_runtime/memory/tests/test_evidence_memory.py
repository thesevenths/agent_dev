"""Evidence memory: facts first, trusted promotion, structured retrieval."""
from __future__ import annotations

import pytest

from research_runtime.memory import (
    BM25Retriever,
    EvidenceMemory,
    EvidenceValidator,
    ExperimentFact,
    KnowledgeItem,
    ResearchMemoryStore,
)


def _verifier(fact, target):
    """TEST DOUBLE: only accepts the fixed hash 'raw1' and non-empty commit."""
    if fact.raw_data_hash != "raw1":
        return False, "unknown raw_data_hash"
    return True, "test artifact verified"


def _resolver(vid, vr):
    """TEST DOUBLE: accepts a distinct verification id with a real result hash."""
    return bool(vid and vid != "exp1" and vr.get("result_hash")), "test replication verified"


from research_runtime.memory.receipt_signer import _canonical_digest
TEST_MANIFEST = {"experiment_id": "exp1", "metrics": {"mse": 0.01}}
TEST_MANIFEST_SHA = _canonical_digest(TEST_MANIFEST)


def _manifest_resolver(sha):
    """TEST DOUBLE: resolve a manifest whose content hashes to the receipt."""
    return TEST_MANIFEST if sha == TEST_MANIFEST_SHA else None


def _em(store, validator=None):
    """EvidenceMemory with a TEST HMAC key and manifest resolver wired."""
    from research_runtime.memory.tests._receipt_fixture import test_signer
    v = validator or EvidenceValidator(
        _verifier, signer=test_signer(), manifest_resolver=_manifest_resolver)
    return EvidenceMemory(store, v)


def _fact(**kw):
    base = dict(
        experiment_id="exp1", hypothesis_id="h1", theory_id="t1",
        raw_data_hash="raw1", evidence_sha256="exp1", manifest_sha256=TEST_MANIFEST_SHA, code_commit="abc123", dataset_version="ds1",
        configuration_hash="cfg1", engine_version="scinet1",
        evaluation_version="eval1", random_seeds=(1, 2, 3),
        seed_run_ids={1: "run1", 2: "run2", 3: "run3"},
        metrics={"mse": 0.1}, uncertainty={"mse": 0.01},
        applicability_conditions=["pendulum"],
    )
    base.update(kw)
    return ExperimentFact(**base)


def _receipt(item_id="k1", state="SUPPORTED"):
    """A well-formed bound ValidationReceipt fixture (64-hex fields)."""
    return {
        "item_id": item_id, "target_state": state,
        "manifest_sha256": "a" * 64, "validation_rule_sha256": "b" * 64,
        "verifier_id": "EvidenceValidator", "fact_sha256": "c" * 64,
    }


class TestExperimentFact:
    def test_complete_fact_enters_memory(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        item = em.record_experiment(_fact())
        assert item.entity_kind == "ExperimentResult"
        assert item.state == "UNDER_TEST"
        assert item.provenance.raw_data_hash == "raw1"
        assert "mse" in item.claim

    def test_incomplete_fact_rejected(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        with pytest.raises(ValueError, match="incomplete"):
            _em(store).record_experiment(_fact(raw_data_hash=""))


class TestPromotion:
    def test_llm_origin_cannot_promote_even_with_fact(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        item = store.add(KnowledgeItem(
            item_id="k1", entity_kind="ScientificFinding",
            claim="claim", origin="LLM", state="PROPOSED"))
        em = _em(store)
        with pytest.raises(ValueError, match="denied"):
            em.promote(item_id="k1", fact=_fact(), target_state="SUPPORTED")

    def test_experiment_fact_can_promote_supported(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact())
        promoted = em.promote(item_id=stored.item_id, fact=_fact(),
                              target_state="SUPPORTED")
        assert promoted.state == "SUPPORTED"
        assert promoted.version == 2
        assert promoted.parent_id == stored.item_id

    def test_replicated_needs_independent_record(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact())
        em.promote(item_id=stored.item_id, fact=_fact(), target_state="SUPPORTED")
        with pytest.raises(ValueError, match="verification_record with"):
            em.promote(item_id=stored.item_id, fact=_fact(),
                       target_state="REPLICATED")
        verified = _fact(verification_record={
            "independent": True, "evaluator_id": "eval_x",
            "verification_experiment_id": "exp_indep", "result_hash": "h1",
            "independent_dataset": "ds_indep"})
        em.validator.replication_resolver = _resolver
        rep = em.promote(item_id=stored.item_id, fact=verified,
                         target_state="REPLICATED")
        assert rep.state == "REPLICATED"

    def test_illegal_transition_rejected(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact())
        with pytest.raises(ValueError, match="illegal transition"):
            em.promote(item_id=stored.item_id, fact=_fact(),
                       target_state="REPLICATED")  # UNDER_TEST -> REPLICATED illegal

    def test_successive_promotion_does_not_overwrite(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact())
        em.promote(item_id=stored.item_id, fact=_fact(), target_state="SUPPORTED")
        assert len([x for x in store.all() if x.item_id == stored.item_id]) == 2


class TestBM25Retrieval:
    def test_retrieves_empirical_fact(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        em.record_experiment(_fact(experiment_id="exp_mse"))
        store.add(KnowledgeItem(
            item_id="q1", entity_kind="ResearchQuestion", claim="question about mse"))
        r = BM25Retriever(store).retrieve(query="mse pendulum", limit=5)
        assert r[0][0].entity_kind == "ExperimentResult"  # empirical boosted

    def test_counterevidence_not_filtered_by_default(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        from research_runtime.memory.tests._receipt_fixture import commit_supported
        commit_supported(store, KnowledgeItem(
            item_id="k1", entity_kind="ScientificFinding",
            claim="method works", origin="EXPERIMENT", state="SUPPORTED",
            counterevidence=("counterexample X",)))
        assert len(BM25Retriever(store).retrieve(query="method")) == 1
        assert BM25Retriever(store).retrieve(
            query="method", include_counterevidence=False) == []

    def test_domain_filter(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        store.add(KnowledgeItem(
            item_id="k1", entity_kind="ScientificFinding", claim="fact",
            domain="physics"))
        store.add(KnowledgeItem(
            item_id="k2", entity_kind="ScientificFinding", claim="fact",
            domain="finance"))
        out = BM25Retriever(store).retrieve(query="fact", domain="physics")
        assert all(i.domain in ("physics", "generic") for i, _ in out)


class TestFailClosedValidator:
    def test_no_verifier_denies_all_promotions(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = EvidenceMemory(store, EvidenceValidator())  # no verifier/key
        stored = em.record_experiment(_fact())
        with pytest.raises(ValueError, match="fail-closed"):
            em.promote(item_id=stored.item_id, fact=_fact(),
                       target_state="SUPPORTED")

    def test_fake_raw_hash_denied(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact(raw_data_hash="FAKE"))
        with pytest.raises(ValueError, match="unknown raw_data_hash"):
            em.promote(item_id=stored.item_id,
                       fact=_fact(raw_data_hash="FAKE"), target_state="SUPPORTED")

    def test_wrong_fact_ownership_denied(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact(experiment_id="expA"))
        with pytest.raises(ValueError, match="different experiment"):
            em.promote(item_id=stored.item_id,
                       fact=_fact(experiment_id="expB"), target_state="SUPPORTED")

    def test_replicated_same_experiment_denied(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "mem.jsonl")
        em = _em(store)
        stored = em.record_experiment(_fact())
        em.promote(item_id=stored.item_id, fact=_fact(), target_state="SUPPORTED")
        verified = _fact(verification_record={
            "independent": True, "evaluator_id": "e",
            "verification_experiment_id": "exp1", "result_hash": "h",
            "independent_dataset": "ds_indep"})
        with pytest.raises(ValueError, match="must differ"):
            em.promote(item_id=stored.item_id, fact=verified,
                       target_state="REPLICATED")


class TestP0CReplication:
    def test_replicated_without_resolver_denied(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        em = _em(store)  # no resolver
        stored = em.record_experiment(_fact())
        em.promote(item_id=stored.item_id, fact=_fact(), target_state="SUPPORTED")
        verified = _fact(verification_record={
            "independent": True, "evaluator_id": "e",
            "verification_experiment_id": "exp2", "result_hash": "h",
            "independent_dataset": "ds2"})
        with pytest.raises(ValueError, match="no replication_resolver"):
            em.promote(item_id=stored.item_id, fact=verified,
                       target_state="REPLICATED")

    def test_promotion_requires_seeds_and_uncertainty(self, tmp_path):
        store = ResearchMemoryStore(tmp_path / "m.jsonl")
        em = _em(store)
        weak = _fact(random_seeds=(1,), uncertainty={"mse": 0.01})
        stored = em.record_experiment(weak)
        with pytest.raises(ValueError, match="insufficient power"):
            em.promote(item_id=stored.item_id, fact=weak, target_state="SUPPORTED")
