"""Test-only helper: HMAC-signed receipts from a TEST key (never production)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from research_runtime.memory import ReceiptSigner, ResearchMemoryStore, ValidationReceipt

TEST_KEY = b"test-only-key-not-for-production-0123456789"


def test_signer() -> ReceiptSigner:
    return ReceiptSigner(TEST_KEY)


def commit_supported(
    store: ResearchMemoryStore, item, *, state: str = "SUPPORTED",
    signer: ReceiptSigner | None = None,
    manifest: dict | None = None,
):
    """Promote via the REAL dedicated path (manifest resolver included)."""
    signer = signer or test_signer()
    state = item.state if state == "SUPPORTED" and item.state == "REPLICATED" else state
    manifest = manifest if manifest is not None else {"experiment_id": item.item_id}
    digest = hashlib.sha256(
        __import__("json").dumps(manifest, sort_keys=True,
                               ensure_ascii=False).encode()).hexdigest()
    receipt = ValidationReceipt(
        item_id=item.item_id, target_state=state,
        manifest_sha256=digest,
        validation_rule_sha256="b" * 64,
        validation_policy_sha256="d" * 64,
        verifier_id="EvidenceValidator",
        fact_sha256=item.validator_evidence_sha or ("c" * 64),
        nonce=__import__("secrets").token_hex(16),
    ).sign(signer)
    # ensure fact hash field agrees for the item
    item = item.model_copy(update={
        "validator_evidence_sha": receipt.fact_sha256,
        "validation_receipt": receipt.model_dump(mode="json")})
    return store.commit_promoted(
        item, receipt.model_dump(), signer=signer,
        manifest_resolver=lambda sha: manifest if sha == digest else None)
