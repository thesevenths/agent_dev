"""Test-only helper: HMAC-signed receipts from a TEST key (never production)."""
from __future__ import annotations

import hashlib
import json
import secrets

from research_runtime.memory import ReceiptSigner, ResearchMemoryStore, ValidationReceipt
from research_runtime.memory.receipt_signer import _canonical_digest

TEST_KEY = b"test-only-key-not-for-production-0123456789"


def test_signer() -> ReceiptSigner:
    return ReceiptSigner(TEST_KEY)


def make_receipt(store, item, *, signer=None, manifest=None, nonce=None, **overrides):
    """Build a REAL signed receipt bound to the exact promoted item."""
    signer = signer or test_signer()
    manifest = manifest if manifest is not None else {"experiment_id": item.item_id}
    digest = _canonical_digest(manifest)
    fields = dict(
        item_id=item.item_id, target_state=item.state,
        manifest_sha256=digest, validation_rule_sha256="b" * 64,
        validation_policy_sha256="d" * 64, verifier_id="EvidenceValidator",
        fact_sha256=item.validator_evidence_sha or ("c" * 64),
        promoted_item_sha256=_canonical_digest(
            ValidationReceipt.item_payload(item)),
        store_id=store.store_id,
        nonce=nonce or secrets.token_hex(16),
    )
    fields.update(overrides)
    return ValidationReceipt(**fields).sign(signer)


def commit_supported(store, item, *, state="SUPPORTED", signer=None, manifest=None):
    """Promote via the REAL dedicated path (manifest resolver included)."""
    signer = signer or test_signer()
    if item.state != state:
        item = item.model_copy(update={"state": state})
    manifest = manifest if manifest is not None else {"experiment_id": item.item_id}
    receipt = make_receipt(store, item, signer=signer, manifest=manifest)
    item = item.model_copy(update={
        "validator_evidence_sha": receipt.fact_sha256,
        "validation_receipt": receipt.model_dump(mode="json")})
    return store.commit_promoted(
        item, signer=signer,
        manifest_resolver=lambda sha: manifest if sha == _canonical_digest(manifest) else None)
