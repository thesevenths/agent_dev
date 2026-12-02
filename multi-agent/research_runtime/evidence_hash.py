"""Single canonical evidence hashing function.

Both the WRITER (ActionRuntime) and the READER (resolve_evidence_references)
MUST use this exact function. Two different json.dumps configurations caused
hashes to mismatch (or be silently skipped) in an earlier version.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

HASH_FIELD = "evidence_sha256"


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), default=str,
    ).encode("utf-8")


def evidence_sha256(payload: dict[str, Any]) -> str:
    """Hash a payload that must NOT already contain the hash field."""
    clean = {k: v for k, v in payload.items() if k != HASH_FIELD}
    return hashlib.sha256(canonical_bytes(clean)).hexdigest()


def seal_with_hash(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a NEW dict with the hash field added (never mutates input)."""
    sealed = dict(payload)
    sealed[HASH_FIELD] = evidence_sha256(payload)
    return sealed


def verify_sealed(record: dict[str, Any]) -> bool:
    expected = record.get(HASH_FIELD)
    if not expected:
        return False
    return evidence_sha256(record) == expected
