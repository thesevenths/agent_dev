"""HMAC signing for state-promotion credentials.

P0-1: a bare SHA256 is a PUBLIC checksum, not a signature. Any process that
can write the JSONL can also recompute it. Promotion receipts therefore carry
an HMAC-SHA256 produced with a key that is NOT stored with the data.

Trust model (honest): the key must be provisioned from outside the data plane
(environment variable or explicit injection). Without a key, signing and
promotion are FAIL-CLOSED. This is a software trust boundary, not hardware —
a process that can read the environment key can forge receipts. The report
states this limit explicitly; no false "unforgeable" claim is made.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Any

KEY_ENV = "ARR_RECEIPT_HMAC_KEY"
MIN_KEY_BYTES = 16


class ReceiptSigner:
    """HMAC-SHA256 signer/verifier bound to an out-of-band key."""

    def __init__(self, key: bytes | str | None = None, *, key_env: str = KEY_ENV):
        raw = key if key is not None else os.environ.get(key_env)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not raw or len(raw) < MIN_KEY_BYTES:
            raise RuntimeError(
                f"receipt HMAC key missing/too short (<{MIN_KEY_BYTES} bytes) "
                f"in {key_env}; promotion is fail-closed")
        self._key = bytes(raw)

    def sign(self, payload: dict[str, Any]) -> str:
        return hmac.new(self._key, self._canonical(payload),
                        hashlib.sha256).hexdigest()

    def verify(self, payload: dict[str, Any], signature: str) -> bool:
        if not isinstance(signature, str):
            return False
        expected = self.sign(payload)
        return hmac.compare_digest(expected, signature)

    @staticmethod
    def _canonical(payload: dict[str, Any]) -> bytes:
        import json
        body = {k: v for k, v in payload.items() if k != "signature"}
        return json.dumps(body, sort_keys=True, ensure_ascii=False,
                          default=str).encode("utf-8")


class StoreLock:
    """A.8: cross-process exclusive lock for append-only stores.

    Linux: fcntl.flock; Windows: msvcrt.locking on a dedicated lock file.
    Both serialize writers so concurrent appends cannot fork the hash chain.
    """
    def __init__(self, target: Path):
        self.lock_path = Path(str(target) + ".lock")

    def __enter__(self) -> "StoreLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+b")
        try:
            import fcntl  # type: ignore
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        except ImportError:
            import msvcrt
            self._fh.seek(0)
            self._fh.write(b"\0")
            self._fh.flush()
            self._fh.seek(0)
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_LOCK, 1)
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            import fcntl  # type: ignore
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except ImportError:
            import msvcrt
            self._fh.seek(0)
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        self._fh.close()


def _canonical_digest(obj: Any) -> str:
    """Canonical SHA256 of a manifest dict (content addressing, NOT a signature)."""
    import json
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def signer_from_env_or_none(key_env: str = KEY_ENV) -> ReceiptSigner | None:
    """Return None when no key is configured (caller must fail closed)."""
    try:
        return ReceiptSigner(key_env=key_env)
    except RuntimeError:
        return None
