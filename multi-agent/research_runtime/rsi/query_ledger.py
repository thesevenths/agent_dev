"""C/E: transactional hidden-query registry (SQLite, cross-process atomic).

A JSONL + in-memory set cannot give exactly-once semantics across processes.
SQLite UNIQUE + BEGIN IMMEDIATE does. The recorded query is hash-chained and
HMAC-signed; deleting/altering the ledger fails closed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class QueryRecord:
    campaign_id: str
    hidden_set_sha256: str
    generation: int
    arm: str
    task_id: str
    seed: int
    bundle_sha256: str
    rubric_sha256: str
    status: str
    timestamp: str
    record_sha256: str = ""
    signature: str = ""

    def key(self) -> tuple[str, str, int, str, str, int]:
        return (self.campaign_id, self.hidden_set_sha256, self.generation,
                self.arm, self.task_id, self.seed)

    def payload(self) -> dict[str, Any]:
        return {"campaign_id": self.campaign_id,
                "hidden_set_sha256": self.hidden_set_sha256,
                "generation": self.generation, "arm": self.arm,
                "task_id": self.task_id, "seed": self.seed,
                "bundle_sha256": self.bundle_sha256,
                "rubric_sha256": self.rubric_sha256, "status": self.status,
                "timestamp": self.timestamp,
                "record_sha256": self.record_sha256}


class QueryLedger:
    def __init__(self, path: str | Path, signer: Any | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.signer = signer
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS queries (
                campaign_id TEXT NOT NULL, hidden_set_sha256 TEXT NOT NULL,
                generation INTEGER NOT NULL, arm TEXT NOT NULL,
                task_id TEXT NOT NULL, seed INTEGER NOT NULL,
                bundle_sha256 TEXT NOT NULL, rubric_sha256 TEXT NOT NULL,
                status TEXT NOT NULL, timestamp TEXT NOT NULL,
                record_sha256 TEXT NOT NULL, signature TEXT NOT NULL,
                prev_sha256 TEXT NOT NULL,
                UNIQUE(campaign_id, hidden_set_sha256, generation, arm,
                       task_id, seed))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS meta (
                k TEXT PRIMARY KEY, v TEXT NOT NULL)""")

    def last_sha(self, conn: sqlite3.Connection) -> str:
        row = conn.execute(
            "SELECT record_sha256 FROM queries ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return row[0] if row else ""

    def register(
        self, *, campaign_id: str, hidden_set_sha256: str, generation: int,
        arm: str, task_id: str, seed: int, bundle_sha256: str,
        rubric_sha256: str, status: str,
    ) -> QueryRecord:
        """Atomically claim a query. Exactly ONE concurrent caller succeeds."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            prev = self.last_sha(conn)
            rec = QueryRecord(
                campaign_id=campaign_id, hidden_set_sha256=hidden_set_sha256,
                generation=int(generation), arm=str(arm), task_id=str(task_id),
                seed=int(seed), bundle_sha256=str(bundle_sha256),
                rubric_sha256=str(rubric_sha256), status=str(status),
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            payload = rec.payload()
            payload.pop("record_sha256", None)  # self-hash excluded
            payload["prev_sha256"] = prev
            digest = _sha(payload)
            object.__setattr__(rec, "record_sha256", digest)
            signature = self.signer.sign(rec.payload()) if self.signer else ""
            object.__setattr__(rec, "signature", signature)
            try:
                conn.execute(
                    """INSERT INTO queries
                       (campaign_id,hidden_set_sha256,generation,arm,task_id,seed,
                        bundle_sha256,rubric_sha256,status,timestamp,
                        record_sha256,signature,prev_sha256)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (*rec.key(), rec.bundle_sha256, rec.rubric_sha256,
                     rec.status, rec.timestamp, rec.record_sha256,
                     rec.signature, prev))
            except sqlite3.IntegrityError as exc:
                raise RuntimeError(
                    f"hidden query already consumed: {rec.key()}") from exc
            # E: persist count + tip so deleting the LAST row is detectable.
            conn.execute(
                "INSERT OR REPLACE INTO meta(k,v) VALUES('row_count',?)",
                (str(conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]),))
            conn.execute(
                "INSERT OR REPLACE INTO meta(k,v) VALUES('tip_sha',?)",
                (digest,))
            conn.commit()
        return rec

    def verify_chain(self) -> bool:
        """Full-disk verification: hash chain + signatures; tamper/delete fails."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM queries ORDER BY rowid").fetchall()
            meta = {r[0]: r[1] for r in conn.execute("SELECT k,v FROM meta")}
        if rows and meta.get("row_count") != str(len(rows)):
            return False  # a row was deleted (including the tip)
        prev = ""
        for r in rows:
            payload = {"campaign_id": r[0], "hidden_set_sha256": r[1],
                       "generation": r[2], "arm": r[3], "task_id": r[4],
                       "seed": r[5], "bundle_sha256": r[6],
                       "rubric_sha256": r[7], "status": r[8],
                       "timestamp": r[9], "prev_sha256": r[12]}
            if r[12] != prev or _sha(payload) != r[10]:
                return False
            if self.signer:
                rec = QueryRecord(
                    campaign_id=r[0], hidden_set_sha256=r[1],
                    generation=r[2], arm=r[3], task_id=r[4], seed=r[5],
                    bundle_sha256=r[6], rubric_sha256=r[7], status=r[8],
                    timestamp=r[9], record_sha256=r[10], signature=r[11])
                if not self.signer.verify(rec.payload(), r[11]):
                    return False
            prev = r[10]
        if meta.get("tip_sha", "") != prev:
            return False
        return True
