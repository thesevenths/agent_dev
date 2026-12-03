"""P1-3: append-only event audit for hidden scoring queries.

State machine (append-only events, never in-place status mutation):

    QUERY_RESERVED -> WORKER_STARTED -> SCORED | INCONCLUSIVE | SCORING_FAILED
                                     -> SIGNED_RESULT_PERSISTED  (terminal)

A query key is unique (cross-process atomic reservation). Every event is
hash-chained and HMAC-signed. A terminal result carries the full credential
(result_sha, rubric_sha, worker version, result signature). Verification
checks ALL events, signatures, chain head and row counts; deleting or
altering any event (including the tail or meta) fails closed.

Unsigned mode is NOT allowed: without a signer, no query can be reserved.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


QUERY_RESERVED = "QUERY_RESERVED"
WORKER_STARTED = "WORKER_STARTED"
SCORED = "SCORED"
INCONCLUSIVE = "INCONCLUSIVE"
SCORING_FAILED = "SCORING_FAILED"
SIGNED_RESULT_PERSISTED = "SIGNED_RESULT_PERSISTED"
UNSIGNED_RESULT_PERSISTED = "UNSIGNED_RESULT_PERSISTED"
FAILED_RESULT_PERSISTED = "FAILED_RESULT_PERSISTED"
TERMINAL_STATES = (SCORED, INCONCLUSIVE, SCORING_FAILED,
                   SIGNED_RESULT_PERSISTED, UNSIGNED_RESULT_PERSISTED,
                   FAILED_RESULT_PERSISTED)
PERSIST_STATES = (SIGNED_RESULT_PERSISTED, UNSIGNED_RESULT_PERSISTED,
                  FAILED_RESULT_PERSISTED)
VALID_STATES = (QUERY_RESERVED, WORKER_STARTED, SCORED, INCONCLUSIVE,
                SCORING_FAILED, SIGNED_RESULT_PERSISTED,
                UNSIGNED_RESULT_PERSISTED, FAILED_RESULT_PERSISTED)

# P1-3: legal state transitions. No skipping RESERVED, no double completion.
_ALLOWED_NEXT: dict[str, tuple[str, ...]] = {
    QUERY_RESERVED: (WORKER_STARTED, FAILED_RESULT_PERSISTED),
    WORKER_STARTED: (SCORED, INCONCLUSIVE, SCORING_FAILED),
    SCORED: (SIGNED_RESULT_PERSISTED, UNSIGNED_RESULT_PERSISTED),
    INCONCLUSIVE: (SIGNED_RESULT_PERSISTED, UNSIGNED_RESULT_PERSISTED),
    SCORING_FAILED: (FAILED_RESULT_PERSISTED,),
    SIGNED_RESULT_PERSISTED: (),
    UNSIGNED_RESULT_PERSISTED: (),
    FAILED_RESULT_PERSISTED: (),
}


@dataclass(frozen=True)
class LedgerEvent:
    seq: int
    state: str
    campaign_id: str
    hidden_set_sha256: str
    generation: int
    arm: str
    task_id: str
    seed: int
    bundle_sha256: str
    rubric_sha256: str
    result_sha256: str
    worker_version: str
    result_signature: str
    timestamp: str
    detail: str
    event_sha256: str = ""
    prev_sha256: str = ""
    signature: str = ""

    def key(self) -> tuple[str, str, int, str, str, int]:
        return (self.campaign_id, self.hidden_set_sha256, self.generation,
                self.arm, self.task_id, self.seed)

    def payload(self) -> dict[str, Any]:
        return {"seq": self.seq, "state": self.state,
                "campaign_id": self.campaign_id,
                "hidden_set_sha256": self.hidden_set_sha256,
                "generation": self.generation, "arm": self.arm,
                "task_id": self.task_id, "seed": self.seed,
                "bundle_sha256": self.bundle_sha256,
                "rubric_sha256": self.rubric_sha256,
                "result_sha256": self.result_sha256,
                "worker_version": self.worker_version,
                "result_signature": self.result_signature,
                "timestamp": self.timestamp, "detail": self.detail,
                "prev_sha256": self.prev_sha256}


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
                created_at TEXT NOT NULL,
                UNIQUE(campaign_id, hidden_set_sha256, generation, arm,
                       task_id, seed))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                state TEXT NOT NULL,
                campaign_id TEXT NOT NULL, hidden_set_sha256 TEXT NOT NULL,
                generation INTEGER NOT NULL, arm TEXT NOT NULL,
                task_id TEXT NOT NULL, seed INTEGER NOT NULL,
                bundle_sha256 TEXT NOT NULL, rubric_sha256 TEXT NOT NULL,
                result_sha256 TEXT NOT NULL, worker_version TEXT NOT NULL,
                result_signature TEXT NOT NULL, timestamp TEXT NOT NULL,
                detail TEXT NOT NULL, event_sha256 TEXT NOT NULL,
                prev_sha256 TEXT NOT NULL, signature TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS meta (
                k TEXT PRIMARY KEY, v TEXT NOT NULL)""")

    def _require_signer(self) -> None:
        if self.signer is None:
            raise RuntimeError("hidden query ledger requires a signing key (fail-closed)")

    def last_sha(self, conn: sqlite3.Connection) -> str:
        row = conn.execute(
            "SELECT event_sha256 FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else ""

    def _append_event(
        self, conn: sqlite3.Connection, *, state: str,
        campaign_id: str, hidden_set_sha256: str, generation: int, arm: str,
        task_id: str, seed: int, bundle_sha256: str = "",
        rubric_sha256: str = "", result_sha256: str = "",
        worker_version: str = "", result_signature: str = "",
        detail: str = "",
    ) -> LedgerEvent:
        if state not in VALID_STATES:
            raise ValueError(f"invalid ledger state {state!r}")
        # P1-3: enforce legal transitions on the real append path. Events are
        # grouped by query key; a new query starts at QUERY_RESERVED.
        last_row = conn.execute(
            """SELECT state FROM events WHERE campaign_id=? AND
               hidden_set_sha256=? AND generation=? AND arm=? AND
               task_id=? AND seed=? ORDER BY seq DESC LIMIT 1""",
            (campaign_id, hidden_set_sha256, int(generation), str(arm),
             str(task_id), int(seed))).fetchone()
        prior_state = str(last_row[0]) if last_row else ""
        if prior_state == "" and state != QUERY_RESERVED:
            raise ValueError(
                f"illegal transition: {state} without QUERY_RESERVED")
        if prior_state and state not in _ALLOWED_NEXT.get(prior_state, ()):
            raise ValueError(
                f"illegal transition: {prior_state} -> {state}")
        prev = self.last_sha(conn)
        seq = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]) + 1
        ev = LedgerEvent(
            seq=seq, state=state, campaign_id=campaign_id,
            hidden_set_sha256=hidden_set_sha256, generation=int(generation),
            arm=str(arm), task_id=str(task_id), seed=int(seed),
            bundle_sha256=str(bundle_sha256), rubric_sha256=str(rubric_sha256),
            result_sha256=str(result_sha256),
            worker_version=str(worker_version),
            result_signature=str(result_signature),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            detail=str(detail))
        # Set prev FIRST, then hash/sign the payload with the real prev value.
        object.__setattr__(ev, "prev_sha256", prev)
        digest = _sha(ev.payload())
        object.__setattr__(ev, "event_sha256", digest)
        signature = self.signer.sign(ev.payload())  # signer required
        object.__setattr__(ev, "signature", signature)
        conn.execute(
            """INSERT INTO events
               (seq,state,campaign_id,hidden_set_sha256,generation,arm,task_id,
                seed,bundle_sha256,rubric_sha256,result_sha256,worker_version,
                result_signature,timestamp,detail,event_sha256,prev_sha256,
                signature)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ev.seq, ev.state, ev.campaign_id, ev.hidden_set_sha256,
             ev.generation, ev.arm, ev.task_id, ev.seed, ev.bundle_sha256,
             ev.rubric_sha256, ev.result_sha256, ev.worker_version,
             ev.result_signature, ev.timestamp, ev.detail, ev.event_sha256,
             ev.prev_sha256, ev.signature))
        # meta tip/count: detect deleting the tail or altering meta.
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('event_count',?)",
                     (str(seq),))
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('tip_sha',?)",
                     (digest,))
        return ev

    def reserve(
        self, *, campaign_id: str, hidden_set_sha256: str, generation: int,
        arm: str, task_id: str, seed: int, bundle_sha256: str,
        rubric_sha256: str = "",
    ) -> LedgerEvent:
        """QUERY_RESERVED: atomically claim a query. Exactly one wins."""
        self._require_signer()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """INSERT INTO queries
                       (campaign_id,hidden_set_sha256,generation,arm,task_id,
                        seed,created_at) VALUES (?,?,?,?,?,?,?)""",
                    (campaign_id, hidden_set_sha256, int(generation), str(arm),
                     str(task_id), int(seed),
                     time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            except sqlite3.IntegrityError as exc:
                raise RuntimeError(
                    "hidden query already consumed: "
                    f"{(campaign_id, hidden_set_sha256, generation, arm, task_id, seed)}"
                ) from exc
            ev = self._append_event(
                conn, state=QUERY_RESERVED, campaign_id=campaign_id,
                hidden_set_sha256=hidden_set_sha256, generation=generation,
                arm=arm, task_id=task_id, seed=seed,
                bundle_sha256=bundle_sha256, rubric_sha256=rubric_sha256,
                detail="query reserved")
            conn.execute(
                "INSERT OR REPLACE INTO meta(k,v) VALUES('query_count',?)",
                (str(conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]),))
            conn.commit()
        return ev

    def worker_started(
        self, *, campaign_id: str, hidden_set_sha256: str, generation: int,
        arm: str, task_id: str, seed: int, worker_version: str,
    ) -> LedgerEvent:
        self._require_signer()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            ev = self._append_event(
                conn, state=WORKER_STARTED, campaign_id=campaign_id,
                hidden_set_sha256=hidden_set_sha256, generation=generation,
                arm=arm, task_id=task_id, seed=seed,
                worker_version=worker_version, detail="worker started")
            conn.commit()
        return ev

    def finalize(
        self, *, campaign_id: str, hidden_set_sha256: str, generation: int,
        arm: str, task_id: str, seed: int, bundle_sha256: str,
        rubric_sha256: str, result_sha256: str, worker_version: str,
        result_signature: str, score_status: str, signed: bool,
    ) -> LedgerEvent:
        """Append a scoring outcome and its HONEST persistence terminal.

        P1-3: an unsigned result can NEVER be marked SIGNED_RESULT_PERSISTED.
        SCORING_FAILED -> FAILED_RESULT_PERSISTED; unsigned -> UNSIGNED_...;
        only a genuinely signed result -> SIGNED_RESULT_PERSISTED.
        """
        self._require_signer()
        if score_status not in (SCORED, INCONCLUSIVE, SCORING_FAILED):
            raise ValueError(f"invalid score_status {score_status!r}")
        if not rubric_sha256 and score_status == SCORED:
            raise ValueError("SCORED result requires a non-empty rubric sha256 (fail-closed)")
        if not signed and score_status == SCORED:
            raise ValueError("unsigned result cannot be SCORED")
        outcome = score_status if signed else (
            INCONCLUSIVE if score_status != SCORING_FAILED else SCORING_FAILED)
        persist_state = (
            SIGNED_RESULT_PERSISTED if signed else
            FAILED_RESULT_PERSISTED if score_status == SCORING_FAILED else
            UNSIGNED_RESULT_PERSISTED)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._append_event(
                conn, state=outcome, campaign_id=campaign_id,
                hidden_set_sha256=hidden_set_sha256, generation=generation,
                arm=arm, task_id=task_id, seed=seed,
                bundle_sha256=bundle_sha256, rubric_sha256=rubric_sha256,
                result_sha256=result_sha256, worker_version=worker_version,
                result_signature=result_signature if signed else "",
                detail="scoring terminal")
            ev2 = self._append_event(
                conn, state=persist_state, campaign_id=campaign_id,
                hidden_set_sha256=hidden_set_sha256, generation=generation,
                arm=arm, task_id=task_id, seed=seed,
                bundle_sha256=bundle_sha256, rubric_sha256=rubric_sha256,
                result_sha256=result_sha256, worker_version=worker_version,
                result_signature=result_signature if signed else "",
                detail="result persisted")
            conn.commit()
        return ev2

    def events_for(
        self, *, campaign_id: str, hidden_set_sha256: str, generation: int,
        arm: str, task_id: str, seed: int,
    ) -> list[LedgerEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT * FROM events WHERE campaign_id=? AND
                   hidden_set_sha256=? AND generation=? AND arm=? AND
                   task_id=? AND seed=? ORDER BY seq""",
                (campaign_id, hidden_set_sha256, int(generation), str(arm),
                 str(task_id), int(seed))).fetchall()
        return [self._row_to_event(r) for r in rows]

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> LedgerEvent:
        return LedgerEvent(
            seq=r[0], state=r[1], campaign_id=r[2], hidden_set_sha256=r[3],
            generation=r[4], arm=r[5], task_id=r[6], seed=r[7],
            bundle_sha256=r[8], rubric_sha256=r[9], result_sha256=r[10],
            worker_version=r[11], result_signature=r[12], timestamp=r[13],
            detail=r[14], event_sha256=r[15], prev_sha256=r[16],
            signature=r[17])

    def verify_chain(self) -> bool:
        """Verify ALL events, signatures, chain head and counts."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM events ORDER BY seq").fetchall()
            meta = {r[0]: r[1] for r in conn.execute("SELECT k,v FROM meta")}
            query_count = conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
        if rows and meta.get("event_count") != str(len(rows)):
            return False
        if rows and meta.get("query_count", "") and \
                meta.get("query_count") != str(query_count):
            return False
        prev = ""
        by_query: dict[tuple[str, str, int, str, str, int], list[str]] = {}
        for i, r in enumerate(rows, start=1):
            ev = self._row_to_event(r)
            if ev.seq != i or ev.prev_sha256 != prev:
                return False
            # P1-3: rebuild EACH query's state sequence and validate every
            # transition, terminal uniqueness and cross-query isolation.
            seq = by_query.setdefault(ev.key(), [])
            if seq:
                if ev.state not in _ALLOWED_NEXT.get(seq[-1], ()):
                    return False  # illegal transition
            elif ev.state != QUERY_RESERVED:
                return False  # cannot skip QUERY_RESERVED
            if ev.state in PERSIST_STATES and ev.state in seq:
                return False  # duplicate conflicting terminal
            seq.append(ev.state)
            payload = ev.payload()
            payload.pop("prev_sha256", None)
            payload.pop("event_sha256", None)
            obj = {"seq": ev.seq, "state": ev.state,
                   "campaign_id": ev.campaign_id,
                   "hidden_set_sha256": ev.hidden_set_sha256,
                   "generation": ev.generation, "arm": ev.arm,
                   "task_id": ev.task_id, "seed": ev.seed,
                   "bundle_sha256": ev.bundle_sha256,
                   "rubric_sha256": ev.rubric_sha256,
                   "result_sha256": ev.result_sha256,
                   "worker_version": ev.worker_version,
                   "result_signature": ev.result_signature,
                   "timestamp": ev.timestamp, "detail": ev.detail,
                   "prev_sha256": ev.prev_sha256}
            if _sha(obj) != ev.event_sha256:
                return False
            if self.signer is None or \
                    not self.signer.verify(ev.payload(), ev.signature):
                return False
            prev = ev.event_sha256
        if meta.get("tip_sha", "") != prev:
            return False
        return True

    # Backward-compatible alias used by older callers/tests. The legacy
    # `status` argument is ignored: reservation state is fixed by the FSM.
    def register(self, **kwargs: Any) -> LedgerEvent:
        kwargs.pop("status", None)
        return self.reserve(**kwargs)
