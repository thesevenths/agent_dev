# Post-405B747 Negative / Tamper / Replay / Concurrency Test Report

All tests below are REAL pytest executions (Windows / Python 3.13). No mocks of
the system under test; test signers use explicit test-only keys.

## P0-1 Execution identity (test_p0_execution_identity.py, 14 tests)
- engine_run_id differs from recorder_run_id -> PASS
- attestation vs manifest run_id mismatch -> rejected (run_id_triad_mismatch)
- attestation vs run record run_id mismatch -> rejected
- raw observation tamper -> rejected (raw_observations_mismatch / metric_mismatch)
- bad attestation signature -> rejected
- recomputer version change -> old evidence not certifiable (descriptor unresolved)
- registry mutation attempt -> TypeError (frozen MappingProxyType)
- missing key -> cannot attest
- missing raw observations -> BLOCKED
- unknown metric -> KeyError BLOCKED
- same raw bound to different runs -> distinct recorder run_ids, raw digest enforced
- VERIFIED_EXECUTION requires collector proof; ATTESTED_INPUT cannot self-upgrade
- ai4s/embodied/quant recomputers registered

## P0-2 Hidden fail-closed (TestP0HiddenFailClosed, 5 + campaign paths)
- no ARR_HIDDEN_HMAC_KEY -> SCORING_FAILED / NO_SIGNING_KEY, score=None
- failure score is None, not 0; usable=False
- invalid execution receipt (wrong seed) -> RECEIPT_INVALID, score=None
- worker env drops ARR_HIDDEN_HMAC_KEY / ARR_EXECUTION_HMAC_KEY
- valid signed receipt -> SCORED, SIGNED, usable=True

## P1-3 Ledger FSM (TestP1LedgerEventStateMachine, 8 tests)
- full event order QUERY_RESERVED -> WORKER_STARTED -> SCORED -> SIGNED_RESULT_PERSISTED
- PENDING reservation alone is NOT terminal
- delete middle event -> verify_chain False
- delete tail event -> verify_chain False
- meta event_count tamper -> verify_chain False
- SCORED with empty rubric -> ValueError
- unsigned SCORED -> ValueError
- no signer -> reserve fails closed

## P1-4 Statistical bounds (TestP1StatisticalGateBounds, 11 tests)
- min_tasks=1 rejected; min_seeds=1 rejected; duplicate seeds rejected
- alpha in {0, -0.1, 0.06, 1.0} rejected
- corrected alpha 0.0005 (<0.001) -> INSUFFICIENT_POWER / BLOCKED (not widened)
- one task x 20 seeds -> INSUFFICIENT_POWER (task is the unit)
- multiple tasks, some with <min_seeds seeds -> excluded, n=1
- result JSON round-trip preserves statistical_report/preregistration/verdicts

## P1-6/7 Schema & memory (10 tests)
- question schema fields present; list[str] wrapped+marked, not coerced silently
- evidence resolver: SCREENING_ONLY without, ASSESSED with independent resolver
- execution validity: INCONCLUSIVE without verifier, ASSESSED with real record verifier
- blind review metrics: INCONCLUSIVE with counts
- refresh_from_disk sees another instance's write
- verify_integrity reads disk (memory copy tamper detected)
- duplicate seeds / shared run_id across seeds rejected; distinct run_ids accepted

## Concurrency
- 2 OS processes racing on the same query key: exactly one succeeds (SQLite UNIQUE
  + BEGIN IMMEDIATE), ledger chain stays valid (TestCDEIsolationLedgerTasks).

## Overall
370 passed, 1 skipped (Windows symlink privilege). Every negative test targets
the production code path; no hand-built object bypasses the real gate.
