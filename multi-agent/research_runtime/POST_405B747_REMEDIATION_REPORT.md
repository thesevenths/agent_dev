# Post-405B747 Critical Remediation — Final Report

Baseline (verified): local HEAD == origin/main == `405b747cf643de417f5f2ee13e23b09061a78e2b`.
Branch: `fix/post-405b747-remediation` (created from exact baseline; main NOT merged, no PR).
Environment: Windows / Python 3.13. Real LLM key unset; SciNet++/torch unavailable;
no multi-OS CI matrix available. No FakeRunner / fabricated results / auto approval.

## Three fundamental questions (user's priority)

1. **Does execution proof prove real execution, or only that someone signed input?**
   PARTIAL. `ExecutionRecorder` is now the sole run_id issuer; run_id triad
   (manifest/run/attestation) must match; raw sha/recorder/signature/recomputer
   descriptors are verified. BUT `ATTESTED_INPUT` (signed caller data) is still
   the default tier and is explicitly **not** a claim of real execution.
   `VERIFIED_EXECUTION` requires a trusted collector proof, and even then a
   scientific-grade claim needs an external trusted boundary (BLOCKED here).
2. **Can failed / inconclusive / unsigned hidden scoring enter statistics and make PASS?**
   NO by construction. Failures now return `score=None, usable=False`; only
   `SCORED + SIGNED + n>0 + usable=True` enters paired statistics; unsigned
   results cannot be SCORED; no key fails closed; receipts verified; query
   events are append-only and terminal. Verified by negative tests.
3. **Is final scientific evaluation based on independently verified evidence, not field checks?**
   NO — honestly INCONCLUSIVE. Quality judgments are explicitly labelled
   `STRUCTURAL_SCREENING`; evidence/theory judgments are `SCREENING_ONLY`
   without an independent resolver; blind-review metrics stay INCONCLUSIVE.
   No scientific capability PASS is claimed.

## Defect register (severity / root cause / location / fix / tests)

| ID | Sev | Root cause | Fix (file:func) | Before → after tests |
|---|---|---|---|---|
| P0-1 | P0 | engine self-reported run_id used as authority; attestation only signed input; registry mutable, no history | `execution_record.py` (registry frozen + historical versions + tiers + issue_run_id); `evidence_chain.py:bind_engine_execution/verify` (run_id triad, descriptors) | `test_p0_execution_identity.py` 14 negative tests; pre-fix triad mismatch reproduced |
| P0-2 | P0 | SCORING_FAILED mapped to `score:0.0`; no execution receipt; workers inherited HMAC env | `hidden_scorer.py:score_bundle/_failed/_worker_env`; `hidden_arr_runner.py:ResearchExecutionReceipt`; `campaign.py` usable-gated stats | 5 negative tests; pre-fix 0-score reproduced |
| P1-3 | P1 | single PENDING JSONL row; no event chain, no terminal proof | `query_ledger.py` full FSM + `hidden_scorer.py` worker_started/finalize | 8 FSM tests; pre-fix tamper undetected |
| P1-4 | P1 | min_tasks/min_seeds configurable below 3; duplicate seeds; alpha silently clamped; corrected alpha widened | `campaign.py:CampaignConfig`, `paired_gate.py:paired_promotion_gate` | 10 bound tests; pre-fix config accepted min_tasks=1 |
| P1-5 | P1 | result dropped statistical_report/preregistration | `campaign.py:RSICampaignResult.to_dict/from_dict` | JSON round-trip test |
| P1-6 | P1 | self-report fields treated as verified judgments; execution validity reused design text; list[str] into dict scorer | `scientific_quality.py` (resolver/verifier hooks, schema normalize, counts, basis); `hidden_scorer.py:quality_judgment` | 5 schema tests |
| P1-7 | P1 | stale in-memory memory; verify only memory; seeds/run_id not bound | `research_memory.py:refresh_from_disk/verify_integrity/_append_locked`; `evidence_memory.py:ExperimentFact/_validate_seed_bindings` | 5 memory tests |
| P1-8 | P1 | manifest mis-stated baselines, self-hash, guessed EXECUTED, blanket STATIC_REVIEW | `tools/generate_full_manifest.py` rewritten + sidecar + review ledger | regenerated with real JUnit nodes |

## Test commands and real logs

```
PYTHONPATH=. python -m compileall -q research_runtime                 -> COMPILE_OK
PYTHONPATH=. python -m pytest tests/rt_tests/... research_runtime/... \
  --junitxml=/tmp/post405_junit.xml -q                                -> 373 passed, 1 skipped
```
1 skipped: pytest symlink privilege on Windows. Full JUnit: `/tmp/post405_junit.xml`.

## Source call-path map (critical transitions)

- Execution: `loop -> ExecutionRecorder.record/issue_run_id -> attestation -> EvidenceChain.bind_engine_execution -> verify(triad, raw, recorder, sig, descriptors) -> recompute(historical descriptor)`
- Hidden: `campaign -> issue_envelope -> run_hidden_task -> recorder.issue_run_id -> issue_execution_receipt -> HiddenScorer.score_bundle(receipt verify) -> QueryLedger.reserve/worker_started/finalize -> worker -> HMAC result`
- Statistics: `usable-only samples -> paired_promotion_gate(alpha corrected, min_tasks) -> result.to_dict/from_dict`
- Memory: `refresh_from_disk -> verify_integrity(disk) -> StoreLock -> chain re-verify -> durable append`

## BLOCKED / INCONCLUSIVE

1. Real LLM + SciNet++ E2E: BLOCKED (no key/torch/engine). No fake substitute.
2. Multi-OS / multi-Python CI matrix: BLOCKED (no runner).
3. VERIFIED_EXECUTION for a scientific claim: PARTIAL (needs external trusted boundary).
4. Independent evidence resolver / blind panel: NOT AVAILABLE -> judgments SCREENING_ONLY.
5. Cross-domain transfer / recursive improvement / research-memory causal gain: INCONCLUSIVE.

## Verdicts (separate)

- Engineering: PASS (370 tests; compile clean; line-by-line self-review + reverse audit)
- Execution Authenticity: PARTIAL (identity/proof enforced; origin of input still caller-supplied)
- Evidence Integrity: PARTIAL (chain/contract/attestation bound; no external evaluator)
- Hidden Evaluation Integrity: PARTIAL (fail-closed + FSM + receipts; process isolation only)
- Statistical Validity: PARTIAL (task-level n, preregistration, corrected alpha; no real data)
- Scientific Judgment: INCONCLUSIVE (no blind review / independent resolver)
- Research Memory: PARTIAL (durable consistency + applicability screening; no semantic transfer proof)
- Recursive Improvement: INCONCLUSIVE
- Cross-Domain Transfer: INCONCLUSIVE
- External Validation: BLOCKED

**Engineering PASS is not scientific capability PASS.**

Final commit SHA: see `git rev-parse HEAD` at delivery.
