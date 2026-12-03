# Second Reverse Audit & Consolidated Remediation — Final Report

Baseline: `c744396abf33d61fa2ad6a417ddaf94d677c3d95` (confirmed = HEAD = origin/main at start)
Branch: `fix/second-reverse-audit-c744396a` (created from exact baseline; main not merged)
Environment: Python 3.13 (Windows); LLM_API_KEY unset; SciNet++/torch unavailable;
multi-OS/multi-Python CI matrix not available locally (no CI runner credentials).

## 1. Defect register (severity / root cause)

| ID | Severity | Root cause | Fix |
|---|---|---|---|
| A | P0 | Receipt was a detached argument; bound only id/state/fact, not the committed payload; no store identity; nonce in memory only | Receipt taken only from `item.validation_receipt`; HMAC binds full payload via `promoted_item_sha256` + `store_id`; SQLite-free cross-process `StoreLock`; nonce verified on durable disk; fsync before in-memory mutation |
| B | P0 | `engine_output.metrics` persisted as "raw data" and recomputed from itself — self-attestation | New `execution_record.py`: frozen `MetricRecomputer` registry + `ExecutionRecorder` signed attestation with recorder-owned run_id; raw observations only; recompute ignores engine metrics; missing recomputer/raw => BLOCKED |
| C | P1 | `score_bundle()` scored in parent process; different trust boundary than `score()` | Bundle scoring moved into the isolated worker; parent never reads cases; worker returns only score/status/task/bundle sha/rubric sha/signed result; timeout/crash => SCORING_FAILED |
| D | P1 | No per-task rubric binding; a bundle could meet another task's rubric | Worker selects rubric by exact `task_id`; unknown/duplicate/missing ids fail closed; results stored per (task, seed) |
| E | P1 | JSONL + in-memory set not atomic across processes | SQLite `QueryLedger` with `UNIQUE(campaign,hidden_set,gen,arm,task,seed)` + `BEGIN IMMEDIATE`; hash-chained signed records; tamper/delete fails closed |
| F | P1 | Hidden scores averaged across tasks per seed; `hidden_terminal` placeholder id; single task with many seeds could look powered | Per (arm, task_id, seed, score) records; paired on identical task+seed; task-level independent units; preregistered min_tasks/mme/alpha/stopping/Bonferroni; single task always INCONCLUSIVE; Bonferroni-corrected alpha passed into the
  gate (PROMOTE remains reachable with sufficient task-level evidence) |
| G | P1 | `supports_conclusion` / `distinguishes_theories` self-reported booleans treated as credentials; criteria unconditionally True; unknown metrics mixed into score | Evidence judgment requires real evidence_id + raw_observation_ref + claim; theory discrimination requires actual results matching predictions; criteria reflect checks; unknown => INCONCLUSIVE excluded from denominator |
| H | P1 | Empty applicability auto-passed; one-token overlap authorized transfer | `applicability_verdict`: empty=UNKNOWN; one token insufficient; >=2 conditions; out-of-range/counterevidence veto; state-aware target verification; per-item verdict+reason |
| I | P0 | ARR 1.0 rebuild dropped `content_sha256` | Restore canonical stored hash + version; recompute and reject drift; Critic review hash must equal emitted hash |
| J | P1 | SOURCE_MANIFEST covered 484 of 949 files | `FULL_SOURCE_MANIFEST.json` covers all 949 tracked files with path/type/sha256/size/audit status/caller/callee/test evidence |

## 2. File-level audit ledger

`FULL_SOURCE_MANIFEST.json` (954 entries: all 949 baseline files + 5 repair
  files, baseline_commit=c744396a, repair_head recorded separately). Status distribution:
STATIC_REVIEW 527, DOCUMENTED 159, NOT_EXECUTED 158, EXECUTED 56,
DATA_ASSET 27, NOT_AUDITED 22, NEW_REPAIR_FILE 5. Inclusion is explicitly NOT an audit verdict.

## 3. Critical state call paths

- Promotion: `EvidenceMemory.promote → ValidationReceipt(promoted_item_sha256, store_id) → sign → embed → store.commit_promoted → StoreLock → HMAC+manifest+nonce verify → fsync append → memory update`
- Execution/evidence: `loop → ExecutionRecorder.record(raw_observations) → attestation → EvidenceChain.bind_engine_execution → verify(attestation signature, raw digest, recomputed metrics, contract)`
- Hidden: `campaign → issue_envelope(HMAC) → run_hidden_task(exact id+question) → HiddenScorer → QueryLedger.register(BEGIN IMMEDIATE) → worker(scored against own rubric) → HMAC result`
- Statistics: `GenerationRecord(arm,task,seed,score) → paired by task+seed → task-level n → preregistered gate`

## 4. Exact test commands and real logs

```
PYTHONPATH=. python -m compileall -q research_runtime   -> COMPILE_OK
... test_arr_1_0_protocol.py::TestRealLocalDomains::test_real_end_to_end_research_task_in_ci -> 1 passed
... full research_runtime suite (16 targets) -> 305 passed, 1 skipped, 1 warning
```
Skipped: Windows symlink creation privilege. Full logs: command output above;
new test classes: TestAReceiptIntegrity, TestBExecutionAttestation,
TestCDEIsolationLedgerTasks, TestFMultiTaskStatistics,
TestGScientificRubricAntiSelfReport, TestHApplicabilitySafeMemory.

## 5. Full CI matrix

BLOCKED — no CI runner / multi-OS Python matrix available in this environment.
Only Windows Python 3.13 executed. No claim of cross-platform certification.

## 6. Real LLM + SciNet++ E2E

BLOCKED — LLM_API_KEY unset, torch/SciNet++ unavailable. No FakeRunner or
fabricated evidence was substituted. Scientific capability remains INCONCLUSIVE.

## 7. Hidden multi-task evaluation report

Implemented task-level statistics with real task identities. No scientific
result reported: no real engine E2E, and single-task / insufficient-task
campaigns are correctly INCONCLUSIVE by preregistration.

## 8. Execution attestation & raw recomputation report

Frozen recomputers: generic.mean/mse, prediction.mse/rmse/accuracy,
trading.total_return, simulation.trajectory_mean. Recorder HMAC key from
`ARR_EXECUTION_HMAC_KEY`; no key => no chain binding => no promotion.
Engine metrics are never accepted as raw observations.

## 9. Remaining BLOCKED items

1. Real LLM/SciNet++ E2E, all scientific capability dimensions.
2. Full OS/Python CI matrix.
2a. Production engines do not emit `raw_observations`, so the attested
   promotion path is BLOCKED for real runs until an engine adapter supplies
   genuine predictions/targets/trades/trajectories. No fake adapter added.
3. External trust root: HMAC keys from environment; a host compromise can forge.
4. Recomputer `source_sha256` is file-level; fine-grained function-body diffing
   requires a stronger source registry.
5. Legacy budget/state and JSONL hidden ledgers are fail-closed (no auto migration).

## 10. Verdicts (separate)

- Engineering correctness: PASS — 305 tests green; compile clean; per-item diff reviewed.
- Execution attestation integrity: PARTIAL — attestation + recomputation enforced; external trust root not available.
- Evidence integrity: PARTIAL — path/contract/attestation bound; raw data still self-persisted by recorder (no external evaluator).
- Memory trustworthiness: PARTIAL — full-item HMAC + store binding + applicability gate; env-key trust boundary.
- Hidden evaluation integrity: PARTIAL — worker isolation, per-task rubric, transactional ledger; no cross-platform container isolation.
- Statistical validity: PARTIAL — task-level n and preregistration implemented; Bonferroni recorded conservatively (paired_gate alpha not parameterized).
- Scientific judgment: INCONCLUSIVE — self-report removed; no blind panel.
- Research memory improvement: INCONCLUSIVE — no real E2E measurement.
- Recursive improvement: INCONCLUSIVE — no diagnosable real bottleneck run.
- Cross-domain transfer: INCONCLUSIVE — applicability gate implemented; target verification absent.

**No scientific capability PASS is claimed. Engineering repair is not scientific certification.**

Final commit SHA: see `git rev-parse HEAD` at push time.
