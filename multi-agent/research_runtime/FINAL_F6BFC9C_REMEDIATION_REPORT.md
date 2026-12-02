# F6BFC9C Consolidated P0/P1 Remediation — Final Report

Baseline: `f6bfc9caf454daab45bbfd3c459bd20ba4bcf8f4` (confirmed = HEAD = origin/main at start)
Branch: `fix/p0p1-hardening-f6bfc9c` (created from the fixed baseline; main not merged)
Environment: Python 3.13.14 (C:\Users\safe\.workbuddy\binaries\python), pydantic 2.12.5,
pytest 9.2.0, Windows. LLM_API_KEY unset; torch not installed; engine unreachable.

## 1. Defects fixed — root cause / file / function / before → after

| ID | Root cause | File / function | Before | After |
|---|---|---|---|---|
| P0-1 | hash-as-signature; add() accepted promoted states | memory/research_memory.py `add/commit_promoted`; evidence_memory.py `ValidationReceipt/EvidenceValidator.validate/promote`; new receipt_signer.py | any dict with 64-hex strings → SUPPORTED; bare SHA256 "signature" | add() always rejects promoted states; only promote→commit_promoted with HMAC-signed receipt (item/state/fact/manifest-digest/policy/validator/nonce), mandatory manifest re-verification, replay blocked across restart; no key = fail-closed |
| P0-2 | counts mapped to quality | rsi/scientific_quality.py (new); hidden_scorer.py `_quality_judgment`; arr_capability_evaluator.py `evaluate_arr_run` | `(n_questions+n_sel)/6` = quality; 100 empty questions raised score | content criteria per metric; structural integrity reported separately; non-objective metrics INCONCLUSIVE; contradiction lowers score |
| P1-3 | task identity masked; fragmented query registry; digest-as-signature | rsi/hidden_arr_runner.py `TaskEnvelope/run_hidden_task`; hidden_scorer.py `_register_query/_signed` | object.__setattr__ rewrote wrong task_id; score vs score_bundle had different dedup keys; bare SHA256 signature | envelope HMAC binds id/question/context/campaign/nonce; BOTH id and question exact or SCORING_FAILED; ONE persistent registry keyed (gen,arm,task,seed); HMAC-signed scores |
| P1-4 | contract SHA defaulted empty; evaluation_version conflated with SHA | evidence_chain.py `EvidenceChain/bind_engine_execution/verify`; autonomous/loop.py | `frozen_contract_sha=""` skipped gate; version string compared to SHA | mandatory 64-hex runtime-injected SHA; separate `evaluation_contract_sha256` in manifest+run; verify checks both; old evidence rejected under new contract |
| P1-5 | unsanitized IDs into paths; overwrite possible | evidence_chain.py `_safe_id/_contained/_exclusive_write/store_raw_data/record_run/persist_manifest/load_manifest` | `../../outside` absolute/symlink accepted; plain write_bytes | strict id charset, resolved-path containment, symlink rejection, exclusive create + fsync + atomic replace |
| P1-6 | resume restarted chain from empty prev | autonomous/loop.py budget ledger write/restore | prev_row_sha="" after resume | full verified history retained; new rows continue last row_sha; monotonic seq; objective/spec bound; O_APPEND+fsync |
| P1-7 | shared workdir mixed objectives | autonomous/loop.py objective binding | A's budget/state inherited by B | immutable binding; different objective archives old ledgers (.bak); same ID with changed spec/contract blocks resume |
| P1-8 | corrupt state silently discarded | autonomous/loop.py state restore | `except ...: pass`, ran with empty state + old budget | explicit VALID/MISSING/CORRUPT/OBJECTIVE_MISMATCH; CORRUPT/mismatch → RESUME_BLOCKED, original file untouched |

## 2. New tests and exact commands

```
PYTHONPATH=. python -m pytest research_runtime/memory/tests -q --disable-warnings
PYTHONPATH=. python -m pytest research_runtime/rsi/tests -q --disable-warnings
PYTHONPATH=. python -m pytest research_runtime/tests/test_evidence_chain.py -q --disable-warnings
PYTHONPATH=. python -m pytest research_runtime/autonomous/tests -q --disable-warnings
PYTHONPATH=. python -m pytest research_runtime/protocols/tests research_runtime/director/tests research_runtime/autonomous/tests research_runtime/analysis/tests research_runtime/models/tests research_runtime/memory/tests research_runtime/evaluation/tests research_runtime/discovery_engine/tests research_runtime/generic/tests research_runtime/arr_emb_rsi_01/tests research_runtime/arr_research_capability_03/tests research_runtime/tests/test_arr_integration.py research_runtime/tests/test_evidence_chain.py research_runtime/tests/test_scientific_validation.py research_runtime/tests/test_generalization.py -q --disable-warnings
PYTHONPATH=. python -m pytest research_runtime/rsi/tests -q --disable-warnings
PYTHONPATH=. python -m compileall -q research_runtime
```

New test classes: TestP0HMACReceiptAdversarial, TestP0ReceiptReplayAcrossRestart,
TestP0ScientificQualityAntiGaming, TestP1HiddenIdentityAndQueryRegistry,
TestP1ContractBindingAndPathSafety, TestP1ResumeContinuityAndIsolation.

## 3. Real results / logs / environment

- compileall: PASS
- Batch A (15 targets): 236 passed, 1 skipped (Windows symlink privilege), 1 warning
- Batch B (rsi): 48 passed
- Total: 284 passed, 1 platform-skipped
- Environment check: llm=False, torch=None, engine reachable=False

## 4. Full file coverage

Modified/created (all under `research_runtime/`):
`memory/receipt_signer.py` (new), `memory/research_memory.py`, `memory/evidence_memory.py`,
`memory/__init__.py`, `memory/tests/_receipt_fixture.py` (new),
`memory/tests/test_research_memory.py`, `memory/tests/test_evidence_memory.py`,
`rsi/scientific_quality.py` (new), `rsi/hidden_scorer.py`, `rsi/hidden_arr_runner.py`,
`rsi/arr_capability_evaluator.py`, `rsi/tests/test_campaign.py`,
`evidence_chain.py`, `tests/test_evidence_chain.py`,
`autonomous/loop.py`, `autonomous/tests/test_loop.py`, `tests/test_arr_integration.py`.

## 5. Key state-path call chains

- Promotion: `loop.py → EvidenceValidator.validate(promote) → ValidationReceipt.sign(HMAC) → ResearchMemoryStore.commit_promoted → HMAC verify + manifest re-verify + nonce → _append(hash chain)`
- Hidden scoring: `campaign → HiddenTask.from_config → issue_envelope(HMAC) → run_hidden_task(exact id+question) → HiddenScorer._register_query(persistent) → _quality_judgment → _signed(HMAC)`
- Evidence: `loop → EvidenceChain(frozen contract SHA) → bind_engine_execution → safe id/contained/exclusive write → verify(manifest+run+contract+raw)`
- Resume: `loop → objective binding check → state restore 4-state → ledger chain+seq check → budget restore`

## 6. Unfinished / BLOCKED

1. **Real engine E2E — BLOCKED**: no LLM key, no SciNet++/torch, engine unreachable. Per directive §9 no FakeRunner/fake evidence substitute; scientific capability remains INCONCLUSIVE.
2. **Multi-hidden-task statistical PASS**: single hidden task yields n=1 → INCONCLUSIVE; a genuine multi-task PASS path (per-(task,seed) pairing) is not implemented. Honest INCONCLUSIVE, not a fake PASS.
3. **Trust-root limits**: HMAC keys come from env (`ARR_RECEIPT_HMAC_KEY`, `ARR_HIDDEN_HMAC_KEY`). A process able to read the environment can forge. This is a software trust boundary, not hardware; reports do not claim unforgeability against a compromised host.
4. Legacy evidence without `evaluation_contract_sha256` is rejected (migration = not certifiable), as required by §4 acceptance.
5. **Legacy budget/state migration**: pre-f6bfc9c ledgers lack `seq/objective_id/spec_sha256` and pre-f6bfc9c `research_state.json` lacks `spec_sha256`; they are fail-closed and cannot auto-resume (CORRUPT/RESUME_BLOCKED). This is an explicit migration break, not accidental data loss: original files are left untouched and must be re-baselined/re-verified before resuming.
6. Hidden query-ledger persistence is OWNER-SCOPED: `run_recursive_harness_rsi_campaign` passes a stable root-scoped `hidden_query_ledger.jsonl`; standalone scorer instances use an isolated ledger so independent evaluations cannot poison each other. Signature keys (`ARR_HIDDEN_HMAC_KEY`) are required for real hidden dispatch; without one the verdict is INCONCLUSIVE, never a fake PASS.

## 7. Verdicts

- **Engineering correctness**: PASS — 284 tests green, compile clean, reviewed diffs.
- **Evidence integrity**: PARTIAL — path/contract binding enforced; raw metrics still re-read from a self-persisted raw file (A-2 external-evaluator gap from prior audit remains BLOCKED pending trusted evaluator).
- **Memory trustworthiness**: PARTIAL — HMAC + manifest re-verification + replay protection; bounded by env-key trust.
- **Hidden evaluation integrity**: PASS (structural) when `ARR_HIDDEN_HMAC_KEY` is configured — campaign issues a signed envelope, dispatch verifies task_id+question exactly, root-scoped query ledger persists across processes, scores are HMAC-signed, scientific criteria are content-based. Without the key, the hidden dimension is INCONCLUSIVE (no fake PASS).
- **Resume/budget correctness**: PASS — multi-restart chain + objective isolation + state machine verified.
- **Scientific capability verdict**: **INCONCLUSIVE** — no real engine E2E; no independent blind panel for subjective metrics.

Engineering repair is NOT a claim that ARR is a certified Autonomous Scientific Research System.
