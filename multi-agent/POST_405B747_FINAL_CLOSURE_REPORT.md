# ARR Post-405B747 Final Engineering Closure — Report

Start HEAD: `7ba425671f9fada92345fdd23d628be7adb3cf95`
Branch: `fix/post-405b747-remediation`
Base: `405b747cf643de417f5f2ee13e23b09061a78e2b` (main, NOT merged / NOT modified)
Environment: Windows / Python 3.13; no real LLM / SciNet++ / multi-OS CI matrix.

## Three invariants (user's explicit acceptance criteria)

1. **Forged execution cannot obtain VERIFIED_EXECUTION — HOLDS.**
   `CollectorIdentity` must be signed by an INDEPENDENT signer (separate key),
   pre-registered in `CollectorRegistry`; capture proof binds run/collector/
   engine/build/config/seed/raw-sha/time/nonce and is independently signed.
   No registry / no independent verifier / unknown collector / build mismatch
   => `ExecutionAuthenticationBlocked`. `EvidenceChain.verify` re-checks the
   proof and fails closed. Tested: N01, N03, N04, raw tamper, no-boundary.
2. **SCREENING_ONLY never yields scientific PASS — HOLDS.**
   `scientific_eligibility()` is the single non-bypassable gate: SCREENING_ONLY
   and STRUCTURAL_SCREENING (even 1.0) are excluded; ASSESSED requires an
   independent basis + verified evidence; blind metrics need a blind panel;
   no verified execution => INCONCLUSIVE. Campaign's `SCIENTIFIC_CAPABILITY`
   verdict derives ONLY from this gate. Tested: N07-N10 + campaign verdict.
3. **All scientific statistics derive from real, independent, recomputable
   evidence — PARTIAL/HOLDS structurally.** Gate now uses the project's tested
   Student-t inverse CDF (df=n-1, corrected alpha): n=3/alpha=0.016667 gives
   7.648796 (reference 7.649). Raw samples, df, t-critical, SE, n_tasks,
   n_seeds, multiplicity method and samples are serialized and JSON round-trip
   intact. The EVIDENCE itself remains screened-only (no real engine), so no
   scientific capability claim is made.

## Ten-task status matrix (before → after)

| Task | Original status | Action |
|---|---|---|
| P0-1 execution identity | PARTIALLY_FIXED (self-issued collector proof) | FIXED: independent trust boundary |
| P0-2 receipt + execution split | PARTIALLY_FIXED (receipt optional, self-reported runner) | FIXED: mandatory receipt + independent auth |
| P0-3 screening isolation | NOT_FIXED | FIXED: scientific_eligibility gate |
| P1-3 ledger FSM | PARTIALLY_FIXED (no transition/unsigned semantics) | FIXED: transitions + 3 persistence states |
| P1-4 Student-t | NOT_FIXED (normal approx) | FIXED: reuse tested t-inverse |
| P1-5 serialization | PARTIALLY_FIXED | FIXED: recomputation fields + tests |
| P1-6 scientific schema | PARTIALLY_FIXED (resolver never injected) | VERIFIED honest: no resolver => SCREENING_ONLY, excluded by P0-3 |
| P1-7 seed→EvidenceChain | PARTIALLY_FIXED (binding not verified) | FIXED: per-seed execution verifier |
| P1-8 manifest | PARTIALLY_FIXED (949/954 confusion) | FIXED: explicit lineage + archived count |
| CI | NOT_FIXED (fix branch absent) | FIXED: trigger + negative test targets |

## Changed source files
`execution_record.py`, `evidence_chain.py`, `rsi/hidden_scorer.py`,
`rsi/hidden_arr_runner.py`, `rsi/campaign.py`, `rsi/query_ledger.py`,
`rsi/paired_gate.py`, `rsi/scientific_quality.py`,
`memory/evidence_memory.py`, `.github/workflows/arr-research-runtime.yml`,
`tools/generate_full_manifest.py`, plus negative test files.

## Real test statistics
```
PYTHONPATH=. python -m compileall -q research_runtime  -> COMPILE_OK
PYTHONPATH=. python -m pytest <explicit 18 targets> --junitxml=... -q
  -> 408 passed, 1 skipped, 1 warning (Windows symlink privilege)
```
No fake runners. `test_m5_*_real_engine.py` are opt-in (skipped without keys)
and are not counted as PASS.

## Manifest (P1-8)
total tracked 961 = 949 baseline-present + 12 repair-added
(includes 5 final closure reports);
baseline 405b747 originally 954 = 949 present + 5 archived
(archive/temp-scripts-405b747). STATIC_REVIEW 13, EXECUTED 4,
NOT_REVIEWED 724, NOT_AUDITED 23, DOCUMENTED 164, DATA_ASSET 28.
manifest SHA-256 `f65926ae8bbc2eeecb0293cb17e5ecaace4b854af8d7a04ea4a608ae1a9d921d`
(sidecar verified). No self-hash inside the manifest.

## BLOCKED / honest limitations
- Independent collector/runner trust infrastructure: **not deployed** in this
  environment; VERIFIED_EXECUTION stays BLOCKED by design (no fake upgrade).
- Independent evidence resolver / blind panel: absent -> all judgments remain
  SCREENING_ONLY; `SCIENTIFIC_CAPABILITY = INCONCLUSIVE`.
- Real LLM / SciNet++ / multi-OS CI matrix: unavailable locally.
- CI YAML now triggers the fix branch and includes negative tests, but the
  GitHub-hosted run itself cannot be executed from this sandbox.

## Verdicts
Engineering: **PASS** (408 tests, compile clean, 3 invariants enforced in code).
Execution Authenticity: **PARTIAL** (identity/verification path enforced;
  trusted signer infra not deployed => VERIFIED BLOCKED).
Dispatch Receipt: **PARTIAL** (mandatory + bound; execution auth BLOCKED).
Scientific Scoring: **PASS** (screening isolated by construction).
QueryLedger: **PASS** (FSM + chain + unsigned semantics).
Statistical Gate: **PASS** (real Student-t + sample unit + duplicate reject).
Result Serialization: **PASS** (recomputable fields survive round-trip).
ScientificQuality: **PARTIAL** (schema strict; no external resolver).
EvidenceMemory: **PARTIAL** (verifier interface + per-seed checks; no real chain).
Manifest: **PASS**. CI: **PARTIAL** (YAML wired; hosted run not observed).
Scientific capability: **INCONCLUSIVE**. Engineering PASS != Scientific PASS.

Engineering Freeze: infrastructure work closes here. Next phase = real research.
