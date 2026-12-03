# Post-405B747 Final Negative Test Report

All executed on Windows / Python 3.13 with real pytest (no mocks of the system
under test). Test-only HMAC keys are explicit.

| ID | Attack / error | Result |
|---|---|---|
| N01 | forged collector (unsigned identity) | PASS — ExecutionAuthenticationBlocked |
| N02 | raw observation tampered | PASS — proof/chain invalid |
| N03 | unknown runner engine identity | PASS — EXECUTION_AUTHENTICATION_BLOCKED |
| N04 | runner build SHA mismatch | PASS — EXECUTION_AUTHENTICATION_BUILD_MISMATCH |
| N05 | score_bundle without receipt | PASS — SCORING_FAILED / NO_RECEIPT |
| N06 | receipt reused on other identity | PASS — SCORING_FAILED (RECEIPT_INVALID) |
| N07 | SCREENING_ONLY score=1.0 | PASS — eligible_n=0, verdict INCONCLUSIVE |
| N08 | STRUCTURAL_SCREENING score=1.0 | PASS — no scientific PASS |
| N09 | ASSESSED without independent resolver | PASS — excluded |
| N10 | novelty without blind review | PASS — INCONCLUSIVE |
| N11 | worker_started without reservation | PASS — ValueError illegal transition |
| N12 | unsigned result | PASS — UNSIGNED_RESULT_PERSISTED, no SIGNED |
| N13 | duplicate finalize | PASS — illegal transition rejected |
| N14 | corrected-alpha Student-t | PASS — df=2/a=0.016667 -> 7.648796 (ref 7.649) |
| N15 | duplicate (task_id, seed) | PASS — INSUFFICIENT_POWER at public API |
| N16 | fabricated seed_run_id | PASS — not VERIFIED |
| N17 | seed vs execution record mismatch | PASS — not VERIFIED |
| N18 | partial seed evidence | PASS — not VERIFIED |
| N19 | manifest count mismatch | PASS — sidecar + count relation verified |
| N20 | CI missing key tests | PASS — workflow now includes P0 negative targets |

Additional: attested_input never auto-upgrades; campaign SCIENTIFIC_CAPABILITY
stays INCONCLUSIVE; Student-t serialization fields present; raw-hash and
attestation-invalid seed records rejected; mixed screening neither inflates
nor dilutes eligible scores.

Full suite: 414 passed, 1 skipped (Windows symlink privilege), 1 warning.
Skipped opt-in real-engine tests are NOT counted as PASS.
