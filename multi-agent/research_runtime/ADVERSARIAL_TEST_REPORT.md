# Adversarial Test Report

All bypass PoCs from the three audit agents are recorded in
FINAL_P0_P1_GAP_REGISTER.md. Regression tests added for the repaired classes:

| Class | Adversarial test | Result |
|---|---|---|
| P0-B state credential | arbitrary string credential / cross-item receipt / tampered JSONL | rejected |
| P0-C replication | missing resolver / insufficient seeds | rejected |
| P0-D overrides/plan | untrusted handler injection / RUN_EXPERIMENT w/o plan | rejected |
| P0-E hidden | answer/rubric stripped from prompt; self-score ignored | pass |
| P0-E5/E6 GT leakage | oracle-identical diagnoses → INCONCLUSIVE; GT-leaked knowledge skipped | pass |
| P0-I budget | tampered ledger refuses resume | rejected |
| P0-J theory revision | no confirmed counterexample → PROPOSED only | pass |

All tests portable and deterministic (no real LLM/SciNet++). Run commands in
FULL_TEST_REPORT.md.
