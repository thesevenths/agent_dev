# FINAL Acceptance Report — ARR Full-Repo Audit & P0/P1 Repair

Branch: `fix/arr-core-capability-closure`
Baseline: `fece08c9f4f906ce1a9cba3a6fddc14563e1ba1c` (frozen, see SOURCE_MANIFEST.json)
Working HEAD: see `git rev-parse HEAD` at read time (report ships with code).

## Verdict definitions

- **STATIC_PASS**: source-level behavior verified by deterministic tests.
- **DYNAMIC_PASS**: requires REAL LLM + SciNet++ execution. **NOT ACHIEVED** (BLOCKED).
- **BLOCKED**: required external trust root / real dependency unavailable.
- **INCONCLUSIVE**: mechanism implemented, scientific effect unproven.
- **FAIL**: adversarial test shows a bypass remains.

## Final status

| Dimension | Status | Evidence |
|---|---|---|
| Full-repo static audit | STATIC_PASS | 3 independent agents + lead; FINAL_SOURCE_AUDIT.md |
| Baseline freeze (8 manifests) | STATIC_PASS | SOURCE_MANIFEST/HASHES/ENV/DEPS/TEST_INVENTORY/STATUS_*/CALL_GRAPH |
| Frozen gap register | STATIC_PASS | FINAL_P0_P1_GAP_REGISTER.md (40 P0, 20+ P1) |
| P0-B state credential + hash chain | INCONCLUSIVE | bound ValidationReceipt/reload verified structurally; seal recomputable without external trust root (see §Remaining gaps) |
| P0-C replication + power | STATIC_PASS | resolver required, >=3 seeds + uncertainty |
| P0-D1/D3 overrides + plan gate | STATIC_PASS | allowlist + approved plan, 2 adversarial tests |
| P0-E hidden task dispatch | STATIC_PASS | HiddenTask strips answer/rubric, bundle scoring, self-score ignored |
| P0-E5/E6 GT leakage | STATIC_PASS | oracle-identical detection → INCONCLUSIVE; GT-leaked knowledge rejected |
| P0-F capability contract | STATIC_PASS | evaluate_capability wired; science stays INCONCLUSIVE w/o verifier |
| P0-G1 task-seed grouping | STATIC_PASS | paired_gate group_by_task + terminal gates; single task → INCONCLUSIVE |
| P0-G4 z/t statistic | STATIC_PASS | Student-t critical; n<3 never significant |
| P0-H1/H2/H3 transfer | STATIC_PASS | real seed_records + applicability_evidence; default arrays/boolean rejected |
| P0-I budget/state integrity | INCONCLUSIVE | hash chain blocks naive tampering; no external trust root, so a writer can recompute the full chain |
| P0-J/K1/K2 action contracts | STATIC_PASS | real counterexample, bound verification, strategy diff |
| P0-A1/A2 execution trust root | **BLOCKED** | self-attestation loop; needs server-signed run-id + external evaluator. No HSM/service in env. |
| Real LLM E2E | **BLOCKED** | LLM_API_KEY unset |
| Real SciNet++ E2E | **BLOCKED** | torch absent, SCINET_PYTHON unset |
| RSI four-arm real comparison | **INCONCLUSIVE** | protocol implemented; real runs blocked |
| Scientific capability certification | **INCONCLUSIVE** | no independent scientific evaluator available |

## Honest conclusion

Engineering repair is **substantially complete** for all P0 defects that can be
fixed in pure software. 6 P0 items (execution identity/self-attestation and
oracle-leakage design) require an external trust root or experiment redesign and
are explicitly **BLOCKED**, not papered over. No scientific capability is claimed
as PASS without independent evidence.

## Remaining known gaps (honest)

1. **A-1/A-2 execution trust root (BLOCKED)**: engine dict self-attestation
   remains. A server-signed run-id / external evaluator is required; no such
   service exists in this environment. Do NOT claim forged-proof execution.
2. **Multi-hidden-task statistical PASS**: the terminal gate now correctly
   refuses a single hidden task (n=1 → INCONCLUSIVE), but the campaign stores
   hidden scores per seed, not per (task,seed), so a genuine multi-task PASS
   path is not yet implemented. This is an honest INCONCLUSIVE, not a fake PASS.
3. **Real E2E**: all scientific-effect claims remain INCONCLUSIVE (no LLM/SciNet++).
4. **Hash-chain trust anchor (B-1/B-2/I-1/I-2)**: the memory/budget chains and
   ValidationReceipt are content-addressed but not externally signed. Any process
   that can write the JSONL can also recompute the chain. They block accidental
   or naive tampering (adversarial tests pass) but CANNOT satisfy a strict
   "unforgeable" claim. Classified INCONCLUSIVE, not STATIC_PASS.
5. **Hidden multi-task campaign**: fixed a crash (dedup key now includes task_id)
   and a rubric key mismatch (`metric` vs `check`); both have regression tests.
   The campaign still stores hidden scores per seed, so genuine multi-task
   statistical PASS remains unimplemented (single task → INCONCLUSIVE).

**Engineering closure ≠ autonomous-research capability certification.**
