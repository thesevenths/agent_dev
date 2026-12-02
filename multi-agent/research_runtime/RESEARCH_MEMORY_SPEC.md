# Research Memory & State Promotion Specification (P0-B)

Status: **DESIGN (freeze before implementation)** — baseline HEAD `fece08c9f4f906ce1a9cba3a6fddc14563e1ba1c`.

## 1. Audited defects

- `memory/research_memory.py:add()` blocks SUPPORTED/REPLICATED only when
  `validator_evidence_sha` is empty — ANY non-empty string passes. This is a
  self-declared credential, explicitly forbidden by task book §4.
- `memory/evidence_memory.py:EvidenceValidator` fail-closed, but its only
  caller (`loop.py`) injects the chain verifier. Other callers can construct
  `EvidenceMemory(store)` with NO verifier and still write via `store.add`
  if they set `validator_evidence_sha` manually.
- JSONL reload (`ResearchMemoryStore.__init__`) parses rows without verifying
  an integrity chain — editing a historical line is undetectable.
- State transitions append a new version but `created_at` was updated only in
  promote; `parent_id` and `confidence` are caller-mutable.

## 2. Required design

```
KnowledgeItem (append-only, sealed row with row_sha + prev_sha)
  states allowed via plain add():
    PROPOSED, UNDER_TEST, INCONCLUSIVE, REFUTED, WEAKENED, SUPERSEDED
  SUPPORTED / REPLICATED: ONLY via StateMachine.promote(ValidationReceipt)

ValidationReceipt (minted ONLY by EvidenceValidator)
  knowledge_item_id      exact target (no cross-record reuse)
  evidence_manifest_sha  bound EvidenceManifest chain
  verification_rule_sha  frozen rule version
  verifier_id / evaluator_version
  verdict + reason + created_at
  seal + prev_receipt_sha chain
```

## 3. Enforced invariants

1. `add()` REJECTS any promoted state unconditionally (no string credential).
2. `promote()` requires a valid `ValidationReceipt` whose item_id == target
   and whose manifest verifies (re-verify raw data/hashes/metrics on read).
3. Reload verifies row_sha chain AND receipt chain; any break → load failure
   with BLOCKED verdict, not silent acceptance.
4. Every state change appends a new version; history immutable; counterexamples
   and failures are never pruned.
5. REFUTED / INCONCLUSIVE states are terminal for promotion (no resurrection).
6. Confidence is derived by the state machine from receipt strength, never
   taken from caller.

## 4. Forgery tests (must all FAIL)

arbitrary validator_evidence_sha; cross-item receipt reuse; cross-experiment
receipt reuse; JSONL history tamper; forged state field; modified parent_id;
forged confidence; INCONCLUSIVE→SUPPORTED; REFUTED→SUPPORTED.
