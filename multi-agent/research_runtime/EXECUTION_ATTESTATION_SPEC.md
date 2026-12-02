# Execution Attestation Specification (P0-A / P0-C / P0-E)

Status: **DESIGN (freeze before implementation)** — baseline HEAD `fece08c9f4f906ce1a9cba3a6fddc14563e1ba1c`.

## 1. Problem (audited)

Current code accepts plain dicts from engine callbacks as evidence:
- `director/action_handlers.py:handler_run_experiment` copies `run_id`, `metrics`,
  `raw_data_hash`, `code_commit`, `dataset_version`, `configuration_hash`,
  `engine_version`, `evaluation_version`, `random_seeds` from an arbitrary dict.
- `evidence_chain.py:bind_engine_execution` persists those caller values; the
  authoritative hash is the persisted bytes, but every OTHER field is a claim.
- `capability_report.py:evaluate_capability` boolean `independent_review` and
  `verify_finding` boolean `independent` are still credentials in some paths.
- `evidence_chain.py` REPLICATED checks only 4 non-empty string fields in
  `verification_record`, with NO second evidence chain.

## 2. Trust model

Only a registered `ExecutionRecorder` may mint an `ExecutionAttestation`.
It MUST observe the engine invocation directly (wrapper around the callable),
capture raw observations before any transformation, and seal the record.
No caller-supplied dict field is trusted for identity/version/hash.

## 3. Data structures (to implement)

```
RawObservationStore  append-only, sealed, path confined to store root
DatasetManifest      dataset_id, version, split_hash, source_sha256 (sealed)
CodeManifest         code_commit, code_sha256 (from running process, sealed)
ConfigurationManifest config_sha256, frozen contract sha (sealed)
EvaluatorManifest    evaluator_id, version, code_sha256 (sealed)
ExecutionAttestation engine_id, run_id (RECORDER-GENERATED), decision_id,
                     question/hypothesis/theory/experiment ids, raw_obs_hash,
                     dataset/config/code/evaluator manifest hashes, seeds,
                     started/finished, exit_status, sealed + prev_hash chain
EvidenceManifest     attestation hash + metrics_recomputation_record;
                     metrics recomputed by frozen evaluator from raw obs
ValidationReceipt    bind (knowledge_item_id, evidence_manifest_sha,
                     validation_rule_version, verifier_id, verdict, seal)
```

## 4. Reading rules (fail-closed)

1. Re-verify seal on EVERY read (not just at write).
2. Re-verify hash chain continuity (prev_hash == previous row seal).
3. Recompute metrics from RawObservationStore with frozen evaluator.
4. Compare manifest fields against attestation, not against caller claims.
5. Missing/mismatch → BLOCKED/INCONCLUSIVE, never PASS.

## 5. Forgery tests (must all FAIL to pass)

- fake metrics / run_id / raw_data_hash / code_commit / dataset_version /
  evaluator_version in engine dict;
- mutate raw data / run record / manifest / ledger chain / parent_id;
- reuse another experiment's attestation or ValidationReceipt;
- cross-record receipt reuse; arbitrary validator_evidence_sha string.

## 6. Implementation order

P0-A module → P0-B state machine → P0-C replication → P0-D action contracts.
Each defect gets its own commit (task book §16).
