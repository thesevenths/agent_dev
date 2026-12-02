# RSI Statistical & Hidden-Task Protocol (P0-E / P0-F / P0-G / P0-H)

Status: **DESIGN (freeze before implementation)** — baseline HEAD `fece08c9f4f906ce1a9cba3a6fddc14563e1ba1c`.

## 1. Audited defects

- `rsi/campaign.py:497`: `arr_runner(final_harness, seed, arm)` — hidden tasks
  are NEVER passed to the ARR runner. ARR cannot perform research on them.
- `rsi/hidden_scorer.py:37-44`: hidden scoring is only
  `capability_score >= threshold` — the exact pattern task book §7 forbids.
- `rsi/campaign.py:577`: `verdicts[arm] = "PASS" if arm_mean > 0` — no MME/CI.
- `rsi/campaign.py` paired gate uses `task_id="hidden_terminal"` with varying
  seeds → treats correlated task-seed pairs as independent samples (§9 forbids).
- `evaluation/capability_report.py:evaluate_capability` has ZERO production
  callers — verifier-based capability verdict is dead code.
- Multiple comparison / multi-generation / multi-arm selection not corrected.

## 2. Required protocol

### Hidden task flow (P0-E)
1. Freeze hidden task set + scoring rubric + version BEFORE any arm runs.
2. Controlled ARR Runner receives ONLY the task prompt (question, context),
   NEVER the answer, rubric, or threshold. It performs the full research loop
   (discover → hypothesize → discriminate → design → execute → evidence → judge → memory).
3. Runner outputs a signed research artifact bundle (not a self-score).
4. Independent scorer process reads ONLY the artifact bundle + frozen rubric
   and scores; no access to training memory, improver, or prior scores.
5. One query per (arm, seed, terminal_version). Repeated queries → BLOCKED.
6. If isolation cannot be guaranteed → BLOCKED (not INCONCLUSIVE/PASS).

### Metric separation (P0-F)
- Structural metrics: schema completeness, artifact existence, protocol
  compliance, execution completeness. These are engineering checks.
- Scientific metrics: question value/novelty (independent literature check),
  hypothesis quality, theory discrimination, experiment validity, evidence
  judgment accuracy, counterexample discovery, failure utilization, memory
  improvement, recursive method improvement, cross-task/generalization,
  cross-domain transfer. Each requires independent evaluator + real execution
  + frozen/blind rubric + reproducible raw evidence.
- Field presence / string difference / hash change / file count / boolean
  NEVER prove a scientific metric.

### Statistics (P0-G)
- Primary endpoint frozen before run; single primary per comparison.
- Independent experimental unit = task; seeds within task are repeated
  measures, NOT independent n. Use paired bootstrap by task or cluster-robust
  method; report both task-level n and seed count.
- Preregister MME, alpha, sample size, stopping rule, failure handling.
- Multi-arm: pre-register comparison family + correction (Holm/Bonferroni).
- Multi-generation: pre-register which generation is terminal; selection bias
  corrected by evaluating the PROMOTED version only.
- Low power → INCONCLUSIVE. Negative transfer/regression reported.
- Every PASS traceable to raw paired observations (task_id, seed, both scores).

### Transfer (P0-H)
PASS requires real per-seed target execution with target baseline, same metric,
same budget, applicability evidence, and statistical gate. `applicability_match`
boolean and default seed arrays are NOT evidence.
