# Post-405B747 Statistical Validation Report

## Gate configuration (preregistered, enforced in CampaignConfig)
- min_tasks >= 3  (INDEPENDENT tasks; seeds are repeated measures within task)
- min_seeds >= 3  (repeats per task)
- seeds must be unique
- alpha in (0, 0.05], strictly validated (no silent clamp)
- Bonferroni correction across arms; corrected alpha < 0.001 => BLOCKED
- paired_promotion_gate requires min_tasks independent units; n is task count

## Critical-value handling
The paired gate uses a normal critical value z = inv_cdf(1 - alpha/2) with a
small-sample inflation factor (t(n-1)/1.96). A stricter corrected alpha widens
the confidence interval honestly; it never relaxes the threshold. When the
corrected alpha falls below the supported 0.001 floor the gate returns
INSUFFICIENT_POWER with an explicit BLOCKED reason.

## Pre-registration coverage
- Each arm vs STATIC_BASELINE (final gate)
- RECURSIVE_RSI vs HARNESS_OPTIMIZATION (causal gate, Bonferroni-corrected)
- Per-generation strategy improvement gate (alpha + min_tasks applied)
- Child improver unseen-task gate (alpha + min_tasks applied)
All final PASS claims are inside the multiple-comparison family.

## Raw observations retained
`RSICampaignResult.statistical_report["observations"]` holds every
(arm, task_id, seed, score) with real task identities (never `hidden_terminal`).
Excluded tasks (below min_seeds), effective task count, n_seeds, alpha,
correction method, mean_delta and confidence interval are recorded per gate and
survive `to_dict() -> JSON -> from_dict()` round-trip.

## Fail-closed sample admission
Only results with status=SCORED, signature_status=SIGNED, usable=True,
score is not None and n>0 enter `terminal_hidden_scores`. SCORING_FAILED /
INCONCLUSIVE / n==0 / unsigned results are recorded in the hidden access ledger
with their reasons but NEVER contribute a 0 to any mean or gate.

## Honest boundary
These are structural/statistical correctness guarantees. With no real LLM /
SciNet++ engine, no real paired observations exist, so every scientific
verdict stays INCONCLUSIVE. Statistical validity of the gate != evidence that
any research improvement occurred.
