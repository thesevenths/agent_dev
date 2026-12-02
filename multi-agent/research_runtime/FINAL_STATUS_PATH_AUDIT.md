# FINAL Status Path Audit

Producer/consumer index from STATUS_PRODUCERS.json / STATUS_CONSUMERS.json.

| Status | Producer sites | Consumer sites |
|---|---|---|
| EXECUTED | 9 | 3 |
| SUPPORTED | 4 | 5 |
| REPLICATED | 14 | 10 |
| VERIFIED | 11 | 6 |
| PASS | 27 | 13 |
| BLOCKED | 12 | 2 |
| INCONCLUSIVE | 32 | 2 |

Audit outcome (see FINAL_P0_P1_GAP_REGISTER.md for IDs):
- EXECUTED: no-op paths fixed via action contracts (D1/D3/K1/K2/J), plan gate.
- SUPPORTED/REPLICATED: now require bound ValidationReceipt, hash chain,
  second replication chain, and statistical power (B1/B2/B4/C1/C4).
- PASS: 27 sites audited; statistical PASS now task-grouped + Student-t (G1/G4),
  GT-leaked PASS downgraded to INCONCLUSIVE (E5/E6).
- BLOCKED/INCONCLUSIVE: preserved as honest fallbacks, not laundered to PASS.
