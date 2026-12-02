# FULL Test Report

Environment: Python 3.13.14, pydantic 2.12.5, pytest 9.2.0, scipy 1.16.3.
Compile: `PYTHONPATH=. python -m compileall -q research_runtime` — PASS.

Commands (tiers A–C executed, D–H BLOCKED):

A. Pure unit + runtime integration:
```
PYTHONPATH=. python -m pytest research_runtime/protocols/tests research_runtime/director/tests research_runtime/autonomous/tests research_runtime/analysis/tests research_runtime/models/tests research_runtime/memory/tests research_runtime/evaluation/tests research_runtime/discovery_engine/tests research_runtime/generic/tests research_runtime/arr_emb_rsi_01/tests research_runtime/arr_research_capability_03/tests research_runtime/tests/test_arr_integration.py research_runtime/tests/test_evidence_chain.py research_runtime/tests/test_scientific_validation.py research_runtime/tests/test_generalization.py -q --disable-warnings
```

B. RSI integration: `PYTHONPATH=. python -m pytest research_runtime/rsi/tests -q`

C. Adversarial: see ADVERSARIAL_TEST_REPORT.md.

D. Real LLM E2E — BLOCKED. E. SciNet++ — BLOCKED. F/G/H — BLOCKED.

Note: collecting the WHOLE tree at once hits a pre-existing `test_loop.py`
basename collision and a missing-torch collection error in historical tests.
These are unrelated to this change set; tiered commands above collect cleanly.
