# Real E2E Report

**BLOCKED** — no real external dependencies configured in this environment.

| Tier | Status | Requirement |
|---|---|---|
| Real LLM + ResearchDirector | BLOCKED | LLM_API_KEY / LLM_MODEL unset |
| Real SciNet++ experiment | BLOCKED | torch not installed, SCINET_PYTHON unset |
| RSI four-arm real comparison | BLOCKED | depends on above |
| Hidden unseen-task real evaluation | BLOCKED | depends on above |
| Cross-domain real transfer | BLOCKED | depends on above |

Startup commands (after provisioning):
```bash
export SCINET_PYTHON=<python-with-torch-and-research_api>
export LLM_API_KEY=<key> LLM_MODEL=<model>
cd E:/agent_dev/multi-agent
PYTHONPATH=. python -m pytest research_runtime/tests/test_real_llm_e2e.py -q
```

NO mock result is reported as real E2E. FakeRunner is not used.
