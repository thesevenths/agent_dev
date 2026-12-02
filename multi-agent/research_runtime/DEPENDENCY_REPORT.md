# Dependency Report

- Python: 3.13.14 (C:\Users\safe\.workbuddy\binaries\python\versions\3.13.12\python.exe)
- Installed packages: 287; key: {'langchain': '1.4.2', 'langgraph': '1.2.12', 'openai': '3.42.0', 'pydantic': '2.12.5', 'pytest': '9.2.0', 'scipy': '1.16.3', 'torch': None, 'yaml': None}
- torch: False; CUDA: False
- SCINET_PYTHON: None; LLM configured: False

Exact declared requirements + SHA: DEPENDENCY_LOCK.json. Full installed tree:
ENVIRONMENT.json.

Compatibility note: LangChain/LangGraph/OpenAI SDK are NOT installed; no claim
of compatibility is made. Real E2E is BLOCKED until a clean environment with
`pip install -r requirements.txt` plus engine+LLM is provisioned.
