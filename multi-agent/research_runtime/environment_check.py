"""Environment diagnostics: python -m research_runtime.environment_check

Reports capability availability WITHOUT exposing secrets and WITHOUT treating
missing dependencies as code failures. Separates:
  A) pure-Python module tests (no torch)
  B) ARR-07 / SciNet++ tests (need engine environment)
  C) real LLM E2E (need API config)
  D) RSI multi-generation campaigns (need task data + budget)
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any


def _module_version(name: str) -> str | None:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return "installed"


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_environment(*, root: Path | None = None) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parent.parent
    scinet_python = os.getenv("SCINET_PYTHON", "")
    llm_configured = bool(os.getenv("LLM_API_KEY", "").strip())

    torch_available = _has_module("torch")
    cuda_available = False
    torch_version = None
    if torch_available:
        try:
            import torch
            torch_version = torch.__version__
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            pass

    engine_reachable: bool | None = None
    engine_note = ""
    if scinet_python and Path(scinet_python).exists():
        engine_reachable = True
    else:
        engine_reachable = False
        engine_note = (
            "SCINET_PYTHON not set or path missing; SciNet++ real runs "
            "require a Python with torch + research_api engine")

    report: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "packages": {
            "pydantic": _module_version("pydantic"),
            "pytest": _module_version("pytest"),
            "torch": torch_version,
            "scipy": _module_version("scipy"),
            "yaml": _module_version("yaml"),
        },
        "engine": {
            "scinet_python": scinet_python or None,  # path only, no secrets
            "scinet_python_exists": bool(scinet_python and Path(scinet_python).exists()),
            "reachable": engine_reachable,
            "torch_available": torch_available,
            "cuda_available": cuda_available,
            "note": engine_note,
        },
        "llm": {
            "configured": llm_configured,
            "model": os.getenv("LLM_MODEL") or None,
            "base_url_set": bool(os.getenv("LLM_BASE_URL", "").strip()),
            "api_key_value": "<redacted>",  # NEVER print the key
        },
        "test_tiers": {
            "A_pure_python": {
                "ready": _has_module("pytest"),
                "command": (
                    "PYTHONPATH=. python -m pytest "
                    "research_runtime/protocols/tests "
                    "research_runtime/director/tests "
                    "research_runtime/autonomous/tests "
                    "research_runtime/analysis/tests "
                    "research_runtime/models/tests "
                    "research_runtime/memory/tests "
                    "research_runtime/rsi/tests "
                    "research_runtime/evaluation/tests "
                    "research_runtime/tests/test_arr_integration.py -q"),
            },
            "B_scinet_engine": {
                "ready": bool(engine_reachable and torch_available),
                "command": "PYTHONPATH=. python -m pytest research_runtime/arr07/tests -q",
                "blocked_reason": (None if engine_reachable and torch_available
                                   else engine_note or "torch not installed"),
            },
            "C_real_llm_e2e": {
                "ready": llm_configured,
                "blocked_reason": (None if llm_configured
                                   else "LLM_API_KEY not set"),
            },
            "D_rsi_campaign": {
                "ready": True,  # paired gates run with injected deterministic evaluator
                "note": ("real capability claims still require independent "
                         "review; mock evaluators verify protocol only"),
            },
        },
        "install": {
            "base": "pip install -r requirements.txt",
            "engine": "pip install -r vendor/scinet/requirements.txt  # into SCINET_PYTHON env",
        },
    }
    return report


def main() -> int:
    report = check_environment()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
