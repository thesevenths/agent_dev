"""Task-book §1: freeze an immutable source baseline before auditing.

Generates 8 JSON manifests. NEVER modifies production source. Re-running is
deterministic (all lists sorted; hashes are content-addressed).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # E:/agent_dev
PKG = ROOT / "multi-agent" / "research_runtime"
OUT = PKG  # manifests live beside the source


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True,
            timeout=60, check=False).stdout.strip()
    except Exception:
        return ""


def _is_tracked(rel: str) -> bool:
    return bool(_git("ls-files", "--error-unmatch", rel))


def build_source_manifest() -> dict[str, Any]:
    files = []
    for p in sorted(PKG.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if "__pycache__" in rel:
            continue
        files.append({
            "path": rel,
            "sha256": _sha_file(p),
            "size_bytes": p.stat().st_size,
            "is_test": p.name.startswith("test_") or "/tests/" in rel,
            "is_production": not (p.name.startswith("test_") or "/tests/" in rel),
            "tracked": _is_tracked(rel),
        })
    return {
        "generated_at": _now(),
        "branch": _git("branch", "--show-current"),
        "head": _git("rev-parse", "HEAD"),
        "origin_main": _git("rev-parse", "origin/main"),
        "git_status_porcelain": _git("status", "--porcelain").splitlines(),
        "git_log_10": _git("log", "--oneline", "-10").splitlines(),
        "head_verifiable": bool(_git("rev-parse", "HEAD")),
        "file_count": len(files),
        "production_count": sum(f["is_production"] for f in files),
        "test_count": sum(f["is_test"] for f in files),
        "untracked_files": [f["path"] for f in files if not f["tracked"]],
        "files": files,
    }


def build_source_hashes(manifest: dict[str, Any]) -> dict[str, Any]:
    prod = {f["path"]: f["sha256"] for f in manifest["files"] if f["is_production"]}
    return {
        "generated_at": _now(),
        "head": manifest["head"],
        "algorithm": "sha256",
        "production_file_count": len(prod),
        "aggregate_sha256": _sha_bytes(
            json.dumps(prod, sort_keys=True).encode()),
        "files": prod,
    }


def build_environment() -> dict[str, Any]:
    packages = {}
    # Use importlib.metadata directly -- avoids requiring pip on PATH.
    from importlib import metadata
    for dist in sorted(metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = dist.metadata["Name"]
        if name:
            packages[name.lower()] = dist.version
    scinet = sys.environ.get("SCINET_PYTHON") if hasattr(sys, "environ") else None
    import os
    scinet = os.environ.get("SCINET_PYTHON", "")
    torch_spec = importlib.util.find_spec("torch")
    return {
        "generated_at": _now(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "package_count": len(packages),
        "key_packages": {k: packages.get(k) for k in (
            "pydantic", "pytest", "scipy", "yaml", "torch",
            "langchain", "langgraph", "openai")},
        "torch_available": torch_spec is not None,
        "cuda_available": False,
        "scinet_python": scinet or None,
        "llm_configured": bool(os.environ.get("LLM_API_KEY")),
        "notes": "torch/CUDA availability determined by importlib; CUDA flag conservative false",
    }


def build_dependency_lock(env: dict[str, Any]) -> dict[str, Any]:
    reqs = ROOT / "multi-agent" / "requirements.txt"
    lines = reqs.read_text(encoding="utf-8").splitlines() if reqs.exists() else []
    return {
        "generated_at": _now(),
        "requirements_path": "multi-agent/requirements.txt" if reqs.exists() else None,
        "requirements_sha256": _sha_file(reqs) if reqs.exists() else None,
        "requirements": [l.strip() for l in lines if l.strip() and not l.startswith("#")],
        "installed_key_packages": env["key_packages"],
        "note": "Full installed tree recorded in ENVIRONMENT.json; this file locks declared requirements.",
    }


def build_test_inventory() -> dict[str, Any]:
    tests = []
    for p in sorted(PKG.rglob("test_*.py")):
        rel = p.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
            funcs = [n.name for n in ast.walk(tree)
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name.startswith("test_")]
            classes = [n.name for n in ast.walk(tree)
                       if isinstance(n, ast.ClassDef) and n.name.startswith("Test")]
        except SyntaxError as exc:
            funcs, classes = [], []
            tests.append({"path": rel, "parse_error": str(exc)})
        tests.append({
            "path": rel,
            "sha256": _sha_file(p),
            "test_functions": sorted(funcs),
            "test_classes": sorted(classes),
            "test_count": len(funcs),
        })
    seen: set[str] = set()
    dedup = []
    for t in tests:
        key = Path(t["path"]).name
        if key in seen and "parse_error" not in t:
            t = {**t, "note": "basename collision with an earlier test module"}
        seen.add(key)
        dedup.append(t)
    return {
        "generated_at": _now(),
        "test_file_count": len([t for t in dedup if "parse_error" not in t]),
        "total_test_functions": sum(t.get("test_count", 0) for t in dedup),
        "collection_warnings": [
            "test_loop.py basename collision between autonomous/tests and tests/ "
            "-- use --import-mode=importlib when collecting both",
        ],
        "files": dedup,
    }


STATUS_TOKENS = (
    "EXECUTED", "SUPPORTED", "REPLICATED", "VERIFIED", "PASS",
    "BLOCKED", "INCONCLUSIVE", "REFUTED", "WEAKENED", "ACTION_UNAVAILABLE",
    "NO_CHANGE", "CONFIRMED", "NOT_CONFIRMED",
)


def _scan_status() -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    producers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    consumers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(PKG.rglob("*.py")):
        if "__pycache__" in p.parts or "/tests/" in p.as_posix().replace("\\", "/"):
            continue
        rel = p.relative_to(ROOT).as_posix()
        try:
            src = p.read_text(encoding="utf-8")
            lines = src.splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            for tok in STATUS_TOKENS:
                # Producer heuristic: assignment/literal/status= toward the token
                if (f'"{tok}"' in line or f"'{tok}'" in line):
                    is_producer = any(x in stripped for x in (
                        f'= "{tok}"', f"= '{tok}'", f'status="{tok}"',
                        f"status='{tok}'", f'verdict="{tok}"',
                        f"verdict='{tok}'", f'"{tok}":', f"'{tok}':",
                        f'== "{tok}"', f"== '{tok}'"))
                    is_consumer = any(x in stripped for x in (
                        f'== "{tok}"', f"== '{tok}'", f'in ("{tok}"',
                        f"in ('{tok}'", f'.get("{tok}"', f".get('{tok}'"))
                    rec = {"file": rel, "line": i, "source": stripped[:200]}
                    if is_producer:
                        producers[tok].append(rec)
                    if is_consumer:
                        consumers[tok].append(rec)
    return dict(producers), dict(consumers)


def build_status_indexes() -> tuple[dict[str, Any], dict[str, Any]]:
    prod, cons = _scan_status()
    stamp = _now()
    return (
        {"generated_at": stamp, "tokens": sorted(prod),
         "counts": {k: len(v) for k, v in sorted(prod.items())}, "producers": prod},
        {"generated_at": stamp, "tokens": sorted(cons),
         "counts": {k: len(v) for k, v in sorted(cons.items())}, "consumers": cons},
    )


def build_call_graph() -> dict[str, Any]:
    """AST-based static call graph: module -> imported modules + called names.
    This is a REAL static edge set, not docstring/class-name inference."""
    modules: dict[str, dict[str, Any]] = {}
    for p in sorted(PKG.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if "__pycache__" in rel:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (SyntaxError, OSError):
            continue
        imports: set[str] = set()
        calls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                mod = ("." * (node.level or 0)) + (node.module or "")
                imports.add(mod)
                for a in node.names:
                    imports.add(f"{mod}.{a.name}")
            elif isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name):
                    calls.add(f.id)
                elif isinstance(f, ast.Attribute):
                    calls.add(f.attr)
        modules[rel] = {
            "imports": sorted(imports),
            "calls": sorted(calls),
            "sha256": _sha_file(p),
        }
    edges: list[dict[str, str]] = []
    mod_by_stem = {Path(k).stem: k for k in modules}
    for rel, info in modules.items():
        for imp in info["imports"]:
            target = mod_by_stem.get(imp.split(".")[-1])
            if target and target != rel:
                edges.append({"from": rel, "to": target, "kind": "import"})
    return {
        "generated_at": _now(),
        "method": "python_ast_static_import_and_call_extraction",
        "module_count": len(modules),
        "edge_count": len(edges),
        "modules": modules,
        "edges": edges,
        "note": "Static graph; dynamic dispatch/LLM-selected edges are NOT inferred.",
    }


def main() -> None:
    manifest = build_source_manifest()
    hashes = build_source_hashes(manifest)
    env = build_environment()
    dep = build_dependency_lock(env)
    inv = build_test_inventory()
    sp, sc = build_status_indexes()
    cg = build_call_graph()
    outputs = {
        "SOURCE_MANIFEST.json": manifest,
        "SOURCE_HASHES.json": hashes,
        "ENVIRONMENT.json": env,
        "DEPENDENCY_LOCK.json": dep,
        "TEST_INVENTORY.json": inv,
        "STATUS_PRODUCERS.json": sp,
        "STATUS_CONSUMERS.json": sc,
        "CALL_GRAPH.json": cg,
    }
    for name, payload in outputs.items():
        (OUT / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8")
    print(json.dumps({
        "written": sorted(outputs),
        "head": manifest["head"],
        "production_count": manifest["production_count"],
        "test_count": manifest["test_count"],
        "test_functions": inv["total_test_functions"],
        "call_graph_edges": cg["edge_count"],
        "status_tokens": sp["tokens"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
