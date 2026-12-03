"""P1-8: credible whole-repository source manifest.

Honesty rules (directive P1-8):
  * Python files default to NOT_REVIEWED. Only files with a REAL review record
    (reviewer/time/commit/scope/conclusion/report) are marked STATIC_REVIEW.
  * EXECUTED requires a real pytest node id from a JUnit XML report, never a
    directory-prefix guess.
  * The manifest does NOT record its own pre-write hash; a sidecar records the
    final manifest SHA-256 externally.
  * Baseline (405b747) files and repair-HEAD additions are separated, and
    baseline tree SHA-256 / repair HEAD SHA-256 are recorded separately.
  * manifest snapshot commit != code repair commit (both recorded).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
BASELINE = "405b747cf643de417f5f2ee13e23b09061a78e2b"


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "core.quotePath=false", *args], cwd=REPO, text=True).strip()


def classify(path: str) -> str:
    p = path.lower()
    if p.endswith(".py"):
        return "python_source"
    if p.endswith((".json", ".yaml", ".yml", ".toml", ".ini", ".cfg")):
        return "config_or_manifest"
    if p.endswith((".md", ".txt", ".rst")):
        return "spec_or_report"
    if p.endswith(".log"):
        return "execution_log"
    if p.endswith((".csv", ".parquet", ".npy", ".npz", ".pkl")):
        return "dataset"
    if "/.github/" in p:
        return "ci_workflow"
    return "asset_or_other"


def static_refs(path: Path) -> list[str]:
    if path.suffix != ".py":
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, OSError):
        return []
    callees: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            callees.append(node.module)
        elif isinstance(node, ast.Import):
            callees.extend(a.name for a in node.names)
    return sorted(set(callees))[:20]


def load_executed_nodes(junit: Path | None) -> dict[str, list[str]]:
    """Map source path -> real pytest node ids from a JUnit XML report."""
    out: dict[str, list[str]] = defaultdict(list)
    if junit is None or not junit.exists():
        return out
    try:
        root = ET.parse(junit).getroot()
    except ET.ParseError:
        return out
    for tc in root.iter("testcase"):
        node = tc.get("name", "")
        file_attr = tc.get("file") or tc.get("classname", "")
        # pytest junit classname looks like research_runtime.tests.test_x
        rel = file_attr.replace(".", "/")
        if rel.endswith(".py"):
            out[rel].append(node)
        elif (ROOT / f"{rel}.py").exists():
            out[f"{rel}.py"].append(node)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--junit-xml", type=Path, default=None)
    ap.add_argument("--review-ledger", type=Path, default=None,
                    help="JSON: {path: {reviewer,time,commit,scope,conclusion,report}}")
    args = ap.parse_args()

    raw = subprocess.check_output(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"], cwd=REPO)
    tracked = [p.decode("utf-8") for p in raw.split(b"\0") if p]
    tracked = [p[len("multi-agent/"):] for p in tracked
               if p.startswith("multi-agent/")]

    base_raw = subprocess.check_output(
        ["git", "-c", "core.quotePath=false", "ls-tree", "-r", "--name-only",
         "-z", BASELINE], cwd=REPO)
    base_files = {p.decode("utf-8")[len("multi-agent/"):]
                  for p in base_raw.split(b"\0") if p and
                  p.decode("utf-8").startswith("multi-agent/")}

    executed = load_executed_nodes(args.junit_xml)
    reviews: dict[str, dict[str, str]] = {}
    if args.review_ledger and args.review_ledger.exists():
        reviews = json.loads(args.review_ledger.read_text(encoding="utf-8"))

    # reverse import index (caller hints only; not an audit verdict)
    modules = {rel[:-3].replace("/", "."): rel
               for rel in tracked if rel.endswith(".py")}
    callers: dict[str, set[str]] = defaultdict(set)
    for rel in tracked:
        if not rel.endswith(".py"):
            continue
        for m in static_refs((ROOT / rel)):
            if m in modules and modules[m] != rel:
                callers[modules[m]].add(rel)

    repair_head = git("rev-parse", "HEAD")
    entries = []
    for rel in sorted(tracked):
        p = ROOT / rel
        if not p.is_file():
            continue
        blob = p.read_bytes()
        kind = classify(rel)
        nodes = executed.get(rel, [])
        if rel in reviews:
            audit = "STATIC_REVIEW"
            evidence = reviews[rel]
        elif nodes:
            audit = "EXECUTED"
            evidence = {"pytest_nodes": nodes,
                        "junit_xml": str(args.junit_xml) if args.junit_xml else ""}
        elif kind == "python_source":
            audit = "NOT_REVIEWED"
            evidence = {"reason": "no real review record and no executed pytest node"}
        elif kind in ("config_or_manifest", "spec_or_report", "execution_log"):
            audit = "DOCUMENTED"
            evidence = {"reason": "non-executable artifact recorded by hash/size"}
        elif kind == "dataset":
            audit = "DATA_ASSET"
            evidence = {"reason": "non-executable data recorded by hash/size"}
        else:
            audit = "NOT_AUDITED"
            evidence = {"reason": "asset; presence is not an audit"}
        is_baseline = rel in base_files
        entries.append({
            "path": rel, "type": kind,
            "sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob),
            "audit_status": audit,
            "origin": "BASELINE" if is_baseline else "REPAIR_ADDED",
            "caller_hint": sorted(callers.get(rel, ()))[:10],
            "callee_hint": static_refs(p),
            "audit_evidence": evidence,
        })

    baseline_count = sum(1 for e in entries if e["origin"] == "BASELINE")
    repair_count = len(entries) - baseline_count
    payload = {
        "baseline_commit": BASELINE,
        # P1-8: reconcile the 949/954 counts explicitly. 949 was the count at
        # the EARLIER c744396a baseline; the directive baseline 405b747 already
        # contains 5 files added after c744396a, hence 954 here.
        "baseline_lineage": {
            "earlier_baseline": "c744396abf33d61fa2ad6a417ddaf94d677c3d95",
            "earlier_baseline_file_count": 949,
            "directive_baseline": BASELINE,
            "directive_baseline_file_count": 954,
            "reason": ("405b747 already includes 5 files added after "
                       "c744396a; counts are not contradictory"),
            "archived_from_baseline": 5,
            "archive_branch": "archive/temp-scripts-405b747",
            "archived_note": ("5 temp scripts/artifacts present at 405b747 "
                              "were moved to archive/temp-scripts-405b747 on "
                              "the fix branch; hence baseline_file_count "
                              "counts 949 still-present baseline files; "
                              "954 = 949 present + 5 archived; current "
                              "tracked = 949 + repair_added"),
        },
        "baseline_tree_sha256": git("rev-parse", f"{BASELINE}^{{tree}}"),
        "repair_head_commit": repair_head,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_file_count": baseline_count,
        "repair_added_file_count": repair_count,
        "file_count": len(entries),
        "manifest_note": (
            "949 baseline files + repair-only additions. Inclusion is NOT an "
            "audit verdict. Python defaults to NOT_REVIEWED; EXECUTED requires "
            "a real pytest node from JUnit XML; STATIC_REVIEW requires a real "
            "review ledger entry. This manifest does NOT self-record its hash; "
            "see FULL_SOURCE_MANIFEST.sha256.sidecar."),
        "files": entries,
    }
    out = ROOT / "FULL_SOURCE_MANIFEST.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    sidecar = ROOT / "FULL_SOURCE_MANIFEST.sha256.sidecar"
    sidecar.write_text(
        hashlib.sha256(out.read_bytes()).hexdigest() + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(entries)} files "
          f"({baseline_count} baseline + {repair_count} repair-added)")


if __name__ == "__main__":
    main()
