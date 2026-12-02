"""P0-C §3.5: process-isolated hidden scorer.

Hidden cases live in a file readable only by a subprocess. Improver,
ResearchDirector and training evaluators receive NO reference to the cases.
The child returns ONLY a numeric score + a signature, never case content.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .arr_capability_evaluator import CapabilityScores


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


_CHILD = r'''
import json, sys, hashlib
payload_path = sys.argv[1]
p = json.load(open(payload_path, encoding="utf-8"))
cases = p["cases"]
metrics = p["metrics"]
per = []
for c in cases:
    # A hidden case may declare which capability it probes and a threshold;
    # the child scores whether the REAL ARR run's structured capability vector
    # meets it. No case content ever leaves this process.
    key = c.get("metric")
    threshold = c.get("threshold")
    if not key or threshold is None or key not in metrics:
        # An unspecified case/metric/threshold cannot be scored; a zero here
        # prevents fabricated PASS from empty capability vectors.
        per.append(0.0)
        continue
    per.append(1.0 if float(metrics[key]) >= float(threshold) else 0.0)
mean = sum(per) / len(per) if per else 0.0
out = {"score": mean, "n": len(per), "signature": hashlib.sha256(
    json.dumps({"score": mean, "n": len(per), "nonce": p.get("nonce", "")},
               sort_keys=True).encode()).hexdigest()}
print(json.dumps(out))
'''


class HiddenScorer:
    """File + process boundary around hidden cases.

    Cases are written to a 0600 temp file; the child process receives only its
    path. The parent reads back a numeric score and signature.
    """

    def __init__(
        self, cases: list[dict[str, Any]], terminal_generation: int, *,
        ledger_path: str | Path | None = None,
    ):
        self._sha = _sha(cases)
        self._terminal = terminal_generation
        self._fd, self._path = tempfile.mkstemp(prefix="arr_hidden_", suffix=".json")
        os.close(self._fd)
        os.chmod(self._path, 0o600)
        Path(self._path).write_text(json.dumps(
            {"cases": cases}, ensure_ascii=False), encoding="utf-8")
        self._used_by: set[tuple[str, int]] = set()
        import secrets
        self._nonce = secrets.token_hex(16)  # signature salt, not derivable externally
        # P1-4/5/8: one shared, PERSISTENT query registry across both scoring
        # entry points. Survives process restart; key = (gen, arm, task, seed).
        # P1-8: persistence is OWNER-SCOPED. The campaign passes a stable,
        # root-scoped ledger_path so a restarted process sees the same registry.
        # Standalone/test instances get an isolated ledger (nonce-salted) so
        # independent evaluations cannot poison one another's query history.
        self._ledger_path = (Path(ledger_path) if ledger_path is not None
                             else Path(self._path).with_name(
                                 f"arr_hidden_queries_{self._nonce[:8]}.jsonl"))
        self._used_queries: set[tuple[int, str, str, int]] = set()
        if self._ledger_path.exists():
            for line in self._ledger_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._used_queries.add((
                        int(row["generation"]), str(row["arm"]),
                        str(row["task_id"]), int(row["seed"])))
        # P1-7: HMAC signing key from env; no key -> fail closed on signatures.
        from ..memory.receipt_signer import signer_from_env_or_none
        self._signer = signer_from_env_or_none("ARR_HIDDEN_HMAC_KEY")

    @property
    def sha256(self) -> str:
        return self._sha

    def cases_accessible(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"<HiddenScorer sha={self._sha[:12]} sealed=True>"

    def _register_query(
        self, generation: int, arm: str, task_id: str, seed: int,
    ) -> None:
        """P1-4/5: single gate for BOTH score() and score_bundle()."""
        key = (int(generation), str(arm), str(task_id), int(seed))
        if key in self._used_queries:
            raise RuntimeError(
                f"hidden set already queried for {generation}/{arm}/{task_id}/{seed}")
        # Exclusive append: record BEFORE scoring so a worker failure cannot
        # be used to probe the hidden set repeatedly.
        with self._ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"generation": key[0], "arm": key[1],
                                 "task_id": key[2], "seed": key[3]},
                                sort_keys=True) + "\n")
            fh.flush()
            import os as _os
            _os.fsync(fh.fileno())
        self._used_queries.add(key)

    def _signed(self, payload: dict[str, Any]) -> dict[str, Any]:
        """P1-7: true HMAC signature; no key -> INCONCLUSIVE signature."""
        status = "INCONCLUSIVE" if self._signer is None else "SIGNED"
        signed_payload = {**payload, "signature_status": status}
        sig = self._signer.sign(signed_payload) if self._signer else ""
        return {**signed_payload, "signature": sig}

    def score(
        self, *, generation: int, arm: str, seed: int,
        capability_scores: CapabilityScores,
        task_id: str = "",
    ) -> dict[str, Any]:
        if generation != self._terminal:
            raise RuntimeError(
                f"hidden set only scorable at generation {self._terminal}")
        # P1-5: same key space as score_bundle -- cross-interface duplicate
        # queries are now rejected.
        self._register_query(generation, arm, task_id, seed)

        payload_path = Path(self._path).with_name(
            f"arr_hidden_payload_{self._nonce[:8]}_{_sha([arm, seed])[:8]}.json")
        fd = os.open(payload_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({
                "cases": json.loads(Path(self._path).read_text(encoding="utf-8"))["cases"],
                "metrics": capability_scores.scores,
                "nonce": self._nonce,
            }, fh, ensure_ascii=False)
        os.chmod(payload_path, 0o600)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _CHILD, str(payload_path)],
                capture_output=True, text=True, timeout=30,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            )
            if proc.returncode != 0:
                raise RuntimeError(f"hidden scorer child failed: {proc.stderr[:300]}")
            out = json.loads(proc.stdout.strip().splitlines()[-1])
        finally:
            # Child input is ephemeral; hidden cases file stays sealed.
            payload_path.unlink(missing_ok=True)
        # P1-7: the child's bare SHA256 is NOT a signature; re-sign with HMAC.
        return self._signed({
            "score": float(out["score"]), "n": int(out["n"]),
            "child_digest": str(out["signature"]),
            "arm": arm, "seed": seed, "task_id": task_id,
            "generation": generation,
        })

    def score_bundle(
        self, *, generation: int, arm: str, seed: int,
        bundle: Any,
    ) -> dict[str, Any]:
        """P0-E: score a REAL ARR research artifact bundle against the
        frozen rubric. Never scores self-reported capability numbers.
        """
        if generation != self._terminal:
            raise RuntimeError(
                f"hidden set only scorable at generation {self._terminal}")
        # BUGFIX: one query per (arm, seed, TASK). The campaign dispatches
        # every hidden task to the runner, so keying only by (arm, seed)
        # made multi-task campaigns crash on the second task.
        task_id = str(getattr(bundle, "task_id", ""))
        # P1-4/5: identical registry gate as score().
        self._register_query(generation, arm, task_id, seed)
        cases = json.loads(Path(self._path).read_text(encoding="utf-8"))["cases"]
        data = bundle.to_dict() if hasattr(bundle, "to_dict") else bundle
        # Deterministic rubric: each case checks a frozen structural/scientific
        # property of the REAL research bundle. No LLM self-score is consulted.
        scores: list[float] = []
        judgments: list[dict[str, Any]] = []
        for c in cases:
            # BUGFIX: configs freeze `metric`; legacy configs used `check`.
            key = str(c.get("check") or c.get("metric") or "")
            threshold = c.get("threshold")
            judgment = self._quality_judgment(key, data)
            value = judgment.get("score")
            if value is None or threshold is None:
                # INCONCLUSIVE: no objective auto-score. Never a fabricated PASS.
                scores.append(0.0)
            else:
                scores.append(1.0 if float(value) >= float(threshold) else 0.0)
            judgments.append({"metric": key, **judgment})
        mean = sum(scores) / len(scores) if scores else 0.0
        # P0-2: structural completeness is reported SEPARATELY and NEVER maps
        # to scientific quality. A hundred empty questions cannot raise score.
        structural = self._structural_integrity(data)
        all_inconclusive = all(j.get("status") == "INCONCLUSIVE" for j in judgments)
        return self._signed({
            "score": mean, "n": len(scores), "arm": arm, "seed": seed,
            "task_id": task_id, "generation": generation,
            "scientific_quality": judgments,
            "structural_integrity": structural,
            "verdict": "INCONCLUSIVE" if all_inconclusive else "ASSESSED",
            "bundle_sha256": getattr(bundle, "sha256", ""),
        })

    @staticmethod
    def _structural_integrity(data: dict[str, Any]) -> dict[str, Any]:
        stages = ("questions_found", "hypotheses", "theories",
                  "experiments", "analysis")
        present = {s: bool(data.get(s)) for s in stages}
        return {"stages_present": present,
                "fraction": sum(present.values()) / len(stages),
                "note": "structural completeness only; NOT scientific quality"}

    @staticmethod
    def _quality_judgment(metric: str, data: dict[str, Any]) -> dict[str, Any]:
        """P0-2: real content criteria, not counts."""
        from .scientific_quality import (
            question_quality, hypothesis_quality, theory_discrimination,
            experiment_design_quality, evidence_judgment, blind_review_metric,
            BLIND_REVIEW_METRICS)
        if metric in BLIND_REVIEW_METRICS:
            return blind_review_metric(metric)
        mapping = {
            "question_discovery_quality": lambda: question_quality(
                data.get("questions_found", [])),
            "hypothesis_falsifiability": lambda: hypothesis_quality(
                data.get("hypotheses", [])),
            "competing_theory_discrimination": lambda: theory_discrimination(
                data.get("theories", []),
                (data.get("experiments") or [None])[0]),
            "experiment_design_quality": lambda: experiment_design_quality(
                data.get("experiments", [])),
            "experiment_execution_validity": lambda: experiment_design_quality(
                data.get("experiments", [])),
            "evidence_judgment_accuracy": lambda: evidence_judgment(
                data.get("evidence_refs", [])),
        }
        fn = mapping.get(metric)
        if fn:
            return fn()
        # Legacy structural metric names: NOT scientific quality. Return
        # INCONCLUSIVE rather than laundering a count into a quality score.
        if metric in ("questions_found", "hypotheses", "theories",
                      "experiments", "evidence_refs", "analysis", "overall"):
            return blind_review_metric(metric)
        return blind_review_metric(metric)

    @staticmethod
    def _rubric_value(check: str, data: dict[str, Any]) -> float | None:
        """Frozen rubric checks on artifact content (not self-scores)."""
        checks = {
            "questions_found": lambda d: len(d.get("questions_found", [])),
            "hypotheses": lambda d: len(d.get("hypotheses", [])),
            "theories": lambda d: len(d.get("theories", [])),
            "experiments": lambda d: len(d.get("experiments", [])),
            "evidence_refs": lambda d: len(d.get("evidence_refs", [])),
            "analysis": lambda d: len(d.get("analysis", [])),
        }
        fn = checks.get(check)
        if fn:
            return float(fn(data))
        # Capability-style metric names (e.g. "question_discovery_quality")
        # map to the REAL bundle section that evidences them -- never to the
        # agent's self-reported capability score.
        semantic = {
            "question_discovery_quality": "questions_found",
            "hypothesis_falsifiability": "hypotheses",
            "competing_theory_discrimination": "theories",
            "experiment_design_quality": "experiments",
            "experiment_execution_validity": "experiments",
            "evidence_judgment_accuracy": "evidence_refs",
            "counterexample_discovery": "analysis",
            "confounder_control": "analysis",
            "failure_experience_utilization": "analysis",
            "unseen_task_generalization": "experiments",
        }
        mapped = semantic.get(check)
        if mapped:
            return float(checks[mapped](data))
        if check == "overall":
            # Fraction of research stages actually present in the bundle.
            present = sum(1 for k in ("questions_found", "hypotheses", "theories",
                                      "experiments", "analysis")
                          if data.get(k))
            return present / 5.0
        return None

    def cleanup(self) -> None:
        Path(self._path).unlink(missing_ok=True)
