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


_SECRET_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")


def _worker_env() -> dict[str, str]:
    """P0-2: untrusted scoring workers must NOT inherit HMAC/secret keys.

    Only PYTHONPATH is needed for the child to import research_runtime; all
    secret-bearing variables are dropped even though the worker is in-process
    launched. This is a defence-in-depth boundary, not container isolation.
    """
    env = {k: v for k, v in os.environ.items()
           if not any(m in k.upper() for m in _SECRET_ENV_MARKERS)}
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    return env


_CHILD = r'''
import json, sys, hashlib
payload_path = sys.argv[1]
p = json.load(open(payload_path, encoding="utf-8"))
cases = p["cases"]
metrics = p["metrics"]
per = []
for c in cases:
    key = c.get("metric")
    threshold = c.get("threshold")
    if not key or threshold is None or key not in metrics:
        per.append(0.0)
        continue
    per.append(1.0 if float(metrics[key]) >= float(threshold) else 0.0)
mean = sum(per) / len(per) if per else 0.0
out = {"score": mean, "n": len(per), "signature": hashlib.sha256(
    json.dumps({"score": mean, "n": len(per), "nonce": p.get("nonce", "")},
               sort_keys=True).encode()).hexdigest()}
print(json.dumps(out))
'''

# C: bundle scoring runs in the SAME isolated worker boundary as score().
# The worker reads the sealed cases file itself and returns ONLY the literal
# fields below -- never case content, answer or rubric text.
_CHILD_BUNDLE = r'''
import json, os, sys, hashlib
payload_path, cases_path = sys.argv[1], sys.argv[2]
p = json.load(open(payload_path, encoding="utf-8"))
cases_blob = json.load(open(cases_path, encoding="utf-8"))
from research_runtime.rsi.scientific_quality import (
    question_quality, hypothesis_quality, theory_discrimination,
    experiment_design_quality, evidence_judgment, blind_review_metric,
    BLIND_REVIEW_METRICS)
from research_runtime.rsi.hidden_scorer import quality_judgment, structural_integrity
task_id = str(p["task_id"])
all_cases = cases_blob.get("cases", [])
# D: select ONLY the rubric belonging to this exact task_id.
mine = [c for c in all_cases if str(c.get("id", "")) == task_id]
if len(mine) != 1:
    print(json.dumps({"status": "SCORING_FAILED",
                      "reason": "unknown_or_duplicate_task_id",
                      "task_id": task_id}))
    sys.exit(0)
rubric_sha = hashlib.sha256(json.dumps(
    mine[0], sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
data = p["bundle"]
scores, judgments = [], []
for c in mine:
    key = str(c.get("check") or c.get("metric") or "")
    threshold = c.get("threshold")
    j = quality_judgment(key, data)
    v = j.get("score")
    # G: unknown/non-objective metrics are INCONCLUSIVE and EXCLUDED from the
    # assessed denominator -- never converted to 0 and averaged as assessed.
    if v is None or threshold is None:
        judgments.append({"metric": key, **j,
                          "counted_in_score": False})
        continue
    scores.append(1.0 if float(v) >= float(threshold) else 0.0)
    judgments.append({"metric": key, **j, "counted_in_score": True})
mean = sum(scores) / len(scores) if scores else 0.0
all_inc = all(j.get("status") == "INCONCLUSIVE" for j in judgments)
out = {
    "score": mean, "n": len(scores), "status": "SCORED",
    "task_id": task_id,
    "bundle_sha256": hashlib.sha256(json.dumps(
        data, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest(),
    "rubric_sha256": rubric_sha,
    "scientific_quality": judgments,
    "structural_integrity": structural_integrity(data),
    "verdict": "INCONCLUSIVE" if all_inc else "ASSESSED",
}
print(json.dumps(out))
'''


def structural_integrity(data: dict[str, Any]) -> dict[str, Any]:
    stages = ("questions_found", "hypotheses", "theories",
              "experiments", "analysis")
    present = {s: bool(data.get(s)) for s in stages}
    return {"stages_present": present,
            "fraction": sum(present.values()) / len(stages),
            "note": "structural completeness only; NOT scientific quality"}


def quality_judgment(metric: str, data: dict[str, Any]) -> dict[str, Any]:
    """Content-based judgment; non-objective metrics stay INCONCLUSIVE."""
    from .scientific_quality import (
        question_quality, hypothesis_quality, theory_discrimination,
        experiment_design_quality, execution_validity, evidence_judgment,
        blind_review_metric, BLIND_REVIEW_METRICS)
    if metric in BLIND_REVIEW_METRICS:
        return blind_review_metric(metric)
    mapping = {
        "question_discovery_quality": lambda: question_quality(
            data.get("questions_found", [])),
        "hypothesis_falsifiability": lambda: hypothesis_quality(
            data.get("hypotheses", [])),
        "competing_theory_discrimination": lambda: theory_discrimination(
            data.get("theories", []), (data.get("experiments") or [None])[0]),
        "experiment_design_quality": lambda: experiment_design_quality(
            data.get("experiments", [])),
        # P1-6: execution validity checks REAL execution records, never
        # reuses design text criteria. No verifier -> INCONCLUSIVE.
        "experiment_execution_validity": lambda: execution_validity(
            data.get("experiments", []),
            execution_verifier=None),
        "evidence_judgment_accuracy": lambda: evidence_judgment(
            data.get("evidence_refs", []), resolver=None),
    }
    fn = mapping.get(metric)
    return fn() if fn else blind_review_metric(metric)


class HiddenScorer:
    """File + process boundary around hidden cases.

    Cases are written to a 0600 temp file; the child process receives only its
    path. The parent reads back a numeric score and signature.
    """

    def __init__(
        self, cases: list[dict[str, Any]], terminal_generation: int, *,
        ledger_path: str | Path | None = None,
        campaign_id: str = "",
    ):
        self._sha = _sha(cases)
        self._terminal = terminal_generation
        self._campaign_id = campaign_id or self._sha[:16]
        self._fd, self._path = tempfile.mkstemp(prefix="arr_hidden_", suffix=".json")
        os.close(self._fd)
        os.chmod(self._path, 0o600)
        Path(self._path).write_text(json.dumps(
            {"cases": cases}, ensure_ascii=False), encoding="utf-8")
        # D: validate task identity up front -- no unknown/duplicate/missing.
        ids = [str(c.get("id", "")) for c in cases]
        if not ids or any(not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("hidden cases have missing or duplicate task ids")
        self._task_ids = set(ids)
        import secrets
        self._nonce = secrets.token_hex(16)
        # P1-7: HMAC signing key from env; no key -> fail closed on signatures.
        from ..memory.receipt_signer import signer_from_env_or_none
        self._signer = signer_from_env_or_none("ARR_HIDDEN_HMAC_KEY")
        # E: transactional SQLite registry. campaign passes a stable path;
        # standalone instances get an isolated nonce-salted path.
        from .query_ledger import QueryLedger
        self._ledger_path = (Path(ledger_path) if ledger_path is not None
                             else Path(self._path).with_name(
                                 f"arr_hidden_queries_{self._nonce[:8]}.sqlite"))
        self._ledger = QueryLedger(self._ledger_path, signer=self._signer)
        # P1-3: worker identity recorded in every started/terminal event.
        self._worker_version = _sha({
            "module": __name__,
            "child_bundle_sha": _sha(_CHILD_BUNDLE),
            "child_score_sha": _sha(_CHILD),
        })[:16]
        if not self._ledger.verify_chain():
            raise ValueError("hidden query ledger tampered or corrupt; fail closed")

    @property
    def sha256(self) -> str:
        return self._sha

    def cases_accessible(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"<HiddenScorer sha={self._sha[:12]} sealed=True>"

    def _register_query(
        self, generation: int, arm: str, task_id: str, seed: int,
        *, bundle_sha256: str = "", rubric_sha256: str = "",
        status: str = "",
    ) -> Any:
        """E: single transactional gate for BOTH scoring entry points."""
        if task_id and task_id not in self._task_ids:
            raise ValueError(f"unknown hidden task id: {task_id}")
        # P1-3: reservation state is fixed by the state machine, never a
        # caller-supplied string (no PENDING masquerading as completion).
        return self._ledger.reserve(
            campaign_id=self._campaign_id,
            hidden_set_sha256=self._sha,
            generation=generation, arm=arm, task_id=task_id, seed=seed,
            bundle_sha256=bundle_sha256, rubric_sha256=rubric_sha256)

    def _signed(self, payload: dict[str, Any],
                extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """P1-7: true HMAC signature; no key -> INCONCLUSIVE signature.

        ``extra`` is merged BEFORE signing so machine-checkable trust fields
        (execution authentication, legacy flag) are covered by the signature.
        """
        status = "INCONCLUSIVE" if self._signer is None else "SIGNED"
        # P0-2: only SIGNED + SCORED + n>0 results are statistically usable.
        usable = bool(payload.get("usable")) and status == "SIGNED"
        signed_payload = {**payload, **(extra or {}),
                          "signature_status": status, "usable": usable}
        sig = self._signer.sign(signed_payload) if self._signer else ""
        return {**signed_payload, "signature": sig}

    def _failed(
        self, arm: str, seed: int, task_id: str, generation: int,
        reason: str, extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """P0-2: a failure is NEVER a 0 score. score=None, usable=False."""
        return self._signed({
            "score": None, "status": "SCORING_FAILED", "reason": reason,
            "task_id": str(task_id), "arm": arm, "seed": seed,
            "generation": generation, "n": 0, "usable": False,
        }, extra=extra)

    def score(
        self, *, generation: int, arm: str, seed: int,
        capability_scores: CapabilityScores,
        task_id: str = "",
    ) -> dict[str, Any]:
        if generation != self._terminal:
            raise RuntimeError(
                f"hidden set only scorable at generation {self._terminal}")
        # P1-3/P0-2: no signing key -> fail closed, never score without a
        # ledger-credentialed identity.
        if self._signer is None:
            return self._failed(
                arm, seed, task_id, generation, "NO_SIGNING_KEY")
        # P1-5: same key space as score_bundle -- cross-interface duplicate
        # queries are now rejected.
        self._register_query(
            generation, arm, task_id, seed,
            bundle_sha256=_sha(capability_scores.scores),
            rubric_sha256=self._sha, status="PENDING")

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
                env=_worker_env(),
            )
            if proc.returncode != 0:
                raise RuntimeError(f"hidden scorer child failed: {proc.stderr[:300]}")
            out = json.loads(proc.stdout.strip().splitlines()[-1])
        finally:
            # Child input is ephemeral; hidden cases file stays sealed.
            payload_path.unlink(missing_ok=True)
        # P1-7: the child's bare SHA256 is NOT a signature; re-sign with HMAC.
        n = int(out["n"])
        return self._signed({
            "score": float(out["score"]), "n": n,
            "child_digest": str(out["signature"]),
            "arm": arm, "seed": seed, "task_id": task_id,
            "generation": generation,
            "status": "SCORED" if n > 0 else "SCORING_FAILED",
            "usable": n > 0,
        })

    def score_bundle(
        self, *, generation: int, arm: str, seed: int,
        bundle: Any, receipt: Any,
        task: Any | None = None, harness_sha256: str = "",
        campaign_id: str = "", execution_auth: Any | None = None,
        runner_registry: dict[str, dict[str, str]] | None = None,
        identity_verifier: Any | None = None,
        require_receipt: bool = True,
    ) -> dict[str, Any]:
        """Score a REAL ARR artifact bundle against its frozen task rubric.

        P0-2: a receipt is MANDATORY (require_receipt=True) on the formal path.
        A receipt proves dispatch binding only -- never real execution. Real
        execution needs an independently-signed ExecutionAuthentication that
        matches the trusted runner registry; without it the result carries
        EXECUTION_AUTHENTICATION_BLOCKED and cannot claim verified execution.
        Unit-level structural scoring uses score_bundle_legacy(), a separate
        entry point (never called by campaign).
        """
        if generation != self._terminal:
            raise RuntimeError(
                f"hidden set only scorable at generation {self._terminal}")
        task_id = str(getattr(bundle, "task_id", ""))
        # N03/N04: execution authentication is SEPARATE from the dispatch
        # receipt. Without an independently-signed auth matching the trusted
        # registry, the status stays BLOCKED and is signed into the result.
        exec_auth_status = "EXECUTION_AUTHENTICATION_BLOCKED"
        exec_auth_reason = "no independently-signed execution authentication"
        if execution_auth is not None:
            try:
                verified, reason = execution_auth.verify(
                    identity_verifier, runner_registry or {},
                    expected_task_id=str(getattr(bundle, "task_id", "")),
                    expected_seed=int(seed),
                    expected_harness_sha256=str(harness_sha256),
                    expected_bundle_sha256=str(getattr(bundle, "sha256", "")))
                exec_auth_status, exec_auth_reason = reason, reason
            except Exception as exc:
                exec_auth_status = "EXECUTION_AUTHENTICATION_ERROR"
                exec_auth_reason = str(exc)[:200]
        # P0-2: trust fields are signed, never appended after signing.
        trust_extra = {
            "execution_authentication": exec_auth_status,
            "execution_authentication_reason": exec_auth_reason,
            "execution_verified": exec_auth_status == "EXECUTION_AUTHENTICATED",
            "legacy_structural": not require_receipt,
        }

        def _s2(payload: dict[str, Any]) -> dict[str, Any]:
            return self._signed(payload, extra=trust_extra)

        def _f2(reason: str) -> dict[str, Any]:
            return self._failed(arm, seed, task_id, generation, reason,
                                extra=trust_extra)

        if self._signer is None:
            return _f2("NO_SIGNING_KEY")
        data = bundle.to_dict() if hasattr(bundle, "to_dict") else bundle
        bundle_sha = _sha(data)
        # N05: no receipt -> SCORING_FAILED (formal path).
        if require_receipt and receipt is None:
            return _f2("NO_RECEIPT")
        if receipt is not None:
            _task = task or getattr(receipt, "_task", None)
            if _task is None:
                return _f2("RECEIPT_TASK_MISSING")
            try:
                ok = receipt.verify(
                    self._signer, task=_task, campaign_id=campaign_id,
                    arm=arm, generation=generation, seed=seed,
                    harness_sha256=harness_sha256,
                    bundle_sha256=bundle_sha)
            except Exception:
                ok = False
            if not ok:
                return _f2("RECEIPT_INVALID")
        # D: reject unknown/duplicate ids; each task gets its OWN rubric in
        # the worker. Register the query BEFORE scoring (no oracle probing).
        self._register_query(
            generation, arm, task_id, seed,
            bundle_sha256=bundle_sha, rubric_sha256="", status="PENDING")
        try:
            self._ledger.worker_started(
                campaign_id=self._campaign_id,
                hidden_set_sha256=self._sha, generation=generation, arm=arm,
                task_id=task_id, seed=seed, worker_version=self._worker_version)
        except Exception:
            # Worker could not start: record a terminal failure so no query
            # is left dangling in QUERY_RESERVED.
            try:
                self._ledger.finalize(
                    campaign_id=self._campaign_id,
                    hidden_set_sha256=self._sha, generation=generation,
                    arm=arm, task_id=task_id, seed=seed,
                    bundle_sha256=bundle_sha, rubric_sha256="",
                    result_sha256=_sha({"reason": "WORKER_START_LEDGER_FAILED"}),
                    worker_version=self._worker_version, result_signature="",
                    score_status="SCORING_FAILED", signed=False)
            except Exception:
                pass
            return _f2("WORKER_START_LEDGER_FAILED")

        def finish(result: dict[str, Any]) -> dict[str, Any]:
            """P1-3: append terminal result + SIGNED_RESULT_PERSISTED events."""
            try:
                self._ledger.finalize(
                    campaign_id=self._campaign_id,
                    hidden_set_sha256=self._sha, generation=generation,
                    arm=arm, task_id=task_id, seed=seed,
                    bundle_sha256=bundle_sha,
                    rubric_sha256=str(result.get("rubric_sha256") or ""),
                    result_sha256=_sha(result),
                    worker_version=self._worker_version,
                    result_signature=str(result.get("signature") or ""),
                    score_status=(result.get("status") if result.get("status")
                                  in ("SCORED", "INCONCLUSIVE", "SCORING_FAILED")
                                  else "SCORING_FAILED"),
                    # P1-3: a failed scoring is NEVER a signed successful result.
                    signed=(result.get("signature_status") == "SIGNED"
                            and result.get("status") != "SCORING_FAILED"))
            except Exception as exc:
                # Ledger finalization failure => result is NOT usable.
                result["usable"] = False
                result["ledger_error"] = str(exc)[:200]
            return result

        # C: the parent NEVER reads cases; the isolated worker reads the sealed
        # cases file and returns only the literal result fields.
        payload_path = Path(self._path).with_name(
            f"arr_bundle_{self._nonce[:8]}_{_sha([arm, task_id, seed])[:8]}.json")
        fd = os.open(payload_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"task_id": task_id, "bundle": data, "nonce": self._nonce},
                      fh, ensure_ascii=False)
        os.chmod(payload_path, 0o600)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _CHILD_BUNDLE,
                 str(payload_path), str(self._path)],
                capture_output=True, text=True, timeout=30,
                env=_worker_env(),
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                raise RuntimeError(
                    f"hidden bundle worker failed: {proc.stderr[:300]}")
            out = json.loads(proc.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            out = {"status": "SCORING_FAILED", "reason": "WORKER_TIMEOUT"}
        except Exception as exc:
            out = {"status": "SCORING_FAILED", "reason": str(exc)[:200]}
        finally:
            payload_path.unlink(missing_ok=True)
        if out.get("status") == "SCORING_FAILED":
            return finish(_f2(out.get("reason", "worker failed")))
        # D: worker returns task/rubric/bundle identity; verify they match.
        if out.get("task_id") != task_id:
            return finish(_f2("worker task_id mismatch"))
        n = int(out["n"])
        if n <= 0:
            return finish(_f2("NO_SCORABLE_ITEMS"))
        rubric_sha = str(out.get("rubric_sha256", ""))
        if not rubric_sha:
            return finish(_f2("EMPTY_RUBRIC_SHA"))
        return finish(_s2({
            "score": float(out["score"]), "n": n,
            "status": "SCORED", "arm": arm, "seed": seed,
            "task_id": task_id, "generation": generation,
            "scientific_quality": out["scientific_quality"],
            "structural_integrity": out["structural_integrity"],
            "verdict": out["verdict"],
            "bundle_sha256": out["bundle_sha256"],
            "rubric_sha256": rubric_sha,
            "usable": True,
        }))

    def score_bundle_legacy(
        self, *, generation: int, arm: str, seed: int, bundle: Any,
    ) -> dict[str, Any]:
        """Unit-level structural scoring WITHOUT a dispatch receipt.

        SEPARATE entry point: campaign NEVER calls this. Results are marked
        `legacy_structural=True` and can never support a scientific PASS.
        """
        # No post-signing mutation: the signed payload is returned verbatim.
        # Separation is guaranteed by the ENTRY POINT used (campaign never
        # calls this), not by an unsigned extra field.
        return self.score_bundle(
            generation=generation, arm=arm, seed=seed, bundle=bundle,
            receipt=None, require_receipt=False)

    def cleanup(self) -> None:
        Path(self._path).unlink(missing_ok=True)
