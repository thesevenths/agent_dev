"""Real handlers for all 16 research actions.

Directive §3: no action may be recorded EXECUTED without actually executing.
Every handler here either produces a concrete persisted artifact (returned as
payload with `artifact_path`) or raises ActionUnavailableError. There is NO
generic fallback payload and no "writes=..."-only success.

Handlers are engine-agnostic: the caller injects capabilities (llm, engine,
literature, harness, experiment_design) and an append-only artifact store.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from ..protocols.research_decision import ResearchAction


class ActionUnavailableError(RuntimeError):
    """Raised when an action cannot genuinely execute -> ACTION_UNAVAILABLE."""


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


class ArtifactStore:
    """Append-only store for ONE entity kind. Each write is a real artifact."""

    def __init__(self, root: str | Path, entity_kind: str):
        self.path = Path(root) / f"{entity_kind.lower()}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        rec = dict(record)
        rec["sha256"] = _sha(rec)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True,
                                default=str) + "\n")
        return {"artifact_path": str(self.path), "artifact_sha256": rec["sha256"],
                **rec}


class HandlerContext:
    """Injected dependencies shared by all handlers."""

    def __init__(
        self,
        *,
        artifacts_dir: str | Path,
        capabilities: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        generate: Callable[[str], str] | None = None,
        theory_registry_path: str | Path | None = None,
        discovery_context: Any | None = None,
        evidence_dir: str | Path | None = None,
    ):
        self.root = Path(artifacts_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.capabilities = dict(capabilities)
        self.generate = generate
        self.theory_registry_path = theory_registry_path or self.root / "theory_versions.jsonl"
        # Optional provider for real discovery context (literature/memory/
        # theories/results). Without it, DISCOVER_QUESTION is unavailable.
        self.discovery_context = discovery_context
        # Real evidence store for ref existence checks (§4.1/§5.2).
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None

    def resolved_evidence_ids(self) -> set[str]:
        """IDs of REAL sealed evidence artifacts, never caller claims."""
        if self.evidence_dir is None:
            return set()
        return {p.stem for p in self.evidence_dir.glob("*.json")
                if p.is_file()}

    def has_discovery_context(self) -> bool:
        return self.discovery_context is not None and any(
            hasattr(self.discovery_context, m)
            for m in ("literature", "memory", "theories", "results"))

    def store(self, kind: str) -> ArtifactStore:
        return ArtifactStore(self.root, kind)

    def require(self, name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        fn = self.capabilities.get(name)
        if fn is None:
            raise ActionUnavailableError(
                f"capability {name!r} not registered; action cannot execute")
        return fn

    def llm_json(self, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.generate is None:
            raise ActionUnavailableError("no LLM generator; action cannot execute")
        raw = self.generate(json.dumps({"task": task, **payload},
                                       ensure_ascii=False, sort_keys=True))
        try:
            d = json.loads(raw)
            return d if isinstance(d, dict) else {}
        except (ValueError, TypeError) as exc:
            raise ActionUnavailableError(f"LLM output not valid JSON: {exc}") from exc


def _base(decision: dict[str, Any]) -> dict[str, Any]:
    return {
        "decision_id": decision.get("decision_id", ""),
        "target_question": decision.get("target_question", ""),
        "evidence_refs": list(decision.get("evidence_references", ()) or ()),
        "memory_refs": list(decision.get("memory_references", ()) or ()),
        "falsification_condition": decision.get("falsification_condition", ""),
        "expected_observation": decision.get("expected_observation", ""),
    }


def _reject_failed_engine_result(out: Any, label: str) -> dict[str, Any]:
    """A failed engine run must NEVER be recorded as an executed result."""
    if not isinstance(out, dict):
        raise ActionUnavailableError(f"{label} returned no structured result")
    status = str(out.get("status", "")).upper()
    if status in ("FAILED", "ERROR", "CRASH") or out.get("failures"):
        raise ActionUnavailableError(
            f"{label} reported failure ({status or out.get('failures')}); "
            "not recording success")
    return out


def _require_text(decision: dict[str, Any], field: str, action: str) -> str:
    value = str(decision.get(field, "") or "").strip()
    if not value:
        raise ActionUnavailableError(
            f"{action} requires non-empty {field}; cannot record a real artifact")
    return value


def handler_discover_question(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    q = _require_text(d, "target_question", "DISCOVER_QUESTION")
    return ctx.store("ResearchQuestion").append({
        **_base(d), "question": q, "entity_kind": "ResearchQuestion",
    })


def handler_review_literature(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("literature")
    out = fn(d)
    citations = out.get("citations") if isinstance(out, dict) else None
    if not citations:
        raise ActionUnavailableError(
            "literature handler returned no citations; not recording success")
    return ctx.store("Citation").append({
        **_base(d), "citations": citations, "entity_kind": "Citation",
        "query": str(out.get("query", "")),
    })


def handler_form_hypothesis(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    h = _require_text(d, "target_question", "FORM_HYPOTHESIS")
    falsification = str(d.get("falsification_condition", "") or "").strip()
    if not falsification:
        raise ActionUnavailableError(
            "FORM_HYPOTHESIS requires falsification_condition; "
            "an unfalsifiable claim is not a hypothesis")
    return ctx.store("Hypothesis").append({
        **_base(d), "hypothesis": h, "falsifiable": True,
        "entity_kind": "Hypothesis",
    })


def handler_form_competing_theories(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    theories = d.get("proposed_changes", {}).get("theories")
    if not isinstance(theories, list) or len(theories) < 2:
        raise ActionUnavailableError(
            "FORM_COMPETING_THEORIES requires >=2 theories with distinct predictions")
    predictions = [t.get("prediction") if isinstance(t, dict) else None
                   for t in theories]
    if any(not p for p in predictions) or len(set(map(str, predictions))) < 2:
        raise ActionUnavailableError(
            "competing theories must specify DIFFERENT predictions")
    return ctx.store("Theory").append({
        **_base(d), "theories": theories, "entity_kind": "Theory",
    })


def handler_design_experiment(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("experiment_design")
    out = fn(d)
    if not isinstance(out, dict) or not out.get("experiment_spec"):
        raise ActionUnavailableError(
            "experiment_design handler returned no ExperimentSpec")
    return ctx.store("ExperimentPlan").append({
        **_base(d), "experiment_spec": out["experiment_spec"],
        "entity_kind": "ExperimentPlan",
    })


def handler_run_experiment(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("engine")
    out = fn(d)
    if not isinstance(out, dict):
        raise ActionUnavailableError("engine returned no structured result")
    # A failed engine run must never be recorded as an executed experiment.
    status = str(out.get("status", "")).upper()
    if status in ("FAILED", "ERROR", "CRASH") or out.get("failures"):
        raise ActionUnavailableError(
            f"engine reported failure ({status or out.get('failures')}); "
            "not recording experiment success")
    if "metrics" not in out:
        raise ActionUnavailableError(
            "engine handler returned no metrics; not recording experiment success")
    # Preserve ALL provenance the engine reported -- the memory layer needs
    # it to build a complete ExperimentFact. Dropping these fields silently
    # degraded every experiment into FailureExperience.
    provenance_keys = (
        "raw_data_hash", "code_commit", "dataset_version", "configuration_hash",
        "engine_version", "evaluation_version", "random_seeds", "uncertainty",
        "split_hash", "dataset_id", "values", "created_at",
        "hypothesis_id", "question_id", "theory_id", "failures", "counterexamples",
        "applicability_conditions", "verification_record", "experiment_spec",
        # B: raw observations must survive the handler boundary; without them
        # no execution attestation / metric recomputation is possible.
        "raw_observations", "domain",
        # P1-7: per-seed execution identity must survive the handler boundary.
        "run_id", "seed_run_ids",
    )
    provenance = {k: out[k] for k in provenance_keys if k in out}
    return ctx.store("ExperimentResult").append({
        **_base(d), "metrics": out["metrics"], "run_id": out.get("run_id", ""),
        **provenance, "entity_kind": "ExperimentResult",
    })


def handler_analyze_results(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("analysis")
    out = fn(d)
    required = ("summary", "supported", "limitations")
    if not isinstance(out, dict) or any(k not in out for k in required):
        raise ActionUnavailableError(
            "analysis handler must return summary/supported/limitations; "
            "a prose string is not a structured analysis")
    return ctx.store("Analysis").append({
        **_base(d), "analysis": out, "entity_kind": "Analysis",
    })


def handler_search_counterexample(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    from ..analysis import generate_counterexample
    from ..scientific_validation import (
        CounterexampleCandidate, execute_counterexperiment, decide_next_action)
    decide_action = decide_next_action
    if ctx.generate is None:
        raise ActionUnavailableError("no LLM generator for counterexample")
    claim = _require_text(d, "target_question", "SEARCH_COUNTEREXAMPLE")
    refs = tuple(d.get("evidence_references", ()) or ())
    c = generate_counterexample(claim=claim, evidence=refs, generate=ctx.generate)
    if c is None:
        raise ActionUnavailableError(
            "no executable counterexample produced; INVALID_EXPERIMENT")
    # §4.1: a candidate is NOT a confirmed counterexample. It must be run
    # against a real engine. Without one, refuse to record a scientific result.
    engine = ctx.capabilities.get("engine")
    if engine is None:
        raise ActionUnavailableError(
            "no real engine configured; counterexample candidate cannot be "
            "executed -- refusing to store text as a scientific result")
    known_refs = ctx.resolved_evidence_ids()
    candidate = CounterexampleCandidate(
        candidate_id=str(c.raw_sha256 or _sha(c.to_dict()))[:16],
        claim=claim, scenario=c.minimal_experiment,
        predicted_observation=c.expected_observation,
        evidence_refs=refs,
    )
    execution = execute_counterexperiment(
        candidate, engine=engine, available_evidence=known_refs)
    return ctx.store("Counterexample").append({
        **_base(d),
        "counterexample": c.to_dict(),
        "candidate_state": candidate.state.value,
        "execution": execution.to_dict(),
        "verdict": execution.state.value,
        "verdict_reason": execution.verdict_reason,
        "next_action": decide_action(execution.state),
        "entity_kind": "Counterexample",
    })


def handler_analyze_confounders(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    from ..analysis import analyze_confounders
    if ctx.generate is None:
        raise ActionUnavailableError("no LLM generator for confounder analysis")
    plan = _require_text(d, "target_question", "ANALYZE_CONFOUNDERS")
    items = analyze_confounders(experiment_plan=plan, generate=ctx.generate)
    if not items:
        raise ActionUnavailableError(
            "no confounders identified with executable remedies")
    missing = [i for i in items if not i.get("remedy_experiment")]
    if missing:
        raise ActionUnavailableError(
            f"{len(missing)} confounders lack executable control experiments")
    # §4.2: a confounder is only "controlled" after a REAL engine execution.
    # Without an engine, refuse the action entirely -- never record an
    # analysis whose controls were never run as an executed scientific result.
    engine = ctx.capabilities.get("engine")
    if engine is None:
        raise ActionUnavailableError(
            "no real engine configured; confounder control experiments "
            "cannot be executed -- refusing to store untested analysis")
    control_results = []
    for item in items:
        try:
            raw = engine({"experiment_spec": item.get("remedy_experiment"),
                          "control_for": item.get("confounder_id", "")})
            raw = _reject_failed_engine_result(raw, "control engine")
            result = {"executed": True,
                      "confounder_id": item.get("confounder_id", ""),
                      "metrics": raw.get("metrics", {}),
                      "run_id": raw.get("run_id", "")}
        except Exception as exc:
            result = {"executed": False,
                      "confounder_id": item.get("confounder_id", ""),
                      "reason": f"control execution failed: {exc}"}
        control_results.append(result)
    if not any(r["executed"] for r in control_results):
        raise ActionUnavailableError("no confounder control experiment executed")
    return ctx.store("ConfounderAnalysis").append({
        **_base(d), "confounders": items, "control_results": control_results,
        "entity_kind": "ConfounderAnalysis",
    })


def handler_revise_theory(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    from ..analysis import TheoryRegistry, revise_theory
    if ctx.generate is None:
        raise ActionUnavailableError("no LLM generator for theory revision")
    reg = TheoryRegistry(ctx.theory_registry_path)
    claim = _require_text(d, "target_question", "REVISE_THEORY")
    # P0-J: NEVER generate a text counterexample on demand. Only a REAL,
    # previously executed + CONFIRMED counterexample may drive a theory change.
    confirmed = _find_confirmed_counterexample(ctx, claim)
    if confirmed is None:
        # No executed counterexample -> only a PROPOSED revision, no state change.
        return ctx.store("TheoryRevision").append({
            **_base(d),
            "theory_version": {"status": "PROPOSED", "claim": claim},
            "status": "PROPOSED",
            "reason": "no real confirmed counterexample; proposal only, theory unchanged",
            "entity_kind": "TheoryRevision",
        })
    from ..analysis.scientific_analysis import Counterexample
    ce = confirmed.get("counterexample", confirmed)
    ce_obj = Counterexample(
        claim=str(ce.get("claim", claim)),
        scenario=str(ce.get("scenario", "")),
        minimal_experiment=str(ce.get("minimal_experiment", "")),
        falsification_condition=str(ce.get("falsification_condition", "")),
        expected_observation=str(ce.get("expected_observation", "")),
        evidence_refs=tuple(ce.get("evidence_refs", ()) or ()),
        decision_impact=str(ce.get("decision_impact", "REVISE_THEORY")),
    )
    v = revise_theory(registry=reg, counterexample=ce_obj, generate=ctx.generate)
    if v is None:
        raise ActionUnavailableError("LLM produced no valid theory revision")
    return ctx.store("TheoryRevision").append({
        **_base(d), "theory_version": v.to_dict(),
        "status": "REVISED",
        "counterexample_ref": confirmed.get("candidate_id", ""),
        "entity_kind": "TheoryRevision",
    })


def _find_confirmed_counterexample(
        ctx: HandlerContext, claim: str) -> dict[str, Any] | None:
    """Find a previously executed, CONFIRMED counterexample artifact."""
    store = ctx.store("Counterexample")
    if not store.path.is_file():
        return None
    for line in store.path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if str(row.get("verdict", "")).upper() == "CONFIRMED" and \
                (not claim or str(row.get("counterexample", {}).get("claim", "")) == claim
                 or str(row.get("target_question", "")) == claim):
            return row.get("counterexample", {}) | {
                "candidate_id": row.get("counterexample", {}).get("raw_sha256", "")}
    return None


def handler_discover_new_theory(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    out = ctx.llm_json("discover_new_theory", {
        "question": d.get("target_question", ""),
        "evidence_refs": d.get("evidence_references", ()),
    })
    theory = str(out.get("new_theory", "") or "").strip()
    prediction = str(out.get("distinct_prediction", "") or "").strip()
    if not theory or not prediction:
        raise ActionUnavailableError(
            "new theory requires theory text and a distinct falsifiable prediction")
    return ctx.store("Theory").append({
        **_base(d), "theory": theory, "distinct_prediction": prediction,
        "entity_kind": "Theory",
    })


def handler_verify_finding(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("engine")
    out = _reject_failed_engine_result(fn(d), "verification engine")
    if "metrics" not in out:
        raise ActionUnavailableError("verification engine returned no metrics")
    # P0-K1: boolean `independent` is NOT a credential. Require a real
    # independent execution record: distinct run id, evaluator identity and
    # a bound result hash. No second run -> INCONCLUSIVE, never REPLICATED.
    vr = out.get("verification_record", {}) or {}
    vr = vr if isinstance(vr, dict) else {}
    required = ("verification_run_id", "source_run_id", "evaluator_id", "result_hash")
    if not all(vr.get(k) for k in required):
        raise ActionUnavailableError(
            "verification requires verification_record with "
            f"{required}; boolean independent is not evidence")
    if str(vr["verification_run_id"]) == str(vr["source_run_id"]):
        raise ActionUnavailableError(
            "independent verification run must differ from source run")
    return ctx.store("Verification").append({
        **_base(d), "metrics": out["metrics"],
        "verification_record": vr,
        "independent": True,  # derived from verified record, not claimed bool
        "entity_kind": "Verification",
    })


def handler_transfer_to_new_domain(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("target_engine")
    changes = d.get("proposed_changes", {})
    target = str(changes.get("target_domain", "") or "").strip()
    if not target:
        raise ActionUnavailableError("TRANSFER requires target_domain")
    out = _reject_failed_engine_result(fn(d), "target-domain engine")
    if "metrics" not in out:
        raise ActionUnavailableError("target-domain engine returned no metrics")
    # §7: a transfer is not "successful" without a frozen target baseline
    # and an explicitly named metric. Use the real evaluator, not a boolean.
    from ..generalization import evaluate_transfer
    baseline = changes.get("target_baseline")
    if baseline is None:
        raise ActionUnavailableError(
            "TRANSFER requires target_baseline in proposed_changes; "
            "cannot claim transfer without a target-domain baseline")
    metric_name = str(changes.get("metric_name", ""))
    # P0-H3: the Director must not forward an LLM-generated boolean as
    # applicability evidence, nor let a parameter list stand in for execution.
    # Both inputs must come from the REAL target-engine result.
    seed_records = out.get("seed_records")
    if not isinstance(seed_records, (tuple, list)) or len(seed_records) < 3:
        raise ActionUnavailableError(
            "TRANSFER requires >=3 real per-seed execution records from the "
            "target-domain engine; an applicability_match boolean is not evidence")
    # Only the REAL target-engine result may supply evidence records. Taking
    # them from LLM `changes` would just replace one self-attested boolean
    # with self-attested "evidence".
    applicability_evidence = out.get("applicability_evidence")
    if not isinstance(applicability_evidence, (tuple, list)) \
            or not applicability_evidence:
        raise ActionUnavailableError(
            "TRANSFER requires applicability_evidence records from the "
            "target-domain engine with cited conditions; an "
            "applicability_match boolean alone is not evidence")
    evidence = evaluate_transfer(
        source_domain=str(changes.get("source_domain", "")),
        source_theory=str(changes.get("source_theory", "")),
        source_evidence=tuple(changes.get("source_evidence", ()) or ()),
        target_domain=target, target_baseline=float(baseline),
        transferred_method=str(changes.get("transferred_method", "")),
        target_metrics={k: float(v) for k, v in out["metrics"].items()
                        if isinstance(v, (int, float))},
        applicability_match=bool(changes.get("applicability_match", False)),
        applicability_evidence=tuple(applicability_evidence),
        seed_records=tuple(seed_records),
        evidence_resolver=lambda ref: ref in ctx.resolved_evidence_ids(),
        metric_direction=str(changes.get("metric_direction", "higher")),
        metric_name=metric_name,
    )
    return ctx.store("TransferResult").append({
        **_base(d), "target_domain": target, "metrics": out["metrics"],
        "transfer": evidence.model_dump(mode="json"),
        "entity_kind": "TransferResult",
    })


def handler_improve_research_method(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    fn = ctx.require("harness")
    out = fn(d)
    if not isinstance(out, dict) or not out.get("candidate_sha256"):
        raise ActionUnavailableError(
            "harness improver returned no versioned candidate")
    # P0-K2: a SHA alone is not a real strategy change. Require an explicit
    # executable strategy diff whose from/to differ in CONTENT.
    diff = out.get("strategy_diff")
    if not isinstance(diff, dict) or not diff.get("kind"):
        raise ActionUnavailableError(
            "strategy improvement requires an explicit strategy_diff; "
            "candidate_sha256 alone is not a real change")
    if diff.get("kind") == "NO_CHANGE" or diff.get("from_sha") == diff.get("to_sha"):
        return ctx.store("HarnessCandidate").append({
            **_base(d), "candidate_sha256": out["candidate_sha256"],
            "strategy_diff": diff, "status": "NO_CHANGE",
            "entity_kind": "HarnessCandidate",
        })
    if not diff.get("executable_policy") and not diff.get("changed_fields"):
        raise ActionUnavailableError(
            "strategy_diff must carry executable_policy or changed_fields")
    return ctx.store("HarnessCandidate").append({
        **_base(d), "candidate_sha256": out["candidate_sha256"],
        "strategy_diff": diff, "status": "STRATEGY_CHANGED",
        "entity_kind": "HarnessCandidate",
    })


def handler_revise_objective(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    new_prompt = str(d.get("proposed_changes", {}).get("new_prompt", "") or "").strip()
    if not new_prompt:
        raise ActionUnavailableError(
            "REVISE_OBJECTIVE requires proposed new_prompt (proposal only)")
    return ctx.store("ObjectiveRevisionProposal").append({
        **_base(d), "original_prompt": str(d.get("original_prompt", "")),
        "new_prompt": new_prompt,
        "status": "PROPOSED",  # never auto-accepted
        "entity_kind": "ObjectiveRevisionProposal",
    })


def handler_stop_research(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    reason = _require_text(d, "reasoning", "STOP_RESEARCH")
    return ctx.store("StopDecision").append({
        **_base(d), "stop_reason": reason, "remaining_budget": d.get("remaining_budget", {}),
        "entity_kind": "StopDecision",
    })


DEFAULT_HANDLERS: dict[ResearchAction, Callable[[HandlerContext, dict[str, Any]], dict[str, Any]]] = {
    ResearchAction.DISCOVER_QUESTION: handler_discover_question,
    ResearchAction.REVIEW_LITERATURE: handler_review_literature,
    ResearchAction.FORM_HYPOTHESIS: handler_form_hypothesis,
    ResearchAction.FORM_COMPETING_THEORIES: handler_form_competing_theories,
    ResearchAction.DESIGN_EXPERIMENT: handler_design_experiment,
    ResearchAction.RUN_EXPERIMENT: handler_run_experiment,
    ResearchAction.ANALYZE_RESULTS: handler_analyze_results,
    ResearchAction.SEARCH_COUNTEREXAMPLE: handler_search_counterexample,
    ResearchAction.ANALYZE_CONFOUNDERS: handler_analyze_confounders,
    ResearchAction.REVISE_THEORY: handler_revise_theory,
    ResearchAction.DISCOVER_NEW_THEORY: handler_discover_new_theory,
    ResearchAction.VERIFY_FINDING: handler_verify_finding,
    ResearchAction.TRANSFER_TO_NEW_DOMAIN: handler_transfer_to_new_domain,
    ResearchAction.IMPROVE_RESEARCH_METHOD: handler_improve_research_method,
    ResearchAction.REVISE_OBJECTIVE: handler_revise_objective,
    ResearchAction.STOP_RESEARCH: handler_stop_research,
}
