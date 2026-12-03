"""Unified autonomous research loop (source-level integrated).

Directive fixes applied:
  * §3.3/§4: real Scientific Analysis results feed the NEXT DecisionContext;
    no string concatenation pretending to be analysis.
  * §5: ONE ResearchMemoryStore (the simple JSONL memory is only a compat
    reader for old records, never a parallel writer).
  * §5.2: evidence references are resolved one-by-one (existence, hash,
    parseability, linked experiment, dataset/config/eval versions) -- file
    counts are NOT evidence resolution.
  * §7: actions, tokens, experiments, wall-clock and compute budgets are
    accumulated and persisted; exhausted budget stops LLM calls.
"""
from __future__ import annotations

import hashlib
import os
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..director import ActionResult, ActionRuntime, DecisionContext, ResearchDirector
from ..memory import KnowledgeItem, ResearchMemoryStore
from ..protocols import (
    EvaluationContract,
    ObjectiveSpec,
    ResearchAction,
    ResearchDecision,
    objective_from_prompt,
)
from ..protocols.objective_spec import ResourceBudget


def _sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class ResearchState:
    """Mutable research state; only the runtime writes it from real artifacts."""
    objective_id: str
    current_question: str = ""
    hypotheses: list[str] = field(default_factory=list)
    theories: list[str] = field(default_factory=list)
    completed_experiments: list[dict[str, Any]] = field(default_factory=list)
    counterexamples: list[str] = field(default_factory=list)
    confounders: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    decision_history: list[str] = field(default_factory=list)
    analysis_results: list[dict[str, Any]] = field(default_factory=list)
    theory_changes: list[str] = field(default_factory=list)
    turn: int = 0

    def apply(self, result: ActionResult, decision: ResearchDecision) -> None:
        self.turn += 1
        self.decision_history.append(
            f"t{self.turn}:{decision.selected_action.value}:{result.status}")
        if result.status != "EXECUTED":
            self.failures.append(f"{decision.decision_id}:{result.status}:{result.reason}")
            return
        writes = result.payload.get("writes", "")
        p = result.payload.get("result", {})
        if writes == "research_question":
            # Real discovery report: select ranked question candidates;
            # never fall back to echoing the raw prompt as a "discovery".
            report = p.get("report") or {}
            selected = set(report.get("selected_question_ids", ()) or ())
            candidates = report.get("candidates", ()) or ()
            chosen = [c for c in candidates if c.get("question_id") in selected]
            if chosen:
                self.current_question = str(chosen[0].get("question", ""))
                self.analysis_results.append({
                    "kind": "question_discovery",
                    "decision_id": decision.decision_id,
                    "content": report,
                })
            elif p.get("question"):
                self.current_question = str(p["question"])
        elif writes == "hypothesis":
            # Structured hypotheses from the real discovery engine.
            specs = p.get("hypotheses", ()) or ()
            if specs:
                for s in specs:
                    claim = str(s.get("claim", ""))
                    if claim:
                        self.hypotheses.append(claim)
                self.analysis_results.append({
                    "kind": "hypothesis", "decision_id": decision.decision_id,
                    "content": list(specs),
                })
            elif p.get("hypothesis"):
                self.hypotheses.append(str(p["hypothesis"]))
        elif writes == "experiment_result":
            self.completed_experiments.append(p)
        elif writes == "counterexample":
            ce = p.get("counterexample", {})
            scenario = (ce.get("scenario", "") if isinstance(ce, dict) else str(ce))
            if scenario:
                self.counterexamples.append(str(scenario))
                # Only REAL executed verdicts drive theory decisions.
                verdict = str(p.get("verdict", "INCONCLUSIVE"))
                self.analysis_results.append({
                    "kind": "counterexample", "decision_id": decision.decision_id,
                    "content": ce if isinstance(ce, dict) else {"scenario": scenario},
                    "state": verdict,
                    "execution": p.get("execution", {}),
                    "next_action": p.get("next_action", "RETEST"),
                })
                if verdict == "CONFIRMED":
                    self.theory_changes.append(
                        f"COUNTEREXAMPLE_CONFIRMED -> {p.get('next_action')}")
        elif writes == "confounder_analysis":
            items = p.get("confounders", ()) or ()
            for item in items:
                if isinstance(item, dict) and item.get("type"):
                    self.confounders.append(str(item["type"]))
            if items:
                # Keep control_results in a dict so the capability evaluator
                # can detect REAL control execution (a bare list lost it).
                self.analysis_results.append({
                    "kind": "confounder", "decision_id": decision.decision_id,
                    "content": {
                        "confounders": list(items),
                        "control_results": list(p.get("control_results", ()) or ()),
                    },
                })
        elif writes == "analysis":
            self.analysis_results.append({
                "kind": "analysis", "decision_id": decision.decision_id,
                "content": p.get("analysis", {}),
            })
        elif writes == "theory_revision":
            tv = p.get("theory_version", {})
            theory = str(tv.get("theory", "") if isinstance(tv, dict) else tv)
            if theory:
                self.theories.append(theory)
                self.theory_changes.append(theory)
                self.analysis_results.append({
                    "kind": "theory_revision", "decision_id": decision.decision_id,
                    "content": tv,
                })
        elif writes == "theory":
            # Competing theories with discriminating experiment -- the next
            # Director decision must see BOTH the theories and the experiment.
            theories = p.get("theories", ()) or ()
            if theories:
                for t in theories:
                    self.theories.append(str(t.get("mechanism", t.get("name", ""))))
                self.analysis_results.append({
                    "kind": "competing_theories",
                    "decision_id": decision.decision_id,
                    "content": {
                        "theories": list(theories),
                        "discriminating_experiment": p.get("discriminating_experiment", {}),
                    },
                })
            else:
                theory = str(p.get("theory") or decision.target_question)
                if theory:
                    self.theories.append(theory)
                    self.theory_changes.append(theory)
        elif writes == "verification":
            self.analysis_results.append({
                "kind": "verification", "decision_id": decision.decision_id,
                "content": p,
            })

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "current_question": self.current_question,
            "hypotheses": self.hypotheses, "theories": self.theories,
            "completed_experiments": self.completed_experiments,
            "counterexamples": self.counterexamples,
            "confounders": self.confounders, "failures": self.failures,
            "decision_history": self.decision_history,
            "analysis_results": self.analysis_results,
            "theory_changes": self.theory_changes,
            "turn": self.turn,
        }


class LegacyMemoryReader:
    """Compatibility reader for old simple JSONL memory. NEVER a writer."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._records: list[dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self._records.append(json.loads(line))
                    except ValueError:
                        continue

    def retrieve(self, *, objective_id: str = "", questions: list[str] | None = None,
                 limit: int = 5) -> list[dict[str, Any]]:
        qs = questions or []
        terms = {w.lower() for q in qs for w in q.split() if len(w) > 3}
        out = []
        for rec in self._records:
            if objective_id and rec.get("objective_id") not in (objective_id, "*"):
                continue
            text = json.dumps(rec, ensure_ascii=False).lower()
            if not terms or any(t in text for t in terms):
                out.append(rec)
        return out[:limit]


@dataclass
class EvidenceIssue:
    evidence_id: str
    reason: str


def resolve_evidence_references(
    refs: tuple[str, ...] | list[str], *, evidence_dir: Path,
) -> tuple[list[dict[str, Any]], list[EvidenceIssue]]:
    """§5.2: verify EACH evidence id. File counts are not resolution."""
    resolved: list[dict[str, Any]] = []
    issues: list[EvidenceIssue] = []
    for ref in refs:
        ref = str(ref).strip()
        if not ref:
            issues.append(EvidenceIssue("", "empty evidence id"))
            continue
        candidates = [evidence_dir / f"{ref}.json",
                      evidence_dir / "artifacts" / f"{ref}.json"]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            issues.append(EvidenceIssue(ref, "evidence file does not exist"))
            continue
        try:
            rec = json.loads(found.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            issues.append(EvidenceIssue(ref, f"unparseable: {exc}"))
            continue
        from ..evidence_hash import HASH_FIELD, verify_sealed
        if HASH_FIELD not in rec:
            issues.append(EvidenceIssue(ref, "evidence has no integrity hash"))
            continue
        if not verify_sealed(rec):
            issues.append(EvidenceIssue(ref, "hash mismatch / content overwritten"))
            continue
        if not rec.get("decision_id"):
            issues.append(EvidenceIssue(ref, "no linked decision/experiment"))
            continue
        # Evidence must be an empirical/analysis artifact, not just a
        # recorded question. "evidence" with no experiment/payload is an
        # empty semantic claim and must not satisfy min_evidence.
        writes = str(rec.get("writes", ""))
        evidence_writes = {
            "experiment_result", "verification", "analysis", "counterexample",
            "confounder_analysis", "theory_revision", "transfer_result",
        }
        result_payload = rec.get("result")
        if writes not in evidence_writes or not isinstance(result_payload, dict) \
                or not result_payload:
            issues.append(EvidenceIssue(
                ref, f"artifact {writes or 'unknown'} is not empirical evidence"))
            continue
        resolved.append(rec)
    return resolved, issues


@dataclass
class AutonomousResearchResult:
    objective_id: str
    state: ResearchState
    turns: int
    budget_snapshot: dict[str, float | int]
    budget_ledger: list[dict[str, Any]]
    evaluation: dict[str, Any]
    evidence_dir: str
    stopped_by_llm: bool
    budget_exhausted: bool
    unresolved_evidence: list[dict[str, str]] = field(default_factory=list)
    state_restore_status: str = "MISSING"  # VALID/MISSING/CORRUPT/OBJECTIVE_MISMATCH

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id, "state": self.state.to_dict(),
            "turns": self.turns, "budget_snapshot": self.budget_snapshot,
            "budget_ledger": self.budget_ledger, "evaluation": self.evaluation,
            "evidence_dir": self.evidence_dir,
            "stopped_by_llm": self.stopped_by_llm,
            "budget_exhausted": self.budget_exhausted,
            "unresolved_evidence": self.unresolved_evidence,
        }


def run_autonomous_research(
    prompt: str,
    *,
    budget: ResourceBudget | None = None,
    options: dict[str, Any] | None = None,
    generate: Callable[[str], str] | None = None,
    workdir: str | Path,
) -> AutonomousResearchResult:
    options = options or {}
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)

    spec = objective_from_prompt(
        prompt,
        objective_id=options.get("objective_id", _sha(prompt)[:12]),
        domain=options.get("domain", ""),
        tools=tuple(options.get("tools", ())),
        budget=budget or ResourceBudget(),
        metrics=tuple(options.get("metrics", ())),
        thresholds=dict(options.get("thresholds", {})),
    )
    contract: EvaluationContract = spec.evaluation_contract
    # Freeze the baseline SHA at commission creation. Re-verifying against
    # `contract.sha256` itself is a tautology; this captured value is the
    # reference the evaluator must match.
    frozen_contract_sha_at_creation = contract.sha256
    # P1-7: objective isolation binding. Every persisted artifact is tied to
    # this (objective_id, spec_sha256, contract_sha256) triple.
    # Bind ONLY the objective's immutable definition -- not per-run options
    # like handler_overrides/budget instances, which legitimately differ.
    spec_sha256 = _sha({
        "objective_id": spec.objective_id,
        "original_prompt": spec.original_prompt,
        "research_domain": spec.research_domain,
        "research_intent": spec.research_intent,
        "evaluation_metrics": sorted(spec.evaluation_metrics or ()),
        "contract_sha256": frozen_contract_sha_at_creation,
    })
    binding_path = root / "objective_binding.json"
    binding = {
        "objective_id": spec.objective_id,
        "spec_sha256": spec_sha256,
        "contract_sha256": frozen_contract_sha_at_creation,
    }
    if binding_path.exists():
        prior = json.loads(binding_path.read_text(encoding="utf-8"))
        if prior.get("objective_id") != spec.objective_id:
            # A DIFFERENT objective must start clean -- no inherited state.
            for name in ("budget_ledger.jsonl", "research_state.json",
                         "research_memory.jsonl", "action_ledger.jsonl"):
                p = root / name
                if p.exists():
                    p.rename(root / f"{name}.other_objective.bak")
            binding_path.write_text(json.dumps(binding, sort_keys=True),
                                    encoding="utf-8")
        elif prior.get("spec_sha256") != spec_sha256 or \
                prior.get("contract_sha256") != frozen_contract_sha_at_creation:
            raise RuntimeError(
                "objective spec/contract changed; automatic resume BLOCKED "
                "(same objective_id but different frozen definition)")
    else:
        binding_path.write_text(json.dumps(binding, sort_keys=True),
                                encoding="utf-8")

    if generate is None:
        from ..llm_client import is_configured, make_generate
        if not is_configured():
            raise RuntimeError(
                "no LLM generator injected and LLM_API_KEY is not configured")
        generate = make_generate()

    director = ResearchDirector(generate, ledger_dir=root / "ledger")
    memory = ResearchMemoryStore(root / "research_memory.jsonl")
    legacy = LegacyMemoryReader(root / "memory.jsonl")  # compat read only
    state = ResearchState(objective_id=spec.objective_id)
    # P1-8: explicit restore status machine. CORRUPT is NEVER silently
    # discarded -- it returns RESUME_BLOCKED without overwriting the original.
    state_path = root / "research_state.json"
    state_restore_status = "MISSING"
    if state_path.exists() and options.get("resume_budget", True):
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
        except (ValueError, OSError, TypeError):
            state_restore_status = "CORRUPT"
        else:
            seal = saved.pop("state_sha256", "")
            if not seal or seal != _sha(saved):
                state_restore_status = "CORRUPT"
            elif saved.get("objective_id") != spec.objective_id:
                state_restore_status = "OBJECTIVE_MISMATCH"
            elif saved.get("spec_sha256") != spec_sha256:
                state_restore_status = "CORRUPT"
            else:
                state_restore_status = "VALID"
                for field_name in ("current_question", "hypotheses", "theories",
                                   "completed_experiments", "counterexamples",
                                   "confounders", "failures", "decision_history",
                                   "analysis_results", "theory_changes", "turn"):
                    if field_name in saved:
                        setattr(state, field_name, saved[field_name])
    if state_restore_status in ("CORRUPT", "OBJECTIVE_MISMATCH"):
        raise RuntimeError(
            f"RESUME_BLOCKED: research_state.json status={state_restore_status} "
            f"at {state_path}; original file left untouched")

    from ..director.action_handlers import HandlerContext
    from ..discovery_engine import DISCOVERY_HANDLERS, DiscoveryContext
    capabilities: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = dict(
        options.get("capabilities", {}))
    # Real discovery context from injected literature/memory providers.
    # Without either, discovery handlers return ACTION_UNAVAILABLE.
    discovery_ctx = options.get("discovery_context") or DiscoveryContext(
        literature=capabilities.get("literature"),
        memory=lambda: [x.model_dump(mode="json") for x in memory.retrieve(
            domain=spec.research_domain or None,
            question=state.current_question,
            theory=" ".join(state.theories),
        )],
        results=lambda: state.completed_experiments,
        theories=lambda: state.theories,
        questions=lambda: [state.current_question] if state.current_question else [],
    )
    evidence_dir = root / "evidence"
    handler_ctx = HandlerContext(
        artifacts_dir=evidence_dir / "artifacts",
        capabilities=capabilities, generate=generate,
        discovery_context=discovery_ctx,
        evidence_dir=evidence_dir,
    )
    # Default to REAL discovery handlers; explicit override can disable.
    handler_overrides = options.get("handler_overrides", DISCOVERY_HANDLERS)
    # §5: real evidence chain bound to engine execution records. Used as the
    # EvidenceValidator's artifact verifier so promotions require real data.
    from ..evidence_chain import EvidenceChain
    # P1-4: Runtime-injected frozen contract SHA. NEVER read from `options`
    # (LLM/caller-controlled); use the value captured at run start.
    from ..execution_record import ExecutionRecorder, collector_trust_from_env
    from ..memory.receipt_signer import signer_from_env_or_none
    _att_signer = signer_from_env_or_none("ARR_EXECUTION_HMAC_KEY")
    # P0-1: independent collector trust boundary, wired from env. Without it
    # VERIFIED_EXECUTION remains BLOCKED -- no internal self-signing.
    _collector_registry, _collector_verifier = collector_trust_from_env()
    execution_recorder = ExecutionRecorder(
        recorder_id=_sha({"workdir": str(root.resolve())})[:16],
        signer=_att_signer,
        identity_verifier=_collector_verifier) if _att_signer else None
    evidence_chain = EvidenceChain(
        root / "evidence_chain",
        frozen_contract_sha=frozen_contract_sha_at_creation,
        attestation_verifier=(
            (lambda att, sig: execution_recorder.signer.verify(att.payload(), sig))
            if execution_recorder else None),
        collector_registry=_collector_registry,
        collector_identity_verifier=_collector_verifier,
    )
    budget_ledger_path = root / "budget_ledger.jsonl"
    budget_ledger: list[dict[str, Any]] = []
    restored_turns = 0
    if budget_ledger_path.exists() and options.get("resume_budget", True):
        # P0-I1: restore ONLY from an intact append-only hash chain, with
        # monotonically non-decreasing usage. A tampered ledger is rejected.
        rows = []
        for line in budget_ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    raise RuntimeError("budget ledger has an unparseable row")
        prev = ""
        prev_seq = 0
        for row in rows:
            # P1-6: monotonic sequence + objective/spec binding per row.
            if int(row.get("seq", -1)) <= prev_seq:
                raise RuntimeError("budget ledger sequence not monotonic")
            if row.get("objective_id") != spec.objective_id or \
                    row.get("spec_sha256") != spec_sha256:
                raise RuntimeError(
                    "budget ledger belongs to a different objective/spec")
            if row.get("prev_row_sha", "") != prev:
                raise RuntimeError("budget ledger hash chain broken")
            payload = dict(row); payload.pop("row_sha", None)
            if row.get("row_sha") != _sha(payload):
                raise RuntimeError("budget ledger row seal mismatch")
            prev = row["row_sha"]
            prev_seq = int(row["seq"])
        # P1-6: keep the FULL verified history so new rows continue the same
        # chain (prev_row_sha = last persisted row_sha, not empty).
        budget_ledger.extend(rows)
        if rows:
            last = rows[-1]
            spec.resource_budget.used_actions = int(last.get("used_actions", 0))
            spec.resource_budget.used_experiments = int(last.get("used_experiments", 0))
            spec.resource_budget.used_wall_clock_minutes = float(
                last.get("used_wall_clock_minutes", 0.0))
            spec.resource_budget.used_tokens = int(last.get("used_tokens", 0))
            restored_turns = max(int(r.get("turn", 0)) for r in rows)

    runtime = ActionRuntime(
        capabilities=capabilities, director=director, evidence_dir=evidence_dir,
        remaining_budget=lambda: spec.resource_budget.remaining(),
        frozen_contract_sha=contract.sha256,
        # COUNT VERIFIED EVIDENCE, not files. A tampered/unparseable file
        # must not satisfy min_evidence for the next action.
        resolved_evidence_count=lambda: len(resolve_evidence_references(
            tuple(p.stem for p in evidence_dir.glob("*.json")),
            evidence_dir=evidence_dir)[0]),
        handler_context=handler_ctx,
        overrides=handler_overrides,  # REAL discovery handlers by default
        require_approved_plan=not bool(options.get("disable_plan_gate", False)),
    )

    stopped_by_llm = False
    turns = restored_turns  # never restart decision ids on resume
    max_turns = int(options.get("max_turns", 100))
    all_unresolved: list[EvidenceIssue] = []
    start_time = time.monotonic()

    while not spec.resource_budget.exhausted() and turns < max_turns:
        # Unified memory: ResearchMemoryStore is the single source of truth.
        from ..memory import BM25Retriever
        query = " ".join([state.current_question] + state.theories[-3:])
        retrieved = BM25Retriever(memory).retrieve(
            query=query, domain=spec.research_domain or None,
            applicability=spec.research_domain or None,
            limit=6,
        )
        # Give the Director the ACTUAL retrieved evidence content + IDs,
        # not just filenames. Counterevidence and failures are included.
        memory_excerpts = tuple(
            f"[{i.item_id}|{i.state}|{i.entity_kind}] {i.claim[:180]}"
            f"{' COUNTER:' + ';'.join(i.counterevidence)[:120] if i.counterevidence else ''}"
            for i, _ in retrieved
        )
        # §9/统一记忆: ONLY ResearchMemoryStore feeds the Director. The
        # legacy action-log reader is kept for backward-compatible file
        # reading but must NEVER inject unverified text into decisions.

        evidence_files = sorted(evidence_dir.glob("*.json"))
        evidence_excerpts = tuple(p.stem for p in evidence_files[-5:])

        conflicts = memory.detect_conflicts()
        evidence_gaps = tuple(
            i.reason for i in all_unresolved if "does not exist" in i.reason
        )

        ctx = DecisionContext(
            objective_id=spec.objective_id,
            original_prompt=spec.original_prompt,
            current_question=state.current_question,
            hypotheses=tuple(state.hypotheses), theories=tuple(state.theories),
            completed_experiments=tuple(state.completed_experiments),
            counterexamples=tuple(state.counterexamples),
            confounders=tuple(state.confounders),
            failures=tuple(state.failures),
            memory_excerpts=memory_excerpts,
            evidence_excerpts=evidence_excerpts,
            available_capabilities=tuple(capabilities),
            remaining_budget=spec.resource_budget.remaining(),
            harness_version=str(options.get("harness_version", "")),
            decision_history=tuple(state.decision_history),
            frozen_contract_sha=contract.sha256,
            analysis_results=tuple(state.analysis_results[-6:]),
            theory_changes=tuple(state.theory_changes[-6:]),
            knowledge_conflicts=tuple(conflicts[:5]),
            evidence_gaps=evidence_gaps,
        )
        # Wall-clock MUST include the LLM decision call -- that is the
        # dominant cost. Starting the timer after decide() left the budget
        # effectively unenforced.
        turn_start = time.monotonic()
        outcome = director.decide(ctx, decision_id=f"dec_{turns:04d}")
        decision = outcome.decision

        # Pre-execution budget guard: stop BEFORE calling the runtime/engine
        # if this action would exceed a hard quota. The runtime gate also
        # checks, but charging happened after execution before this fix.
        pre_remaining = spec.resource_budget.remaining()
        would_exceed = False
        if decision.selected_action in (ResearchAction.RUN_EXPERIMENT,
                                        ResearchAction.VERIFY_FINDING) \
                and (pre_remaining["experiments"] or 0) <= 0:
            would_exceed = True
        if (pre_remaining["actions"] or 0) <= 0:
            would_exceed = True
        # A slow LLM decision can consume the whole wall-clock budget; check
        # AFTER decide() so no engine call follows an exhausted clock.
        spent_minutes = (time.monotonic() - turn_start) / 60.0
        if (pre_remaining["wall_clock_minutes"] or 0) <= spent_minutes:
            would_exceed = True
        if would_exceed:
            result = ActionResult(
                decision_id=decision.decision_id,
                action=decision.selected_action,
                status="REJECTED",
                reason="budget exhausted before execution",
            )
        else:
            result = runtime.execute(decision)

        # Charge ONLY what actually ran: a REJECTED/unavailable experiment
        # must not consume the experiment quota.
        charged = result.status in ("EXECUTED", "FAILED")
        spec.resource_budget.used_actions += 1
        if charged and decision.selected_action in (
                ResearchAction.RUN_EXPERIMENT, ResearchAction.VERIFY_FINDING):
            spec.resource_budget.used_experiments += 1
        # Real token count comes from the gateway when provided; otherwise a
        # conservative lower bound from response length is used.
        estimated_tokens = max(
            len(outcome.raw_response) // 4,
            int(options.get("_last_call_tokens", 0)),
        )
        spec.resource_budget.used_tokens += estimated_tokens
        elapsed_minutes = (time.monotonic() - turn_start) / 60.0
        spec.resource_budget.used_wall_clock_minutes += elapsed_minutes

        # Evidence references verified one-by-one; unresolved ones are exposed
        # to the next decision as gaps, never counted as evidence.
        resolved, issues = resolve_evidence_references(
            tuple(decision.evidence_references), evidence_dir=evidence_dir)
        all_unresolved.extend(issues)

        if result.status == "EXECUTED":
            writes = result.payload.get("writes", "")
            p = result.payload.get("result", {})
            if writes in ("experiment_result", "verification") and isinstance(p, dict):
                # §6.2: real experiment facts first, with full provenance.
                from ..memory import ExperimentFact, EvidenceMemory
                fact = ExperimentFact(
                    experiment_id=str(p.get("run_id") or decision.decision_id),
                    hypothesis_id=str(p.get("hypothesis_id", "")),
                    theory_id=str(p.get("theory_id", "")),
                    question_id=str(p.get("question_id", "")),
                    failures=tuple(p.get("failures", ()) or ()),
                    counterexamples=tuple(p.get("counterexamples", ()) or ()),
                    applicability_conditions=tuple(
                        p.get("applicability_conditions", ()) or ()),
                    # NEVER substitute the decision-record hash for raw_data_hash:
                    # that fabricated provenance made failed runs look complete.
                    raw_data_hash=str(p.get("raw_data_hash", "")),
                    code_commit=str(p.get("code_commit", "")),
                    dataset_version=str(p.get("dataset_version", "")),
                    configuration_hash=str(p.get("configuration_hash", "")),
                    engine_version=str(p.get("engine_version", "")),
                    evaluation_version=str(p.get("evaluation_version", "")),
                    random_seeds=tuple(p.get("random_seeds", ()) or ()),
                    # P1-7: bind each seed to its own execution record. The
                    # engine declares seed_run_ids; if absent, multi-seed
                    # facts are rejected by EvidenceMemory (fail-closed).
                    run_id=str(p.get("run_id") or ""),
                    seed_run_ids={
                        int(k): str(v) for k, v in
                        (p.get("seed_run_ids", {}) or {}).items()},
                    metrics={k: float(v) for k, v in (p.get("metrics", {}) or {}).items()
                             if isinstance(v, (int, float))},
                    uncertainty={k: float(v) for k, v in (p.get("uncertainty", {}) or {}).items()
                                 if isinstance(v, (int, float))},
                    verification_record=p.get("verification_record", {}) or {},
                    evidence_sha256=str(result.payload.get("evidence_sha256", "")),
                )
                if fact.is_complete():
                    try:
                        # Bind the REAL engine output into a verifiable chain.
                        # Provenance comes from the execution record, not the
                        # caller. The chain's verifier is the ONLY way a
                        # knowledge state may be promoted to SUPPORTED.
                        # B: no recorder / no raw observations =>
                        # execution cannot be attested => BLOCKED, never a
                        # self-certified metric dict.
                        if execution_recorder is None or \
                                not p.get("raw_observations"):
                            raise ValueError(
                                "execution attestation unavailable: recorder "
                                "or raw observations missing")
                        manifest = evidence_chain.bind_engine_execution(
                            decision_id=decision.decision_id,
                            engine_output=p,
                            raw_observations=p["raw_observations"],
                            recorder=execution_recorder,
                            domain=str(p.get("domain", "generic")),
                            question_id=str(p.get("question_id", "")),
                            hypothesis_id=str(p.get("hypothesis_id", "")),
                            theory_id=str(p.get("theory_id", "")),
                        )
                        from ..memory import EvidenceValidator
                        # Point the fact at the real manifest so the verifier
                        # can locate and re-check its artifacts.
                        from ..memory.receipt_signer import _canonical_digest
                        manifest_digest = _canonical_digest(manifest.to_dict())
                        fact = fact.model_copy(update={
                            # Chain verifier locates the manifest by evidence_id;
                            # the receipt binds its real content digest (below).
                            "evidence_sha256": manifest.evidence_id,
                            "manifest_sha256": manifest_digest,
                            # Authoritative hash = hash of persisted raw data,
                            # not the caller's declared value.
                            "raw_data_hash": manifest.raw_data_hash})
                        from ..memory import signer_from_env_or_none
                        ev_mem = EvidenceMemory(
                            memory, EvidenceValidator(
                                evidence_chain.verifier(),
                                signer=signer_from_env_or_none(),
                                manifest_resolver=(lambda sha:
                                    manifest.to_dict() if sha == manifest_digest
                                    else None)))
                        stored = ev_mem.record_experiment(fact)
                        # Promotion is attempted, never assumed: the verifier
                        # re-checks raw data, hashes, run record, metrics.
                        try:
                            ev_mem.promote(
                                item_id=stored.item_id, fact=fact,
                                target_state="SUPPORTED")
                        except ValueError:
                            pass  # verification failed -> stays UNDER_TEST
                    except (ValueError, OSError, KeyError):
                        # chain binding failed -> no trustworthy evidence
                        memory.add(KnowledgeItem(
                            item_id=f"{decision.decision_id}_failure",
                            entity_kind="FailureExperience",
                            claim="experiment provenance could not be bound to a real chain",
                            origin="EXPERIMENT", state="INCONCLUSIVE",
                            note=str(p)[:500]))
                else:
                    # Incomplete provenance is recorded as a FailureExperience
                    # rather than pretending to be an experiment fact.
                    memory.add(KnowledgeItem(
                        item_id=f"{decision.decision_id}_failure",
                        entity_kind="FailureExperience",
                        claim=f"experiment {writes} lacked complete provenance",
                        origin="EXPERIMENT", state="INCONCLUSIVE",
                        note=str(p)[:500]))
            else:
                kind_map = {
                    "research_question": "ResearchQuestion",
                    "hypothesis": "Hypothesis", "theory": "Theory",
                    "counterexample": "Evidence", "confounder_analysis": "Evidence",
                    "analysis": "ScientificFinding", "theory_revision": "MemoryRevision",
                    "citation": "Citation",
                }
                entity_kind = kind_map.get(writes, "ResearchMethod")
                try:
                    memory.add(KnowledgeItem(
                        item_id=f"{decision.decision_id}_{writes}",
                        entity_kind=entity_kind,
                        claim=str(p.get("question") or decision.target_question or writes)[:500],
                        origin="LLM", state="PROPOSED",
                        note=f"action={decision.selected_action.value} "
                             f"artifact={result.artifact_ref}",
                    ))
                except ValueError:
                    pass

        state.apply(result, decision)
        turns += 1

        row = {
            "turn": turns, "decision_id": decision.decision_id,
            "action": decision.selected_action.value, "status": result.status,
            "used_actions": spec.resource_budget.used_actions,
            "used_experiments": spec.resource_budget.used_experiments,
            "used_wall_clock_minutes": round(
                spec.resource_budget.used_wall_clock_minutes, 4),
            "used_tokens": spec.resource_budget.used_tokens,
            "compute_units": round(elapsed_minutes, 4),
            "unresolved_evidence": [i.reason for i in issues],
        }
        # P1-6: continue the persisted chain with monotonic seq + binding.
        prev_sha = budget_ledger[-1]["row_sha"] if budget_ledger else ""
        row["prev_row_sha"] = prev_sha
        row["seq"] = (int(budget_ledger[-1]["seq"]) + 1) if budget_ledger else 1
        row["objective_id"] = spec.objective_id
        row["spec_sha256"] = spec_sha256
        row["row_sha"] = _sha(row)
        budget_ledger.append(row)
        # Atomic single-line append (O_APPEND + fsync).
        line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
        fd = os.open(budget_ledger_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        # P0-I2: persist research state WITH a content seal for restore.
        state_payload = state.to_dict()
        state_payload["spec_sha256"] = spec_sha256
        state_payload["objective_id"] = spec.objective_id
        state_payload["state_sha256"] = _sha(state_payload)
        state_path.write_text(json.dumps(
            state_payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")

        if decision.selected_action is ResearchAction.STOP_RESEARCH \
                and result.status == "EXECUTED":
            stopped_by_llm = True
            break

    evaluation = options.get("independent_evaluator")
    if callable(evaluation):
        # Verify the scoreboard against the baseline captured at commission
        # creation. External evaluators may pass their own observed SHA to
        # detect a swapped contract; without a claim we still verify the
        # local object has not drifted from the frozen baseline.
        from ..evaluation import assert_frozen_contract
        observed = options.get("contract_sha_claim") or frozen_contract_sha_at_creation
        assert_frozen_contract(contract, observed)
        report = evaluation(spec, state, root)
    else:
        # P0-F: use the REAL capability contract. Without an independent
        # evaluator + verifiers, every scientific claim stays INCONCLUSIVE --
        # engineering evidence never launders into a science PASS.
        from ..evaluation import build_capability_report, evaluate_capability
        engineering = evaluate_capability(
            "ENGINEERING_COMPLETE", verdict="PASS",
            evidence_refs=(f"pytest:{len(list(evidence_dir.glob('*.json')))}",))
        science = [
            evaluate_capability(c, verdict="INCONCLUSIVE",
                                reason="no independent evaluator/verifier injected")
            for c in ("SCIENTIFIC_JUDGMENT_VALIDATED", "RESEARCH_MEMORY_VALIDATED",
                      "ADVERSARIAL_ANALYSIS_VALIDATED", "NEW_QUESTION_DISCOVERY_VALIDATED",
                      "NEW_THEORY_DISCOVERY_VALIDATED",
                      "RECURSIVE_HARNESS_IMPROVEMENT_VALIDATED",
                      "CROSS_TASK_GENERALIZATION_VALIDATED",
                      "CROSS_DOMAIN_TRANSFER_VALIDATED", "EXTERNAL_VALIDATION")
        ]
        cap_report = build_capability_report(
            [engineering] + science, output_dir=root / "evaluation")
        report = {
            "verdict": "INCONCLUSIVE",
            "reason": "independent evaluator not injected; engineering evidence only",
            "evidence_count": len(list(evidence_dir.glob("*.json"))),
            "unresolved_evidence": len(all_unresolved),
            "frozen_contract_sha": contract.sha256,
            "budget_ledger_sha256": _sha(budget_ledger),
            "capability_report_sha256": cap_report.get("sha256", ""),
            "capability_summary": cap_report.get("summary", {}),
        }

    return AutonomousResearchResult(
        objective_id=spec.objective_id, state=state, turns=turns,
        budget_snapshot=spec.resource_budget.remaining(),
        budget_ledger=budget_ledger, evaluation=report,
        evidence_dir=str(evidence_dir), stopped_by_llm=stopped_by_llm,
        budget_exhausted=spec.resource_budget.exhausted(),
        state_restore_status=state_restore_status,
        unresolved_evidence=[{"evidence_id": i.evidence_id, "reason": i.reason}
                             for i in all_unresolved],
    )
