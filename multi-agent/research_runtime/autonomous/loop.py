"""The unified autonomous research loop.

    objective = parse_user_objective(prompt)
    contract  = create_frozen_evaluation_contract(objective)
    while budget.remaining():
        memory = research_memory.retrieve(...)
        evidence = evidence_store.retrieve(...)
        decision = research_director.decide(...)
        validate / enforce permissions / enforce budget
        result = runtime.execute(decision)
        evidence_store.record(decision, result)
        analysis = research_director.analyze(...)
        research_memory.update(...)
        state = update_research_state(...)
    return independent_evaluator.evaluate(...)

The runtime never forces "next stage". The LLM chooses the next action every
iteration, including repeating an action or stopping.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..director import ActionResult, ActionRuntime, DecisionContext, ResearchDirector
from ..protocols import (
    EvaluationContract,
    ObjectiveSpec,
    ResearchAction,
    ResearchDecision,
    ResearchDecision as _RD,
    objective_from_prompt,
)
from ..protocols.objective_spec import ResourceBudget


def _sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class ResearchState:
    """Mutable research state; only the runtime writes it."""
    objective_id: str
    current_question: str = ""
    hypotheses: list[str] = field(default_factory=list)
    theories: list[str] = field(default_factory=list)
    completed_experiments: list[dict[str, Any]] = field(default_factory=list)
    counterexamples: list[str] = field(default_factory=list)
    confounders: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    decision_history: list[str] = field(default_factory=list)
    turn: int = 0

    def apply(self, result: ActionResult, decision: ResearchDecision) -> None:
        """Runtime-owned state transition from an EXECUTED action."""
        self.turn += 1
        self.decision_history.append(
            f"t{self.turn}:{decision.selected_action.value}")
        if result.status != "EXECUTED":
            self.failures.append(f"{decision.decision_id}:{result.status}:{result.reason}")
            return
        writes = result.payload.get("writes", "")
        p = result.payload.get("result", {})
        if writes == "research_question" and decision.target_question:
            self.current_question = decision.target_question
        elif writes == "hypothesis" and decision.target_question:
            self.hypotheses.append(decision.target_question)
        elif writes == "experiment_result":
            self.completed_experiments.append(p)
        elif writes == "counterexample":
            self.counterexamples.append(str(p.get("counterexample", "")))
        elif writes == "confounder_analysis":
            self.confounders.append(str(p.get("confounder", "")))
        elif writes in ("theory_revision", "theory"):
            # No-handler actions carry their content in target_question;
            # engine-backed handlers may provide an explicit "theory" field.
            theory = str(p.get("theory") or decision.target_question)
            if theory:
                self.theories.append(theory)

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "current_question": self.current_question,
            "hypotheses": self.hypotheses,
            "theories": self.theories,
            "completed_experiments": self.completed_experiments,
            "counterexamples": self.counterexamples,
            "confounders": self.confounders,
            "failures": self.failures,
            "decision_history": self.decision_history,
            "turn": self.turn,
        }


class ResearchMemory:
    """Append-only research memory. Both positive and negative evidence kept."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._records.append(json.loads(line))

    def retrieve(self, *, objective_id: str, questions: list[str],
                 hypotheses: list[str], domain: str = "",
                 limit: int = 5) -> list[dict[str, Any]]:
        """Deterministic retrieval: objective/domain first, then token overlap."""
        terms = set()
        for q in questions + hypotheses:
            terms.update(w.lower() for w in q.split() if len(w) > 3)
        scored: list[tuple[int, dict[str, Any]]] = []
        for rec in self._records:
            if objective_id and rec.get("objective_id") not in (objective_id, "*"):
                continue
            text = json.dumps(rec, ensure_ascii=False).lower()
            score = sum(1 for t in terms if t in text)
            scored.append((score, rec))
        scored.sort(key=lambda x: (-x[0], x[1].get("seq", 0)))
        return [r for _, r in scored[:limit]]

    def update(self, *, decision: ResearchDecision, result: ActionResult,
               analysis: str, objective_id: str) -> dict[str, Any]:
        rec = {
            "seq": len(self._records) + 1,
            "objective_id": objective_id,
            "action": decision.selected_action.value,
            "decision_id": decision.decision_id,
            "status": result.status,
            "writes": result.payload.get("writes", ""),
            "result": result.payload.get("result", {}),
            "analysis": analysis[:1000],  # audit; never promoted to evidence
            "qa": [decision.expected_observation, decision.falsification_condition],
            "evidence_refs": list(decision.evidence_references),
            "sha256": _sha(result.payload),
        }
        self._records.append(rec)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        return rec

    def all(self) -> list[dict[str, Any]]:
        return list(self._records)


@dataclass
class AutonomousResearchResult:
    objective_id: str
    state: ResearchState
    turns: int
    budget_snapshot: dict[str, float | int]
    evaluation: dict[str, Any]
    evidence_dir: str
    stopped_by_llm: bool
    budget_exhausted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "state": self.state.to_dict(),
            "turns": self.turns,
            "budget_snapshot": self.budget_snapshot,
            "evaluation": self.evaluation,
            "evidence_dir": self.evidence_dir,
            "stopped_by_llm": self.stopped_by_llm,
            "budget_exhausted": self.budget_exhausted,
        }


def run_autonomous_research(
    prompt: str,
    *,
    budget: ResourceBudget | None = None,
    options: dict[str, Any] | None = None,
    generate: Callable[[str], str] | None = None,
    workdir: str | Path,
) -> AutonomousResearchResult:
    """Run one autonomous research commission from a natural-language prompt.

    `generate` is injected (real LLM or Mock). `workdir` holds all raw evidence,
    ledger and memory -- nothing is kept only in memory.
    """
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

    if generate is None:
        from ..llm_client import is_configured, make_generate
        if not is_configured():
            raise RuntimeError(
                "no LLM generator injected and LLM_API_KEY is not configured")
        generate = make_generate()

    director = ResearchDirector(generate, ledger_dir=root / "ledger")
    memory = ResearchMemory(root / "memory.jsonl")
    state = ResearchState(objective_id=spec.objective_id)

    capabilities: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = dict(
        options.get("capabilities", {}))
    runtime = ActionRuntime(
        capabilities=capabilities,
        director=director,
        evidence_dir=root / "evidence",
        remaining_budget=lambda: spec.resource_budget.remaining(),
        frozen_contract_sha=contract.sha256,
        resolved_evidence_count=lambda: len(list((root / "evidence").glob("*.json"))),
    )

    stopped_by_llm = False
    turns = 0
    max_turns = int(options.get("max_turns", 100))

    while not spec.resource_budget.exhausted() and turns < max_turns:
        memories = memory.retrieve(
            objective_id=spec.objective_id,
            questions=[state.current_question],
            hypotheses=state.hypotheses,
            domain=spec.research_domain,
        )
        evidence_files = sorted((root / "evidence").glob("*.json"))
        evidence_excerpts = [p.name for p in evidence_files[-5:]]

        ctx = DecisionContext(
            objective_id=spec.objective_id,
            original_prompt=spec.original_prompt,
            current_question=state.current_question,
            hypotheses=tuple(state.hypotheses),
            theories=tuple(state.theories),
            completed_experiments=tuple(state.completed_experiments),
            counterexamples=tuple(state.counterexamples),
            confounders=tuple(state.confounders),
            failures=tuple(state.failures),
            memory_excerpts=tuple(m["result"].get("writes", "") if isinstance(m.get("result"), dict) else "" for m in memories),
            evidence_excerpts=tuple(evidence_excerpts),
            available_capabilities=tuple(capabilities),
            remaining_budget=spec.resource_budget.remaining(),
            harness_version=str(options.get("harness_version", "")),
            decision_history=tuple(state.decision_history),
            frozen_contract_sha=contract.sha256,
        )
        outcome = director.decide(ctx, decision_id=f"dec_{turns:04d}")
        decision = outcome.decision
        turns += 1
        spec.resource_budget.used_actions += 1
        if decision.selected_action in (ResearchAction.RUN_EXPERIMENT,
                                        ResearchAction.VERIFY_FINDING):
            spec.resource_budget.used_experiments += 1

        result = runtime.execute(decision)
        analysis = (
            f"action={decision.selected_action.value} status={result.status} "
            f"expected={decision.expected_observation[:200]}"
        )
        memory.update(decision=decision, result=result, analysis=analysis,
                      objective_id=spec.objective_id)
        state.apply(result, decision)

        if decision.selected_action is ResearchAction.STOP_RESEARCH and \
                result.status == "EXECUTED":
            stopped_by_llm = True
            break

    evaluation = options.get("independent_evaluator")
    if callable(evaluation):
        report = evaluation(spec, state, root)
    else:
        # Default: deterministic evidence completeness report. NOT a scientific
        # verdict; capability claims stay INCONCLUSIVE until independent review.
        report = {
            "verdict": "INCONCLUSIVE",
            "reason": "independent evaluator not injected; engineering evidence only",
            "evidence_count": len(list((root / "evidence").glob("*.json"))),
            "frozen_contract_sha": contract.sha256,
        }

    return AutonomousResearchResult(
        objective_id=spec.objective_id,
        state=state,
        turns=turns,
        budget_snapshot=spec.resource_budget.remaining(),
        evaluation=report,
        evidence_dir=str(root / "evidence"),
        stopped_by_llm=stopped_by_llm,
        budget_exhausted=spec.resource_budget.exhausted(),
    )
