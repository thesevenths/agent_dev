"""Real discovery handlers (overrides for DEFAULT_HANDLERS).

Wire via ActionRuntime(overrides=DISCOVERY_HANDLERS) so existing production
handlers remain untouched. These perform REAL discovery flows; without
literature/memory context they raise ActionUnavailableError.
"""
from __future__ import annotations

from typing import Any

from ..director.action_handlers import (
    ActionUnavailableError,
    HandlerContext,
    _base,
)
from .competing_theories import build_competing_theories
from .hypothesis import build_hypotheses
from .question_discovery import discover_questions


def _discovery_ctx(ctx: HandlerContext) -> dict[str, Any]:
    from .context import _resolve
    dc = ctx.discovery_context
    if dc is None:
        raise ActionUnavailableError(
            "no discovery context provider; cannot claim a research gap")

    def _field(name: str) -> list[Any]:
        try:
            return _resolve(getattr(dc, name))
        except Exception as exc:
            raise ActionUnavailableError(
                f"discovery context {name!r} failed: {exc}") from exc

    literature = _field("literature")
    memory = _field("memory")
    # Reject empty-shell contexts ([{}] etc): a "gap" needs real prior work.
    literature = [x for x in literature if isinstance(x, dict) and x]
    memory = [x for x in memory if isinstance(x, dict) and x]
    if not literature and not memory:
        raise ActionUnavailableError(
            "no substantive literature or memory context; "
            "literature gap cannot be claimed")
    return {
        "literature": literature,
        "memory": memory,
        "theory_claims": _field("theories"),
        "conflicting_evidence": _field("conflicts"),
        "existing_questions": _field("questions"),
        "results": _field("results"),
    }


def handler_discover_question_real(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    dc = _discovery_ctx(ctx)
    if ctx.generate is None:
        raise ActionUnavailableError("no LLM generator for question discovery")
    report = discover_questions(
        original_prompt=str(d.get("target_question") or d.get("original_prompt", "")),
        objective_id=str(d.get("objective_id", "obj")),
        literature=dc["literature"], memory_context=dc["memory"],
        existing_questions=dc["existing_questions"],
        theory_claims=dc["theory_claims"],
        conflicting_evidence=dc["conflicting_evidence"],
        generate=ctx.generate,
    )
    return ctx.store("QuestionDiscoveryReport").append({
        **_safe_base(ctx, d), "report": report.to_dict(),
        "entity_kind": "QuestionDiscoveryReport",
    })


def handler_form_hypothesis_real(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    if ctx.generate is None:
        raise ActionUnavailableError("no LLM generator for hypothesis formation")
    dc = _discovery_ctx(ctx)
    question_id = str(d.get("hypothesis_id") or d.get("target_question", ""))
    specs = build_hypotheses(
        question_id=question_id,
        question=str(d.get("target_question", "")),
        context={"memory": dc["memory"], "literature": dc["literature"],
                 "results": dc["results"]},
        generate=ctx.generate,
    )
    return ctx.store("Hypothesis").append({
        **_safe_base(ctx, d), "hypotheses": [s.model_dump(mode="json") for s in specs],
        "entity_kind": "Hypothesis",
    })


def handler_form_competing_theories_real(ctx: HandlerContext,
                                         d: dict[str, Any]) -> dict[str, Any]:
    if ctx.generate is None:
        raise ActionUnavailableError("no LLM generator for theory formation")
    dc = _discovery_ctx(ctx)
    theories, disc = build_competing_theories(
        question_id=str(d.get("target_question", "")),
        question=str(d.get("target_question", "")),
        context={"literature": dc["literature"], "memory": dc["memory"],
                 "theories": dc["theory_claims"]},
        generate=ctx.generate,
    )
    return ctx.store("Theory").append({
        **_safe_base(ctx, d),
        "theories": [t.model_dump(mode="json") for t in theories],
        "discriminating_experiment": disc.model_dump(mode="json"),
        "entity_kind": "Theory",
    })


from ..protocols.research_decision import ResearchAction

def _safe_base(ctx: HandlerContext, d: dict[str, Any]) -> dict[str, Any]:
    """Base fields WITHOUT unverified evidence claims. Discovery artifacts
    may only cite evidence ids resolvable in the injected context."""
    base = _base(d)
    dc = ctx.discovery_context
    known: set[str] = set()
    if dc is not None:
        from .context import _resolve
        for name in ("literature", "memory", "results", "conflicts"):
            try:
                for item in _resolve(getattr(dc, name)):
                    if isinstance(item, dict):
                        known.update(str(item.get(k)) for k in
                                     ("id", "evidence_id", "citation_id", "question_id")
                                     if item.get(k))
            except Exception:
                continue
    base["evidence_refs"] = tuple(r for r in base["evidence_refs"] if r in known)
    base["memory_refs"] = tuple(r for r in base["memory_refs"] if r in known)
    return base


DISCOVERY_HANDLERS = {
    ResearchAction.DISCOVER_QUESTION: handler_discover_question_real,
    ResearchAction.FORM_HYPOTHESIS: handler_form_hypothesis_real,
    ResearchAction.FORM_COMPETING_THEORIES: handler_form_competing_theories_real,
}
