"""Real question discovery with context, dedup, conflict detection and ranking.

Directive §2.1. A bare "save target_question" is NOT discovery.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class DiscoveredQuestion(BaseModel):
    question_id: str
    question: str = Field(min_length=1)
    research_gap: str = ""
    prior_work_refs: tuple[str, ...] = ()
    conflicting_evidence_refs: tuple[str, ...] = ()
    novelty_rationale: str = ""
    scientific_value: float = Field(default=0.0, ge=0.0, le=1.0)
    falsifiability: float = Field(default=0.0, ge=0.0, le=1.0)
    feasibility: float = Field(default=0.0, ge=0.0, le=1.0)
    estimated_cost: float = Field(default=0.0, ge=0.0)
    expected_information_gain: float = Field(default=0.0, ge=0.0, le=1.0)
    applicability_scope: tuple[str, ...] = ()

    @field_validator("question")
    @classmethod
    def _nonblank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v

    def rank_score(self) -> float:
        return (self.scientific_value + self.falsifiability +
                self.feasibility + self.expected_information_gain) / 4.0


@dataclass
class QuestionDiscoveryReport:
    objective_id: str
    original_prompt: str
    context_sources: tuple[str, ...]
    context_snapshot_sha: str
    candidates: list[DiscoveredQuestion] = field(default_factory=list)
    duplicates_rejected: list[str] = field(default_factory=list)
    low_value_rejected: list[str] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)
    selected_question_ids: tuple[str, ...] = ()
    llm_raw_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective_id": self.objective_id,
            "original_prompt": self.original_prompt,
            "context_sources": list(self.context_sources),
            "context_snapshot_sha": self.context_snapshot_sha,
            "candidates": [c.model_dump(mode="json") for c in self.candidates],
            "duplicates_rejected": self.duplicates_rejected,
            "low_value_rejected": self.low_value_rejected,
            "conflicts_detected": self.conflicts_detected,
            "selected_question_ids": list(self.selected_question_ids),
            "llm_raw_sha256": self.llm_raw_sha256,
        }


def _tokens(s: str) -> set[str]:
    import re
    # Strip punctuation and simple plural/stop words so "improve accuracy?"
    # and "improve accuracy" are recognised as duplicates.
    words = re.findall(r"[a-z0-9]+", s.lower())
    stop = {"does", "can", "the", "what", "how", "why", "with", "from"}
    out = set()
    for w in words:
        if len(w) <= 3 or w in stop:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def discover_questions(
    *,
    original_prompt: str,
    objective_id: str,
    literature: list[dict[str, Any]] | None,
    memory_context: list[dict[str, Any]] | None,
    existing_questions: list[str],
    theory_claims: list[str],
    conflicting_evidence: list[str],
    generate: Callable[[str], str],
    min_candidates: int = 2,
    dedup_threshold: float = 0.65,
    min_rank_score: float = 0.35,
) -> QuestionDiscoveryReport:
    """Generate, deduplicate, rank question candidates from real context.

    `literature` or `memory_context` MUST be non-empty -- otherwise the caller
    must return ACTION_UNAVAILABLE rather than pretend a gap was discovered.
    """
    lit = [x for x in (literature or []) if isinstance(x, dict) and x]
    mem = [x for x in (memory_context or []) if isinstance(x, dict) and x]
    if not lit and not mem:
        raise ValueError(
            "DISCOVER_QUESTION requires substantive literature or memory "
            "context; no gap can be claimed without prior work")

    context = {
        "prompt": original_prompt,
        "literature": lit,
        "memory": mem,
        "existing_questions": existing_questions,
        "theory_claims": theory_claims,
        "conflicting_evidence": conflicting_evidence,
    }
    ctx_sha = _sha(context)

    prompt = json.dumps({
        "task": "discover_research_questions",
        "context": context,
        "rules": [
            "generate at least 2 genuinely DIFFERENT candidate questions",
            "each must fill a real gap shown in the context",
            "each must be falsifiable with a bounded-budget experiment",
            "do not restate existing_questions",
            "cite prior_work_refs from the context; never invent ids",
        ],
        "output_format": {"questions": [{
            "question": "str", "research_gap": "str",
            "prior_work_refs": ["ids from context"],
            "conflicting_evidence_refs": ["ids from context"],
            "novelty_rationale": "str", "scientific_value": 0.0,
            "falsifiability": 0.0, "feasibility": 0.0, "estimated_cost": 0.0,
            "expected_information_gain": 0.0, "applicability_scope": ["str"],
        }]},
    }, ensure_ascii=False, sort_keys=True)
    raw = generate(prompt)
    try:
        payload = json.loads(raw)
        items = payload.get("questions", []) if isinstance(payload, dict) else []
    except (ValueError, TypeError):
        items = []
    if not isinstance(items, list) or len(items) < min_candidates:
        raise ValueError(
            f"LLM returned {len(items) if isinstance(items, list) else 0} "
            f"question candidates; need >= {min_candidates}")

    available_refs = {
        str(x.get("id") or x.get("citation_id") or x.get("evidence_id") or "")
        for x in lit + mem if isinstance(x, dict)
    }

    report = QuestionDiscoveryReport(
        objective_id=objective_id,
        original_prompt=original_prompt,
        context_sources=tuple(
            (["literature"] if lit else []) + (["memory"] if mem else [])),
        context_snapshot_sha=ctx_sha,
        llm_raw_sha256=_sha(raw),
    )

    seen: list[str] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "") or "").strip()
        if not q:
            continue
        # Duplicate detection against existing questions and prior candidates.
        refs = [str(x) for x in existing_questions] + seen
        if any(_similarity(q, ref) >= dedup_threshold for ref in refs):
            report.duplicates_rejected.append(q)
            continue
        # Filter invented evidence ids.
        prior = tuple(r for r in (item.get("prior_work_refs", ()) or ())
                      if str(r) in available_refs)
        conflict = tuple(r for r in (item.get("conflicting_evidence_refs", ()) or ())
                         if str(r) in available_refs)
        try:
            cand = DiscoveredQuestion(
                question_id=f"q_{objective_id}_{idx}_{_sha(q)[:8]}",
                question=q,
                research_gap=str(item.get("research_gap", "")),
                prior_work_refs=prior,
                conflicting_evidence_refs=conflict,
                novelty_rationale=str(item.get("novelty_rationale", "")),
                scientific_value=float(item.get("scientific_value", 0.0)),
                falsifiability=float(item.get("falsifiability", 0.0)),
                feasibility=float(item.get("feasibility", 0.0)),
                estimated_cost=float(item.get("estimated_cost", 0.0)),
                expected_information_gain=float(
                    item.get("expected_information_gain", 0.0)),
                applicability_scope=tuple(item.get("applicability_scope", ()) or ()),
            )
        except Exception:
            continue
        seen.append(q)
        report.candidates.append(cand)

    if len(report.candidates) < min_candidates:
        raise ValueError(
            f"only {len(report.candidates)} candidates survived dedup/validation; "
            f"need >= {min_candidates}")

    # Conflict detection from context (structured, not string negation).
    for ev in conflicting_evidence:
        if isinstance(ev, dict) and ev.get("claim_a") and ev.get("claim_b"):
            ea, eb = str(ev.get("evidence_a", "")), str(ev.get("evidence_b", ""))
            if ea not in available_refs or eb not in available_refs:
                continue  # conflicts must cite real evidence ids
            report.conflicts_detected.append({
                "claim_a": ev["claim_a"], "claim_b": ev["claim_b"],
                "evidence_a": ea, "evidence_b": eb,
            })

    ranked = sorted(report.candidates, key=lambda c: -c.rank_score())
    report.selected_question_ids = tuple(
        c.question_id for c in ranked if c.rank_score() >= min_rank_score)
    report.low_value_rejected = [
        c.question for c in ranked if c.rank_score() < min_rank_score]
    if not report.selected_question_ids:
        raise ValueError("no candidate met the minimum rank score")
    return report
