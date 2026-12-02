"""Complete Research Memory with evidence provenance.

12 entity kinds, 8 knowledge states, positive AND negative evidence,
applicability conditions, conflict detection, cross-domain transfer, versions.
"""
from .research_memory import (
    EVIDENCE_ENTITY_KINDS,
    KNOWLEDGE_STATES,
    EvidenceProvenance,
    KnowledgeItem,
    ResearchMemoryStore,
)
from .evidence_memory import (
    BM25Retriever,
    EvidenceMemory,
    EvidenceValidator,
    ExperimentFact,
    ValidationResult,
    ValidationReceipt,
)

__all__ = [
    "ResearchMemoryStore", "KnowledgeItem", "EvidenceProvenance",
    "KNOWLEDGE_STATES", "EVIDENCE_ENTITY_KINDS",
    "ExperimentFact", "EvidenceValidator", "EvidenceMemory",
    "ValidationResult", "ValidationReceipt", "BM25Retriever",
]
