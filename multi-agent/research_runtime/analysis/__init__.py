"""Scientific analysis: adversarial critique, confounders, theory revision.

These are executable capabilities, not prose generators. Each produces a
structured artifact that the Research Director can act on in a later turn.
"""
from .scientific_analysis import (
    CONFOUNDER_TYPES,
    TheoryVersion,
    analyze_confounders,
    generate_counterexample,
    revise_theory,
    TheoryRegistry,
)

__all__ = [
    "generate_counterexample", "analyze_confounders", "revise_theory",
    "TheoryVersion", "TheoryRegistry", "CONFOUNDER_TYPES",
]
