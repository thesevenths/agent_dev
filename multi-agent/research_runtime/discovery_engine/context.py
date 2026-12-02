"""DiscoveryContext: supplies REAL prior-work context to question discovery.

Attribute-based provider (not callable) -- handlers.py reads attributes via
 `_get` which handles both attributes and zero-arg callables.
"""
from __future__ import annotations

from typing import Any, Callable


def _resolve(value: Any) -> list[Any]:
    """Accept a list, a zero-arg callable, or a capability callable that
    takes a decision dict (literature/memory handlers use that signature).
    Capability results like {"citations": [...]} are unwrapped."""
    if callable(value):
        # Decide by signature, NOT by catching TypeError -- a zero-arg
        # provider whose body raises TypeError must not be re-invoked with
        # a bogus argument.
        import inspect
        try:
            params = inspect.signature(value).parameters
            n_required = sum(1 for p in params.values()
                             if p.default is inspect.Parameter.empty and
                             p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
        except (ValueError, TypeError):
            n_required = 0  # builtin without introspectable signature
        # Call EXACTLY ONCE. Providers may have side effects; a TypeError
        # raised inside the provider is NOT a signature mismatch.
        v = value({}) if n_required >= 1 else value()
    else:
        v = value
    if isinstance(v, dict):
        # Unwrap common capability result envelopes.
        for key in ("citations", "items", "results", "memories", "evidence"):
            if key in v and isinstance(v[key], (list, tuple)):
                return list(v[key])
        return [v] if v else []
    return list(v) if isinstance(v, (list, tuple)) else ([] if v is None else [v])


class DiscoveryContext:
    def __init__(
        self,
        *,
        literature: Any = None,
        memory: Any = None,
        theories: Any = None,
        conflicts: Any = None,
        questions: Any = None,
        results: Any = None,
    ):
        self._literature = literature
        self._memory = memory
        self._theories = theories
        self._conflicts = conflicts
        self._questions = questions
        self._results = results

    @property
    def literature(self) -> list[Any]:
        return _resolve(self._literature)

    @property
    def memory(self) -> list[Any]:
        return _resolve(self._memory)

    @property
    def theories(self) -> list[Any]:
        return _resolve(self._theories)

    @property
    def conflicts(self) -> list[Any]:
        return _resolve(self._conflicts)

    @property
    def questions(self) -> list[Any]:
        return _resolve(self._questions)

    @property
    def results(self) -> list[Any]:
        return _resolve(self._results)
