"""ModelSpec: open-ended architecture description + strict validation.

Level 1: hyperparameter search (existing ARR-07 covers this).
Level 2: LLM composes known modules into new architectures (this module).
Level 3: LLM proposes a NEW module / code (sandboxed, gated, never auto-run
          here -- this module only describes it and flags NEEDS_SANDBOX).

Schema passing NEVER means the model is scientifically valid. That judgement
belongs to the real engine + independent evaluator.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MODEL_PRIMITIVES: frozenset[str] = frozenset({
    "MLP", "CNN", "RNN", "Transformer", "Encoder", "Decoder", "Attention",
    "ResidualBlock", "Normalization", "ProjectionHead", "JEPAPredictor",
    "VICRegVariance", "VICRegCovariance", "TemporalPrediction", "CustomLoss",
})


class ArchitectureValidationError(ValueError):
    pass


class TensorShape(BaseModel):
    dims: tuple[int, ...] = Field(default_factory=tuple)

    @field_validator("dims")
    @classmethod
    def _positive(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(d <= 0 for d in v):
            raise ValueError("tensor dimensions must be positive")
        return v

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


class ModelModule(BaseModel):
    module_id: str
    kind: str  # primitive name OR "CUSTOM" (level 3, needs sandbox)
    params: dict[str, Any] = Field(default_factory=dict)
    input_shape: TensorShape | None = None
    output_shape: TensorShape | None = None
    source_code_reference: str = ""


class ModelConnection(BaseModel):
    from_module: str
    to_module: str
    tensor_shape: TensorShape | None = None


class ModelSpec(BaseModel):
    """Architecture graph. NOT a whitelist of complete models."""
    model_family: str = "composed"
    version: str = "v1"
    modules: tuple[ModelModule, ...] = Field(default_factory=tuple)
    connections: tuple[ModelConnection, ...] = Field(default_factory=tuple)
    input_spec: TensorShape | None = None
    output_spec: TensorShape | None = None
    losses: tuple[str, ...] = Field(default_factory=tuple)
    optimizer: str = "adam"
    initialization: str = "default"
    regularization: tuple[str, ...] = Field(default_factory=tuple)
    constraints: dict[str, Any] = Field(default_factory=dict)
    source_code_reference: str = ""
    model_version: str = "m1"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(
            self.model_dump(mode="json"), sort_keys=True,
            ensure_ascii=False).encode()).hexdigest()

    @property
    def uses_custom_code(self) -> bool:
        return any(m.kind == "CUSTOM" for m in self.modules)


class ExperimentSpecV2(BaseModel):
    model_spec: ModelSpec
    dataset_id: str
    seed: int
    split: str = "holdout"
    stage: str = "train"
    max_params: int = Field(default=1_000_000, gt=0)
    max_train_seconds: float = Field(default=300.0, gt=0)
    engine: str = "scinet"


def validate_architecture(spec: ModelSpec) -> dict[str, Any]:
    """Layer 2 (architecture legality) + Layer 3 (resource estimate).

    Returns a report; raises ArchitectureValidationError on structural
    illegality. It NEVER returns a scientific verdict.
    """
    errors: list[str] = []
    ids = [m.module_id for m in spec.modules]
    if len(ids) != len(set(ids)):
        raise ArchitectureValidationError("duplicate module_id in ModelSpec")
    idset = set(ids)
    for m in spec.modules:
        if m.kind == "CUSTOM":
            if not m.source_code_reference:
                errors.append(f"module {m.module_id}: CUSTOM needs source reference")
        elif m.kind not in MODEL_PRIMITIVES:
            errors.append(f"module {m.module_id}: unknown primitive {m.kind!r}")
    for c in spec.connections:
        if c.from_module not in idset or c.to_module not in idset:
            errors.append(f"connection references unknown module: {c}")
    if errors:
        raise ArchitectureValidationError("; ".join(errors))

    # A composed graph must be connected (no orphan modules) when >1 module.
    if len(ids) > 1:
        touched = {c.from_module for c in spec.connections} | {
            c.to_module for c in spec.connections}
        orphans = set(ids) - touched
        if orphans:
            raise ArchitectureValidationError(
                f"orphan modules: {sorted(orphans)}")

    # DAG validation: cycles make a module graph unexecutable. Detect them
    # deterministically before any claim of architectural legality.
    adjacency: dict[str, set[str]] = {i: set() for i in ids}
    for c in spec.connections:
        adjacency[c.from_module].add(c.to_module)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for nxt in adjacency[node]:
            if _dfs(nxt):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    if any(_dfs(i) for i in ids):
        raise ArchitectureValidationError("connection graph contains a cycle")

    # Resource estimate (rough, deterministic): sum explicit params + shape numel.
    est_params = 0
    for m in spec.modules:
        p = m.params.get("units") or m.params.get("hidden_dim")
        if isinstance(p, int) and p > 0:
            est_params += p
        if m.input_shape and m.output_shape:
            est_params += min(m.input_shape.numel * m.output_shape.numel, 10_000_000)
    return {
        "architecturally_legal": True,
        "estimated_params": est_params,
        "needs_sandbox": spec.uses_custom_code,
        "verdict": "NOT_EVALUATED",
        "note": "schema check is NOT scientific validity; requires real experiment",
    }


def validate_proposal_strict(overrides: Any, allowed: dict[str, Any]) -> tuple[bool, str, dict]:
    """Strict replacement for the old `rule is None` -> accept-anything hole.

    For key with rule None, only typed primitives (int/float/str/bool) and
    short lists of them are accepted. Nested arbitrary structures, callables
    and oversized inputs are rejected. This is generic -- no SciNet-specific
    key names appear here.
    """
    if not isinstance(overrides, dict) or not overrides:
        return False, "overrides must be a non-empty dict", {}
    clean: dict[str, Any] = {}
    for k, v in overrides.items():
        if k not in allowed:
            return False, f"key {k!r} not allowed", {}
        rule = allowed[k]
        if rule is None:
            if isinstance(v, bool) or isinstance(v, (int, float, str)):
                if isinstance(v, str) and len(v) > 256:
                    return False, f"{k}: string too long", {}
                clean[k] = v
            elif isinstance(v, (list, tuple)) and 0 < len(v) <= 32:
                if any(isinstance(x, (dict, list, tuple)) for x in v):
                    return False, f"{k}: nested structures not allowed", {}
                clean[k] = list(v)
            else:
                return False, f"{k}: unconstrained type {type(v).__name__} rejected", {}
        elif isinstance(rule, tuple) and len(rule) == 2:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False, f"{k} must be a number", {}
            if not (rule[0] <= float(v) <= rule[1]):
                return False, f"{k}={v} outside [{rule[0]}, {rule[1]}]", {}
            clean[k] = v
        elif rule == "list_int":
            if (not isinstance(v, list) or not v or
                    any(isinstance(x, bool) or not isinstance(x, int) or x <= 0
                        for x in v) or len(v) > 8 or max(v) > 1024):
                return False, f"{k} must be a short list of positive ints", {}
            clean[k] = v
        else:
            return False, f"{k}: unsupported validation rule", {}
    return True, "", clean
