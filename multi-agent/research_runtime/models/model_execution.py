"""ModelSpec -> real engine execution bridge.

Directive §6:
  * Level 2 (compose known modules) must reach a REAL engine, not just JSON.
  * Level 3 (generated CUSTOM code) requires a real sandbox; without one the
    status is LEVEL3_BLOCKED -- never "implemented".
  * Engine unavailability is ENGINE_UNAVAILABLE, not a fabricated success.

This module does NOT create a second engine. It delegates to the existing
SciNetAdapter / scinet_backend (subprocess into the real SciNet++ engine).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model_spec import ExperimentSpecV2, ModelSpec, validate_architecture


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@dataclass
class ModelExecutionResult:
    status: str  # EXECUTED | ENGINE_UNAVAILABLE | LEVEL3_BLOCKED | INVALID_MODEL | FAILED
    reason: str = ""
    level: int = 2
    model_spec_sha: str = ""
    experiment_spec: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    raw_evidence: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "reason": self.reason, "level": self.level,
            "model_spec_sha": self.model_spec_sha,
            "experiment_spec": self.experiment_spec,
            "metrics": self.metrics, "raw_evidence": self.raw_evidence,
            "duration_seconds": self.duration_seconds,
        }


def _spec_to_scinet_overrides(spec: ModelSpec) -> dict[str, Any]:
    """Translate a composed ModelSpec into REAL SciNet++ config knobs.

    Only knobs that the existing scinet backend accepts are emitted. A model
    requiring primitives SciNet cannot build is rejected (INVALID_MODEL) rather
    than silently downgraded -- that would be a fake "support" claim.
    """
    overrides: dict[str, Any] = {}
    supported = {"Encoder", "Decoder", "JEPAPredictor", "VICRegVariance",
                 "VICRegCovariance", "TemporalPrediction", "MLP", "ProjectionHead"}
    for m in spec.modules:
        if m.kind in ("CUSTOM", "Transformer", "CNN", "RNN", "Attention",
                      "ResidualBlock", "Normalization", "CustomLoss"):
            if m.kind == "CUSTOM":
                raise ValueError("CUSTOM module requires sandbox (LEVEL3_BLOCKED)")
            raise ValueError(
                f"primitive {m.kind!r} has no real SciNet++ builder; "
                "cannot claim Level 2 execution")
        if m.kind in ("JEPAPredictor", "MLP", "Encoder"):
            hidden = m.params.get("hidden_dim") or m.params.get("units")
            if isinstance(hidden, int) and hidden > 0:
                overrides["model.predictor_hidden"] = [hidden]
        if m.kind == "VICRegVariance":
            w = m.params.get("weight", 1.0)
            overrides["jepa.vicreg_var_weight"] = float(w)
        if m.kind == "VICRegCovariance":
            w = m.params.get("weight", 1.0)
            overrides["jepa.vicreg_cov_weight"] = float(w)
    return overrides


def execute_model_spec(
    spec: ModelSpec,
    *,
    experiment: ExperimentSpecV2,
    workdir: str | Path,
    backend: Any | None = None,
) -> ModelExecutionResult:
    """Build & train the composed model through the REAL engine.

    `backend` is injected (test can inject a deterministic fake for protocol
    tests only). Production uses scinet_backend.train_and_evaluate.
    """
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    result = ModelExecutionResult(
        status="INVALID_MODEL", model_spec_sha=spec.sha256,
        level=3 if spec.uses_custom_code else 2)
    started = time.monotonic()

    if spec.uses_custom_code:
        result.status = "LEVEL3_BLOCKED"
        result.reason = (
            "CUSTOM modules require a real sandbox (code isolation, resource "
            "limits, static checks, smoke test); none is wired here. "
            "Refusing to claim generated-code execution.")
        return result

    try:
        report = validate_architecture(spec)
    except Exception as exc:
        result.reason = f"architecture validation failed: {exc}"
        return result

    try:
        overrides = _spec_to_scinet_overrides(spec)
    except ValueError as exc:
        reason = str(exc)
        result.status = "LEVEL3_BLOCKED" if "CUSTOM" in reason else "INVALID_MODEL"
        result.reason = reason
        return result

    result.experiment_spec = {
        "dataset_id": experiment.dataset_id, "seed": experiment.seed,
        "stage": experiment.stage, "engine": experiment.engine,
        "model_spec_sha": spec.sha256, "overrides": overrides,
    }

    if backend is None:
        from ..arr07 import scinet_backend
        backend = scinet_backend
    try:
        exp_id = f"modelspec_{spec.sha256[:12]}_s{experiment.seed}"
        engine_kwargs = dict(
            experiment_id=exp_id,
            task_id=experiment.dataset_id,
            seed=experiment.seed,
            overrides=overrides,
            root=root / f"run_s{experiment.seed}",
        )
        # Production injects the scinet_backend MODULE; tests may inject a
        # callable with the same signature for protocol verification only.
        if callable(backend) and not hasattr(backend, "run_scinet_experiment"):
            raw = backend(**engine_kwargs)
        else:
            raw = backend.run_scinet_experiment(**engine_kwargs)
    except Exception as exc:
        result.status = "ENGINE_UNAVAILABLE"
        result.reason = (
            f"real engine call failed ({type(exc).__name__}: {exc}); "
            "no metrics fabricated")
        result.duration_seconds = time.monotonic() - started
        return result

    if not isinstance(raw, dict) or not raw.get("metrics"):
        result.status = "FAILED"
        result.reason = "engine returned no metrics; not recording success"
        result.duration_seconds = time.monotonic() - started
        return result

    result.status = "EXECUTED"
    result.metrics = {k: float(v) for k, v in raw["metrics"].items()
                      if isinstance(v, (int, float))}
    result.raw_evidence = raw
    result.duration_seconds = time.monotonic() - started
    return result
