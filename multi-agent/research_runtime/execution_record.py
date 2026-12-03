"""B: Execution attestation and raw-observation metric recomputation.

An engine's self-declared `metrics` dict is NEVER a raw observation and NEVER
certifies itself. Only a frozen MetricRecomputer may derive metrics from
recorded raw observations, and only an ExecutionRecorder (not the engine)
issues a run identity / attestation.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import dataclass
from typing import Any, Callable

from .evidence_hash import canonical_bytes


def sha(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


# ---- Raw observation recomputers (frozen per domain/metric) ----------------

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _rmse(predictions: list[float], targets: list[float]) -> float:
    if not predictions or len(predictions) != len(targets):
        return float("nan")
    return math.sqrt(sum((p - t) ** 2 for p, t in
                         zip(predictions, targets)) / len(targets))


def _mse(predictions: list[float], targets: list[float]) -> float:
    if not predictions or len(predictions) != len(targets):
        return float("nan")
    return sum((float(p) - float(t)) ** 2
               for p, t in zip(predictions, targets)) / len(targets)


def _accuracy(predictions: list[Any], targets: list[Any]) -> float:
    if not predictions or len(predictions) != len(targets):
        return float("nan")
    return sum(1 for p, t in zip(predictions, targets) if p == t) / len(targets)


def _total_return(returns: list[float]) -> float:
    if not returns:
        return float("nan")
    v = 1.0
    for r in returns:
        v *= (1.0 + float(r))
    return v - 1.0


@dataclass(frozen=True)
class MetricRecomputer:
    domain: str
    metric: str
    version: str
    source_sha256: str
    fn: Callable[[dict[str, Any]], float]

    def descriptor(self) -> dict[str, str]:
        return {"domain": self.domain, "metric": self.metric,
                "version": self.version,
                "source_sha256": self.source_sha256}

    def compute(self, raw: dict[str, Any]) -> float:
        return float(self.fn(raw))


def _source_sha(name: str, fn: Callable) -> str:
    """Bind the IMPLEMENTATION source, not just its name.

    A name-only digest lets a body change keep the same source hash, which
    would silently reuse old evidence under new math. We read the defining
    module source once and hash it together with the function identity.
    """
    import inspect
    import sys
    module = sys.modules.get(fn.__module__)
    source = ""
    try:
        if module is not None:
            path = getattr(module, "__file__", None)
            if path:
                with open(path, "rb") as fh:
                    source = fh.read().decode("utf-8", "replace")
    except OSError:
        source = ""
    return sha({"name": name, "fn": f"{fn.__module__}.{fn.__qualname__}",
                "source": source})


REGISTRY: dict[tuple[str, str], MetricRecomputer] = {
    ("generic", "mean"): MetricRecomputer(
        "generic", "mean", "v1", _source_sha("mean", _mean),
        lambda raw: _mean([float(x) for x in raw.get("values", [])])),
    ("generic", "mse"): MetricRecomputer(
        "generic", "mse", "v1", _source_sha("mse", _mse),
        lambda raw: _mse(raw.get("predictions", []),
                         raw.get("targets", []))),
    ("prediction", "mse"): MetricRecomputer(
        "prediction", "mse", "v1", _source_sha("mse", _mse),
        lambda raw: _mse(raw.get("predictions", []), raw.get("targets", []))),
    ("prediction", "rmse"): MetricRecomputer(
        "prediction", "rmse", "v1", _source_sha("rmse", _rmse),
        lambda raw: _rmse([float(x) for x in raw.get("predictions", [])],
                          [float(x) for x in raw.get("targets", [])])),
    ("prediction", "accuracy"): MetricRecomputer(
        "prediction", "accuracy", "v1", _source_sha("accuracy", _accuracy),
        lambda raw: _accuracy(raw.get("predictions", []), raw.get("targets", []))),
    ("trading", "total_return"): MetricRecomputer(
        "trading", "total_return", "v1", _source_sha("total_return", _total_return),
        lambda raw: _total_return([float(x) for x in raw.get("returns", [])])),
    ("simulation", "trajectory_mean"): MetricRecomputer(
        "simulation", "trajectory_mean", "v1", _source_sha("trajectory_mean", _mean),
        lambda raw: _mean([float(x) for x in raw.get("trajectory", [])])),
}


def recompute(domain: str, metric: str, raw: dict[str, Any]) -> float:
    r = REGISTRY.get((domain, metric))
    if r is None:
        raise KeyError(f"no frozen recomputer for {(domain, metric)}")
    return r.compute(raw)


def recomputer_descriptors(domain: str, metrics: list[str]) -> list[dict[str, str]]:
    return [REGISTRY[(domain, m)].descriptor() for m in metrics
            if (domain, m) in REGISTRY]


# ---- Execution attestation (recorder-owned, not engine-owned) -------------

@dataclass(frozen=True)
class ExecutionAttestation:
    run_id: str
    recorder_id: str
    raw_observations_sha256: str
    engine_declared_metrics_sha256: str
    recomputers: tuple[dict[str, str], ...]
    nonce: str
    signature: str = ""

    def payload(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "recorder_id": self.recorder_id,
                "raw_observations_sha256": self.raw_observations_sha256,
                "engine_declared_metrics_sha256": self.engine_declared_metrics_sha256,
                "recomputers": list(self.recomputers), "nonce": self.nonce}

    def sign(self, signer: Any) -> "ExecutionAttestation":
        object.__setattr__(self, "signature", signer.sign(self.payload()))
        return self

    def verify(self, signer: Any) -> bool:
        return bool(self.signature) and signer.verify(self.payload(), self.signature)


class ExecutionRecorder:
    """The ONLY issuer of run identity and execution attestations."""

    def __init__(self, recorder_id: str, signer: Any):
        self.recorder_id = recorder_id
        self.signer = signer

    def record(
        self, *, engine_output: dict[str, Any],
        raw_observations: dict[str, Any], domain: str,
        metrics: list[str],
    ) -> ExecutionAttestation:
        if not raw_observations:
            raise ValueError("no raw observations; execution cannot be attested")
        # Recorder-generated identity: engine cannot choose its own run_id.
        nonce = secrets.token_hex(16)
        raw_sha = sha(raw_observations)
        run_id = sha({"recorder": self.recorder_id, "raw": raw_sha,
                      "nonce": nonce})[:32]
        desc = tuple(recomputer_descriptors(domain, metrics))
        # A metric with no recomputer is NOT silently attested.
        if len(desc) != len(set(metrics)):
            raise KeyError(
                f"missing frozen recomputer for metrics "
                f"{sorted(set(metrics) - {d['metric'] for d in desc})}")
        att = ExecutionAttestation(
            run_id=run_id, recorder_id=self.recorder_id,
            raw_observations_sha256=raw_sha,
            engine_declared_metrics_sha256=sha(
                engine_output.get("metrics", {}) or {}),
            recomputers=desc, nonce=nonce)
        return att.sign(self.signer)

    def verify(self, att: ExecutionAttestation, raw: dict[str, Any]) -> bool:
        if not att.verify(self.signer):
            return False
        return sha(raw) == att.raw_observations_sha256 and \
            att.recorder_id == self.recorder_id
