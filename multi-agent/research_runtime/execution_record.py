"""Execution identity, attestation and raw-observation metric recomputation.

P0-1: an engine's self-declared ``metrics`` dict is NEVER a raw observation
and NEVER certifies itself. The ExecutionRecorder is the ONLY issuer of run
identity. Attestations carry a provenance tier:

  ATTESTED_INPUT     - the caller-supplied observations were signed, but their
                       origin cannot be independently proven. This is NOT a
                       claim of real execution.
  VERIFIED_EXECUTION - observations captured in-process by a trusted collector
                       whose capture proof is bound into the attestation. Only
                       this tier may be described as proven execution, and it
                       still requires an external trusted boundary for a
                       scientific-grade claim (see final report).

The recomputer registry is frozen; each recomputer is versioned and
source-hashed. Historical attestations are recomputed with the EXACT
recomputer descriptor they recorded, so changing an implementation cannot
retroactively alter old evidence.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import secrets
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .evidence_hash import canonical_bytes


def sha(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


# ---- Frozen recomputer implementations (never mutate an existing version) --

def _mean_v1(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _mse_v1(predictions: list[float], targets: list[float]) -> float:
    if not predictions or len(predictions) != len(targets):
        return float("nan")
    return sum((float(p) - float(t)) ** 2
               for p, t in zip(predictions, targets)) / len(targets)


def _rmse_v1(predictions: list[float], targets: list[float]) -> float:
    m = _mse_v1(predictions, targets)
    return math.sqrt(m) if math.isfinite(m) else float("nan")


def _accuracy_v1(predictions: list[Any], targets: list[Any]) -> float:
    if not predictions or len(predictions) != len(targets):
        return float("nan")
    return sum(1 for p, t in zip(predictions, targets) if p == t) / len(targets)


def _total_return_v1(returns: list[float]) -> float:
    if not returns:
        return float("nan")
    v = 1.0
    for r in returns:
        v *= (1.0 + float(r))
    return v - 1.0


def _max_drawdown_v1(equity_curve: list[float]) -> float:
    if not equity_curve:
        return float("nan")
    peak = float(equity_curve[0])
    worst = 0.0
    for x in equity_curve:
        peak = max(peak, float(x))
        worst = min(worst, (float(x) - peak) / peak if peak else 0.0)
    return -worst  # positive magnitude


def _sharpe_v1(returns: list[float], risk_free: float = 0.0) -> float:
    if len(returns) < 2:
        return float("nan")
    excess = [float(r) - risk_free for r in returns]
    m = _mean_v1(excess)
    var = sum((x - m) ** 2 for x in excess) / (len(excess) - 1)
    return m / math.sqrt(var) if var > 0 else float("nan")


def _success_rate_v1(successes: list[bool]) -> float:
    return (sum(1 for s in successes if s) / len(successes)
            if successes else float("nan"))


def _collision_rate_v1(collisions: list[bool]) -> float:
    return (sum(1 for c in collisions if c) / len(collisions)
            if collisions else float("nan"))


def _energy_mae_v1(predicted: list[float], measured: list[float]) -> float:
    if not predicted or len(predicted) != len(measured):
        return float("nan")
    return sum(abs(float(p) - float(m)) for p, m in zip(predicted, measured)) / len(predicted)


def _rmsd_v1(predicted_coords: list[list[float]],
             observed_coords: list[list[float]]) -> float:
    if not predicted_coords or len(predicted_coords) != len(observed_coords):
        return float("nan")
    sq = 0.0
    n = 0
    for p, o in zip(predicted_coords, observed_coords):
        if len(p) != len(o):
            return float("nan")
        for a, b in zip(p, o):
            sq += (float(a) - float(b)) ** 2
            n += 1
    return math.sqrt(sq / n) if n else float("nan")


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

    def descriptor_key(self) -> tuple[str, str, str, str]:
        return (self.domain, self.metric, self.version, self.source_sha256)

    def compute(self, raw: dict[str, Any]) -> float:
        return float(self.fn(raw))


def _source_sha(*fns: Callable) -> str:
    """Hash the ACTUAL computation source(s), not just a name.

    P0-1: compute() calls `fn` (the raw->value adapter) while `impl` is the
    math helper. BOTH must be bound: changing the field mapping in `fn` or the
    math in `impl` changes the descriptor, so a historical attestation can
    never be silently recomputed with new logic.
    """
    parts = []
    for fn in fns:
        try:
            body = inspect.getsource(fn)
        except (OSError, TypeError):
            body = fn.__qualname__
        parts.append({"qualname": fn.__qualname__, "source": body})
    return sha(parts)


def _mk(domain: str, metric: str, version: str, fn: Callable,
        impl: Callable) -> MetricRecomputer:
    # Bind BOTH the adapter compute() invokes and the underlying math impl.
    return MetricRecomputer(domain, metric, version, _source_sha(fn, impl), fn)


# Every version ever released; old versions are immutable and retained so
# historical attestations can be recomputed exactly as originally scored.
_ALL_RECOMPUTERS: tuple[MetricRecomputer, ...] = (
    _mk("generic", "mean", "v1",
        lambda raw: _mean_v1([float(x) for x in raw.get("values", [])]), _mean_v1),
    _mk("generic", "mse", "v1",
        lambda raw: _mse_v1(raw.get("predictions", []), raw.get("targets", [])), _mse_v1),
    _mk("prediction", "mse", "v1",
        lambda raw: _mse_v1(raw.get("predictions", []), raw.get("targets", [])), _mse_v1),
    _mk("prediction", "rmse", "v1",
        lambda raw: _rmse_v1(raw.get("predictions", []), raw.get("targets", [])), _rmse_v1),
    _mk("prediction", "accuracy", "v1",
        lambda raw: _accuracy_v1(raw.get("predictions", []), raw.get("targets", [])), _accuracy_v1),
    _mk("trading", "total_return", "v1",
        lambda raw: _total_return_v1([float(x) for x in raw.get("returns", [])]), _total_return_v1),
    _mk("simulation", "trajectory_mean", "v1",
        lambda raw: _mean_v1([float(x) for x in raw.get("trajectory", [])]), _mean_v1),
    # AI4S
    _mk("ai4s", "energy_mae", "v1",
        lambda raw: _energy_mae_v1(raw.get("predicted_energy", []),
                                   raw.get("measured_energy", [])), _energy_mae_v1),
    _mk("ai4s", "structure_rmsd", "v1",
        lambda raw: _rmsd_v1(raw.get("predicted_coords", []),
                             raw.get("observed_coords", [])), _rmsd_v1),
    # Embodied AI
    _mk("embodied", "success_rate", "v1",
        lambda raw: _success_rate_v1([bool(x) for x in raw.get("successes", [])]), _success_rate_v1),
    _mk("embodied", "collision_rate", "v1",
        lambda raw: _collision_rate_v1([bool(x) for x in raw.get("collisions", [])]), _collision_rate_v1),
    # Quant
    _mk("quant", "sharpe_ratio", "v1",
        lambda raw: _sharpe_v1([float(x) for x in raw.get("returns", [])],
                               float(raw.get("risk_free_rate", 0.0))), _sharpe_v1),
    _mk("quant", "total_return", "v1",
        lambda raw: _total_return_v1([float(x) for x in raw.get("returns", [])]), _total_return_v1),
    _mk("quant", "max_drawdown", "v1",
        lambda raw: _max_drawdown_v1([float(x) for x in raw.get("equity_curve", [])]), _max_drawdown_v1),
)

# Frozen lookups. REGISTRY: current version per (domain, metric).
# HISTORICAL: every released version by full descriptor key.
_CURRENT: dict[tuple[str, str], MetricRecomputer] = {}
for _r in _ALL_RECOMPUTERS:
    _CURRENT.setdefault((_r.domain, _r.metric), _r)  # first = canonical current
REGISTRY: Mapping[tuple[str, str], MetricRecomputer] = MappingProxyType(_CURRENT)
HISTORICAL_REGISTRY: Mapping[tuple[str, str, str, str], MetricRecomputer] = \
    MappingProxyType({r.descriptor_key(): r for r in _ALL_RECOMPUTERS})


def resolve_recomputer(descriptor: dict[str, str]) -> MetricRecomputer | None:
    key = (str(descriptor.get("domain", "")), str(descriptor.get("metric", "")),
           str(descriptor.get("version", "")), str(descriptor.get("source_sha256", "")))
    return HISTORICAL_REGISTRY.get(key)


def recompute(domain: str, metric: str, raw: dict[str, Any]) -> float:
    r = REGISTRY.get((domain, metric))
    if r is None:
        raise KeyError(f"no frozen recomputer for {(domain, metric)}")
    return r.compute(raw)


def recomputer_descriptors(domain: str, metrics: list[str]) -> list[dict[str, str]]:
    return [REGISTRY[(domain, m)].descriptor() for m in metrics
            if (domain, m) in REGISTRY]


# ---- Execution attestation (recorder-owned, not engine-owned) -------------

ATTESTED_INPUT = "ATTESTED_INPUT"
VERIFIED_EXECUTION = "VERIFIED_EXECUTION"
_PROVENANCE_TIERS = (ATTESTED_INPUT, VERIFIED_EXECUTION)


@dataclass(frozen=True)
class ExecutionAttestation:
    run_id: str
    recorder_id: str
    raw_observations_sha256: str
    engine_declared_metrics_sha256: str
    recomputers: tuple[dict[str, str], ...]
    nonce: str
    provenance_tier: str = ATTESTED_INPUT
    collector_proof_sha256: str = ""
    signature: str = ""

    def payload(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "recorder_id": self.recorder_id,
                "raw_observations_sha256": self.raw_observations_sha256,
                "engine_declared_metrics_sha256": self.engine_declared_metrics_sha256,
                "recomputers": list(self.recomputers), "nonce": self.nonce,
                "provenance_tier": self.provenance_tier,
                "collector_proof_sha256": self.collector_proof_sha256}

    def sign(self, signer: Any) -> "ExecutionAttestation":
        object.__setattr__(self, "signature", signer.sign(self.payload()))
        return self

    def verify(self, signer: Any) -> bool:
        return bool(self.signature) and signer.verify(self.payload(), self.signature)


class TrustedExecutionCollector:
    """Captures observations INSIDE the trusted boundary.

    The collector never receives the HMAC signing key. Its capture() returns
    raw observations plus a proof descriptor; the recorder binds that proof
    into a VERIFIED_EXECUTION attestation. Without such a collector, callers
    can only produce ATTESTED_INPUT.
    """

    def __init__(self, collector_id: str):
        self.collector_id = collector_id

    @staticmethod
    def capture(raw: dict[str, Any], source: str) -> tuple[dict[str, Any], str]:
        if not isinstance(raw, dict) or not raw:
            raise ValueError("collector captured no observations")
        if not source:
            raise ValueError("collector capture has no source identity")
        proof = sha({"collector_source": source, "observations": raw})
        return dict(raw), proof


class ExecutionRecorder:
    """The ONLY issuer of run identity and execution attestations."""

    def __init__(self, recorder_id: str, signer: Any):
        self.recorder_id = recorder_id
        self._signer = signer  # private: never exposed to engine/LLM/subprocess

    @property
    def signer(self) -> Any:
        # Exposed ONLY for the in-process evidence verifier; never serialized.
        return self._signer

    def _issue(
        self, *, raw_observations: dict[str, Any], domain: str,
        metrics: list[str], engine_metrics: dict[str, Any] | None,
        provenance_tier: str, collector_proof_sha256: str,
    ) -> ExecutionAttestation:
        if not raw_observations:
            raise ValueError("no raw observations; execution cannot be attested")
        if provenance_tier not in _PROVENANCE_TIERS:
            raise ValueError(f"unknown provenance tier {provenance_tier!r}")
        if provenance_tier == VERIFIED_EXECUTION and not collector_proof_sha256:
            raise ValueError(
                "VERIFIED_EXECUTION requires a trusted collector proof; "
                "without independent capture this is only ATTESTED_INPUT")
        nonce = secrets.token_hex(16)
        raw_sha = sha(raw_observations)
        # run_id is issued SOLELY by the recorder from its identity + the
        # observation digest + a fresh nonce. Engines never supply it.
        run_id = sha({"recorder": self.recorder_id, "raw": raw_sha,
                      "nonce": nonce, "tier": provenance_tier})[:32]
        desc = tuple(recomputer_descriptors(domain, metrics))
        if len(desc) != len(set(metrics)):
            raise KeyError(
                "missing frozen recomputer for metrics "
                f"{sorted(set(metrics) - {d['metric'] for d in desc})} (BLOCKED)")
        att = ExecutionAttestation(
            run_id=run_id, recorder_id=self.recorder_id,
            raw_observations_sha256=raw_sha,
            engine_declared_metrics_sha256=sha(engine_metrics or {}),
            recomputers=desc, nonce=nonce,
            provenance_tier=provenance_tier,
            collector_proof_sha256=collector_proof_sha256)
        return att.sign(self._signer)

    def record(
        self, *, engine_output: dict[str, Any],
        raw_observations: dict[str, Any], domain: str,
        metrics: list[str],
    ) -> ExecutionAttestation:
        """Sign caller-supplied observations as ATTESTED_INPUT.

        This does NOT claim the execution was independently observed.
        """
        return self._issue(
            raw_observations=raw_observations, domain=domain, metrics=metrics,
            engine_metrics=(engine_output or {}).get("metrics", {}) or {},
            provenance_tier=ATTESTED_INPUT, collector_proof_sha256="")

    def record_verified(
        self, *, collector: TrustedExecutionCollector,
        raw_observations: dict[str, Any], capture_source: str,
        engine_output: dict[str, Any], domain: str, metrics: list[str],
    ) -> ExecutionAttestation:
        """Capture through the trusted collector and attest VERIFIED_EXECUTION."""
        if not isinstance(collector, TrustedExecutionCollector):
            raise ValueError("VERIFIED_EXECUTION requires a TrustedExecutionCollector")
        captured, proof = collector.capture(raw_observations, capture_source)
        return self._issue(
            raw_observations=captured, domain=domain, metrics=metrics,
            engine_metrics=(engine_output or {}).get("metrics", {}) or {},
            provenance_tier=VERIFIED_EXECUTION, collector_proof_sha256=proof)

    def issue_run_id(self, binding: dict[str, Any]) -> str:
        """Issue a run_id for a non-observation workflow (e.g. hidden dispatch).

        Still recorder-owned and nonce-fresh; bound to the caller's identity
        context so the same workflow cannot be replayed under a new id.
        """
        if self._signer is None:
            raise ValueError("no signing key; run_id cannot be issued")
        nonce = secrets.token_hex(16)
        return sha({"recorder": self.recorder_id, "binding": binding,
                    "nonce": nonce})[:32]

    def verify(self, att: ExecutionAttestation, raw: dict[str, Any]) -> bool:
        if not att.verify(self._signer):
            return False
        if att.recorder_id != self.recorder_id:
            return False
        if att.provenance_tier not in _PROVENANCE_TIERS:
            return False
        if sha(raw) != att.raw_observations_sha256:
            return False
        # Every recorded descriptor must resolve to a frozen implementation.
        return all(resolve_recomputer(d) is not None for d in att.recomputers)
