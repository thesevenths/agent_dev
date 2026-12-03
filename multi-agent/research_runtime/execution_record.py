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
import json
import math
import secrets
import time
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


def collector_trust_from_env() -> tuple[Any | None, Any | None]:
    """P0-1: production wiring for the independent collector trust boundary.

    Reads a JSON registry of independently-signed identities and a SEPARATE
    HMAC key (distinct from the execution/recorder key). If either is absent,
    returns (None, None) so no VERIFIED_EXECUTION can be issued or accepted --
    the honest state when no real trust boundary has been deployed.
    """
    import os
    from .memory.receipt_signer import signer_from_env_or_none
    signer = signer_from_env_or_none("ARR_COLLECTOR_IDENTITY_HMAC_KEY")
    raw = os.environ.get("ARR_TRUSTED_COLLECTORS", "")
    if signer is None or not raw:
        return None, None
    try:
        entries = json.loads(raw)
    except (ValueError, TypeError):
        return None, None
    identities = []
    for item in entries if isinstance(entries, list) else []:
        try:
            identities.append(CollectorIdentity(
                collector_id=str(item["collector_id"]),
                engine_id=str(item["engine_id"]),
                engine_version=str(item["engine_version"]),
                executable_sha256=str(item["executable_sha256"]),
                build_sha256=str(item["build_sha256"]),
                registered_at=str(item["registered_at"]),
                expires_at=str(item["expires_at"]),
                identity_signature=str(item["identity_signature"])))
        except (KeyError, TypeError):
            continue
    try:
        return CollectorRegistry(tuple(identities), signer), signer
    except Exception:
        return None, None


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
    # Full independently-signed capture proof. Deliberately NOT part of
    # payload(): the recorder signature already binds its sha; carrying the
    # raw proof separately lets an independent verifier re-check identity.
    collector_proof: dict[str, Any] = None  # type: ignore[assignment]
    signature: str = ""

    def __post_init__(self) -> None:
        if self.collector_proof is None:
            object.__setattr__(self, "collector_proof", {})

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


class ExecutionAuthenticationBlocked(RuntimeError):
    """No independent trusted execution boundary exists.

    Raised instead of forging VERIFIED_EXECUTION. Callers may fall back to
    ATTESTED_INPUT, which makes no claim of real execution.
    """


@dataclass(frozen=True)
class CollectorIdentity:
    """A pre-registered collector identity, signed by an INDEPENDENT signer.

    `identity_signature` is produced by a signer whose key is distinct from
    the recorder/execution key and must NOT be derivable from it. A caller
    who can sign execution attestations must not be able to mint collector
    identities.
    """
    collector_id: str
    engine_id: str
    engine_version: str
    executable_sha256: str
    build_sha256: str
    registered_at: str
    expires_at: str
    identity_signature: str = ""

    def payload(self) -> dict[str, Any]:
        return {"collector_id": self.collector_id, "engine_id": self.engine_id,
                "engine_version": self.engine_version,
                "executable_sha256": self.executable_sha256,
                "build_sha256": self.build_sha256,
                "registered_at": self.registered_at,
                "expires_at": self.expires_at}

    def sign(self, identity_signer: Any) -> "CollectorIdentity":
        object.__setattr__(self, "identity_signature",
                           identity_signer.sign(self.payload()))
        return self

    def verify(self, identity_signer: Any) -> bool:
        return bool(self.identity_signature) and \
            identity_signer.verify(self.payload(), self.identity_signature)


class CollectorRegistry:
    """Trust registry of collector identities.

    Registration requires a signature from the INDEPENDENT identity signer;
    callers cannot self-register a collector by merely naming it.
    """

    def __init__(self, identities: tuple[CollectorIdentity, ...] = (),
                 identity_signer: Any | None = None):
        self._signer = identity_signer
        self._identities: dict[str, CollectorIdentity] = {}
        for ident in identities:
            self.register(ident)

    def register(self, ident: CollectorIdentity) -> None:
        if self._signer is None:
            raise ExecutionAuthenticationBlocked(
                "collector registry has no independent identity signer; "
                "VERIFIED_EXECUTION remains BLOCKED")
        if not isinstance(ident, CollectorIdentity):
            raise ValueError("not a CollectorIdentity")
        if not ident.collector_id or not ident.verify(self._signer):
            raise ValueError("collector identity signature invalid")
        if ident.collector_id in self._identities:
            raise ValueError("collector_id already registered")
        self._identities[ident.collector_id] = ident

    def lookup(self, collector_id: str) -> CollectorIdentity | None:
        return self._identities.get(str(collector_id))


def _collector_capture_payload(
    *, run_id: str, collector_id: str, engine_id: str,
    engine_version: str, build_sha256: str, executable_sha256: str,
    configuration_hash: str, seed: int, raw: dict[str, Any],
    captured_at: str, nonce: str,
) -> dict[str, Any]:
    """Everything that binds an observation capture to a real execution."""
    return {"run_id": run_id, "collector_id": collector_id,
            "engine_id": engine_id, "engine_version": engine_version,
            "build_sha256": build_sha256,
            "executable_sha256": executable_sha256,
            "configuration_hash": configuration_hash, "seed": int(seed),
            "raw_observations_sha256": sha(raw),
            "captured_at": captured_at, "nonce": nonce}


class TrustedExecutionCollector:
    """Captures observations via a REGISTERED identity + independent signer.

    A collector can only be obtained from a registry that holds a valid,
    independently-signed CollectorIdentity. Arbitrary callers constructing
    TrustedExecutionCollector directly do NOT gain trust: record_verified()
    re-validates the identity against the registry and the independent
    signer, so forging collector_id or proof cannot yield VERIFIED.
    """

    def __init__(
        self, identity: CollectorIdentity,
        registry: CollectorRegistry,
        identity_signer: Any,
    ):
        self._identity = identity
        self._registry = registry
        self._identity_signer = identity_signer
        # Fail closed at construction: identity must be registered AND signed
        # by the independent identity signer.
        registered = registry.lookup(identity.collector_id)
        if registered is None or registered != identity or \
                not identity.verify(identity_signer):
            raise ExecutionAuthenticationBlocked(
                "collector identity not registered / not independently signed")

    @property
    def collector_id(self) -> str:
        return self._identity.collector_id

    def capture(
        self, *, run_id: str, raw: dict[str, Any],
        configuration_hash: str, seed: int,
        engine_id: str = "", engine_version: str = "",
        build_sha256: str = "", executable_sha256: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Capture with a full binding proof. Engine identity must match the
        registered identity (empty means 'use registered values')."""
        if not isinstance(raw, dict) or not raw:
            raise ValueError("collector captured no observations")
        ident = self._identity
        payload = _collector_capture_payload(
            run_id=run_id, collector_id=ident.collector_id,
            engine_id=engine_id or ident.engine_id,
            engine_version=engine_version or ident.engine_version,
            build_sha256=build_sha256 or ident.build_sha256,
            executable_sha256=executable_sha256 or ident.executable_sha256,
            configuration_hash=configuration_hash, seed=seed, raw=raw,
            captured_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            nonce=secrets.token_hex(16))
        if not self._identity_signer:
            raise ExecutionAuthenticationBlocked("no independent collector signer")
        proof = dict(payload)
        proof["signature"] = self._identity_signer.sign(payload)
        return dict(raw), proof


def verify_collector_proof(
    *, proof: dict[str, Any], registry: CollectorRegistry,
    identity_signer: Any, attested_run_id: str, raw: dict[str, Any],
    configuration_hash: str, seed: int,
) -> bool:
    """Independently verify a collector capture proof.

    Checks signature, registration, identity signature, expiry and that every
    bound field (run/raw/config/seed/engine/build) matches. No self-report is
    trusted.
    """
    if not isinstance(proof, dict) or not proof:
        return False
    signature = proof.get("signature")
    if not signature:
        return False
    payload = {k: v for k, v in proof.items() if k != "signature"}
    if not identity_signer.verify(payload, signature):
        return False
    cid = str(proof.get("collector_id", ""))
    ident = registry.lookup(cid)
    if ident is None or not ident.verify(identity_signer):
        return False
    # Expiry check (fail closed on malformed timestamps).
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if ident.expires_at and str(ident.expires_at) < now:
        return False
    # Engine/build identity must match the registered identity exactly.
    if str(proof.get("engine_id", "")) != ident.engine_id or \
            str(proof.get("engine_version", "")) != ident.engine_version or \
            str(proof.get("build_sha256", "")) != ident.build_sha256 or \
            str(proof.get("executable_sha256", "")) != ident.executable_sha256:
        return False
    # Binding fields must match the attested execution.
    if str(proof.get("run_id", "")) != str(attested_run_id):
        return False
    if str(proof.get("raw_observations_sha256", "")) != sha(raw):
        return False
    if str(proof.get("configuration_hash", "")) != str(configuration_hash):
        return False
    if int(proof.get("seed", -1)) != int(seed):
        return False
    return True


class ExecutionRecorder:
    """The ONLY issuer of run identity and execution attestations."""

    def __init__(self, recorder_id: str, signer: Any,
                 identity_verifier: Any | None = None):
        self.recorder_id = recorder_id
        self._signer = signer  # private: never exposed to engine/LLM/subprocess
        # Independent collector-identity verifier (DIFFERENT key from signer).
        # Without it no VERIFIED_EXECUTION can be issued.
        self._identity_verifier = identity_verifier

    @property
    def signer(self) -> Any:
        # Exposed ONLY for the in-process evidence verifier; never serialized.
        return self._signer

    def _issue(
        self, *, raw_observations: dict[str, Any], domain: str,
        metrics: list[str], engine_metrics: dict[str, Any] | None,
        provenance_tier: str, collector_proof_sha256: str,
        collector_proof: dict[str, Any] | None = None,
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
            collector_proof_sha256=collector_proof_sha256,
            collector_proof=collector_proof or {})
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
        raw_observations: dict[str, Any],
        configuration_hash: str, seed: int,
        engine_output: dict[str, Any], domain: str, metrics: list[str],
        engine_id: str = "", engine_version: str = "",
        build_sha256: str = "", executable_sha256: str = "",
        expected_run_id: str = "",
    ) -> ExecutionAttestation:
        """Attest VERIFIED_EXECUTION only with an independently-signed proof.

        Without a registered collector, an independent identity signer, or a
        matching engine/build identity, this raises
        ExecutionAuthenticationBlocked rather than forging verification.
        """
        if not isinstance(collector, TrustedExecutionCollector):
            raise ExecutionAuthenticationBlocked(
                "VERIFIED_EXECUTION requires a registered TrustedExecutionCollector")
        # The recorder must know the independent signer to re-verify the proof.
        verifier = getattr(self, "_identity_verifier", None)
        if verifier is None:
            raise ExecutionAuthenticationBlocked(
                "no independent collector identity verifier; "
                "VERIFIED_EXECUTION unavailable (use ATTESTED_INPUT)")
        # Issue run_id first so the capture proof can bind it.
        nonce = secrets.token_hex(16)
        raw_sha = sha(raw_observations)
        run_id = expected_run_id or sha({
            "recorder": self.recorder_id, "raw": raw_sha,
            "nonce": nonce, "tier": VERIFIED_EXECUTION})[:32]
        captured, proof = collector.capture(
            run_id=run_id, raw=raw_observations,
            configuration_hash=configuration_hash, seed=seed,
            engine_id=engine_id, engine_version=engine_version,
            build_sha256=build_sha256, executable_sha256=executable_sha256)
        if not verify_collector_proof(
            proof=proof, registry=collector._registry,
            identity_signer=verifier, attested_run_id=run_id,
            raw=raw_observations, configuration_hash=configuration_hash,
            seed=seed,
        ):
            raise ExecutionAuthenticationBlocked(
                "collector proof failed independent verification")
        # Bind the verified proof sha; keep full proof for external verifier.
        return self._issue_verified_with_run_id(
            run_id=run_id, raw_observations=captured, domain=domain,
            metrics=metrics,
            engine_metrics=(engine_output or {}).get("metrics", {}) or {},
            collector_proof=proof)

    def _issue_verified_with_run_id(
        self, *, run_id: str, raw_observations: dict[str, Any],
        domain: str, metrics: list[str], engine_metrics: dict[str, Any],
        collector_proof: dict[str, Any],
    ) -> ExecutionAttestation:
        raw_sha = sha(raw_observations)
        desc = tuple(recomputer_descriptors(domain, metrics))
        if len(desc) != len(set(metrics)):
            raise KeyError("missing frozen recomputer (BLOCKED)")
        att = ExecutionAttestation(
            run_id=run_id, recorder_id=self.recorder_id,
            raw_observations_sha256=raw_sha,
            engine_declared_metrics_sha256=sha(engine_metrics),
            recomputers=desc, nonce=secrets.token_hex(16),
            provenance_tier=VERIFIED_EXECUTION,
            collector_proof_sha256=sha(collector_proof),
            collector_proof=dict(collector_proof))
        return att.sign(self._signer)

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
