"""ModelSpec -> real engine bridge tests (no fake training claimed)."""
from __future__ import annotations

import pytest

from research_runtime.models import (
    ExperimentSpecV2,
    ModelModule,
    ModelSpec,
    execute_model_spec,
)


def _level2_spec():
    return ModelSpec(
        modules=(
            ModelModule(module_id="enc", kind="Encoder",
                        params={"hidden_dim": 32}),
            ModelModule(module_id="pred", kind="JEPAPredictor",
                        params={"hidden_dim": 16}),
        ),
        connections=({"from_module": "enc", "to_module": "pred"},),
    )


def _experiment():
    return ExperimentSpecV2(model_spec=_level2_spec(),
                            dataset_id="pendulum", seed=42)


class TestModelExecutionBridge:
    def test_custom_module_is_level3_blocked(self, tmp_path):
        spec = ModelSpec(modules=(ModelModule(
            module_id="x", kind="CUSTOM", source_code_reference="m.py"),))
        r = execute_model_spec(spec, experiment=_experiment(), workdir=tmp_path)
        assert r.status == "LEVEL3_BLOCKED"
        assert r.level == 3
        assert "sandbox" in r.reason.lower()
        assert r.metrics == {}

    def test_unsupported_primitive_rejected_not_downgraded(self, tmp_path):
        spec = ModelSpec(modules=(ModelModule(module_id="t", kind="Transformer"),))
        r = execute_model_spec(spec, experiment=_experiment(), workdir=tmp_path)
        assert r.status in ("INVALID_MODEL", "LEVEL3_BLOCKED")
        assert r.metrics == {}

    def test_level2_calls_real_backend_with_translated_overrides(self, tmp_path):
        calls = []

        def fake_backend(**kwargs):
            calls.append(kwargs)
            return {"metrics": {"latent_mse@1": 0.1}, "run_id": "real_1"}

        r = execute_model_spec(
            _level2_spec(), experiment=_experiment(), workdir=tmp_path,
            backend=fake_backend)
        assert r.status == "EXECUTED"
        assert calls
        assert calls[0]["seed"] == 42
        assert calls[0]["overrides"]["model.predictor_hidden"] == [16]
        assert r.metrics["latent_mse@1"] == 0.1
        assert r.experiment_spec["model_spec_sha"]

    def test_engine_failure_is_unavailable_not_fake_metrics(self, tmp_path):
        def failing_backend(**kwargs):
            raise RuntimeError("engine offline")

        r = execute_model_spec(
            _level2_spec(), experiment=_experiment(), workdir=tmp_path,
            backend=failing_backend)
        assert r.status == "ENGINE_UNAVAILABLE"
        assert r.metrics == {}
        assert "no metrics fabricated" in r.reason


class TestModelSpecDAG:
    def test_cycle_rejected(self):
        from research_runtime.models import ModelSpec, ModelModule, ModelConnection
        from research_runtime.models.model_spec import ArchitectureValidationError
        spec = ModelSpec(
            modules=(ModelModule(module_id="a", kind="Encoder"),
                     ModelModule(module_id="b", kind="Decoder")),
            connections=(ModelConnection(from_module="a", to_module="b"),
                         ModelConnection(from_module="b", to_module="a")),
        )
        with pytest.raises(ArchitectureValidationError, match="cycle"):
            __import__("research_runtime.models.model_spec", fromlist=["validate_architecture"]).validate_architecture(spec)
