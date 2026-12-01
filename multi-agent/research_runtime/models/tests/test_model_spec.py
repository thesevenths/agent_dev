"""ModelSpec tests: open architecture space, strict types, no fake validity."""
from __future__ import annotations

import pytest

from research_runtime.models import (
    ArchitectureValidationError,
    ExperimentSpecV2,
    ModelModule,
    ModelSpec,
    TensorShape,
    validate_architecture,
    validate_proposal_strict,
)


def _spec(modules, connections=()):
    return ModelSpec(
        modules=tuple(modules),
        connections=tuple(connections),
        input_spec=TensorShape(dims=(64, 4)),
        output_spec=TensorShape(dims=(2,)),
    )


class TestModelSpec:
    def test_composes_structure_not_in_any_menu(self):
        s = _spec(
            modules=[
                ModelModule(module_id="enc", kind="Encoder",
                            params={"hidden_dim": 32},
                            input_shape=TensorShape(dims=(64, 4)),
                            output_shape=TensorShape(dims=(32,))),
                ModelModule(module_id="pred", kind="JEPAPredictor",
                            params={"hidden_dim": 16}),
                ModelModule(module_id="vic", kind="VICRegVariance"),
            ],
            connections=[{"from_module": "enc", "to_module": "pred"},
                         {"from_module": "pred", "to_module": "vic"}],
        )
        report = validate_architecture(s)
        assert report["architecturally_legal"]
        assert report["verdict"] == "NOT_EVALUATED"
        assert s.sha256

    def test_unknown_primitive_rejected(self):
        s = _spec([ModelModule(module_id="a", kind="MAGIC_LAYER")])
        with pytest.raises(ArchitectureValidationError, match="unknown primitive"):
            validate_architecture(s)

    def test_orphan_module_rejected(self):
        s = _spec(
            [ModelModule(module_id="a", kind="MLP"),
             ModelModule(module_id="b", kind="CNN")],
            connections=[],
        )
        with pytest.raises(ArchitectureValidationError, match="orphan"):
            validate_architecture(s)

    def test_custom_code_flagged_for_sandbox(self):
        s = _spec([ModelModule(module_id="x", kind="CUSTOM",
                               source_code_reference="models/my_op.py")])
        report = validate_architecture(s)
        assert report["needs_sandbox"] is True
        assert report["verdict"] == "NOT_EVALUATED"  # never auto-promote

    def test_custom_code_without_source_rejected(self):
        s = _spec([ModelModule(module_id="x", kind="CUSTOM")])
        with pytest.raises(ArchitectureValidationError, match="source reference"):
            validate_architecture(s)

    def test_tensor_shapes_positive(self):
        with pytest.raises(ValueError):
            TensorShape(dims=(0, 4))

    def test_experiment_spec_carries_budget(self):
        e = ExperimentSpecV2(model_spec=_spec([]), dataset_id="pendulum",
                             seed=42, max_params=5000)
        assert e.engine == "scinet"


class TestStrictProposal:
    def test_none_rule_no_longer_accepts_anything(self):
        ok, _, clean = validate_proposal_strict(
            {"model.predictor_hidden": [32, 16]}, {"model.predictor_hidden": None})
        assert ok and clean["model.predictor_hidden"] == [32, 16]

    def test_nested_structure_rejected(self):
        ok, why, _ = validate_proposal_strict(
            {"x": {"nested": {"evil": 1}}}, {"x": None})
        assert not ok and "unconstrained type dict" in why

    def test_callable_rejected(self):
        ok, why, _ = validate_proposal_strict(
            {"x": lambda: 1}, {"x": None})
        assert not ok

    def test_numeric_range_still_enforced(self):
        ok, _, clean = validate_proposal_strict(
            {"train.lr": 0.01}, {"train.lr": (1e-5, 0.1)})
        assert ok and clean["train.lr"] == 0.01
        ok, why, _ = validate_proposal_strict(
            {"train.lr": 10.0}, {"train.lr": (1e-5, 0.1)})
        assert not ok
