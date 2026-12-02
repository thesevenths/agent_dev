"""P0-H3: Director must not turn an LLM boolean into transfer evidence."""
from __future__ import annotations

import pytest

from research_runtime.director.action_handlers import (
    ActionUnavailableError,
    HandlerContext,
    handler_transfer_to_new_domain,
)


def _decision(**changes):
    base = {
        "decision_id": "d_transfer",
        "target_question": "does the method transfer?",
        "proposed_changes": {
            "target_domain": "finance",
            "target_baseline": 0.5,
            "metric_name": "mse",
            "metric_direction": "lower",
            "source_domain": "physics",
            "source_theory": "t",
            "source_evidence": ("e1",),
            "applicability_match": True,
        },
    }
    base["proposed_changes"].update(changes)
    return base


def _engine_out(**kw):
    out = {
        "status": "EXECUTED",
        "metrics": {"mse": 0.3},
        "seed_records": tuple(
            {"seed": s, "metrics": {"mse": 0.3}} for s in (1, 2, 3)),
        "applicability_evidence": ({
            "evidence_ref": "e1",
            "condition": "target shares covariate shift with source",
            "matched": True,
        },),
    }
    out.update(kw)
    return out


def _handler(tmp_path, engine_out):
    # H2: provide a REAL sealed evidence artifact so evidence_ref resolves.
    ev = tmp_path / "evidence"; ev.mkdir(exist_ok=True)
    (ev / "e1.json").write_text('{"decision_id": "prior"}', encoding="utf-8")
    ctx = HandlerContext(
        artifacts_dir=tmp_path,
        capabilities={"target_engine": lambda d: engine_out},
        evidence_dir=ev)
    return ctx


class TestDirectorTransferEvidence:
    def test_real_evidence_can_be_recorded(self, tmp_path):
        out = handler_transfer_to_new_domain(
            _handler(tmp_path, _engine_out()), _decision())
        assert out["entity_kind"] == "TransferResult"
        assert out["transfer"]["verdict"] == "PASS"

    def test_llm_boolean_alone_is_rejected(self, tmp_path):
        """P0-H3 reverse test: no applicability evidence -> unavailable."""
        out = _engine_out()
        out.pop("applicability_evidence")
        with pytest.raises(ActionUnavailableError, match="applicability_evidence"):
            handler_transfer_to_new_domain(_handler(tmp_path, out), _decision())

    def test_seed_parameter_list_is_rejected(self, tmp_path):
        """P0-H3 reverse test: seeds list is not per-seed execution."""
        out = _engine_out()
        out.pop("seed_records")
        out["seeds"] = [1, 2, 3]
        with pytest.raises(ActionUnavailableError, match="per-seed execution records"):
            handler_transfer_to_new_domain(_handler(tmp_path, out), _decision())

    def test_llm_supplied_evidence_is_rejected(self, tmp_path):
        """P0-H3 reverse: evidence must come from the engine, not the LLM."""
        out = _engine_out()
        out.pop("applicability_evidence")
        decision = _decision(applicability_evidence=(
            {"evidence_ref": "e1", "condition": "fake", "matched": True},))
        with pytest.raises(ActionUnavailableError, match="target-domain engine"):
            handler_transfer_to_new_domain(_handler(tmp_path, out), decision)
