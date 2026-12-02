"""Recursive Harness RSI campaign: four arms, multi-generation, paired gates."""
from .campaign import (
    ARM_NAMES,
    CampaignConfig,
    GenerationRecord,
    HiddenTestLeakageError,
    RSICampaignResult,
    run_recursive_harness_rsi_campaign,
)
from .improver import (
    ImproverSpec,
    ImproverVersion,
    PromotionDecision,
    StrategyArtifact,
    StrategyDiff,
    StrategyEvaluation,
    StrategyExecution,
    StrategyPromotion,
    build_strategy,
    diff_specs,
)
from .paired_gate import (
    GateDecision,
    PairedResult,
    PairedSample,
    paired_promotion_gate,
)

__all__ = [
    "run_recursive_harness_rsi_campaign", "CampaignConfig",
    "GenerationRecord", "RSICampaignResult", "ARM_NAMES",
    "HiddenTestLeakageError",
    "ImproverSpec", "ImproverVersion", "StrategyArtifact", "StrategyDiff",
    "StrategyEvaluation", "StrategyExecution", "StrategyPromotion",
    "PromotionDecision", "build_strategy", "diff_specs",
    "PairedSample", "PairedResult", "paired_promotion_gate", "GateDecision",
]
