"""Recursive Harness RSI campaign: four arms, multi-generation, hidden test isolation."""
from .campaign import (
    ARM_NAMES,
    CampaignConfig,
    GenerationRecord,
    HiddenTestLeakageError,
    HiddenTestSet,
    RSICampaignResult,
    run_recursive_harness_rsi_campaign,
)

__all__ = [
    "run_recursive_harness_rsi_campaign", "CampaignConfig",
    "GenerationRecord", "RSICampaignResult", "ARM_NAMES",
    "HiddenTestSet", "HiddenTestLeakageError",
]
