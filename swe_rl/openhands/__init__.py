"""
OpenHands integration for SWE-RL.

Provides real AI agent evaluation on SWE-bench with multi-signal rewards:
- Visual (SSIM screenshot comparison)
- Semantic (accessibility tree analysis)
- ChromiumRL (WootzApp custom CDP signals)
- Patch similarity (Meta swerl)
- Test-based (FAIL_TO_PASS verification)
"""

from .agent import OpenHandsAgent, AgentResult
from .evaluator import (
    OpenHandsEvaluator,
    BestOfKConfig,
    BestOfKResult,
    SampleResult,
)
from .reward_collector import RewardCollector, RewardBundle
from .logging_config import setup_detailed_logging

__all__ = [
    # Agent
    "OpenHandsAgent",
    "AgentResult",
    # Evaluator
    "OpenHandsEvaluator",
    "BestOfKConfig",
    "BestOfKResult",
    "SampleResult",
    # Rewards
    "RewardCollector",
    "RewardBundle",
    # Logging
    "setup_detailed_logging",
]
