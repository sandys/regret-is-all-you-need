"""
Reward utilities for SkyRL integration.

Provides functions to flatten our multi-signal rewards (visual, semantic,
ChromiumRL, patch) into a scalar value for SkyRL training.
"""

from swe_rl.skyrl.reward.multi_signal import (
    flatten_reward,
    DEFAULT_REWARD_WEIGHTS,
    RewardWeights,
    extract_reward_components,
    compute_skyrl_reward,
)

__all__ = [
    "flatten_reward",
    "DEFAULT_REWARD_WEIGHTS",
    "RewardWeights",
    "extract_reward_components",
    "compute_skyrl_reward",
]
