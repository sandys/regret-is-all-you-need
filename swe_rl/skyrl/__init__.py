"""
SkyRL integration for SWE-RL.

This module provides SkyRL-compatible wrappers for the SWE-RL visual
reinforcement learning environment, enabling distributed training with
Ray and the SkyRL training framework.

Components:
- env: SkyRL-compatible environment wrapper (BaseTextEnv)
- reward: Multi-signal reward flattening
- generator: SkyRL Generator for trajectory collection
- data: Parquet data conversion utilities
"""

from swe_rl.skyrl.env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    SWEBenchOpenEnv,
    SWEBenchSkyRLEnv,
)
from swe_rl.skyrl.reward import flatten_reward, DEFAULT_REWARD_WEIGHTS
from swe_rl.skyrl.data import convert_swebench_to_parquet

__all__ = [
    # OpenEnv interface
    "BaseTextEnv",
    "BaseTextEnvStepOutput",
    "SWEBenchOpenEnv",
    # Legacy (internal use)
    "SWEBenchSkyRLEnv",
    # Rewards
    "flatten_reward",
    "DEFAULT_REWARD_WEIGHTS",
    # Data utilities
    "convert_swebench_to_parquet",
]
