"""
SkyRL-compatible environment wrappers.

Provides BaseTextEnv implementations that wrap our Docker-based
SWEBenchVisualEnv for use with SkyRL's training framework.
"""

from swe_rl.skyrl.env.swe_bench_env import SWEBenchSkyRLEnv

__all__ = ["SWEBenchSkyRLEnv"]
