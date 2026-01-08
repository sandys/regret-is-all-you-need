"""
SkyRL-compatible environment wrappers.

Provides BaseTextEnv implementations that wrap our Docker-based
SWEBenchVisualEnv for use with SkyRL's training framework.

Exports:
    - BaseTextEnv: Abstract base class for text-based environments
    - BaseTextEnvStepOutput: Dataclass for step output
    - SWEBenchOpenEnv: OpenEnv-compatible SWE-bench environment
    - SWEBenchSkyRLEnv: Internal environment implementation
"""

from swe_rl.skyrl.env.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
from swe_rl.skyrl.env.openenv_wrapper import SWEBenchOpenEnv
from swe_rl.skyrl.env.swe_bench_env import SWEBenchSkyRLEnv

# Environment registry for SkyRL discovery
ENV_REGISTRY = {
    "swe-bench": SWEBenchOpenEnv,
}


def get_env(name: str) -> type:
    """
    Get environment class by name.

    Args:
        name: Environment name (e.g., "swe-bench")

    Returns:
        Environment class

    Raises:
        KeyError: If environment not found
    """
    if name not in ENV_REGISTRY:
        raise KeyError(f"Environment '{name}' not found. Available: {list(ENV_REGISTRY.keys())}")
    return ENV_REGISTRY[name]


__all__ = [
    "BaseTextEnv",
    "BaseTextEnvStepOutput",
    "SWEBenchOpenEnv",
    "SWEBenchSkyRLEnv",
    "ENV_REGISTRY",
    "get_env",
]
