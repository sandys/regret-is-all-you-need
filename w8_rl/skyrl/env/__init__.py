"""
SkyRL-compatible environment wrappers.

Provides BaseTextEnv implementations that wrap our Docker-based
SWEBenchVisualEnv for use with SkyRL's training framework.

Exports:
    - BaseTextEnv: Abstract base class for text-based environments
    - BaseTextEnvStepOutput: TypedDict for step output
    - ConversationType: Type alias for conversation (List[Message])
    - Message: TypedDict for single message
    - SWEBenchOpenEnv: OpenEnv-compatible SWE-bench environment
    - SWEBenchSkyRLEnv: Internal environment implementation
    - DEFAULT_DOCKER_NETWORK: Default network name ("griddly-ray-w8-rl")
"""

from w8_rl.skyrl.env.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
    Message,
)
from w8_rl.skyrl.env.openenv_wrapper import (
    SWEBenchOpenEnv,
    DEFAULT_DOCKER_NETWORK,
)
from w8_rl.skyrl.env.design2code_env import Design2CodeSkyRLEnv
from w8_rl.skyrl.env.swe_bench_env import SWEBenchSkyRLEnv
from w8_rl.skyrl.env.ray_backed_env import (
    RayBackedTextEnv,
    create_env_from_task,
)
from w8_rl.skyrl.env.obsref_adapter import (
    obsref_to_conversation,
    obsref_to_assistant_response,
    create_system_prompt,
)

# Environment registry for SkyRL discovery
ENV_REGISTRY = {
    "swe-bench": SWEBenchOpenEnv,
    "design2code": Design2CodeSkyRLEnv,
    "ray-backed": RayBackedTextEnv,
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
    # Base types
    "BaseTextEnv",
    "BaseTextEnvStepOutput",
    "ConversationType",
    "Message",
    # Environments
    "SWEBenchOpenEnv",
    "SWEBenchSkyRLEnv",
    "Design2CodeSkyRLEnv",
    "RayBackedTextEnv",
    # Factory functions
    "create_env_from_task",
    # ObsRef adapter
    "obsref_to_conversation",
    "obsref_to_assistant_response",
    "create_system_prompt",
    # Constants
    "DEFAULT_DOCKER_NETWORK",
    # Registry
    "ENV_REGISTRY",
    "get_env",
]
