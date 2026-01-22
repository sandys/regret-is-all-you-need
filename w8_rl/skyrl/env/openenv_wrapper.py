"""
OpenEnv-compatible wrapper for SWE-bench environment.

Provides SWEBenchOpenEnv that extends BaseTextEnv interface,
enabling compatibility with SkyRL's training framework.

Per SkyRL spec:
- init() accepts ConversationType
- step() returns BaseTextEnvStepOutput (TypedDict)
- docker_network defaults to "ray-w8-rl"
"""

from typing import Any, Dict, Optional, Tuple

from w8_rl.skyrl.env.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
)
from w8_rl.skyrl.env.swe_bench_env import SWEBenchSkyRLEnv


# Default docker network (per CLAUDE.md: ray-w8-rl, NOT w8-rl-net)
DEFAULT_DOCKER_NETWORK = "ray-w8-rl"


class SWEBenchOpenEnv(BaseTextEnv):
    """
    OpenEnv-compatible wrapper for SWE-bench environment.

    Wraps SWEBenchSkyRLEnv to provide the standard BaseTextEnv interface
    expected by SkyRL training infrastructure.

    Usage:
        # From instance ID (standard usage)
        env = SWEBenchOpenEnv.from_instance("django__django-12345")

        # From Docker image (OpenEnv pattern)
        env = SWEBenchOpenEnv.from_docker_image("w8-rl-task-django__django-12345")

        # Direct initialization
        env = SWEBenchOpenEnv(inner_env)

        # Run episode (ConversationType input per SkyRL spec)
        prompt_conv, meta = env.init([{"role": "user", "content": problem_statement}])
        while True:
            action = model.generate(prompt_conv)
            result = env.step(action)
            if result["done"]:  # TypedDict uses dict access
                break
            prompt_conv = result["observations"]
        env.close()
    """

    def __init__(self, inner_env: SWEBenchSkyRLEnv):
        """
        Initialize with an existing SWEBenchSkyRLEnv.

        Args:
            inner_env: The wrapped environment instance
        """
        # Initialize base class (sets self.turns, self.max_turns, tool_groups)
        super().__init__()

        self._inner = inner_env
        # Sync max_turns with inner env
        self.max_turns = inner_env.max_turns

    @classmethod
    def from_instance(
        cls,
        instance_id: str,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = DEFAULT_DOCKER_NETWORK,
        max_turns: int = 30,
        reward_weights: Optional[Dict[str, float]] = None,
        dataset: str = "verified",
    ) -> "SWEBenchOpenEnv":
        """
        Create environment from SWE-bench instance ID.

        Args:
            instance_id: SWE-bench task identifier (e.g., "django__django-12345")
            cdp_url: Chrome DevTools Protocol URL
            docker_network: Docker network for container communication
                           (default: "ray-w8-rl" per CLAUDE.md)
            max_turns: Maximum agent turns before termination
            reward_weights: Custom reward weights (uses defaults if None)
            dataset: Dataset to use ("verified" or "multimodal")

        Returns:
            SWEBenchOpenEnv instance
        """
        inner = SWEBenchSkyRLEnv(
            instance_id=instance_id,
            cdp_url=cdp_url,
            docker_network=docker_network,
            max_turns=max_turns,
            reward_weights=reward_weights,
            dataset=dataset,
        )
        return cls(inner)

    @classmethod
    def from_docker_image(
        cls,
        image_name: str,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = DEFAULT_DOCKER_NETWORK,
        max_turns: int = 30,
        reward_weights: Optional[Dict[str, float]] = None,
        dataset: str = "verified",
    ) -> "SWEBenchOpenEnv":
        """
        Create environment from Docker image name.

        OpenEnv pattern - extracts instance_id from image name.
        Image names follow pattern: w8-rl-task-{instance_id}

        Args:
            image_name: Docker image name (e.g., "w8-rl-task-django__django-12345")
            cdp_url: Chrome DevTools Protocol URL
            docker_network: Docker network for container communication
                           (default: "ray-w8-rl" per CLAUDE.md)
            max_turns: Maximum agent turns before termination
            reward_weights: Custom reward weights (uses defaults if None)
            dataset: Dataset to use ("verified" or "multimodal")

        Returns:
            SWEBenchOpenEnv instance
        """
        # Extract instance_id from image name
        # Format: w8-rl-task-{instance_id} or just {instance_id}
        if image_name.startswith("w8-rl-task-"):
            instance_id = image_name[len("w8-rl-task-"):]
        else:
            instance_id = image_name

        return cls.from_instance(
            instance_id=instance_id,
            cdp_url=cdp_url,
            docker_network=docker_network,
            max_turns=max_turns,
            reward_weights=reward_weights,
            dataset=dataset,
        )

    def init(self, prompt: ConversationType) -> Tuple[ConversationType, Dict[str, Any]]:
        """
        Initialize the environment for a new episode.

        Per SkyRL spec: Accepts ConversationType.

        Args:
            prompt: Initial conversation (ConversationType)
                   Example: [{"role": "user", "content": "Fix this bug: ..."}]

        Returns:
            Tuple of (initial_conversation, metadata)
        """
        result = self._inner.init(prompt)
        # Sync turns with inner env
        self.turns = self._inner.turns
        return result

    def step(self, action: str) -> BaseTextEnvStepOutput:
        """
        Execute an action in the environment.

        Args:
            action: The LLM's output containing thought and action

        Returns:
            BaseTextEnvStepOutput (TypedDict) with observations, reward, done, metadata
        """
        result = self._inner.step(action)
        # Sync turns with inner env
        self.turns = self._inner.turns
        return result

    def close(self):
        """Clean up environment resources."""
        self._inner.close()

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get metrics for this episode.

        Returns:
            Dict with episode metrics from inner env
        """
        return self._inner.get_metrics()

    @property
    def instance_id(self) -> str:
        """Get the SWE-bench instance ID."""
        return self._inner.instance_id

    @property
    def turn_count(self) -> int:
        """Get current turn count (alias for self.turns)."""
        return self._inner.turns
