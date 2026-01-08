"""
OpenEnv-compatible wrapper for SWE-bench environment.

Provides SWEBenchOpenEnv that extends BaseTextEnv interface,
enabling compatibility with SkyRL's training framework.
"""

from typing import Any, Dict, Optional, Tuple, Union, List

from swe_rl.skyrl.env.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
from swe_rl.skyrl.env.swe_bench_env import SWEBenchSkyRLEnv


class SWEBenchOpenEnv(BaseTextEnv):
    """
    OpenEnv-compatible wrapper for SWE-bench environment.

    Wraps SWEBenchSkyRLEnv to provide the standard BaseTextEnv interface
    expected by SkyRL training infrastructure.

    Usage:
        # From instance ID (standard usage)
        env = SWEBenchOpenEnv.from_instance("django__django-12345")

        # From Docker image (OpenEnv pattern)
        env = SWEBenchOpenEnv.from_docker_image("swe-rl-task-django__django-12345")

        # Direct initialization
        env = SWEBenchOpenEnv(inner_env)

        # Run episode
        prompt, meta = env.init(problem_statement)
        while True:
            action = model.generate(prompt)
            result = env.step(action)
            if result.done:
                break
            prompt = result.observations
        env.close()
    """

    def __init__(self, inner_env: SWEBenchSkyRLEnv):
        """
        Initialize with an existing SWEBenchSkyRLEnv.

        Args:
            inner_env: The wrapped environment instance
        """
        self._inner = inner_env

    @classmethod
    def from_instance(
        cls,
        instance_id: str,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = "swe-rl-net",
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
        docker_network: str = "swe-rl-net",
        max_turns: int = 30,
        reward_weights: Optional[Dict[str, float]] = None,
        dataset: str = "verified",
    ) -> "SWEBenchOpenEnv":
        """
        Create environment from Docker image name.

        OpenEnv pattern - extracts instance_id from image name.
        Image names follow pattern: swe-rl-task-{instance_id}

        Args:
            image_name: Docker image name (e.g., "swe-rl-task-django__django-12345")
            cdp_url: Chrome DevTools Protocol URL
            docker_network: Docker network for container communication
            max_turns: Maximum agent turns before termination
            reward_weights: Custom reward weights (uses defaults if None)
            dataset: Dataset to use ("verified" or "multimodal")

        Returns:
            SWEBenchOpenEnv instance
        """
        # Extract instance_id from image name
        # Format: swe-rl-task-{instance_id} or just {instance_id}
        if image_name.startswith("swe-rl-task-"):
            instance_id = image_name[len("swe-rl-task-"):]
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

    def init(self, problem_statement: str) -> Tuple[str, Dict[str, Any]]:
        """
        Initialize the environment for a new episode.

        Args:
            problem_statement: The problem/task description for the agent

        Returns:
            Tuple of (initial_prompt, metadata)
        """
        return self._inner.init(problem_statement)

    def step(self, action: str) -> BaseTextEnvStepOutput:
        """
        Execute an action in the environment.

        Args:
            action: The LLM's output containing thought and action

        Returns:
            BaseTextEnvStepOutput with observations, reward, done, metadata
        """
        result = self._inner.step(action)

        # Convert observations to string if needed
        observations: Union[str, List[str]]
        if isinstance(result.observations, list):
            observations = result.observations
        else:
            observations = str(result.observations)

        return BaseTextEnvStepOutput(
            observations=observations,
            reward=result.reward,
            done=result.done,
            metadata=result.metadata,
        )

    def close(self):
        """Clean up environment resources."""
        self._inner.close()

    @property
    def instance_id(self) -> str:
        """Get the SWE-bench instance ID."""
        return self._inner.instance_id

    @property
    def turn_count(self) -> int:
        """Get current turn count."""
        return self._inner._turn_count

    @property
    def max_turns(self) -> int:
        """Get maximum turns."""
        return self._inner.max_turns
