"""
SkyRL Generator for SWE-bench visual tasks.

Manages trajectory generation, Docker container lifecycle, and Android
emulator sidecars for distributed training with Ray.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import docker

from w8_rl.skyrl.env import SWEBenchOpenEnv, ConversationType
from w8_rl.skyrl.reward.multi_signal import RewardWeights

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryResult:
    """Result from trajectory generation."""

    instance_id: str
    prompt: str
    turns: List[Dict[str, Any]] = field(default_factory=list)
    final_reward: float = 0.0
    success: bool = False
    tests_passed: bool = False
    agent_made_changes: bool = False
    total_turns: int = 0
    error: Optional[str] = None

    # Detailed reward breakdown
    reward_components: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "instance_id": self.instance_id,
            "prompt": self.prompt,
            "turns": self.turns,
            "final_reward": self.final_reward,
            "success": self.success,
            "tests_passed": self.tests_passed,
            "agent_made_changes": self.agent_made_changes,
            "total_turns": self.total_turns,
            "error": self.error,
            "reward_components": self.reward_components,
        }


class SWEBenchGenerator:
    """
    SkyRL Generator for SWE-bench visual tasks.

    Manages Docker sidecar lifecycle and environment creation.
    Handles emulator restart between tasks per CLAUDE.md requirements.

    Usage:
        generator = SWEBenchGenerator(cdp_url="http://android-sidecar:9224")

        # For each training sample
        trajectory = generator.generate(
            sample={"instance_id": "django__django-12345", "problem_statement": "..."},
            model_responses=["<thought>...</thought><action>...</action>", ...]
        )
    """

    def __init__(
        self,
        max_turns: int = 30,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = "griddly-ray-w8-rl",
        android_container_name: str = "griddly-android-world",
        reward_weights: Optional[Dict[str, float]] = None,
        restart_emulator: bool = True,
        emulator_warmup_seconds: int = 60,
    ):
        """
        Initialize the SWE-bench Generator.

        Args:
            max_turns: Maximum agent turns per episode
            cdp_url: CDP URL for browser connection
            docker_network: Docker network for containers
            android_container_name: Name of Android emulator container
            reward_weights: Custom reward weights
            restart_emulator: Whether to restart emulator between tasks (CRITICAL)
            emulator_warmup_seconds: Seconds to wait after emulator restart
        """
        self.max_turns = max_turns
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.android_container_name = android_container_name
        self.reward_weights = reward_weights
        self.restart_emulator = restart_emulator
        self.emulator_warmup_seconds = emulator_warmup_seconds

        # Docker client for emulator management
        self._docker_client: Optional[docker.DockerClient] = None

    def _get_docker_client(self) -> docker.DockerClient:
        """Get or create Docker client."""
        if self._docker_client is None:
            self._docker_client = docker.from_env()
        return self._docker_client

    def _restart_android_sidecar(self):
        """
        Restart the Android emulator container.

        CRITICAL: This is MANDATORY per CLAUDE.md requirements.
        Browser state accumulates between tasks, causing CDP issues.
        """
        if not self.restart_emulator:
            logger.warning(
                "Emulator restart disabled - this may cause CDP connection issues!"
            )
            return

        try:
            client = self._get_docker_client()
            container = client.containers.get(self.android_container_name)

            logger.info(f"Restarting Android emulator: {self.android_container_name}")
            container.restart(timeout=30)

            # Wait for container to become healthy
            logger.info(f"Waiting {self.emulator_warmup_seconds}s for emulator warmup...")
            time.sleep(self.emulator_warmup_seconds)

            # Verify container is running
            container.reload()
            if container.status != "running":
                raise RuntimeError(
                    f"Android container not running after restart: {container.status}"
                )

            logger.info("Android emulator restarted successfully")

        except docker.errors.NotFound:
            logger.warning(
                f"Android container '{self.android_container_name}' not found. "
                "Make sure the emulator is running."
            )
        except Exception as e:
            logger.error(f"Failed to restart Android emulator: {e}")
            raise

    def generate(
        self,
        sample: Dict[str, Any],
        model_responses: List[str],
    ) -> TrajectoryResult:
        """
        Generate trajectory for one SWE-bench task.

        Args:
            sample: Row from parquet with task data (must have instance_id)
            model_responses: List of LLM outputs for multi-turn interaction

        Returns:
            TrajectoryResult with trajectory, rewards, and metadata
        """
        instance_id = sample["instance_id"]
        problem_statement = sample.get("problem_statement", "")

        logger.info(f"Generating trajectory for {instance_id}")

        # CRITICAL: Restart emulator before each task
        self._restart_android_sidecar()

        result = TrajectoryResult(instance_id=instance_id, prompt="")

        env = SWEBenchOpenEnv.from_instance(
            instance_id=instance_id,
            cdp_url=self.cdp_url,
            docker_network=self.docker_network,
            max_turns=self.max_turns,
            reward_weights=self.reward_weights,
        )

        try:
            # Initialize environment (ConversationType input per SkyRL spec)
            prompt_conv: ConversationType = [{"role": "user", "content": problem_statement}]
            initial_conv, init_meta = env.init(prompt_conv)
            # Extract prompt string from conversation for result
            result.prompt = initial_conv[0]["content"] if initial_conv else ""

            # Execute multi-turn interaction
            for i, response in enumerate(model_responses):
                logger.debug(f"Turn {i + 1}/{len(model_responses)}")

                step_result = env.step(response)

                # TypedDict uses dict access (step_result["key"] not step_result.key)
                result.turns.append({
                    "turn": i + 1,
                    "response": response,
                    "observations": step_result["observations"],
                    "reward": step_result["reward"],
                    "done": step_result["done"],
                    "metadata": step_result.get("metadata", {}),
                })

                if step_result["done"]:
                    result.final_reward = step_result["reward"]
                    metadata = step_result.get("metadata", {})
                    result.tests_passed = metadata.get("tests_passed", False)
                    result.agent_made_changes = metadata.get(
                        "agent_made_changes", False
                    )
                    result.reward_components = metadata.get(
                        "reward_components", {}
                    )
                    break

            result.total_turns = len(result.turns)

            # Determine success (same criteria as collect.py)
            result.success = (
                result.agent_made_changes
                and result.tests_passed
                and result.final_reward > 0.85
            )

            logger.info(
                f"Trajectory complete: {instance_id} - "
                f"{'SUCCESS' if result.success else 'FAILED'} - "
                f"reward={result.final_reward:.3f}, turns={result.total_turns}"
            )

        except Exception as e:
            logger.error(f"Error generating trajectory for {instance_id}: {e}")
            result.error = str(e)

        finally:
            env.close()

        return result

    def generate_batch(
        self,
        samples: List[Dict[str, Any]],
        model_responses_batch: List[List[str]],
    ) -> List[TrajectoryResult]:
        """
        Generate trajectories for multiple tasks.

        Note: Tasks are processed sequentially due to emulator restart requirement.
        For parallel execution, use Ray actors with separate emulator sidecars.

        Args:
            samples: List of task samples
            model_responses_batch: List of model response lists (one per task)

        Returns:
            List of TrajectoryResults
        """
        results = []

        for sample, model_responses in zip(samples, model_responses_batch):
            result = self.generate(sample, model_responses)
            results.append(result)

        return results

    def close(self):
        """Cleanup resources."""
        if self._docker_client:
            self._docker_client.close()
            self._docker_client = None


# Ray actor wrapper for distributed training
def create_ray_generator_actor(
    max_turns: int = 30,
    cdp_url: str = "http://localhost:9224",
    docker_network: str = "griddly-ray-w8-rl",
    android_container_name: str = "griddly-android-world",
    reward_weights: Optional[Dict[str, float]] = None,
):
    """
    Create a Ray actor for distributed trajectory generation.

    Each actor should have its own Android emulator sidecar.

    Usage:
        import ray

        @ray.remote
        class GeneratorActor:
            def __init__(self):
                self.generator = create_ray_generator_actor(...)

            def generate(self, sample, responses):
                return self.generator.generate(sample, responses)

        # Create actors with different sidecar names
        actors = [
            GeneratorActor.remote()  # Uses android-sidecar-0
            for i in range(num_workers)
        ]
    """
    return SWEBenchGenerator(
        max_turns=max_turns,
        cdp_url=cdp_url,
        docker_network=docker_network,
        android_container_name=android_container_name,
        reward_weights=reward_weights,
        restart_emulator=True,  # Always restart between tasks
    )
