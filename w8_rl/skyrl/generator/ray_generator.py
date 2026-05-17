"""
Ray-based Generator actors for SkyRL SWE-bench tasks.

Implements the "one generator per env" pattern with Ray custom resource
control for sequential/parallel execution toggle.

Architecture:
    Controller routes prompts → Generator Actor (requires env_lock=1)
                                    ↓
                              SWEBenchSkyRLEnv
                                    ↓
                              Android Emulator (per-actor)

Sequential vs Parallel:
    - Sequential: ray start --resources='{"env_lock": 1}'
    - Parallel:   ray start --resources='{"env_lock": N}'
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

import ray

from w8_rl.skyrl.env import SWEBenchOpenEnv
from w8_rl.skyrl.generator.swebench_generator import (
    SWEBenchGenerator,
    TrajectoryResult,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Generator Registry - Maps task/env IDs to generator configurations
# =============================================================================

@dataclass
class GeneratorConfig:
    """Configuration for a task-specific generator."""

    task_id: str
    cdp_url: str = "http://griddly-android-world:9224"
    docker_network: str = "griddly-ray-w8-rl"
    android_container_name: str = "griddly-android-world"
    max_turns: int = 30
    emulator_warmup_seconds: int = 60
    reward_weights: Optional[Dict[str, float]] = None

    # Ray resource requirements
    num_cpus: float = 1.0
    num_gpus: float = 0.0
    env_lock: float = 1.0  # Requires 1 unit of env_lock resource

    # Custom resources for per-task throttling (optional)
    custom_resources: Dict[str, float] = field(default_factory=dict)


class GeneratorRegistry:
    """
    Registry for task-specific generator configurations.

    Supports:
    - Auto-discovery from tasks/ directory
    - Per-task custom configurations
    - Dynamic registration at runtime

    Usage:
        registry = GeneratorRegistry()
        registry.auto_register_from_tasks_dir()

        config = registry.get_config("django__django-10097")
        actor = registry.create_actor("django__django-10097")
    """

    def __init__(self):
        self._configs: Dict[str, GeneratorConfig] = {}
        self._default_config = GeneratorConfig(task_id="default")

    def register(self, config: GeneratorConfig) -> None:
        """Register a generator configuration for a task."""
        self._configs[config.task_id] = config
        logger.info(f"Registered generator config for: {config.task_id}")

    def get_config(self, task_id: str) -> GeneratorConfig:
        """Get configuration for a task, falling back to defaults."""
        if task_id in self._configs:
            return self._configs[task_id]

        # Create config with defaults for unknown task
        logger.warning(f"No specific config for {task_id}, using defaults")
        config = GeneratorConfig(task_id=task_id)
        return config

    def list_tasks(self) -> List[str]:
        """List all registered task IDs."""
        return list(self._configs.keys())

    def auto_register_from_tasks_dir(
        self,
        tasks_dir: Optional[str] = None,
        cdp_url: str = "http://griddly-android-world:9224",
        docker_network: str = "griddly-ray-w8-rl",
    ) -> int:
        """
        Auto-register generators from tasks/ directory.

        Scans for directories with Dockerfile and metadata.json.

        Returns:
            Number of tasks registered
        """
        if tasks_dir is None:
            # Default to tasks/ relative to project root
            from w8_rl.tasks.docker_builder import get_tasks_dir
            tasks_dir = str(get_tasks_dir())

        import os
        from pathlib import Path

        tasks_path = Path(tasks_dir)
        if not tasks_path.exists():
            logger.warning(f"Tasks directory not found: {tasks_dir}")
            return 0

        count = 0
        for task_dir in tasks_path.iterdir():
            if not task_dir.is_dir():
                continue

            dockerfile = task_dir / "Dockerfile"
            metadata = task_dir / "metadata.json"

            if dockerfile.exists():
                task_id = task_dir.name

                config = GeneratorConfig(
                    task_id=task_id,
                    cdp_url=cdp_url,
                    docker_network=docker_network,
                )

                # Load custom config from metadata if present
                if metadata.exists():
                    import json
                    with open(metadata) as f:
                        meta = json.load(f)

                    # Override defaults from metadata
                    if "max_turns" in meta:
                        config.max_turns = meta["max_turns"]
                    if "reward_weights" in meta:
                        config.reward_weights = meta["reward_weights"]

                self.register(config)
                count += 1

        logger.info(f"Auto-registered {count} tasks from {tasks_dir}")
        return count

    def create_actor(
        self,
        task_id: str,
        actor_name: Optional[str] = None,
    ) -> "ray.actor.ActorHandle":
        """
        Create a Ray actor for a specific task.

        The actor requires env_lock resource for concurrency control.
        """
        config = self.get_config(task_id)

        # Build resource requirements
        resources = {
            "env_lock": config.env_lock,
            **config.custom_resources,
        }

        # Create actor with resource requirements
        actor_cls = ray.remote(
            num_cpus=config.num_cpus,
            num_gpus=config.num_gpus,
            resources=resources,
        )(SWEBenchGeneratorActor)

        name = actor_name or f"generator_{task_id}"

        return actor_cls.options(name=name).remote(config)


# =============================================================================
# Ray Generator Actor
# =============================================================================

class SWEBenchGeneratorActor:
    """
    Ray actor wrapping SWEBenchGenerator.

    Each actor instance is configured for a specific task and requires
    env_lock resource for execution (enabling sequential/parallel toggle).

    Usage:
        # Create via registry
        registry = GeneratorRegistry()
        actor = registry.create_actor("django__django-10097")

        # Or manually
        @ray.remote(resources={"env_lock": 1})
        class MyGenerator(SWEBenchGeneratorActor):
            pass

        actor = MyGenerator.remote(config)
        result = ray.get(actor.generate.remote(sample, responses))
    """

    def __init__(self, config: GeneratorConfig):
        """Initialize the generator actor with task-specific config."""
        self.config = config
        self.task_id = config.task_id

        self._generator = SWEBenchGenerator(
            max_turns=config.max_turns,
            cdp_url=config.cdp_url,
            docker_network=config.docker_network,
            android_container_name=config.android_container_name,
            reward_weights=config.reward_weights,
            restart_emulator=True,  # Always restart per CLAUDE.md
            emulator_warmup_seconds=config.emulator_warmup_seconds,
        )

        logger.info(f"Initialized generator actor for task: {self.task_id}")

    def generate(
        self,
        sample: Dict[str, Any],
        model_responses: List[str],
    ) -> TrajectoryResult:
        """
        Generate trajectory for the configured task.

        This method is called by Ray and requires env_lock resource.
        """
        # Validate task matches (if sample specifies instance_id)
        sample_task = sample.get("instance_id", self.task_id)
        if sample_task != self.task_id:
            logger.warning(
                f"Sample task {sample_task} doesn't match actor task {self.task_id}"
            )

        # Ensure instance_id is set
        sample = {**sample, "instance_id": self.task_id}

        return self._generator.generate(sample, model_responses)

    def get_task_id(self) -> str:
        """Return the task ID this actor handles."""
        return self.task_id

    def get_config(self) -> Dict[str, Any]:
        """Return actor configuration as dict."""
        return {
            "task_id": self.config.task_id,
            "cdp_url": self.config.cdp_url,
            "docker_network": self.config.docker_network,
            "max_turns": self.config.max_turns,
            "env_lock": self.config.env_lock,
        }

    def close(self):
        """Cleanup generator resources."""
        if self._generator:
            self._generator.close()


# =============================================================================
# Convenience functions
# =============================================================================

def create_generator_pool(
    task_ids: List[str],
    cdp_url: str = "http://griddly-android-world:9224",
    docker_network: str = "griddly-ray-w8-rl",
) -> Dict[str, "ray.actor.ActorHandle"]:
    """
    Create a pool of generator actors, one per task.

    Args:
        task_ids: List of task IDs to create generators for
        cdp_url: CDP URL for browser connection
        docker_network: Docker network name

    Returns:
        Dict mapping task_id -> actor handle
    """
    registry = GeneratorRegistry()

    # Register all tasks
    for task_id in task_ids:
        config = GeneratorConfig(
            task_id=task_id,
            cdp_url=cdp_url,
            docker_network=docker_network,
        )
        registry.register(config)

    # Create actors
    actors = {}
    for task_id in task_ids:
        actors[task_id] = registry.create_actor(task_id)

    return actors


def init_ray_with_env_lock(
    num_env_locks: int = 1,
    address: Optional[str] = None,
    **ray_init_kwargs,
) -> None:
    """
    Initialize Ray with env_lock custom resource.

    Args:
        num_env_locks: Number of concurrent env rollouts allowed
                      1 = sequential, N = up to N parallel
        address: Ray cluster address (None for local)
        **ray_init_kwargs: Additional ray.init() arguments

    Example:
        # Sequential execution
        init_ray_with_env_lock(num_env_locks=1)

        # Allow 4 parallel rollouts
        init_ray_with_env_lock(num_env_locks=4)
    """
    resources = {"env_lock": num_env_locks}

    if address:
        ray.init(address=address, resources=resources, **ray_init_kwargs)
    else:
        ray.init(resources=resources, **ray_init_kwargs)

    logger.info(f"Initialized Ray with env_lock={num_env_locks}")


# =============================================================================
# Example usage
# =============================================================================

if __name__ == "__main__":
    """
    Example: Sequential execution with env_lock.

    Run with:
        python -m w8_rl.skyrl.generator.ray_generator
    """
    import ray

    logging.basicConfig(level=logging.INFO)

    # Initialize Ray with sequential mode (env_lock=1)
    init_ray_with_env_lock(num_env_locks=1)

    # Create registry and auto-register tasks
    registry = GeneratorRegistry()
    registry.auto_register_from_tasks_dir()

    print(f"Registered tasks: {registry.list_tasks()}")

    # Create actor for first task
    if registry.list_tasks():
        task_id = registry.list_tasks()[0]
        actor = registry.create_actor(task_id)

        config = ray.get(actor.get_config.remote())
        print(f"Actor config: {config}")

    ray.shutdown()
