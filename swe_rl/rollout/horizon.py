"""
Horizon policies for episode length control.

Defines how many steps (max_steps) each task is allowed before termination.
Different policies can assign horizons based on:
- Fixed value for all tasks
- Per-task difficulty bucket
- Historical performance data
"""
from typing import Dict, Protocol

from swe_rl.rollout.schedulers.base import TaskStats


class HorizonPolicy(Protocol):
    """Protocol for horizon (max_steps) policies.

    Implementations determine the maximum number of steps for each task.
    """

    def get_max_steps(self, task_id: str, task_stats: Dict[str, TaskStats]) -> int:
        """Get max_steps for a task.

        Args:
            task_id: The task identifier
            task_stats: Dict of all task statistics (for adaptive policies)

        Returns:
            Maximum number of steps allowed for this task
        """
        ...


class FixedHorizonPolicy:
    """Constant max_steps for all tasks.

    Simple policy that returns the same horizon regardless of task.
    Useful for debugging or when all tasks have similar complexity.
    """

    def __init__(self, max_steps: int = 16) -> None:
        """Initialize with fixed horizon.

        Args:
            max_steps: The constant max_steps to return (default: 16)
        """
        self.max_steps = max_steps

    def get_max_steps(self, task_id: str, task_stats: Dict[str, TaskStats]) -> int:
        """Return fixed max_steps for any task.

        Args:
            task_id: Ignored
            task_stats: Ignored

        Returns:
            The configured max_steps value
        """
        return self.max_steps


class BucketedHorizonPolicy:
    """Different max_steps per difficulty bucket.

    Assigns horizons based on task difficulty:
    - Easy tasks: Shorter horizon (quick reward signals)
    - Hard tasks: Longer horizon (more exploration needed)
    """

    DEFAULT_HORIZONS = {
        "easy": 8,
        "medium": 16,
        "hard": 32,
        "unknown": 16,
    }

    def __init__(self, bucket_horizons: Dict[str, int] = None) -> None:
        """Initialize with per-bucket horizons.

        Args:
            bucket_horizons: Dict mapping bucket name to max_steps.
                Defaults to {"easy": 8, "medium": 16, "hard": 32, "unknown": 16}
        """
        self.bucket_horizons = bucket_horizons or self.DEFAULT_HORIZONS.copy()

    def get_max_steps(self, task_id: str, task_stats: Dict[str, TaskStats]) -> int:
        """Get max_steps based on task's difficulty bucket.

        Args:
            task_id: The task identifier
            task_stats: Dict of all task statistics

        Returns:
            max_steps for the task's difficulty bucket
        """
        stats = task_stats.get(task_id, TaskStats())
        bucket = stats.difficulty_bucket
        return self.bucket_horizons.get(bucket, self.bucket_horizons.get("unknown", 16))
