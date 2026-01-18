"""
Base abstractions for task scheduling in SPEC-ROLLOUT.

Defines:
- TaskStats: Per-task statistics for scheduling decisions
- TaskScheduler: Protocol for pluggable scheduling strategies
- ema_update: Exponential moving average helper
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class TaskStats:
    """Per-task statistics for scheduling decisions.

    Attributes:
        attempts: Total number of attempts on this task
        successes: Number of successful completions
        mean_steps: EMA of steps taken per episode
        mean_duration_s: EMA of episode duration in seconds
        last_seen_s: Monotonic timestamp of last attempt
        difficulty_bucket: Current difficulty classification (easy|medium|hard|unknown)
    """

    attempts: int = 0
    successes: int = 0
    mean_steps: float = 0.0
    mean_duration_s: float = 0.0
    last_seen_s: float = 0.0
    difficulty_bucket: str = "unknown"

    @property
    def success_rate(self) -> float:
        """Compute success rate from attempts and successes."""
        if self.attempts == 0:
            return 0.0
        return self.successes / self.attempts


class TaskScheduler(Protocol):
    """Protocol for task scheduling strategies.

    Implementations must provide methods for:
    - Loading tasks into the scheduler
    - Getting the next task to dispatch
    - Handling task completion/error feedback
    - Reporting scheduler statistics
    """

    def load_tasks(
        self, task_ids: List[str], payloads: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> None:
        """Load tasks into the scheduler.

        Args:
            task_ids: List of task identifiers to schedule
            payloads: Optional dict mapping task_id to task-specific payload
        """
        ...

    def next_task(self, env_id: int) -> Optional[str]:
        """Get the next task to dispatch.

        Args:
            env_id: The environment requesting a task (may be used for affinity)

        Returns:
            task_id if a task is available, None otherwise
        """
        ...

    def on_task_complete(
        self, task_id: str, outcome: str, steps: int, duration_s: float
    ) -> None:
        """Called when a task completes (success or failure).

        Args:
            task_id: The completed task
            outcome: Result string (e.g., "completed", "timeout", "error")
            steps: Number of steps taken in the episode
            duration_s: Episode duration in seconds
        """
        ...

    def on_task_error(self, task_id: str, reason: str) -> None:
        """Called when a task errors (infrastructure failure).

        Args:
            task_id: The task that errored
            reason: Error description
        """
        ...

    def get_stats(self) -> Dict[str, float]:
        """Get scheduler statistics for monitoring.

        Returns:
            Dict of metric name to value
        """
        ...

    @property
    def task_stats(self) -> Dict[str, TaskStats]:
        """Access per-task statistics.

        Returns:
            Dict mapping task_id to TaskStats
        """
        ...

    def is_exhausted(self) -> bool:
        """Check if scheduler has no more tasks to give.

        For FIFO: True when queue is empty
        For SHDS: Always False (samples with replacement forever)

        Returns:
            True if scheduler cannot produce more tasks
        """
        ...


def ema_update(prev: float, new: float, alpha: float = 0.2) -> float:
    """Exponential moving average update.

    Args:
        prev: Previous EMA value
        new: New observation
        alpha: Smoothing factor (0 < alpha <= 1). Higher = more weight to new value.

    Returns:
        Updated EMA value
    """
    if prev == 0.0:
        return new
    return (1 - alpha) * prev + alpha * new
