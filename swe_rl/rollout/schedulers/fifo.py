"""
FIFO task scheduler - wraps current EnvMaster behavior.

Tasks are dispatched in the order they were loaded, with no repetition
or difficulty-based sampling. This is the default scheduler.
"""
import time
from collections import deque
from typing import Any, Dict, List, Optional

from swe_rl.rollout.schedulers.base import TaskStats, ema_update


class FifoScheduler:
    """Simple FIFO task scheduler.

    Tasks are dispatched in load order. Each task is dispatched exactly once
    unless explicitly reloaded. This matches the original EnvMaster behavior.
    """

    def __init__(self) -> None:
        self._queue: deque[str] = deque()
        self._stats: Dict[str, TaskStats] = {}
        self._payloads: Dict[str, Dict[str, Any]] = {}

    def load_tasks(
        self, task_ids: List[str], payloads: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> None:
        """Load tasks into FIFO queue.

        Args:
            task_ids: Tasks to add to the queue (appended in order)
            payloads: Optional task-specific payloads
        """
        self._queue.extend(task_ids)
        if payloads:
            self._payloads.update(payloads)
        # Initialize stats for new tasks
        for tid in task_ids:
            self._stats.setdefault(tid, TaskStats())

    def next_task(self, env_id: int) -> Optional[str]:
        """Get next task from FIFO queue.

        Args:
            env_id: Ignored for FIFO (no affinity)

        Returns:
            task_id if queue is non-empty, None otherwise
        """
        if not self._queue:
            return None
        return self._queue.popleft()

    def on_task_complete(
        self, task_id: str, outcome: str, steps: int, duration_s: float
    ) -> None:
        """Update task statistics on completion.

        Args:
            task_id: The completed task
            outcome: Result string (e.g., "completed", "success", "timeout")
            steps: Number of steps taken
            duration_s: Episode duration in seconds
        """
        stat = self._stats.setdefault(task_id, TaskStats())
        stat.attempts += 1
        if outcome in ("completed", "success", "finished"):
            stat.successes += 1
        stat.mean_steps = ema_update(stat.mean_steps, float(steps))
        stat.mean_duration_s = ema_update(stat.mean_duration_s, duration_s)
        stat.last_seen_s = time.monotonic()
        # Update difficulty bucket based on success rate
        stat.difficulty_bucket = self._bucket_by_rate(stat.success_rate)

    def on_task_error(self, task_id: str, reason: str) -> None:
        """Update task statistics on error.

        Args:
            task_id: The task that errored
            reason: Error description (logged but not stored)
        """
        stat = self._stats.setdefault(task_id, TaskStats())
        stat.attempts += 1
        stat.last_seen_s = time.monotonic()
        stat.difficulty_bucket = self._bucket_by_rate(stat.success_rate)

    def get_stats(self) -> Dict[str, float]:
        """Get scheduler statistics.

        Returns:
            Dict with queue_size and bucket counts
        """
        buckets = {"easy": 0, "medium": 0, "hard": 0, "unknown": 0}
        for stat in self._stats.values():
            bucket = stat.difficulty_bucket
            buckets[bucket] = buckets.get(bucket, 0) + 1

        return {
            "queue_size": len(self._queue),
            "total_tasks": len(self._stats),
            "easy_count": buckets["easy"],
            "medium_count": buckets["medium"],
            "hard_count": buckets["hard"],
            "unknown_count": buckets["unknown"],
        }

    @property
    def task_stats(self) -> Dict[str, TaskStats]:
        """Access per-task statistics."""
        return self._stats

    def get_payload(self, task_id: str) -> Dict[str, Any]:
        """Get payload for a specific task.

        Args:
            task_id: The task identifier

        Returns:
            Task payload dict, or empty dict if not found
        """
        return self._payloads.get(task_id, {})

    def is_exhausted(self) -> bool:
        """Check if FIFO queue is empty.

        Returns:
            True if no more tasks in queue
        """
        return len(self._queue) == 0

    @staticmethod
    def _bucket_by_rate(rate: float) -> str:
        """Assign difficulty bucket based on success rate.

        Args:
            rate: Success rate (0.0 to 1.0)

        Returns:
            Difficulty bucket string
        """
        if rate >= 0.6:
            return "easy"
        if rate >= 0.2:
            return "medium"
        return "hard"
