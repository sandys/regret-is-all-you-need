"""
SHDS: Short-Horizon Diversified Scheduler.

Maximizes trajectories per hour while maintaining task diversity through
difficulty-based sampling:
- Easy tasks (success_rate >= 0.6): sampled 70% (default)
- Medium tasks (0.2 <= success_rate < 0.6): sampled 20%
- Hard tasks (success_rate < 0.2): sampled 10%

Key ideas from SPEC-ROLLOUT.md:
- Short horizons for easy tasks (quick reward signals)
- Longer horizons for hard tasks (more exploration needed, but sampled less)
- Dynamic difficulty buckets based on online success rate
- EMA smoothing prevents bucket oscillation
"""
import random
import time
from typing import Any, Dict, List, Optional

from swe_rl.rollout.schedulers.base import TaskStats, ema_update


class ShdsScheduler:
    """
    Short-Horizon Diversified Scheduler.

    Samples tasks from difficulty buckets with configurable mix:
    - easy (success_rate >= 0.6): Default 70% of samples
    - medium (0.2 <= success_rate < 0.6): Default 20% of samples
    - hard (success_rate < 0.2): Default 10% of samples

    New tasks start in "unknown" bucket (treated as medium for sampling).
    After first completion, bucket is assigned based on success_rate.
    """

    DEFAULT_MIX = {"easy": 0.7, "medium": 0.2, "hard": 0.1}

    def __init__(
        self,
        mix: Optional[Dict[str, float]] = None,
        seed: int = 0,
    ) -> None:
        """Initialize SHDS scheduler.

        Args:
            mix: Dict mapping bucket name to sampling probability.
                Must sum to ~1.0. Defaults to {"easy": 0.7, "medium": 0.2, "hard": 0.1}
            seed: Random seed for reproducible sampling
        """
        self.mix = mix or self.DEFAULT_MIX.copy()
        self._rand = random.Random(seed)
        self._task_ids: List[str] = []
        self._stats: Dict[str, TaskStats] = {}
        self._payloads: Dict[str, Dict[str, Any]] = {}

    def load_tasks(
        self, task_ids: List[str], payloads: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> None:
        """Load tasks into scheduler.

        Tasks are sampled with replacement, so all tasks remain available
        for future sampling (unlike FIFO which removes tasks from queue).

        Args:
            task_ids: Task identifiers to add
            payloads: Optional task-specific payloads
        """
        self._task_ids.extend(task_ids)
        if payloads:
            self._payloads.update(payloads)
        # Initialize stats for new tasks
        for tid in task_ids:
            self._stats.setdefault(tid, TaskStats())

    def next_task(self, env_id: int) -> Optional[str]:
        """Sample next task according to difficulty mix.

        Unknown tasks are treated as "medium" for sampling purposes.
        This ensures new tasks continue to be sampled even after other
        buckets fill up.

        Args:
            env_id: Environment ID (not used, but matches protocol)

        Returns:
            task_id sampled from difficulty buckets, or None if no tasks
        """
        if not self._task_ids:
            return None

        # Sample target difficulty bucket
        target_bucket = self._sample_bucket()

        # Find candidates in target bucket
        # Unknown tasks are included when sampling medium bucket
        if target_bucket == "medium":
            candidates = [
                t for t in self._task_ids
                if self._bucket_of(t) in ("medium", "unknown")
            ]
        else:
            candidates = [
                t for t in self._task_ids
                if self._bucket_of(t) == target_bucket
            ]

        # Fallback chain if bucket is empty
        if not candidates:
            # Try medium+unknown
            candidates = [
                t for t in self._task_ids
                if self._bucket_of(t) in ("medium", "unknown")
            ]
        if not candidates:
            # Fallback to any task
            candidates = self._task_ids

        # Sample uniformly from candidates
        return self._rand.choice(candidates)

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
            reason: Error description
        """
        stat = self._stats.setdefault(task_id, TaskStats())
        stat.attempts += 1
        stat.last_seen_s = time.monotonic()
        stat.difficulty_bucket = self._bucket_by_rate(stat.success_rate)

    def get_stats(self) -> Dict[str, float]:
        """Get scheduler statistics for monitoring.

        Returns:
            Dict with task counts per bucket
        """
        buckets = {"easy": 0, "medium": 0, "hard": 0, "unknown": 0}
        for stat in self._stats.values():
            bucket = stat.difficulty_bucket
            buckets[bucket] = buckets.get(bucket, 0) + 1

        # Compute average stats
        total_attempts = sum(s.attempts for s in self._stats.values())
        total_successes = sum(s.successes for s in self._stats.values())

        return {
            "candidate_set_size": len(self._task_ids),
            "easy_count": buckets["easy"],
            "medium_count": buckets["medium"],
            "hard_count": buckets["hard"],
            "unknown_count": buckets["unknown"],
            "total_attempts": total_attempts,
            "total_successes": total_successes,
            "overall_success_rate": total_successes / max(total_attempts, 1),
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

    def _bucket_by_rate(self, rate: float) -> str:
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

    def _bucket_of(self, task_id: str) -> str:
        """Get current bucket for a task.

        Args:
            task_id: The task identifier

        Returns:
            Difficulty bucket string
        """
        return self._stats.get(task_id, TaskStats()).difficulty_bucket

    def is_exhausted(self) -> bool:
        """SHDS never exhausts - it samples with replacement.

        Use max_episodes in EnvMaster to stop SHDS runs.

        Returns:
            Always False
        """
        return False

    def _sample_bucket(self) -> str:
        """Sample a difficulty bucket according to mix ratios.

        Returns:
            Bucket name ("easy", "medium", or "hard")
        """
        r = self._rand.random()
        cumulative = 0.0
        for bucket in ["easy", "medium", "hard"]:
            cumulative += self.mix.get(bucket, 0.0)
            if r < cumulative:
                return bucket
        return "hard"  # Fallback
