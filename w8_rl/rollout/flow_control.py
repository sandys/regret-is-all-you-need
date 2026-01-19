"""
Flow control for the rollout system.

Implements FairScheduler for per-env queues with round-robin batch assembly.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from w8_rl.rollout.messages import ObsReady

logger = logging.getLogger(__name__)


@dataclass
class FlowMetrics:
    """Metrics for flow control operations."""

    total_submitted: int = 0
    total_dropped: int = 0
    total_batches: int = 0
    batch_sizes: List[int] = field(default_factory=list)

    def record_submit(self, dropped: bool) -> None:
        """Record submission."""
        self.total_submitted += 1
        if dropped:
            self.total_dropped += 1

    def record_batch(self, size: int) -> None:
        """Record batch creation."""
        self.total_batches += 1
        self.batch_sizes.append(size)
        # Keep only last 1000
        if len(self.batch_sizes) > 1000:
            self.batch_sizes = self.batch_sizes[-1000:]

    def get_avg_batch_size(self) -> float:
        """Get average batch size."""
        if not self.batch_sizes:
            return 0.0
        return sum(self.batch_sizes) / len(self.batch_sizes)


class FairScheduler:
    """
    Per-env queues with round-robin batch assembly.

    Features:
    - O(active) iteration: only iterates non-empty queues
    - Per-env queue size limit for backpressure
    - Round-robin batch assembly across envs
    - Fire-and-forget submit (returns bool but caller can ignore)

    Example usage:
        scheduler = FairScheduler(per_env_size=2)
        scheduler.register_env(0)
        scheduler.register_env(1)

        # Submit observations (fire-and-forget)
        scheduler.submit(obs1)
        scheduler.submit(obs2)

        # Get batch for inference
        batch = scheduler.get_batch(max_size=8)
    """

    def __init__(self, per_env_size: int = 2):
        """
        Initialize FairScheduler.

        Args:
            per_env_size: Max queue size per env (backpressure control)
        """
        self.per_env_size = per_env_size

        # Per-env observation queues
        self.env_queues: Dict[int, asyncio.Queue] = {}

        # O(active) tracking: only track non-empty envs
        self.non_empty_envs: Set[int] = set()

        # Round-robin state: track where we left off
        self._rr_order: List[int] = []
        self._rr_index: int = 0

        # Metrics
        self.metrics = FlowMetrics()

    def register_env(self, env_id: int) -> None:
        """
        Register an environment.

        Args:
            env_id: Environment ID to register
        """
        if env_id not in self.env_queues:
            self.env_queues[env_id] = asyncio.Queue(maxsize=self.per_env_size)
            self._rr_order.append(env_id)
            logger.debug(f"Registered env {env_id}")

    def unregister_env(self, env_id: int) -> None:
        """
        Unregister an environment.

        Args:
            env_id: Environment ID to unregister
        """
        if env_id in self.env_queues:
            del self.env_queues[env_id]
            self.non_empty_envs.discard(env_id)
            if env_id in self._rr_order:
                self._rr_order.remove(env_id)
            logger.debug(f"Unregistered env {env_id}")

    def submit(self, obs: ObsReady) -> bool:
        """
        Submit observation to queue. Fire-and-forget.

        Returns False if dropped (queue full or env not registered).
        Caller typically ignores return value (fire-and-forget pattern).

        Args:
            obs: ObsReady to submit

        Returns:
            True if queued, False if dropped
        """
        queue = self.env_queues.get(obs.env_id)

        if queue is None:
            logger.warning(f"Dropping obs for unregistered env {obs.env_id}")
            self.metrics.record_submit(dropped=True)
            return False

        if queue.full():
            logger.debug(f"Dropping obs for env {obs.env_id}: queue full")
            self.metrics.record_submit(dropped=True)
            return False

        try:
            queue.put_nowait(obs)
            self.non_empty_envs.add(obs.env_id)
            self.metrics.record_submit(dropped=False)
            return True
        except asyncio.QueueFull:
            self.metrics.record_submit(dropped=True)
            return False

    def get_batch(self, max_size: int) -> List[ObsReady]:
        """
        Get batch from queues using round-robin.

        Only iterates non-empty queues (O(active), not O(N)).

        Args:
            max_size: Maximum batch size

        Returns:
            List of ObsReady (may be empty if all queues empty)
        """
        batch: List[ObsReady] = []

        if not self.non_empty_envs or max_size <= 0:
            return batch

        if not self._rr_order:
            return batch

        start_index = self._rr_index % len(self._rr_order)

        while len(batch) < max_size and self.non_empty_envs:
            collected_this_round = 0

            for offset in range(len(self._rr_order)):
                if len(batch) >= max_size:
                    break

                idx = (start_index + offset) % len(self._rr_order)
                env_id = self._rr_order[idx]
                if env_id not in self.non_empty_envs:
                    continue

                queue = self.env_queues.get(env_id)
                if queue is None or queue.empty():
                    self.non_empty_envs.discard(env_id)
                    continue

                try:
                    obs = queue.get_nowait()
                except asyncio.QueueEmpty:
                    self.non_empty_envs.discard(env_id)
                    continue

                batch.append(obs)
                collected_this_round += 1
                if queue.empty():
                    self.non_empty_envs.discard(env_id)

            if collected_this_round == 0:
                break

            start_index = (start_index + 1) % len(self._rr_order)

        self._rr_index = start_index

        if batch:
            self.metrics.record_batch(len(batch))

        return batch

    def has_pending(self) -> bool:
        """Check if any observations are pending."""
        return len(self.non_empty_envs) > 0

    def pending_count(self) -> int:
        """Get total pending observation count."""
        return sum(
            q.qsize() for q in self.env_queues.values()
        )

    def get_stats(self) -> dict:
        """Get scheduler statistics."""
        return {
            "registered_envs": len(self.env_queues),
            "non_empty_envs": len(self.non_empty_envs),
            "pending_obs": self.pending_count(),
            "total_submitted": self.metrics.total_submitted,
            "total_dropped": self.metrics.total_dropped,
            "drop_rate": (
                self.metrics.total_dropped / self.metrics.total_submitted
                if self.metrics.total_submitted > 0
                else 0.0
            ),
            "total_batches": self.metrics.total_batches,
            "avg_batch_size": self.metrics.get_avg_batch_size(),
        }


class BatchCollector:
    """
    Collects observations into batches with WebGym-style timing.

    Batches fire when EITHER:
    - max_batch_size is reached
    - max_wait_ms has elapsed since first observation

    This prevents slow envs from blocking fast ones.
    """

    def __init__(
        self,
        scheduler: FairScheduler,
        max_batch_size: int = 8,
        max_wait_ms: int = 200,
    ):
        """
        Initialize BatchCollector.

        Args:
            scheduler: FairScheduler to collect from
            max_batch_size: Max observations per batch
            max_wait_ms: Max wait time after first obs (milliseconds)
        """
        self.scheduler = scheduler
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms

        # Batch assembly state
        self._batch_start_time: Optional[float] = None

    async def collect_batch(self, poll_interval_ms: int = 10) -> List[ObsReady]:
        """
        Collect batch with timeout.

        Waits for observations, returns when either:
        - Batch reaches max_batch_size
        - max_wait_ms elapsed since first observation

        Args:
            poll_interval_ms: Polling interval in milliseconds

        Returns:
            Batch of observations (may be smaller than max_batch_size)
        """
        batch: List[ObsReady] = []
        poll_interval_s = poll_interval_ms / 1000.0

        # Wait for first observation
        while not self.scheduler.has_pending():
            await asyncio.sleep(poll_interval_s)

        # Start timing from first observation
        self._batch_start_time = time.monotonic()

        # Collect until full or timeout
        while len(batch) < self.max_batch_size:
            # Get more observations
            more = self.scheduler.get_batch(self.max_batch_size - len(batch))
            batch.extend(more)

            if len(batch) >= self.max_batch_size:
                break

            # Check timeout
            elapsed_ms = (time.monotonic() - self._batch_start_time) * 1000
            if elapsed_ms >= self.max_wait_ms:
                break

            # Wait a bit for more
            await asyncio.sleep(poll_interval_s)

        self._batch_start_time = None
        return batch

    def get_elapsed_ms(self) -> Optional[float]:
        """Get elapsed time since batch start (for monitoring)."""
        if self._batch_start_time is None:
            return None
        return (time.monotonic() - self._batch_start_time) * 1000
