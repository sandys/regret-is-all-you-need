"""
Unit tests for flow control components.

Tests FairScheduler and BatchCollector per ROLLOUT.md v8 spec.
"""

import asyncio
import time

import pytest

from swe_rl.rollout.flow_control import (
    FlowMetrics,
    FairScheduler,
    BatchCollector,
)
from swe_rl.rollout.messages import ObsRef, ObsReady


def create_obs(env_id: int = 0, epoch: int = 0, step_id: int = 0) -> ObsReady:
    """Create test ObsReady."""
    obs_ref = ObsRef(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        screenshot_path="/tmp/test.webp",
        url="http://localhost",
    )
    return ObsReady(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        obs_ref=obs_ref,
    )


class TestFlowMetrics:
    """Tests for FlowMetrics."""

    def test_metrics_defaults(self):
        """FlowMetrics has correct defaults."""
        metrics = FlowMetrics()
        assert metrics.total_submitted == 0
        assert metrics.total_dropped == 0
        assert metrics.total_batches == 0

    def test_record_submit_success(self):
        """record_submit tracks successful submissions."""
        metrics = FlowMetrics()
        metrics.record_submit(dropped=False)
        metrics.record_submit(dropped=False)

        assert metrics.total_submitted == 2
        assert metrics.total_dropped == 0

    def test_record_submit_dropped(self):
        """record_submit tracks dropped submissions."""
        metrics = FlowMetrics()
        metrics.record_submit(dropped=True)

        assert metrics.total_submitted == 1
        assert metrics.total_dropped == 1

    def test_record_batch(self):
        """record_batch tracks batch sizes."""
        metrics = FlowMetrics()
        metrics.record_batch(4)
        metrics.record_batch(8)

        assert metrics.total_batches == 2
        assert metrics.batch_sizes == [4, 8]

    def test_get_avg_batch_size(self):
        """get_avg_batch_size returns average."""
        metrics = FlowMetrics()
        metrics.record_batch(2)
        metrics.record_batch(4)
        metrics.record_batch(6)

        assert metrics.get_avg_batch_size() == 4.0


class TestFairScheduler:
    """Tests for FairScheduler."""

    def test_scheduler_defaults(self):
        """FairScheduler has correct defaults."""
        scheduler = FairScheduler()
        assert scheduler.per_env_size == 2

    def test_register_env(self):
        """FairScheduler registers envs."""
        scheduler = FairScheduler()
        scheduler.register_env(0)
        scheduler.register_env(1)

        assert 0 in scheduler.env_queues
        assert 1 in scheduler.env_queues
        assert len(scheduler.env_queues) == 2

    def test_submit_to_registered_env(self):
        """FairScheduler accepts obs for registered env."""
        scheduler = FairScheduler()
        scheduler.register_env(0)

        result = scheduler.submit(create_obs(env_id=0))

        assert result is True
        assert scheduler.pending_count() == 1

    def test_submit_to_unregistered_env(self):
        """FairScheduler rejects obs for unregistered env."""
        scheduler = FairScheduler()

        result = scheduler.submit(create_obs(env_id=0))

        assert result is False
        assert scheduler.pending_count() == 0

    def test_per_env_queue_size(self):
        """FairScheduler enforces per-env queue size."""
        scheduler = FairScheduler(per_env_size=2)
        scheduler.register_env(0)

        # First two should succeed
        assert scheduler.submit(create_obs(env_id=0, step_id=0)) is True
        assert scheduler.submit(create_obs(env_id=0, step_id=1)) is True

        # Third should be dropped (queue full)
        assert scheduler.submit(create_obs(env_id=0, step_id=2)) is False

    def test_separate_queues_per_env(self):
        """FairScheduler has separate queue per env."""
        scheduler = FairScheduler(per_env_size=2)
        scheduler.register_env(0)
        scheduler.register_env(1)

        # Fill env 0's queue
        scheduler.submit(create_obs(env_id=0, step_id=0))
        scheduler.submit(create_obs(env_id=0, step_id=1))
        assert scheduler.submit(create_obs(env_id=0, step_id=2)) is False

        # Env 1's queue is still empty
        assert scheduler.submit(create_obs(env_id=1, step_id=0)) is True

    def test_get_batch_round_robin(self):
        """FairScheduler batches round-robin from envs."""
        scheduler = FairScheduler(per_env_size=3)

        # Register 4 envs, each with 2 observations
        for env_id in range(4):
            scheduler.register_env(env_id)
            scheduler.submit(create_obs(env_id=env_id, step_id=0))
            scheduler.submit(create_obs(env_id=env_id, step_id=1))

        # Get batch of 4 - should get 1 from each env
        batch = scheduler.get_batch(max_size=4)

        env_ids = [obs.env_id for obs in batch]
        assert len(set(env_ids)) == 4, "Should sample from all 4 envs"

    def test_get_batch_respects_max_size(self):
        """FairScheduler respects max batch size."""
        scheduler = FairScheduler(per_env_size=10)
        scheduler.register_env(0)

        # Add 10 observations
        for i in range(10):
            scheduler.submit(create_obs(env_id=0, step_id=i))

        # Request only 3
        batch = scheduler.get_batch(max_size=3)

        assert len(batch) == 3

    def test_get_batch_empty_when_no_obs(self):
        """FairScheduler returns empty batch when no observations."""
        scheduler = FairScheduler()
        scheduler.register_env(0)

        batch = scheduler.get_batch(max_size=8)

        assert batch == []

    def test_non_empty_tracking(self):
        """FairScheduler tracks non-empty envs (O(active))."""
        scheduler = FairScheduler(per_env_size=2)

        # Register 100 envs
        for i in range(100):
            scheduler.register_env(i)

        # Only populate 3 envs
        for i in [5, 42, 99]:
            scheduler.submit(create_obs(env_id=i, step_id=0))

        # Non-empty set should have only 3 envs
        assert len(scheduler.non_empty_envs) == 3
        assert scheduler.non_empty_envs == {5, 42, 99}

    def test_unregister_env(self):
        """FairScheduler unregisters envs."""
        scheduler = FairScheduler()
        scheduler.register_env(0)
        scheduler.submit(create_obs(env_id=0))

        scheduler.unregister_env(0)

        assert 0 not in scheduler.env_queues
        assert 0 not in scheduler.non_empty_envs

    def test_has_pending(self):
        """FairScheduler has_pending() works correctly."""
        scheduler = FairScheduler()
        scheduler.register_env(0)

        assert scheduler.has_pending() is False

        scheduler.submit(create_obs(env_id=0))
        assert scheduler.has_pending() is True

        scheduler.get_batch(max_size=1)
        assert scheduler.has_pending() is False

    def test_get_stats(self):
        """FairScheduler get_stats() returns correct data."""
        scheduler = FairScheduler(per_env_size=2)
        scheduler.register_env(0)
        scheduler.register_env(1)
        scheduler.submit(create_obs(env_id=0))

        stats = scheduler.get_stats()

        assert stats["registered_envs"] == 2
        assert stats["non_empty_envs"] == 1
        assert stats["pending_obs"] == 1
        assert stats["total_submitted"] == 1
        assert stats["total_dropped"] == 0


class TestBatchCollector:
    """Tests for BatchCollector."""

    @pytest.mark.asyncio
    async def test_collector_waits_for_first_obs(self):
        """BatchCollector waits for first observation."""
        scheduler = FairScheduler()
        scheduler.register_env(0)
        collector = BatchCollector(scheduler, max_batch_size=4, max_wait_ms=100)

        # Submit obs after short delay
        async def submit_later():
            await asyncio.sleep(0.05)
            scheduler.submit(create_obs(env_id=0))

        asyncio.create_task(submit_later())

        start = time.monotonic()
        batch = await collector.collect_batch(poll_interval_ms=10)
        elapsed = time.monotonic() - start

        assert len(batch) == 1
        assert elapsed >= 0.05

    @pytest.mark.asyncio
    async def test_collector_max_batch_size(self):
        """BatchCollector returns when max_batch_size reached."""
        scheduler = FairScheduler(per_env_size=10)
        scheduler.register_env(0)
        collector = BatchCollector(scheduler, max_batch_size=4, max_wait_ms=1000)

        # Submit 6 observations
        for i in range(6):
            scheduler.submit(create_obs(env_id=0, step_id=i))

        batch = await collector.collect_batch(poll_interval_ms=5)

        assert len(batch) == 4

    @pytest.mark.asyncio
    async def test_collector_max_wait_timeout(self):
        """BatchCollector returns on timeout (WebGym-style: don't wait on stragglers)."""
        scheduler = FairScheduler()
        scheduler.register_env(0)
        collector = BatchCollector(scheduler, max_batch_size=8, max_wait_ms=100)

        # Submit only 2 observations
        scheduler.submit(create_obs(env_id=0, step_id=0))
        scheduler.submit(create_obs(env_id=0, step_id=1))

        start = time.monotonic()
        batch = await collector.collect_batch(poll_interval_ms=10)
        elapsed_ms = (time.monotonic() - start) * 1000

        # Should return after ~100ms with 2 items (not wait for 8)
        assert len(batch) == 2
        assert elapsed_ms >= 90  # Allow some tolerance
        assert elapsed_ms < 500  # Should not wait much longer

    @pytest.mark.asyncio
    async def test_collector_returns_early_when_full(self):
        """BatchCollector returns immediately when batch is full."""
        scheduler = FairScheduler(per_env_size=10)
        scheduler.register_env(0)
        collector = BatchCollector(scheduler, max_batch_size=4, max_wait_ms=5000)

        # Submit exactly max_batch_size observations
        for i in range(4):
            scheduler.submit(create_obs(env_id=0, step_id=i))

        start = time.monotonic()
        batch = await collector.collect_batch(poll_interval_ms=5)
        elapsed_ms = (time.monotonic() - start) * 1000

        assert len(batch) == 4
        assert elapsed_ms < 100  # Should return quickly, not wait for timeout
