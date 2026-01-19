"""
Unit tests for InferenceRouter.

Tests batch collection, timeout handling, and action dispatch.
"""

import asyncio
import time
from unittest.mock import AsyncMock, Mock

import pytest

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.flow_control import FairScheduler
from w8_rl.rollout.inference_router import (
    RouterState,
    RouterMetrics,
    InferenceRouterBase,
)
from w8_rl.rollout.messages import ActionReady, ActionSpec, ActionType, ObsRef, ObsReady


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


class MockBackend:
    """Mock PolicyBackend for testing."""

    def __init__(self, delay_s: float = 0.0, actions: dict = None):
        self.delay_s = delay_s
        self.actions = actions or {}
        self.call_count = 0
        self.last_batch_size = 0

    async def infer(self, observations):
        self.call_count += 1
        self.last_batch_size = len(observations)

        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)

        results = []
        for obs in observations:
            action = self.actions.get(
                obs.env_id,
                ActionSpec(type=ActionType.NOOP),
            )
            results.append(
                ActionReady(
                    env_id=obs.env_id,
                    episode_epoch=obs.episode_epoch,
                    step_id=obs.step_id,
                    action=action,
                )
            )
        return results

    def get_metrics(self):
        return Mock()


class TestRouterMetrics:
    """Tests for RouterMetrics."""

    def test_metrics_defaults(self):
        """RouterMetrics has correct defaults."""
        metrics = RouterMetrics()
        assert metrics.total_batches == 0
        assert metrics.total_observations == 0
        assert metrics.backend_timeouts == 0

    def test_record_batch(self):
        """record_batch tracks batch processing."""
        metrics = RouterMetrics()
        metrics.record_batch(batch_size=4, latency_ms=100)
        metrics.record_batch(batch_size=8, latency_ms=200)

        assert metrics.total_batches == 2
        assert metrics.total_observations == 12
        assert metrics.batch_latency_ms == [100, 200]

    def test_record_action_dispatch(self):
        """record_action_dispatch tracks time_to_action."""
        metrics = RouterMetrics()
        metrics.record_action_dispatch(time_to_action_ms=50)
        metrics.record_action_dispatch(time_to_action_ms=100)

        assert metrics.total_actions_dispatched == 2
        assert metrics.time_to_action_ms == [50, 100]

    def test_get_p50_time_to_action(self):
        """get_p50_time_to_action returns median."""
        metrics = RouterMetrics()
        for t in [10, 20, 30, 40, 50]:
            metrics.record_action_dispatch(t)

        assert metrics.get_p50_time_to_action() == 30

    def test_get_p95_time_to_action(self):
        """get_p95_time_to_action returns 95th percentile."""
        metrics = RouterMetrics()
        for i in range(100):
            metrics.record_action_dispatch(i)

        p95 = metrics.get_p95_time_to_action()
        assert 94 <= p95 <= 95


class TestInferenceRouter:
    """Tests for InferenceRouter."""

    def test_router_initial_state(self):
        """InferenceRouter starts in IDLE state."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        assert router.state == RouterState.IDLE

    def test_router_register_env(self):
        """InferenceRouter registers envs."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        dispatcher = Mock()
        router.register_env(0, dispatcher)

        assert 0 in router._env_dispatchers
        assert 0 in router.scheduler.env_queues

    def test_router_submit_obs_fire_and_forget(self):
        """submit_obs() is fire-and-forget (returns None)."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        router.register_env(0, Mock())
        result = router.submit_obs(create_obs(env_id=0))

        # Fire-and-forget: returns None (not bool)
        assert result is None

    def test_router_submit_obs_queues(self):
        """submit_obs() queues observation."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        router.register_env(0, Mock())
        router.submit_obs(create_obs(env_id=0))

        assert router.scheduler.pending_count() == 1

    @pytest.mark.asyncio
    async def test_router_max_wait_timeout(self):
        """Router batches by time (max_wait_ms), not waiting for full batch."""
        config = RolloutConfig(max_batch_size=8, max_wait_ms=100)
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        dispatched = []

        def dispatcher(action):
            dispatched.append(action)

        router.register_env(0, dispatcher)
        router.register_env(1, dispatcher)

        # Start router
        router.start()

        # Submit only 2 obs (less than max_batch_size=8)
        router.submit_obs(create_obs(env_id=0))
        router.submit_obs(create_obs(env_id=1))

        # Wait for batch to process
        await asyncio.sleep(0.3)
        router.stop()

        # Should have processed without waiting for full batch
        assert backend.call_count >= 1
        assert backend.last_batch_size == 2
        assert len(dispatched) == 2

    @pytest.mark.asyncio
    async def test_router_timeout_returns_noop(self):
        """Router returns NOOP on backend timeout."""
        config = RolloutConfig(backend_timeout_s=0.1, max_wait_ms=50)
        backend = MockBackend(delay_s=1.0)  # Slower than timeout
        router = InferenceRouterBase(backend, config)

        dispatched = []

        def dispatcher(action):
            dispatched.append(action)

        router.register_env(0, dispatcher)
        router.start()

        router.submit_obs(create_obs(env_id=0))

        # Wait for timeout and NOOP dispatch
        await asyncio.sleep(0.5)
        router.stop()

        # Should have received NOOP action
        assert len(dispatched) >= 1
        assert dispatched[0].action.type == ActionType.NOOP

    @pytest.mark.asyncio
    async def test_router_dispatches_to_correct_env(self):
        """Router dispatches actions to correct env dispatchers."""
        config = RolloutConfig(max_wait_ms=50)
        backend = MockBackend(
            actions={
                0: ActionSpec(type=ActionType.CLICK, x=100, y=200),
                1: ActionSpec(type=ActionType.TYPE, text="hello"),
                2: ActionSpec(type=ActionType.SCROLL, direction="down", amount=100),
            }
        )
        router = InferenceRouterBase(backend, config)

        env_actions = {0: [], 1: [], 2: []}

        for env_id in range(3):

            def make_dispatcher(eid):
                def dispatcher(action):
                    env_actions[eid].append(action)

                return dispatcher

            router.register_env(env_id, make_dispatcher(env_id))
            router.submit_obs(create_obs(env_id=env_id, step_id=0))

        router.start()
        await asyncio.sleep(0.3)
        router.stop()

        # Each env should receive its own action
        assert len(env_actions[0]) >= 1
        assert env_actions[0][0].env_id == 0
        assert env_actions[0][0].action.type == ActionType.CLICK

        assert len(env_actions[1]) >= 1
        assert env_actions[1][0].env_id == 1
        assert env_actions[1][0].action.type == ActionType.TYPE

        assert len(env_actions[2]) >= 1
        assert env_actions[2][0].env_id == 2
        assert env_actions[2][0].action.type == ActionType.SCROLL

    @pytest.mark.asyncio
    async def test_router_preserves_epoch_step_id(self):
        """Router preserves epoch and step_id in dispatched actions."""
        config = RolloutConfig(max_wait_ms=50)
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        dispatched = []
        router.register_env(0, lambda a: dispatched.append(a))

        router.submit_obs(create_obs(env_id=0, epoch=5, step_id=10))

        router.start()
        await asyncio.sleep(0.2)
        router.stop()

        assert len(dispatched) >= 1
        assert dispatched[0].env_id == 0
        assert dispatched[0].episode_epoch == 5
        assert dispatched[0].step_id == 10

    @pytest.mark.asyncio
    async def test_router_metrics_recorded(self):
        """Router records metrics correctly."""
        config = RolloutConfig(max_wait_ms=50)
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        router.register_env(0, Mock())
        router.submit_obs(create_obs(env_id=0))

        router.start()
        await asyncio.sleep(0.2)
        router.stop()

        stats = router.get_stats()
        assert stats["total_batches"] >= 1
        assert stats["total_observations"] >= 1
        assert stats["total_actions_dispatched"] >= 1

    @pytest.mark.asyncio
    async def test_router_timeout_metrics(self):
        """Router records timeout metrics."""
        config = RolloutConfig(backend_timeout_s=0.05, max_wait_ms=30)
        backend = MockBackend(delay_s=1.0)  # Will timeout
        router = InferenceRouterBase(backend, config)

        router.register_env(0, Mock())
        router.submit_obs(create_obs(env_id=0))

        router.start()
        await asyncio.sleep(0.3)
        router.stop()

        stats = router.get_stats()
        assert stats["backend_timeouts"] >= 1
        assert stats["noop_fallbacks"] >= 1

    def test_router_get_state(self):
        """Router get_state() returns current state."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        assert router.get_state() == RouterState.IDLE

    @pytest.mark.asyncio
    async def test_router_stop(self):
        """Router stops cleanly."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        router.start()
        router.stop()

        assert router.state == RouterState.STOPPED

    def test_router_get_stats(self):
        """Router get_stats() returns all stats."""
        config = RolloutConfig()
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)
        router.register_env(0, Mock())

        stats = router.get_stats()

        assert "state" in stats
        assert "registered_envs" in stats
        assert "pending_obs" in stats
        assert "total_batches" in stats
        assert "time_to_action_p50_ms" in stats
        assert "scheduler_stats" in stats


class TestRouterIntegration:
    """Integration tests for InferenceRouter."""

    @pytest.mark.asyncio
    async def test_router_continuous_processing(self):
        """Router processes multiple batches continuously."""
        config = RolloutConfig(max_batch_size=2, max_wait_ms=50)
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        dispatched = []
        router.register_env(0, lambda a: dispatched.append(a))

        router.start()

        # Submit observations in batches
        for i in range(6):
            router.submit_obs(create_obs(env_id=0, step_id=i))
            await asyncio.sleep(0.02)

        await asyncio.sleep(0.3)
        router.stop()

        # Should have processed all 6 observations
        assert len(dispatched) == 6
        assert backend.call_count >= 3  # At least 3 batches of 2

    @pytest.mark.asyncio
    async def test_router_multi_env_fair_scheduling(self):
        """Router fairly schedules across multiple envs."""
        config = RolloutConfig(max_batch_size=4, max_wait_ms=100)
        backend = MockBackend()
        router = InferenceRouterBase(backend, config)

        env_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        for env_id in range(4):

            def make_counter(eid):
                def counter(action):
                    env_counts[eid] += 1

                return counter

            router.register_env(env_id, make_counter(env_id))

        router.start()

        # Submit 2 observations per env
        for env_id in range(4):
            router.submit_obs(create_obs(env_id=env_id, step_id=0))
            router.submit_obs(create_obs(env_id=env_id, step_id=1))

        await asyncio.sleep(0.5)
        router.stop()

        # Each env should have received actions
        for env_id in range(4):
            assert env_counts[env_id] == 2, f"Env {env_id} received {env_counts[env_id]} actions"
