"""Unit tests for EnvMaster task allocation."""

import time
from unittest.mock import Mock

import pytest

from swe_rl.rollout.env_master import (
    MasterState,
    NodeHealth,
    MasterMetrics,
    EnvMaster as EnvMasterActor,  # Ray actor wrapper
)
from swe_rl.rollout.config import RolloutConfig
from swe_rl.rollout.messages import EnvError, StartEpisode

# Get the underlying class without Ray decorator for unit testing
EnvMaster = EnvMasterActor.__ray_actor_class__


def make_master(tasks=None, grpo_k=1, scheduler_type="fifo", max_episodes=None):
    """Helper to create EnvMaster with tasks."""
    config = RolloutConfig(
        grpo_k=grpo_k,
        scheduler_type=scheduler_type,
        max_episodes=max_episodes,
    )
    master = EnvMaster(config)
    if tasks:
        master.load_tasks(tasks)
    return master


class TestMasterState:
    """Tests for MasterState enum."""

    def test_all_states_exist(self):
        """All 3 states from v8 spec exist."""
        states = [s.value for s in MasterState]
        assert "RUNNING" in states
        assert "DRAINING" in states
        assert "STOPPED" in states
        assert len(states) == 3


class TestNodeHealth:
    """Tests for NodeHealth tracking."""

    def test_initial_state(self):
        """NodeHealth starts with zero errors."""
        health = NodeHealth()
        assert health.error_count == 0
        assert health.is_flapping is False

    def test_record_error_increments_count(self):
        """record_error increments error count."""
        health = NodeHealth()
        health.record_error("cdp_disconnect")
        assert health.error_count == 1

        health.record_error("timeout")
        assert health.error_count == 2

    def test_flap_threshold(self):
        """is_flapping returns True after threshold."""
        health = NodeHealth(flap_threshold=3)
        assert not health.is_flapping

        for i in range(3):
            health.record_error("error")

        assert health.is_flapping

    def test_error_window_reset(self):
        """Errors reset after window expires."""
        health = NodeHealth(error_window_s=0.1, flap_threshold=5)

        # Record some errors
        health.record_error("error1")
        health.record_error("error2")
        assert health.error_count == 2

        # Wait for window to expire
        time.sleep(0.15)

        # New error should reset count
        health.record_error("error3")
        assert health.error_count == 1


class TestMasterMetrics:
    """Tests for MasterMetrics."""

    def test_defaults(self):
        """MasterMetrics has correct defaults."""
        metrics = MasterMetrics()
        assert metrics.tasks_dispatched == 0
        assert metrics.tasks_completed == 0
        assert metrics.tasks_failed == 0
        assert metrics.nodes_quarantined == 0


class TestEnvMasterInitialization:
    """Tests for EnvMaster initialization."""

    def test_initial_state(self):
        """EnvMaster starts in RUNNING state."""
        master = make_master(tasks=["task1", "task2"])
        assert master.state == MasterState.RUNNING

    def test_initial_worker_sets(self):
        """EnvMaster starts with empty worker sets."""
        master = make_master(tasks=[])
        assert len(master.idle_workers) == 0
        assert len(master.busy_workers) == 0

    def test_grpo_k_config(self):
        """EnvMaster respects grpo_k config."""
        master = make_master(tasks=[], grpo_k=8)
        assert master.grpo_k == 8


class TestEnvRegistration:
    """Tests for environment registration."""

    def test_register_env(self):
        """register_env adds env to idle workers."""
        master = make_master(tasks=[])
        dispatcher = Mock()

        master.register_env(0, dispatcher, "node-A")

        assert 0 in master.idle_workers
        assert 0 in master._env_dispatchers
        assert master.env_to_node[0] == "node-A"

    def test_unregister_env(self):
        """unregister_env removes env from tracking."""
        master = make_master(tasks=[])
        dispatcher = Mock()

        master.register_env(0, dispatcher, "node-A")
        master.unregister_env(0)

        assert 0 not in master.idle_workers
        assert 0 not in master._env_dispatchers
        assert 0 not in master.env_to_node


class TestWorkerReady:
    """Tests for worker_ready - immediate task dispatch."""

    def test_immediate_dispatch(self):
        """worker_ready dispatches task immediately (no barrier)."""
        master = make_master(tasks=["task1", "task2"])
        dispatcher = Mock()
        master.register_env(0, dispatcher, "node-A")

        # Drain initial idle state
        master.idle_workers.discard(0)

        # Simulate worker becoming ready
        start = time.perf_counter()
        master.worker_ready(0)
        elapsed = time.perf_counter() - start

        # Should be very fast (no waiting)
        assert elapsed < 0.01, f"Dispatch took {elapsed*1000:.1f}ms, expected <10ms"

        # Should have dispatched
        assert dispatcher.called

    def test_worker_ready_moves_to_idle_then_busy(self):
        """worker_ready moves worker to idle, then busy on dispatch."""
        master = make_master(tasks=["task1"])
        dispatcher = Mock()
        master.register_env(0, dispatcher, "node-A")

        # Worker starts idle, gets task on ready
        master.worker_ready(0)

        # Should be busy now (got task)
        assert 0 in master.busy_workers
        assert master.busy_workers[0] == "task1"
        assert 0 not in master.idle_workers

    def test_worker_ready_no_task_stays_idle(self):
        """worker_ready with no tasks leaves worker idle."""
        master = make_master(tasks=[])  # Empty queue
        dispatcher = Mock()
        master.register_env(0, dispatcher, "node-A")

        master.worker_ready(0)

        # Should stay idle (no task to dispatch)
        assert 0 in master.idle_workers
        assert 0 not in master.busy_workers
        assert not dispatcher.called

    def test_worker_ready_tracks_completion(self):
        """worker_ready tracks task completion metrics."""
        master = make_master(tasks=[])
        dispatcher = Mock()
        master.register_env(0, dispatcher, "node-A")

        master.worker_ready(0, previous_task_id="task1", outcome="success", steps=5, duration_s=1.0)
        assert master.metrics.tasks_completed == 1

        master.worker_ready(0, previous_task_id="task2", outcome="failure", steps=3, duration_s=0.5)
        assert master.metrics.tasks_failed == 1

    def test_no_episode_barrier(self):
        """EnvMaster doesn't wait for all envs to finish."""
        master = make_master(tasks=["task1", "task2", "task3", "task4"])
        dispatchers = {i: Mock() for i in range(4)}

        for i in range(4):
            master.register_env(i, dispatchers[i], f"node-{i}")

        # Only env 0 becomes ready
        master.worker_ready(0)

        # Env 0 should get task immediately
        assert dispatchers[0].called
        assert 0 in master.busy_workers

        # Other envs should not be affected
        for i in range(1, 4):
            assert i in master.idle_workers


class TestGRPOScheduling:
    """Tests for GRPO-aware task scheduling."""

    def test_grpo_task_to_k_envs(self):
        """schedule_grpo_task schedules task to K envs."""
        master = make_master(tasks=[], grpo_k=4)
        dispatchers = {i: Mock() for i in range(4)}

        for i in range(4):
            master.register_env(i, dispatchers[i], "node-A")

        # Schedule GRPO task
        master.schedule_grpo_task("task1", {"key": "value"})

        # All 4 envs should get the same task
        for i in range(4):
            assert dispatchers[i].called
            call_args = dispatchers[i].call_args[0][0]
            assert isinstance(call_args, StartEpisode)
            assert call_args.task_id == "task1"

    def test_grpo_pending_tracking(self):
        """GRPO pending count tracks remaining slots."""
        master = make_master(tasks=["task1"], grpo_k=4)

        # First pop from scheduler
        task_id = master._get_next_task(env_id=0)
        assert task_id == "task1"

        # Should have K-1 pending
        assert master._grpo_pending.get("task1") == 3

        # Get remaining
        for _ in range(3):
            task_id = master._get_next_task(env_id=0)
            assert task_id == "task1"

        # Should be empty now
        assert "task1" not in master._grpo_pending

    def test_regular_queue_after_grpo(self):
        """Regular queue continues after GRPO slots filled."""
        master = make_master(tasks=["task1", "task2"], grpo_k=2)

        # Get task1 twice (GRPO)
        assert master._get_next_task(env_id=0) == "task1"
        assert master._get_next_task(env_id=0) == "task1"

        # Now should get task2
        assert master._get_next_task(env_id=0) == "task2"
        assert master._get_next_task(env_id=0) == "task2"

        # Queue empty
        assert master._get_next_task(env_id=0) is None


class TestNodeHealthTracking:
    """Tests for node health tracking and quarantine."""

    def test_worker_error_tracking(self):
        """worker_error tracks errors per node."""
        master = make_master(tasks=[])
        master.register_env(0, Mock(), "node-A")

        error = EnvError(
            env_id=0,
            node_id="node-A",
            reason="cdp_disconnect",
            counters={},
        )

        master.worker_error(error)
        assert master.node_health["node-A"].error_count == 1

    def test_quarantine_flapping_node(self):
        """Flapping nodes are quarantined."""
        master = make_master(tasks=[])
        master.flap_threshold = 3  # Override for test
        master.register_env(0, Mock(), "node-A")

        # Report errors until threshold
        for i in range(4):
            error = EnvError(
                env_id=0,
                node_id="node-A",
                reason="cdp_disconnect",
                counters={},
            )
            master.worker_error(error)

        assert "node-A" in master.quarantined_nodes
        assert master.metrics.nodes_quarantined == 1

    def test_quarantined_node_no_dispatch(self):
        """Tasks not dispatched to envs on quarantined nodes."""
        master = make_master(tasks=["task1"])
        master.flap_threshold = 1  # Override for test
        dispatcher = Mock()
        master.register_env(0, dispatcher, "node-A")

        # Quarantine the node
        error = EnvError(env_id=0, node_id="node-A", reason="error", counters={})
        master.worker_error(error)
        master.worker_error(error)

        # Try to dispatch
        result = master._try_dispatch(0)

        assert result is False
        assert not dispatcher.called


class TestMasterStateTransitions:
    """Tests for master state transitions."""

    def test_drain(self):
        """drain() transitions to DRAINING state."""
        master = make_master(tasks=["task1"])
        master.drain()

        assert master.state == MasterState.DRAINING

    def test_stop(self):
        """stop() transitions to STOPPED state."""
        master = make_master(tasks=["task1"])
        master.stop()

        assert master.state == MasterState.STOPPED

    def test_no_dispatch_when_draining(self):
        """No new tasks dispatched when draining."""
        master = make_master(tasks=["task1", "task2"])
        dispatcher = Mock()
        master.register_env(0, dispatcher, "node-A")

        master.drain()
        master.worker_ready(0)

        # Should not dispatch new task
        assert not dispatcher.called
        assert 0 in master.idle_workers


class TestCompletionCheck:
    """Tests for is_complete check."""

    def test_complete_when_empty(self):
        """is_complete True when scheduler exhausted and no busy workers."""
        master = make_master(tasks=[])
        assert master.is_complete()

    def test_not_complete_with_tasks(self):
        """is_complete False when tasks in scheduler."""
        master = make_master(tasks=["task1"])
        assert not master.is_complete()

    def test_not_complete_with_busy_workers(self):
        """is_complete False when workers busy."""
        master = make_master(tasks=[])
        master.busy_workers[0] = "task1"
        assert not master.is_complete()

    def test_not_complete_with_grpo_pending(self):
        """is_complete False when GRPO slots pending."""
        master = make_master(tasks=[])
        master._grpo_pending["task1"] = 2
        assert not master.is_complete()

    def test_complete_with_max_episodes(self):
        """is_complete True when max_episodes reached."""
        master = make_master(tasks=["task1"], max_episodes=2)
        master.episodes_completed = 2
        # No busy workers or GRPO pending
        assert master.is_complete()


class TestStats:
    """Tests for get_stats."""

    def test_get_stats_returns_all_fields(self):
        """get_stats returns all statistics."""
        master = make_master(tasks=["task1"])
        master.register_env(0, Mock(), "node-A")

        stats = master.get_stats()

        assert "state" in stats
        assert "episodes_completed" in stats
        assert "max_episodes" in stats
        assert "grpo_pending" in stats
        assert "idle_workers" in stats
        assert "busy_workers" in stats
        assert "quarantined_nodes" in stats
        assert "tasks_dispatched" in stats
        assert "tasks_completed" in stats
        assert "tasks_failed" in stats
        assert "scheduler_type" in stats
        assert "scheduler_exhausted" in stats

    def test_stats_accuracy(self):
        """get_stats returns accurate values."""
        master = make_master(tasks=["task1", "task2"])
        master.register_env(0, Mock(), "node-A")
        master.register_env(1, Mock(), "node-A")

        master.worker_ready(0)  # Gets task1

        stats = master.get_stats()
        assert stats["idle_workers"] == 1
        assert stats["busy_workers"] == 1
        assert stats["tasks_dispatched"] == 1
