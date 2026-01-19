"""Unit tests for TrainerActor GRPO grouping."""

import time
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.messages import TrajectoryChunk
from w8_rl.rollout.trainer_actor import (
    Trajectory,
    TrainerMetrics,
    TrainerActorBase,
)


def create_chunk(
    env_id: int = 0,
    task_id: str = "task1",
    epoch: int = 1,
    reward: float = 1.0,
    is_terminal: bool = True,
) -> TrajectoryChunk:
    """Create test TrajectoryChunk."""
    return TrajectoryChunk(
        env_id=env_id,
        task_id=task_id,
        epoch=epoch,
        transitions=[{"step_id": 0, "reward": reward}],
        is_terminal=is_terminal,
    )


class TestTrajectory:
    """Tests for Trajectory dataclass."""

    def test_to_dict(self):
        """Trajectory serializes to dict."""
        traj = Trajectory(
            env_id=0,
            task_id="task1",
            epoch=1,
            transitions=[{"step_id": 0}],
            is_terminal=True,
            total_reward=1.5,
        )

        d = traj.to_dict()

        assert d["env_id"] == 0
        assert d["task_id"] == "task1"
        assert d["total_reward"] == 1.5
        assert d["is_terminal"] is True

    def test_from_chunk(self):
        """Trajectory created from TrajectoryChunk."""
        chunk = create_chunk(env_id=5, task_id="test", reward=2.0)
        traj = Trajectory.from_chunk(chunk)

        assert traj.env_id == 5
        assert traj.task_id == "test"
        assert traj.total_reward == 2.0


class TestTrainerMetrics:
    """Tests for TrainerMetrics."""

    def test_defaults(self):
        """TrainerMetrics has correct defaults."""
        metrics = TrainerMetrics()
        assert metrics.trajectories_received == 0
        assert metrics.complete_grpo_groups == 0
        assert metrics.abandoned_grpo_groups == 0

    def test_record_trajectory(self):
        """record_trajectory updates metrics."""
        metrics = TrainerMetrics()
        metrics.record_trajectory(1.5)
        metrics.record_trajectory(2.5)

        assert metrics.trajectories_received == 2
        assert metrics.total_reward == 4.0
        assert metrics.get_avg_reward() == 2.0


class TestTrainerActorInitialization:
    """Tests for TrainerActorBase initialization."""

    def test_initial_state(self):
        """TrainerActorBase starts with empty groups."""
        config = RolloutConfig(grpo_k=4)
        trainer = TrainerActorBase(config)
        assert len(trainer.grpo_groups) == 0
        assert trainer.metrics.trajectories_received == 0

    def test_grpo_k_config(self):
        """TrainerActorBase respects grpo_k config."""
        config = RolloutConfig(grpo_k=8)
        trainer = TrainerActorBase(config)
        assert trainer.grpo_k == 8


class TestGRPOGrouping:
    """Tests for GRPO trajectory grouping."""

    def test_grpo_grouping_k_trajectories(self):
        """TrainerActorBase groups K trajectories per task."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            # Submit 4 trajectories for same task
            for i in range(4):
                trainer.submit_trajectory(create_chunk(
                    env_id=i, task_id="task1", reward=float(i)
                ))

            # Should have triggered flush for complete group
            assert trainer.flush_triggered
            assert len(trainer.flushed_groups) == 1
            assert trainer.flushed_groups[0][0] == "task1"
            assert len(trainer.flushed_groups[0][1]) == 4

    def test_no_partial_flush(self):
        """TrainerActorBase doesn't flush partial groups."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            # Submit only 3 trajectories
            for i in range(3):
                trainer.submit_trajectory(create_chunk(
                    env_id=i, task_id="task1"
                ))

            assert not trainer.flush_triggered
            assert "task1" in trainer.grpo_groups
            assert len(trainer.grpo_groups["task1"]) == 3

    def test_grpo_pending_tracking(self):
        """GRPO groups track pending trajectories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            # Submit 2 trajectories
            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1"))
            trainer.submit_trajectory(create_chunk(env_id=1, task_id="task1"))

            assert "task1" in trainer.grpo_groups
            assert len(trainer.grpo_groups["task1"]) == 2

    def test_extra_trajectories_handled(self):
        """TrainerActorBase handles >K trajectories for same task."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            # Submit 6 trajectories for same task
            for i in range(6):
                trainer.submit_trajectory(create_chunk(
                    env_id=i, task_id="task1"
                ))

            # Should have flushed group of 4, left 2 remaining
            assert trainer.flush_triggered
            assert len(trainer.grpo_groups.get("task1", [])) == 2

    def test_multiple_tasks(self):
        """TrainerActorBase handles multiple tasks independently."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=2, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            # Submit for task1
            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1"))
            trainer.submit_trajectory(create_chunk(env_id=1, task_id="task1"))

            # Submit for task2
            trainer.submit_trajectory(create_chunk(env_id=2, task_id="task2"))

            # task1 should be flushed, task2 pending
            assert len(trainer.flushed_groups) == 1
            assert trainer.flushed_groups[0][0] == "task1"
            assert "task2" in trainer.grpo_groups


class TestStaleGroups:
    """Tests for stale group handling."""

    def test_stale_group_timeout(self):
        """TrainerActorBase abandons stale groups after timeout."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, grpo_task_timeout_s=0.1, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            # Submit partial group
            trainer.submit_trajectory(create_chunk(
                env_id=0, task_id="task1"
            ))

            # Wait for timeout
            time.sleep(0.15)
            trainer.check_stale_groups()

            assert "task1" not in trainer.grpo_groups
            assert "task1" in trainer.hard_tasks
            assert trainer.metrics.abandoned_grpo_groups == 1

    def test_stale_check_doesnt_affect_fresh(self):
        """check_stale_groups doesn't affect fresh groups."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, grpo_task_timeout_s=10.0, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1"))
            trainer.check_stale_groups()

            # Should still be in groups (not stale)
            assert "task1" in trainer.grpo_groups


class TestGRPOAdvantage:
    """Tests for GRPO advantage computation."""

    def test_advantage_computation(self):
        """GRPO advantage is reward - mean(rewards)."""
        config = RolloutConfig(grpo_k=4)
        trainer = TrainerActorBase(config)

        trajs = [
            Trajectory(env_id=0, task_id="t", epoch=1, transitions=[], is_terminal=True, total_reward=1.0),
            Trajectory(env_id=1, task_id="t", epoch=1, transitions=[], is_terminal=True, total_reward=3.0),
            Trajectory(env_id=2, task_id="t", epoch=1, transitions=[], is_terminal=True, total_reward=2.0),
            Trajectory(env_id=3, task_id="t", epoch=1, transitions=[], is_terminal=True, total_reward=4.0),
        ]

        advantages = trainer.compute_grpo_advantages(trajs)

        # Mean = 2.5
        # Expected: [-1.5, 0.5, -0.5, 1.5]
        assert len(advantages) == 4
        assert abs(advantages[0] - (-1.5)) < 0.001
        assert abs(advantages[1] - 0.5) < 0.001
        assert abs(advantages[2] - (-0.5)) < 0.001
        assert abs(advantages[3] - 1.5) < 0.001

    def test_advantage_empty_list(self):
        """Empty trajectory list returns empty advantages."""
        config = RolloutConfig()
        trainer = TrainerActorBase(config)
        advantages = trainer.compute_grpo_advantages([])
        assert advantages == []

    def test_advantage_single_trajectory(self):
        """Single trajectory has zero advantage."""
        config = RolloutConfig()
        trainer = TrainerActorBase(config)
        trajs = [
            Trajectory(env_id=0, task_id="t", epoch=1, transitions=[], is_terminal=True, total_reward=5.0),
        ]

        advantages = trainer.compute_grpo_advantages(trajs)
        assert len(advantages) == 1
        assert abs(advantages[0]) < 0.001  # 5.0 - 5.0 = 0


class TestFireAndForget:
    """Tests for fire-and-forget semantics."""

    def test_submit_returns_none(self):
        """submit_trajectory() is fire-and-forget."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            result = trainer.submit_trajectory(create_chunk(
                env_id=0, task_id="task1"
            ))

            assert result is None

    def test_submit_doesnt_block(self):
        """submit_trajectory() returns quickly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            start = time.perf_counter()
            for i in range(100):
                trainer.submit_trajectory(create_chunk(
                    env_id=i % 10, task_id=f"task{i // 10}"
                ))
            elapsed = time.perf_counter() - start

            # Should be very fast (no blocking IO in hot path)
            assert elapsed < 1.0, f"100 submissions took {elapsed:.2f}s"


class TestStats:
    """Tests for get_stats."""

    def test_get_stats_returns_all_fields(self):
        """get_stats returns all statistics."""
        config = RolloutConfig()
        trainer = TrainerActorBase(config)

        stats = trainer.get_stats()

        assert "trajectories_received" in stats
        assert "complete_grpo_groups" in stats
        assert "abandoned_grpo_groups" in stats
        assert "pending_groups" in stats
        assert "hard_tasks" in stats
        assert "trajectories_collected" in stats

    def test_stats_accuracy(self):
        """get_stats returns accurate values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=2, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1", reward=1.0))
            trainer.submit_trajectory(create_chunk(env_id=1, task_id="task1", reward=2.0))

            stats = trainer.get_stats()
            assert stats["trajectories_received"] == 2
            assert stats["complete_grpo_groups"] == 1
            assert stats["trajectories_collected"] == 2
            assert stats["avg_reward"] == 1.5


class TestTrajectoryRetrieval:
    """Tests for trajectory retrieval methods."""

    def test_get_all_trajectories(self):
        """get_all_trajectories returns all collected trajectories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            for i in range(3):
                trainer.submit_trajectory(create_chunk(env_id=i, task_id="task1"))

            trajs = trainer.get_all_trajectories()
            assert len(trajs) == 3

    def test_get_latest_trajectory(self):
        """get_latest_trajectory returns most recent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=4, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1"))
            trainer.submit_trajectory(create_chunk(env_id=1, task_id="task2"))

            latest = trainer.get_latest_trajectory()
            assert latest.task_id == "task2"

    def test_get_latest_empty(self):
        """get_latest_trajectory returns None when empty."""
        config = RolloutConfig()
        trainer = TrainerActorBase(config)
        assert trainer.get_latest_trajectory() is None


class TestFlushOutput:
    """Tests for trajectory flush output."""

    def test_flush_creates_file(self):
        """Flush creates output file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=2, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1"))
            trainer.submit_trajectory(create_chunk(env_id=1, task_id="task1"))

            # Check file was created
            files = list(Path(tmpdir).glob("trajectories/task1_*.json"))
            assert len(files) == 1

    def test_flush_file_content(self):
        """Flush file contains correct JSON."""
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            config = RolloutConfig(grpo_k=2, output_dir=tmpdir)
            trainer = TrainerActorBase(config)

            trainer.submit_trajectory(create_chunk(env_id=0, task_id="task1", reward=1.0))
            trainer.submit_trajectory(create_chunk(env_id=1, task_id="task1", reward=3.0))

            # Read file
            files = list(Path(tmpdir).glob("trajectories/task1_*.json"))
            with open(files[0]) as f:
                data = json.load(f)

            assert len(data) == 2
            assert data[0]["env_id"] == 0
            assert data[1]["env_id"] == 1
