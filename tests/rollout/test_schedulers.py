"""
Tests for scheduler abstractions (SPEC-ROLLOUT).

Tests:
- FifoScheduler ordering and exhaustion
- ShdsScheduler bucket assignment and sampling
- HorizonPolicy implementations
- EarlyStopPolicy implementations
- EnvMaster completion logic with schedulers
"""

import pytest

from swe_rl.rollout.schedulers import (
    TaskStats,
    ema_update,
    FifoScheduler,
    ShdsScheduler,
)
from swe_rl.rollout.horizon import (
    FixedHorizonPolicy,
    BucketedHorizonPolicy,
)
from swe_rl.rollout.early_stop import (
    DefaultStopPolicy,
    DomProgressStopPolicy,
)
from swe_rl.rollout.config import RolloutConfig


class TestTaskStats:
    """Test TaskStats dataclass."""

    def test_initial_success_rate(self):
        """New task has 0.0 success rate."""
        stats = TaskStats()
        assert stats.success_rate == 0.0
        assert stats.difficulty_bucket == "unknown"

    def test_success_rate_computation(self):
        """Success rate is successes/attempts."""
        stats = TaskStats(attempts=10, successes=6)
        assert stats.success_rate == 0.6

    def test_success_rate_with_zero_attempts(self):
        """Zero attempts returns 0.0 success rate."""
        stats = TaskStats(attempts=0, successes=0)
        assert stats.success_rate == 0.0


class TestEmaUpdate:
    """Test exponential moving average."""

    def test_initial_value(self):
        """First value becomes the EMA."""
        assert ema_update(0.0, 10.0) == 10.0

    def test_smoothing(self):
        """EMA smooths toward new value."""
        # alpha=0.2 default
        result = ema_update(10.0, 20.0)
        expected = 0.8 * 10.0 + 0.2 * 20.0  # 12.0
        assert result == expected

    def test_custom_alpha(self):
        """Custom alpha changes smoothing rate."""
        result = ema_update(10.0, 20.0, alpha=0.5)
        expected = 0.5 * 10.0 + 0.5 * 20.0  # 15.0
        assert result == expected


class TestFifoScheduler:
    """Test FifoScheduler."""

    def test_fifo_ordering(self):
        """Tasks are returned in load order."""
        scheduler = FifoScheduler()
        scheduler.load_tasks(["a", "b", "c"])

        assert scheduler.next_task(env_id=0) == "a"
        assert scheduler.next_task(env_id=0) == "b"
        assert scheduler.next_task(env_id=0) == "c"
        assert scheduler.next_task(env_id=0) is None

    def test_is_exhausted(self):
        """is_exhausted returns True when queue empty."""
        scheduler = FifoScheduler()
        assert scheduler.is_exhausted() is True

        scheduler.load_tasks(["a"])
        assert scheduler.is_exhausted() is False

        scheduler.next_task(env_id=0)
        assert scheduler.is_exhausted() is True

    def test_on_task_complete_updates_stats(self):
        """Completion updates task statistics."""
        scheduler = FifoScheduler()
        scheduler.load_tasks(["task1"])

        scheduler.on_task_complete("task1", "success", steps=5, duration_s=10.0)

        stats = scheduler.task_stats["task1"]
        assert stats.attempts == 1
        assert stats.successes == 1
        assert stats.mean_steps == 5.0
        assert stats.mean_duration_s == 10.0

    def test_bucket_assignment_by_success_rate(self):
        """Tasks are bucketed by success rate."""
        scheduler = FifoScheduler()
        scheduler.load_tasks(["easy", "medium", "hard"])

        # Easy: 3/3 = 1.0 success rate
        for _ in range(3):
            scheduler.on_task_complete("easy", "success", steps=5, duration_s=1.0)

        # Medium: 1/3 = 0.33 success rate
        scheduler.on_task_complete("medium", "success", steps=10, duration_s=2.0)
        scheduler.on_task_complete("medium", "failed", steps=15, duration_s=3.0)
        scheduler.on_task_complete("medium", "failed", steps=12, duration_s=2.5)

        # Hard: 0/3 = 0.0 success rate
        for _ in range(3):
            scheduler.on_task_complete("hard", "failed", steps=20, duration_s=5.0)

        assert scheduler.task_stats["easy"].difficulty_bucket == "easy"
        assert scheduler.task_stats["medium"].difficulty_bucket == "medium"
        assert scheduler.task_stats["hard"].difficulty_bucket == "hard"

    def test_get_stats(self):
        """get_stats returns queue and bucket info."""
        scheduler = FifoScheduler()
        scheduler.load_tasks(["a", "b"])

        stats = scheduler.get_stats()
        assert stats["queue_size"] == 2
        assert stats["total_tasks"] == 2


class TestShdsScheduler:
    """Test ShdsScheduler."""

    def test_never_exhausts(self):
        """SHDS samples with replacement, never exhausts."""
        scheduler = ShdsScheduler(seed=42)
        scheduler.load_tasks(["a", "b", "c"])

        # Get many tasks - should never return None
        for _ in range(100):
            assert scheduler.next_task(env_id=0) is not None

        # is_exhausted always False
        assert scheduler.is_exhausted() is False

    def test_sampling_follows_mix_ratios(self):
        """Sampling respects difficulty bucket mix."""
        scheduler = ShdsScheduler(
            mix={"easy": 0.7, "medium": 0.2, "hard": 0.1},
            seed=42,
        )
        scheduler.load_tasks(["easy1", "easy2", "medium1", "hard1"])

        # Set up buckets via completions
        # Easy tasks: 100% success rate
        for _ in range(5):
            scheduler.on_task_complete("easy1", "success", steps=5, duration_s=1.0)
            scheduler.on_task_complete("easy2", "success", steps=5, duration_s=1.0)

        # Medium task: 40% success rate
        scheduler.on_task_complete("medium1", "success", steps=10, duration_s=2.0)
        scheduler.on_task_complete("medium1", "success", steps=10, duration_s=2.0)
        scheduler.on_task_complete("medium1", "failed", steps=15, duration_s=3.0)
        scheduler.on_task_complete("medium1", "failed", steps=15, duration_s=3.0)
        scheduler.on_task_complete("medium1", "failed", steps=15, duration_s=3.0)

        # Hard task: 0% success rate
        for _ in range(5):
            scheduler.on_task_complete("hard1", "failed", steps=20, duration_s=5.0)

        # Sample many times and check distribution
        counts = {"easy1": 0, "easy2": 0, "medium1": 0, "hard1": 0}
        for _ in range(1000):
            task = scheduler.next_task(env_id=0)
            counts[task] += 1

        # Easy tasks (easy1 + easy2) should be ~70%
        easy_total = counts["easy1"] + counts["easy2"]
        assert 600 < easy_total < 800  # ~70% with some variance

        # Medium should be ~20%
        assert 100 < counts["medium1"] < 300

        # Hard should be ~10%
        assert 50 < counts["hard1"] < 150

    def test_unknown_tasks_fallback(self):
        """Unknown tasks are included when bucket empty."""
        scheduler = ShdsScheduler(seed=42)
        scheduler.load_tasks(["unknown1", "unknown2"])

        # All tasks are unknown, should still work
        for _ in range(10):
            task = scheduler.next_task(env_id=0)
            assert task in ["unknown1", "unknown2"]


class TestHorizonPolicies:
    """Test horizon policy implementations."""

    def test_fixed_horizon(self):
        """FixedHorizonPolicy returns constant."""
        policy = FixedHorizonPolicy(max_steps=32)

        assert policy.get_max_steps("any_task", {}) == 32
        assert policy.get_max_steps("another_task", {}) == 32

    def test_bucketed_horizon_defaults(self):
        """BucketedHorizonPolicy uses default buckets."""
        policy = BucketedHorizonPolicy()

        # Unknown task gets medium default
        assert policy.get_max_steps("unknown", {}) == 16

        # With stats
        stats = {
            "easy_task": TaskStats(difficulty_bucket="easy"),
            "medium_task": TaskStats(difficulty_bucket="medium"),
            "hard_task": TaskStats(difficulty_bucket="hard"),
        }

        assert policy.get_max_steps("easy_task", stats) == 8
        assert policy.get_max_steps("medium_task", stats) == 16
        assert policy.get_max_steps("hard_task", stats) == 32

    def test_bucketed_horizon_custom(self):
        """BucketedHorizonPolicy accepts custom horizons."""
        policy = BucketedHorizonPolicy(
            bucket_horizons={"easy": 4, "medium": 8, "hard": 16, "unknown": 8}
        )

        stats = {"easy_task": TaskStats(difficulty_bucket="easy")}
        assert policy.get_max_steps("easy_task", stats) == 4


class TestEarlyStopPolicies:
    """Test early stop policy implementations."""

    def test_default_stop_on_max_steps(self):
        """DefaultStopPolicy stops when step >= max_steps."""
        policy = DefaultStopPolicy()

        # Not at limit
        assert policy.should_stop({}, step_id=5, max_steps=10) is False

        # At limit
        assert policy.should_stop({}, step_id=10, max_steps=10) is True

    def test_default_stop_on_task_failed(self):
        """DefaultStopPolicy stops on task_failed signal."""
        policy = DefaultStopPolicy()

        assert policy.should_stop({"task_failed": True}, step_id=0, max_steps=10) is True
        assert policy.should_stop({"task_failed": False}, step_id=0, max_steps=10) is False

    def test_dom_progress_stop_on_stale(self):
        """DomProgressStopPolicy stops after patience exhausted."""
        policy = DomProgressStopPolicy(patience=3)

        # Different DOM hashes - no stop
        policy.reset()
        assert policy.should_stop({"dom_hash": 100}, step_id=0, max_steps=10) is False
        assert policy.should_stop({"dom_hash": 200}, step_id=1, max_steps=10) is False
        assert policy.should_stop({"dom_hash": 300}, step_id=2, max_steps=10) is False

        # Same DOM hash 3 times - should stop on 4th
        policy.reset()
        assert policy.should_stop({"dom_hash": 100}, step_id=0, max_steps=10) is False
        assert policy.should_stop({"dom_hash": 100}, step_id=1, max_steps=10) is False
        assert policy.should_stop({"dom_hash": 100}, step_id=2, max_steps=10) is False
        assert policy.should_stop({"dom_hash": 100}, step_id=3, max_steps=10) is True

    def test_dom_progress_reset_clears_state(self):
        """reset() clears the stale counter."""
        policy = DomProgressStopPolicy(patience=2)

        # Build up stale count
        policy.should_stop({"dom_hash": 100}, step_id=0, max_steps=10)
        policy.should_stop({"dom_hash": 100}, step_id=1, max_steps=10)

        # Reset
        policy.reset()

        # Should not stop immediately after reset
        assert policy.should_stop({"dom_hash": 100}, step_id=0, max_steps=10) is False


class TestEnvMasterCompletion:
    """Test EnvMaster completion with schedulers."""

    def test_fifo_completes_when_queue_empty(self):
        """FIFO scheduler allows completion when queue drained."""
        from swe_rl.rollout.env_master import EnvMaster

        config = RolloutConfig(scheduler_type="fifo", grpo_k=1)
        # Can't easily test the Ray actor without Ray, but we can test the scheduler
        scheduler = FifoScheduler()
        scheduler.load_tasks(["a", "b"])

        assert scheduler.is_exhausted() is False
        scheduler.next_task(env_id=0)
        scheduler.next_task(env_id=0)
        assert scheduler.is_exhausted() is True

    def test_shds_needs_max_episodes(self):
        """SHDS requires max_episodes to complete."""
        config = RolloutConfig(
            scheduler_type="shds",
            grpo_k=1,
            max_episodes=10,
        )

        scheduler = ShdsScheduler()
        scheduler.load_tasks(["a", "b", "c"])

        # SHDS never exhausts
        for _ in range(100):
            scheduler.next_task(env_id=0)
        assert scheduler.is_exhausted() is False

        # Completion depends on max_episodes in EnvMaster, not scheduler


class TestConfigValidation:
    """Test config validation for scheduler options."""

    def test_valid_scheduler_types(self):
        """Valid scheduler types are accepted."""
        RolloutConfig(scheduler_type="fifo")
        RolloutConfig(scheduler_type="shds", max_episodes=100)  # SHDS requires max_episodes

    def test_invalid_scheduler_type(self):
        """Invalid scheduler type raises ValueError."""
        with pytest.raises(ValueError, match="scheduler_type"):
            RolloutConfig(scheduler_type="invalid")

    def test_shds_ratios_must_sum_to_one(self):
        """SHDS ratios must sum to ~1.0."""
        # Valid
        RolloutConfig(shds_easy_ratio=0.5, shds_medium_ratio=0.3, shds_hard_ratio=0.2)

        # Invalid - doesn't sum to 1.0
        with pytest.raises(ValueError, match="SHDS ratios"):
            RolloutConfig(shds_easy_ratio=0.5, shds_medium_ratio=0.5, shds_hard_ratio=0.5)

    def test_max_episodes_optional_for_fifo(self):
        """max_episodes can be None for FIFO scheduler."""
        RolloutConfig(scheduler_type="fifo", max_episodes=None)
        RolloutConfig(scheduler_type="fifo", max_episodes=100)

    def test_shds_requires_max_episodes(self):
        """SHDS scheduler requires max_episodes to be set."""
        # Valid: SHDS with max_episodes
        RolloutConfig(scheduler_type="shds", max_episodes=100)

        # Invalid: SHDS without max_episodes
        with pytest.raises(ValueError, match="SHDS scheduler requires --max-episodes"):
            RolloutConfig(scheduler_type="shds", max_episodes=None)
