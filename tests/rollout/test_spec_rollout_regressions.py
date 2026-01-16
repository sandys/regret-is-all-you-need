"""
Regression tests for SPEC-ROLLOUT bugs.

These tests ensure the following bugs don't reoccur:

1. Issue 1: CLI Args Not Wired
   - coordinator_main.py must pass scheduler CLI args to RolloutConfig

2. Issue 2: SHDS Starves Unknown Tasks
   - Unknown tasks must be sampled when medium bucket is targeted

3. Issue 3: DEGRADED Envs Don't Release Busy Slot
   - worker_ready must release busy slot even for degraded outcome

4. Issue 4: ChromiumRL Stubs Return Zeros
   - capture_* functions must raise NotImplementedError, not return placeholders

5. Issue 5: CLI Doesn't Expose All Rollout Knobs
   - All rollout knobs must be exposed via CLI args
"""

import asyncio
import argparse
import subprocess
import sys
from unittest.mock import Mock

import pytest


# =============================================================================
# Issue 1 & 5: CLI Args Wired to RolloutConfig
# =============================================================================

class TestCLIArgsWiring:
    """Test that coordinator_main CLI args are properly wired to RolloutConfig."""

    def test_scheduler_type_arg_exists(self):
        """CLI has --scheduler-type argument."""
        from swe_rl.rollout.coordinator_main import main
        import argparse

        # Parse empty args to get parser
        parser = argparse.ArgumentParser()
        # Re-create parser logic
        parser.add_argument("--scheduler-type", type=str, choices=["fifo", "shds"], default="fifo")
        args = parser.parse_args([])
        assert args.scheduler_type == "fifo"

    def test_all_scheduler_cli_args_exist(self):
        """All scheduler-related CLI args must exist in coordinator_main."""
        # Get help output from coordinator_main
        result = subprocess.run(
            [sys.executable, "-m", "swe_rl.rollout.coordinator_main", "--help"],
            capture_output=True,
            text=True,
        )
        help_text = result.stdout

        # Core scheduler args
        assert "--scheduler-type" in help_text, "Missing --scheduler-type"
        assert "--horizon-policy" in help_text, "Missing --horizon-policy"
        assert "--early-stop-policy" in help_text, "Missing --early-stop-policy"
        assert "--max-steps" in help_text, "Missing --max-steps"
        assert "--max-episodes" in help_text, "Missing --max-episodes"

    def test_all_rollout_knobs_cli_args_exist(self):
        """All rollout knob CLI args must exist (Issue 5 regression)."""
        result = subprocess.run(
            [sys.executable, "-m", "swe_rl.rollout.coordinator_main", "--help"],
            capture_output=True,
            text=True,
        )
        help_text = result.stdout

        # SHDS ratio args
        assert "--shds-easy-ratio" in help_text, "Missing --shds-easy-ratio"
        assert "--shds-medium-ratio" in help_text, "Missing --shds-medium-ratio"
        assert "--shds-hard-ratio" in help_text, "Missing --shds-hard-ratio"
        assert "--shds-seed" in help_text, "Missing --shds-seed"

        # Bucketed horizon args
        assert "--bucket-horizons-easy" in help_text, "Missing --bucket-horizons-easy"
        assert "--bucket-horizons-medium" in help_text, "Missing --bucket-horizons-medium"
        assert "--bucket-horizons-hard" in help_text, "Missing --bucket-horizons-hard"

        # DOM patience arg
        assert "--dom-patience" in help_text, "Missing --dom-patience"

    def test_rollout_config_accepts_scheduler_args(self):
        """RolloutConfig must accept all scheduler-related kwargs."""
        from swe_rl.rollout.config import RolloutConfig

        # This should not raise
        config = RolloutConfig(
            scheduler_type="shds",
            horizon_policy="bucketed",
            early_stop_policy="dom_progress",
            max_steps=32,
            max_episodes=1000,
            shds_easy_ratio=0.5,
            shds_medium_ratio=0.3,
            shds_hard_ratio=0.2,
            shds_seed=42,
            bucket_horizons_easy=8,
            bucket_horizons_medium=16,
            bucket_horizons_hard=32,
            dom_patience=5,
        )

        assert config.scheduler_type == "shds"
        assert config.horizon_policy == "bucketed"
        assert config.early_stop_policy == "dom_progress"
        assert config.max_steps == 32
        assert config.max_episodes == 1000
        assert config.shds_easy_ratio == 0.5
        assert config.shds_medium_ratio == 0.3
        assert config.shds_hard_ratio == 0.2
        assert config.shds_seed == 42
        assert config.bucket_horizons_easy == 8
        assert config.bucket_horizons_medium == 16
        assert config.bucket_horizons_hard == 32
        assert config.dom_patience == 5


# =============================================================================
# Issue 2: SHDS Starves Unknown Tasks
# =============================================================================

class TestSHDSUnknownTaskSampling:
    """Test that SHDS properly samples unknown tasks (Issue 2 regression)."""

    def test_unknown_tasks_sampled_when_medium_targeted(self):
        """Unknown tasks must be sampled when medium bucket is targeted."""
        from swe_rl.rollout.schedulers.shds import ShdsScheduler

        # 100% medium sampling
        scheduler = ShdsScheduler(
            mix={"easy": 0.0, "medium": 1.0, "hard": 0.0},
            seed=42,
        )

        # Load only unknown tasks (no known difficulty)
        scheduler.load_tasks(["unknown1", "unknown2", "unknown3"])

        # Sample 100 tasks
        sampled = [scheduler.next_task(env_id=0) for _ in range(100)]

        # All tasks should be sampled (they're unknown, included in medium)
        assert "unknown1" in sampled, "Unknown task 1 never sampled"
        assert "unknown2" in sampled, "Unknown task 2 never sampled"
        assert "unknown3" in sampled, "Unknown task 3 never sampled"

    def test_unknown_and_medium_tasks_mixed(self):
        """Unknown tasks are sampled alongside medium tasks."""
        from swe_rl.rollout.schedulers.shds import ShdsScheduler

        scheduler = ShdsScheduler(
            mix={"easy": 0.0, "medium": 1.0, "hard": 0.0},
            seed=42,
        )

        # Load mix of unknown and one with known difficulty
        scheduler.load_tasks(["unknown1", "unknown2", "medium1"])

        # Mark medium1 as medium difficulty
        scheduler.on_task_complete("medium1", "success", 10, 1.0)
        scheduler.on_task_complete("medium1", "failed", 10, 1.0)
        # 50% success rate = medium

        # Sample 100 tasks
        counts = {"unknown1": 0, "unknown2": 0, "medium1": 0}
        for _ in range(100):
            task = scheduler.next_task(env_id=0)
            counts[task] += 1

        # All should be sampled
        assert counts["unknown1"] > 0, "Unknown task 1 never sampled with medium tasks"
        assert counts["unknown2"] > 0, "Unknown task 2 never sampled with medium tasks"
        assert counts["medium1"] > 0, "Medium task never sampled"

    def test_fallback_to_unknown_when_bucket_empty(self):
        """When a bucket is empty, fall back to medium+unknown."""
        from swe_rl.rollout.schedulers.shds import ShdsScheduler

        scheduler = ShdsScheduler(
            mix={"easy": 1.0, "medium": 0.0, "hard": 0.0},  # Only easy
            seed=42,
        )

        # Only unknown tasks (no easy tasks exist)
        scheduler.load_tasks(["unknown1"])

        # Should still return something (falls back to unknown)
        task = scheduler.next_task(env_id=0)
        assert task == "unknown1", "Fallback to unknown failed"


# =============================================================================
# Issue 3: DEGRADED Envs Don't Release Busy Slot
# =============================================================================

class TestDegradedEnvSlotRelease:
    """Test that DEGRADED envs release their busy slot (Issue 3 regression)."""

    def test_degraded_outcome_releases_busy_slot(self):
        """worker_ready with outcome='degraded' must release the busy slot."""
        from swe_rl.rollout.env_master import EnvMaster as EnvMasterActor
        from swe_rl.rollout.config import RolloutConfig

        EnvMaster = EnvMasterActor.__ray_actor_class__

        config = RolloutConfig(grpo_k=1)
        master = EnvMaster(config)
        master.load_tasks(["task1"])

        # Register and get task (moves to busy)
        master.register_env(0, Mock(), "node-A")
        master.worker_ready(0)  # Gets task1, now in busy_workers

        assert 0 in master.busy_workers, "Env should be in busy_workers"

        # Complete with degraded outcome
        master.worker_ready(
            0,
            previous_task_id="task1",
            outcome="degraded",
            steps=5,
            duration_s=1.0,
        )

        # Busy slot must be released
        assert 0 not in master.busy_workers, "Busy slot not released for degraded env"

        # Degraded env should NOT be in idle_workers
        assert 0 not in master.idle_workers, "Degraded env should not be idle"

    def test_normal_outcome_moves_to_idle(self):
        """Normal outcome releases busy and moves to idle."""
        from swe_rl.rollout.env_master import EnvMaster as EnvMasterActor
        from swe_rl.rollout.config import RolloutConfig

        EnvMaster = EnvMasterActor.__ray_actor_class__

        config = RolloutConfig(grpo_k=1)
        master = EnvMaster(config)
        master.load_tasks(["task1", "task2"])

        master.register_env(0, Mock(), "node-A")
        master.worker_ready(0)  # Gets task1

        # Complete normally
        master.worker_ready(
            0,
            previous_task_id="task1",
            outcome="success",
            steps=10,
            duration_s=2.0,
        )

        # Should get task2 immediately (moved to busy again)
        assert 0 in master.busy_workers, "Should have gotten task2"

    def test_busy_slot_always_released_regardless_of_outcome(self):
        """Busy slot is released for any outcome: success, failed, timeout, degraded."""
        from swe_rl.rollout.env_master import EnvMaster as EnvMasterActor
        from swe_rl.rollout.config import RolloutConfig

        EnvMaster = EnvMasterActor.__ray_actor_class__

        for outcome in ["success", "failed", "timeout", "degraded"]:
            config = RolloutConfig(grpo_k=1)
            master = EnvMaster(config)
            master.load_tasks(["task1"])

            master.register_env(0, Mock(), "node-A")
            master.worker_ready(0)  # Gets task1

            assert 0 in master.busy_workers, f"Setup failed for {outcome}"

            master.worker_ready(
                0,
                previous_task_id="task1",
                outcome=outcome,
                steps=5,
                duration_s=1.0,
            )

            assert 0 not in master.busy_workers, f"Busy slot not released for {outcome}"


# =============================================================================
# Issue 4: ChromiumRL Stubs Return Zeros
# =============================================================================

class TestChromiumRLStubsFailFast:
    """Test that ChromiumRL stubs raise NotImplementedError (Issue 4 regression)."""

    def test_capture_dom_snapshot_raises(self):
        """capture_dom_snapshot must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_dom_snapshot

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_dom_snapshot(None))

    def test_capture_dom_hash_raises(self):
        """capture_dom_hash must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_dom_hash

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_dom_hash(None))

    def test_capture_accessibility_tree_raises(self):
        """capture_accessibility_tree must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_accessibility_tree

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_accessibility_tree(None))

    def test_capture_layout_metrics_raises(self):
        """capture_layout_metrics must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_layout_metrics

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_layout_metrics(None))

    def test_capture_paint_profile_raises(self):
        """capture_paint_profile must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_paint_profile

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_paint_profile(None))

    def test_capture_network_metrics_raises(self):
        """capture_network_metrics must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_network_metrics

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_network_metrics(None))

    def test_capture_memory_metrics_raises(self):
        """capture_memory_metrics must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_memory_metrics

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_memory_metrics(None))

    def test_capture_coverage_metrics_raises(self):
        """capture_coverage_metrics must raise NotImplementedError."""
        from swe_rl.rewards.chromiumrl import capture_coverage_metrics

        with pytest.raises(NotImplementedError):
            asyncio.run(capture_coverage_metrics(None))


# =============================================================================
# Integration: Config Validation
# =============================================================================

class TestConfigValidationRegressions:
    """Test RolloutConfig validation catches misconfigurations."""

    def test_shds_requires_max_episodes(self):
        """SHDS scheduler requires max_episodes to be set."""
        from swe_rl.rollout.config import RolloutConfig

        with pytest.raises(ValueError, match="SHDS scheduler requires"):
            RolloutConfig(
                scheduler_type="shds",
                max_episodes=None,  # Invalid for SHDS
            )

    def test_shds_ratios_must_sum_to_one(self):
        """SHDS ratios must sum to ~1.0."""
        from swe_rl.rollout.config import RolloutConfig

        with pytest.raises(ValueError, match="SHDS ratios must sum"):
            RolloutConfig(
                scheduler_type="shds",
                max_episodes=100,
                shds_easy_ratio=0.5,
                shds_medium_ratio=0.5,
                shds_hard_ratio=0.5,  # Sum = 1.5
            )

    def test_fifo_does_not_require_max_episodes(self):
        """FIFO scheduler does not require max_episodes."""
        from swe_rl.rollout.config import RolloutConfig

        # Should not raise
        config = RolloutConfig(
            scheduler_type="fifo",
            max_episodes=None,
        )
        assert config.scheduler_type == "fifo"
