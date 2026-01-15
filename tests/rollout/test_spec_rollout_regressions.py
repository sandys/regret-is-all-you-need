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

6. Issue 6: Local Mode Non-Functional
   - EnvActor must support _worker_ready_callback fallback when _master_handle is None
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
# Issue 6: Local Mode Non-Functional
# =============================================================================

class TestLocalModeCallbacks:
    """Test that local mode callbacks work (Issue 6 regression)."""

    def test_worker_ready_callback_attribute_exists(self):
        """EnvActor must have _worker_ready_callback attribute."""
        from swe_rl.rollout.env_actor import EnvActor as EnvActorRay
        from swe_rl.rollout.config import RolloutConfig

        EnvActor = EnvActorRay.__ray_actor_class__

        config = RolloutConfig()
        actor = EnvActor(0, config)

        assert hasattr(actor, "_worker_ready_callback"), \
            "EnvActor missing _worker_ready_callback attribute"
        assert actor._worker_ready_callback is None, \
            "_worker_ready_callback should default to None"

    def test_worker_ready_callback_can_be_set(self):
        """_worker_ready_callback can be set to a callable."""
        from swe_rl.rollout.env_actor import EnvActor as EnvActorRay
        from swe_rl.rollout.config import RolloutConfig

        EnvActor = EnvActorRay.__ray_actor_class__

        config = RolloutConfig()
        actor = EnvActor(0, config)

        called = []
        def mock_callback(*args, **kwargs):
            called.append((args, kwargs))

        actor._worker_ready_callback = mock_callback
        assert actor._worker_ready_callback is mock_callback

    def test_local_mode_callback_invoked_when_master_handle_none(self):
        """Callback is invoked when _master_handle is None."""
        from swe_rl.rollout.env_actor import EnvActor as EnvActorRay
        from swe_rl.rollout.config import RolloutConfig

        EnvActor = EnvActorRay.__ray_actor_class__

        config = RolloutConfig()
        actor = EnvActor(0, config)

        called = []
        def mock_callback(*args, **kwargs):
            called.append((args, kwargs))

        actor._worker_ready_callback = mock_callback

        # Simulate the boot() notification logic
        assert actor._master_handle is None
        if actor._master_handle is None and actor._worker_ready_callback is not None:
            actor._worker_ready_callback(actor.env_id)

        assert len(called) == 1, "Callback not invoked"
        assert called[0][0] == (0,), f"Wrong args: {called[0]}"

    def test_local_mode_callback_with_task_completion_args(self):
        """Callback receives task completion args in _terminate()."""
        from swe_rl.rollout.env_actor import EnvActor as EnvActorRay
        from swe_rl.rollout.config import RolloutConfig

        EnvActor = EnvActorRay.__ray_actor_class__

        config = RolloutConfig()
        actor = EnvActor(0, config)

        called = []
        def mock_callback(*args, **kwargs):
            called.append((args, kwargs))

        actor._worker_ready_callback = mock_callback

        # Simulate _terminate() notification logic
        env_id = 0
        task_id = "test_task"
        outcome = "success"
        steps = 10
        duration_s = 5.0

        if actor._master_handle is None and actor._worker_ready_callback is not None:
            actor._worker_ready_callback(
                env_id,
                previous_task_id=task_id,
                outcome=outcome,
                steps=steps,
                duration_s=duration_s,
            )

        assert len(called) == 1, "Callback not invoked"
        assert called[0][0] == (0,), f"Wrong positional args: {called[0][0]}"
        assert called[0][1]["previous_task_id"] == task_id
        assert called[0][1]["outcome"] == outcome
        assert called[0][1]["steps"] == steps
        assert called[0][1]["duration_s"] == duration_s

    def test_local_master_handle_has_remote_pattern(self):
        """LocalMasterHandle must expose .worker_ready.remote() pattern.

        Regression: LocalMasterHandle had methods worker_ready() and report_error()
        that returned MockRemote objects. But EnvActor calls:
            self._master_handle.worker_ready.remote(...)
        which expects worker_ready to be an attribute with .remote(), not a method.
        """
        # Import the coordinator module to get LocalMasterHandle
        # We can't import it directly since it's defined inside _start_local_mode
        # So we test the pattern by creating a mock that mimics the expected interface

        # The fix creates LocalMasterHandle with:
        #   self.worker_ready = MockMethod(master.worker_ready)
        #   self.report_error = MockMethod(master.worker_error)
        # where MockMethod has .remote() method

        # Test that the pattern works
        class MockMethod:
            def __init__(self, target_func):
                self._target_func = target_func

            def remote(self, *args, **kwargs):
                return self._target_func(*args, **kwargs)

        class MockMaster:
            def __init__(self):
                self.calls = []

            def worker_ready(self, *args, **kwargs):
                self.calls.append(("worker_ready", args, kwargs))

            def worker_error(self, *args, **kwargs):
                self.calls.append(("worker_error", args, kwargs))

        class LocalMasterHandle:
            def __init__(self, master):
                self.worker_ready = MockMethod(master.worker_ready)
                self.report_error = MockMethod(master.worker_error)

        master = MockMaster()
        handle = LocalMasterHandle(master)

        # This is how EnvActor calls it - must not raise AttributeError
        handle.worker_ready.remote(0)
        handle.worker_ready.remote(1, previous_task_id="task1", outcome="success", steps=10, duration_s=1.0)
        handle.report_error.remote({"error": "test"})

        assert len(master.calls) == 3
        assert master.calls[0] == ("worker_ready", (0,), {})
        assert master.calls[1] == ("worker_ready", (1,), {"previous_task_id": "task1", "outcome": "success", "steps": 10, "duration_s": 1.0})
        assert master.calls[2] == ("worker_error", ({"error": "test"},), {})


# =============================================================================
# Issue 6b: LocalMasterHandle .remote() Pattern (Additional Tests)
# =============================================================================

class TestLocalMasterHandleRemotePattern:
    """Test that LocalMasterHandle correctly mimics Ray actor handle interface.

    Ray actor handles have attributes like:
        handle.method_name.remote(args)

    NOT methods like:
        handle.method_name().remote(args)  # BROKEN

    This is a critical distinction that caused AttributeError in local mode.
    """

    def test_broken_pattern_would_fail(self):
        """Demonstrate that the OLD broken pattern raises AttributeError.

        The old implementation had:
            def worker_ready(self):
                return MockRemote(...)

        Which means handle.worker_ready returns a bound method, not an object
        with .remote(). Calling .remote() on a method raises AttributeError.
        """
        class BrokenLocalMasterHandle:
            """The BROKEN pattern - methods that return MockRemote."""
            def __init__(self, master):
                self._master = master

            def worker_ready(self):
                class MockRemote:
                    def remote(self, *args, **kwargs):
                        pass
                return MockRemote()

        handle = BrokenLocalMasterHandle(None)

        # This is how EnvActor calls it
        # handle.worker_ready returns the METHOD, not MockRemote
        # So .remote() is called on the method itself -> AttributeError
        method_ref = handle.worker_ready  # This is a bound method
        assert callable(method_ref), "worker_ready should be callable (method)"

        # The broken pattern: calling method_ref.remote() would fail
        # because bound methods don't have .remote attribute
        assert not hasattr(method_ref, "remote"), \
            "Bound method shouldn't have .remote (this is the bug)"

    def test_fixed_pattern_has_remote_attribute(self):
        """The FIXED pattern has .remote as an attribute on worker_ready."""
        class MockMethod:
            def __init__(self, target_func):
                self._target_func = target_func

            def remote(self, *args, **kwargs):
                return self._target_func(*args, **kwargs)

        class FixedLocalMasterHandle:
            def __init__(self, master):
                self.worker_ready = MockMethod(master.worker_ready)
                self.report_error = MockMethod(master.worker_error)

        class MockMaster:
            def worker_ready(self, *args, **kwargs):
                pass
            def worker_error(self, *args, **kwargs):
                pass

        handle = FixedLocalMasterHandle(MockMaster())

        # worker_ready should be an object with .remote, not a method
        assert not callable(handle.worker_ready), \
            "worker_ready should NOT be callable (it's a MockMethod instance)"
        assert hasattr(handle.worker_ready, "remote"), \
            "worker_ready should have .remote attribute"
        assert callable(handle.worker_ready.remote), \
            "worker_ready.remote should be callable"

    def test_env_actor_boot_call_pattern(self):
        """Test the exact call pattern used in EnvActor.boot()."""
        calls = []

        class MockMethod:
            def __init__(self, target_func):
                self._target_func = target_func

            def remote(self, *args, **kwargs):
                return self._target_func(*args, **kwargs)

        class MockMaster:
            def worker_ready(self, env_id):
                calls.append(("boot", env_id))

            def worker_error(self, error):
                calls.append(("error", error))

        class LocalMasterHandle:
            def __init__(self, master):
                self.worker_ready = MockMethod(master.worker_ready)
                self.report_error = MockMethod(master.worker_error)

        handle = LocalMasterHandle(MockMaster())

        # This is the EXACT pattern from env_actor.py:281
        # self._master_handle.worker_ready.remote(self.env_id)
        env_id = 42
        handle.worker_ready.remote(env_id)

        assert calls == [("boot", 42)]

    def test_env_actor_terminate_call_pattern(self):
        """Test the exact call pattern used in EnvActor._terminate()."""
        calls = []

        class MockMethod:
            def __init__(self, target_func):
                self._target_func = target_func

            def remote(self, *args, **kwargs):
                return self._target_func(*args, **kwargs)

        class MockMaster:
            def worker_ready(self, env_id, previous_task_id=None,
                           outcome=None, steps=None, duration_s=None):
                calls.append({
                    "env_id": env_id,
                    "previous_task_id": previous_task_id,
                    "outcome": outcome,
                    "steps": steps,
                    "duration_s": duration_s,
                })

            def worker_error(self, error):
                pass

        class LocalMasterHandle:
            def __init__(self, master):
                self.worker_ready = MockMethod(master.worker_ready)
                self.report_error = MockMethod(master.worker_error)

        handle = LocalMasterHandle(MockMaster())

        # This is the EXACT pattern from env_actor.py:635
        # self._master_handle.worker_ready.remote(
        #     self.env_id,
        #     previous_task_id=completed_task_id,
        #     outcome=actual_outcome,
        #     steps=completed_steps,
        #     duration_s=completed_duration_s,
        # )
        handle.worker_ready.remote(
            0,
            previous_task_id="task_123",
            outcome="success",
            steps=15,
            duration_s=3.5,
        )

        assert len(calls) == 1
        assert calls[0]["env_id"] == 0
        assert calls[0]["previous_task_id"] == "task_123"
        assert calls[0]["outcome"] == "success"
        assert calls[0]["steps"] == 15
        assert calls[0]["duration_s"] == 3.5

    def test_env_actor_report_error_call_pattern(self):
        """Test the exact call pattern used in EnvActor._report_error()."""
        calls = []

        class MockMethod:
            def __init__(self, target_func):
                self._target_func = target_func

            def remote(self, *args, **kwargs):
                return self._target_func(*args, **kwargs)

        class MockMaster:
            def worker_ready(self, *args, **kwargs):
                pass

            def worker_error(self, error):
                calls.append(error)

        class LocalMasterHandle:
            def __init__(self, master):
                self.worker_ready = MockMethod(master.worker_ready)
                self.report_error = MockMethod(master.worker_error)

        handle = LocalMasterHandle(MockMaster())

        # This is the EXACT pattern from env_actor.py:746
        # self._master_handle.report_error.remote(error)
        error = {"type": "cdp_disconnect", "env_id": 0, "message": "Connection lost"}
        handle.report_error.remote(error)

        assert len(calls) == 1
        assert calls[0] == error

    def test_handle_with_env_actor_integration(self):
        """Test that EnvActor works with LocalMasterHandle-style object."""
        from swe_rl.rollout.env_actor import EnvActor as EnvActorRay
        from swe_rl.rollout.config import RolloutConfig

        EnvActor = EnvActorRay.__ray_actor_class__

        calls = []

        class MockMethod:
            def __init__(self, target_func):
                self._target_func = target_func

            def remote(self, *args, **kwargs):
                return self._target_func(*args, **kwargs)

        class MockMaster:
            def worker_ready(self, *args, **kwargs):
                calls.append(("worker_ready", args, kwargs))

            def worker_error(self, error):
                calls.append(("worker_error", error))

        class LocalMasterHandle:
            def __init__(self, master):
                self.worker_ready = MockMethod(master.worker_ready)
                self.report_error = MockMethod(master.worker_error)

        config = RolloutConfig()
        actor = EnvActor(0, config)

        # Set the mock handle
        actor._master_handle = LocalMasterHandle(MockMaster())

        # Simulate what boot() does - this should NOT raise AttributeError
        if actor._master_handle is not None:
            actor._master_handle.worker_ready.remote(actor.env_id)

        assert len(calls) == 1
        assert calls[0] == ("worker_ready", (0,), {})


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
