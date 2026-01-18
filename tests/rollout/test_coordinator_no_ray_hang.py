"""Regression tests to prevent Ray auto-init hangs in unit tests.

Issue: test_coordinator.py tests hung indefinitely because the fixture only
mocked _init_ray() but not _start_ray_mode() and stop(), which make actual
Ray API calls that trigger Ray's auto-init feature.

Root Cause:
- Ray auto-init tries to connect to RAY_ADDRESS (ray-head:6379 in Docker)
- No Ray head runs during unit tests
- Each Ray API call waits 45 seconds to timeout
- Tests appear to hang silently

These tests verify that:
1. Coordinator unit tests complete quickly (no Ray auto-init)
2. Mocking is complete (all Ray API entry points covered)
3. Environment doesn't leak Ray connections

See README.md "Learning 28" for full root cause analysis.
"""

import os
import signal
import threading
import time
from unittest.mock import patch, Mock, AsyncMock

import pytest


class TimeoutError(Exception):
    """Raised when a test takes too long."""
    pass


def timeout_handler(signum, frame):
    raise TimeoutError("Test timed out - likely Ray auto-init hang!")


class TestNoRayAutoInit:
    """Verify unit tests don't trigger Ray auto-init."""

    def test_coordinator_start_completes_quickly(self):
        """coordinator.start() should complete in < 5 seconds without Ray.

        If this test times out, the fixture is not properly mocking Ray APIs.
        """
        # Import here to trigger any module-level Ray usage
        from swe_rl.rollout.config import RolloutConfig
        from swe_rl.rollout.coordinator import RolloutCoordinator
        from swe_rl.rollout.env_actor import EnvActor
        from swe_rl.rollout.env_master import EnvMaster
        from swe_rl.rollout.inference_router import InferenceRouter
        from swe_rl.rollout.trainer_actor import TrainerActor

        # Get underlying classes
        EnvActorClass = EnvActor.__ray_actor_class__
        EnvMasterClass = EnvMaster.__ray_actor_class__
        InferenceRouterClass = InferenceRouter.__ray_actor_class__
        TrainerActorClass = TrainerActor.__ray_actor_class__

        # Mock all Ray entry points
        async def mock_connect_cdp(self):
            pass

        def mock_init_ray(self):
            self._ray_initialized = False

        def mock_router_start(self):
            self._running = True

        def mock_start_ray_mode(self, task_list, task_payloads, nodes):
            self.master = EnvMasterClass(self.config)
            self.master.load_tasks(task_list, task_payloads)
            self.trainer = TrainerActorClass(self.config)
            env_id = 0
            for node in nodes:
                node_id = node.node_id
                self.node_to_envs[node_id] = []
                backend = Mock()
                backend.infer = AsyncMock(return_value=[])
                self.backends[node_id] = backend
                router = InferenceRouterClass(backend, self.config)
                self.routers[node_id] = router
                for _ in range(self.config.workers_per_node):
                    env_actor = EnvActorClass(
                        env_id=env_id,
                        config=self.config,
                        master_handle=None,
                        trainer_handle=None,
                    )
                    self.env_actors[env_id] = env_actor
                    self.node_to_envs[node_id].append(env_id)
                    env_id += 1
            self.metrics.total_envs = env_id

        def mock_stop(self):
            if not self._started:
                return
            for router in self.routers.values():
                router.stop()
            self._started = False

        # Set 5 second timeout - if Ray auto-init triggers, it takes 45+ seconds
        start_time = time.time()

        with patch.object(EnvActorClass, '_connect_cdp', mock_connect_cdp):
            with patch.object(RolloutCoordinator, '_init_ray', mock_init_ray):
                with patch.object(RolloutCoordinator, '_start_ray_mode', mock_start_ray_mode):
                    with patch.object(RolloutCoordinator, 'stop', mock_stop):
                        with patch.object(InferenceRouterClass, 'start', mock_router_start):
                            config = RolloutConfig(workers_per_node=2)
                            coordinator = RolloutCoordinator(config)

                            # This should complete instantly with proper mocking
                            coordinator.start(["task1", "task2"])

                            assert coordinator._started
                            assert len(coordinator.env_actors) == 2

                            coordinator.stop()
                            assert not coordinator._started

        elapsed = time.time() - start_time

        # If this takes > 5 seconds, Ray auto-init likely triggered
        assert elapsed < 5.0, (
            f"coordinator.start() took {elapsed:.1f}s - "
            f"Ray auto-init likely triggered! Check mocking is complete."
        )

    def test_no_ray_import_side_effects(self):
        """Importing coordinator shouldn't trigger Ray connection.

        Ray should only connect when explicitly initialized, not on import.
        """
        start_time = time.time()

        # Import should be fast
        from swe_rl.rollout.coordinator import RolloutCoordinator
        from swe_rl.rollout.config import RolloutConfig

        elapsed = time.time() - start_time

        assert elapsed < 2.0, (
            f"Import took {elapsed:.1f}s - "
            f"Ray may be connecting on import!"
        )

    def test_ray_address_env_var_present(self):
        """Verify RAY_ADDRESS is set (the trap that causes hangs).

        This test documents WHY the mocking is needed - RAY_ADDRESS is set
        in Docker, so any unmocked Ray call will try to connect.
        """
        ray_address = os.environ.get("RAY_ADDRESS")

        # This test is informational - it passes either way but documents the issue
        if ray_address:
            # In Docker environment - mocking is critical!
            assert "ray-head" in ray_address or "6379" in ray_address, (
                f"RAY_ADDRESS={ray_address} - unexpected format"
            )
        # If RAY_ADDRESS is not set, we're likely not in Docker


class TestMockingCompleteness:
    """Verify all Ray API entry points are mockable."""

    def test_start_ray_mode_is_separate_method(self):
        """_start_ray_mode should be a separate method for mockability."""
        from swe_rl.rollout.coordinator import RolloutCoordinator

        assert hasattr(RolloutCoordinator, '_start_ray_mode'), (
            "_start_ray_mode method missing - Ray calls may be inline in start()"
        )

    def test_stop_is_separate_method(self):
        """stop() should be a separate method for mockability."""
        from swe_rl.rollout.coordinator import RolloutCoordinator

        assert hasattr(RolloutCoordinator, 'stop'), (
            "stop method missing"
        )

    def test_init_ray_is_separate_method(self):
        """_init_ray should be a separate method for mockability."""
        from swe_rl.rollout.coordinator import RolloutCoordinator

        assert hasattr(RolloutCoordinator, '_init_ray'), (
            "_init_ray method missing - Ray init may be inline"
        )


class TestRegressionPrevention:
    """Meta-tests to ensure test infrastructure catches hangs."""

    def test_coordinator_test_file_has_proper_mocking(self):
        """Verify test_coordinator.py has complete Ray mocking in fixture."""
        import ast
        from pathlib import Path

        test_file = Path(__file__).parent / "test_coordinator.py"
        assert test_file.exists(), "test_coordinator.py not found"

        content = test_file.read_text()

        # Check for critical mocks
        assert "_start_ray_mode" in content, (
            "test_coordinator.py missing _start_ray_mode mock - "
            "tests will hang on Ray auto-init!"
        )

        assert "mock_stop" in content or "'stop'" in content, (
            "test_coordinator.py missing stop() mock - "
            "tests will hang on ray.kill() calls!"
        )

        assert "_init_ray" in content, (
            "test_coordinator.py missing _init_ray mock"
        )

    def test_all_coordinator_tests_exist(self):
        """Verify coordinator tests are present and countable."""
        from pathlib import Path

        test_file = Path(__file__).parent / "test_coordinator.py"
        content = test_file.read_text()

        # Count test methods
        test_count = content.count("def test_")

        # Should have many tests (was 31+ before fixes)
        assert test_count >= 25, (
            f"Only {test_count} tests in test_coordinator.py - "
            f"tests may have been accidentally deleted"
        )
