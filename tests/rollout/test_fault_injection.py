"""
Fault Injection Tests (Test 5 from Validation Framework)

Goal: Prove recovery works under real-world failures.

These tests inject failures and verify the system recovers correctly:
1. CDP disconnect - actor should retry and eventually enter DEGRADED
2. Backend timeout - should return NOOP fallback
3. Action delay - should NOT block other environments
4. Multiple failures - should handle cascading issues

If the system doesn't recover gracefully, it will crash in production
when browsers inevitably become unresponsive.
"""

import asyncio
import time
from unittest.mock import Mock, AsyncMock, patch, MagicMock
import pytest

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.env_actor import EnvActorBase, EnvState, EnvMetrics
from w8_rl.rollout.messages import ActionReady, ActionSpec, ActionType


# =============================================================================
# Test Fixtures
# =============================================================================

def create_actor(env_id: int = 0, **kwargs) -> EnvActorBase:
    """Create test EnvActorBase with configurable settings."""
    config_kwargs = {
        'cdp_url': 'http://localhost:9224',
        'cdp_disconnect_threshold': 3,
        'action_timeout_s': 5.0,
    }
    config_kwargs.update(kwargs)
    config = RolloutConfig(**config_kwargs)
    actor = EnvActorBase(env_id=env_id, config=config)
    # Initialize action_queue (normally done in async _run())
    actor.action_queue = asyncio.Queue()
    return actor


def create_action(env_id: int, epoch: int, step_id: int,
                  action_type: ActionType = ActionType.NOOP) -> ActionReady:
    """Create test ActionReady."""
    return ActionReady(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        action=ActionSpec(type=action_type),
    )


# =============================================================================
# CDP Disconnect Tests
# =============================================================================

class TestCDPDisconnect:
    """Tests for CDP disconnect handling and recovery."""

    @pytest.mark.asyncio
    async def test_disconnect_increments_counter(self):
        """Single CDP disconnect should increment counter."""
        actor = create_actor(cdp_disconnect_threshold=5)
        initial_count = actor.cdp_disconnect_count

        await actor._handle_cdp_disconnect()

        assert actor.cdp_disconnect_count == initial_count + 1
        assert actor.metrics.cdp_disconnects == 1

    @pytest.mark.asyncio
    async def test_below_threshold_attempts_recovery(self):
        """Disconnects below threshold should attempt recovery."""
        actor = create_actor(cdp_disconnect_threshold=5)
        actor.cdp_disconnect_count = 0

        # Mock the reset to succeed
        actor._reset_environment = AsyncMock()
        actor._produce_observation = AsyncMock()

        await actor._handle_cdp_disconnect()

        # Should have attempted recovery
        assert actor.cdp_disconnect_count == 1
        assert actor.state != EnvState.DEGRADED

    @pytest.mark.asyncio
    async def test_at_threshold_enters_degraded(self):
        """Reaching disconnect threshold should enter DEGRADED then terminate."""
        actor = create_actor(cdp_disconnect_threshold=3)
        actor.cdp_disconnect_count = 2  # One more will hit threshold

        await actor._handle_cdp_disconnect()

        # State transitions: DEGRADED -> TERMINATING (via _terminate())
        # Final state should be TERMINATING after degraded episode terminates
        assert actor.state == EnvState.TERMINATING
        assert actor.cdp_disconnect_count == 3

    @pytest.mark.asyncio
    async def test_degraded_state_terminates_episode(self):
        """DEGRADED state should terminate current episode cleanly."""
        actor = create_actor(cdp_disconnect_threshold=2)
        actor.cdp_disconnect_count = 1
        actor.current_task_id = "test_task"
        actor.transitions = [{"step_id": 0}]  # Has data

        # Track termination
        termination_called = False
        original_terminate = actor._terminate

        async def mock_terminate(reason, details=""):
            nonlocal termination_called
            termination_called = True
            # Don't call original to avoid side effects

        actor._terminate = mock_terminate

        await actor._handle_cdp_disconnect()

        assert termination_called, "Episode should be terminated on DEGRADED"

    @pytest.mark.asyncio
    async def test_inject_cdp_disconnect(self):
        """inject_cdp_disconnect should trigger disconnect handler."""
        actor = create_actor(cdp_disconnect_threshold=5)
        initial_count = actor.cdp_disconnect_count

        # Inject disconnect
        actor.inject_cdp_disconnect()

        # Give async task time to run
        await asyncio.sleep(0.1)

        assert actor.cdp_disconnect_count > initial_count


class TestCDPRecovery:
    """Tests for CDP recovery behavior."""

    @pytest.mark.asyncio
    async def test_recovery_reconnects_cdp(self):
        """Recovery should attempt to reconnect CDP."""
        actor = create_actor(cdp_disconnect_threshold=5)

        # Mock CDP methods
        mock_cdp = MagicMock()
        mock_cdp.close = AsyncMock()
        actor._cdp = mock_cdp
        actor._connect_cdp = AsyncMock()

        with patch(
            "w8_rl.rollout.env_actor.userspace_reset_environment",
            new_callable=AsyncMock,
            return_value=(True, Mock(reset_time_ms=10, cdp_reconnect_attempts=1,
                                     userspace_reboot_success=True, app_reset_fallback=False)),
        ):
            await actor._reset_environment()

        # Should have closed existing CDP and reconnected
        # Note: _reset_environment now sets _cdp = None after close
        mock_cdp.close.assert_called_once()
        actor._connect_cdp.assert_called_once()

    @pytest.mark.asyncio
    async def test_failed_recovery_enters_degraded(self):
        """If recovery fails, should enter DEGRADED."""
        actor = create_actor(cdp_disconnect_threshold=5)
        actor.cdp_disconnect_count = 0

        # Mock reset to fail
        actor._reset_environment = AsyncMock(side_effect=Exception("Connection refused"))
        actor._terminate = AsyncMock()

        await actor._handle_cdp_disconnect()

        assert actor.state == EnvState.DEGRADED
        actor._terminate.assert_called()


# =============================================================================
# Action Delay Tests
# =============================================================================

class TestActionDelay:
    """Tests for injected action delays."""

    def test_inject_action_delay_sets_attribute(self):
        """inject_action_delay should set delay attribute."""
        actor = create_actor()

        actor.inject_action_delay(5.0)

        assert hasattr(actor, '_injected_action_delay_s')
        assert actor._injected_action_delay_s == 5.0

    def test_inject_action_delay_zero_disables(self):
        """inject_action_delay(0) should disable delay."""
        actor = create_actor()
        actor.inject_action_delay(5.0)

        actor.inject_action_delay(0.0)

        assert actor._injected_action_delay_s == 0.0

    @pytest.mark.asyncio
    async def test_delay_is_applied_during_action(self):
        """Injected delay should actually delay action execution."""
        actor = create_actor()
        actor.state = EnvState.WAITING_ACTION
        actor.epoch = 1
        actor.step_id = 0

        # Mock CDP methods to avoid real connections
        actor._apply_action = AsyncMock(return_value={
            'reward': 0.0,
            'signals': {},
            'screenshot_path': '/tmp/test.webp',
            'url': 'http://test',
        })
        actor._record_transition = Mock()
        actor._produce_observation = AsyncMock()

        # Inject 0.5 second delay
        actor.inject_action_delay(0.5)

        action = create_action(env_id=0, epoch=1, step_id=0)

        start = time.monotonic()
        await actor._execute_action(action)
        elapsed = time.monotonic() - start

        # Should have taken at least 0.5 seconds
        assert elapsed >= 0.4, f"Expected >= 0.4s delay, got {elapsed:.2f}s"


# =============================================================================
# Backend Timeout Tests
# =============================================================================

class TestBackendTimeout:
    """Tests for backend timeout handling."""

    @pytest.mark.asyncio
    async def test_action_timeout_terminates_episode(self):
        """Action timeout should terminate episode cleanly."""
        actor = create_actor(action_timeout_s=0.1)  # Very short timeout
        actor.state = EnvState.WAITING_ACTION
        actor.epoch = 1
        actor.step_id = 0
        actor._running = True

        # Don't send any action - should timeout
        # Mock terminate to track call
        terminate_called = False
        original_terminate = actor._terminate

        async def mock_terminate(reason, details=""):
            nonlocal terminate_called
            terminate_called = True
            # Must stop the loop - real _terminate sets state to READY,
            # but loop only exits on DEGRADED or _running=False
            actor._running = False

        actor._terminate = mock_terminate

        # Run episode loop briefly
        try:
            await asyncio.wait_for(actor._episode_loop(), timeout=0.5)
        except asyncio.TimeoutError:
            pass

        # Should have timed out and called terminate
        assert actor.metrics.action_timeouts >= 1 or terminate_called


# =============================================================================
# Metrics Under Failure Tests
# =============================================================================

class TestMetricsUnderFailure:
    """Tests that metrics are correctly tracked during failures."""

    def test_stale_action_metric(self):
        """Stale actions should be counted in metrics."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 0

        # Send action with old epoch
        action = create_action(env_id=0, epoch=4, step_id=0)
        actor.receive_action(action)

        assert actor.metrics.stale_actions == 1

    def test_out_of_order_action_metric(self):
        """Out-of-order actions should be counted."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 3

        # Send action with wrong step
        action = create_action(env_id=0, epoch=5, step_id=2)
        actor.receive_action(action)

        assert actor.metrics.out_of_order_actions == 1

    def test_duplicate_action_metric(self):
        """Duplicate actions should be counted."""
        actor = create_actor()
        actor.epoch = 1
        actor.step_id = 0
        actor.action_received_for_step = False

        action = create_action(env_id=0, epoch=1, step_id=0)

        # First delivery
        actor.receive_action(action)
        actor.action_queue.get_nowait()

        # Second delivery (duplicate)
        actor.receive_action(action)

        assert actor.metrics.duplicate_actions == 1

    @pytest.mark.asyncio
    async def test_cdp_disconnect_metric(self):
        """CDP disconnects should be counted."""
        actor = create_actor(cdp_disconnect_threshold=10)

        # Simulate multiple disconnects
        for _ in range(3):
            await actor._handle_cdp_disconnect()

        assert actor.metrics.cdp_disconnects == 3


# =============================================================================
# State Transition Under Failure Tests
# =============================================================================

class TestStateTransitionsUnderFailure:
    """Tests for correct state transitions during failures."""

    def test_state_preserved_on_valid_action(self):
        """Valid action should not corrupt state."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 3
        actor.state = EnvState.WAITING_ACTION
        actor.action_received_for_step = False

        action = create_action(env_id=0, epoch=5, step_id=3)
        actor.receive_action(action)

        # State should be unchanged (receive_action doesn't change state)
        assert actor.state == EnvState.WAITING_ACTION

    def test_state_preserved_on_invalid_action(self):
        """Invalid action should not corrupt state."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 3
        actor.state = EnvState.WAITING_ACTION

        action = create_action(env_id=0, epoch=4, step_id=0)  # Invalid
        actor.receive_action(action)

        # State should still be WAITING_ACTION
        assert actor.state == EnvState.WAITING_ACTION


# =============================================================================
# Integration Tests (require full infrastructure)
# =============================================================================

@pytest.mark.integration
class TestFaultInjectionIntegration:
    """
    Integration tests for fault injection with real infrastructure.

    These tests require:
    - Android emulator running
    - CDP accessible

    Run with: pytest -m integration tests/rollout/test_fault_injection.py
    """

    @pytest.mark.skip(reason="Requires full infrastructure - run manually")
    async def test_cdp_disconnect_recovery_mttr(self):
        """
        Measure Mean Time To Recovery (MTTR) after CDP disconnect.

        Pass criteria: MTTR < 30 seconds
        """
        from w8_rl.rollout.coordinator import RolloutCoordinator

        config = RolloutConfig(
            workers_per_node=1,
            cdp_disconnect_threshold=3,
        )
        coordinator = RolloutCoordinator(config)
        coordinator.start(["canary_click"])

        # Wait for first step
        await asyncio.sleep(5)

        # Inject CDP disconnect
        start_time = time.monotonic()
        coordinator.inject_cdp_disconnect(env_id=0)

        # Wait for recovery or degraded
        max_wait = 60
        recovered = False
        while time.monotonic() - start_time < max_wait:
            stats = coordinator.get_env_stats(0)
            if stats and stats.get('state') not in ('DEGRADED',):
                recovered = True
                break
            await asyncio.sleep(1)

        mttr = time.monotonic() - start_time

        coordinator.stop()

        assert recovered, f"Environment did not recover within {max_wait}s"
        assert mttr < 30, f"MTTR {mttr:.1f}s exceeds 30s target"

    @pytest.mark.skip(reason="Requires full infrastructure - run manually")
    async def test_backend_timeout_returns_noop(self):
        """
        Verify backend timeout returns NOOP fallback.

        Pass criteria: System continues running after timeout
        """
        # TODO: Implement with real coordinator
        pass

    @pytest.mark.skip(reason="Requires full infrastructure - run manually")
    async def test_degraded_threshold_clean_termination(self):
        """
        Verify 3 CDP disconnects triggers DEGRADED and clean termination.

        Pass criteria:
        - State becomes DEGRADED after 3 disconnects
        - Episode terminates cleanly
        - Trajectory chunk is emitted
        """
        # TODO: Implement with real coordinator
        pass
