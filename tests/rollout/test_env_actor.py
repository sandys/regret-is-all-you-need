"""Unit tests for EnvActor state machine."""

import asyncio
from unittest.mock import Mock, AsyncMock, patch
import pytest

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.env_actor import EnvState, EnvActorBase, EnvMetrics
from w8_rl.rollout.messages import ActionReady, ActionSpec, ActionType


# Fixture to mock CDP connection for tests that call boot() or other methods
@pytest.fixture
def mock_cdp():
    """Mock CDP connection to avoid requiring actual emulator."""
    async def mock_connect_cdp(self):
        pass

    with patch.object(EnvActorBase, '_connect_cdp', mock_connect_cdp):
        yield


def create_actor(env_id=0, **kwargs):
    """Create test EnvActorBase for direct instantiation without Ray."""
    config = RolloutConfig(**kwargs)
    actor = EnvActorBase(env_id=env_id, config=config)
    # Initialize action_queue which is normally created in boot()
    actor.action_queue = asyncio.Queue()
    return actor


def create_action(env_id=0, epoch=0, step_id=0, action_type=ActionType.NOOP):
    """Create test ActionReady."""
    return ActionReady(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        action=ActionSpec(type=action_type),
    )


class TestEnvState:
    """Tests for EnvState enum."""

    def test_all_eight_states_exist(self):
        """All 8 states from v8 spec exist."""
        states = [s.value for s in EnvState]
        assert "BOOTING" in states
        assert "READY" in states
        assert "RESETTING" in states
        assert "OBSERVING" in states
        assert "WAITING_ACTION" in states
        assert "ACTING" in states
        assert "TERMINATING" in states
        assert "DEGRADED" in states
        assert len(states) == 8


class TestEnvActorInitialization:
    """Tests for EnvActor initialization."""

    def test_initial_state_is_booting(self):
        """EnvActor starts in BOOTING state."""
        actor = create_actor()
        assert actor.state == EnvState.BOOTING

    def test_initial_epoch_is_zero(self):
        """EnvActor starts with epoch 0."""
        actor = create_actor()
        assert actor.epoch == 0

    def test_initial_step_id_is_zero(self):
        """EnvActor starts with step_id 0."""
        actor = create_actor()
        assert actor.step_id == 0

    def test_get_env_id(self):
        """get_env_id returns correct ID."""
        actor = create_actor(env_id=42)
        assert actor.get_env_id() == 42


class TestReceiveAction:
    """Tests for receive_action validation."""

    def test_accepts_valid_action(self):
        """receive_action accepts action with matching epoch/step."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 3
        actor.state = EnvState.WAITING_ACTION

        action = create_action(epoch=5, step_id=3)
        actor.receive_action(action)

        assert not actor.action_queue.empty()

    def test_rejects_stale_epoch(self):
        """receive_action drops action with wrong epoch."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 0

        action = create_action(epoch=4, step_id=0)  # Old epoch
        actor.receive_action(action)

        assert actor.action_queue.empty()
        assert actor.metrics.stale_actions == 1

    def test_rejects_wrong_step_id(self):
        """receive_action drops action with wrong step_id."""
        actor = create_actor()
        actor.epoch = 5
        actor.step_id = 3

        action = create_action(epoch=5, step_id=2)  # Wrong step
        actor.receive_action(action)

        assert actor.action_queue.empty()
        assert actor.metrics.out_of_order_actions == 1

    def test_at_most_once_delivery(self):
        """receive_action delivers at-most-once per step."""
        actor = create_actor()
        actor.epoch = 1
        actor.step_id = 0

        action = create_action(epoch=1, step_id=0)

        # First delivery succeeds
        actor.receive_action(action)
        assert not actor.action_queue.empty()
        actor.action_queue.get_nowait()  # Drain

        # Second delivery is dropped
        actor.receive_action(action)
        assert actor.action_queue.empty()
        assert actor.metrics.duplicate_actions == 1


class TestStateTransitions:
    """Tests for state machine transitions."""

    @pytest.mark.asyncio
    async def test_boot_to_ready(self, mock_cdp):
        """Boot transitions BOOTING -> READY."""
        actor = create_actor()
        assert actor.state == EnvState.BOOTING

        success = await actor.boot()

        assert success
        assert actor.state == EnvState.READY

    @pytest.mark.asyncio
    async def test_start_episode_increments_epoch(self):
        """start_episode increments epoch."""
        from unittest.mock import AsyncMock

        actor = create_actor()
        # Mock CDP operations to avoid hanging
        actor._reset_environment = AsyncMock()
        actor._load_task = AsyncMock()
        actor._produce_observation = AsyncMock()
        actor.state = EnvState.READY
        initial_epoch = actor.epoch

        await actor.start_episode("task1", {})

        assert actor.epoch == initial_epoch + 1

    @pytest.mark.asyncio
    async def test_start_episode_resets_step_id(self):
        """start_episode resets step_id to 0."""
        from unittest.mock import AsyncMock

        actor = create_actor()
        # Mock CDP operations to avoid hanging
        actor._reset_environment = AsyncMock()
        actor._load_task = AsyncMock()
        actor._produce_observation = AsyncMock()
        actor.state = EnvState.READY
        actor.step_id = 10

        await actor.start_episode("task1", {})

        assert actor.step_id == 0


class TestCDPDisconnect:
    """Tests for CDP disconnect handling."""

    @pytest.mark.asyncio
    async def test_disconnect_increments_count(self):
        """CDP disconnect increments counter."""
        actor = create_actor(cdp_disconnect_threshold=5)
        initial_count = actor.cdp_disconnect_count

        await actor._handle_cdp_disconnect()

        assert actor.cdp_disconnect_count == initial_count + 1

    @pytest.mark.asyncio
    async def test_threshold_triggers_degraded(self):
        """Exceeding threshold transitions to DEGRADED."""
        actor = create_actor(cdp_disconnect_threshold=2)
        actor.cdp_disconnect_count = 1  # One away from threshold

        # Mock _terminate to prevent state change from DEGRADED -> TERMINATING
        # The real code sets DEGRADED then calls _terminate which changes state
        async def mock_terminate(self, reason, details=""):
            pass  # Don't change state

        with patch.object(EnvActorBase, '_terminate', mock_terminate):
            await actor._handle_cdp_disconnect()

        assert actor.state == EnvState.DEGRADED


class TestMetrics:
    """Tests for EnvMetrics."""

    def test_metrics_defaults(self):
        """EnvMetrics has correct defaults."""
        metrics = EnvMetrics()
        assert metrics.total_steps == 0
        assert metrics.stale_actions == 0
        assert metrics.cdp_disconnects == 0

    def test_record_step(self):
        """record_step tracks step times."""
        metrics = EnvMetrics()
        metrics.record_step(100)
        metrics.record_step(200)

        assert metrics.total_steps == 2
        assert metrics.get_avg_step_time_ms() == 150.0

    def test_get_stats(self):
        """get_stats returns all metrics."""
        actor = create_actor()
        stats = actor.get_stats()

        assert "env_id" in stats
        assert "state" in stats
        assert "epoch" in stats
        assert "total_steps" in stats
        assert "stale_actions" in stats
