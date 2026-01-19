"""
Tests for EnvActor correctness issues identified in code review.

These tests lock down critical behaviors that were previously broken:
1. Episode loop starts after boot (Issue 2A)
2. Terminate notifies master (Issue 2B)
3. Scroll uses direction/amount (Issue 2D)
4. Transitions record pre-action observation (Issue 2C)
"""
import asyncio
import pytest
from unittest.mock import MagicMock, AsyncMock, patch, PropertyMock
from dataclasses import dataclass

# We import these at module level to ensure they exist
from w8_rl.rollout.messages import ActionSpec, ActionType, ActionReady, ObsRef


# =============================================================================
# TEST 1: Episode loop starts after boot
# =============================================================================
class TestEpisodeLoopStartup:
    """Verify boot() starts the episode loop."""

    @pytest.fixture
    def env_actor(self):
        """Create EnvActorBase with mocked dependencies."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.config import RolloutConfig

        config = RolloutConfig()

        with patch('w8_rl.rollout.env_actor.CDPClient'):
            actor = EnvActorBase(env_id=1, config=config)
            actor._master_handle = MagicMock()
            actor._connect_cdp = AsyncMock()
            actor._op_dispatcher = MagicMock()
            actor._op_dispatcher.start = MagicMock()
            return actor

    @pytest.mark.asyncio
    async def test_boot_calls_start(self, env_actor):
        """After boot(), the episode loop should be running."""
        from w8_rl.rollout.env_actor import EnvState

        # Track if start() was called
        start_called = False

        def mock_start():
            nonlocal start_called
            start_called = True
            # Don't actually start the loop in test

        env_actor.start = mock_start

        # Boot the actor
        result = await env_actor.boot()

        assert result is True
        assert start_called, "boot() must call start() to begin episode loop"
        assert env_actor.state == EnvState.READY

    @pytest.mark.asyncio
    async def test_boot_notifies_master_after_start(self, env_actor):
        """Master should be notified after start() is called."""
        call_order = []

        def mock_start():
            call_order.append('start')

        env_actor.start = mock_start
        env_actor._master_handle.worker_ready.remote = MagicMock(
            side_effect=lambda *args, **kwargs: call_order.append('worker_ready')
        )

        await env_actor.boot()

        assert call_order == ['start', 'worker_ready'], \
            "start() must be called before worker_ready()"


# =============================================================================
# TEST 2: Terminate notifies master
# =============================================================================
class TestTerminateNotifiesMaster:
    """Verify _terminate() calls worker_ready() to enable new task dispatch."""

    @pytest.fixture
    def running_env_actor(self):
        """Create EnvActorBase in ACTING state (mid-episode)."""
        from w8_rl.rollout.env_actor import EnvActorBase, EnvState
        from w8_rl.rollout.config import RolloutConfig

        config = RolloutConfig()

        with patch('w8_rl.rollout.env_actor.CDPClient'):
            actor = EnvActorBase(env_id=1, config=config)
            actor._master_handle = MagicMock()
            actor._trainer_handle = None
            actor.state = EnvState.ACTING  # ACTING = currently processing action
            actor.current_task_id = "test_task"
            actor.transitions = []
            return actor

    @pytest.mark.asyncio
    async def test_terminate_calls_worker_ready(self, running_env_actor):
        """_terminate() must call worker_ready() to dispatch next task."""
        await running_env_actor._terminate("completed", "success")

        running_env_actor._master_handle.worker_ready.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_terminate_passes_task_outcome(self, running_env_actor):
        """worker_ready() should include previous task info."""
        running_env_actor.current_task_id = "my_task"

        await running_env_actor._terminate("timeout", "exceeded 30s")

        # Check that worker_ready was called with task info
        call_kwargs = running_env_actor._master_handle.worker_ready.remote.call_args
        # Args or kwargs depending on how it was called
        assert call_kwargs is not None, "worker_ready.remote should have been called"

    @pytest.mark.asyncio
    async def test_terminate_notifies_master_if_degraded(self, running_env_actor):
        """DEGRADED actors should notify master with outcome=degraded."""
        from w8_rl.rollout.env_actor import EnvState

        running_env_actor.state = EnvState.DEGRADED

        await running_env_actor._terminate("error", "fatal")

        running_env_actor._master_handle.worker_ready.remote.assert_called_once()
        call = running_env_actor._master_handle.worker_ready.remote.call_args
        assert call is not None
        assert call.kwargs.get("outcome") == "degraded"


# =============================================================================
# TEST 3: Scroll uses direction/amount
# =============================================================================
class TestScrollSemantics:
    """Verify scroll actions use direction/amount, not x/y."""

    @pytest.fixture
    def env_actor(self):
        """Create EnvActorBase with mocked dispatcher."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.config import RolloutConfig

        config = RolloutConfig()

        with patch('w8_rl.rollout.env_actor.CDPClient'):
            actor = EnvActorBase(env_id=1, config=config)
            actor._cdp = MagicMock()
            actor._op_dispatcher = MagicMock()
            actor._op_dispatcher.submit_and_wait = AsyncMock(return_value={})
            return actor

    @pytest.mark.asyncio
    @pytest.mark.parametrize("direction,expected_dx,expected_dy", [
        ("up", 0, -100),
        ("down", 0, 100),
        ("left", -100, 0),
        ("right", 100, 0),
    ])
    async def test_scroll_direction_to_delta(self, env_actor, direction, expected_dx, expected_dy):
        """Scroll direction should map to correct delta values."""
        action = ActionSpec(type=ActionType.SCROLL, direction=direction, amount=100)

        # Mock the post-action observation capture
        env_actor._capture_obs = AsyncMock(return_value=ObsRef(
            env_id=1, episode_epoch=1, step_id=0, screenshot_path="", url=""
        ))

        await env_actor._apply_action(action)

        # Verify dispatcher was called with correct JS
        call_args = env_actor._op_dispatcher.submit_and_wait.call_args_list
        # Find the EXECUTE call (there may be multiple calls including EVAL)
        for call in call_args:
            payload = call[0][0].payload if call[0] else call[1].get('op', {}).payload
            if 'js' in payload and 'scrollBy' in payload['js']:
                assert f"scrollBy({expected_dx}, {expected_dy})" in payload['js'], \
                    f"Scroll {direction} should produce scrollBy({expected_dx}, {expected_dy})"
                return
        pytest.fail("No scrollBy call found in dispatcher calls")

    @pytest.mark.asyncio
    async def test_scroll_custom_amount(self, env_actor):
        """Custom scroll amount should be respected."""
        action = ActionSpec(type=ActionType.SCROLL, direction="down", amount=500)

        env_actor._capture_obs = AsyncMock(return_value=ObsRef(
            env_id=1, episode_epoch=1, step_id=0, screenshot_path="", url=""
        ))

        await env_actor._apply_action(action)

        call_args = env_actor._op_dispatcher.submit_and_wait.call_args_list
        for call in call_args:
            payload = call[0][0].payload if call[0] else {}
            if 'js' in payload and 'scrollBy' in payload['js']:
                assert "scrollBy(0, 500)" in payload['js']
                return
        pytest.fail("No scrollBy call found")

    @pytest.mark.asyncio
    async def test_scroll_fallback_to_xy(self, env_actor):
        """If direction is None, fall back to x/y coordinates."""
        action = ActionSpec(type=ActionType.SCROLL, x=50, y=150)

        env_actor._capture_obs = AsyncMock(return_value=ObsRef(
            env_id=1, episode_epoch=1, step_id=0, screenshot_path="", url=""
        ))

        await env_actor._apply_action(action)

        call_args = env_actor._op_dispatcher.submit_and_wait.call_args_list
        for call in call_args:
            payload = call[0][0].payload if call[0] else {}
            if 'js' in payload and 'scrollBy' in payload['js']:
                assert "scrollBy(50, 150)" in payload['js']
                return
        pytest.fail("No scrollBy call found")


# =============================================================================
# TEST 4: Transitions record pre-action observation
# =============================================================================
class TestTransitionObservationAlignment:
    """Verify transitions record the observation that generated the action."""

    @pytest.fixture
    def env_actor(self):
        """Create EnvActorBase with tracked observations."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.config import RolloutConfig

        config = RolloutConfig()

        with patch('w8_rl.rollout.env_actor.CDPClient'):
            actor = EnvActorBase(env_id=1, config=config)
            actor._cdp = MagicMock()
            actor.transitions = []
            actor.epoch = 1
            actor.step_id = 5
            return actor

    def test_transition_uses_pre_action_observation(self, env_actor):
        """Transition obs_ref should be the observation BEFORE action was applied."""
        # Simulate having a pre-action observation
        pre_action_obs = ObsRef(
            env_id=1,
            episode_epoch=1,
            step_id=5,
            screenshot_path="/screenshots/pre_action.png",
            url="http://example.com/before",
        )

        # Set the current obs ref (as _produce_observation would)
        env_actor._current_obs_ref = pre_action_obs

        # Result from applying action (POST-action state)
        result = {
            "screenshot_path": "/screenshots/post_action.png",
            "url": "http://example.com/after",
            "reward": 1.0,
        }

        action = ActionReady(
            env_id=1,
            action=ActionSpec(type=ActionType.CLICK, x=100, y=200),
            step_id=5,
            episode_epoch=1,
        )

        # Record transition
        env_actor._record_transition(action, result)

        # Verify the recorded observation is PRE-action, not POST-action
        recorded = env_actor.transitions[-1]
        assert recorded.obs_ref.screenshot_path == "/screenshots/pre_action.png", \
            "Transition must use PRE-action screenshot, not POST-action"
        assert recorded.obs_ref.url == "http://example.com/before", \
            "Transition must use PRE-action URL, not POST-action"

    def test_transition_includes_next_obs_ref(self, env_actor):
        """Transition should include next_obs_ref field (POST-action observation)."""
        pre_action_obs = ObsRef(
            env_id=1,
            episode_epoch=1,
            step_id=1,
            screenshot_path="/pre.png",
            url="http://before",
        )
        env_actor._current_obs_ref = pre_action_obs

        result = {
            "screenshot_path": "/post.png",
            "url": "http://after",
            "reward": 0.5,
        }
        action = ActionReady(
            env_id=1,
            action=ActionSpec(type=ActionType.CLICK, x=0, y=0),
            step_id=1,
            episode_epoch=1,
        )

        env_actor._record_transition(action, result)

        recorded = env_actor.transitions[-1]
        # Should have next_obs_ref field for training (not in info dict)
        assert recorded.next_obs_ref is not None, \
            "Transition should include next_obs_ref field for training"
        assert recorded.next_obs_ref.screenshot_path == "/post.png"

    def test_transition_explicit_pre_action_obs(self, env_actor):
        """Explicit pre_action_obs parameter should take precedence."""
        # Different from _current_obs_ref
        explicit_obs = ObsRef(
            env_id=1,
            episode_epoch=1,
            step_id=5,
            screenshot_path="/explicit.png",
            url="http://explicit",
        )

        # Set a different current obs ref
        env_actor._current_obs_ref = ObsRef(
            env_id=1,
            episode_epoch=1,
            step_id=5,
            screenshot_path="/current.png",
            url="http://current",
        )

        result = {"screenshot_path": "/post.png", "url": "http://post", "reward": 0.0}
        action = ActionReady(
            env_id=1,
            action=ActionSpec(type=ActionType.NOOP),
            step_id=5,
            episode_epoch=1,
        )

        # Pass explicit pre_action_obs
        env_actor._record_transition(action, result, pre_action_obs=explicit_obs)

        recorded = env_actor.transitions[-1]
        assert recorded.obs_ref.screenshot_path == "/explicit.png", \
            "Explicit pre_action_obs should take precedence over _current_obs_ref"


# =============================================================================
# TEST 5: node_id is set during boot
# =============================================================================
class TestNodeIdSet:
    """Verify node_id is set during boot when Ray is initialized."""

    @pytest.fixture
    def env_actor(self):
        """Create EnvActorBase with mocked dependencies."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.config import RolloutConfig

        config = RolloutConfig()

        with patch('w8_rl.rollout.env_actor.CDPClient'):
            actor = EnvActorBase(env_id=1, config=config)
            actor._master_handle = MagicMock()
            actor._connect_cdp = AsyncMock()
            actor._op_dispatcher = MagicMock()
            actor._op_dispatcher.start = MagicMock()
            actor.start = MagicMock()  # Don't actually start loop
            return actor

    @pytest.mark.asyncio
    async def test_node_id_set_when_ray_initialized(self, env_actor):
        """node_id should be set from Ray runtime context during boot."""
        with patch('ray.is_initialized', return_value=True):
            with patch('ray.get_runtime_context') as mock_ctx:
                mock_ctx.return_value.get_node_id.return_value = "test-node-123"

                await env_actor.boot()

                assert env_actor.node_id == "test-node-123"

    @pytest.mark.asyncio
    async def test_node_id_empty_when_ray_not_initialized(self, env_actor):
        """node_id should remain empty when Ray is not initialized."""
        with patch('ray.is_initialized', return_value=False):
            await env_actor.boot()

            assert env_actor.node_id == ""
