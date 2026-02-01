"""
Unit tests for CDP isolation modes.

Tests the cdp_isolation config option and per-worker tab creation/cleanup.

Per the plan:
- Test 1: Config validation (workers_per_node=1 default)
- Test 2: Single worker mode (no tab creation)
- Test 3: Per-worker tabs mode (tab creation)
- Test 4: Multiple envs isolation
"""

import asyncio
from unittest.mock import AsyncMock, Mock, patch, MagicMock

import pytest

from w8_rl.rollout.config import RolloutConfig


class TestCdpIsolationConfig:
    """Tests for CDP isolation config validation."""

    def test_default_is_single_worker(self):
        """Default cdp_isolation is 'single_worker' (safe default)."""
        # Default: workers_per_node=1, cdp_isolation='single_worker'
        # This is the safe default that works without per-worker sidecars
        config = RolloutConfig()
        assert config.cdp_isolation == "single_worker"
        assert config.workers_per_node == 1

    def test_single_worker_with_one_worker_is_valid(self):
        """single_worker mode with workers_per_node=1 is valid."""
        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        assert config.cdp_isolation == "single_worker"
        assert config.workers_per_node == 1

    def test_single_worker_rejects_multiple_workers(self):
        """single_worker mode rejects workers_per_node > 1."""
        with pytest.raises(ValueError, match="requires cdp_isolation='per_worker_tabs'"):
            RolloutConfig(cdp_isolation="single_worker", workers_per_node=4)

    def test_per_worker_tabs_allows_multiple(self):
        """per_worker_tabs mode allows workers_per_node > 1."""
        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        assert config.workers_per_node == 4
        assert config.cdp_isolation == "per_worker_tabs"

    def test_per_worker_tabs_allows_single(self):
        """per_worker_tabs mode also works with workers_per_node=1."""
        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=1)
        assert config.workers_per_node == 1
        assert config.cdp_isolation == "per_worker_tabs"

    def test_invalid_cdp_isolation_value(self):
        """Invalid cdp_isolation value is rejected."""
        with pytest.raises(ValueError, match="cdp_isolation"):
            RolloutConfig(cdp_isolation="invalid", workers_per_node=1)  # type: ignore

    def test_cdp_isolation_cli_arg(self):
        """cdp_isolation can be set via CLI arg."""
        config = RolloutConfig.from_cli([
            "--cdp-isolation", "per_worker_tabs",
            "--workers-per-node", "4",
        ])
        assert config.cdp_isolation == "per_worker_tabs"
        assert config.workers_per_node == 4

    def test_cdp_isolation_in_to_dict(self):
        """cdp_isolation is included in to_dict output."""
        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        d = config.to_dict()
        assert "cdp_isolation" in d
        assert d["cdp_isolation"] == "single_worker"


class TestSingleWorkerMode:
    """Tests for single_worker CDP isolation mode."""

    @pytest.fixture
    def mock_cdp_client(self):
        """Create a mock CDP client."""
        cdp = Mock()
        cdp.send = AsyncMock()
        cdp.wait_for_ready = AsyncMock(return_value=True)
        cdp.cleanup_stale_tabs = AsyncMock()
        cdp.connect = AsyncMock()
        cdp.set_desktop_mode = AsyncMock()
        cdp.close = AsyncMock()
        return cdp

    @pytest.fixture
    def single_worker_config(self):
        """Create config for single worker mode."""
        return RolloutConfig(
            cdp_isolation="single_worker",
            workers_per_node=1,
            cdp_url="ws://test:9224",
        )

    @pytest.mark.asyncio
    async def test_single_worker_calls_cleanup_stale_tabs(self, mock_cdp_client, single_worker_config):
        """Single worker mode calls cleanup_stale_tabs during connect."""
        from w8_rl.rollout.env_actor import EnvActorBase

        env = EnvActorBase(
            env_id=0,
            config=single_worker_config,
            master_handle=None,
            trainer_handle=None,
        )

        with patch('w8_rl.rollout.env_actor.CDPClient', return_value=mock_cdp_client):
            await env._connect_cdp()

        # Should call cleanup_stale_tabs in single_worker mode
        mock_cdp_client.cleanup_stale_tabs.assert_called_once()

    @pytest.mark.asyncio
    async def test_single_worker_no_target_createtarget(self, mock_cdp_client, single_worker_config):
        """Single worker mode doesn't call Target.createTarget."""
        from w8_rl.rollout.env_actor import EnvActorBase

        env = EnvActorBase(
            env_id=0,
            config=single_worker_config,
            master_handle=None,
            trainer_handle=None,
        )

        with patch('w8_rl.rollout.env_actor.CDPClient', return_value=mock_cdp_client):
            await env._connect_cdp()

        # Should NOT call Target.createTarget in single_worker mode
        for call in mock_cdp_client.send.call_args_list:
            assert call[0][0] != "Target.createTarget", "Should not create target in single_worker mode"

        # target_id should be None
        assert env._target_id is None
        assert env._session_id is None


class TestPerWorkerTabsMode:
    """Tests for per_worker_tabs CDP isolation mode."""

    @pytest.fixture
    def mock_cdp_client(self):
        """Create a mock CDP client that simulates tab creation."""
        cdp = Mock()
        cdp.wait_for_ready = AsyncMock(return_value=True)
        cdp.cleanup_stale_tabs = AsyncMock()
        cdp.connect = AsyncMock()
        cdp.set_desktop_mode = AsyncMock()
        cdp.close = AsyncMock()

        # Mock send to return tab creation results (must accept session_id)
        async def mock_send(method, params=None, session_id=None):
            if method == "Target.createTarget":
                return {"targetId": "tab-123"}
            elif method == "Target.attachToTarget":
                return {"sessionId": "session-456"}
            elif method == "Target.closeTarget":
                return {}
            return {}

        cdp.send = AsyncMock(side_effect=mock_send)
        return cdp

    @pytest.fixture
    def per_worker_config(self):
        """Create config for per_worker_tabs mode."""
        return RolloutConfig(
            cdp_isolation="per_worker_tabs",
            workers_per_node=4,
            cdp_url="ws://test:9224",
        )

    @pytest.mark.asyncio
    async def test_per_worker_tabs_creates_tab(self, mock_cdp_client, per_worker_config):
        """Per-worker tabs mode creates dedicated tab."""
        from w8_rl.rollout.env_actor import EnvActorBase

        env = EnvActorBase(
            env_id=0,
            config=per_worker_config,
            master_handle=None,
            trainer_handle=None,
        )

        with patch('w8_rl.rollout.env_actor.CDPClient', return_value=mock_cdp_client):
            await env._connect_cdp()

        # Should call Target.createTarget
        calls = [call[0][0] for call in mock_cdp_client.send.call_args_list]
        assert "Target.createTarget" in calls

        # Should store target_id and session_id
        assert env._target_id == "tab-123"
        assert env._session_id == "session-456"

    @pytest.mark.asyncio
    async def test_per_worker_tabs_no_cleanup_stale_tabs(self, mock_cdp_client, per_worker_config):
        """Per-worker tabs mode doesn't call cleanup_stale_tabs (each env manages its own tab)."""
        from w8_rl.rollout.env_actor import EnvActorBase

        env = EnvActorBase(
            env_id=0,
            config=per_worker_config,
            master_handle=None,
            trainer_handle=None,
        )

        with patch('w8_rl.rollout.env_actor.CDPClient', return_value=mock_cdp_client):
            await env._connect_cdp()

        # Should NOT call cleanup_stale_tabs in per_worker_tabs mode
        mock_cdp_client.cleanup_stale_tabs.assert_not_called()

    @pytest.mark.asyncio
    async def test_per_worker_tabs_cleanup(self, mock_cdp_client, per_worker_config):
        """Per-worker tabs mode closes tab on cleanup."""
        from w8_rl.rollout.env_actor import EnvActorBase

        env = EnvActorBase(
            env_id=0,
            config=per_worker_config,
            master_handle=None,
            trainer_handle=None,
        )
        env._target_id = "tab-123"
        env._cdp = mock_cdp_client

        await env._cleanup_tab()

        # Should call Target.closeTarget
        mock_cdp_client.send.assert_called_with("Target.closeTarget", {"targetId": "tab-123"})

        # Should clear target_id
        assert env._target_id is None
        assert env._session_id is None

    @pytest.mark.asyncio
    async def test_cleanup_tab_handles_errors(self, mock_cdp_client, per_worker_config):
        """_cleanup_tab handles errors gracefully."""
        from w8_rl.rollout.env_actor import EnvActorBase

        mock_cdp_client.send = AsyncMock(side_effect=Exception("Connection closed"))

        env = EnvActorBase(
            env_id=0,
            config=per_worker_config,
            master_handle=None,
            trainer_handle=None,
        )
        env._target_id = "tab-123"
        env._cdp = mock_cdp_client

        # Should not raise
        await env._cleanup_tab()

        # Should still clear target_id
        assert env._target_id is None


class TestMultipleEnvsIsolation:
    """Tests for multiple envs with CDP isolation."""

    @pytest.fixture
    def per_worker_config(self):
        """Create config for per_worker_tabs mode with multiple workers."""
        return RolloutConfig(
            cdp_isolation="per_worker_tabs",
            workers_per_node=4,
            cdp_url="ws://test:9224",
        )

    @pytest.mark.asyncio
    async def test_each_env_gets_unique_tab(self, per_worker_config):
        """Each env in per-worker-tabs mode gets unique tab ID."""
        from w8_rl.rollout.env_actor import EnvActorBase

        tab_ids = []
        for env_id in range(4):
            # Create a mock CDP client that returns unique tab IDs
            mock_cdp = Mock()
            mock_cdp.wait_for_ready = AsyncMock(return_value=True)
            mock_cdp.cleanup_stale_tabs = AsyncMock()
            mock_cdp.connect = AsyncMock()
            mock_cdp.set_desktop_mode = AsyncMock()

            # Must accept session_id parameter for domain enables
            async def mock_send(method, params=None, session_id=None, _env_id=env_id):
                if method == "Target.createTarget":
                    return {"targetId": f"tab-{_env_id}"}
                elif method == "Target.attachToTarget":
                    return {"sessionId": f"session-{_env_id}"}
                return {}

            mock_cdp.send = AsyncMock(side_effect=mock_send)

            env = EnvActorBase(
                env_id=env_id,
                config=per_worker_config,
                master_handle=None,
                trainer_handle=None,
            )

            with patch('w8_rl.rollout.env_actor.CDPClient', return_value=mock_cdp):
                await env._connect_cdp()
                tab_ids.append(env._target_id)

        # All tab IDs should be unique
        assert len(set(tab_ids)) == 4
        assert tab_ids == ["tab-0", "tab-1", "tab-2", "tab-3"]


class TestEnvActorAttributes:
    """Tests for EnvActorBase CDP isolation attributes."""

    def test_env_actor_has_target_id_attribute(self):
        """EnvActorBase has _target_id attribute initialized to None."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        assert hasattr(env, "_target_id")
        assert env._target_id is None

    def test_env_actor_has_session_id_attribute(self):
        """EnvActorBase has _session_id attribute initialized to None."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        assert hasattr(env, "_session_id")
        assert env._session_id is None


class TestSessionIdRouting:
    """Tests for session_id routing to CDP calls in per_worker_tabs mode."""

    @pytest.fixture
    def mock_cdp_client_with_session_tracking(self):
        """Create a mock CDP client that tracks session_id usage."""
        cdp = Mock()
        cdp.session_id_calls = []  # Track which calls got session_id

        async def mock_send(method, params=None, session_id=None):
            cdp.session_id_calls.append({"method": method, "session_id": session_id})
            if method == "Runtime.evaluate":
                return {"result": {"value": "test"}}
            elif method == "Page.captureScreenshot":
                return {"data": "base64data"}
            elif method == "Page.navigate":
                return {}
            elif method == "DOM.getDocument":
                return {"root": {"documentURL": "http://test.com"}}
            return {}

        cdp.send = AsyncMock(side_effect=mock_send)
        cdp.navigate = AsyncMock()
        cdp.capture_screenshot = AsyncMock(return_value="base64data")
        cdp.evaluate = AsyncMock(return_value={"result": {"value": "test"}})
        cdp.get_document = AsyncMock(return_value={"root": {"documentURL": "http://test.com"}})
        return cdp

    def test_session_id_none_in_single_worker(self):
        """In single_worker mode, session_id should be None (use default tab)."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._session_id = None  # No session in single_worker

        # Verify session_id is None for operations
        assert env._session_id is None
        assert config.cdp_isolation == "single_worker"

    def test_session_id_set_in_per_worker_tabs(self):
        """In per_worker_tabs mode, session_id should be set for tab routing."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._session_id = "session-123"  # Would be set after tab creation

        # Verify session_id is used for per_worker_tabs
        assert env._session_id == "session-123"
        assert config.cdp_isolation == "per_worker_tabs"

    @pytest.mark.asyncio
    async def test_session_id_passed_to_navigate(self):
        """Verify per_worker_tabs mode passes session_id to CDP navigate."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.operation_queues import Operation, OperationType

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        # Mock CDP client that tracks session_id
        mock_cdp = Mock()
        mock_cdp.navigate = AsyncMock()
        env._cdp = mock_cdp
        env._session_id = "test-session-123"
        env._target_id = "test-target-456"

        # Execute navigate operation
        op = Operation(op_type=OperationType.NAVIGATE, payload={"url": "http://test.com", "wait_time": 1.0})
        await env._execute_dispatched_operation(op)

        # Verify session_id was passed
        mock_cdp.navigate.assert_called_once()
        call_kwargs = mock_cdp.navigate.call_args.kwargs
        assert call_kwargs.get("session_id") == "test-session-123", \
            "session_id must be passed to CDP calls in per_worker_tabs mode"

    @pytest.mark.asyncio
    async def test_session_id_passed_to_screenshot(self):
        """Verify per_worker_tabs mode passes session_id to CDP screenshot."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.operation_queues import Operation, OperationType

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        # Mock CDP client that tracks session_id
        mock_cdp = Mock()
        mock_cdp.capture_screenshot = AsyncMock(return_value="base64data")
        env._cdp = mock_cdp
        env._session_id = "test-session-123"
        env._target_id = "test-target-456"

        # Execute screenshot operation
        op = Operation(op_type=OperationType.SCREENSHOT, payload={})
        await env._execute_dispatched_operation(op)

        # Verify session_id was passed
        mock_cdp.capture_screenshot.assert_called_once()
        call_kwargs = mock_cdp.capture_screenshot.call_args.kwargs
        assert call_kwargs.get("session_id") == "test-session-123", \
            "session_id must be passed to screenshot in per_worker_tabs mode"

    @pytest.mark.asyncio
    async def test_session_id_none_for_single_worker_operations(self):
        """Verify single_worker mode passes None for session_id (uses default tab)."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.rollout.operation_queues import Operation, OperationType

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        # Mock CDP client that tracks session_id
        mock_cdp = Mock()
        mock_cdp.navigate = AsyncMock()
        env._cdp = mock_cdp
        env._session_id = None  # No session in single_worker mode

        # Execute navigate operation
        op = Operation(op_type=OperationType.NAVIGATE, payload={"url": "http://test.com", "wait_time": 1.0})
        await env._execute_dispatched_operation(op)

        # Verify session_id is None
        mock_cdp.navigate.assert_called_once()
        call_kwargs = mock_cdp.navigate.call_args.kwargs
        assert call_kwargs.get("session_id") is None, \
            "session_id should be None in single_worker mode"


class TestBrowserStateCleanup:
    """Tests for browser state cleanup between episodes using userspace reboot."""

    @pytest.fixture
    def mock_cdp_client(self):
        """Create a mock CDP client."""
        cdp = Mock()
        cdp.navigate = AsyncMock()
        cdp.cleanup_stale_tabs = AsyncMock()
        cdp.close = AsyncMock()
        cdp.wait_for_ready = AsyncMock(return_value=True)
        cdp.connect = AsyncMock()
        cdp.set_desktop_mode = AsyncMock()

        # Mock send for tab operations
        async def mock_send(method, params=None, session_id=None):
            if method == "Target.createTarget":
                return {"targetId": "new-tab-123"}
            elif method == "Target.attachToTarget":
                return {"sessionId": "new-session-456"}
            elif method == "Target.closeTarget":
                return {}
            return {}

        cdp.send = AsyncMock(side_effect=mock_send)
        return cdp

    @pytest.fixture
    def mock_reset_metrics(self):
        """Create mock reset metrics for successful reset."""
        from w8_rl.rollout.env_reset import ResetMetrics
        return ResetMetrics(
            reset_time_ms=15000,
            cdp_reconnect_attempts=3,
            userspace_reboot_success=True,
            app_reset_fallback=False,
        )

    @pytest.mark.asyncio
    async def test_reset_environment_uses_userspace_reboot_single_worker(self, mock_cdp_client, mock_reset_metrics):
        """_reset_environment uses userspace reboot in single_worker mode."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_client

        # Mock the userspace reset function
        with patch('w8_rl.rollout.env_actor.userspace_reset_environment',
                   new_callable=AsyncMock, return_value=(True, mock_reset_metrics)) as mock_reset:
            # Mock _connect_cdp since it's called after reset
            with patch.object(env, '_connect_cdp', new_callable=AsyncMock):
                await env._reset_environment()

        # Should close existing CDP connection before reboot
        mock_cdp_client.close.assert_called_once()

        # Should call userspace reset
        mock_reset.assert_called_once()
        call_kwargs = mock_reset.call_args.kwargs
        assert call_kwargs["browser_package"] == "com.wootzapp.web"

    @pytest.mark.asyncio
    async def test_reset_environment_uses_tab_cleanup_per_worker_tabs(self, mock_cdp_client):
        """_reset_environment uses tab cleanup in per_worker_tabs mode (no userspace reboot)."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_client
        env._target_id = "old-tab-999"
        env._session_id = "old-session-999"

        # Mock the userspace reset function - it should NOT be called
        with patch('w8_rl.rollout.env_actor.userspace_reset_environment',
                   new_callable=AsyncMock) as mock_reset:
            await env._reset_environment()

        # Should NOT call userspace reset (would break other workers)
        mock_reset.assert_not_called()

        # Should close old tab
        calls = [call[0][0] for call in mock_cdp_client.send.call_args_list]
        assert "Target.closeTarget" in calls

        # Should create new tab
        assert "Target.createTarget" in calls
        assert "Target.attachToTarget" in calls

        # Should have new target and session IDs
        assert env._target_id == "new-tab-123"
        assert env._session_id == "new-session-456"

    @pytest.mark.asyncio
    async def test_reset_environment_raises_on_failure(self, mock_cdp_client):
        """_reset_environment raises CDPDisconnectError if reset fails."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.browser.cdp_client import CDPConnectionError
        from w8_rl.rollout.env_reset import ResetMetrics

        # Mock failed reset
        failed_metrics = ResetMetrics(
            reset_time_ms=30000,
            cdp_reconnect_attempts=10,
            userspace_reboot_success=False,
            app_reset_fallback=True,
        )

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_client

        with patch('w8_rl.rollout.env_actor.userspace_reset_environment',
                   new_callable=AsyncMock, return_value=(False, failed_metrics)):
            # Import the error class that _reset_environment raises
            from w8_rl.rollout.env_actor import CDPDisconnectError
            with pytest.raises(CDPDisconnectError, match="Environment reset failed"):
                await env._reset_environment()

    @pytest.mark.asyncio
    async def test_reset_environment_reconnects_cdp_after_reboot(self, mock_cdp_client, mock_reset_metrics):
        """_reset_environment re-establishes CDP connection after successful reboot."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_client

        # Create a fresh mock for reconnection
        new_cdp = Mock()
        new_cdp.wait_for_ready = AsyncMock(return_value=True)
        new_cdp.cleanup_stale_tabs = AsyncMock()
        new_cdp.connect = AsyncMock()
        new_cdp.set_desktop_mode = AsyncMock()

        with patch('w8_rl.rollout.env_actor.userspace_reset_environment',
                   new_callable=AsyncMock, return_value=(True, mock_reset_metrics)):
            with patch('w8_rl.rollout.env_actor.CDPClient', return_value=new_cdp):
                await env._reset_environment()

        # Should have established a new connection after reboot
        new_cdp.connect.assert_called_once()


class TestCLIDefaultsMatch:
    """Tests for Fix A: CLI defaults must match RolloutConfig defaults."""

    def test_cli_workers_per_node_default_matches_config(self):
        """CLI --workers-per-node default (1) matches RolloutConfig default."""
        # Parse empty CLI args to get defaults
        config = RolloutConfig.from_cli([])

        # Default should be 1 (safe for single_worker mode)
        assert config.workers_per_node == 1
        assert config.cdp_isolation == "single_worker"

        # This combination should not raise (was broken before Fix A)
        # The CLI used to default to 4 which conflicted with cdp_isolation=single_worker
        RolloutConfig(workers_per_node=1, cdp_isolation="single_worker")

    def test_cli_defaults_do_not_crash(self):
        """CLI with no args should not crash due to config validation."""
        # This was crashing before Fix A because:
        # - CLI defaulted --workers-per-node to 4
        # - RolloutConfig defaulted cdp_isolation to 'single_worker'
        # - single_worker rejects workers_per_node > 1
        config = RolloutConfig.from_cli([])

        # Verify the config is valid and usable
        assert config.workers_per_node == 1
        assert config.cdp_isolation == "single_worker"
        d = config.to_dict()
        assert d["workers_per_node"] == 1


class TestBrowserWebSocket:
    """Tests for CDPClient browser WebSocket mode for BrowserContext isolation."""

    def test_cdp_client_default_is_browser_websocket(self):
        """CDPClient defaults to browser-level WebSocket (use_browser_websocket=True).

        This enables BrowserContext isolation for parallel rollouts.
        """
        from w8_rl.browser.cdp_client import CDPClient

        cdp = CDPClient(ws_url="ws://test:9224")
        assert cdp._use_browser_websocket is True

    def test_cdp_client_page_websocket_can_be_enabled(self):
        """CDPClient accepts use_browser_websocket=False for legacy single-tab mode."""
        from w8_rl.browser.cdp_client import CDPClient

        cdp = CDPClient(ws_url="ws://test:9224", use_browser_websocket=False)
        assert cdp._use_browser_websocket is False

    @pytest.mark.asyncio
    async def test_env_actor_uses_browser_websocket_for_per_worker_tabs(self):
        """EnvActor uses browser WebSocket when cdp_isolation='per_worker_tabs'."""
        from w8_rl.rollout.env_actor import EnvActorBase
        from w8_rl.browser.cdp_client import CDPClient

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        # Track CDPClient instantiation
        created_clients = []

        def mock_cdp_client_init(self, *args, **kwargs):
            created_clients.append(kwargs)
            # Set the expected attributes
            self.ws_url = kwargs.get('ws_url', 'ws://localhost:9224')
            self._use_browser_websocket = kwargs.get('use_browser_websocket', False)
            self.max_retries = kwargs.get('max_retries', 30)
            self.initial_delay = kwargs.get('initial_delay', 1.0)
            self.max_delay = 10.0
            self.backoff_factor = 1.5
            self.auto_reconnect = True
            self.reconnect_attempts = 3
            self.ws = None
            self.session = None
            self._message_id = 0
            self._pending = {}
            self._listening = False
            self._reconnecting = False
            self._receiver_task = None

        # Mock the CDP client
        mock_cdp = Mock()
        mock_cdp.wait_for_ready = AsyncMock(return_value=True)
        mock_cdp.connect = AsyncMock()
        mock_cdp.set_desktop_mode = AsyncMock()
        mock_cdp._use_browser_websocket = True

        async def mock_send(method, params=None, session_id=None):
            if method == "Target.createTarget":
                return {"targetId": "tab-123"}
            elif method == "Target.attachToTarget":
                return {"sessionId": "session-456"}
            return {}

        mock_cdp.send = AsyncMock(side_effect=mock_send)

        with patch('w8_rl.rollout.env_actor.CDPClient') as MockCDPClient:
            MockCDPClient.return_value = mock_cdp

            await env._connect_cdp()

            # Verify CDPClient was called with use_browser_websocket=True
            MockCDPClient.assert_called_once()
            call_kwargs = MockCDPClient.call_args.kwargs
            assert call_kwargs.get('use_browser_websocket') is True, \
                "per_worker_tabs mode must use browser-level WebSocket"

    @pytest.mark.asyncio
    async def test_env_actor_uses_page_websocket_for_single_worker(self):
        """EnvActor uses page WebSocket when cdp_isolation='single_worker'."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )

        mock_cdp = Mock()
        mock_cdp.wait_for_ready = AsyncMock(return_value=True)
        mock_cdp.cleanup_stale_tabs = AsyncMock()
        mock_cdp.connect = AsyncMock()
        mock_cdp.set_desktop_mode = AsyncMock()
        mock_cdp._use_browser_websocket = False

        with patch('w8_rl.rollout.env_actor.CDPClient') as MockCDPClient:
            MockCDPClient.return_value = mock_cdp

            await env._connect_cdp()

            # Verify CDPClient was called with use_browser_websocket=False
            MockCDPClient.assert_called_once()
            call_kwargs = MockCDPClient.call_args.kwargs
            assert call_kwargs.get('use_browser_websocket') is False, \
                "single_worker mode must use page-level WebSocket"


class TestStorageClearing:
    """Tests for Fix C: Storage clearing during tab reset."""

    @pytest.fixture
    def mock_cdp_with_storage(self):
        """Mock CDP client that tracks storage clearing calls."""
        cdp = Mock()
        cdp.storage_calls = []

        async def mock_send(method, params=None, session_id=None):
            if method in ("Network.clearBrowserCookies", "Storage.clearDataForOrigin"):
                cdp.storage_calls.append({"method": method, "params": params, "session_id": session_id})
            if method == "Target.createTarget":
                return {"targetId": "new-tab-123"}
            elif method == "Target.attachToTarget":
                return {"sessionId": "new-session-456"}
            elif method == "Target.closeTarget":
                return {}
            return {}

        cdp.send = AsyncMock(side_effect=mock_send)
        cdp.get_document = AsyncMock(return_value={"root": {"documentURL": "http://test.com/page"}})
        cdp.set_desktop_mode = AsyncMock()
        return cdp

    @pytest.mark.asyncio
    async def test_tab_reset_clears_cookies(self, mock_cdp_with_storage):
        """_cleanup_and_recreate_tab clears browser cookies."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_with_storage
        env._target_id = "old-tab-999"
        env._session_id = "old-session-999"

        await env._cleanup_and_recreate_tab()

        # Verify cookies were cleared
        cookie_clears = [c for c in mock_cdp_with_storage.storage_calls
                        if c["method"] == "Network.clearBrowserCookies"]
        assert len(cookie_clears) >= 1, "Should clear browser cookies"
        assert cookie_clears[0]["session_id"] == "old-session-999"

    @pytest.mark.asyncio
    async def test_tab_reset_clears_storage_for_origin(self, mock_cdp_with_storage):
        """_cleanup_and_recreate_tab clears storage for current origin."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_with_storage
        env._target_id = "old-tab-999"
        env._session_id = "old-session-999"

        await env._cleanup_and_recreate_tab()

        # Verify storage was cleared for origin
        storage_clears = [c for c in mock_cdp_with_storage.storage_calls
                         if c["method"] == "Storage.clearDataForOrigin"]
        assert len(storage_clears) >= 1, "Should clear storage for origin"
        assert storage_clears[0]["params"]["origin"] == "http://test.com"
        assert storage_clears[0]["params"]["storageTypes"] == "all"

    @pytest.mark.asyncio
    async def test_tab_reset_skips_storage_clear_on_about_blank(self):
        """_cleanup_and_recreate_tab skips storage clear for about:blank."""
        from w8_rl.rollout.env_actor import EnvActorBase

        mock_cdp = Mock()
        storage_calls = []

        async def mock_send(method, params=None, session_id=None):
            if method in ("Network.clearBrowserCookies", "Storage.clearDataForOrigin"):
                storage_calls.append(method)
            if method == "Target.createTarget":
                return {"targetId": "new-tab-123"}
            elif method == "Target.attachToTarget":
                return {"sessionId": "new-session-456"}
            return {}

        mock_cdp.send = AsyncMock(side_effect=mock_send)
        mock_cdp.get_document = AsyncMock(return_value={"root": {"documentURL": "about:blank"}})
        mock_cdp.set_desktop_mode = AsyncMock()

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp
        env._target_id = "old-tab-999"
        env._session_id = "old-session-999"

        await env._cleanup_and_recreate_tab()

        # Should clear cookies but NOT storage for about:blank origin
        assert "Network.clearBrowserCookies" in storage_calls
        assert "Storage.clearDataForOrigin" not in storage_calls


class TestCDPDomainEnables:
    """Tests for Fix D: _enable_cdp_domains helper method."""

    @pytest.fixture
    def mock_cdp_tracking_domains(self):
        """Mock CDP client that tracks domain enable calls."""
        cdp = Mock()
        cdp.enabled_domains = []

        async def mock_send(method, params=None, session_id=None):
            if method.endswith(".enable"):
                cdp.enabled_domains.append({"method": method, "session_id": session_id})
            return {}

        cdp.send = AsyncMock(side_effect=mock_send)
        return cdp

    @pytest.mark.asyncio
    async def test_enable_cdp_domains_enables_core_domains(self, mock_cdp_tracking_domains):
        """_enable_cdp_domains enables Page, DOM, Runtime domains."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_tracking_domains
        env._session_id = "test-session-123"

        await env._enable_cdp_domains()

        enabled = [d["method"] for d in mock_cdp_tracking_domains.enabled_domains]
        assert "Page.enable" in enabled
        assert "DOM.enable" in enabled
        assert "Runtime.enable" in enabled

    @pytest.mark.asyncio
    async def test_enable_cdp_domains_enables_accessibility(self, mock_cdp_tracking_domains):
        """_enable_cdp_domains enables Accessibility domain for semantic rewards."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_tracking_domains
        env._session_id = "test-session-123"

        await env._enable_cdp_domains()

        enabled = [d["method"] for d in mock_cdp_tracking_domains.enabled_domains]
        assert "Accessibility.enable" in enabled, "Accessibility domain required for semantic rewards"

    @pytest.mark.asyncio
    async def test_enable_cdp_domains_enables_network(self, mock_cdp_tracking_domains):
        """_enable_cdp_domains enables Network domain for cookie clearing."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_tracking_domains
        env._session_id = "test-session-123"

        await env._enable_cdp_domains()

        enabled = [d["method"] for d in mock_cdp_tracking_domains.enabled_domains]
        assert "Network.enable" in enabled, "Network domain required for cookie clearing"

    @pytest.mark.asyncio
    async def test_enable_cdp_domains_passes_session_id(self, mock_cdp_tracking_domains):
        """_enable_cdp_domains passes session_id for per_worker_tabs mode."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_tracking_domains
        env._session_id = "test-session-123"

        await env._enable_cdp_domains()

        # All domain enables should have session_id
        for domain_call in mock_cdp_tracking_domains.enabled_domains:
            assert domain_call["session_id"] == "test-session-123", \
                f"{domain_call['method']} should pass session_id in per_worker_tabs mode"

    @pytest.mark.asyncio
    async def test_enable_cdp_domains_no_session_id_for_single_worker(self, mock_cdp_tracking_domains):
        """_enable_cdp_domains passes None session_id for single_worker mode."""
        from w8_rl.rollout.env_actor import EnvActorBase

        config = RolloutConfig(cdp_isolation="single_worker", workers_per_node=1)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp_tracking_domains
        env._session_id = None  # No session in single_worker mode

        await env._enable_cdp_domains()

        # All domain enables should have session_id=None
        for domain_call in mock_cdp_tracking_domains.enabled_domains:
            assert domain_call["session_id"] is None, \
                f"{domain_call['method']} should have session_id=None in single_worker mode"

    @pytest.mark.asyncio
    async def test_enable_cdp_domains_handles_storage_not_available(self):
        """_enable_cdp_domains handles Storage.enable not being available."""
        from w8_rl.rollout.env_actor import EnvActorBase

        mock_cdp = Mock()
        enabled_domains = []

        async def mock_send(method, params=None, session_id=None):
            if method == "Storage.enable":
                raise Exception("Storage domain not available")
            if method.endswith(".enable"):
                enabled_domains.append(method)
            return {}

        mock_cdp.send = AsyncMock(side_effect=mock_send)

        config = RolloutConfig(cdp_isolation="per_worker_tabs", workers_per_node=4)
        env = EnvActorBase(
            env_id=0,
            config=config,
            master_handle=None,
            trainer_handle=None,
        )
        env._cdp = mock_cdp
        env._session_id = "test-session-123"

        # Should not raise even if Storage.enable fails
        await env._enable_cdp_domains()

        # Core domains should still be enabled
        assert "Page.enable" in enabled_domains
        assert "Accessibility.enable" in enabled_domains
