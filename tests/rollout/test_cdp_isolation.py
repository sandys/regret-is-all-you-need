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

    def test_default_is_per_worker_tabs(self):
        """Default cdp_isolation is 'per_worker_tabs' (compatible with any workers_per_node)."""
        # Default: workers_per_node=4, cdp_isolation='per_worker_tabs'
        config = RolloutConfig()
        assert config.cdp_isolation == "per_worker_tabs"
        assert config.workers_per_node == 4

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

        # Mock send to return tab creation results
        async def mock_send(method, params=None):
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

            async def mock_send(method, params=None, _env_id=env_id):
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
    async def test_reset_environment_uses_userspace_reboot(self, mock_cdp_client, mock_reset_metrics):
        """_reset_environment uses userspace reboot for full isolation."""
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
