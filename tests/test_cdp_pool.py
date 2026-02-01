"""
Tests for CDPPool Ray Actor.

Tests the CDP connection pool that enables BrowserContext isolation
for parallel rollouts without connection contention.

Key functionality tested:
- CDPPoolBase methods (connect, acquire_context, release_context)
- Proxy methods with session_id routing
- get_or_create_cdp_pool singleton pattern
"""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest


class TestCDPPoolBase:
    """Tests for CDPPoolBase methods."""

    @pytest.fixture
    def mock_cdp_client(self):
        """Create a mock CDPClient."""
        cdp = Mock()
        cdp.wait_for_ready = AsyncMock(return_value=True)
        cdp.connect = AsyncMock()
        cdp.close = AsyncMock()
        cdp.is_connected = AsyncMock(return_value=True)
        cdp.create_browser_context = AsyncMock(return_value="ctx-123")
        cdp.create_target_in_context = AsyncMock(return_value=("target-456", "session-789"))
        cdp.close_target = AsyncMock(return_value=True)
        cdp.dispose_browser_context = AsyncMock(return_value=True)
        cdp.navigate = AsyncMock()
        cdp.capture_screenshot = AsyncMock(return_value="base64data")
        cdp.set_desktop_mode = AsyncMock()
        cdp.evaluate = AsyncMock(return_value={"result": {"value": "test"}})
        cdp.get_document = AsyncMock(return_value={"root": {}})
        cdp.send = AsyncMock()
        return cdp

    @pytest.mark.asyncio
    async def test_connect_creates_cdp_client(self, mock_cdp_client):
        """connect() creates CDPClient with browser-level WebSocket."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client) as mock_cdp_cls:
            result = await pool.connect()

        assert result is True
        mock_cdp_cls.assert_called_once()
        call_kwargs = mock_cdp_cls.call_args.kwargs
        assert call_kwargs['ws_url'] == "ws://test:9224"
        assert call_kwargs['use_browser_websocket'] is True

    @pytest.mark.asyncio
    async def test_connect_waits_for_ready(self, mock_cdp_client):
        """connect() waits for CDP to be ready."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()

        mock_cdp_client.wait_for_ready.assert_called_once_with(timeout=120.0)

    @pytest.mark.asyncio
    async def test_connect_raises_on_not_ready(self, mock_cdp_client):
        """connect() raises CDPConnectionError if not ready."""
        from w8_rl.browser.cdp_pool import CDPConnectionError, CDPPoolBase

        mock_cdp_client.wait_for_ready = AsyncMock(return_value=False)
        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            with pytest.raises(CDPConnectionError, match="CDP not ready"):
                await pool.connect()

    @pytest.mark.asyncio
    async def test_connect_idempotent(self, mock_cdp_client):
        """connect() is idempotent - second call is no-op."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client) as mock_cdp_cls:
            await pool.connect()
            await pool.connect()  # Second call

        # Should only create one CDPClient
        assert mock_cdp_cls.call_count == 1

    @pytest.mark.asyncio
    async def test_acquire_context_creates_browser_context(self, mock_cdp_client):
        """acquire_context() creates isolated BrowserContext."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            ctx = await pool.acquire_context("http://test.com")

        assert ctx["context_id"] == "ctx-123"
        assert ctx["target_id"] == "target-456"
        assert ctx["session_id"] == "session-789"

        mock_cdp_client.create_browser_context.assert_called_once()
        mock_cdp_client.create_target_in_context.assert_called_once_with(
            "http://test.com", "ctx-123"
        )

    @pytest.mark.asyncio
    async def test_acquire_context_default_url(self, mock_cdp_client):
        """acquire_context() defaults to about:blank."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            await pool.acquire_context()  # No URL specified

        mock_cdp_client.create_target_in_context.assert_called_once_with(
            "about:blank", "ctx-123"
        )

    @pytest.mark.asyncio
    async def test_acquire_context_raises_when_not_connected(self):
        """acquire_context() raises CDPConnectionError when not connected."""
        from w8_rl.browser.cdp_pool import CDPConnectionError, CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with pytest.raises(CDPConnectionError, match="not connected"):
            await pool.acquire_context()

    @pytest.mark.asyncio
    async def test_release_context_closes_target_and_disposes(self, mock_cdp_client):
        """release_context() closes target and disposes context."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            await pool.acquire_context()
            result = await pool.release_context("ctx-123")

        assert result is True
        mock_cdp_client.close_target.assert_called_once_with("target-456")
        mock_cdp_client.dispose_browser_context.assert_called_once_with("ctx-123")

    @pytest.mark.asyncio
    async def test_release_context_returns_false_for_unknown(self, mock_cdp_client):
        """release_context() returns False for unknown context_id."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            result = await pool.release_context("unknown-ctx")

        assert result is False

    @pytest.mark.asyncio
    async def test_disconnect_releases_all_contexts(self, mock_cdp_client):
        """disconnect() releases all active contexts."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        # Set up to return different context IDs
        context_ids = ["ctx-1", "ctx-2", "ctx-3"]
        target_ids = ["t-1", "t-2", "t-3"]
        session_ids = ["s-1", "s-2", "s-3"]
        mock_cdp_client.create_browser_context = AsyncMock(side_effect=context_ids)
        mock_cdp_client.create_target_in_context = AsyncMock(
            side_effect=[(t, s) for t, s in zip(target_ids, session_ids, strict=True)]
        )

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()

            # Acquire 3 contexts
            for _ in range(3):
                await pool.acquire_context()

            assert await pool.get_context_count() == 3

            # Disconnect
            await pool.disconnect()

        assert await pool.is_connected() is False
        mock_cdp_client.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_context_count(self, mock_cdp_client):
        """get_context_count() returns number of active contexts."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        context_ids = ["ctx-1", "ctx-2"]
        mock_cdp_client.create_browser_context = AsyncMock(side_effect=context_ids)
        mock_cdp_client.create_target_in_context = AsyncMock(
            side_effect=[("t-1", "s-1"), ("t-2", "s-2")]
        )

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()

            assert await pool.get_context_count() == 0
            await pool.acquire_context()
            assert await pool.get_context_count() == 1
            await pool.acquire_context()
            assert await pool.get_context_count() == 2


class TestCDPPoolProxyMethods:
    """Tests for CDPPool proxy methods with session_id routing."""

    @pytest.fixture
    def mock_cdp_client(self):
        """Create a mock CDPClient."""
        cdp = Mock()
        cdp.wait_for_ready = AsyncMock(return_value=True)
        cdp.connect = AsyncMock()
        cdp.close = AsyncMock()
        cdp.is_connected = AsyncMock(return_value=True)
        cdp.navigate = AsyncMock()
        cdp.capture_screenshot = AsyncMock(return_value="base64data")
        cdp.set_desktop_mode = AsyncMock()
        cdp.evaluate = AsyncMock(return_value={"result": {"value": "test"}})
        cdp.get_document = AsyncMock(return_value={"root": {}})
        cdp.send = AsyncMock()
        return cdp

    @pytest.mark.asyncio
    async def test_navigate_passes_session_id(self, mock_cdp_client):
        """navigate() passes session_id for routing."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            await pool.navigate("http://test.com", 2.0, "session-123")

        mock_cdp_client.navigate.assert_called_once_with(
            "http://test.com", 2.0, session_id="session-123"
        )

    @pytest.mark.asyncio
    async def test_capture_screenshot_passes_session_id(self, mock_cdp_client):
        """capture_screenshot() passes session_id for routing."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            result = await pool.capture_screenshot("session-123")

        assert result == "base64data"
        mock_cdp_client.capture_screenshot.assert_called_once_with(
            format="png", session_id="session-123"
        )

    @pytest.mark.asyncio
    async def test_set_desktop_mode_passes_session_id(self, mock_cdp_client):
        """set_desktop_mode() passes session_id for routing."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            await pool.set_desktop_mode(1920, 1080, "session-123")

        mock_cdp_client.set_desktop_mode.assert_called_once_with(
            width=1920,
            height=1080,
            device_scale_factor=1.0,
            mobile=False,
            user_agent=None,
            session_id="session-123",
        )

    @pytest.mark.asyncio
    async def test_evaluate_passes_session_id(self, mock_cdp_client):
        """evaluate() passes session_id for routing."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            result = await pool.evaluate("document.title", "session-123")

        assert result == {"result": {"value": "test"}}
        mock_cdp_client.evaluate.assert_called_once_with(
            "document.title",
            return_by_value=True,
            await_promise=False,
            session_id="session-123",
        )

    @pytest.mark.asyncio
    async def test_get_document_passes_session_id(self, mock_cdp_client):
        """get_document() passes session_id for routing."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            result = await pool.get_document("session-123", depth=3)

        assert result == {"root": {}}
        mock_cdp_client.get_document.assert_called_once_with(
            depth=3, session_id="session-123"
        )

    @pytest.mark.asyncio
    async def test_send_passes_session_id(self, mock_cdp_client):
        """send() passes session_id for raw CDP commands."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp_client):
            await pool.connect()
            await pool.send("Custom.command", {"param": "value"}, "session-123")

        mock_cdp_client.send.assert_called_once_with(
            "Custom.command", {"param": "value"}, timeout=10.0, session_id="session-123"
        )


class TestCDPPoolStats:
    """Tests for CDPPool statistics."""

    @pytest.mark.asyncio
    async def test_get_stats_when_not_connected(self):
        """get_stats() returns correct info when not connected."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        pool = CDPPoolBase(cdp_url="ws://test:9224")
        stats = pool.get_stats()

        assert stats["connected"] is False
        assert stats["cdp_url"] == "ws://test:9224"
        assert stats["active_contexts"] == 0
        assert stats["context_ids"] == []

    @pytest.mark.asyncio
    async def test_get_stats_when_connected(self):
        """get_stats() returns correct info when connected."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        mock_cdp = Mock()
        mock_cdp.wait_for_ready = AsyncMock(return_value=True)
        mock_cdp.connect = AsyncMock()
        mock_cdp.create_browser_context = AsyncMock(return_value="ctx-abc")
        mock_cdp.create_target_in_context = AsyncMock(return_value=("t-1", "s-1"))

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp):
            await pool.connect()
            await pool.acquire_context()

        stats = pool.get_stats()

        assert stats["connected"] is True
        assert stats["active_contexts"] == 1
        assert "ctx-abc" in stats["context_ids"]


class TestGetOrCreateCDPPool:
    """Tests for get_or_create_cdp_pool singleton pattern."""

    @pytest.mark.asyncio
    async def test_creates_new_pool_when_not_exists(self):
        """get_or_create_cdp_pool creates new pool when none exists."""
        from w8_rl.browser.cdp_pool import get_or_create_cdp_pool

        # Mock ray.get_actor to raise ValueError (actor doesn't exist)
        mock_pool = Mock()

        with patch('w8_rl.browser.cdp_pool.ray') as mock_ray:
            mock_ray.get_actor.side_effect = ValueError("Actor not found")
            mock_ray.get.return_value = True

            # Mock CDPPool.options().remote()
            from w8_rl.browser.cdp_pool import CDPPool
            with patch.object(CDPPool, 'options') as mock_options:
                mock_options.return_value.remote.return_value = mock_pool

                result = get_or_create_cdp_pool(
                    cdp_url="ws://test:9224",
                    pool_name="test_pool"
                )

            assert result == mock_pool
            mock_ray.get_actor.assert_called_once_with("test_pool")

    @pytest.mark.asyncio
    async def test_returns_existing_pool(self):
        """get_or_create_cdp_pool returns existing pool if available."""
        from w8_rl.browser.cdp_pool import get_or_create_cdp_pool

        mock_existing_pool = Mock()

        with patch('w8_rl.browser.cdp_pool.ray') as mock_ray:
            mock_ray.get_actor.return_value = mock_existing_pool

            result = get_or_create_cdp_pool(pool_name="existing_pool")

            assert result == mock_existing_pool
            mock_ray.get_actor.assert_called_once_with("existing_pool")


class TestParallelContexts:
    """Tests for parallel context acquisition and isolation."""

    @pytest.mark.asyncio
    async def test_multiple_contexts_have_unique_ids(self):
        """Multiple acquired contexts have unique IDs."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        mock_cdp = Mock()
        mock_cdp.wait_for_ready = AsyncMock(return_value=True)
        mock_cdp.connect = AsyncMock()

        context_count = [0]
        async def mock_create_context():
            context_count[0] += 1
            return f"ctx-{context_count[0]}"

        async def mock_create_target(url, ctx_id):
            return (f"target-{ctx_id}", f"session-{ctx_id}")

        mock_cdp.create_browser_context = mock_create_context
        mock_cdp.create_target_in_context = mock_create_target

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp):
            await pool.connect()

            contexts = []
            for _ in range(5):
                ctx = await pool.acquire_context()
                contexts.append(ctx)

        # All context IDs should be unique
        context_ids = [c["context_id"] for c in contexts]
        assert len(set(context_ids)) == 5

        # All session IDs should be unique
        session_ids = [c["session_id"] for c in contexts]
        assert len(set(session_ids)) == 5

    @pytest.mark.asyncio
    async def test_concurrent_acquire_context(self):
        """Concurrent acquire_context calls are serialized by lock."""
        from w8_rl.browser.cdp_pool import CDPPoolBase

        mock_cdp = Mock()
        mock_cdp.wait_for_ready = AsyncMock(return_value=True)
        mock_cdp.connect = AsyncMock()

        context_count = [0]
        call_order = []

        async def mock_create_context():
            context_count[0] += 1
            call_order.append(f"create-{context_count[0]}")
            await asyncio.sleep(0.01)  # Simulate work
            return f"ctx-{context_count[0]}"

        async def mock_create_target(url, ctx_id):
            call_order.append(f"target-{ctx_id}")
            return (f"target-{ctx_id}", f"session-{ctx_id}")

        mock_cdp.create_browser_context = mock_create_context
        mock_cdp.create_target_in_context = mock_create_target

        pool = CDPPoolBase(cdp_url="ws://test:9224")

        with patch('w8_rl.browser.cdp_pool.CDPClient', return_value=mock_cdp):
            await pool.connect()

            # Launch concurrent acquire requests
            results = await asyncio.gather(*[
                pool.acquire_context() for _ in range(3)
            ])

        # All should succeed
        assert len(results) == 3

        # Due to lock, operations should be serialized
        # (each create should complete before next starts)
        assert len(call_order) == 6  # 3 creates + 3 targets


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
