"""
Tests for CDP BrowserContext-based parallelism.

These tests verify the BrowserContext isolation functionality that enables
parallel RL rollouts without state pollution between them.

Key functionality tested:
- create_browser_context / dispose_browser_context
- create_target_in_context / close_target
- RolloutContext helper class
- rollout_context async context manager
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from w8_rl.browser.cdp_client import CDPClient, RolloutContext


class TestBrowserContextMethods:
    """Test BrowserContext CDP methods."""

    @pytest.fixture
    def mock_cdp(self):
        """Create a CDPClient with mocked send method."""
        cdp = CDPClient(ws_url="ws://localhost:9224")
        cdp.send = AsyncMock()
        return cdp

    @pytest.mark.asyncio
    async def test_create_browser_context(self, mock_cdp):
        """Test create_browser_context calls correct CDP command."""
        mock_cdp.send.return_value = {"browserContextId": "ctx-123"}

        context_id = await mock_cdp.create_browser_context()

        assert context_id == "ctx-123"
        mock_cdp.send.assert_called_once_with(
            "Target.createBrowserContext",
            {"disposeOnDetach": True},
        )

    @pytest.mark.asyncio
    async def test_dispose_browser_context_success(self, mock_cdp):
        """Test dispose_browser_context returns True on success."""
        mock_cdp.send.return_value = {}

        result = await mock_cdp.dispose_browser_context("ctx-123")

        assert result is True
        mock_cdp.send.assert_called_once_with(
            "Target.disposeBrowserContext",
            {"browserContextId": "ctx-123"},
        )

    @pytest.mark.asyncio
    async def test_dispose_browser_context_failure(self, mock_cdp):
        """Test dispose_browser_context returns False on error."""
        mock_cdp.send.side_effect = Exception("Context not found")

        result = await mock_cdp.dispose_browser_context("invalid-ctx")

        assert result is False

    @pytest.mark.asyncio
    async def test_create_target_in_context(self, mock_cdp):
        """Test create_target_in_context creates and attaches to target."""
        mock_cdp.send.side_effect = [
            {"targetId": "target-456"},  # Target.createTarget
            {"sessionId": "session-789"},  # Target.attachToTarget
            {},  # Page.enable
            {},  # DOM.enable
            {},  # Runtime.enable
        ]

        target_id, session_id = await mock_cdp.create_target_in_context(
            "http://example.com",
            "ctx-123",
        )

        assert target_id == "target-456"
        assert session_id == "session-789"

        # Verify calls were made correctly
        calls = mock_cdp.send.call_args_list
        assert len(calls) == 5

        # Check createTarget was called with context
        assert calls[0][0][0] == "Target.createTarget"
        assert calls[0][0][1] == {"url": "http://example.com", "browserContextId": "ctx-123"}

        # Check attachToTarget was called
        assert calls[1][0][0] == "Target.attachToTarget"
        assert calls[1][0][1] == {"targetId": "target-456", "flatten": True}

        # Check domains were enabled with session_id
        assert calls[2][0][0] == "Page.enable"
        assert calls[2][1]["session_id"] == "session-789"

        assert calls[3][0][0] == "DOM.enable"
        assert calls[3][1]["session_id"] == "session-789"

        assert calls[4][0][0] == "Runtime.enable"
        assert calls[4][1]["session_id"] == "session-789"

    @pytest.mark.asyncio
    async def test_close_target_success(self, mock_cdp):
        """Test close_target returns True on success."""
        mock_cdp.send.return_value = {"success": True}

        result = await mock_cdp.close_target("target-456")

        assert result is True
        mock_cdp.send.assert_called_once_with(
            "Target.closeTarget",
            {"targetId": "target-456"},
        )

    @pytest.mark.asyncio
    async def test_close_target_failure(self, mock_cdp):
        """Test close_target returns False on error."""
        mock_cdp.send.side_effect = Exception("Target not found")

        result = await mock_cdp.close_target("invalid-target")

        assert result is False


class TestRolloutContext:
    """Test RolloutContext helper class."""

    @pytest.fixture
    def mock_cdp(self):
        """Create a CDPClient with mocked methods."""
        cdp = CDPClient(ws_url="ws://localhost:9224")
        cdp.navigate = AsyncMock()
        cdp.capture_screenshot = AsyncMock(return_value="base64-data")
        cdp.evaluate = AsyncMock(return_value={"result": {"value": "test"}})
        cdp.set_desktop_mode = AsyncMock()
        cdp.get_document = AsyncMock(return_value={"root": {}})
        cdp.close_target = AsyncMock(return_value=True)
        cdp.dispose_browser_context = AsyncMock(return_value=True)
        return cdp

    @pytest.fixture
    def rollout_ctx(self, mock_cdp):
        """Create a RolloutContext with mocked CDPClient."""
        return RolloutContext(
            context_id="ctx-123",
            target_id="target-456",
            session_id="session-789",
            cdp=mock_cdp,
        )

    @pytest.mark.asyncio
    async def test_navigate(self, rollout_ctx, mock_cdp):
        """Test navigate routes through session_id."""
        await rollout_ctx.navigate("http://example.com", wait_time=2.0)

        mock_cdp.navigate.assert_called_once_with(
            "http://example.com", 2.0, session_id="session-789"
        )

    @pytest.mark.asyncio
    async def test_capture_screenshot(self, rollout_ctx, mock_cdp):
        """Test capture_screenshot routes through session_id."""
        result = await rollout_ctx.capture_screenshot("jpeg")

        assert result == "base64-data"
        mock_cdp.capture_screenshot.assert_called_once_with(
            "jpeg", session_id="session-789"
        )

    @pytest.mark.asyncio
    async def test_evaluate(self, rollout_ctx, mock_cdp):
        """Test evaluate routes through session_id."""
        result = await rollout_ctx.evaluate("document.title")

        assert result == {"result": {"value": "test"}}
        mock_cdp.evaluate.assert_called_once_with(
            "document.title", session_id="session-789"
        )

    @pytest.mark.asyncio
    async def test_set_desktop_mode(self, rollout_ctx, mock_cdp):
        """Test set_desktop_mode routes through session_id."""
        await rollout_ctx.set_desktop_mode(width=1920, height=1080)

        mock_cdp.set_desktop_mode.assert_called_once_with(
            width=1920,
            height=1080,
            device_scale_factor=1.0,
            mobile=False,
            user_agent=None,
            session_id="session-789",
        )

    @pytest.mark.asyncio
    async def test_get_document(self, rollout_ctx, mock_cdp):
        """Test get_document routes through session_id."""
        result = await rollout_ctx.get_document(depth=3)

        assert result == {"root": {}}
        mock_cdp.get_document.assert_called_once_with(3, session_id="session-789")

    @pytest.mark.asyncio
    async def test_close(self, rollout_ctx, mock_cdp):
        """Test close disposes target and context."""
        await rollout_ctx.close()

        mock_cdp.close_target.assert_called_once_with("target-456")
        mock_cdp.dispose_browser_context.assert_called_once_with("ctx-123")


class TestRolloutContextManager:
    """Test rollout_context async context manager."""

    @pytest.mark.asyncio
    async def test_context_manager_creates_and_cleans_up(self):
        """Test rollout_context creates context and cleans up on exit."""
        cdp = CDPClient(ws_url="ws://localhost:9224")
        cdp.create_browser_context = AsyncMock(return_value="ctx-123")
        cdp.create_target_in_context = AsyncMock(return_value=("target-456", "session-789"))
        cdp.close_target = AsyncMock(return_value=True)
        cdp.dispose_browser_context = AsyncMock(return_value=True)

        async with cdp.rollout_context("http://example.com") as ctx:
            assert ctx.context_id == "ctx-123"
            assert ctx.target_id == "target-456"
            assert ctx.session_id == "session-789"
            assert ctx.cdp is cdp

        # Verify cleanup was called
        cdp.close_target.assert_called_once_with("target-456")
        cdp.dispose_browser_context.assert_called_once_with("ctx-123")

    @pytest.mark.asyncio
    async def test_context_manager_cleans_up_on_exception(self):
        """Test rollout_context cleans up even on exception."""
        cdp = CDPClient(ws_url="ws://localhost:9224")
        cdp.create_browser_context = AsyncMock(return_value="ctx-123")
        cdp.create_target_in_context = AsyncMock(return_value=("target-456", "session-789"))
        cdp.close_target = AsyncMock(return_value=True)
        cdp.dispose_browser_context = AsyncMock(return_value=True)

        with pytest.raises(ValueError, match="test error"):
            async with cdp.rollout_context("http://example.com") as ctx:
                raise ValueError("test error")

        # Verify cleanup was still called
        cdp.close_target.assert_called_once_with("target-456")
        cdp.dispose_browser_context.assert_called_once_with("ctx-123")


class TestCDPClientDefaults:
    """Test CDPClient default configuration."""

    def test_default_uses_browser_websocket(self):
        """Test that CDPClient defaults to browser-level WebSocket."""
        cdp = CDPClient()
        assert cdp._use_browser_websocket is True

    def test_can_override_to_page_websocket(self):
        """Test that page-level WebSocket can still be used."""
        cdp = CDPClient(use_browser_websocket=False)
        assert cdp._use_browser_websocket is False


class TestParallelContextIsolation:
    """Test that parallel contexts are isolated."""

    @pytest.mark.asyncio
    async def test_multiple_contexts_have_unique_ids(self):
        """Test that multiple contexts get different IDs."""
        cdp = CDPClient(ws_url="ws://localhost:9224")
        context_ids = ["ctx-1", "ctx-2", "ctx-3"]
        cdp.create_browser_context = AsyncMock(side_effect=context_ids)
        cdp.create_target_in_context = AsyncMock(
            side_effect=[
                ("t1", "s1"),
                ("t2", "s2"),
                ("t3", "s3"),
            ]
        )
        cdp.close_target = AsyncMock(return_value=True)
        cdp.dispose_browser_context = AsyncMock(return_value=True)

        contexts = []
        for i in range(3):
            ctx_id = await cdp.create_browser_context()
            target_id, session_id = await cdp.create_target_in_context(
                "http://example.com", ctx_id
            )
            contexts.append((ctx_id, target_id, session_id))

        # All contexts should be unique
        assert len(set(c[0] for c in contexts)) == 3
        assert len(set(c[1] for c in contexts)) == 3
        assert len(set(c[2] for c in contexts)) == 3

    @pytest.mark.asyncio
    async def test_concurrent_rollout_contexts(self):
        """Test that multiple rollout contexts can run concurrently."""
        cdp = CDPClient(ws_url="ws://localhost:9224")

        call_count = 0

        async def mock_create_context():
            nonlocal call_count
            call_count += 1
            return f"ctx-{call_count}"

        async def mock_create_target(url, ctx_id):
            return (f"target-{ctx_id}", f"session-{ctx_id}")

        cdp.create_browser_context = mock_create_context
        cdp.create_target_in_context = mock_create_target
        cdp.close_target = AsyncMock(return_value=True)
        cdp.dispose_browser_context = AsyncMock(return_value=True)

        async def use_context(cdp, idx):
            async with cdp.rollout_context(f"http://task{idx}.com") as ctx:
                # Simulate some work
                await asyncio.sleep(0.01)
                return ctx.context_id

        # Run 5 contexts concurrently
        results = await asyncio.gather(*[use_context(cdp, i) for i in range(5)])

        # All should have completed with unique context IDs
        assert len(results) == 5
        assert len(set(results)) == 5  # All unique


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
