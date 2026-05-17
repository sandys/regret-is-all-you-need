"""
CDP connection pool for parallel rollouts.

Provides a singleton CDPClient manager that enables multiple isolated
BrowserContexts to share a single WebSocket connection to the browser.

This solves the CDP connection contention problem where 8 actors fight
for 1 WebSocket, causing timeouts and connection failures.

Architecture:
    Before (broken):
        EnvActor_1 → CDPClient_1 ─┐
        EnvActor_2 → CDPClient_2 ─┼─ ALL FIGHT FOR SAME BROWSER
        ...                       │
        EnvActor_8 → CDPClient_8 ─┘

    After (fixed):
        Shared CDPPool (1 per sidecar) ─── Single Browser WebSocket
            ├─ BrowserContext_1 → session_id routing
            ├─ BrowserContext_2 → session_id routing
            ...
            └─ BrowserContext_8 → session_id routing
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import ray

from w8_rl.browser.cdp_client import CDPClient, CDPConnectionError

logger = logging.getLogger(__name__)


@dataclass
class PooledContext:
    """Represents an isolated browser context acquired from the pool."""
    context_id: str
    target_id: str
    session_id: str


class CDPPoolBase:
    """
    Base class for CDP connection pool.

    Manages a single browser-level WebSocket connection and provides
    isolated BrowserContexts for each rollout.

    Each BrowserContext has separate:
    - Cookies
    - localStorage / IndexedDB
    - Cache storage
    - Network socket pool

    This enables parallel rollouts without state pollution.
    """

    def __init__(
        self,
        cdp_url: str = "ws://localhost:9224",
        max_retries: int = 30,
        initial_delay: float = 1.0,
    ):
        """
        Initialize the CDP pool.

        Args:
            cdp_url: WebSocket URL for CDP connection
            max_retries: Max connection retry attempts
            initial_delay: Initial retry delay in seconds
        """
        self._cdp_url = cdp_url
        self._max_retries = max_retries
        self._initial_delay = initial_delay
        self._cdp: CDPClient | None = None
        self._contexts: dict[str, PooledContext] = {}
        self._lock = asyncio.Lock()
        self._connected = False
        self._browser_context_supported = False

    async def connect(self) -> bool:
        """
        Connect shared CDPClient to browser.

        Uses browser-level WebSocket for sessionId routing.
        Tests BrowserContext support during connection.

        Returns:
            True if connection succeeded and BrowserContext is supported,
            False if connected but BrowserContext is NOT supported (mobile Chrome)
        """
        async with self._lock:
            if self._connected and self._cdp is not None:
                # Already connected
                return self._browser_context_supported

            logger.info(f"CDPPool connecting to {self._cdp_url}")

            self._cdp = CDPClient(
                ws_url=self._cdp_url,
                max_retries=self._max_retries,
                initial_delay=self._initial_delay,
                use_browser_websocket=True,  # CRITICAL: browser-level for sessionId routing
            )

            # Wait for CDP to be ready
            if not await self._cdp.wait_for_ready(timeout=120.0):
                raise CDPConnectionError(f"CDP not ready at {self._cdp_url}")

            # Connect to browser-level WebSocket
            await self._cdp.connect()

            self._connected = True

            # Test BrowserContext support (mobile Chrome doesn't support it)
            self._browser_context_supported = await self._test_browser_context_support()
            if not self._browser_context_supported:
                logger.warning(
                    "CDPPool: BrowserContext NOT supported (mobile Chrome limitation). "
                    "Falling back to legacy mode without context isolation."
                )
                return False

            logger.info("CDPPool connected successfully with BrowserContext support")
            return True

    async def _test_browser_context_support(self) -> bool:
        """
        Test if the browser supports Target.createBrowserContext.

        Mobile Chrome (Android) does NOT support BrowserContext isolation.
        Desktop Chrome and headless Chrome DO support it.

        Returns:
            True if BrowserContext is supported
        """
        if not self._cdp:
            return False

        try:
            # Try to create a test context
            context_id = await self._cdp.create_browser_context()
            if context_id:
                # Clean up the test context
                await self._cdp.dispose_browser_context(context_id)
                logger.debug("CDPPool: BrowserContext support confirmed")
                return True
            return False
        except Exception as e:
            logger.debug(f"CDPPool: BrowserContext not supported: {e}")
            return False

    def is_browser_context_supported(self) -> bool:
        """Check if BrowserContext isolation is supported."""
        return self._browser_context_supported

    async def disconnect(self) -> None:
        """Disconnect from browser and release all contexts."""
        async with self._lock:
            if not self._connected:
                return

            logger.info("CDPPool disconnecting...")

            # Release all contexts
            for context_id in list(self._contexts.keys()):
                ctx = self._contexts.pop(context_id, None)
                if ctx:
                    try:
                        await self._cdp.close_target(ctx.target_id)
                        await self._cdp.dispose_browser_context(ctx.context_id)
                    except Exception as e:
                        logger.warning(f"Error releasing context {context_id}: {e}")

            # Close CDP connection
            if self._cdp:
                await self._cdp.close()
                self._cdp = None

            self._connected = False
            logger.info("CDPPool disconnected")

    async def is_connected(self) -> bool:
        """Check if pool is connected."""
        if not self._connected or self._cdp is None:
            return False
        return await self._cdp.is_connected()

    async def acquire_context(self, url: str = "about:blank") -> dict:
        """
        Create isolated BrowserContext for a rollout.

        Each context has separate cookies, localStorage, cache, etc.

        Args:
            url: Initial URL to navigate to (default: about:blank)

        Returns:
            Dict with context_id, target_id, session_id
        """
        if not self._connected or self._cdp is None:
            raise CDPConnectionError("CDPPool not connected")

        async with self._lock:
            # Create isolated browser context
            context_id = await self._cdp.create_browser_context()

            # Create target (tab) in context
            target_id, session_id = await self._cdp.create_target_in_context(
                url, context_id
            )

            # Store context info
            ctx = PooledContext(
                context_id=context_id,
                target_id=target_id,
                session_id=session_id,
            )
            self._contexts[context_id] = ctx

            logger.debug(
                f"CDPPool acquired context: context_id={context_id}, "
                f"target_id={target_id}, session_id={session_id}"
            )

            return {
                "context_id": context_id,
                "target_id": target_id,
                "session_id": session_id,
            }

    async def release_context(self, context_id: str) -> bool:
        """
        Release BrowserContext after rollout completes.

        Args:
            context_id: Context ID from acquire_context()

        Returns:
            True if released successfully
        """
        if not self._cdp:
            return False

        async with self._lock:
            ctx = self._contexts.pop(context_id, None)
            if not ctx:
                logger.warning(f"CDPPool: context {context_id} not found")
                return False

            try:
                # Close the tab first
                await self._cdp.close_target(ctx.target_id)
                # Dispose the context
                await self._cdp.dispose_browser_context(ctx.context_id)
                logger.debug(f"CDPPool released context: {context_id}")
                return True
            except Exception as e:
                logger.warning(f"CDPPool: error releasing context {context_id}: {e}")
                return False

    async def get_context_count(self) -> int:
        """Get number of active contexts."""
        return len(self._contexts)

    # =========================================================================
    # Proxy methods that accept session_id for routing
    # =========================================================================

    async def navigate(
        self,
        url: str,
        wait_time: float,
        session_id: str,
    ) -> None:
        """
        Navigate to URL in a specific context.

        Args:
            url: URL to navigate to
            wait_time: Time to wait after navigation
            session_id: Session ID for routing to correct tab
        """
        if not self._cdp:
            raise CDPConnectionError("CDPPool not connected")
        await self._cdp.navigate(url, wait_time, session_id=session_id)

    async def capture_screenshot(
        self,
        session_id: str,
        format: str = "png",
    ) -> str:
        """
        Capture screenshot from a specific context.

        Args:
            session_id: Session ID for routing
            format: Image format (png or jpeg)

        Returns:
            Base64-encoded screenshot
        """
        if not self._cdp:
            raise CDPConnectionError("CDPPool not connected")
        return await self._cdp.capture_screenshot(format=format, session_id=session_id)

    async def set_desktop_mode(
        self,
        width: int,
        height: int,
        session_id: str,
        device_scale_factor: float = 1.0,
        mobile: bool = False,
        user_agent: str | None = None,
    ) -> None:
        """
        Set desktop viewport in a specific context.

        Args:
            width: Viewport width
            height: Viewport height
            session_id: Session ID for routing
            device_scale_factor: Device scale factor
            mobile: Mobile emulation mode
            user_agent: User agent string
        """
        if not self._cdp:
            raise CDPConnectionError("CDPPool not connected")
        await self._cdp.set_desktop_mode(
            width=width,
            height=height,
            device_scale_factor=device_scale_factor,
            mobile=mobile,
            user_agent=user_agent,
            session_id=session_id,
        )

    async def evaluate(
        self,
        expression: str,
        session_id: str,
        return_by_value: bool = True,
        await_promise: bool = False,
    ) -> dict:
        """
        Evaluate JavaScript in a specific context.

        Args:
            expression: JavaScript expression
            session_id: Session ID for routing
            return_by_value: Return result by value
            await_promise: Wait for promise resolution

        Returns:
            Evaluation result
        """
        if not self._cdp:
            raise CDPConnectionError("CDPPool not connected")
        return await self._cdp.evaluate(
            expression,
            return_by_value=return_by_value,
            await_promise=await_promise,
            session_id=session_id,
        )

    async def get_document(
        self,
        session_id: str,
        depth: int = -1,
    ) -> dict:
        """
        Get DOM document from a specific context.

        Args:
            session_id: Session ID for routing
            depth: Depth of tree to return (-1 = full tree)

        Returns:
            Document root node
        """
        if not self._cdp:
            raise CDPConnectionError("CDPPool not connected")
        return await self._cdp.get_document(depth=depth, session_id=session_id)

    async def send(
        self,
        method: str,
        params: dict | None = None,
        session_id: str | None = None,
        timeout: float = 10.0,
    ) -> Any:
        """
        Send raw CDP command.

        Args:
            method: CDP method name
            params: CDP method parameters
            session_id: Session ID for routing (optional)
            timeout: Timeout in seconds

        Returns:
            CDP response
        """
        if not self._cdp:
            raise CDPConnectionError("CDPPool not connected")
        return await self._cdp.send(
            method, params, timeout=timeout, session_id=session_id
        )

    def get_stats(self) -> dict[str, Any]:
        """Get pool statistics."""
        return {
            "connected": self._connected,
            "cdp_url": self._cdp_url,
            "active_contexts": len(self._contexts),
            "context_ids": list(self._contexts.keys()),
        }


@ray.remote(num_cpus=0.1, max_restarts=3)
class CDPPool(CDPPoolBase):
    """
    Ray Actor wrapper for CDPPoolBase.

    Singleton CDPClient manager for parallel rollouts.

    Creates ONE browser-level WebSocket connection and provides
    isolated BrowserContexts for each rollout via sessionId routing.

    Usage:
        # Create pool
        cdp_pool = CDPPool.remote(cdp_url="ws://griddly-android-world:9224")
        await ray.get(cdp_pool.connect.remote())

        # Acquire context for rollout
        ctx = await ray.get(cdp_pool.acquire_context.remote("http://task:8000"))
        session_id = ctx["session_id"]

        # Use session_id for all CDP operations
        await ray.get(cdp_pool.navigate.remote(url, wait_time, session_id))
        screenshot = await ray.get(cdp_pool.capture_screenshot.remote(session_id))

        # Release when done
        await ray.get(cdp_pool.release_context.remote(ctx["context_id"]))
    """
    pass


def get_or_create_cdp_pool(
    cdp_url: str = "ws://localhost:9224",
    pool_name: str = "cdp_pool",
) -> ray.actor.ActorHandle:
    """
    Get existing CDPPool or create a new one.

    Uses Ray's named actors to ensure singleton per name.

    Args:
        cdp_url: WebSocket URL for CDP connection
        pool_name: Name for the Ray actor (for singleton lookup)

    Returns:
        Ray actor handle for CDPPool
    """
    try:
        # Try to get existing pool
        return ray.get_actor(pool_name)
    except ValueError:
        # Create new pool
        return CDPPool.options(name=pool_name, lifetime="detached").remote(
            cdp_url=cdp_url
        )
