"""
Multi-emulator pool for parallel rollouts with full isolation.

Provides a pool of Android emulators, each with its own CDPClient.
Rollouts are distributed round-robin across emulators for true isolation
without requiring BrowserContext support.

Architecture:
    EmulatorPool
        ├─ Emulator 0 (griddly-android-world:9224) → CDPClient_0
        │   └─ Rollout 0, 2, 4, 6...
        └─ Emulator 1 (griddly-android-world-1:9224) → CDPClient_1
            └─ Rollout 1, 3, 5, 7...
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Optional

import ray

from w8_rl.browser.cdp_client import CDPClient, CDPConnectionError

logger = logging.getLogger(__name__)


@dataclass
class EmulatorSlot:
    """Represents a single emulator in the pool."""
    emulator_id: int
    cdp_url: str
    cdp: Optional[CDPClient] = None
    session_id: Optional[str] = None
    target_id: Optional[str] = None
    in_use: bool = False


class EmulatorPoolBase:
    """
    Pool of Android emulators for parallel rollouts.

    Each emulator provides full isolation (separate cookies, localStorage, etc.)
    without requiring BrowserContext support from the browser.
    """

    def __init__(
        self,
        cdp_urls: list[str],
        max_retries: int = 30,
        initial_delay: float = 1.0,
    ):
        """
        Initialize the emulator pool.

        Args:
            cdp_urls: List of CDP WebSocket URLs (one per emulator)
            max_retries: Max connection retry attempts per emulator
            initial_delay: Initial retry delay in seconds
        """
        self._cdp_urls = cdp_urls
        self._max_retries = max_retries
        self._initial_delay = initial_delay
        self._slots: list[EmulatorSlot] = []
        self._lock = asyncio.Lock()
        self._connected = False
        self._next_slot = 0  # Round-robin counter

    @property
    def num_emulators(self) -> int:
        """Get number of emulators in the pool."""
        return len(self._cdp_urls)

    async def connect(self) -> int:
        """
        Connect to all emulators in the pool.

        Returns:
            Number of successfully connected emulators
        """
        async with self._lock:
            if self._connected:
                return len([s for s in self._slots if s.cdp is not None])

            logger.info(f"EmulatorPool connecting to {len(self._cdp_urls)} emulators...")

            self._slots = []
            connected_count = 0

            for i, cdp_url in enumerate(self._cdp_urls):
                slot = EmulatorSlot(
                    emulator_id=i,
                    cdp_url=cdp_url,
                )

                try:
                    cdp = CDPClient(
                        ws_url=cdp_url,
                        max_retries=self._max_retries,
                        initial_delay=self._initial_delay,
                        use_browser_websocket=False,  # Page-level for simplicity
                    )

                    if await cdp.wait_for_ready(timeout=120.0):
                        await cdp.connect()
                        slot.cdp = cdp
                        connected_count += 1
                        logger.info(f"EmulatorPool: Connected to emulator {i} at {cdp_url}")
                    else:
                        logger.warning(f"EmulatorPool: Emulator {i} not ready at {cdp_url}")
                except Exception as e:
                    logger.warning(f"EmulatorPool: Failed to connect to emulator {i}: {e}")

                self._slots.append(slot)

            self._connected = True
            logger.info(f"EmulatorPool connected: {connected_count}/{len(self._cdp_urls)} emulators")
            return connected_count

    async def disconnect(self) -> None:
        """Disconnect from all emulators."""
        async with self._lock:
            if not self._connected:
                return

            logger.info("EmulatorPool disconnecting...")

            for slot in self._slots:
                if slot.cdp:
                    try:
                        await slot.cdp.close()
                    except Exception as e:
                        logger.warning(f"Error closing emulator {slot.emulator_id}: {e}")
                    slot.cdp = None

            self._slots = []
            self._connected = False
            logger.info("EmulatorPool disconnected")

    async def acquire(self) -> dict:
        """
        Acquire an emulator slot for a rollout.

        Returns:
            Dict with emulator_id, cdp_url, session_id (if available)

        Raises:
            CDPConnectionError: If no emulators are available
        """
        async with self._lock:
            if not self._connected:
                raise CDPConnectionError("EmulatorPool not connected")

            # Find an available slot (round-robin with fallback)
            attempts = 0
            while attempts < len(self._slots):
                slot = self._slots[self._next_slot]
                self._next_slot = (self._next_slot + 1) % len(self._slots)

                if slot.cdp is not None and not slot.in_use:
                    slot.in_use = True

                    # Create a new tab for this rollout
                    try:
                        result = await slot.cdp.send("Target.createTarget", {
                            "url": "about:blank"
                        })
                        slot.target_id = result.get("targetId")

                        # Attach to get session_id
                        attach_result = await slot.cdp.send("Target.attachToTarget", {
                            "targetId": slot.target_id,
                            "flatten": True
                        })
                        slot.session_id = attach_result.get("sessionId")

                        logger.debug(
                            f"EmulatorPool: Acquired emulator {slot.emulator_id}, "
                            f"target={slot.target_id}, session={slot.session_id}"
                        )
                    except Exception as e:
                        logger.warning(f"Failed to create tab on emulator {slot.emulator_id}: {e}")
                        slot.in_use = False
                        attempts += 1
                        continue

                    return {
                        "emulator_id": slot.emulator_id,
                        "cdp_url": slot.cdp_url,
                        "target_id": slot.target_id,
                        "session_id": slot.session_id,
                    }

                attempts += 1

            raise CDPConnectionError("No emulators available in pool")

    async def release(self, emulator_id: int) -> bool:
        """
        Release an emulator slot after rollout completes.

        Args:
            emulator_id: ID of the emulator to release

        Returns:
            True if released successfully
        """
        async with self._lock:
            if emulator_id >= len(self._slots):
                return False

            slot = self._slots[emulator_id]

            # Close the tab
            if slot.cdp and slot.target_id:
                try:
                    await slot.cdp.send("Target.closeTarget", {
                        "targetId": slot.target_id
                    })
                except Exception as e:
                    logger.warning(f"Error closing tab on emulator {emulator_id}: {e}")

            slot.target_id = None
            slot.session_id = None
            slot.in_use = False

            logger.debug(f"EmulatorPool: Released emulator {emulator_id}")
            return True

    async def clear_state(self, emulator_id: int) -> bool:
        """
        Clear browser state on an emulator (cookies, cache, storage).

        Call this between rollouts if reusing the same tab.

        Args:
            emulator_id: ID of the emulator to clear

        Returns:
            True if cleared successfully
        """
        async with self._lock:
            if emulator_id >= len(self._slots):
                return False

            slot = self._slots[emulator_id]
            if not slot.cdp:
                return False

            try:
                # Clear cookies
                await slot.cdp.send("Network.clearBrowserCookies", session_id=slot.session_id)

                # Clear cache
                await slot.cdp.send("Network.clearBrowserCache", session_id=slot.session_id)

                # Clear storage for all origins
                await slot.cdp.send("Storage.clearDataForOrigin", {
                    "origin": "*",
                    "storageTypes": "all"
                }, session_id=slot.session_id)

                logger.debug(f"EmulatorPool: Cleared state on emulator {emulator_id}")
                return True
            except Exception as e:
                logger.warning(f"Failed to clear state on emulator {emulator_id}: {e}")
                return False

    # =========================================================================
    # Proxy methods that route to the correct emulator
    # =========================================================================

    async def navigate(
        self,
        emulator_id: int,
        url: str,
        wait_time: float = 2.0,
    ) -> None:
        """Navigate to URL on a specific emulator."""
        slot = self._slots[emulator_id]
        if not slot.cdp:
            raise CDPConnectionError(f"Emulator {emulator_id} not connected")
        await slot.cdp.navigate(url, wait_time, session_id=slot.session_id)

    async def capture_screenshot(
        self,
        emulator_id: int,
        format: str = "png",
    ) -> str:
        """Capture screenshot from a specific emulator."""
        slot = self._slots[emulator_id]
        if not slot.cdp:
            raise CDPConnectionError(f"Emulator {emulator_id} not connected")
        return await slot.cdp.capture_screenshot(format=format, session_id=slot.session_id)

    async def set_viewport(
        self,
        emulator_id: int,
        width: int,
        height: int,
        device_scale_factor: float = 1.0,
        mobile: bool = False,
    ) -> None:
        """Set viewport on a specific emulator."""
        slot = self._slots[emulator_id]
        if not slot.cdp:
            raise CDPConnectionError(f"Emulator {emulator_id} not connected")
        await slot.cdp.set_desktop_mode(
            width=width,
            height=height,
            device_scale_factor=device_scale_factor,
            mobile=mobile,
            session_id=slot.session_id,
        )

    async def evaluate(
        self,
        emulator_id: int,
        expression: str,
        return_by_value: bool = True,
        await_promise: bool = False,
    ) -> dict:
        """Evaluate JavaScript on a specific emulator."""
        slot = self._slots[emulator_id]
        if not slot.cdp:
            raise CDPConnectionError(f"Emulator {emulator_id} not connected")
        return await slot.cdp.evaluate(
            expression,
            return_by_value=return_by_value,
            await_promise=await_promise,
            session_id=slot.session_id,
        )

    async def send(
        self,
        emulator_id: int,
        method: str,
        params: Optional[dict] = None,
        timeout: float = 10.0,
    ) -> Any:
        """Send raw CDP command to a specific emulator."""
        slot = self._slots[emulator_id]
        if not slot.cdp:
            raise CDPConnectionError(f"Emulator {emulator_id} not connected")
        return await slot.cdp.send(
            method,
            params,
            timeout=timeout,
            session_id=slot.session_id,
        )

    def get_stats(self) -> dict[str, Any]:
        """Get pool statistics."""
        available = sum(1 for s in self._slots if s.cdp and not s.in_use)
        in_use = sum(1 for s in self._slots if s.in_use)
        disconnected = sum(1 for s in self._slots if s.cdp is None)

        return {
            "connected": self._connected,
            "total_emulators": len(self._slots),
            "available": available,
            "in_use": in_use,
            "disconnected": disconnected,
            "cdp_urls": self._cdp_urls,
        }


@ray.remote(num_cpus=0.1, max_restarts=3)
class EmulatorPool(EmulatorPoolBase):
    """
    Ray Actor wrapper for EmulatorPoolBase.

    Usage:
        # Create pool with 2 emulators
        pool = EmulatorPool.remote(cdp_urls=[
            "ws://griddly-android-world:9224",
            "ws://griddly-android-world-1:9224",
        ])
        await ray.get(pool.connect.remote())

        # Acquire emulator for rollout
        slot = await ray.get(pool.acquire.remote())
        emulator_id = slot["emulator_id"]

        # Use emulator
        await ray.get(pool.navigate.remote(emulator_id, "http://task:8000"))
        screenshot = await ray.get(pool.capture_screenshot.remote(emulator_id))

        # Release when done
        await ray.get(pool.release.remote(emulator_id))
    """
    pass


def get_or_create_emulator_pool(
    cdp_urls: list[str],
    pool_name: str = "emulator_pool",
) -> ray.actor.ActorHandle:
    """
    Get existing EmulatorPool or create a new one.

    Args:
        cdp_urls: List of CDP WebSocket URLs
        pool_name: Name for the Ray actor (for singleton lookup)

    Returns:
        Ray actor handle for EmulatorPool
    """
    try:
        return ray.get_actor(pool_name)
    except ValueError:
        return EmulatorPool.options(name=pool_name, lifetime="detached").remote(
            cdp_urls=cdp_urls
        )
