import asyncio
import json
import logging
import aiohttp
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class CDPConnectionError(Exception):
    """Raised when CDP connection fails after all retries."""

    pass


class CDPClient:
    """
    Chrome DevTools Protocol client.
    Connects to a running browser instance via WebSocket.

    Includes robust retry logic with exponential backoff for production use.
    """

    def __init__(
        self,
        ws_url: str = "ws://localhost:9224",
        max_retries: int = 30,
        initial_delay: float = 1.0,
        max_delay: float = 10.0,
        backoff_factor: float = 1.5,
    ):
        self.ws_url = ws_url
        self.ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self.session: Optional[aiohttp.ClientSession] = None
        self._message_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._listening = False

        # Retry configuration
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor

    def _get_http_url(self) -> str:
        """Convert WebSocket URL to HTTP URL for discovery."""
        http_url = self.ws_url.replace("ws://", "http://").replace("wss://", "https://")
        if http_url.endswith("/json"):
            return http_url
        # Remove trailing slash if present
        http_url = http_url.rstrip("/")
        return f"{http_url}/json"

    def _rewrite_ws_url(self, ws_debug_url: str) -> str:
        """Rewrite Chrome's localhost WebSocket URL to use our target host."""
        import urllib.parse

        # Get base URL from our configured ws_url
        base_ws = self.ws_url.replace("http://", "ws://").replace("https://", "wss://")
        if base_ws.endswith("/json"):
            base_ws = base_ws[:-5]
        base_ws = base_ws.rstrip("/")

        # Extract path from Chrome's URL (e.g., /devtools/page/ABC123)
        parsed = urllib.parse.urlparse(ws_debug_url)
        return f"{base_ws}{parsed.path}"

    async def wait_for_ready(self, timeout: float = 120.0) -> bool:
        """
        Wait for CDP endpoint to be ready before attempting connection.
        Returns True if ready, False if timeout.
        """
        http_url = self._get_http_url().replace("/json", "/json/version")
        headers = {"Host": "localhost"}
        start_time = asyncio.get_event_loop().time()

        logger.info(f"Waiting for CDP to be ready at {http_url} (timeout: {timeout}s)")

        while (asyncio.get_event_loop().time() - start_time) < timeout:
            try:
                async with aiohttp.ClientSession(headers=headers) as session:
                    async with session.get(http_url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            logger.info(f"CDP ready: {data.get('Browser', 'Unknown browser')}")
                            return True
            except Exception as e:
                logger.debug(f"CDP not ready yet: {e}")
            await asyncio.sleep(2)

        logger.error(f"CDP not ready after {timeout}s")
        return False

    async def connect(self):
        """Connect to CDP WebSocket with robust retry and exponential backoff."""
        http_url = self._get_http_url()
        logger.info(f"Connecting to CDP discovery at {http_url}")

        # Chrome rejects external Host headers. Force localhost.
        headers = {"Host": "localhost"}
        delay = self.initial_delay
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug(f"CDP connection attempt {attempt}/{self.max_retries}")

                # Discovery: Get list of debuggable targets
                timeout = aiohttp.ClientTimeout(total=10)
                async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
                    async with session.get(http_url) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"CDP discovery returned status {resp.status}")

                        text = await resp.text()
                        if not text.strip():
                            raise RuntimeError("CDP discovery returned empty response")

                        try:
                            targets = json.loads(text)
                        except json.JSONDecodeError as e:
                            raise RuntimeError(f"CDP discovery returned invalid JSON: {e}")

                        if not isinstance(targets, list):
                            raise RuntimeError(f"CDP discovery returned non-list: {type(targets)}")

                        # Find a page target
                        page_target = next(
                            (t for t in targets if t.get("type") == "page"), None
                        )
                        if not page_target and targets:
                            page_target = targets[0]

                        if not page_target:
                            raise RuntimeError("No debuggable pages found")

                        if "webSocketDebuggerUrl" not in page_target:
                            raise RuntimeError(f"Target missing webSocketDebuggerUrl: {page_target}")

                        ws_debug_url = page_target["webSocketDebuggerUrl"]
                        logger.info(f"Found target: {page_target.get('title', 'untitled')} -> {ws_debug_url}")

                # Rewrite URL to use our host instead of localhost
                final_ws_url = self._rewrite_ws_url(ws_debug_url)
                logger.info(f"Rewritten WebSocket URL: {final_ws_url}")

                # Connect WebSocket
                self.session = aiohttp.ClientSession(headers=headers)
                self.ws = await self.session.ws_connect(
                    final_ws_url,
                    timeout=30,
                    heartbeat=30,
                )
                self._listening = True
                asyncio.create_task(self._receive_messages())

                # Enable required domains
                await self.send("Page.enable")
                await self.send("DOM.enable")
                await self.send("Runtime.enable")
                await self.send("Accessibility.enable")

                # Validate connection is working
                version = await self.send("Browser.getVersion")
                logger.info(f"Connected to {version.get('product', 'Unknown')}")

                return

            except asyncio.CancelledError:
                raise
            except Exception as e:
                last_error = e
                logger.warning(
                    f"CDP connection attempt {attempt}/{self.max_retries} failed: {type(e).__name__}: {e}"
                )

                # Clean up failed connection attempt
                if self.session:
                    try:
                        await self.session.close()
                    except Exception:
                        pass
                    self.session = None
                self.ws = None
                self._listening = False

                if attempt < self.max_retries:
                    logger.info(f"Retrying in {delay:.1f}s...")
                    await asyncio.sleep(delay)
                    delay = min(delay * self.backoff_factor, self.max_delay)

        raise CDPConnectionError(
            f"Failed to connect to CDP at {self.ws_url} after {self.max_retries} attempts. "
            f"Last error: {last_error}"
        )

    async def send(self, method: str, params: Optional[Dict] = None, timeout: float = 30.0) -> Any:
        """Send CDP command and wait for response with timeout."""
        if not self.ws or self.ws.closed:
            raise RuntimeError("CDP WebSocket not connected")

        self._message_id += 1
        msg_id = self._message_id

        message = {"id": msg_id, "method": method}
        if params:
            message["params"] = params

        future = asyncio.get_event_loop().create_future()
        self._pending[msg_id] = future

        try:
            await self.ws.send_json(message)
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(msg_id, None)
            raise TimeoutError(f"CDP command '{method}' timed out after {timeout}s")

    async def _receive_messages(self):
        """Background task to receive CDP messages."""
        try:
            async for msg in self.ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        logger.error(f"Invalid JSON from CDP: {msg.data[:100]}")
                        continue

                    if "id" in data and data["id"] in self._pending:
                        future = self._pending.pop(data["id"])
                        if "error" in data:
                            future.set_exception(Exception(data["error"].get("message", str(data["error"]))))
                        else:
                            future.set_result(data.get("result", {}))
                    elif "method" in data:
                        # CDP event - could be logged or handled
                        logger.debug(f"CDP event: {data['method']}")

                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"CDP WebSocket error: {msg.data}")
                    break
                elif msg.type == aiohttp.WSMsgType.CLOSED:
                    logger.info("CDP WebSocket closed by server")
                    break

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"CDP WebSocket receive error: {e}")
        finally:
            self._listening = False
            # Cancel pending futures
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("CDP connection closed"))
            self._pending.clear()

    async def is_connected(self) -> bool:
        """Check if connection is still alive."""
        if not self.ws or self.ws.closed or not self._listening:
            return False
        try:
            await self.send("Browser.getVersion", timeout=5.0)
            return True
        except Exception:
            return False

    async def close(self):
        """Close CDP connection gracefully."""
        self._listening = False
        if self.ws and not self.ws.closed:
            try:
                await self.ws.close()
            except Exception as e:
                logger.debug(f"Error closing WebSocket: {e}")
        if self.session and not self.session.closed:
            try:
                await self.session.close()
            except Exception as e:
                logger.debug(f"Error closing session: {e}")
        self.ws = None
        self.session = None

    async def set_desktop_mode(
        self,
        width: int = 1280,
        height: int = 720,
        device_scale_factor: float = 1.0,
        mobile: bool = False,
        user_agent: str = None,
    ):
        """
        Set desktop viewport and user agent via CDP Emulation.

        This is the most reliable way to get desktop rendering on Android Chrome,
        as it overrides the browser's default mobile behavior at the protocol level.

        Args:
            width: Viewport width in pixels (default: 1920)
            height: Viewport height in pixels (default: 1080)
            device_scale_factor: Device scale factor (default: 1.0)
            mobile: Whether to emulate mobile (default: False for desktop)
            user_agent: Custom user agent string (default: Chrome desktop UA)
        """
        if user_agent is None:
            user_agent = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )

        logger.info(f"Setting desktop mode: {width}x{height}, mobile={mobile}")

        # Set device metrics (viewport size)
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": device_scale_factor,
                "mobile": mobile,
            },
        )

        # Set user agent
        await self.send(
            "Emulation.setUserAgentOverride",
            {
                "userAgent": user_agent,
            },
        )

        logger.info(f"Desktop mode set: {width}x{height}, UA={user_agent[:50]}...")

    async def set_mobile_mode(
        self,
        width: int = 412,
        height: int = 915,
        device_scale_factor: float = 2.625,
        user_agent: str = None,
    ):
        """
        Set mobile viewport and user agent via CDP Emulation.

        Args:
            width: Viewport width (default: Pixel 5 width)
            height: Viewport height (default: Pixel 5 height)
            device_scale_factor: Device scale factor (default: Pixel 5 DPR)
            user_agent: Custom user agent (default: Android Chrome UA)
        """
        if user_agent is None:
            user_agent = (
                "Mozilla/5.0 (Linux; Android 13; Pixel 5) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Mobile Safari/537.36"
            )

        logger.info(f"Setting mobile mode: {width}x{height}")

        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": device_scale_factor,
                "mobile": True,
            },
        )

        await self.send(
            "Emulation.setUserAgentOverride",
            {
                "userAgent": user_agent,
            },
        )

        logger.info(f"Mobile mode set: {width}x{height}")

    async def clear_device_emulation(self):
        """Clear all device emulation overrides and return to native mode."""
        await self.send("Emulation.clearDeviceMetricsOverride")
        await self.send("Emulation.setUserAgentOverride", {"userAgent": ""})
        logger.info("Device emulation cleared")

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()
