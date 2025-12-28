import asyncio
import json
import logging
import aiohttp
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class CDPClient:
    """
    Chrome DevTools Protocol client.
    Connects to a running browser instance via WebSocket.
    """

    def __init__(self, ws_url: str = "ws://localhost:9222"):
        self.ws_url = ws_url
        self.ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self.session: Optional[aiohttp.ClientSession] = None
        self._message_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._listening = False

    async def connect(self):
        """Connect to CDP WebSocket."""
        # Get WebSocket URL from /json endpoint
        http_url = self.ws_url.replace("ws://", "http://")
        if not http_url.endswith("/json"):
            http_url = f"{http_url}/json"

        logger.info(f"Connecting to CDP discovery at {http_url}")

        # Chrome rejects external Host headers. Force localhost.
        headers = {"Host": "localhost"}

        async with aiohttp.ClientSession(headers=headers) as session:
            try:
                async with session.get(http_url) as resp:
                    targets = await resp.json()
                    # Find a page target
                    page_target = next(
                        (t for t in targets if t["type"] == "page"), None
                    )
                    if not page_target and targets:
                        # Fallback to first target if no page
                        page_target = targets[0]

                    if not page_target:
                        raise RuntimeError(
                            "No debuggable pages found in Chrome/WebView"
                        )

                    ws_debug_url = page_target["webSocketDebuggerUrl"]
                    logger.info(f"Found target: {ws_debug_url}")

                    # Fix WebSocket URL to point to the tunnel, not what Chrome thinks (localhost)
                    # Replace ws://<whatever>/... with ws://<our_host>/...
                    # We derive base from self.ws_url
                    base_ws = self.ws_url.replace("http://", "ws://").replace(
                        "https://", "wss://"
                    )
                    # Strip /json if present
                    if base_ws.endswith("/json"):
                        base_ws = base_ws[:-5]

                    # Extract the path from the original debug URL
                    import urllib.parse

                    parsed = urllib.parse.urlparse(ws_debug_url)

                    # Construct new URL
                    # If base_ws is ws://android:9224
                    final_ws_url = f"{base_ws}{parsed.path}"
                    logger.info(f"Rewritten WebSocket URL: {final_ws_url}")

            except Exception as e:
                logger.error(f"Failed to discover CDP targets: {e}")
                raise

        self.session = aiohttp.ClientSession()
        self.ws = await self.session.ws_connect(final_ws_url)
        self._listening = True

        # Start message receiver
        asyncio.create_task(self._receive_messages())

        # Enable domains
        await self.send("Page.enable")
        await self.send("DOM.enable")
        await self.send("Runtime.enable")
        await self.send("Accessibility.enable")

    async def send(self, method: str, params: Optional[Dict] = None) -> Any:
        """Send CDP command and wait for response."""
        self._message_id += 1
        msg_id = self._message_id

        message = {"id": msg_id, "method": method}
        if params:
            message["params"] = params

        future = asyncio.get_event_loop().create_future()
        self._pending[msg_id] = future

        await self.ws.send_json(message)
        return await future

    async def _receive_messages(self):
        """Background task to receive CDP messages."""
        try:
            async for msg in self.ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if "id" in data and data["id"] in self._pending:
                        future = self._pending.pop(data["id"])
                        if "error" in data:
                            future.set_exception(Exception(data["error"]["message"]))
                        else:
                            future.set_result(data.get("result", {}))
        except Exception as e:
            logger.error(f"CDP WebSocket error: {e}")
        finally:
            self._listening = False

    async def close(self):
        """Close CDP connection."""
        if self.ws:
            await self.ws.close()
        if self.session:
            await self.session.close()

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()
