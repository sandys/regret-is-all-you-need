"""
AsyncRunner - run coroutines from sync code safely.

Uses a dedicated background event loop to avoid "event loop already running"
errors inside async servers (e.g., FastAPI/Uvicorn).
"""

import asyncio
import threading
from typing import Any, Coroutine, Optional


class AsyncRunner:
    """Run async coroutines from sync contexts using a background loop."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Run coroutine on the background loop and return result."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def close(self) -> None:
        """Stop the background loop."""
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive():
            self._thread.join(timeout=1)
