"""
Browser Manager for SWE-RL

Provides an abstraction layer for switching between Chrome and WootzApp browsers.
Handles browser-specific configuration, startup, and CDP connection.

Usage:
    # Via environment variable
    export BROWSER=wootzapp
    manager = BrowserManager()

    # Or explicitly
    manager = BrowserManager(browser="chrome")

    # Get CDP client
    cdp = await manager.get_cdp_client()
"""

import asyncio
import os
import subprocess
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .cdp_client import CDPClient


class BrowserType(Enum):
    CHROME = "chrome"
    WOOTZAPP = "wootzapp"


@dataclass
class BrowserConfig:
    """Configuration for a specific browser."""
    name: str
    package: str
    activity: str
    socket_name: str
    command_line_file: str
    needs_whitelist: bool = False


# Browser configurations
BROWSER_CONFIGS = {
    BrowserType.CHROME: BrowserConfig(
        name="Chrome",
        package="com.android.chrome",
        activity="com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity",
        socket_name="chrome_devtools_remote",
        command_line_file="/data/local/tmp/chrome-command-line",
        needs_whitelist=False,
    ),
    BrowserType.WOOTZAPP: BrowserConfig(
        name="WootzApp",
        package="com.wootzapp.web",
        activity="com.wootzapp.web/com.google.android.apps.chrome.Main",
        # Socket name from CDP_SOCKET_NAME env var (set in docker-compose.yml)
        # WootzApp supports custom socket names via --remote-debugging-socket-name
        socket_name=os.getenv("CDP_SOCKET_NAME", "wootzapp_world_devtools"),
        # IMPORTANT: WootzApp uses chrome-command-line (same as Chrome!)
        command_line_file="/data/local/tmp/chrome-command-line",
        needs_whitelist=True,  # Required for network access
    ),
}


class BrowserManager:
    """
    Manages browser selection and CDP connection for SWE-RL.

    Supports both Chrome and WootzApp browsers with automatic
    configuration based on the BROWSER environment variable.
    """

    def __init__(
        self,
        browser: Optional[str] = None,
        cdp_url: str = "http://localhost:9224",
        android_container: str = "android_world-android_world-1",
    ):
        """
        Initialize the browser manager.

        Args:
            browser: Browser to use ("chrome" or "wootzapp").
                    If None, reads from BROWSER env var (default: chrome)
            cdp_url: URL for CDP connection
            android_container: Docker container name for adb commands
        """
        browser_str = browser or os.environ.get("BROWSER", "chrome")
        self.browser_type = self._parse_browser_type(browser_str)
        self.config = BROWSER_CONFIGS[self.browser_type]
        self.cdp_url = cdp_url
        self.android_container = android_container
        self._cdp_client: Optional[CDPClient] = None

    @staticmethod
    def _parse_browser_type(browser: str) -> BrowserType:
        """Parse browser string to BrowserType enum."""
        browser_lower = browser.lower().strip()
        if browser_lower in ("wootzapp", "wootz"):
            return BrowserType.WOOTZAPP
        return BrowserType.CHROME

    @property
    def name(self) -> str:
        """Get browser display name."""
        return self.config.name

    @property
    def package(self) -> str:
        """Get browser package name."""
        return self.config.package

    def _run_adb(self, command: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run an ADB command inside the Android container."""
        full_cmd = ["docker", "exec", self.android_container, "adb", "shell", command]
        return subprocess.run(full_cmd, capture_output=True, text=True, check=check)

    def _run_docker_exec(self, command: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run a command inside the Android container."""
        full_cmd = ["docker", "exec", self.android_container, "bash", "-c", command]
        return subprocess.run(full_cmd, capture_output=True, text=True, check=check)

    def ensure_browser_running(self) -> bool:
        """
        Ensure the selected browser is running with CDP enabled.

        Returns:
            True if browser started successfully
        """
        try:
            # Stop the browser first
            self._run_adb(f"am force-stop {self.config.package}", check=False)

            # WootzApp needs deviceidle whitelist for network
            if self.config.needs_whitelist:
                self._run_adb(f"dumpsys deviceidle whitelist +{self.config.package}", check=False)

            # Start the browser
            self._run_adb(f"am start -n {self.config.activity} -d about:blank")

            return True
        except Exception as e:
            print(f"Failed to start {self.name}: {e}")
            return False

    def setup_cdp_forward(self) -> bool:
        """
        Setup ADB forward for CDP connection.

        Returns:
            True if forward setup successfully
        """
        try:
            self._run_docker_exec("adb forward --remove-all", check=False)
            result = self._run_docker_exec(
                f"adb forward tcp:9222 localabstract:{self.config.socket_name}"
            )
            return result.returncode == 0
        except Exception as e:
            print(f"Failed to setup CDP forward: {e}")
            return False

    async def get_cdp_client(
        self,
        timeout: float = 30.0,
        desktop_mode: bool = True,
        width: int = 1280,
        height: int = 720,
    ) -> CDPClient:
        """
        Get a connected CDP client for the browser.

        Args:
            timeout: Connection timeout in seconds
            desktop_mode: Whether to set desktop viewport
            width: Viewport width (if desktop_mode)
            height: Viewport height (if desktop_mode)

        Returns:
            Connected CDPClient instance
        """
        if self._cdp_client is None:
            self._cdp_client = CDPClient(ws_url=self.cdp_url)

        await self._cdp_client.wait_for_ready(timeout=timeout)
        await self._cdp_client.connect()

        if desktop_mode:
            await self._cdp_client.set_desktop_mode(width=width, height=height)

        return self._cdp_client

    async def close(self):
        """Close the CDP connection."""
        if self._cdp_client:
            await self._cdp_client.close()
            self._cdp_client = None

    def get_browser_info(self) -> dict:
        """Get information about the current browser configuration."""
        return {
            "browser": self.browser_type.value,
            "name": self.config.name,
            "package": self.config.package,
            "cdp_url": self.cdp_url,
            "needs_whitelist": self.config.needs_whitelist,
        }

    @staticmethod
    def available_browsers() -> list[str]:
        """Get list of available browser options."""
        return [b.value for b in BrowserType]


def switch_browser(browser: str, android_container: str = "android_world-android_world-1") -> bool:
    """
    Switch to a different browser at runtime.

    This restarts the CDP bridge service with the new browser.
    For Docker deployments, it's better to restart the container with
    the BROWSER environment variable set.

    Args:
        browser: Browser to switch to ("chrome" or "wootzapp")
        android_container: Docker container name

    Returns:
        True if switch was successful
    """
    manager = BrowserManager(browser=browser, android_container=android_container)

    # Stop current browser
    subprocess.run(
        ["docker", "exec", android_container, "adb", "shell",
         "am force-stop com.android.chrome"],
        capture_output=True
    )
    subprocess.run(
        ["docker", "exec", android_container, "adb", "shell",
         "am force-stop com.wootzapp.web"],
        capture_output=True
    )

    # Start new browser
    if not manager.ensure_browser_running():
        return False

    # Wait for browser to initialize
    import time
    time.sleep(5)

    # Setup CDP forward
    return manager.setup_cdp_forward()
