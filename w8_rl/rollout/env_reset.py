"""
Environment reset utilities for fast emulator recovery.

Implements userspace reboot (10-15s) instead of full container restart (60-180s).
Provides CDP reconnection with exponential backoff after reboot.
"""

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ResetMetrics:
    """Metrics for reset operations."""

    reset_time_ms: int = 0
    cdp_reconnect_attempts: int = 0
    userspace_reboot_success: bool = False
    app_reset_fallback: bool = False


class CDPReconnectFailed(Exception):
    """Raised when CDP reconnection fails after max retries."""

    pass


class UserspaceRebootFailed(Exception):
    """Raised when userspace reboot fails."""

    pass


def _elapsed_ms(start_time: float) -> int:
    """Return elapsed milliseconds with a minimum of 1ms."""
    return max(1, int((time.monotonic() - start_time) * 1000))


def _adb_command_prefix(adb_host: str) -> tuple[str, Optional[str]]:
    """Return (prefix, target) for adb commands.

    - container:<name> => ("docker exec <name> adb", None)
    - host:port => ("adb", "host:port")
    """
    if adb_host.startswith("container:"):
        container = adb_host.split(":", 1)[1]
        return f"docker exec {container} adb", None
    return "adb", adb_host


async def adb_shell(host: str, command: str, timeout_s: float = 30.0) -> str:
    """
    Execute ADB shell command.

    Args:
        host: ADB host (e.g., "localhost:5555")
        command: Shell command to execute
        timeout_s: Command timeout in seconds

    Returns:
        Command output as string

    Raises:
        asyncio.TimeoutError: If command times out
        RuntimeError: If command fails
    """
    await adb_connect(host, timeout_s=timeout_s)
    prefix, target = _adb_command_prefix(host)
    if target:
        adb_cmd = f"{prefix} -s {target} shell {command}"
    else:
        adb_cmd = f"{prefix} shell {command}"
    try:
        proc = await asyncio.create_subprocess_shell(
            adb_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ADB command failed: {stderr.decode().strip()}"
            )
        return stdout.decode().strip()
    except asyncio.TimeoutError:
        proc.kill()
        raise


async def adb_is_online(host: str, timeout_s: float = 5.0) -> bool:
    """
    Check if ADB device is online and responsive.

    Args:
        host: ADB host (e.g., "localhost:5555")
        timeout_s: Check timeout in seconds

    Returns:
        True if device is online and responsive
    """
    try:
        await adb_connect(host, timeout_s=timeout_s)
        prefix, target = _adb_command_prefix(host)

        # Check device state
        if target:
            state_cmd = f"{prefix} -s {target} get-state"
        else:
            state_cmd = f"{prefix} get-state"
        proc = await asyncio.create_subprocess_shell(
            state_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s
        )
        state = stdout.decode().strip()
        if state != "device":
            return False

        # Verify shell is responsive
        await adb_shell(host, "echo ok", timeout_s=timeout_s)
        return True
    except (asyncio.TimeoutError, RuntimeError):
        return False


async def adb_connect(host: str, timeout_s: float = 5.0) -> None:
    """Ensure ADB is connected to the target host."""
    prefix, target = _adb_command_prefix(host)
    if target is None:
        return
    cmd = f"{prefix} connect {target}"
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"ADB connect failed for {host}")


async def userspace_reboot(
    adb_host: str,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.5,
) -> Tuple[bool, ResetMetrics]:
    """
    Perform userspace reboot (Android 11+).

    Userspace reboot is faster than full reboot (~10-15s vs ~60s):
    - Restarts userspace without kernel restart
    - Clears all app state
    - CDP connection will be lost and must be reconnected

    Args:
        adb_host: ADB host (e.g., "localhost:5555")
        timeout_s: Maximum wait time for reboot completion
        poll_interval_s: Interval between online checks

    Returns:
        Tuple of (success, metrics)
        - success: True if reboot completed successfully
        - metrics: ResetMetrics with timing information
    """
    metrics = ResetMetrics()
    start_time = time.monotonic()

    try:
        logger.info(f"Initiating userspace reboot on {adb_host}")

        # Trigger userspace reboot
        # Note: This command returns immediately, device goes offline
        try:
            proc = await asyncio.create_subprocess_shell(
                f"adb -s {adb_host} reboot userspace",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            # Don't wait too long for the reboot command itself
            await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except asyncio.TimeoutError:
            # Command may hang if device disconnects immediately
            pass

        # Wait for device to come back online
        elapsed = time.monotonic() - start_time
        while elapsed < timeout_s:
            await asyncio.sleep(poll_interval_s)

            if await adb_is_online(adb_host, timeout_s=2.0):
                metrics.reset_time_ms = _elapsed_ms(start_time)
                metrics.userspace_reboot_success = True
                logger.info(
                    f"Userspace reboot completed in {metrics.reset_time_ms}ms"
                )
                return True, metrics

            elapsed = time.monotonic() - start_time

        logger.warning(
            f"Userspace reboot timed out after {timeout_s}s"
        )
        metrics.reset_time_ms = _elapsed_ms(start_time)
        return False, metrics

    except Exception as e:
        logger.error(f"Userspace reboot failed: {e}")
        metrics.reset_time_ms = _elapsed_ms(start_time)
        return False, metrics


async def app_reset(
    adb_host: str,
    package: str = "com.wootzapp.web",
    timeout_s: float = 10.0,
) -> Tuple[bool, ResetMetrics]:
    """
    Fallback reset: force-stop and clear app data.

    Faster than userspace reboot (~5s) but less thorough:
    - Clears app data and cache
    - Kills the app process
    - Does NOT clear other app states on device

    Args:
        adb_host: ADB host
        package: Package name to reset
        timeout_s: Timeout for reset operations

    Returns:
        Tuple of (success, metrics)
    """
    metrics = ResetMetrics()
    metrics.app_reset_fallback = True
    start_time = time.monotonic()

    try:
        logger.info(f"Performing app reset for {package}")

        # Force stop the app
        await adb_shell(adb_host, f"am force-stop {package}", timeout_s=timeout_s)

        # Clear app data
        await adb_shell(adb_host, f"pm clear {package}", timeout_s=timeout_s)

        metrics.reset_time_ms = _elapsed_ms(start_time)
        logger.info(f"App reset completed in {metrics.reset_time_ms}ms")
        return True, metrics

    except Exception as e:
        logger.error(f"App reset failed: {e}")
        metrics.reset_time_ms = _elapsed_ms(start_time)
        return False, metrics


async def start_browser(
    adb_host: str,
    package: str = "com.wootzapp.web",
    activity: str = "com.aspect.chromium.ChromiumMain",
    url: str = "about:blank",
    timeout_s: float = 10.0,
) -> bool:
    """
    Start the browser app with a URL.

    Args:
        adb_host: ADB host
        package: Browser package name
        activity: Main activity to launch
        url: Initial URL to load
        timeout_s: Timeout for start operation

    Returns:
        True if browser started successfully
    """
    try:
        # Launch browser with URL
        cmd = (
            f"am start -n {package}/{activity} "
            f"-a android.intent.action.VIEW "
            f"-d '{url}'"
        )
        await adb_shell(adb_host, cmd, timeout_s=timeout_s)

        # Give browser time to initialize
        await asyncio.sleep(1.0)
        return True

    except Exception as e:
        logger.error(f"Failed to start browser: {e}")
        return False


async def reconnect_cdp(
    host: str,
    port: int,
    max_retries: int = 10,
    base_delay_s: float = 1.0,
    max_delay_s: float = 10.0,
) -> Tuple[bool, ResetMetrics]:
    """
    Reconnect CDP after reboot with exponential backoff.

    The browser may take time to start and expose CDP socket after reboot.
    This function retries with increasing delays.

    Args:
        host: CDP host
        port: CDP port
        max_retries: Maximum reconnection attempts
        base_delay_s: Initial delay between retries
        max_delay_s: Maximum delay between retries

    Returns:
        Tuple of (success, metrics)
        - success: True if connection established
        - metrics: ResetMetrics with attempt count
    """
    import aiohttp

    metrics = ResetMetrics()
    cdp_url = f"http://{host}:{port}/json/version"

    for attempt in range(max_retries):
        metrics.cdp_reconnect_attempts = attempt + 1

        try:
            # CDP requires Host: localhost header when connecting from external hosts
            async with aiohttp.ClientSession() as session:
                request_cm = session.get(
                    cdp_url,
                    timeout=aiohttp.ClientTimeout(total=5.0),
                    headers={"Host": "localhost"},
                )
                if inspect.isawaitable(request_cm):
                    request_cm = await request_cm
                async with request_cm as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        logger.info(
                            f"CDP reconnected after {attempt + 1} attempts: "
                            f"{data.get('Browser', 'unknown')}"
                        )
                        return True, metrics

        except Exception as e:
            # Calculate delay with exponential backoff
            delay = min(base_delay_s * (2 ** attempt), max_delay_s)
            logger.debug(
                f"CDP reconnect attempt {attempt + 1}/{max_retries} failed: {e}, "
                f"retrying in {delay:.1f}s"
            )
            await asyncio.sleep(delay)

    logger.error(f"CDP reconnect failed after {max_retries} attempts")
    return False, metrics


async def reset_environment(
    adb_host: str,
    cdp_host: str,
    cdp_port: int,
    userspace_reboot_timeout_s: float = 30.0,
    cdp_reconnect_max_retries: int = 10,
    cdp_reconnect_base_delay_s: float = 1.0,
    browser_package: str = "com.wootzapp.web",
    browser_activity: str = "com.aspect.chromium.ChromiumMain",
    initial_url: str = "about:blank",
) -> Tuple[bool, ResetMetrics]:
    """
    Full environment reset with fallback chain.

    Tries in order:
    1. Userspace reboot (fast, thorough)
    2. App reset fallback (faster, less thorough)

    After reset, reconnects CDP and starts browser.

    Args:
        adb_host: ADB host (e.g., "localhost:5555")
        cdp_host: CDP host (e.g., "localhost")
        cdp_port: CDP port (e.g., 9224)
        userspace_reboot_timeout_s: Timeout for userspace reboot
        cdp_reconnect_max_retries: Max CDP reconnection attempts
        cdp_reconnect_base_delay_s: Base delay for CDP backoff
        browser_package: Browser package name
        browser_activity: Browser main activity
        initial_url: URL to load after reset

    Returns:
        Tuple of (success, metrics)
    """
    total_metrics = ResetMetrics()
    start_time = time.monotonic()

    # Try userspace reboot first
    success, reboot_metrics = await userspace_reboot(
        adb_host, timeout_s=userspace_reboot_timeout_s
    )

    if not success:
        # Fallback to app reset
        logger.warning("Userspace reboot failed, falling back to app reset")
        success, app_metrics = await app_reset(adb_host, package=browser_package)
        total_metrics.app_reset_fallback = True

        if not success:
            total_metrics.reset_time_ms = _elapsed_ms(start_time)
            return False, total_metrics
    else:
        total_metrics.userspace_reboot_success = True

    # Start browser
    browser_started = await start_browser(
        adb_host,
        package=browser_package,
        activity=browser_activity,
        url=initial_url,
    )

    if not browser_started:
        total_metrics.reset_time_ms = _elapsed_ms(start_time)
        return False, total_metrics

    # Reconnect CDP
    cdp_success, cdp_metrics = await reconnect_cdp(
        cdp_host,
        cdp_port,
        max_retries=cdp_reconnect_max_retries,
        base_delay_s=cdp_reconnect_base_delay_s,
    )

    total_metrics.cdp_reconnect_attempts = cdp_metrics.cdp_reconnect_attempts
    total_metrics.reset_time_ms = _elapsed_ms(start_time)

    if not cdp_success:
        return False, total_metrics

    logger.info(
        f"Environment reset completed in {total_metrics.reset_time_ms}ms "
        f"(CDP attempts: {total_metrics.cdp_reconnect_attempts})"
    )
    return True, total_metrics


class EnvironmentResetter:
    """
    Stateful environment resetter with metrics tracking.

    Wraps reset functions with configuration from RolloutConfig.
    """

    def __init__(
        self,
        adb_host: str,
        cdp_host: str,
        cdp_port: int,
        userspace_reboot_timeout_s: float = 30.0,
        cdp_reconnect_max_retries: int = 10,
        cdp_reconnect_base_delay_s: float = 1.0,
        browser_package: str = "com.wootzapp.web",
        browser_activity: str = "com.aspect.chromium.ChromiumMain",
    ):
        """
        Initialize resetter.

        Args:
            adb_host: ADB host
            cdp_host: CDP host
            cdp_port: CDP port
            userspace_reboot_timeout_s: Timeout for userspace reboot
            cdp_reconnect_max_retries: Max CDP reconnection attempts
            cdp_reconnect_base_delay_s: Base delay for CDP backoff
            browser_package: Browser package name
            browser_activity: Browser main activity
        """
        self.adb_host = adb_host
        self.cdp_host = cdp_host
        self.cdp_port = cdp_port
        self.userspace_reboot_timeout_s = userspace_reboot_timeout_s
        self.cdp_reconnect_max_retries = cdp_reconnect_max_retries
        self.cdp_reconnect_base_delay_s = cdp_reconnect_base_delay_s
        self.browser_package = browser_package
        self.browser_activity = browser_activity

        # Accumulated metrics
        self.total_resets = 0
        self.successful_resets = 0
        self.failed_resets = 0
        self.total_reset_time_ms = 0
        self.userspace_reboot_count = 0
        self.app_reset_fallback_count = 0

    async def reset(self, initial_url: str = "about:blank") -> Tuple[bool, ResetMetrics]:
        """
        Reset environment and reconnect CDP.

        Args:
            initial_url: URL to load after reset

        Returns:
            Tuple of (success, metrics)
        """
        self.total_resets += 1

        success, metrics = await reset_environment(
            adb_host=self.adb_host,
            cdp_host=self.cdp_host,
            cdp_port=self.cdp_port,
            userspace_reboot_timeout_s=self.userspace_reboot_timeout_s,
            cdp_reconnect_max_retries=self.cdp_reconnect_max_retries,
            cdp_reconnect_base_delay_s=self.cdp_reconnect_base_delay_s,
            browser_package=self.browser_package,
            browser_activity=self.browser_activity,
            initial_url=initial_url,
        )

        if success:
            self.successful_resets += 1
        else:
            self.failed_resets += 1

        self.total_reset_time_ms += metrics.reset_time_ms

        if metrics.userspace_reboot_success:
            self.userspace_reboot_count += 1
        if metrics.app_reset_fallback:
            self.app_reset_fallback_count += 1

        return success, metrics

    def get_stats(self) -> dict:
        """Get accumulated statistics."""
        return {
            "total_resets": self.total_resets,
            "successful_resets": self.successful_resets,
            "failed_resets": self.failed_resets,
            "total_reset_time_ms": self.total_reset_time_ms,
            "avg_reset_time_ms": (
                self.total_reset_time_ms / self.total_resets
                if self.total_resets > 0
                else 0
            ),
            "userspace_reboot_count": self.userspace_reboot_count,
            "app_reset_fallback_count": self.app_reset_fallback_count,
        }
