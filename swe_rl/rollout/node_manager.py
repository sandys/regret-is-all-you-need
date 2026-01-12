"""
NodeManager Ray actor for infrastructure observability.

Per GAPS-ROLLOUT.md, Ray Dashboard is blind to Docker/emulator health. This actor
provides visibility by:
1. Health checks: Ping local ADB and Docker daemons
2. Log proxy: Stream container logs to stdout (visible in Dashboard)
3. Lifecycle control: Expose restart_emulator() method

One NodeManager per Ray worker node, created by RolloutCoordinator.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

import ray

logger = logging.getLogger(__name__)


class EmulatorState(str, Enum):
    """State of the Android emulator."""
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    RESTARTING = "restarting"
    STOPPED = "stopped"


@dataclass
class EmulatorHealth:
    """Health status of the Android emulator."""
    state: EmulatorState = EmulatorState.UNKNOWN
    cdp_connected: bool = False
    container_running: bool = False
    memory_usage_mb: float = 0.0
    cdp_latency_ms: float = 0.0
    last_check_time: float = 0.0
    consecutive_failures: int = 0


@ray.remote(num_cpus=0.1)
class NodeManager:
    """
    Per-node Ray actor for infrastructure observability.

    Provides visibility into Docker container and emulator health that
    Ray Dashboard cannot see natively. Streams container logs to stdout
    so they appear in Dashboard's log viewer.

    Ray Configuration:
    - num_cpus=0.1: Lightweight actor, minimal resource usage

    Usage:
        manager = NodeManager.options(
            name="node_manager_0",
            placement_group=pg,
        ).remote("node_0", "android-sidecar-0", "http://android-sidecar-0:9224")

        manager.start.remote()

        # Check health
        health = ray.get(manager.get_health.remote())

        # Restart emulator if needed
        success = ray.get(manager.restart_emulator.remote())
    """

    def __init__(
        self,
        node_id: str,
        container_name: str,
        cdp_url: str,
        health_check_interval_s: float = 30.0,
        log_tail_lines: int = 100,
    ):
        """
        Initialize NodeManager.

        Args:
            node_id: Unique node identifier
            container_name: Name of the Android emulator container
            cdp_url: CDP endpoint URL for health checks
            health_check_interval_s: Interval between health checks
            log_tail_lines: Number of log lines to tail from container
        """
        self.node_id = node_id
        self.container_name = container_name
        self.cdp_url = cdp_url
        self.health_check_interval_s = health_check_interval_s
        self.log_tail_lines = log_tail_lines

        # Health state
        self.health = EmulatorHealth()

        # Docker client (lazy-loaded)
        self._docker_client: Optional[Any] = None

        # Background tasks
        self._health_check_task: Optional[asyncio.Task] = None
        self._log_stream_task: Optional[asyncio.Task] = None
        self._running = False

        logger.info(
            f"NodeManager initialized for node={node_id}, "
            f"container={container_name}, cdp={cdp_url}"
        )

    def _get_docker_client(self) -> Any:
        """Get or create Docker client."""
        if self._docker_client is None:
            try:
                import docker
                self._docker_client = docker.from_env()
            except ImportError:
                logger.error("docker-py not installed, container management unavailable")
                raise
            except Exception as e:
                logger.error(f"Failed to create Docker client: {e}")
                raise
        return self._docker_client

    async def start(self) -> None:
        """
        Start health check and log streaming loops.

        Called after actor creation to begin monitoring.
        """
        if self._running:
            logger.warning(f"NodeManager {self.node_id} already running")
            return

        self._running = True

        # Start background tasks
        self._health_check_task = asyncio.create_task(
            self._health_check_loop(),
            name=f"health_check_{self.node_id}"
        )
        self._log_stream_task = asyncio.create_task(
            self._log_stream_loop(),
            name=f"log_stream_{self.node_id}"
        )

        logger.info(f"NodeManager {self.node_id} started")
        print(f"[NodeManager:{self.node_id}] Started monitoring {self.container_name}")

    async def stop(self) -> None:
        """Stop monitoring loops."""
        self._running = False

        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
            self._health_check_task = None

        if self._log_stream_task:
            self._log_stream_task.cancel()
            try:
                await self._log_stream_task
            except asyncio.CancelledError:
                pass
            self._log_stream_task = None

        logger.info(f"NodeManager {self.node_id} stopped")

    async def _health_check_loop(self) -> None:
        """
        Periodic health check loop.

        Checks Docker container status and CDP endpoint every interval.
        Prints status to stdout for Ray Dashboard visibility.
        """
        while self._running:
            try:
                await self._perform_health_check()

                # Print health status (visible in Ray Dashboard logs)
                print(
                    f"[NodeManager:{self.node_id}] Health: {self.health.state.value}, "
                    f"CDP: {'OK' if self.health.cdp_connected else 'FAIL'}, "
                    f"Container: {'running' if self.health.container_running else 'stopped'}, "
                    f"Memory: {self.health.memory_usage_mb:.0f}MB"
                )

                await asyncio.sleep(self.health_check_interval_s)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"NodeManager {self.node_id} health check error: {e}")
                await asyncio.sleep(5.0)  # Shorter retry on error

    async def _perform_health_check(self) -> None:
        """Perform a single health check."""
        start_time = time.monotonic()
        self.health.last_check_time = time.time()

        # Check Docker container
        container_ok = await self._check_container()
        self.health.container_running = container_ok

        # Check CDP endpoint
        cdp_ok, latency_ms = await self._check_cdp()
        self.health.cdp_connected = cdp_ok
        self.health.cdp_latency_ms = latency_ms

        # Update overall state
        if container_ok and cdp_ok:
            self.health.state = EmulatorState.HEALTHY
            self.health.consecutive_failures = 0
        else:
            self.health.consecutive_failures += 1
            if self.health.consecutive_failures >= 3:
                self.health.state = EmulatorState.UNHEALTHY
            else:
                self.health.state = EmulatorState.UNKNOWN

    async def _check_container(self) -> bool:
        """Check if Docker container is running."""
        try:
            client = self._get_docker_client()
            container = client.containers.get(self.container_name)

            # Check status
            if container.status != "running":
                logger.warning(
                    f"Container {self.container_name} status: {container.status}"
                )
                return False

            # Get memory usage
            stats = container.stats(stream=False)
            memory_stats = stats.get("memory_stats", {})
            usage = memory_stats.get("usage", 0)
            self.health.memory_usage_mb = usage / (1024 * 1024)

            return True

        except Exception as e:
            logger.debug(f"Container check failed: {e}")
            return False

    async def _check_cdp(self) -> tuple[bool, float]:
        """
        Check CDP endpoint connectivity.

        Returns:
            Tuple of (connected: bool, latency_ms: float)
        """
        import aiohttp

        # Convert WebSocket URL to HTTP for version check
        http_url = self.cdp_url.replace("ws://", "http://").replace("wss://", "https://")
        if not http_url.endswith("/json/version"):
            http_url = http_url.rstrip("/") + "/json/version"

        start_time = time.monotonic()

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(http_url, timeout=aiohttp.ClientTimeout(total=5.0)) as resp:
                    if resp.status == 200:
                        latency_ms = (time.monotonic() - start_time) * 1000
                        return True, latency_ms
                    else:
                        return False, 0.0

        except Exception as e:
            logger.debug(f"CDP check failed: {e}")
            return False, 0.0

    async def _log_stream_loop(self) -> None:
        """
        Stream container logs to stdout.

        Makes container logs visible in Ray Dashboard's log viewer.
        """
        while self._running:
            try:
                client = self._get_docker_client()
                container = client.containers.get(self.container_name)

                # Stream logs
                for line in container.logs(
                    stream=True,
                    follow=True,
                    tail=self.log_tail_lines,
                ):
                    if not self._running:
                        break

                    # Decode and print log line
                    log_line = line.decode("utf-8", errors="replace").strip()
                    if log_line:
                        print(f"[{self.container_name}] {log_line}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Log stream error: {e}")
                # Wait before retry
                await asyncio.sleep(10.0)

    async def restart_emulator(self, timeout: int = 60) -> bool:
        """
        Restart the Android emulator container.

        Args:
            timeout: Restart timeout in seconds

        Returns:
            True if restart succeeded and container is healthy
        """
        logger.info(f"NodeManager {self.node_id} restarting {self.container_name}")
        print(f"[NodeManager:{self.node_id}] Restarting {self.container_name}...")

        self.health.state = EmulatorState.RESTARTING

        try:
            client = self._get_docker_client()
            container = client.containers.get(self.container_name)

            # Restart container
            container.restart(timeout=timeout)

            # Wait for healthy
            healthy = await self._wait_for_healthy(timeout=120)

            if healthy:
                self.health.state = EmulatorState.HEALTHY
                print(f"[NodeManager:{self.node_id}] {self.container_name} restarted successfully")
                return True
            else:
                self.health.state = EmulatorState.UNHEALTHY
                print(f"[NodeManager:{self.node_id}] {self.container_name} restart failed - unhealthy")
                return False

        except Exception as e:
            logger.error(f"Failed to restart {self.container_name}: {e}")
            self.health.state = EmulatorState.UNHEALTHY
            return False

    async def _wait_for_healthy(self, timeout: float = 120.0) -> bool:
        """
        Wait for container to become healthy.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            True if container became healthy
        """
        start_time = time.monotonic()
        check_interval = 5.0

        while (time.monotonic() - start_time) < timeout:
            await self._perform_health_check()

            if self.health.container_running and self.health.cdp_connected:
                return True

            await asyncio.sleep(check_interval)

        return False

    def get_health(self) -> Dict[str, Any]:
        """
        Get current health status.

        Returns:
            Health status dictionary
        """
        return {
            "node_id": self.node_id,
            "container_name": self.container_name,
            "state": self.health.state.value,
            "cdp_connected": self.health.cdp_connected,
            "container_running": self.health.container_running,
            "memory_usage_mb": self.health.memory_usage_mb,
            "cdp_latency_ms": self.health.cdp_latency_ms,
            "last_check_time": self.health.last_check_time,
            "consecutive_failures": self.health.consecutive_failures,
        }

    def get_node_id(self) -> str:
        """Get node ID."""
        return self.node_id

    def __repr__(self) -> str:
        return (
            f"NodeManager(node={self.node_id}, "
            f"container={self.container_name}, "
            f"state={self.health.state.value})"
        )
