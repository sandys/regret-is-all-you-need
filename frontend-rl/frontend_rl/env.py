import asyncio
import os
import docker
import logging
import time
import aiohttp
from typing import Dict, Any, Tuple, Optional

from .browser.cdp_client import CDPClient, CDPConnectionError
from .rewards.visual import compute_screenshot_similarity

logger = logging.getLogger(__name__)

# Docker network for task containers - set by docker-compose
DOCKER_NETWORK = os.getenv("DOCKER_NETWORK", "swe-rl_frontend-rl-net")

# Docker Compose labels for cleanup via `docker compose down`
COMPOSE_PROJECT = "swe-rl"
COMPOSE_LABELS = {
    "com.docker.compose.project": COMPOSE_PROJECT,
    "com.docker.compose.service": "task-runner",
    "com.docker.compose.oneoff": "False",
}

# Desktop mode: set CHROME_DESKTOP_MODE=1 to use desktop viewport (1920x1080)
CHROME_DESKTOP_MODE = os.getenv("CHROME_DESKTOP_MODE", "0") == "1"


class FrontendEnv:
    """
    RL Environment for Frontend Visual Bug Fixing.

    This environment:
    1. Spawns task containers with frontend apps (e.g., Chart.js)
    2. Connects to Android emulator's Chrome via CDP
    3. Captures screenshots and computes visual similarity rewards
    """

    def __init__(self, cdp_url: str = None):
        self.docker_client = docker.from_env()
        self.cdp_url = cdp_url
        self.cdp: CDPClient = None
        self.task_container = None
        self.gold_screenshot: Optional[str] = None
        self._task_port: int = 8080

    async def reset(
        self, task_config: Dict[str, Any], gold_screenshot: str = None
    ) -> Dict[str, Any]:
        """
        Reset environment for a new task.

        Args:
            task_config: Dict with keys:
                - image: Docker image name (e.g., "chartjs-task:latest")
                - port: Port the task serves on (default: 8080)
                - instance_id: (optional) SWE-bench instance ID
            gold_screenshot: (optional) Pre-captured gold screenshot

        Returns:
            Initial observation dict with screenshot
        """
        self.cleanup()
        self.gold_screenshot = gold_screenshot
        self._task_port = task_config.get("port", 8080)

        # 1. Start Task Container
        image = task_config["image"]
        container_name = f"task_{int(time.time())}"
        logger.info(f"Starting task container: {image} as {container_name}")

        try:
            self.task_container = self.docker_client.containers.run(
                image,
                detach=True,
                network=DOCKER_NETWORK,
                name=container_name,
                labels=COMPOSE_LABELS,
                # Don't override command - use image's default CMD
            )
        except docker.errors.ImageNotFound:
            logger.error(f"Image {image} not found. Build it first with docker-compose build")
            raise

        # Wait for container to be running
        for _ in range(30):
            self.task_container.reload()
            if self.task_container.status == "running":
                break
            await asyncio.sleep(0.5)
        else:
            raise RuntimeError(f"Task container failed to start: {self.task_container.status}")

        logger.info(f"Task container {container_name} is running")

        # 2. Wait for task's HTTP server to be ready
        await self._wait_for_task_ready(timeout=60)

        # 3. Setup CDP Connection (only once)
        if not self.cdp:
            cdp_url = self.cdp_url or os.getenv("CDP_URL", "http://localhost:9224")
            logger.info(f"Connecting to CDP at {cdp_url}")
            self.cdp = CDPClient(cdp_url)

            # Wait for CDP to be ready
            if not await self.cdp.wait_for_ready(timeout=120.0):
                raise CDPConnectionError(f"CDP endpoint at {cdp_url} did not become ready")

            await self.cdp.connect()

            # Apply desktop mode if enabled
            if CHROME_DESKTOP_MODE:
                logger.info("Applying desktop mode via CDP Emulation...")
                await self.cdp.set_desktop_mode()
                # Reload the page to apply new viewport
                await self.cdp.send("Page.navigate", {"url": "about:blank"})
                await asyncio.sleep(1)

        # 4. Run setup script if provided
        if "setup_script" in task_config:
            logger.info("Running setup script...")
            exit_code, output = self.task_container.exec_run(
                ["sh", "-c", task_config["setup_script"]]
            )
            if exit_code != 0:
                logger.warning(f"Setup script failed with code {exit_code}: {output}")

        # 5. Capture initial observation
        obs = await self.capture_observation()
        return obs

    async def _wait_for_task_ready(self, timeout: float = 60):
        """Wait for task container's HTTP server to be ready."""
        container_name = self.task_container.name
        url = f"http://{container_name}:{self._task_port}/"

        logger.info(f"Waiting for task server at {url}")
        start = time.time()

        # Try to connect to the task server from the runner
        # We're on the same Docker network, so we can reach it directly
        while (time.time() - start) < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=3)) as resp:
                        if resp.status in (200, 404, 403):  # Server is responding
                            logger.info(f"Task server ready on port {self._task_port}")
                            return
            except Exception as e:
                logger.debug(f"Task server not ready yet: {e}")

            await asyncio.sleep(2)

        raise TimeoutError(f"Task server not ready after {timeout}s")

    async def step(self, action: Dict[str, Any]) -> Tuple[Dict, float, bool, Dict]:
        """
        Execute an action and return (observation, reward, done, info).

        Supported actions:
        - write_file: Write content to a file in task container
        - exec: Execute a command in task container
        - navigate: Navigate browser to a URL
        """
        action_type = action.get("type", "")
        logger.info(f"Executing action: {action_type}")

        if action_type == "write_file":
            path = action["path"]
            content = action["content"]
            # Write file safely
            exit_code, _ = self.task_container.exec_run(
                ["sh", "-c", f"cat > {path}"],
                stdin=True,
                socket=True,
            )
            # Alternative approach using echo
            escaped = content.replace("\\", "\\\\").replace("'", "'\\''")
            self.task_container.exec_run(["sh", "-c", f"echo '{escaped}' > {path}"])

        elif action_type == "exec":
            cmd = action["command"]
            exit_code, output = self.task_container.exec_run(["sh", "-c", cmd])
            logger.debug(f"Exec result: {exit_code}, {output[:200] if output else ''}")

        elif action_type == "navigate":
            url = action["url"]
            await self.cdp.send("Page.navigate", {"url": url})
            await asyncio.sleep(2)

        # Reload page to see changes (for file writes)
        if action_type in ("write_file", "exec"):
            await self.cdp.send("Page.reload")

        await asyncio.sleep(2)  # Wait for render

        # Capture screenshot and compute reward
        current_screenshot = await self.capture_screenshot()

        reward = 0.0
        if self.gold_screenshot:
            reward = compute_screenshot_similarity(self.gold_screenshot, current_screenshot)
            logger.info(f"Visual Reward: {reward:.4f}")

        # TODO: Implement done detection (e.g., reward > threshold)
        done = False
        info = {"action": action}

        return {"screenshot": current_screenshot}, reward, done, info

    async def capture_screenshot(self) -> str:
        """Capture screenshot from browser as base64 PNG."""
        res = await self.cdp.send("Page.captureScreenshot", {"format": "png"})
        return res["data"]

    async def capture_observation(self) -> Dict[str, Any]:
        """Capture current observation (screenshot)."""
        return {"screenshot": await self.capture_screenshot()}

    def cleanup(self):
        """Remove task container."""
        if self.task_container:
            try:
                logger.info(f"Removing task container: {self.task_container.name}")
                self.task_container.remove(force=True)
            except Exception as e:
                logger.debug(f"Cleanup error: {e}")
            self.task_container = None

    async def close(self):
        """Close environment and cleanup resources."""
        self.cleanup()
        if self.cdp:
            await self.cdp.close()
            self.cdp = None
