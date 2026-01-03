"""
SWE-bench Visual Environment.

The main RL environment for code-fixing with visual rewards.
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional, Tuple

import aiohttp
import docker

from ..browser.cdp_client import CDPClient, CDPConnectionError
from ..config import Config
from ..rewards.composite import composite_reward
from ..rewards.visual import compute_screenshot_similarity
from ..tasks.docker_builder import TaskImageBuilder
from ..tasks.task import Task
from ..utils.docker_labels import get_task_container_labels

logger = logging.getLogger(__name__)


class SWEBenchVisualEnv:
    """
    RL Environment for visual bug fixing.

    Combines:
    - SWE-bench tasks (real bugs from GitHub)
    - Docker sandbox (isolated task execution)
    - Android emulator (visual rewards via CDP)

    The environment follows the OpenAI Gym-style interface:
    - reset(): Initialize a new task
    - step(): Execute an action and get observation, reward, done
    - close(): Cleanup resources
    """

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the environment.

        Args:
            config: Configuration object (uses defaults if not provided)
        """
        self.config = config or Config()

        # Docker client for managing containers
        self.docker_client = docker.from_env()

        # CDP client for browser automation
        self.cdp: Optional[CDPClient] = None

        # Task image builder
        self.image_builder = TaskImageBuilder(
            docker_client=self.docker_client,
            image_prefix=self.config.docker.image_prefix,
            network=self.config.docker.network,
        )

        # Current state
        self.current_task: Optional[Task] = None
        self.task_container: Optional[docker.models.containers.Container] = None
        self.gold_screenshot: Optional[str] = None
        self.step_count: int = 0
        self._started: bool = False

    async def reset(
        self,
        task: Task,
        gold_screenshot: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Reset the environment for a new task.

        Args:
            task: Task to solve
            gold_screenshot: Pre-captured gold screenshot (optional)

        Returns:
            Initial observation dictionary
        """
        # Cleanup any previous task
        await self._cleanup_task()

        self.current_task = task
        self.step_count = 0
        self._started = True

        logger.info(f"Resetting environment for task: {task.instance_id}")

        # 1. Build or get task image
        image_name = self.image_builder.get_image_name(task)
        if not self.image_builder.image_exists(task):
            logger.info(f"Building image for task {task.instance_id}")
            self.image_builder.build_image(task)

        # 2. Start task container
        container_name = f"task_{task.short_id}_{int(time.time())}"
        logger.info(f"Starting task container: {container_name}")

        self.task_container = self.docker_client.containers.run(
            image_name,
            name=container_name,
            detach=True,
            network=self.config.docker.network,
            labels=get_task_container_labels("buggy"),
        )

        # Wait for container to be running
        await self._wait_for_container_ready()

        # 3. Wait for dev server to be ready
        await self._wait_for_server_ready()

        # 4. Setup CDP connection (reuse if already connected)
        if self.cdp is None:
            await self._setup_cdp()

        # 5. Get or capture gold screenshot
        if gold_screenshot:
            self.gold_screenshot = gold_screenshot
        else:
            # Need to capture gold from fixed version
            self.gold_screenshot = await self._capture_gold_screenshot(task)

        # 6. Navigate to task URL (with cache-busting)
        task_url = self._get_task_url()
        cache_bust_url = f"{task_url}?_t={int(time.time() * 1000)}"
        await self.cdp.navigate(cache_bust_url, wait_time=self.config.environment.wait_after_action)

        # 7. Capture initial observation
        observation = await self._capture_observation()
        observation["problem_statement"] = task.problem_statement
        observation["task_url"] = task_url

        return observation

    async def step(
        self,
        action: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute an action and return the result.

        Args:
            action: Action dictionary with:
                - type: Action type ("edit", "exec", "navigate", "submit")
                - Other action-specific fields

        Returns:
            Tuple of (observation, reward, done, info)
        """
        if not self._started or self.task_container is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        self.step_count += 1
        action_type = action.get("type", "")

        logger.info(f"Step {self.step_count}: {action_type}")

        info: Dict[str, Any] = {
            "action": action,
            "step": self.step_count,
        }

        try:
            # Execute the action
            if action_type == "edit":
                await self._execute_edit(action)
            elif action_type == "exec":
                result = await self._execute_command(action)
                info["exec_result"] = result
            elif action_type == "navigate":
                url = action.get("url", self._get_task_url())
                await self.cdp.navigate(url)
            elif action_type == "submit":
                # Final submission - run tests and compute final reward
                info["tests_passed"] = await self._run_tests()
            else:
                logger.warning(f"Unknown action type: {action_type}")

            # Wait for changes to take effect
            await asyncio.sleep(self.config.environment.wait_after_action)

            # Navigate with cache-busting if code was modified
            if action_type in ("edit", "exec"):
                # Use timestamp-based cache busting to ensure fresh content
                cache_bust_url = f"{self._get_task_url()}?_t={int(time.time() * 1000)}"
                await self.cdp.navigate(cache_bust_url, wait_time=self.config.environment.wait_after_action)

        except Exception as e:
            logger.error(f"Action execution failed: {e}")
            info["error"] = str(e)

        # Capture observation
        observation = await self._capture_observation()

        # Compute rewards
        test_reward = 0.0
        visual_reward = 0.0

        if self.config.environment.capture_screenshots:
            current_screenshot = observation.get("screenshot", "")
            visual_reward = compute_screenshot_similarity(
                self.gold_screenshot, current_screenshot
            )
            info["visual_reward"] = visual_reward

        # Run tests for test reward (optionally on every step)
        if action_type == "submit" or self.step_count % 5 == 0:
            test_reward = await self._compute_test_reward()
            info["test_reward"] = test_reward

        # Compute composite reward
        reward = composite_reward(
            test_reward=test_reward,
            visual_reward=visual_reward,
            test_weight=self.config.reward.test_weight,
            mode=self.config.reward.mode,
        )

        # Check termination
        done = False
        if action_type == "submit":
            done = True
        elif self.step_count >= self.config.environment.max_steps:
            done = True
            info["terminated"] = "max_steps"
        elif reward >= self.config.reward.success_threshold:
            done = True
            info["terminated"] = "success"

        info["tests_passed"] = test_reward > 0.9

        return observation, reward, done, info

    async def _capture_observation(self) -> Dict[str, Any]:
        """Capture current observation from the environment."""
        observation = {}

        if self.config.environment.capture_screenshots and self.cdp:
            try:
                observation["screenshot"] = await self.cdp.capture_screenshot()
            except Exception as e:
                logger.error(f"Failed to capture screenshot: {e}")
                observation["screenshot"] = ""

        # Could add more observations here (file contents, git status, etc.)

        return observation

    async def _execute_edit(self, action: Dict[str, Any]):
        """Execute a file edit action."""
        path = action.get("path")
        content = action.get("content")

        if not path or content is None:
            raise ValueError("Edit action requires 'path' and 'content'")

        # Escape content for shell
        escaped = content.replace("\\", "\\\\").replace("'", "'\\''")
        cmd = f"cat > {path} << 'EOFMARKER'\n{content}\nEOFMARKER"

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", cmd],
            workdir="/app",
        )

        if exit_code != 0:
            logger.warning(f"Edit failed (exit {exit_code}): {output}")

    async def _execute_command(self, action: Dict[str, Any]) -> str:
        """Execute a shell command in the container."""
        command = action.get("command", "")

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", command],
            workdir="/app",
        )

        output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
        logger.debug(f"Command '{command}' exited with {exit_code}")

        return output_str

    async def _run_tests(self) -> bool:
        """Run tests and return whether they passed."""
        if not self.current_task:
            return False

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", self.current_task.test_cmd],
            workdir="/app",
        )

        return exit_code == 0

    async def _compute_test_reward(self) -> float:
        """Compute test-based reward (0.0 to 1.0)."""
        # For now, simple binary reward from test pass/fail
        # Could be enhanced to parse test output for pass ratio
        passed = await self._run_tests()
        return 1.0 if passed else 0.0

    async def _capture_gold_screenshot(self, task: Task) -> str:
        """
        Capture gold screenshot from the fixed version.

        This involves:
        1. Building the gold image (with fix applied)
        2. Starting a temporary gold container
        3. Navigating and capturing screenshot
        4. Cleaning up
        """
        logger.info("Capturing gold screenshot...")

        # Build gold image
        gold_image = self.image_builder.build_gold_image(task)

        # Start temporary gold container
        gold_container = self.docker_client.containers.run(
            gold_image,
            name=f"gold_{task.short_id}_{int(time.time())}",
            detach=True,
            network=self.config.docker.network,
            labels=get_task_container_labels("gold"),
        )

        try:
            # Get container IP for Android Chrome access
            gold_ip = self._get_container_ip(gold_container)
            if not gold_ip:
                raise RuntimeError(f"Could not get IP for gold container: {gold_container.name}")

            # Wait for server to be ready
            gold_url = f"http://{gold_ip}:{task.serve_port}/"
            await self._wait_for_url_ready(gold_url)

            # Navigate and capture (with cache-busting)
            cache_bust_url = f"{gold_url}?_t={int(time.time() * 1000)}"
            await self.cdp.navigate(cache_bust_url)
            await asyncio.sleep(self.config.environment.wait_after_action)
            gold_screenshot = await self.cdp.capture_screenshot()

            return gold_screenshot

        finally:
            # Cleanup gold container
            try:
                gold_container.remove(force=True)
            except Exception:
                pass

    async def _setup_cdp(self):
        """Setup CDP connection to the Android emulator."""
        self.cdp = CDPClient(
            ws_url=self.config.cdp.url,
            max_retries=self.config.cdp.max_retries,
            initial_delay=self.config.cdp.initial_delay,
            max_delay=self.config.cdp.max_delay,
        )

        # Wait for CDP to be ready
        if not await self.cdp.wait_for_ready(timeout=120.0):
            raise CDPConnectionError("CDP endpoint did not become ready")

        await self.cdp.connect()

        # Set desktop mode if configured
        if self.config.cdp.desktop_mode:
            await self.cdp.set_desktop_mode(
                width=self.config.cdp.viewport_width,
                height=self.config.cdp.viewport_height,
            )

    async def _wait_for_container_ready(self, timeout: float = 30.0):
        """Wait for task container to be running."""
        start = time.time()
        while (time.time() - start) < timeout:
            self.task_container.reload()
            if self.task_container.status == "running":
                return
            await asyncio.sleep(0.5)

        raise RuntimeError(f"Container failed to start: {self.task_container.status}")

    async def _wait_for_server_ready(self, timeout: float = 60.0):
        """Wait for the task's dev server to be ready."""
        url = self._get_task_url()
        await self._wait_for_url_ready(url, timeout)

    async def _wait_for_url_ready(self, url: str, timeout: float = 60.0):
        """Wait for a URL to become accessible."""
        start = time.time()
        logger.info(f"Waiting for {url} to be ready...")

        while (time.time() - start) < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        url, timeout=aiohttp.ClientTimeout(total=5)
                    ) as resp:
                        if resp.status in (200, 404, 403):
                            logger.info(f"Server ready at {url}")
                            return
            except Exception as e:
                logger.debug(f"Server not ready: {e}")
            await asyncio.sleep(2)

        raise TimeoutError(f"Server not ready after {timeout}s: {url}")

    def _get_container_ip(self, container) -> str:
        """Get the IP address of a container on the Docker network."""
        container.reload()
        networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
        # Get IP from our network
        network_name = self.config.docker.network
        if network_name in networks:
            return networks[network_name].get("IPAddress", "")
        # Fallback to first network
        for net in networks.values():
            ip = net.get("IPAddress")
            if ip:
                return ip
        return ""

    def _get_task_url(self) -> str:
        """Get the URL for the current task using container IP (for Android Chrome access)."""
        if self.task_container and self.current_task:
            ip = self._get_container_ip(self.task_container)
            if ip:
                return f"http://{ip}:{self.current_task.serve_port}/"
            # Fallback to container name (won't work from Android but might work locally)
            return f"http://{self.task_container.name}:{self.current_task.serve_port}/"
        return ""

    async def _cleanup_task(self):
        """Cleanup the current task container."""
        if self.task_container:
            try:
                logger.info(f"Removing task container: {self.task_container.name}")
                self.task_container.remove(force=True)
            except Exception as e:
                logger.debug(f"Cleanup error: {e}")
            self.task_container = None

    async def close(self):
        """Close the environment and cleanup all resources."""
        await self._cleanup_task()

        if self.cdp:
            await self.cdp.close()
            self.cdp = None

        self._started = False
        logger.info("Environment closed")

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args):
        """Async context manager exit."""
        await self.close()
