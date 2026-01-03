"""
SWE-bench Docker Sandbox Manager.

Uses pre-built SWE-bench evaluation images from xingyaoww's Docker Hub registry.
These follow the 3-layer architecture:
  - Layer 1: Base (sweb.base.x86_64) - Ubuntu + Miniconda
  - Layer 2: Environment (sweb.env.x86_64.<hash>) - Python env with deps
  - Layer 3: Instance (sweb.eval.x86_64.<instance_id>) - Repo at specific commit
"""

import asyncio
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import docker
from docker.errors import ImageNotFound, NotFound
from docker.models.containers import Container

from ..tasks.task import Task
from ..utils.docker_labels import get_compose_labels, SERVICE_SANDBOX

logger = logging.getLogger(__name__)

# Docker Hub registry for pre-built SWE-bench images
SWEBENCH_REGISTRY = "xingyaoww"
IMAGE_PREFIX = "sweb.eval.x86_64"


def instance_id_to_image_name(instance_id: str) -> str:
    """
    Convert SWE-bench instance_id to Docker image name.

    Example:
        'django__django-13112' -> 'xingyaoww/sweb.eval.x86_64.django_s_django-13112'

    The '__' separator is replaced with '_s_' for Docker naming compliance.
    """
    # Replace __ with _s_ for Docker compliance and lowercase the entire name
    safe_id = instance_id.replace("__", "_s_").lower()
    return f"{SWEBENCH_REGISTRY}/{IMAGE_PREFIX}.{safe_id}:latest"


@dataclass
class ExecResult:
    """Result of executing a command in the sandbox."""

    exit_code: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        """Combined stdout and stderr."""
        return self.stdout + self.stderr


@dataclass
class SWEBenchSandbox:
    """
    Manages a SWE-bench task container.

    Each sandbox is an isolated Docker container running the pre-built
    SWE-bench evaluation image for a specific task instance.
    """

    task: Task
    network: str = "swe-rl-net"
    workdir: str = "/testbed"
    timeout: int = 300  # 5 minutes default

    # Runtime state
    container: Optional[Container] = field(default=None, repr=False)
    container_name: Optional[str] = None
    image_name: Optional[str] = None
    _client: Optional[docker.DockerClient] = field(default=None, repr=False)

    def __post_init__(self):
        self._client = docker.from_env()
        self.image_name = instance_id_to_image_name(self.task.instance_id)
        # Generate unique container name
        safe_id = self.task.instance_id.replace("__", "-").replace("/", "-")
        self.container_name = f"swe-task-{safe_id}-{os.getpid()}"

    async def start(self, force_rebuild: bool = False) -> bool:
        """
        Start the sandbox container.

        Args:
            force_rebuild: Force rebuilding/pulling the image

        Tries to use pre-built SWE-bench image, falls back to building our own.
        Returns True if successful.
        """
        logger.info(f"Starting sandbox for {self.task.instance_id}")

        # Try to get or build image
        image_ready = False

        # Strategy 1: Check if pre-built SWE-bench image exists locally
        if not force_rebuild:
            try:
                self._client.images.get(self.image_name)
                logger.info(f"Image already present: {self.image_name}")
                image_ready = True
            except ImageNotFound:
                pass

        # Strategy 2: Try pulling pre-built image from xingyaoww registry
        if not image_ready:
            logger.info(f"Trying to pull: {self.image_name}")
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, lambda: self._client.images.pull(self.image_name))
                logger.info(f"Successfully pulled: {self.image_name}")
                image_ready = True
            except Exception as e:
                logger.info(f"Pre-built image not available: {e}")

        # Strategy 3: Build our own image for frontend tasks
        if not image_ready:
            logger.info(f"Building custom image for {self.task.instance_id}")
            try:
                from ..tasks.docker_builder import TaskImageBuilder

                builder = TaskImageBuilder()
                self.image_name = builder.build_image(self.task)
                logger.info(f"Successfully built: {self.image_name}")
                image_ready = True
            except Exception as e:
                logger.error(f"Failed to build image: {e}")
                return False

        if not image_ready:
            logger.error("No image available")
            return False

        # Start container
        try:
            self.container = self._client.containers.run(
                self.image_name,
                name=self.container_name,
                detach=True,
                tty=True,
                stdin_open=True,
                working_dir=self.workdir,
                network=self.network,
                labels=get_compose_labels(SERVICE_SANDBOX),
                # Keep container running
                command="/bin/bash",
                # Resource limits
                mem_limit="4g",
                cpu_period=100000,
                cpu_quota=200000,  # 2 CPUs
            )
            logger.info(f"Container started: {self.container_name}")

            # Wait for container to be ready
            await asyncio.sleep(1)

            # Verify container is running
            self.container.reload()
            if self.container.status != "running":
                logger.error(f"Container not running: {self.container.status}")
                return False

            return True

        except Exception as e:
            logger.error(f"Failed to start container: {e}")
            return False

    async def exec(
        self,
        command: str,
        timeout: Optional[int] = None,
        workdir: Optional[str] = None,
    ) -> ExecResult:
        """
        Execute a command in the sandbox.

        Args:
            command: Shell command to execute
            timeout: Command timeout in seconds (default: self.timeout)
            workdir: Working directory (default: /testbed)

        Returns:
            ExecResult with exit_code, stdout, stderr
        """
        if not self.container:
            raise RuntimeError("Sandbox not started")

        timeout = timeout or self.timeout
        workdir = workdir or self.workdir

        # Wrap command with timeout and cd
        wrapped_cmd = f"cd {workdir} && timeout {timeout} bash -c {repr(command)}"

        logger.debug(f"Executing: {command[:100]}...")

        try:
            # Execute command
            exit_code, output = self.container.exec_run(
                ["bash", "-c", wrapped_cmd],
                demux=True,  # Separate stdout/stderr
            )

            stdout = output[0].decode("utf-8") if output[0] else ""
            stderr = output[1].decode("utf-8") if output[1] else ""

            logger.debug(f"Exit code: {exit_code}, stdout: {len(stdout)} chars")

            return ExecResult(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:
            logger.error(f"Exec failed: {e}")
            return ExecResult(exit_code=-1, stdout="", stderr=str(e))

    async def read_file(self, path: str) -> Optional[str]:
        """Read a file from the sandbox."""
        result = await self.exec(f"cat {repr(path)}")
        if result.exit_code == 0:
            return result.stdout
        return None

    async def write_file(self, path: str, content: str) -> bool:
        """Write a file in the sandbox."""
        # Use base64 to avoid escaping issues with shell
        import base64

        content_bytes = content.encode("utf-8")
        encoded = base64.b64encode(content_bytes).decode("ascii")
        result = await self.exec(f"echo '{encoded}' | base64 -d > {repr(path)}")
        return result.exit_code == 0

    async def list_files(self, path: str = ".", pattern: str = "*") -> List[str]:
        """List files in the sandbox."""
        result = await self.exec(
            f"find {path} -name {repr(pattern)} -type f 2>/dev/null | head -100"
        )
        if result.exit_code == 0:
            return [f.strip() for f in result.stdout.split("\n") if f.strip()]
        return []

    async def search_code(self, pattern: str, path: str = ".") -> List[Dict[str, Any]]:
        """Search for pattern in code files."""
        result = await self.exec(
            f"grep -rn {repr(pattern)} {path} --include='*.py' --include='*.js' --include='*.ts' 2>/dev/null | head -50"
        )
        matches = []
        if result.exit_code == 0:
            for line in result.stdout.split("\n"):
                if ":" in line:
                    parts = line.split(":", 2)
                    if len(parts) >= 3:
                        matches.append(
                            {
                                "file": parts[0],
                                "line": int(parts[1]) if parts[1].isdigit() else 0,
                                "content": parts[2],
                            }
                        )
        return matches

    async def run_tests(self, test_cmd: Optional[str] = None) -> Tuple[bool, str]:
        """
        Run tests in the sandbox.

        Returns (passed, output) tuple.
        """
        # Use task's test command or default to pytest
        cmd = test_cmd or "python -m pytest tests/ -x -v 2>&1 | head -200"

        result = await self.exec(cmd, timeout=120)

        # Parse test results
        passed = result.exit_code == 0

        return passed, result.output

    async def apply_patch(self, patch: str) -> bool:
        """Apply a git patch to the repository."""
        # Write patch to temp file
        await self.write_file("/tmp/fix.patch", patch)

        # Apply patch
        result = await self.exec("git apply /tmp/fix.patch")

        if result.exit_code != 0:
            logger.warning(f"Patch apply failed: {result.stderr}")
            # Try with --3way for conflicts
            result = await self.exec("git apply --3way /tmp/fix.patch")

        return result.exit_code == 0

    async def get_diff(self) -> str:
        """Get current git diff."""
        result = await self.exec("git diff")
        return result.stdout if result.exit_code == 0 else ""

    async def reset(self) -> bool:
        """Reset repository to clean state."""
        result = await self.exec("git checkout . && git clean -fd")
        return result.exit_code == 0

    async def get_container_url(self, port: int = 3000) -> str:
        """
        Get the URL to access a service running in the container.

        For visual testing, the frontend app runs on a port inside the container.
        This returns the network-accessible URL from other containers.
        """
        return f"http://{self.container_name}:{port}"

    async def start_dev_server(self, command: str = "npm run dev", port: int = 3000) -> bool:
        """
        Start a development server in the background.

        Returns True if server started successfully.
        """
        # Run in background with nohup
        result = await self.exec(f"nohup {command} > /tmp/dev-server.log 2>&1 &")

        # Wait for server to start
        await asyncio.sleep(3)

        # Check if port is listening
        check = await self.exec(f"curl -sf http://localhost:{port} > /dev/null && echo OK")
        return "OK" in check.stdout

    async def stop(self):
        """Stop and remove the sandbox container."""
        if self.container:
            try:
                logger.info(f"Stopping container: {self.container_name}")
                self.container.stop(timeout=10)
                self.container.remove(force=True)
                logger.info(f"Container removed: {self.container_name}")
            except NotFound:
                pass  # Already removed
            except Exception as e:
                logger.warning(f"Error stopping container: {e}")
            finally:
                self.container = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *args):
        await self.stop()

    def get_stats(self) -> Dict[str, Any]:
        """Get container resource usage stats."""
        if not self.container:
            return {}

        try:
            self.container.reload()
            stats = self.container.stats(stream=False)
            return {
                "cpu_percent": self._calc_cpu_percent(stats),
                "memory_mb": stats["memory_stats"].get("usage", 0) / 1024 / 1024,
                "status": self.container.status,
            }
        except Exception as e:
            return {"error": str(e)}

    def _calc_cpu_percent(self, stats: dict) -> float:
        """Calculate CPU percentage from Docker stats."""
        try:
            cpu_delta = (
                stats["cpu_stats"]["cpu_usage"]["total_usage"]
                - stats["precpu_stats"]["cpu_usage"]["total_usage"]
            )
            system_delta = (
                stats["cpu_stats"]["system_cpu_usage"] - stats["precpu_stats"]["system_cpu_usage"]
            )
            if system_delta > 0:
                return (cpu_delta / system_delta) * 100.0
        except (KeyError, ZeroDivisionError):
            pass
        return 0.0
