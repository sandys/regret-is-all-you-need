"""
TaskExecutor - Source-agnostic task execution.

This is the Execute phase of the Build/Execute separation.
The executor only works with task directories - it doesn't know or care
where they came from (SWE-bench, GitHub, custom, etc.).

Key responsibilities:
- Scan tasks/ directory for available tasks
- Load TaskSpec from metadata.json
- Build Docker images from Dockerfiles
- Execute tasks and collect rewards
"""

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import docker
from docker.errors import BuildError, ImageNotFound

from .spec import TaskSpec, TaskValidationError

logger = logging.getLogger(__name__)


def get_tasks_dir() -> Path:
    """Get the tasks directory path."""
    env_dir = os.environ.get("SWE_RL_TASKS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).parent.parent.parent / "tasks"


class TaskExecutor:
    """
    Source-agnostic task executor.

    The executor works exclusively with task directories. It:
    1. Scans for available tasks
    2. Loads TaskSpec from metadata.json
    3. Builds Docker images from Dockerfiles
    4. Runs tasks and collects rewards

    The executor never:
    - Fetches from HuggingFace
    - Downloads from GitHub
    - Generates Dockerfiles

    Those are responsibilities of the Build phase (builders).
    """

    def __init__(
        self,
        tasks_dir: Optional[Path] = None,
        docker_client: Optional[docker.DockerClient] = None,
        image_prefix: str = "swe-rl-task",
        network: str = "swe-rl-net",
    ):
        """
        Initialize the executor.

        Args:
            tasks_dir: Directory containing task subdirectories
            docker_client: Docker client (creates one if not provided)
            image_prefix: Prefix for Docker image names
            network: Docker network for containers
        """
        self.tasks_dir = tasks_dir or get_tasks_dir()
        self.docker_client = docker_client or docker.from_env()
        self.image_prefix = image_prefix
        self.network = network

    # =========================================================================
    # TASK DISCOVERY
    # =========================================================================

    def list_tasks(self) -> List[str]:
        """
        List all available task instance IDs.

        A task is available if it has both Dockerfile and metadata.json.

        Returns:
            Sorted list of instance IDs
        """
        available = []
        if not self.tasks_dir.exists():
            logger.warning(f"Tasks directory does not exist: {self.tasks_dir}")
            return available

        for task_dir in self.tasks_dir.iterdir():
            if not task_dir.is_dir():
                continue

            dockerfile = task_dir / "Dockerfile"
            metadata = task_dir / "metadata.json"

            if dockerfile.exists() and metadata.exists():
                available.append(task_dir.name)
            elif dockerfile.exists():
                logger.warning(f"Task {task_dir.name} missing metadata.json")
            elif metadata.exists():
                logger.warning(f"Task {task_dir.name} missing Dockerfile")

        return sorted(available)

    def iter_tasks(self) -> Iterator[TaskSpec]:
        """
        Iterate over all available TaskSpecs.

        Yields:
            TaskSpec for each valid task directory
        """
        for instance_id in self.list_tasks():
            try:
                yield self.load_task(instance_id)
            except TaskValidationError as e:
                logger.error(f"Failed to load task {instance_id}: {e}")
                continue

    def count_tasks(self) -> int:
        """Count available tasks."""
        return len(self.list_tasks())

    # =========================================================================
    # TASK LOADING
    # =========================================================================

    def load_task(self, instance_id: str) -> TaskSpec:
        """
        Load a TaskSpec from a task directory.

        Args:
            instance_id: Task instance ID (directory name)

        Returns:
            Loaded TaskSpec

        Raises:
            TaskValidationError: If task directory is invalid
        """
        task_dir = self.tasks_dir / instance_id

        if not task_dir.exists():
            raise TaskValidationError(f"Task directory not found: {task_dir}")

        return TaskSpec.from_metadata(task_dir)

    def validate_task(self, instance_id: str) -> Tuple[bool, List[str]]:
        """
        Validate a task directory.

        Args:
            instance_id: Task instance ID

        Returns:
            (is_valid, list of issues)
        """
        try:
            spec = self.load_task(instance_id)
            issues = spec.validate()
            return len(issues) == 0, issues
        except TaskValidationError as e:
            return False, [str(e)]

    def validate_all(self) -> Dict[str, List[str]]:
        """
        Validate all task directories.

        Returns:
            Dict mapping instance_id to list of issues (empty if valid)
        """
        results = {}
        for instance_id in self.list_tasks():
            _, issues = self.validate_task(instance_id)
            results[instance_id] = issues
        return results

    # =========================================================================
    # IMAGE BUILDING
    # =========================================================================

    def get_image_name(self, spec: TaskSpec) -> str:
        """Get Docker image name for a task."""
        return spec.image_name

    def image_exists(self, spec: TaskSpec) -> bool:
        """Check if Docker image exists for a task."""
        try:
            self.docker_client.images.get(spec.image_name)
            return True
        except ImageNotFound:
            return False

    def build_image(
        self,
        spec: TaskSpec,
        force_rebuild: bool = False,
    ) -> str:
        """
        Build Docker image for a task.

        Args:
            spec: Task specification
            force_rebuild: Force rebuild even if image exists

        Returns:
            Image name

        Raises:
            BuildError: If build fails
        """
        image_name = spec.image_name

        # Check if already exists
        if not force_rebuild and self.image_exists(spec):
            logger.info(f"Image {image_name} already exists, skipping build")
            return image_name

        if not spec.dockerfile_path.exists():
            raise TaskValidationError(
                f"Dockerfile not found: {spec.dockerfile_path}"
            )

        logger.info(f"Building image {image_name} from {spec.dockerfile_path}")

        try:
            # Use subprocess with BuildKit for --mount support
            env = os.environ.copy()
            env["DOCKER_BUILDKIT"] = "1"

            cmd = [
                "docker", "build",
                "-t", image_name,
                "-f", str(spec.dockerfile_path),
                str(spec.task_dir),
            ]

            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                logger.error(f"Build failed: {result.stderr}")
                raise BuildError(result.stderr, build_log=result.stderr.splitlines())

            logger.info(f"Successfully built image {image_name}")
            return image_name

        except BuildError:
            raise
        except Exception as e:
            logger.error(f"Failed to build image for {spec.instance_id}: {e}")
            raise BuildError(str(e), build_log=[])

    def build_gold_image(
        self,
        spec: TaskSpec,
        force_rebuild: bool = False,
    ) -> str:
        """
        Build gold (fixed) Docker image for a task.

        Args:
            spec: Task specification
            force_rebuild: Force rebuild even if image exists

        Returns:
            Gold image name

        Raises:
            BuildError: If build fails
            TaskValidationError: If no gold Dockerfile exists
        """
        gold_image_name = spec.gold_image_name

        # Check if already exists
        if not force_rebuild:
            try:
                self.docker_client.images.get(gold_image_name)
                logger.info(f"Gold image {gold_image_name} exists, skipping")
                return gold_image_name
            except ImageNotFound:
                pass

        # Check for Dockerfile.gold
        gold_dockerfile = spec.gold_dockerfile_path
        if gold_dockerfile is None:
            raise TaskValidationError(
                f"No Dockerfile.gold found for {spec.instance_id}"
            )

        logger.info(f"Building gold image {gold_image_name}")

        try:
            # Use subprocess with BuildKit for --mount support
            env = os.environ.copy()
            env["DOCKER_BUILDKIT"] = "1"

            cmd = [
                "docker", "build",
                "-t", gold_image_name,
                "-f", str(gold_dockerfile),
                str(spec.task_dir),
            ]

            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                logger.error(f"Build failed: {result.stderr}")
                raise BuildError(result.stderr, build_log=result.stderr.splitlines())

            logger.info(f"Successfully built gold image {gold_image_name}")
            return gold_image_name

        except BuildError:
            raise
        except Exception as e:
            logger.error(f"Failed to build gold image: {e}")
            raise BuildError(str(e), build_log=[])

    def build_all_images(
        self,
        force_rebuild: bool = False,
        limit: Optional[int] = None,
    ) -> Dict[str, str]:
        """
        Build images for all available tasks.

        Args:
            force_rebuild: Force rebuild of existing images
            limit: Maximum number of tasks to build

        Returns:
            Dict mapping instance_id to image_name (or error message)
        """
        results = {}
        task_ids = self.list_tasks()

        if limit:
            task_ids = task_ids[:limit]

        for instance_id in task_ids:
            try:
                spec = self.load_task(instance_id)
                image_name = self.build_image(spec, force_rebuild)
                results[instance_id] = image_name
            except Exception as e:
                logger.error(f"Failed to build {instance_id}: {e}")
                results[instance_id] = f"ERROR: {e}"

        return results

    # =========================================================================
    # CONTAINER MANAGEMENT
    # =========================================================================

    def start_container(
        self,
        spec: TaskSpec,
        name: Optional[str] = None,
        detach: bool = True,
    ) -> docker.models.containers.Container:
        """
        Start a container for a task.

        Args:
            spec: Task specification
            name: Container name (defaults to instance_id based)
            detach: Run in background

        Returns:
            Running container
        """
        image_name = spec.image_name

        # Ensure image exists
        if not self.image_exists(spec):
            self.build_image(spec)

        container_name = name or f"task-{spec.instance_id.replace('/', '-').replace('__', '-').lower()}"

        # Stop and remove existing container with same name
        try:
            existing = self.docker_client.containers.get(container_name)
            existing.stop(timeout=5)
            existing.remove(force=True)
        except docker.errors.NotFound:
            pass

        # Prepare port bindings
        ports = {}
        if spec.serve_port:
            ports[f"{spec.serve_port}/tcp"] = spec.serve_port

        container = self.docker_client.containers.run(
            image_name,
            name=container_name,
            detach=detach,
            network=self.network,
            ports=ports,
            labels={
                "swe-rl.instance_id": spec.instance_id,
                "swe-rl.role": "task",
            },
        )

        logger.info(f"Started container {container_name} for {spec.instance_id}")
        return container

    def stop_container(self, container_name: str, timeout: int = 10):
        """Stop and remove a task container."""
        try:
            container = self.docker_client.containers.get(container_name)
            container.stop(timeout=timeout)
            container.remove(force=True)
            logger.info(f"Stopped container {container_name}")
        except docker.errors.NotFound:
            logger.debug(f"Container {container_name} not found")

    # =========================================================================
    # UTILITY
    # =========================================================================

    def get_task_info(self, instance_id: str) -> Dict:
        """
        Get summary info about a task.

        Args:
            instance_id: Task instance ID

        Returns:
            Dict with task info
        """
        try:
            spec = self.load_task(instance_id)
            issues = spec.validate()

            return {
                "instance_id": spec.instance_id,
                "repo": spec.repo,
                "problem_statement": spec.problem_statement[:200] + "..."
                    if len(spec.problem_statement) > 200 else spec.problem_statement,
                "test_cmd": spec.test_cmd,
                "fail_to_pass_count": len(spec.fail_to_pass),
                "pass_to_pass_count": len(spec.pass_to_pass),
                "has_visual_component": spec.has_visual_component,
                "has_gold_patch": spec.has_gold_patch,
                "image_exists": self.image_exists(spec),
                "is_valid": len(issues) == 0,
                "validation_issues": issues,
            }
        except TaskValidationError as e:
            return {
                "instance_id": instance_id,
                "error": str(e),
                "is_valid": False,
            }

    def summary(self) -> Dict:
        """
        Get summary of all available tasks.

        Returns:
            Summary dict with counts and status
        """
        task_ids = self.list_tasks()
        valid_count = 0
        with_images = 0

        for instance_id in task_ids:
            try:
                spec = self.load_task(instance_id)
                if spec.is_valid():
                    valid_count += 1
                if self.image_exists(spec):
                    with_images += 1
            except TaskValidationError:
                pass

        return {
            "tasks_dir": str(self.tasks_dir),
            "total_tasks": len(task_ids),
            "valid_tasks": valid_count,
            "with_images": with_images,
            "task_ids": task_ids,
        }

    def __repr__(self) -> str:
        return f"TaskExecutor(tasks_dir={self.tasks_dir}, tasks={self.count_tasks()})"
