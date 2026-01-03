"""
Docker image builder for SWE-bench Multimodal tasks.

Builds custom Docker images for each task with the necessary
dependencies and visual testing harness.
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import docker
from docker.errors import BuildError, ImageNotFound

from .task import Task
from ..utils.docker_labels import get_compose_labels, SERVICE_TASK_RUNNER

logger = logging.getLogger(__name__)

# Default Dockerfile template for Node.js frontend tasks
# Uses shallow clone with specific commit fetch for speed
DOCKERFILE_TEMPLATE = """
FROM node:{node_version}

# Install git and enable yarn via corepack
RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    && rm -rf /var/lib/apt/lists/* \\
    && corepack enable

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

# Install dependencies (with --ignore-scripts fallback for native build issues)
RUN {install_cmd} || ({install_cmd} --ignore-scripts)

# Install serve as fallback for static files
RUN npm install -g serve

# Expose the dev server port
EXPOSE {serve_port}

# Default command: try serve command, fall back to npm start or static serve
CMD ["/bin/sh", "-c", "{serve_cmd} || npm start -- --port {serve_port} 2>/dev/null || npm start 2>/dev/null || serve -l {serve_port} ."]
"""


class TaskImageBuilder:
    """
    Build Docker images for SWE-bench Multimodal tasks.

    Creates isolated containers with:
    - The repository at the buggy commit
    - All dependencies installed
    - A dev server ready to serve for visual testing
    """

    def __init__(
        self,
        docker_client: Optional[docker.DockerClient] = None,
        image_prefix: str = "swe-rl-task",
        network: str = "swe-rl-net",
    ):
        """
        Initialize the builder.

        Args:
            docker_client: Docker client (creates one if not provided)
            image_prefix: Prefix for image names
            network: Docker network to connect containers to
        """
        self.docker_client = docker_client or docker.from_env()
        self.image_prefix = image_prefix
        self.network = network

    def get_image_name(self, task: Task) -> str:
        """
        Get the Docker image name for a task.

        Args:
            task: Task to get image name for

        Returns:
            Image name with tag
        """
        # Sanitize instance_id for use as tag
        safe_id = task.instance_id.replace("/", "-").replace("__", "-").lower()
        return f"{self.image_prefix}:{safe_id}"

    def image_exists(self, task: Task) -> bool:
        """
        Check if an image already exists for this task.

        Args:
            task: Task to check

        Returns:
            True if image exists
        """
        image_name = self.get_image_name(task)
        try:
            self.docker_client.images.get(image_name)
            return True
        except ImageNotFound:
            return False

    def build_image(
        self,
        task: Task,
        force_rebuild: bool = False,
        dockerfile_template: Optional[str] = None,
    ) -> str:
        """
        Build a Docker image for a task.

        Args:
            task: Task to build image for
            force_rebuild: Force rebuild even if image exists
            dockerfile_template: Custom Dockerfile template

        Returns:
            Image name that was built

        Raises:
            BuildError: If build fails
        """
        image_name = self.get_image_name(task)

        # Check if image already exists
        if not force_rebuild and self.image_exists(task):
            logger.info(f"Image {image_name} already exists, skipping build")
            return image_name

        logger.info(f"Building image {image_name} for task {task.instance_id}")

        # Use provided template or default
        template = dockerfile_template or DOCKERFILE_TEMPLATE

        # Fill in the template
        dockerfile_content = template.format(
            node_version=task.node_version,
            github_url=task.github_url,
            base_commit=task.base_commit,
            install_cmd=task.install_cmd,
            serve_cmd=task.serve_cmd,
            serve_port=task.serve_port,
        )

        # Create a temporary directory with the Dockerfile
        with tempfile.TemporaryDirectory() as tmpdir:
            dockerfile_path = Path(tmpdir) / "Dockerfile"
            dockerfile_path.write_text(dockerfile_content)

            try:
                # Build the image
                image, build_logs = self.docker_client.images.build(
                    path=tmpdir,
                    tag=image_name,
                    rm=True,  # Remove intermediate containers
                    forcerm=True,  # Force remove on failure
                )

                # Log build output
                for log in build_logs:
                    if "stream" in log:
                        logger.debug(log["stream"].strip())
                    elif "error" in log:
                        logger.error(log["error"])

                logger.info(f"Successfully built image {image_name}")
                return image_name

            except BuildError as e:
                logger.error(f"Failed to build image for {task.instance_id}: {e}")
                raise

    def build_gold_image(
        self,
        task: Task,
        force_rebuild: bool = False,
    ) -> str:
        """
        Build a "gold" image with the fix applied.

        This is used to capture the gold screenshot.

        Args:
            task: Task to build gold image for
            force_rebuild: Force rebuild even if image exists

        Returns:
            Image name for the gold version
        """
        # Use a different tag for gold images
        safe_id = task.instance_id.replace("/", "-").replace("__", "-").lower()
        image_name = f"{self.image_prefix}:{safe_id}-gold"

        if not force_rebuild:
            try:
                self.docker_client.images.get(image_name)
                logger.info(f"Gold image {image_name} already exists, skipping build")
                return image_name
            except ImageNotFound:
                pass

        logger.info(f"Building gold image {image_name} for task {task.instance_id}")

        # Gold Dockerfile: shallow clone, apply patch (optimized for speed)
        gold_dockerfile = f'''
FROM node:{task.node_version}

RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    && rm -rf /var/lib/apt/lists/* \\
    && corepack enable

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {task.github_url} && \\
    (git fetch --depth 1 origin {task.base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {task.base_commit})

# Apply the fix patch
COPY fix.patch /tmp/fix.patch
RUN git apply /tmp/fix.patch || patch -p1 < /tmp/fix.patch

# Install dependencies (with --ignore-scripts fallback for native build issues)
RUN {task.install_cmd} || ({task.install_cmd} --ignore-scripts)

# Install serve as fallback for static files
RUN npm install -g serve

EXPOSE {task.serve_port}

# Default command: try serve command, fall back to npm start or static serve
CMD ["/bin/sh", "-c", "{task.serve_cmd} || npm start -- --port {task.serve_port} 2>/dev/null || npm start 2>/dev/null || serve -l {task.serve_port} ."]
'''

        with tempfile.TemporaryDirectory() as tmpdir:
            dockerfile_path = Path(tmpdir) / "Dockerfile"
            dockerfile_path.write_text(gold_dockerfile)

            # Write the patch file
            patch_path = Path(tmpdir) / "fix.patch"
            patch_path.write_text(task.patch)

            try:
                image, build_logs = self.docker_client.images.build(
                    path=tmpdir,
                    tag=image_name,
                    rm=True,
                    forcerm=True,
                )

                for log in build_logs:
                    if "stream" in log:
                        logger.debug(log["stream"].strip())

                logger.info(f"Successfully built gold image {image_name}")
                return image_name

            except BuildError as e:
                logger.error(f"Failed to build gold image for {task.instance_id}: {e}")
                raise

    def run_container(
        self,
        image_name: str,
        container_name: Optional[str] = None,
        detach: bool = True,
        auto_remove: bool = False,
    ) -> docker.models.containers.Container:
        """
        Run a container from a task image.

        Args:
            image_name: Image to run
            container_name: Optional container name
            detach: Run in background
            auto_remove: Remove container when stopped

        Returns:
            Container object
        """
        return self.docker_client.containers.run(
            image_name,
            name=container_name,
            detach=detach,
            network=self.network,
            auto_remove=auto_remove,
            labels=get_compose_labels(SERVICE_TASK_RUNNER),
        )

    def cleanup_image(self, task: Task):
        """
        Remove the image for a task.

        Args:
            task: Task to cleanup
        """
        image_name = self.get_image_name(task)
        try:
            self.docker_client.images.remove(image_name, force=True)
            logger.info(f"Removed image {image_name}")
        except ImageNotFound:
            pass


def main():
    """CLI for building task images."""
    import argparse

    from .swebench_loader import SWEBenchMultimodalLoader

    parser = argparse.ArgumentParser(description="Build Docker images for SWE-bench tasks")
    parser.add_argument("--task", type=str, help="Build image for specific task")
    parser.add_argument("--repo", type=str, help="Build images for all tasks in a repo")
    parser.add_argument("--all", action="store_true", help="Build images for all tasks")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    parser.add_argument("--gold", action="store_true", help="Also build gold images")

    args = parser.parse_args()

    loader = SWEBenchMultimodalLoader()
    builder = TaskImageBuilder()

    tasks = []
    if args.task:
        tasks = [loader.get_task(args.task)]
    elif args.repo:
        tasks = loader.get_tasks_by_repo(args.repo)
    elif args.all:
        tasks = list(loader.iter_tasks())
    else:
        parser.print_help()
        return

    for task in tasks:
        print(f"Building image for {task.instance_id}...")
        try:
            builder.build_image(task, force_rebuild=args.force)
            if args.gold:
                builder.build_gold_image(task, force_rebuild=args.force)
        except Exception as e:
            print(f"  Failed: {e}")


if __name__ == "__main__":
    main()
