"""
Docker image builder for SWE-bench tasks.

Builds custom Docker images for each task with the necessary
dependencies and visual testing harness.

Supports:
- SWE-bench Multimodal (JavaScript frontend tasks)
- SWE-bench Verified (Python tasks with UI components)

Architecture:
- Build phase: `build_task_directory()` creates tasks/{instance_id}/ with Dockerfile + metadata
- Run phase: `build_image()` REQUIRES existing task directory

Supports per-task Dockerfiles in tasks/{instance_id}/Dockerfile
for complete customization of the build process.
"""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional

import docker
from docker.errors import BuildError, ImageNotFound

from .task import Task
from ..utils.docker_labels import get_compose_labels, SERVICE_TASK_RUNNER

logger = logging.getLogger(__name__)

# Default tasks directory (can be overridden via SWE_RL_TASKS_DIR env var)
def get_tasks_dir() -> Path:
    """Get the tasks directory path."""
    env_dir = os.environ.get("SWE_RL_TASKS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).parent.parent.parent / "tasks"

# Default Dockerfile template for Node.js frontend tasks
DOCKERFILE_TEMPLATE_JS = """
FROM node:{node_version}

# Install git, patch, and enable yarn via corepack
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

# Dockerfile template for Python tasks (Django, matplotlib, sphinx)
DOCKERFILE_TEMPLATE_PYTHON = """
FROM python:{python_version}-slim

# Install git, patch, and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    libpq-dev \\
    libffi-dev \\
    libssl-dev \\
    pkg-config \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install dependencies
RUN {install_cmd}

# Expose the server port
EXPOSE {serve_port}

# Default command
CMD ["/bin/sh", "-c", "{serve_cmd}"]
"""

# Django-specific Dockerfile template (with admin setup)
DOCKERFILE_TEMPLATE_DJANGO = """
FROM python:{python_version}-slim

# Install git, patch, and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    libpq-dev \\
    libffi-dev \\
    libssl-dev \\
    pkg-config \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install Django and dependencies
RUN {install_cmd}

# Create a minimal test project for visual testing
RUN mkdir -p /testproject
WORKDIR /testproject

# Create Django test project
RUN django-admin startproject testsite . || true

# Configure Django settings for testing
RUN echo "ALLOWED_HOSTS = ['*']" >> testsite/settings.py || true
RUN echo "DEBUG = True" >> testsite/settings.py || true

# Create initial database
RUN python manage.py migrate --run-syncdb 2>/dev/null || true

# Create superuser for admin access
RUN echo "from django.contrib.auth import get_user_model; User = get_user_model(); User.objects.create_superuser('admin', 'admin@test.com', 'admin')" | python manage.py shell 2>/dev/null || true

# Expose the server port
EXPOSE {serve_port}

# Run Django development server
CMD ["python", "manage.py", "runserver", "0.0.0.0:{serve_port}"]
"""

# Matplotlib-specific Dockerfile template (with plot server)
DOCKERFILE_TEMPLATE_MATPLOTLIB = """
FROM python:{python_version}-slim

# Install git, patch, and system dependencies for matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    libfreetype6-dev \\
    libpng-dev \\
    pkg-config \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel numpy

# Install matplotlib and dependencies
RUN {install_cmd}

# Create output directory for plots
RUN mkdir -p /tmp/matplotlib_output

# Create a simple plot server script
RUN echo 'import matplotlib\\nmatplotlib.use("Agg")\\nimport matplotlib.pyplot as plt\\nimport numpy as np\\n\\n# Generate test plot\\nfig, ax = plt.subplots()\\nax.plot([1,2,3,4], [1,4,2,3])\\nax.set_title("Test Plot")\\nfig.savefig("/tmp/matplotlib_output/test.png")\\nprint("Plot saved to /tmp/matplotlib_output/test.png")' > /tmp/generate_plot.py

# Generate initial plot
RUN python /tmp/generate_plot.py || true

# Expose the server port
EXPOSE {serve_port}

# Serve the output directory
CMD ["python", "-m", "http.server", "{serve_port}", "--directory", "/tmp/matplotlib_output"]
"""

# Sphinx-specific Dockerfile template (with docs server)
DOCKERFILE_TEMPLATE_SPHINX = """
FROM python:{python_version}-slim

# Install git, patch, and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install sphinx and dependencies
RUN {install_cmd}

# Create output directory for docs
RUN mkdir -p /tmp/sphinx_output

# Build sample docs (if doc/ exists)
RUN cd doc && make html BUILDDIR=/tmp/sphinx_output 2>/dev/null || \\
    cd docs && make html BUILDDIR=/tmp/sphinx_output 2>/dev/null || \\
    sphinx-build -b html . /tmp/sphinx_output 2>/dev/null || \\
    echo "No docs to build"

# Expose the server port
EXPOSE {serve_port}

# Serve the docs
CMD ["python", "-m", "http.server", "{serve_port}", "--directory", "/tmp/sphinx_output/html"]
"""


class TaskImageBuilder:
    """
    Build Docker images for SWE-bench tasks.

    Creates isolated containers with:
    - The repository at the buggy commit
    - All dependencies installed
    - A dev server ready to serve for visual testing

    Supports both JavaScript (Multimodal) and Python (Verified) tasks.

    Priority:
    1. If tasks/{instance_id}/Dockerfile exists → use it directly
    2. Otherwise → generate from template based on task type
    """

    def __init__(
        self,
        docker_client: Optional[docker.DockerClient] = None,
        image_prefix: str = "swe-rl-task",
        network: str = "swe-rl-net",
        tasks_dir: Optional[Path] = None,
    ):
        """
        Initialize the builder.

        Args:
            docker_client: Docker client (creates one if not provided)
            image_prefix: Prefix for image names
            network: Docker network to connect containers to
            tasks_dir: Directory containing per-task Dockerfiles
        """
        self.docker_client = docker_client or docker.from_env()
        self.image_prefix = image_prefix
        self.network = network
        self.tasks_dir = tasks_dir or get_tasks_dir()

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

    def get_task_dockerfile(self, task: Task) -> Optional[Path]:
        """
        Check if a per-task Dockerfile exists.

        Args:
            task: Task to check

        Returns:
            Path to Dockerfile if exists, None otherwise
        """
        dockerfile_path = self.tasks_dir / task.instance_id / "Dockerfile"
        if dockerfile_path.exists():
            return dockerfile_path
        return None

    def task_directory_exists(self, task: Task) -> bool:
        """
        Check if a task directory exists with a Dockerfile.

        Args:
            task: Task to check

        Returns:
            True if task directory exists with Dockerfile
        """
        return self.get_task_dockerfile(task) is not None

    def list_available_tasks(self) -> List[str]:
        """
        List all task instance_ids that have directories with Dockerfiles.

        Returns:
            List of instance_ids with existing task directories
        """
        available = []
        if not self.tasks_dir.exists():
            return available

        for task_dir in self.tasks_dir.iterdir():
            if task_dir.is_dir() and (task_dir / "Dockerfile").exists():
                available.append(task_dir.name)
        return sorted(available)

    def _get_dockerfile_template(self, task: Task) -> str:
        """
        Get the appropriate Dockerfile template for a task.

        Args:
            task: Task to get template for

        Returns:
            Dockerfile template string
        """
        if task.is_python_task:
            # Python task - choose template based on UI type
            ui_type = getattr(task, 'ui_type', None)
            if ui_type == "web_framework" and "django" in task.repo.lower():
                return DOCKERFILE_TEMPLATE_DJANGO
            elif ui_type == "visualization":
                return DOCKERFILE_TEMPLATE_MATPLOTLIB
            elif ui_type == "documentation":
                return DOCKERFILE_TEMPLATE_SPHINX
            else:
                return DOCKERFILE_TEMPLATE_PYTHON
        else:
            # JavaScript task
            return DOCKERFILE_TEMPLATE_JS

    def build_task_directory(
        self,
        task: Task,
        force: bool = False,
    ) -> Path:
        """
        Create a task directory with Dockerfile and metadata.

        This is the BUILD phase - creates everything needed for the RUN phase.
        Source code is cloned inside the Dockerfile (not on host).

        Args:
            task: Task to create directory for
            force: Overwrite existing directory

        Returns:
            Path to the created task directory

        Raises:
            FileExistsError: If directory exists and force=False
        """
        task_dir = self.tasks_dir / task.instance_id
        dockerfile_path = task_dir / "Dockerfile"
        metadata_path = task_dir / "metadata.json"

        # Check if already exists
        if dockerfile_path.exists() and not force:
            logger.info(f"Task directory already exists: {task_dir}")
            return task_dir

        # Create directory
        task_dir.mkdir(parents=True, exist_ok=True)

        # Get appropriate template
        template = self._get_dockerfile_template(task)

        # Generate Dockerfile content based on task type
        if task.is_python_task:
            dockerfile_content = template.format(
                python_version=task.python_version or "3.11",
                github_url=task.github_url,
                base_commit=task.base_commit,
                install_cmd=task.install_cmd,
                serve_port=task.serve_port or 8000,
                serve_cmd=task.serve_cmd or f"python -m http.server {task.serve_port or 8000}",
            )
        else:
            dockerfile_content = template.format(
                node_version=task.node_version,
                github_url=task.github_url,
                base_commit=task.base_commit,
                install_cmd=task.install_cmd,
                serve_cmd=task.serve_cmd,
                serve_port=task.serve_port,
            )

        # Write Dockerfile
        dockerfile_path.write_text(dockerfile_content)
        logger.info(f"Created Dockerfile: {dockerfile_path}")

        # Write metadata.json
        metadata = task.to_dict()
        metadata_path.write_text(json.dumps(metadata, indent=2))
        logger.info(f"Created metadata: {metadata_path}")

        # Create patches directory (empty, for future customization)
        patches_dir = task_dir / "patches"
        patches_dir.mkdir(exist_ok=True)

        # Save the fix patch for gold builds
        fix_patch_path = patches_dir / "fix.patch"
        fix_patch_path.write_text(task.patch)
        logger.info(f"Saved fix patch: {fix_patch_path}")

        # Save the test patch for gold builds (if available)
        if task.test_patch:
            test_patch_path = patches_dir / "test.patch"
            test_patch_path.write_text(task.test_patch)
            logger.info(f"Saved test patch: {test_patch_path}")

        logger.info(f"Task directory ready: {task_dir}")
        return task_dir

    def load_task_from_directory(self, instance_id: str) -> Optional[Task]:
        """
        Load a Task from its directory's metadata.json.

        Args:
            instance_id: Task instance ID

        Returns:
            Task object or None if not found
        """
        task_dir = self.tasks_dir / instance_id
        metadata_path = task_dir / "metadata.json"

        if not metadata_path.exists():
            return None

        try:
            with open(metadata_path) as f:
                data = json.load(f)
            return Task.from_dict(data)
        except Exception as e:
            logger.error(f"Failed to load task metadata: {e}")
            return None

    def build_image(
        self,
        task: Task,
        force_rebuild: bool = False,
    ) -> str:
        """
        Build a Docker image for a task.

        REQUIRES: Task directory must exist with a Dockerfile.
        Use build_task_directory() first to create it.

        Args:
            task: Task to build image for
            force_rebuild: Force rebuild even if image exists

        Returns:
            Image name that was built

        Raises:
            FileNotFoundError: If task directory doesn't exist
            BuildError: If build fails
        """
        image_name = self.get_image_name(task)

        # Check if image already exists
        if not force_rebuild and self.image_exists(task):
            logger.info(f"Image {image_name} already exists, skipping build")
            return image_name

        # REQUIRE task directory to exist
        task_dockerfile = self.get_task_dockerfile(task)
        if not task_dockerfile:
            raise FileNotFoundError(
                f"Task directory not found for {task.instance_id}. "
                f"Run 'build_task_directory()' first or use './run build' command."
            )

        logger.info(f"Building image {image_name} for task {task.instance_id}")
        logger.info(f"Using Dockerfile: {task_dockerfile}")

        try:
            image, build_logs = self.docker_client.images.build(
                path=str(task_dockerfile.parent),
                tag=image_name,
                rm=True,
                forcerm=True,
            )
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

        REQUIRES: Task directory must exist with patches/fix.patch.
        Use build_task_directory() first to create it.

        Args:
            task: Task to build gold image for
            force_rebuild: Force rebuild even if image exists

        Returns:
            Image name for the gold version

        Raises:
            FileNotFoundError: If task directory doesn't exist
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

        # REQUIRE task directory to exist
        task_dir = self.tasks_dir / task.instance_id
        if not (task_dir / "Dockerfile").exists():
            raise FileNotFoundError(
                f"Task directory not found for {task.instance_id}. "
                f"Run 'build_task_directory()' first or use './run build' command."
            )

        logger.info(f"Building gold image {image_name} for task {task.instance_id}")

        # Check for per-task Dockerfile.gold
        gold_dockerfile_path = task_dir / "Dockerfile.gold"
        fix_patch_path = task_dir / "patches" / "fix.patch"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            if gold_dockerfile_path.exists():
                # Use per-task gold Dockerfile directly
                logger.info(f"Using per-task Dockerfile.gold: {gold_dockerfile_path}")
                import shutil
                # Copy the entire task directory as build context
                build_context = tmpdir / "context"
                shutil.copytree(task_dir, build_context)

                try:
                    image, build_logs = self.docker_client.images.build(
                        path=str(build_context),
                        dockerfile="Dockerfile.gold",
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

            # Generate gold Dockerfile from template
            if task.is_python_task:
                # For Django tasks, we need to create a test project
                django_setup = ""
                if task.repo == "django/django":
                    django_setup = f'''
# Create a minimal test project for visual testing (Django)
RUN mkdir -p /testproject
WORKDIR /testproject
RUN django-admin startproject testsite . || true
RUN echo "ALLOWED_HOSTS = ['*']" >> testsite/settings.py || true
RUN echo "DEBUG = True" >> testsite/settings.py || true
RUN python manage.py migrate --run-syncdb 2>/dev/null || true
'''
                gold_dockerfile = f'''
FROM python:{task.python_version or "3.11"}-slim

RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

# Try shallow clone first, fall back to full clone if commit is orphaned
RUN git init && \\
    git remote add origin {task.github_url} && \\
    (git fetch --depth 1 origin {task.base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {task.base_commit})

# Apply the fix patch
COPY patches/fix.patch /tmp/fix.patch
RUN git apply /tmp/fix.patch || patch -p1 < /tmp/fix.patch

# Apply the test patch if it exists
COPY patches/ /tmp/patches/
RUN if [ -f /tmp/patches/test.patch ]; then git apply /tmp/patches/test.patch || patch -p1 < /tmp/patches/test.patch || true; fi

# Upgrade pip and install dependencies
RUN pip install --upgrade pip setuptools wheel
RUN {task.install_cmd}
{django_setup}
EXPOSE {task.serve_port or 8000}

CMD ["/bin/sh", "-c", "{task.serve_cmd or 'python -m http.server 8000'}"]
'''
            else:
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
COPY patches/fix.patch /tmp/fix.patch
RUN git apply /tmp/fix.patch || patch -p1 < /tmp/fix.patch

# Apply the test patch if it exists
COPY patches/ /tmp/patches/
RUN if [ -f /tmp/patches/test.patch ]; then git apply /tmp/patches/test.patch || patch -p1 < /tmp/patches/test.patch || true; fi

# Install dependencies (with --ignore-scripts fallback for native build issues)
RUN {task.install_cmd} || ({task.install_cmd} --ignore-scripts)

# Install serve as fallback for static files
RUN npm install -g serve

EXPOSE {task.serve_port}

# Default command: try serve command, fall back to npm start or static serve
CMD ["/bin/sh", "-c", "{task.serve_cmd} || npm start -- --port {task.serve_port} 2>/dev/null || npm start 2>/dev/null || serve -l {task.serve_port} ."]
'''

            # Copy task directory to build context (includes patches/)
            import shutil
            build_context = tmpdir / "context"
            shutil.copytree(task_dir, build_context)

            # Write the generated gold Dockerfile
            dockerfile_path = build_context / "Dockerfile.gold.generated"
            dockerfile_path.write_text(gold_dockerfile)

            try:
                image, build_logs = self.docker_client.images.build(
                    path=str(build_context),
                    dockerfile="Dockerfile.gold.generated",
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

    from .swebench_loader import SWEBenchMultimodalLoader, SWEBenchVerifiedLoader

    parser = argparse.ArgumentParser(description="Build Docker images for SWE-bench tasks")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["multimodal", "verified"],
        default="verified",
        help="Which dataset to use",
    )
    parser.add_argument("--task", type=str, help="Build image for specific task")
    parser.add_argument("--repo", type=str, help="Build images for all tasks in a repo")
    parser.add_argument("--all", action="store_true", help="Build images for all tasks")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    parser.add_argument("--gold", action="store_true", help="Also build gold images")
    parser.add_argument("--limit", type=int, default=10, help="Limit number of tasks")

    args = parser.parse_args()

    if args.dataset == "verified":
        loader = SWEBenchVerifiedLoader()
    else:
        loader = SWEBenchMultimodalLoader()

    builder = TaskImageBuilder()

    tasks = []
    if args.task:
        tasks = [loader.get_task(args.task)]
    elif args.repo:
        tasks = loader.get_tasks_by_repo(args.repo)[:args.limit]
    elif args.all:
        tasks = list(loader.iter_tasks())[:args.limit]
    else:
        parser.print_help()
        return

    for task in tasks:
        print(f"Building directory for {task.instance_id} ({task.language})...")
        try:
            builder.build_task_directory(task, force=args.force)
            if args.gold:
                print(f"  Building gold image...")
                builder.build_gold_image(task, force_rebuild=args.force)
        except Exception as e:
            print(f"  Failed: {e}")


if __name__ == "__main__":
    main()
