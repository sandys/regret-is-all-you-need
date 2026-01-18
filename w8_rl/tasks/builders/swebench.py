"""
SWE-bench Task Builder.

Builds task directories from SWE-bench datasets (Verified and Multimodal).
Downloads task metadata from HuggingFace and generates appropriate Dockerfiles.
"""

import json
import logging
from pathlib import Path
from typing import Iterator, List, Optional

from .base import TaskBuilder
from ..task import Task
from ..swebench_loader import SWEBenchVerifiedLoader, SWEBenchMultimodalLoader

logger = logging.getLogger(__name__)


# =============================================================================
# DOCKERFILE TEMPLATES
# =============================================================================

DOCKERFILE_JS = """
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

EXPOSE {serve_port}

CMD ["/bin/sh", "-c", "{serve_cmd} || npm start -- --port {serve_port} 2>/dev/null || npm start 2>/dev/null || serve -l {serve_port} ."]
"""

DOCKERFILE_PYTHON = """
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

RUN pip install --upgrade pip setuptools wheel
RUN {install_cmd}

EXPOSE {serve_port}

CMD ["/bin/sh", "-c", "{serve_cmd}"]
"""

DOCKERFILE_DJANGO = """
FROM python:{python_version}-slim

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

RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

RUN pip install --upgrade pip setuptools wheel
RUN {install_cmd}

# Create a minimal test project for visual testing
RUN mkdir -p /testproject
WORKDIR /testproject

RUN django-admin startproject testsite . || true
RUN echo "ALLOWED_HOSTS = ['*']" >> testsite/settings.py || true
RUN echo "DEBUG = True" >> testsite/settings.py || true
RUN python manage.py migrate --run-syncdb 2>/dev/null || true
RUN echo "from django.contrib.auth import get_user_model; User = get_user_model(); User.objects.create_superuser('admin', 'admin@test.com', 'admin')" | python manage.py shell 2>/dev/null || true

EXPOSE {serve_port}

CMD ["python", "manage.py", "runserver", "0.0.0.0:{serve_port}"]
"""

DOCKERFILE_MATPLOTLIB = """
FROM python:{python_version}-slim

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

RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

RUN pip install --upgrade pip setuptools wheel numpy
RUN {install_cmd}

RUN mkdir -p /tmp/matplotlib_output

EXPOSE {serve_port}

CMD ["python", "-m", "http.server", "{serve_port}", "--directory", "/tmp/matplotlib_output"]
"""

DOCKERFILE_SPHINX = """
FROM python:{python_version}-slim

RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

RUN git init && \\
    git remote add origin {github_url} && \\
    (git fetch --depth 1 origin {base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {base_commit})

RUN pip install --upgrade pip setuptools wheel
RUN {install_cmd}

RUN mkdir -p /tmp/sphinx_output

RUN cd doc && make html BUILDDIR=/tmp/sphinx_output 2>/dev/null || \\
    cd docs && make html BUILDDIR=/tmp/sphinx_output 2>/dev/null || \\
    sphinx-build -b html . /tmp/sphinx_output 2>/dev/null || \\
    echo "No docs to build"

EXPOSE {serve_port}

CMD ["python", "-m", "http.server", "{serve_port}", "--directory", "/tmp/sphinx_output/html"]
"""


class SWEBenchBuilder(TaskBuilder):
    """
    Builder for SWE-bench tasks.

    Loads task metadata from HuggingFace datasets and generates
    Dockerfiles based on the task type (Python/JS, Django/Matplotlib/etc).
    """

    def __init__(
        self,
        dataset: str = "verified",
        tasks_dir: Optional[Path] = None,
    ):
        """
        Initialize the SWE-bench builder.

        Args:
            dataset: Which dataset to use ("verified" or "multimodal")
            tasks_dir: Base directory for task subdirectories
        """
        super().__init__(tasks_dir)
        self.dataset = dataset

        if dataset == "verified":
            self._loader = SWEBenchVerifiedLoader()
        elif dataset == "multimodal":
            self._loader = SWEBenchMultimodalLoader()
        else:
            raise ValueError(f"Unknown dataset: {dataset}. Use 'verified' or 'multimodal'.")

    @property
    def source_name(self) -> str:
        return f"SWE-bench {self.dataset.capitalize()}"

    def _get_dockerfile_template(self, task: Task) -> str:
        """Get appropriate Dockerfile template for a task."""
        if task.is_python_task:
            ui_type = getattr(task, 'ui_type', None)
            if ui_type == "web_framework" and "django" in task.repo.lower():
                return DOCKERFILE_DJANGO
            elif ui_type == "visualization":
                return DOCKERFILE_MATPLOTLIB
            elif ui_type == "documentation":
                return DOCKERFILE_SPHINX
            else:
                return DOCKERFILE_PYTHON
        else:
            return DOCKERFILE_JS

    def _generate_dockerfile(self, task: Task) -> str:
        """Generate Dockerfile content for a task."""
        template = self._get_dockerfile_template(task)

        if task.is_python_task:
            return template.format(
                python_version=task.python_version or "3.11",
                github_url=task.github_url,
                base_commit=task.base_commit,
                install_cmd=task.install_cmd,
                serve_port=task.serve_port or 8000,
                serve_cmd=task.serve_cmd or f"python -m http.server {task.serve_port or 8000}",
            )
        else:
            return template.format(
                node_version=task.node_version,
                github_url=task.github_url,
                base_commit=task.base_commit,
                install_cmd=task.install_cmd,
                serve_cmd=task.serve_cmd,
                serve_port=task.serve_port,
            )

    def get_task(self, instance_id: str) -> Task:
        """Get a Task object from the SWE-bench dataset."""
        return self._loader.get_task(instance_id)

    def iter_tasks(self, limit: Optional[int] = None) -> Iterator[Task]:
        """Iterate over tasks in the dataset."""
        count = 0
        for task in self._loader.iter_tasks():
            yield task
            count += 1
            if limit and count >= limit:
                break

    def list_available(self, repo: Optional[str] = None) -> List[str]:
        """List available task instance IDs in the dataset."""
        if repo:
            return [t.instance_id for t in self._loader.get_tasks_by_repo(repo)]
        return [t.instance_id for t in self._loader.iter_tasks()]

    def build(
        self,
        instance_id: str,
        force: bool = False,
        **kwargs,
    ) -> Path:
        """
        Build a task directory from SWE-bench.

        Args:
            instance_id: SWE-bench instance ID
            force: Overwrite existing directory

        Returns:
            Path to created task directory
        """
        # Check if already exists
        if self.task_exists(instance_id) and not force:
            logger.info(f"Task {instance_id} already built, skipping")
            return self.get_task_dir(instance_id)

        # Load task from SWE-bench
        task = self.get_task(instance_id)

        # Create directory
        task_dir = self._create_task_dir(instance_id, force)

        # Generate and write Dockerfile
        dockerfile_content = self._generate_dockerfile(task)
        self._write_dockerfile(task_dir, dockerfile_content)
        logger.info(f"Created Dockerfile: {task_dir / 'Dockerfile'}")

        # Write metadata
        metadata = task.to_dict()
        self._write_metadata(task_dir, metadata)
        logger.info(f"Created metadata: {task_dir / 'metadata.json'}")

        # Write patches
        if task.patch:
            self._write_patch(task_dir, "fix.patch", task.patch)
            logger.info(f"Created fix.patch")

        if task.test_patch:
            self._write_patch(task_dir, "test.patch", task.test_patch)
            logger.info(f"Created test.patch")

        logger.info(f"Task directory ready: {task_dir}")
        return task_dir

    def build_batch(
        self,
        limit: int = 10,
        repo: Optional[str] = None,
        force: bool = False,
    ) -> List[Path]:
        """
        Build multiple task directories.

        Args:
            limit: Maximum number of tasks to build
            repo: Filter by repository
            force: Overwrite existing directories

        Returns:
            List of created task directory paths
        """
        results = []

        if repo:
            tasks = list(self._loader.get_tasks_by_repo(repo))[:limit]
        else:
            tasks = list(self.iter_tasks(limit))

        for task in tasks:
            try:
                path = self.build(task.instance_id, force=force)
                results.append(path)
            except Exception as e:
                logger.error(f"Failed to build {task.instance_id}: {e}")

        return results
