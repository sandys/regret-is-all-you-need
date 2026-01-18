"""
GitHub Repository Task Builder.

Builds task directories from arbitrary GitHub repositories.
Useful for creating custom tasks from any repo, not just SWE-bench.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

from .base import TaskBuilder

logger = logging.getLogger(__name__)


# Dockerfile templates for GitHub repos
DOCKERFILE_PYTHON_GITHUB = """
FROM python:{python_version}-slim

RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /testbed

# Clone repository at specific ref
RUN git init && \\
    git remote add origin https://github.com/{repo}.git && \\
    (git fetch --depth 1 origin {ref} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {ref})

# Install dependencies
RUN pip install --upgrade pip setuptools wheel
{install_steps}

EXPOSE {serve_port}

CMD {cmd}
"""

DOCKERFILE_NODE_GITHUB = """
FROM node:{node_version}

RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    && rm -rf /var/lib/apt/lists/* \\
    && corepack enable

WORKDIR /testbed

RUN git init && \\
    git remote add origin https://github.com/{repo}.git && \\
    (git fetch --depth 1 origin {ref} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {ref})

# Install dependencies
{install_steps}

RUN npm install -g serve

EXPOSE {serve_port}

CMD {cmd}
"""


class GitHubBuilder(TaskBuilder):
    """
    Builder for tasks from arbitrary GitHub repositories.

    Creates task directories from any GitHub repo, not limited to SWE-bench.
    Useful for:
    - Creating tasks from new/unreleased repositories
    - Custom codebases
    - Research prototypes
    """

    @property
    def source_name(self) -> str:
        return "GitHub Repository"

    def build(
        self,
        instance_id: str,
        force: bool = False,
        repo: str = None,
        ref: str = "main",
        problem_statement: str = "",
        test_cmd: str = "pytest",
        fail_to_pass: List[str] = None,
        pass_to_pass: List[str] = None,
        language: str = "python",
        python_version: str = "3.11",
        node_version: str = "20",
        install_cmd: str = None,
        serve_cmd: str = None,
        serve_port: int = 8000,
        **kwargs,
    ) -> Path:
        """
        Build a task directory from a GitHub repository.

        Args:
            instance_id: Unique identifier for this task
            force: Overwrite existing directory
            repo: GitHub repo in "owner/name" format (required)
            ref: Git ref to checkout (branch, tag, or commit)
            problem_statement: Description of the task/bug
            test_cmd: Command to run tests
            fail_to_pass: Tests that should pass after fix
            pass_to_pass: Tests that should remain passing
            language: "python" or "javascript"
            python_version: Python version for Python tasks
            node_version: Node version for JS tasks
            install_cmd: Custom install command
            serve_cmd: Command to start dev server
            serve_port: Port for dev server

        Returns:
            Path to created task directory
        """
        if not repo:
            raise ValueError("repo is required (format: 'owner/name')")

        if not problem_statement:
            raise ValueError("problem_statement is required")

        fail_to_pass = fail_to_pass or []
        pass_to_pass = pass_to_pass or []

        # Check if exists
        if self.task_exists(instance_id) and not force:
            logger.info(f"Task {instance_id} already built, skipping")
            return self.get_task_dir(instance_id)

        # Create directory
        task_dir = self._create_task_dir(instance_id, force)

        # Generate Dockerfile
        dockerfile_content = self._generate_dockerfile(
            repo=repo,
            ref=ref,
            language=language,
            python_version=python_version,
            node_version=node_version,
            install_cmd=install_cmd,
            serve_cmd=serve_cmd,
            serve_port=serve_port,
        )
        self._write_dockerfile(task_dir, dockerfile_content)
        logger.info(f"Created Dockerfile for {repo}@{ref}")

        # Write metadata
        metadata = {
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": ref,
            "problem_statement": problem_statement,
            "test_cmd": test_cmd,
            "fail_to_pass": json.dumps(fail_to_pass),
            "pass_to_pass": json.dumps(pass_to_pass),
            "serve_cmd": serve_cmd,
            "serve_port": serve_port,
            "python_version": python_version if language == "python" else None,
            "node_version": node_version if language == "javascript" else None,
            "source": "github",
        }
        self._write_metadata(task_dir, metadata)
        logger.info(f"Created metadata.json")

        logger.info(f"Task directory ready: {task_dir}")
        return task_dir

    def _generate_dockerfile(
        self,
        repo: str,
        ref: str,
        language: str,
        python_version: str,
        node_version: str,
        install_cmd: Optional[str],
        serve_cmd: Optional[str],
        serve_port: int,
    ) -> str:
        """Generate Dockerfile content."""
        if language == "python":
            # Default install steps
            if install_cmd:
                install_steps = f"RUN {install_cmd}"
            else:
                install_steps = """RUN if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
RUN if [ -f setup.py ]; then pip install -e .; fi
RUN if [ -f pyproject.toml ]; then pip install -e .; fi"""

            # Default command
            if serve_cmd:
                cmd = f'["/bin/sh", "-c", "{serve_cmd}"]'
            else:
                cmd = f'["python", "-m", "http.server", "{serve_port}"]'

            return DOCKERFILE_PYTHON_GITHUB.format(
                python_version=python_version,
                repo=repo,
                ref=ref,
                install_steps=install_steps,
                serve_port=serve_port,
                cmd=cmd,
            )

        elif language == "javascript":
            # Default install steps
            if install_cmd:
                install_steps = f"RUN {install_cmd}"
            else:
                install_steps = """RUN if [ -f yarn.lock ]; then yarn install; else npm install; fi"""

            # Default command
            if serve_cmd:
                cmd = f'["/bin/sh", "-c", "{serve_cmd}"]'
            else:
                cmd = f'["serve", "-l", "{serve_port}", "."]'

            return DOCKERFILE_NODE_GITHUB.format(
                node_version=node_version,
                repo=repo,
                ref=ref,
                install_steps=install_steps,
                serve_port=serve_port,
                cmd=cmd,
            )

        else:
            raise ValueError(f"Unsupported language: {language}")


# Convenience function for quick task creation
def build_from_github(
    instance_id: str,
    repo: str,
    problem_statement: str,
    test_cmd: str = "pytest",
    fail_to_pass: List[str] = None,
    ref: str = "main",
    **kwargs,
) -> Path:
    """
    Quick helper to build a task from GitHub.

    Example:
        build_from_github(
            instance_id="flask-test-task",
            repo="pallets/flask",
            problem_statement="Fix authentication bug",
            test_cmd="pytest tests/",
            fail_to_pass=["test_auth"],
        )
    """
    builder = GitHubBuilder()
    return builder.build(
        instance_id=instance_id,
        repo=repo,
        ref=ref,
        problem_statement=problem_statement,
        test_cmd=test_cmd,
        fail_to_pass=fail_to_pass or [],
        **kwargs,
    )
