"""
Custom Task Builder.

Builds task directories from user-provided Dockerfiles.
Gives full control over the task environment.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import List, Optional

from .base import TaskBuilder

logger = logging.getLogger(__name__)


class CustomBuilder(TaskBuilder):
    """
    Builder for custom tasks with user-provided Dockerfiles.

    Use this when you need full control over the Docker environment.
    Simply provide a Dockerfile and the task metadata.
    """

    @property
    def source_name(self) -> str:
        return "Custom Dockerfile"

    def build(
        self,
        instance_id: str,
        force: bool = False,
        dockerfile: str = None,
        dockerfile_path: Path = None,
        problem_statement: str = "",
        test_cmd: str = "pytest",
        fail_to_pass: List[str] = None,
        pass_to_pass: List[str] = None,
        serve_cmd: str = None,
        serve_port: int = None,
        repo: str = None,
        patch: str = None,
        context_dir: Path = None,
        **kwargs,
    ) -> Path:
        """
        Build a task directory from a custom Dockerfile.

        Args:
            instance_id: Unique identifier for this task
            force: Overwrite existing directory
            dockerfile: Dockerfile content as string
            dockerfile_path: Path to Dockerfile (alternative to dockerfile)
            problem_statement: Description of the task/bug
            test_cmd: Command to run tests
            fail_to_pass: Tests that should pass after fix
            pass_to_pass: Tests that should remain passing
            serve_cmd: Command to start dev server
            serve_port: Port for dev server
            repo: Optional repo identifier
            patch: Optional gold patch content
            context_dir: Directory to copy as build context

        Returns:
            Path to created task directory
        """
        if not dockerfile and not dockerfile_path:
            raise ValueError("Either dockerfile or dockerfile_path is required")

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

        # Copy context directory if provided
        if context_dir and context_dir.exists():
            for item in context_dir.iterdir():
                dest = task_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)
            logger.info(f"Copied context from {context_dir}")

        # Write Dockerfile
        if dockerfile_path:
            dockerfile_content = dockerfile_path.read_text()
        else:
            dockerfile_content = dockerfile

        self._write_dockerfile(task_dir, dockerfile_content)
        logger.info(f"Created Dockerfile")

        # Write metadata
        metadata = {
            "instance_id": instance_id,
            "problem_statement": problem_statement,
            "test_cmd": test_cmd,
            "fail_to_pass": json.dumps(fail_to_pass),
            "pass_to_pass": json.dumps(pass_to_pass),
            "serve_cmd": serve_cmd,
            "serve_port": serve_port,
            "repo": repo,
            "patch": patch,
            "source": "custom",
        }
        # Remove None values
        metadata = {k: v for k, v in metadata.items() if v is not None}
        self._write_metadata(task_dir, metadata)
        logger.info(f"Created metadata.json")

        # Write patch if provided
        if patch:
            self._write_patch(task_dir, "fix.patch", patch)
            logger.info(f"Created fix.patch")

        logger.info(f"Task directory ready: {task_dir}")
        return task_dir

    def build_from_directory(
        self,
        source_dir: Path,
        instance_id: Optional[str] = None,
        force: bool = False,
        **kwargs,
    ) -> Path:
        """
        Build a task from an existing directory with Dockerfile.

        Args:
            source_dir: Directory containing Dockerfile
            instance_id: Task ID (defaults to directory name)
            force: Overwrite existing
            **kwargs: Additional metadata fields

        Returns:
            Path to created task directory
        """
        source_dir = Path(source_dir)

        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        dockerfile_path = source_dir / "Dockerfile"
        if not dockerfile_path.exists():
            raise FileNotFoundError(f"Dockerfile not found in {source_dir}")

        instance_id = instance_id or source_dir.name

        # Check for existing metadata
        metadata_path = source_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                existing = json.load(f)
            # Merge with kwargs (kwargs take precedence)
            for key, value in existing.items():
                if key not in kwargs:
                    kwargs[key] = value

        # Ensure required fields
        if "problem_statement" not in kwargs:
            kwargs["problem_statement"] = f"Task from {source_dir.name}"

        return self.build(
            instance_id=instance_id,
            force=force,
            dockerfile_path=dockerfile_path,
            context_dir=source_dir,
            **kwargs,
        )


# Convenience function
def build_custom_task(
    instance_id: str,
    dockerfile: str,
    problem_statement: str,
    test_cmd: str = "pytest",
    fail_to_pass: List[str] = None,
    **kwargs,
) -> Path:
    """
    Quick helper to build a custom task.

    Example:
        build_custom_task(
            instance_id="my-custom-task",
            dockerfile='''
                FROM python:3.11
                WORKDIR /app
                COPY . .
                RUN pip install -r requirements.txt
            ''',
            problem_statement="Fix the bug in main.py",
            test_cmd="pytest tests/",
            fail_to_pass=["test_main"],
        )
    """
    builder = CustomBuilder()
    return builder.build(
        instance_id=instance_id,
        dockerfile=dockerfile,
        problem_statement=problem_statement,
        test_cmd=test_cmd,
        fail_to_pass=fail_to_pass or [],
        **kwargs,
    )
