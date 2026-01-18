"""
Base interface for task builders.

Builders are responsible for the Build phase:
- Fetching source material (SWE-bench, GitHub, user files)
- Generating Dockerfiles
- Creating self-contained task directories

After a builder creates a task directory, the TaskExecutor
can run it without knowing the source.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Any

from ..spec import TaskSpec


class TaskBuilder(ABC):
    """
    Abstract base class for task builders.

    A builder creates self-contained task directories from some source.
    Each builder handles a different source:
    - SWEBenchBuilder: HuggingFace SWE-bench datasets
    - GitHubBuilder: Arbitrary GitHub repositories
    - CustomBuilder: User-provided Dockerfiles

    The output is always a task directory with:
    - Dockerfile
    - metadata.json
    - patches/ (optional)
    """

    def __init__(self, tasks_dir: Optional[Path] = None):
        """
        Initialize the builder.

        Args:
            tasks_dir: Base directory for task subdirectories
        """
        from ..executor import get_tasks_dir
        self.tasks_dir = tasks_dir or get_tasks_dir()
        self.tasks_dir.mkdir(parents=True, exist_ok=True)

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable name of this builder's source."""
        pass

    @abstractmethod
    def build(
        self,
        instance_id: str,
        force: bool = False,
        **kwargs,
    ) -> Path:
        """
        Build a task directory.

        Args:
            instance_id: Unique identifier for the task
            force: Overwrite existing directory if present
            **kwargs: Builder-specific arguments

        Returns:
            Path to the created task directory

        Raises:
            ValueError: If required arguments are missing
            FileExistsError: If directory exists and force=False
        """
        pass

    def task_exists(self, instance_id: str) -> bool:
        """Check if a task directory already exists."""
        task_dir = self.tasks_dir / instance_id
        return (task_dir / "Dockerfile").exists() and (task_dir / "metadata.json").exists()

    def get_task_dir(self, instance_id: str) -> Path:
        """Get path to a task directory."""
        return self.tasks_dir / instance_id

    def load_task(self, instance_id: str) -> TaskSpec:
        """Load TaskSpec from an existing task directory."""
        return TaskSpec.from_metadata(self.get_task_dir(instance_id))

    def _create_task_dir(self, instance_id: str, force: bool = False) -> Path:
        """
        Create the task directory structure.

        Args:
            instance_id: Task instance ID
            force: Overwrite if exists

        Returns:
            Path to task directory

        Raises:
            FileExistsError: If exists and not force
        """
        task_dir = self.tasks_dir / instance_id

        if task_dir.exists():
            if not force:
                raise FileExistsError(
                    f"Task directory already exists: {task_dir}. Use force=True to overwrite."
                )
            # Clean up existing
            import shutil
            shutil.rmtree(task_dir)

        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "patches").mkdir(exist_ok=True)

        return task_dir

    def _write_dockerfile(self, task_dir: Path, content: str) -> Path:
        """Write Dockerfile to task directory."""
        dockerfile_path = task_dir / "Dockerfile"
        dockerfile_path.write_text(content)
        return dockerfile_path

    def _write_metadata(self, task_dir: Path, metadata: Dict[str, Any]) -> Path:
        """Write metadata.json to task directory."""
        import json
        metadata_path = task_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))
        return metadata_path

    def _write_patch(self, task_dir: Path, name: str, content: str) -> Path:
        """Write a patch file to patches/ directory."""
        patch_path = task_dir / "patches" / name
        patch_path.write_text(content)
        return patch_path

    def list_built_tasks(self) -> List[str]:
        """List all task instance IDs that have been built."""
        result = []
        if not self.tasks_dir.exists():
            return result

        for task_dir in self.tasks_dir.iterdir():
            if task_dir.is_dir():
                if (task_dir / "Dockerfile").exists() and (task_dir / "metadata.json").exists():
                    result.append(task_dir.name)

        return sorted(result)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(tasks_dir={self.tasks_dir})"
