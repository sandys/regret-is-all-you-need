"""
Design2Code Task Builder.

Builds task directories from the Design2Code dataset (SALT-NLP/Design2Code).
Design2Code evaluates vision-language models on webpage screenshot-to-code generation.

Each task:
- Contains a reference screenshot (the target)
- Agent generates HTML that should match the screenshot
- Rewards computed by rendering HTML in WootzApp and comparing to reference
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

from .base import TaskBuilder

logger = logging.getLogger(__name__)


class Design2CodeBuilder(TaskBuilder):
    """
    Build tasks from Design2Code dataset.

    Creates task directories where:
    - reference.png: Original webpage screenshot (ground truth)
    - metadata.json: Task spec with problem statement
    - Dockerfile: Simple server for rendering generated HTML

    The agent task is to generate HTML that, when rendered,
    matches the reference screenshot as closely as possible.
    """

    def __init__(
        self,
        tasks_dir: Optional[Path] = None,
        dataset_split: str = "train",
    ):
        """
        Initialize Design2Code builder.

        Args:
            tasks_dir: Directory for task subdirectories
            dataset_split: Dataset split (default: "train" - Design2Code only has train)
        """
        super().__init__(tasks_dir)
        self.dataset_split = dataset_split
        self._dataset = None

    @property
    def source_name(self) -> str:
        return "Design2Code (SALT-NLP)"

    def _load_dataset(self, limit: Optional[int] = None):
        """Load Design2Code dataset from HuggingFace."""
        if self._dataset is not None:
            return self._dataset

        try:
            from datasets import load_dataset

            logger.info(f"Loading Design2Code dataset (split={self.dataset_split})")

            if limit:
                split_spec = f"{self.dataset_split}[:{limit}]"
            else:
                split_spec = self.dataset_split

            self._dataset = load_dataset("SALT-NLP/Design2Code", split=split_spec)
            logger.info(f"Loaded {len(self._dataset)} webpages")
            return self._dataset

        except ImportError:
            raise RuntimeError(
                "datasets library required. Install with: pip install datasets"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load Design2Code dataset: {e}")

    def build(
        self,
        instance_id: str,
        force: bool = False,
        **kwargs,
    ) -> Path:
        """
        Build a single Design2Code task.

        Args:
            instance_id: Task ID (format: design2code_XXXX)
            force: Overwrite existing directory
            **kwargs:
                - image: PIL Image (reference screenshot)
                - html: Original HTML (optional, for ground truth comparison)
                - category: Webpage category (optional)

        Returns:
            Path to created task directory
        """
        # Extract index from instance_id
        if not instance_id.startswith("design2code_"):
            raise ValueError(f"Invalid instance_id format: {instance_id}")

        # Create task directory
        task_dir = self._create_task_dir(instance_id, force=force)

        try:
            # Get image and metadata from kwargs or dataset
            image = kwargs.get("image")
            html = kwargs.get("html", "")
            category = kwargs.get("category", "unknown")

            if image is None:
                # Try to load from dataset by index
                idx = int(instance_id.split("_")[1])
                ds = self._load_dataset()
                if idx >= len(ds):
                    raise ValueError(f"Index {idx} out of range for dataset")
                item = ds[idx]
                image = item.get("image")
                html = item.get("html", item.get("text", ""))
                category = item.get("category", "unknown")

            # Save reference screenshot
            reference_path = task_dir / "reference.png"
            if hasattr(image, "save"):
                image.save(reference_path)
            else:
                raise ValueError("image must be a PIL Image with save() method")

            # Create problem statement
            problem_statement = self._create_problem_statement(instance_id)

            # Create Dockerfile
            dockerfile_content = self._create_dockerfile()
            self._write_dockerfile(task_dir, dockerfile_content)

            # Create metadata
            metadata = {
                "instance_id": instance_id,
                "problem_statement": problem_statement,
                "test_cmd": "",  # No tests for Design2Code
                "fail_to_pass": "[]",
                "pass_to_pass": "[]",
                # Visual reward settings
                "serve_cmd": "python -m http.server 8000 --bind 0.0.0.0",
                "serve_port": 8000,
                # Design2Code specific fields
                "reference_image_path": str(reference_path),
                "reference_html": html,
                "category": category,
                "task_type": "design2code",
            }
            self._write_metadata(task_dir, metadata)

            logger.info(f"Built Design2Code task: {instance_id}")
            return task_dir

        except Exception as e:
            # Clean up on failure
            import shutil
            if task_dir.exists():
                shutil.rmtree(task_dir)
            raise RuntimeError(f"Failed to build {instance_id}: {e}") from e

    def build_batch(
        self,
        limit: int = 10,
        force: bool = False,
    ) -> List[Path]:
        """
        Build multiple Design2Code tasks from dataset.

        Args:
            limit: Maximum number of tasks to build
            force: Overwrite existing directories

        Returns:
            List of paths to created task directories
        """
        ds = self._load_dataset(limit=limit)

        paths = []
        for i, item in enumerate(ds):
            instance_id = f"design2code_{i:04d}"

            try:
                path = self.build(
                    instance_id=instance_id,
                    force=force,
                    image=item.get("image"),
                    html=item.get("html", item.get("text", "")),
                    category=item.get("category", "unknown"),
                )
                paths.append(path)
            except FileExistsError:
                logger.warning(f"Skipping {instance_id}: already exists (use force=True)")
            except Exception as e:
                logger.error(f"Failed to build {instance_id}: {e}")

        logger.info(f"Built {len(paths)}/{limit} Design2Code tasks")
        return paths

    def _create_problem_statement(self, instance_id: str) -> str:
        """Create the agent's problem statement."""
        return f"""Generate HTML/CSS code that recreates the webpage shown in the reference screenshot.

Task: {instance_id}

Requirements:
1. Create a complete, self-contained HTML file
2. Include all CSS inline or in <style> tags
3. Match the layout, colors, fonts, and spacing exactly
4. Use semantic HTML elements where appropriate
5. No JavaScript unless necessary for layout

The reference screenshot is attached to this task.
Output only the HTML code, wrapped in ```html and ``` markers."""

    def _create_dockerfile(self) -> str:
        """Create Dockerfile for serving generated HTML."""
        return """FROM python:3.11-slim

WORKDIR /app

# Copy task files
COPY . /app/

# Simple HTTP server to serve HTML
# The agent's generated HTML will be placed at /app/index.html
CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
"""


# Convenience function for CLI
def build_design2code_tasks(
    limit: int = 10,
    tasks_dir: Optional[Path] = None,
    force: bool = False,
) -> List[Path]:
    """
    Build Design2Code tasks from dataset.

    Args:
        limit: Number of webpages to process
        tasks_dir: Output directory
        force: Overwrite existing

    Returns:
        List of created task directories
    """
    builder = Design2CodeBuilder(tasks_dir=tasks_dir)
    return builder.build_batch(limit=limit, force=force)
