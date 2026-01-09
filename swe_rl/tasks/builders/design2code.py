"""
Design2Code Task Builder.

Builds task directories from the Design2Code dataset (SALT-NLP/Design2Code).
Design2Code evaluates vision-language models on webpage screenshot-to-code generation.

Each task:
- Contains a reference screenshot (the target)
- Contains reference HTML (ground truth for structural metrics)
- Agent generates HTML that should match the screenshot
- Rewards computed by rendering HTML in WootzApp and comparing to reference

NOTE: The HuggingFace dataset via load_dataset() only returns images.
The HTML files must be downloaded separately via hf_hub_download().
"""

import json
import logging
import re
import shutil
from pathlib import Path
from typing import List, Optional

from .base import TaskBuilder

logger = logging.getLogger(__name__)

# HuggingFace repo info
HF_REPO_ID = "SALT-NLP/Design2Code"


class Design2CodeBuilder(TaskBuilder):
    """
    Build tasks from Design2Code dataset.

    Creates task directories where:
    - reference.png: Original webpage screenshot (ground truth)
    - reference.html: Original HTML (ground truth for structural metrics)
    - metadata.json: Task spec with problem statement
    - Dockerfile: Simple server for rendering generated HTML

    The agent task is to generate HTML that, when rendered,
    matches the reference screenshot as closely as possible.

    NOTE: The HuggingFace dataset via load_dataset() only returns images.
    We must download HTML files separately via hf_hub_download() using
    the webpage ID mapping built from sorted PNG filenames.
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
        self._webpage_ids = None  # Index → webpage ID mapping

    @property
    def source_name(self) -> str:
        return "Design2Code (SALT-NLP)"

    def _load_webpage_id_mapping(self) -> List[str]:
        """
        Build index → webpage_id mapping from sorted PNG filenames.

        The HuggingFace imagefolder format loads images in sorted filename order.
        So dataset index 0 corresponds to the first sorted PNG filename, etc.

        Returns:
            List of webpage IDs in dataset order
        """
        if self._webpage_ids is not None:
            return self._webpage_ids

        try:
            from huggingface_hub import list_repo_files

            logger.info("Building webpage ID mapping from HuggingFace repo...")
            files = list_repo_files(HF_REPO_ID, repo_type="dataset")
            png_files = sorted([f for f in files if f.endswith(".png")])
            self._webpage_ids = [re.sub(r"\.png$", "", f) for f in png_files]
            logger.info(f"Found {len(self._webpage_ids)} webpage IDs")
            return self._webpage_ids

        except ImportError:
            raise RuntimeError(
                "huggingface_hub required. Install with: pip install huggingface-hub"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to build webpage ID mapping: {e}")

    def _download_html(self, webpage_id: str) -> str:
        """
        Download HTML file for a webpage from HuggingFace.

        Args:
            webpage_id: The webpage ID (e.g., "10018")

        Returns:
            HTML content as string
        """
        try:
            from huggingface_hub import hf_hub_download

            html_filename = f"{webpage_id}.html"
            logger.debug(f"Downloading {html_filename} from {HF_REPO_ID}")

            local_path = hf_hub_download(
                HF_REPO_ID,
                filename=html_filename,
                repo_type="dataset",
            )

            with open(local_path, "r", encoding="utf-8") as f:
                return f.read()

        except Exception as e:
            logger.warning(f"Failed to download HTML for {webpage_id}: {e}")
            return ""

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

            self._dataset = load_dataset(HF_REPO_ID, split=split_spec)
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
                - html: Original HTML (downloaded if not provided)
                - webpage_id: Original webpage ID from dataset (e.g., "10018")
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
            webpage_id = kwargs.get("webpage_id", "")
            category = kwargs.get("category", "unknown")

            idx = int(instance_id.split("_")[1])

            if image is None:
                # Try to load from dataset by index
                ds = self._load_dataset()
                if idx >= len(ds):
                    raise ValueError(f"Index {idx} out of range for dataset")
                item = ds[idx]
                image = item.get("image")
                category = item.get("category", "unknown")

            # Get webpage_id if not provided (needed for HTML download)
            if not webpage_id:
                webpage_ids = self._load_webpage_id_mapping()
                if idx < len(webpage_ids):
                    webpage_id = webpage_ids[idx]

            # Download HTML if not provided and we have a webpage_id
            if not html and webpage_id:
                logger.info(f"Downloading HTML for webpage {webpage_id}...")
                html = self._download_html(webpage_id)

            # Save reference screenshot
            reference_image_path = task_dir / "reference.png"
            if hasattr(image, "save"):
                image.save(reference_image_path)
            else:
                raise ValueError("image must be a PIL Image with save() method")

            # Save reference HTML to file (for official D2C evaluation)
            reference_html_path = task_dir / "reference.html"
            if html:
                reference_html_path.write_text(html, encoding="utf-8")
                logger.info(f"Saved reference HTML ({len(html)} chars) to {reference_html_path}")
            else:
                logger.warning(f"No reference HTML available for {instance_id}")

            # Create problem statement
            problem_statement = self._create_problem_statement(instance_id)

            # Create Dockerfile
            dockerfile_content = self._create_dockerfile()
            self._write_dockerfile(task_dir, dockerfile_content)

            # Create metadata
            # Store path to reference.html file (not content) for evaluation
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
                "reference_image_path": str(reference_image_path),
                "reference_html_path": str(reference_html_path) if html else "",
                "webpage_id": webpage_id,
                "category": category,
                "task_type": "design2code",
            }
            self._write_metadata(task_dir, metadata)

            logger.info(f"Built Design2Code task: {instance_id} (webpage_id={webpage_id})")
            return task_dir

        except Exception as e:
            # Clean up on failure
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
        webpage_ids = self._load_webpage_id_mapping()

        paths = []
        for i, item in enumerate(ds):
            instance_id = f"design2code_{i:04d}"
            webpage_id = webpage_ids[i] if i < len(webpage_ids) else ""

            try:
                path = self.build(
                    instance_id=instance_id,
                    force=force,
                    image=item.get("image"),
                    webpage_id=webpage_id,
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
