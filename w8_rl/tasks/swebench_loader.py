"""
SWE-bench dataset loaders.

Supports both:
- SWE-bench Multimodal (JavaScript frontend tasks)
- SWE-bench Verified (Python tasks with UI potential)

Loads tasks from the HuggingFace datasets library.
Supports local curation overrides from tasks/{instance_id}/metadata.json.
"""

import json
import logging
from pathlib import Path
from typing import Iterator, List, Optional

from datasets import load_dataset

from .task import Task
from .docker_builder import get_tasks_dir

logger = logging.getLogger(__name__)

# HuggingFace dataset identifiers
SWEBENCH_MULTIMODAL_DATASET = "SWE-bench/SWE-bench_Multimodal"
SWEBENCH_VERIFIED_DATASET = "princeton-nlp/SWE-bench_Verified"

# Repositories with UI/visual components (browser-testable)
UI_CAPABLE_REPOS = {
    # Web frameworks - render HTML, forms, admin UI
    "django/django",
    "pallets/flask",
    # Visualization libraries - render charts, plots
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    # Documentation generators - produce HTML output
    "sphinx-doc/sphinx",
}

# Repository-specific dev server commands for JavaScript (Multimodal)
DEV_SERVER_COMMANDS = {
    "carbon-design-system/carbon": "yarn storybook --port 3000 --ci",
    "openlayers/openlayers": "npm run serve-examples -- --port 3000",
    "bpmn-io/bpmn-js": "npm run dev -- --port 3000",
    "chartjs/Chart.js": "npm run dev -- --port 3000",
    "alibaba-fusion/next": "npm run storybook -- --port 3000 --ci",
    "grommet/grommet": "npm run storybook -- --port 3000 --ci",
    "processing/p5.js": "npm run dev -- --port 3000",
    "highlightjs/highlight.js": "npm run serve-demo -- --port 3000",
    "PrismJS/prism": "npm run serve -- --port 3000",
    "GoogleChrome/lighthouse": "npm run start -- --port 3000",
    "Automattic/wp-calypso": "npm run start -- --port 3000",
    "scratchfoundation/scratch-gui": "npm run start -- --port 3000",
    "quarto-dev/quarto-cli": "npm run dev -- --port 3000",
    "diegomura/react-pdf": "npm run storybook -- --port 3000 --ci",
    "markedjs/marked": "npm run serve -- --port 3000",
    "prettier/prettier": "npm run serve -- --port 3000",
    "eslint/eslint": "npm run serve -- --port 3000",
}

# Repository-specific install commands for JavaScript (Multimodal)
INSTALL_COMMANDS = {
    "carbon-design-system/carbon": "yarn install --frozen-lockfile || yarn install",
    "grommet/grommet": "yarn install",
    "alibaba-fusion/next": "npm install --legacy-peer-deps",
    "scratchfoundation/scratch-gui": "npm install --legacy-peer-deps",
}

# Django version to Python version mapping (from official SWE-bench harness)
# Source: https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/constants/python.py
DJANGO_VERSION_TO_PYTHON = {
    # Django 1.x and 2.x need older Python (3.5 is too old, use 3.9 for compatibility)
    "1.4": "3.9",
    "1.5": "3.9",
    "1.6": "3.9",
    "1.7": "3.9",
    "1.8": "3.9",
    "1.9": "3.9",
    "1.10": "3.9",
    "1.11": "3.9",
    "2.0": "3.9",
    "2.1": "3.9",
    "2.2": "3.9",
    # Django 3.x
    "3.0": "3.9",
    "3.1": "3.9",
    "3.2": "3.9",
    # Django 4.x
    "4.0": "3.9",
    "4.1": "3.9",
    "4.2": "3.10",
    # Django 5.x requires newer Python
    "5.0": "3.11",
    "5.1": "3.11",
    "5.2": "3.12",
}


def get_python_version_for_repo(repo: str, version: str) -> str:
    """
    Get the appropriate Python version for a repository at a specific version.

    Args:
        repo: Repository name (e.g., "django/django")
        version: Repository version from SWE-bench (e.g., "2.2", "3.0")

    Returns:
        Python version string (e.g., "3.9", "3.11")
    """
    if repo == "django/django":
        return DJANGO_VERSION_TO_PYTHON.get(version, "3.9")

    # Default mappings for other repos
    # Most Python repos work fine with 3.11
    return "3.11"


# Python repository configurations for Verified dataset
PYTHON_REPO_CONFIGS = {
    "django/django": {
        # Note: python_version is now determined dynamically from task version
        "install_cmd": "pip install -e '.[argon2]' && pip install tblib",
        "test_cmd": "python -m pytest",
        "serve_cmd": "python manage.py runserver 0.0.0.0:8000",
        "serve_port": 8000,
        "ui_type": "web_framework",
        "setup_notes": "Requires creating a test Django project to serve",
    },
    "matplotlib/matplotlib": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[dev]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": "python -m http.server 8000 --directory /tmp/matplotlib_output",
        "serve_port": 8000,
        "ui_type": "visualization",
        "setup_notes": "Renders plots to PNG/SVG, served via HTTP",
    },
    "sphinx-doc/sphinx": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[test]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": "python -m http.server 8000 --directory /tmp/sphinx_output",
        "serve_port": 8000,
        "ui_type": "documentation",
        "setup_notes": "Builds HTML docs, served via HTTP",
    },
    "mwaskom/seaborn": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[dev]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": "python -m http.server 8000 --directory /tmp/seaborn_output",
        "serve_port": 8000,
        "ui_type": "visualization",
        "setup_notes": "Renders plots to PNG/SVG, served via HTTP",
    },
    "pallets/flask": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[dev]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": "flask run --host=0.0.0.0 --port=8000",
        "serve_port": 8000,
        "ui_type": "web_framework",
        "setup_notes": "Requires creating a test Flask app to serve",
    },
    # Non-UI repos (for completeness, but filtered out by default)
    "sympy/sympy": {
        "python_version": "3.11",
        "install_cmd": "pip install -e .",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
    "scikit-learn/scikit-learn": {
        "python_version": "3.11",
        "install_cmd": "pip install -e .",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
    "pytest-dev/pytest": {
        "python_version": "3.11",
        "install_cmd": "pip install -e .",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
    "astropy/astropy": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[test]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
    "pydata/xarray": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[dev]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
    "pylint-dev/pylint": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[dev]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
    "psf/requests": {
        "python_version": "3.11",
        "install_cmd": "pip install -e '.[dev]'",
        "test_cmd": "python -m pytest",
        "serve_cmd": None,
        "serve_port": None,
        "ui_type": None,
    },
}


class SWEBenchVerifiedLoader:
    """
    Load tasks from SWE-bench Verified dataset.

    The dataset contains Python bug-fixing tasks, filtered for UI-capable repos.
    """

    def __init__(
        self,
        dataset_name: str = SWEBENCH_VERIFIED_DATASET,
        split: str = "test",
        cache_dir: Optional[str] = None,
        ui_only: bool = True,
    ):
        """
        Initialize the loader.

        Args:
            dataset_name: HuggingFace dataset identifier
            split: Dataset split to load ("test", "dev", etc.)
            cache_dir: Optional cache directory for dataset
            ui_only: If True, only load tasks from UI-capable repos
        """
        self.dataset_name = dataset_name
        self.split = split
        self.cache_dir = cache_dir
        self.ui_only = ui_only
        self._dataset = None
        self._task_index = {}

    def _load_dataset(self):
        """Lazy load the dataset."""
        if self._dataset is None:
            logger.info(f"Loading dataset {self.dataset_name} ({self.split} split)")
            self._dataset = load_dataset(
                self.dataset_name,
                split=self.split,
                cache_dir=self.cache_dir,
            )
            # Build index for fast lookup, optionally filtering for UI repos
            for i, item in enumerate(self._dataset):
                if self.ui_only and item["repo"] not in UI_CAPABLE_REPOS:
                    continue
                self._task_index[item["instance_id"]] = i

            if self.ui_only:
                logger.info(
                    f"Loaded {len(self._task_index)} UI-capable tasks "
                    f"(filtered from {len(self._dataset)} total)"
                )
            else:
                logger.info(f"Loaded {len(self._dataset)} tasks")

    @property
    def dataset(self):
        """Get the loaded dataset."""
        self._load_dataset()
        return self._dataset

    def get_task(self, instance_id: str) -> Task:
        """
        Get a task by instance ID.

        Args:
            instance_id: Task identifier (e.g., "django__django-12345")

        Returns:
            Task object with all task information

        Raises:
            KeyError: If task not found
        """
        self._load_dataset()

        if instance_id not in self._task_index:
            raise KeyError(f"Task not found: {instance_id}")

        idx = self._task_index[instance_id]
        item = self._dataset[idx]

        task = self._item_to_task(item)

        # Check for local curation overrides
        task = self._apply_local_curation(task)

        return task

    def _apply_local_curation(self, task: Task) -> Task:
        """
        Apply local curation data to a task if available.

        Loads from tasks/{instance_id}/metadata.json and merges curation fields.
        """
        tasks_dir = get_tasks_dir()
        metadata_path = tasks_dir / task.instance_id / "metadata.json"

        if not metadata_path.exists():
            return task

        try:
            with open(metadata_path) as f:
                local_data = json.load(f)

            # Apply curation fields if present
            if local_data.get("golden_reasoning_trace"):
                task.golden_reasoning_trace = local_data["golden_reasoning_trace"]
            if local_data.get("curated"):
                task.curated = local_data["curated"]
            if local_data.get("curator"):
                task.curator = local_data["curator"]
            if local_data.get("curated_at"):
                task.curated_at = local_data["curated_at"]
            if local_data.get("curator_notes"):
                task.curator_notes = local_data["curator_notes"]
            if local_data.get("bug_type"):
                task.bug_type = local_data["bug_type"]
            if local_data.get("fix_complexity"):
                task.fix_complexity = local_data["fix_complexity"]

            # Also allow overriding problem_statement if curated
            if local_data.get("curated") and local_data.get("problem_statement"):
                task.problem_statement = local_data["problem_statement"]

            # Allow overriding fail_to_pass tests (critical for correct verification)
            if local_data.get("fail_to_pass"):
                task.fail_to_pass = local_data["fail_to_pass"]
                logger.info(f"Using curated fail_to_pass tests for {task.instance_id}")

            # Allow overriding pass_to_pass tests
            if local_data.get("pass_to_pass"):
                task.pass_to_pass = local_data["pass_to_pass"]

            logger.debug(f"Applied local curation for {task.instance_id}")

        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load local curation for {task.instance_id}: {e}")

        return task

    def _item_to_task(self, item: dict) -> Task:
        """Convert a dataset item to a Task object."""
        repo = item["repo"]
        config = PYTHON_REPO_CONFIGS.get(repo, {})

        # Get Python version dynamically from task's version field
        task_version = item.get("version", "")
        python_version = get_python_version_for_repo(repo, task_version)

        return Task(
            instance_id=item["instance_id"],
            repo=repo,
            base_commit=item["base_commit"],
            patch=item["patch"],
            problem_statement=item.get("problem_statement", ""),
            test_patch=item.get("test_patch"),
            test_cmd=config.get("test_cmd", "python -m pytest"),
            install_cmd=config.get("install_cmd", "pip install -e ."),
            build_cmd=None,  # Python doesn't need build
            serve_cmd=config.get("serve_cmd"),
            serve_port=config.get("serve_port"),
            python_version=python_version,
            # Verified-specific fields
            difficulty=item.get("difficulty"),
            environment_setup_commit=item.get("environment_setup_commit"),
            fail_to_pass=item.get("FAIL_TO_PASS"),
            pass_to_pass=item.get("PASS_TO_PASS"),
            ui_type=config.get("ui_type"),
            version=task_version,  # Include the version field
        )

    def list_tasks(self) -> List[str]:
        """
        List all available task instance IDs.

        Returns:
            List of instance IDs
        """
        self._load_dataset()
        return list(self._task_index.keys())

    def list_repos(self) -> List[str]:
        """
        List all unique repositories in the dataset.

        Returns:
            List of repository names
        """
        self._load_dataset()
        repos = set()
        for instance_id in self._task_index:
            idx = self._task_index[instance_id]
            repos.add(self._dataset[idx]["repo"])
        return sorted(repos)

    def get_tasks_by_repo(self, repo: str) -> List[Task]:
        """
        Get all tasks for a specific repository.

        Args:
            repo: Repository name (e.g., "django/django")

        Returns:
            List of Task objects
        """
        self._load_dataset()
        tasks = []
        for instance_id, idx in self._task_index.items():
            item = self._dataset[idx]
            if item["repo"] == repo:
                tasks.append(self._item_to_task(item))
        return tasks

    def iter_tasks(self, curated_only: bool = False) -> Iterator[Task]:
        """
        Iterate over all tasks.

        Args:
            curated_only: If True, only yield tasks that have been curated

        Yields:
            Task objects (with local curation applied)
        """
        self._load_dataset()
        for instance_id in self._task_index:
            idx = self._task_index[instance_id]
            item = self._dataset[idx]
            task = self._item_to_task(item)
            task = self._apply_local_curation(task)

            if curated_only and not task.curated:
                continue

            yield task

    def get_stats(self) -> dict:
        """Get statistics about the loaded dataset."""
        self._load_dataset()
        repos = {}
        for instance_id in self._task_index:
            idx = self._task_index[instance_id]
            repo = self._dataset[idx]["repo"]
            repos[repo] = repos.get(repo, 0) + 1

        return {
            "total_tasks": len(self._task_index),
            "repos": repos,
            "ui_only": self.ui_only,
        }

    def __len__(self) -> int:
        """Get total number of tasks."""
        self._load_dataset()
        return len(self._task_index)

    def __getitem__(self, instance_id: str) -> Task:
        """Get task by instance ID."""
        return self.get_task(instance_id)


class SWEBenchMultimodalLoader:
    """
    Load tasks from SWE-bench Multimodal dataset.

    The dataset contains frontend bug-fixing tasks with visual artifacts.
    """

    def __init__(
        self,
        dataset_name: str = SWEBENCH_MULTIMODAL_DATASET,
        split: str = "test",
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the loader.

        Args:
            dataset_name: HuggingFace dataset identifier
            split: Dataset split to load ("test", "dev", etc.)
            cache_dir: Optional cache directory for dataset
        """
        self.dataset_name = dataset_name
        self.split = split
        self.cache_dir = cache_dir
        self._dataset = None
        self._task_index = {}

    def _load_dataset(self):
        """Lazy load the dataset."""
        if self._dataset is None:
            logger.info(f"Loading dataset {self.dataset_name} ({self.split} split)")
            self._dataset = load_dataset(
                self.dataset_name,
                split=self.split,
                cache_dir=self.cache_dir,
            )
            # Build index for fast lookup
            for i, item in enumerate(self._dataset):
                self._task_index[item["instance_id"]] = i
            logger.info(f"Loaded {len(self._dataset)} tasks")

    @property
    def dataset(self):
        """Get the loaded dataset."""
        self._load_dataset()
        return self._dataset

    def get_task(self, instance_id: str) -> Task:
        """
        Get a task by instance ID.

        Loads base task from SWE-bench and merges any local curation data
        from tasks/{instance_id}/metadata.json.

        Args:
            instance_id: Task identifier (e.g., "chartjs__Chart.js-8650")

        Returns:
            Task object with all task information (including curation if present)

        Raises:
            KeyError: If task not found
        """
        self._load_dataset()

        if instance_id not in self._task_index:
            raise KeyError(f"Task not found: {instance_id}")

        idx = self._task_index[instance_id]
        item = self._dataset[idx]

        task = self._item_to_task(item)

        # Check for local curation overrides
        task = self._apply_local_curation(task)

        return task

    def _apply_local_curation(self, task: Task) -> Task:
        """
        Apply local curation data to a task if available.

        Loads from tasks/{instance_id}/metadata.json and merges curation fields.
        """
        tasks_dir = get_tasks_dir()
        metadata_path = tasks_dir / task.instance_id / "metadata.json"

        if not metadata_path.exists():
            return task

        try:
            with open(metadata_path) as f:
                local_data = json.load(f)

            # Apply curation fields if present
            if local_data.get("golden_reasoning_trace"):
                task.golden_reasoning_trace = local_data["golden_reasoning_trace"]
            if local_data.get("curated"):
                task.curated = local_data["curated"]
            if local_data.get("curator"):
                task.curator = local_data["curator"]
            if local_data.get("curated_at"):
                task.curated_at = local_data["curated_at"]
            if local_data.get("curator_notes"):
                task.curator_notes = local_data["curator_notes"]
            if local_data.get("bug_type"):
                task.bug_type = local_data["bug_type"]
            if local_data.get("fix_complexity"):
                task.fix_complexity = local_data["fix_complexity"]

            # Also allow overriding problem_statement if curated
            if local_data.get("curated") and local_data.get("problem_statement"):
                task.problem_statement = local_data["problem_statement"]

            # Allow overriding fail_to_pass tests (critical for correct verification)
            if local_data.get("fail_to_pass"):
                task.fail_to_pass = local_data["fail_to_pass"]
                logger.info(f"Using curated fail_to_pass tests for {task.instance_id}")

            # Allow overriding pass_to_pass tests
            if local_data.get("pass_to_pass"):
                task.pass_to_pass = local_data["pass_to_pass"]

            logger.debug(f"Applied local curation for {task.instance_id}")

        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load local curation for {task.instance_id}: {e}")

        return task

    def _item_to_task(self, item: dict) -> Task:
        """Convert a dataset item to a Task object."""
        return Task(
            instance_id=item["instance_id"],
            repo=item["repo"],
            base_commit=item["base_commit"],
            patch=item["patch"],
            problem_statement=item.get("problem_statement", ""),
            test_patch=item.get("test_patch"),
            # These may need to be customized per-repo
            test_cmd=self._infer_test_cmd(item),
            install_cmd=self._infer_install_cmd(item),
            build_cmd=self._infer_build_cmd(item),
            serve_cmd=self._infer_serve_cmd(item),
            serve_port=self._infer_serve_port(item),
            node_version=self._infer_node_version(item),
        )

    def _infer_test_cmd(self, item: dict) -> str:
        """Infer test command based on repository."""
        repo = item.get("repo", "")
        # Customize based on known repos
        if "Chart.js" in repo:
            return "npm test"
        return item.get("test_cmd", "npm test")

    def _infer_install_cmd(self, item: dict) -> str:
        """Infer install command based on repository."""
        repo = item.get("repo", "")
        return INSTALL_COMMANDS.get(repo, "npm install")

    def _infer_build_cmd(self, item: dict) -> str:
        """Infer build command."""
        return "npm run build"

    def _infer_serve_cmd(self, item: dict) -> str:
        """Infer serve command for visual testing from spec."""
        repo = item.get("repo", "")
        return DEV_SERVER_COMMANDS.get(repo, "npm run dev -- --port 3000")

    def _infer_serve_port(self, item: dict) -> int:
        """Infer dev server port."""
        return 3000

    def _infer_node_version(self, item: dict) -> str:
        """Infer required Node.js version."""
        return "18"

    def list_tasks(self) -> List[str]:
        """
        List all available task instance IDs.

        Returns:
            List of instance IDs
        """
        self._load_dataset()
        return list(self._task_index.keys())

    def list_repos(self) -> List[str]:
        """
        List all unique repositories in the dataset.

        Returns:
            List of repository names
        """
        self._load_dataset()
        repos = set()
        for item in self._dataset:
            repos.add(item["repo"])
        return sorted(repos)

    def get_tasks_by_repo(self, repo: str) -> List[Task]:
        """
        Get all tasks for a specific repository.

        Args:
            repo: Repository name (e.g., "chartjs/Chart.js")

        Returns:
            List of Task objects
        """
        self._load_dataset()
        tasks = []
        for item in self._dataset:
            if item["repo"] == repo:
                tasks.append(self._item_to_task(item))
        return tasks

    def iter_tasks(self, curated_only: bool = False) -> Iterator[Task]:
        """
        Iterate over all tasks.

        Args:
            curated_only: If True, only yield tasks that have been curated

        Yields:
            Task objects (with local curation applied)
        """
        self._load_dataset()
        for item in self._dataset:
            task = self._item_to_task(item)
            task = self._apply_local_curation(task)

            if curated_only and not task.curated:
                continue

            yield task

    def __len__(self) -> int:
        """Get total number of tasks."""
        self._load_dataset()
        return len(self._dataset)

    def __getitem__(self, instance_id: str) -> Task:
        """Get task by instance ID."""
        return self.get_task(instance_id)


def main():
    """CLI for exploring the datasets."""
    import argparse

    parser = argparse.ArgumentParser(description="Explore SWE-bench datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["multimodal", "verified"],
        default="verified",
        help="Which dataset to use",
    )
    parser.add_argument("--list-repos", action="store_true", help="List all repositories")
    parser.add_argument("--list-tasks", action="store_true", help="List all task IDs")
    parser.add_argument("--task", type=str, help="Show details for a specific task")
    parser.add_argument("--repo", type=str, help="List tasks for a specific repo")
    parser.add_argument(
        "--all-repos",
        action="store_true",
        help="Include non-UI repos (Verified only)",
    )
    parser.add_argument("--stats", action="store_true", help="Show dataset statistics")

    args = parser.parse_args()

    if args.dataset == "verified":
        loader = SWEBenchVerifiedLoader(ui_only=not args.all_repos)
    else:
        loader = SWEBenchMultimodalLoader()

    if args.stats:
        if hasattr(loader, "get_stats"):
            stats = loader.get_stats()
            print(f"Dataset: {loader.dataset_name}")
            print(f"Total tasks: {stats['total_tasks']}")
            print(f"UI-only filter: {stats.get('ui_only', 'N/A')}")
            print("\nTasks per repository:")
            for repo, count in sorted(stats["repos"].items(), key=lambda x: -x[1]):
                ui_marker = "✓" if repo in UI_CAPABLE_REPOS else " "
                print(f"  [{ui_marker}] {repo}: {count}")
        else:
            print(f"Dataset: {loader.dataset_name}")
            print(f"Total tasks: {len(loader)}")

    elif args.list_repos:
        print(f"Repositories in {loader.dataset_name}:")
        for repo in loader.list_repos():
            tasks = loader.get_tasks_by_repo(repo)
            ui_marker = "✓" if repo in UI_CAPABLE_REPOS else " "
            print(f"  [{ui_marker}] {repo}: {len(tasks)} tasks")

    elif args.list_tasks:
        print("Task IDs:")
        for task_id in loader.list_tasks():
            print(f"  {task_id}")

    elif args.task:
        task = loader.get_task(args.task)
        print(f"Task: {task.instance_id}")
        print(f"  Repo: {task.repo}")
        print(f"  Base commit: {task.base_commit}")
        if hasattr(task, "difficulty") and task.difficulty:
            print(f"  Difficulty: {task.difficulty}")
        if hasattr(task, "ui_type") and task.ui_type:
            print(f"  UI Type: {task.ui_type}")
        print(f"  Problem: {task.problem_statement[:200]}...")

    elif args.repo:
        tasks = loader.get_tasks_by_repo(args.repo)
        print(f"Tasks for {args.repo}:")
        for task in tasks:
            print(f"  {task.instance_id}")

    else:
        print(f"Dataset: {loader.dataset_name}")
        print(f"Total tasks: {len(loader)}")
        print(f"Repositories: {len(loader.list_repos())}")


if __name__ == "__main__":
    main()
