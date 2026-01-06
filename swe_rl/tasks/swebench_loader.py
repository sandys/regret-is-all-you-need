"""
SWE-bench Multimodal dataset loader.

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

# HuggingFace dataset identifier (canonical source)
SWEBENCH_MULTIMODAL_DATASET = "SWE-bench/SWE-bench_Multimodal"

# Repository-specific dev server commands (from spec)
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

# Repository-specific install commands
INSTALL_COMMANDS = {
    "carbon-design-system/carbon": "yarn install --frozen-lockfile || yarn install",
    "grommet/grommet": "yarn install",
    "alibaba-fusion/next": "npm install --legacy-peer-deps",
    "scratchfoundation/scratch-gui": "npm install --legacy-peer-deps",
}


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
    """CLI for exploring the dataset."""
    import argparse

    parser = argparse.ArgumentParser(description="Explore SWE-bench Multimodal dataset")
    parser.add_argument("--list-repos", action="store_true", help="List all repositories")
    parser.add_argument("--list-tasks", action="store_true", help="List all task IDs")
    parser.add_argument("--task", type=str, help="Show details for a specific task")
    parser.add_argument("--repo", type=str, help="List tasks for a specific repo")

    args = parser.parse_args()

    loader = SWEBenchMultimodalLoader()

    if args.list_repos:
        print("Repositories in SWE-bench Multimodal:")
        for repo in loader.list_repos():
            tasks = loader.get_tasks_by_repo(repo)
            print(f"  {repo}: {len(tasks)} tasks")

    elif args.list_tasks:
        print("Task IDs:")
        for task_id in loader.list_tasks():
            print(f"  {task_id}")

    elif args.task:
        task = loader.get_task(args.task)
        print(f"Task: {task.instance_id}")
        print(f"  Repo: {task.repo}")
        print(f"  Base commit: {task.base_commit}")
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
