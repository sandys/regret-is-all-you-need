"""
SWE-bench Multimodal Task Loader

Loads frontend visual bug tasks from SWE-bench Multimodal dataset
and creates task configurations for the RL environment.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from datasets import load_dataset

logger = logging.getLogger(__name__)

# Selected Chart.js instance for visual RL training
DEFAULT_INSTANCE_ID = "chartjs__Chart.js-8650"


@dataclass
class SWEBenchTask:
    """Represents a single SWE-bench Multimodal task."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str
    patch: str  # Gold patch that fixes the bug
    test_patch: str
    fail_to_pass: List[str]
    pass_to_pass: List[str]

    @property
    def repo_name(self) -> str:
        """Get repo name without org (e.g., 'Chart.js' from 'chartjs/Chart.js')."""
        return self.repo.split("/")[-1]

    @property
    def org_name(self) -> str:
        """Get org name (e.g., 'chartjs' from 'chartjs/Chart.js')."""
        return self.repo.split("/")[0]

    @property
    def docker_image_tag(self) -> str:
        """Get the SWE-bench docker image tag for this instance."""
        # Convert instance_id format: chartjs__Chart.js-8650 -> chartjs__chart.js-8650
        return f"swebench/sweb.eval.x86_64.{self.instance_id.lower()}:latest"


class SWEBenchLoader:
    """Loader for SWE-bench Multimodal dataset."""

    def __init__(self, split: str = "dev"):
        self.split = split
        self._dataset = None
        self._cache: Dict[str, SWEBenchTask] = {}

    def _load_dataset(self):
        """Lazy load the dataset."""
        if self._dataset is None:
            logger.info(f"Loading SWE-bench Multimodal ({self.split})...")
            self._dataset = load_dataset(
                "SWE-bench/SWE-bench_Multimodal", split=self.split
            )
            logger.info(f"Loaded {len(self._dataset)} instances")

    def get_task(self, instance_id: str) -> SWEBenchTask:
        """Load a specific task by instance ID."""
        if instance_id in self._cache:
            return self._cache[instance_id]

        self._load_dataset()

        for item in self._dataset:
            if item["instance_id"] == instance_id:
                task = SWEBenchTask(
                    instance_id=item["instance_id"],
                    repo=item["repo"],
                    base_commit=item["base_commit"],
                    problem_statement=item["problem_statement"],
                    hints_text=item.get("hints_text", ""),
                    patch=item.get("patch", ""),
                    test_patch=item.get("test_patch", ""),
                    fail_to_pass=item.get("FAIL_TO_PASS", []),
                    pass_to_pass=item.get("PASS_TO_PASS", []),
                )
                self._cache[instance_id] = task
                return task

        raise ValueError(f"Instance {instance_id} not found in {self.split} split")

    def list_instances(self, repo_filter: Optional[str] = None) -> List[str]:
        """List all instance IDs, optionally filtered by repo."""
        self._load_dataset()
        instances = []
        for item in self._dataset:
            if repo_filter is None or repo_filter.lower() in item["repo"].lower():
                instances.append(item["instance_id"])
        return instances

    def get_chartjs_instances(self) -> List[str]:
        """Get all Chart.js instances."""
        return self.list_instances("chartjs")


def create_task_config(task: SWEBenchTask, port: int = 8080) -> Dict[str, Any]:
    """
    Create a task configuration for the FrontendEnv.

    For Chart.js tasks, we use a Node.js container that:
    1. Clones the repo at the buggy commit
    2. Installs dependencies
    3. Serves a test page with the visual bug
    """
    # Setup script that clones repo, checks out buggy commit, and starts server
    setup_script = f"""
set -e
cd /app

# Clone the repository
if [ ! -d "{task.repo_name}" ]; then
    git clone --depth 100 https://github.com/{task.repo}.git {task.repo_name}
fi

cd {task.repo_name}

# Checkout the buggy commit (before fix)
git checkout {task.base_commit}

# Install dependencies
npm install

# Build if needed
npm run build || true

# Create a test HTML file that demonstrates the bug
cat > /app/test.html << 'TESTHTML'
<!DOCTYPE html>
<html>
<head>
    <title>Chart.js Visual Bug Test</title>
    <script src="./{task.repo_name}/dist/chart.min.js"></script>
    <style>
        body {{ margin: 0; padding: 20px; background: white; }}
        #chartContainer {{ width: 800px; height: 400px; }}
    </style>
</head>
<body>
    <div id="chartContainer">
        <canvas id="myChart"></canvas>
    </div>
    <script>
        // Reproduce the bug from chartjs__Chart.js-8650
        // The rightmost data point gets cut off
        const ctx = document.getElementById('myChart').getContext('2d');
        new Chart(ctx, {{
            type: 'line',
            data: {{
                labels: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'],
                datasets: [{{
                    label: 'Sales',
                    data: [12, 19, 3, 5, 2, 15],
                    borderColor: 'rgb(75, 192, 192)',
                    pointRadius: 8,
                    pointBackgroundColor: 'rgb(75, 192, 192)',
                    tension: 0.1
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false
            }}
        }});
    </script>
</body>
</html>
TESTHTML

# Start HTTP server
cd /app
python3 -m http.server {port} &
"""

    return {
        "instance_id": task.instance_id,
        "image": "node:18-slim",  # Node.js for Chart.js
        "repo": task.repo,
        "port": port,
        "setup_script": setup_script,
        "problem_statement": task.problem_statement,
        "gold_patch": task.patch,
    }


def get_default_task() -> SWEBenchTask:
    """Get the default Chart.js task for training."""
    loader = SWEBenchLoader()
    return loader.get_task(DEFAULT_INSTANCE_ID)


def get_default_task_config() -> Dict[str, Any]:
    """Get the default task configuration."""
    task = get_default_task()
    return create_task_config(task)
