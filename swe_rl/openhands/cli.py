"""
Command-line interface for OpenHands SWE-bench evaluation.

Usage:
    # Evaluate 10 instances with best-of-5
    python -m swe_rl.openhands.cli evaluate --limit 10 --best-of-k 5

    # Evaluate single task
    python -m swe_rl.openhands.cli evaluate --task django__django-10097

    # With custom model
    python -m swe_rl.openhands.cli evaluate --model gpt-4o --limit 5
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import click

from .agent import OpenHandsAgent
from .evaluator import OpenHandsEvaluator, BestOfKConfig, EvaluationSummary
from .reward_collector import RewardCollector
from .logging_config import setup_detailed_logging

logger = logging.getLogger(__name__)


def get_available_local_tasks() -> List[str]:
    """Get list of task IDs that have local Dockerfiles in tasks/ directory."""
    from swe_rl.tasks.docker_builder import get_tasks_dir

    tasks_dir = get_tasks_dir()
    if not tasks_dir.exists():
        return []

    available = []
    for task_dir in tasks_dir.iterdir():
        if task_dir.is_dir() and (task_dir / "Dockerfile").exists():
            available.append(task_dir.name)

    return sorted(available)


def filter_to_local_tasks(
    instances: List[Dict[str, Any]],
    available_tasks: List[str],
) -> List[Dict[str, Any]]:
    """Filter instances to only those with local Dockerfiles."""
    available_set = set(available_tasks)
    filtered = []
    skipped = []

    for instance in instances:
        instance_id = instance.get("instance_id", "")
        if instance_id in available_set:
            filtered.append(instance)
        else:
            skipped.append(instance_id)

    if skipped:
        logger.warning(
            f"Skipping {len(skipped)} instances without local Dockerfiles: "
            f"{skipped[:5]}{'...' if len(skipped) > 5 else ''}"
        )

    return filtered


def load_swebench_dataset(
    dataset: str = "princeton-nlp/SWE-bench_Verified",
    split: str = "test",
    limit: Optional[int] = None,
    task: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load SWE-bench dataset.

    Args:
        dataset: HuggingFace dataset name
        split: Dataset split (default: test)
        limit: Maximum number of instances
        task: Specific task ID to load

    Returns:
        List of instance dictionaries
    """
    # If specific task requested
    if task:
        logger.info(f"Loading single task: {task}")
        return [{
            "instance_id": task,
            "problem_statement": f"Fix the issue in {task}",
            "patch": "",
            "FAIL_TO_PASS": "[]",
            "PASS_TO_PASS": "[]",
            "repo": task.split("__")[0].replace("-", "/"),
        }]

    try:
        # Try to load from HuggingFace
        from datasets import load_dataset

        logger.info(f"Loading dataset: {dataset} (split={split})")
        ds = load_dataset(dataset, split=split)

        instances = []
        for i, row in enumerate(ds):
            if limit and i >= limit:
                break
            instances.append(dict(row))

        logger.info(f"Loaded {len(instances)} instances")
        return instances

    except ImportError:
        logger.warning("datasets library not available, using mock data")
        return [
            {
                "instance_id": f"mock_instance_{i}",
                "problem_statement": f"Mock problem {i}",
                "patch": "",
                "FAIL_TO_PASS": "[]",
                "PASS_TO_PASS": "[]",
                "repo": "mock/repo",
            }
            for i in range(limit or 5)
        ]


@click.group()
def cli():
    """OpenHands SWE-bench evaluation with multi-signal rewards."""
    pass


@cli.command()
@click.option(
    "--dataset", "-d",
    default="princeton-nlp/SWE-bench_Verified",
    help="HuggingFace dataset name",
)
@click.option(
    "--split", "-s",
    default="test",
    help="Dataset split",
)
@click.option(
    "--limit", "-n",
    type=int,
    default=10,
    help="Maximum number of instances to evaluate",
)
@click.option(
    "--task", "-t",
    type=str,
    default=None,
    help="Specific task ID to evaluate",
)
@click.option(
    "--best-of-k", "-k",
    type=int,
    default=5,
    help="Number of attempts per instance (default: 5)",
)
@click.option(
    "--model", "-m",
    default="claude-sonnet-4-20250514",
    help="LLM model to use",
)
@click.option(
    "--max-iterations",
    type=int,
    default=100,
    help="Maximum agent iterations per attempt",
)
@click.option(
    "--timeout",
    type=int,
    default=1800,
    help="Timeout per attempt in seconds (default: 30 min)",
)
@click.option(
    "--output", "-o",
    default="output",
    help="Output directory",
)
@click.option(
    "--cdp-url",
    default=None,
    help="CDP URL for Android emulator (default: from env)",
)
@click.option(
    "--android-container",
    default=None,
    help="Android container name (default: from env)",
)
@click.option(
    "--docker-network",
    default=None,
    help="Docker network for containers (default: from DOCKER_NETWORK env)",
)
@click.option(
    "--local-only", "-l",
    is_flag=True,
    default=True,
    help="Only evaluate tasks with local Dockerfiles (default: True)",
)
def evaluate(
    dataset: str,
    split: str,
    limit: int,
    task: Optional[str],
    best_of_k: int,
    model: str,
    max_iterations: int,
    timeout: int,
    output: str,
    cdp_url: Optional[str],
    android_container: Optional[str],
    docker_network: str,
    local_only: bool,
):
    """
    Run OpenHands evaluation on SWE-bench with multi-signal rewards.

    This command:
    1. Loads SWE-bench instances
    2. Runs OpenHands agent to produce patches (best-of-K)
    3. Collects all 5 reward signals per attempt
    4. Reports pass@K metrics and reward generation health

    Examples:
        # Evaluate 10 instances with best-of-5
        python -m swe_rl.openhands.cli evaluate --limit 10 --best-of-k 5

        # Evaluate specific task
        python -m swe_rl.openhands.cli evaluate --task django__django-10097 -k 3

        # With custom model
        python -m swe_rl.openhands.cli evaluate --model gpt-4o --limit 5
    """
    # Setup logging
    log_dir = setup_detailed_logging(output)

    logger.info("OpenHands SWE-bench Evaluation")
    logger.info(f"Dataset: {dataset}")
    logger.info(f"Limit: {limit}")
    logger.info(f"Best-of-K: {best_of_k}")
    logger.info(f"Model: {model}")
    logger.info(f"Output: {output}")

    # Get settings from environment if not provided
    cdp_url = cdp_url or os.environ.get("CDP_URL", "http://android-world:9224")
    android_container = android_container or os.environ.get("ANDROID_CONTAINER", "android-world")
    docker_network = docker_network or os.environ.get("DOCKER_NETWORK", "openhands-swe-rl")

    logger.info(f"CDP URL: {cdp_url}")
    logger.info(f"Android Container: {android_container}")
    logger.info(f"Docker Network: {docker_network}")

    # Get available local tasks
    available_tasks = get_available_local_tasks()
    logger.info(f"Available local task directories: {len(available_tasks)}")
    if available_tasks:
        logger.info(f"Local tasks: {available_tasks}")

    # Helper to load metadata from local task directory
    def load_local_metadata(task_id: str) -> Optional[Dict[str, Any]]:
        from swe_rl.tasks.docker_builder import get_tasks_dir
        task_dir = get_tasks_dir() / task_id
        metadata_path = task_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                return json.load(f)
        return None

    # If specific task requested, try local metadata first
    if task:
        metadata = load_local_metadata(task)
        if metadata:
            logger.info(f"Loaded task {task} from local metadata")
            instances = [metadata]
        else:
            # Fall back to HuggingFace
            logger.info(f"No local metadata for {task}, using HuggingFace")
            instances = load_swebench_dataset(
                dataset=dataset,
                split=split,
                limit=1,
                task=task,
            )
    elif local_only:
        # Load from local tasks
        if not available_tasks:
            logger.error("No local task directories found. Run './run build N' first.")
            sys.exit(1)

        logger.info(f"Local-only mode: using {len(available_tasks)} local task directories")
        instances = []
        for task_id in available_tasks[:limit] if limit else available_tasks:
            metadata = load_local_metadata(task_id)
            if metadata:
                instances.append(metadata)
            else:
                # Minimal instance for tasks without metadata
                instances.append({
                    "instance_id": task_id,
                    "problem_statement": f"Fix the issue in {task_id}",
                    "patch": "",
                    "FAIL_TO_PASS": "[]",
                    "PASS_TO_PASS": "[]",
                    "repo": task_id.split("__")[0].replace("-", "/"),
                })
    else:
        # Load from HuggingFace dataset
        instances = load_swebench_dataset(
            dataset=dataset,
            split=split,
            limit=limit,
            task=None,
        )

        # Filter to local tasks if needed
        if instances:
            instances = filter_to_local_tasks(instances, available_tasks)

    if not instances:
        logger.error("No instances to evaluate. Either no local tasks found or all filtered out.")
        sys.exit(1)

    logger.info(f"Evaluating {len(instances)} instances")

    # Create agent
    agent = OpenHandsAgent(
        model=model,
        max_iterations=max_iterations,
        timeout_seconds=timeout,
        docker_network=docker_network,
    )

    # Create reward collector
    reward_collector = RewardCollector(
        cdp_url=cdp_url,
        docker_network=docker_network,
        android_container_name=android_container,
    )

    # Create evaluator
    config = BestOfKConfig(k=best_of_k)
    evaluator = OpenHandsEvaluator(
        agent=agent,
        reward_collector=reward_collector,
        best_of_k_config=config,
        output_dir=output,
    )

    try:
        # Run evaluation
        summary = asyncio.run(evaluator.evaluate_dataset(instances))

        # Print final summary
        print("\n" + summary.print_report())

        # Check for failures
        if summary.failed_attempts > 0:
            logger.warning(
                f"WARNING: {summary.failed_attempts} attempts had reward generation failures"
            )

        # Exit code based on reward health
        # If any reward type has <90% success, exit with error
        total = summary.total_attempts
        if total > 0:
            visual_rate = summary.visual_generated / total
            semantic_rate = summary.semantic_generated / total
            chromiumrl_rate = summary.chromiumrl_generated / total
            patch_rate = summary.patch_generated / total
            test_rate = summary.test_generated / total

            min_rate = min(visual_rate, semantic_rate, chromiumrl_rate, patch_rate, test_rate)

            if min_rate < 0.9:
                logger.error(
                    f"CRITICAL: Reward generation rate below 90% ({min_rate:.1%}). "
                    f"Check logs in {log_dir}"
                )
                sys.exit(1)

        logger.info(f"Evaluation complete. Results saved to {output}")
        sys.exit(0)

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)

    finally:
        evaluator.close()


@cli.command()
@click.argument("instance_id")
@click.option("--best-of-k", "-k", type=int, default=1, help="Number of attempts")
@click.option("--model", "-m", default="claude-sonnet-4-20250514", help="LLM model")
@click.option("--output", "-o", default="output", help="Output directory")
def run_single(
    instance_id: str,
    best_of_k: int,
    model: str,
    output: str,
):
    """
    Run evaluation on a single instance.

    Example:
        python -m swe_rl.openhands.cli run-single django__django-10097 -k 3
    """
    # Delegate to evaluate with task option
    from click.testing import CliRunner
    runner = CliRunner()
    result = runner.invoke(
        evaluate,
        [
            "--task", instance_id,
            "--best-of-k", str(best_of_k),
            "--model", model,
            "--output", output,
        ],
    )
    print(result.output)
    sys.exit(result.exit_code)


@cli.command()
def validate_setup():
    """
    Validate the evaluation setup.

    Checks:
    - Docker is available
    - Android emulator is running
    - CDP endpoint is accessible
    - ChromiumRL is available
    - OpenHands is installed
    """
    import docker

    print("=" * 60)
    print("SETUP VALIDATION")
    print("=" * 60)

    errors = []

    # Check Docker
    print("\n[1/5] Checking Docker...")
    try:
        client = docker.from_env()
        info = client.info()
        print(f"  OK: Docker running (containers: {info.get('Containers', 'N/A')})")
    except Exception as e:
        print(f"  FAIL: Docker not available ({e})")
        errors.append("Docker")

    # Check Android emulator
    print("\n[2/5] Checking Android emulator...")
    android_container = os.environ.get("ANDROID_CONTAINER", "android-world")
    try:
        container = client.containers.get(android_container)
        print(f"  OK: {android_container} is {container.status}")
    except Exception as e:
        print(f"  FAIL: Android container not found ({e})")
        errors.append("Android emulator")

    # Check CDP
    print("\n[3/5] Checking CDP endpoint...")
    cdp_url = os.environ.get("CDP_URL", "http://localhost:9224")
    try:
        import urllib.request
        # Chrome rejects non-localhost Host headers for security
        req = urllib.request.Request(
            f"{cdp_url}/json/version",
            headers={"Host": "localhost"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            print(f"  OK: CDP available (browser: {data.get('Browser', 'N/A')})")
    except Exception as e:
        print(f"  FAIL: CDP not accessible ({e})")
        errors.append("CDP")

    # Check ChromiumRL
    print("\n[4/5] Checking ChromiumRL...")
    try:
        # This would require actual CDP connection
        print("  SKIP: ChromiumRL check requires running evaluation")
    except Exception as e:
        print(f"  WARN: ChromiumRL check skipped ({e})")

    # Check OpenHands
    print("\n[5/5] Checking OpenHands...")
    try:
        import openhands
        print(f"  OK: OpenHands installed (version: {getattr(openhands, '__version__', 'N/A')})")
    except ImportError:
        print("  WARN: OpenHands not installed (will use fallback)")

    # Summary
    print("\n" + "=" * 60)
    if errors:
        print(f"VALIDATION FAILED: {len(errors)} issues")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("VALIDATION PASSED: Ready for evaluation")
        sys.exit(0)


def main():
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
