"""
Command-line interface for W8-RL with Build/Execute separation.

Build Phase (create task directories):
    # Build from SWE-bench
    python -m w8_rl.openhands.cli build swebench --limit 10
    python -m w8_rl.openhands.cli build swebench --task django__django-10097

    # Build from GitHub
    python -m w8_rl.openhands.cli build github --repo owner/name --ref main

    # Build from custom Dockerfile
    python -m w8_rl.openhands.cli build custom --dockerfile ./Dockerfile

    # Build from Design2Code dataset (screenshot-to-code)
    python -m w8_rl.openhands.cli build design2code --limit 10

Execute Phase (run tasks source-agnostic):
    # List available tasks
    python -m w8_rl.openhands.cli execute --list

    # Run specific task
    python -m w8_rl.openhands.cli execute --task django__django-10097

    # Run Design2Code task
    python -m w8_rl.openhands.cli execute --task design2code_0001

    # Run all available tasks
    python -m w8_rl.openhands.cli execute --all --limit 10

Legacy Commands:
    # Evaluate (legacy, combines build+execute)
    python -m w8_rl.openhands.cli evaluate --limit 10 --best-of-k 5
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
    from w8_rl.tasks.docker_builder import get_tasks_dir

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
        return [
            {
                "instance_id": task,
                "problem_statement": f"Fix the issue in {task}",
                "patch": "",
                "FAIL_TO_PASS": "[]",
                "PASS_TO_PASS": "[]",
                "repo": task.split("__")[0].replace("-", "/"),
            }
        ]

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
    "--dataset",
    "-d",
    default="princeton-nlp/SWE-bench_Verified",
    help="HuggingFace dataset name",
)
@click.option(
    "--split",
    "-s",
    default="test",
    help="Dataset split",
)
@click.option(
    "--limit",
    "-n",
    type=int,
    default=10,
    help="Maximum number of instances to evaluate",
)
@click.option(
    "--task",
    "-t",
    type=str,
    default=None,
    help="Specific task ID to evaluate",
)
@click.option(
    "--best-of-k",
    "-k",
    type=int,
    default=5,
    help="Number of attempts per instance (default: 5)",
)
@click.option(
    "--model",
    "-m",
    default="gemini-2.0-flash",
    help="Gemini model (gemini-2.0-flash or gemini-2.5-pro)",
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
    "--output",
    "-o",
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
    "--local-only",
    "-l",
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
        python -m w8_rl.openhands.cli evaluate --limit 10 --best-of-k 5

        # Evaluate specific task
        python -m w8_rl.openhands.cli evaluate --task django__django-10097 -k 3

        # With custom model
        python -m w8_rl.openhands.cli evaluate --model gpt-4o --limit 5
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
    docker_network = docker_network or os.environ.get("DOCKER_NETWORK", "openhands-w8-rl")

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
        from w8_rl.tasks.docker_builder import get_tasks_dir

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
                instances.append(
                    {
                        "instance_id": task_id,
                        "problem_statement": f"Fix the issue in {task_id}",
                        "patch": "",
                        "FAIL_TO_PASS": "[]",
                        "PASS_TO_PASS": "[]",
                        "repo": task_id.split("__")[0].replace("-", "/"),
                    }
                )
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
@click.option(
    "--model",
    "-m",
    default="gemini-2.0-flash",
    help="Gemini model (gemini-2.0-flash or gemini-2.5-pro)",
)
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
        python -m w8_rl.openhands.cli run-single django__django-10097 -k 3
    """
    # Delegate to evaluate with task option
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        evaluate,
        [
            "--task",
            instance_id,
            "--best-of-k",
            str(best_of_k),
            "--model",
            model,
            "--output",
            output,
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
        req = urllib.request.Request(f"{cdp_url}/json/version", headers={"Host": "localhost"})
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


# =============================================================================
# BUILD COMMANDS
# =============================================================================


@cli.group()
def build():
    """Build task directories from various sources."""
    pass


@build.command("swebench")
@click.option("--task", "-t", help="Specific task ID to build")
@click.option("--limit", "-n", type=int, default=10, help="Max tasks to build")
@click.option("--repo", "-r", help="Filter by repository")
@click.option("--dataset", "-d", default="verified", help="Dataset: verified or multimodal")
@click.option("--force", "-f", is_flag=True, help="Force rebuild existing")
def build_swebench(task, limit, repo, dataset, force):
    """
    Build task directories from SWE-bench dataset.

    Examples:
        # Build 10 tasks from SWE-bench Verified
        python -m w8_rl.openhands.cli build swebench --limit 10

        # Build specific task
        python -m w8_rl.openhands.cli build swebench --task django__django-10097

        # Build all Django tasks
        python -m w8_rl.openhands.cli build swebench --repo django/django --limit 50
    """
    from w8_rl.tasks.builders import SWEBenchBuilder

    builder = SWEBenchBuilder(dataset=dataset)
    print(f"Building from {builder.source_name}")

    if task:
        # Build single task
        try:
            path = builder.build(task, force=force)
            print(f"Built: {path}")
        except Exception as e:
            print(f"Failed to build {task}: {e}")
            sys.exit(1)
    else:
        # Build batch
        paths = builder.build_batch(limit=limit, repo=repo, force=force)
        print(f"Built {len(paths)} task directories")
        for path in paths:
            print(f"  - {path.name}")


@build.command("github")
@click.option("--instance-id", "-i", required=True, help="Unique task identifier")
@click.option("--repo", "-r", required=True, help="GitHub repo (owner/name)")
@click.option("--ref", default="main", help="Git ref (branch, tag, commit)")
@click.option("--problem", "-p", required=True, help="Problem statement")
@click.option("--test-cmd", default="pytest", help="Test command")
@click.option("--fail-to-pass", help="JSON array of tests that must pass")
@click.option("--language", default="python", help="python or javascript")
@click.option("--force", "-f", is_flag=True, help="Force rebuild")
def build_github(instance_id, repo, ref, problem, test_cmd, fail_to_pass, language, force):
    """
    Build task directory from GitHub repository.

    Examples:
        # Create task from Flask repo
        python -m w8_rl.openhands.cli build github \\
            --instance-id flask-test \\
            --repo pallets/flask \\
            --ref 2.0.0 \\
            --problem "Fix authentication bug" \\
            --test-cmd "pytest tests/" \\
            --fail-to-pass '["test_auth"]'
    """
    from w8_rl.tasks.builders import GitHubBuilder

    builder = GitHubBuilder()

    fail_tests = json.loads(fail_to_pass) if fail_to_pass else []

    try:
        path = builder.build(
            instance_id=instance_id,
            repo=repo,
            ref=ref,
            problem_statement=problem,
            test_cmd=test_cmd,
            fail_to_pass=fail_tests,
            language=language,
            force=force,
        )
        print(f"Built: {path}")
    except Exception as e:
        print(f"Failed: {e}")
        sys.exit(1)


@build.command("custom")
@click.option("--instance-id", "-i", required=True, help="Unique task identifier")
@click.option(
    "--dockerfile", "-d", required=True, type=click.Path(exists=True), help="Path to Dockerfile"
)
@click.option("--problem", "-p", required=True, help="Problem statement")
@click.option("--test-cmd", default="pytest", help="Test command")
@click.option("--fail-to-pass", help="JSON array of tests")
@click.option("--context-dir", type=click.Path(exists=True), help="Build context directory")
@click.option("--force", "-f", is_flag=True, help="Force rebuild")
def build_custom(instance_id, dockerfile, problem, test_cmd, fail_to_pass, context_dir, force):
    """
    Build task directory from custom Dockerfile.

    Examples:
        # Create task from custom Dockerfile
        python -m w8_rl.openhands.cli build custom \\
            --instance-id my-task \\
            --dockerfile ./my-project/Dockerfile \\
            --problem "Fix the bug in main.py" \\
            --test-cmd "pytest tests/"
    """
    from w8_rl.tasks.builders import CustomBuilder

    builder = CustomBuilder()

    fail_tests = json.loads(fail_to_pass) if fail_to_pass else []

    try:
        path = builder.build(
            instance_id=instance_id,
            dockerfile_path=Path(dockerfile),
            problem_statement=problem,
            test_cmd=test_cmd,
            fail_to_pass=fail_tests,
            context_dir=Path(context_dir) if context_dir else None,
            force=force,
        )
        print(f"Built: {path}")
    except Exception as e:
        print(f"Failed: {e}")
        sys.exit(1)


@build.command("design2code-eval")
@click.option("--force", "-f", is_flag=True, help="Force rebuild even if image exists")
def build_design2code_eval(force):
    """
    Build the Design2Code evaluation Docker image.

    This image contains the official Design2Code metrics for ground truth comparison.
    Metrics: block_match, text, position, color, clip, final_score

    Examples:
        # Build the evaluation image
        python -m w8_rl.openhands.cli build design2code-eval

        # Force rebuild
        python -m w8_rl.openhands.cli build design2code-eval --force
    """
    from w8_rl.rewards.design2code_eval import build_design2code_image, check_design2code_image

    if not force and check_design2code_image():
        print("Design2Code evaluation image already exists.")
        print("Use --force to rebuild.")
        return

    print("Building Design2Code evaluation image...")
    print("This may take several minutes (downloading models and dependencies)")

    if build_design2code_image(force=force):
        print("SUCCESS: Design2Code evaluation image built")
        print("Image: design2code-eval:latest")
    else:
        print("FAILED: Could not build Design2Code evaluation image")
        print("Check that docker/design2code-eval/Dockerfile exists")
        sys.exit(1)


@build.command("design2code")
@click.option("--limit", "-n", type=int, default=10, help="Number of webpages to build")
@click.option("--split", "-s", default="train", help="Dataset split (default: train)")
@click.option("--force", "-f", is_flag=True, help="Force rebuild existing")
def build_design2code(limit, split, force):
    """
    Build task directories from Design2Code dataset.

    Creates task directories for Design2Code (screenshot-to-code) evaluation.
    Each task contains a reference screenshot that the agent must recreate as HTML.

    Examples:
        # Build 10 Design2Code tasks
        python -m w8_rl.openhands.cli build design2code --limit 10

        # Build 100 tasks, force rebuild
        python -m w8_rl.openhands.cli build design2code -n 100 -f
    """
    from w8_rl.tasks.builders import Design2CodeBuilder

    builder = Design2CodeBuilder(dataset_split=split)
    print(f"Building from {builder.source_name}")
    print(f"Limit: {limit}, Split: {split}")

    try:
        paths = builder.build_batch(limit=limit, force=force)
        print(f"Built {len(paths)} Design2Code task directories:")
        for path in paths[:10]:  # Show first 10
            print(f"  - {path.name}")
        if len(paths) > 10:
            print(f"  ... and {len(paths) - 10} more")
    except Exception as e:
        print(f"Failed to build Design2Code tasks: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


# =============================================================================
# EXECUTE COMMANDS
# =============================================================================


def _check_docker_environment():
    """
    Check if we're running in the correct Docker environment.
    Returns (ok, error_message).
    """
    errors = []

    # 1. Check if running inside Docker
    if not Path("/.dockerenv").exists():
        errors.append(
            "NOT RUNNING IN DOCKER CONTAINER.\n"
            "  This command must run inside the ray-worker container.\n"
            "  Use: docker compose -f docker-compose.ray.yml --profile standalone run ray-worker w8-rl execute ..."
        )

    # 2. Check Docker socket access
    docker_sock = Path("/var/run/docker.sock")
    if not docker_sock.exists():
        errors.append(
            "Docker socket not found at /var/run/docker.sock\n"
            "  The container needs Docker socket mounted to spawn task containers."
        )

    # 3. Check Docker client works
    try:
        import docker

        client = docker.from_env()
        client.ping()
    except Exception as e:
        errors.append(f"Cannot connect to Docker daemon: {e}")

    return (len(errors) == 0, errors)


def _check_cdp_endpoint(cdp_url: str, timeout: float = 5.0):
    """Check if CDP endpoint is reachable."""
    import urllib.request
    import urllib.error

    # Convert ws:// to http:// for the version check
    http_url = cdp_url.replace("ws://", "http://").replace("wss://", "https://")

    try:
        # Chrome rejects non-localhost Host headers
        req = urllib.request.Request(f"{http_url}/json/version", headers={"Host": "localhost"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            return True, data.get("Browser", "Unknown")
    except urllib.error.URLError as e:
        return False, f"Cannot reach {cdp_url}: {e.reason}"
    except Exception as e:
        return False, f"CDP check failed: {e}"


def _check_android_container(container_name: str):
    """Check if Android container is running and healthy."""
    try:
        import docker

        client = docker.from_env()
        container = client.containers.get(container_name)
        status = container.status
        health = container.attrs.get("State", {}).get("Health", {}).get("Status", "unknown")
        if status != "running":
            return False, f"Container '{container_name}' is {status}, not running"
        if health not in ("healthy", "unknown"):
            return False, f"Container '{container_name}' health is {health}"
        return True, f"running (health: {health})"
    except Exception as e:
        return False, f"Cannot find container '{container_name}': {e}"


def _build_task_image_if_needed(executor, task_id: str, force: bool = False):
    """Build task Docker image if it doesn't exist."""
    try:
        spec = executor.load_task(task_id)
    except Exception as e:
        return False, f"Cannot load task: {e}"

    if not force and executor.image_exists(spec):
        return True, f"Image exists: {spec.image_name}"

    print(f"  Building image for {task_id}...")
    try:
        image_name = executor.build_image(spec, force_rebuild=force)
        return True, f"Built: {image_name}"
    except Exception as e:
        return False, f"Build failed: {e}"


@cli.command("execute")
@click.option("--task", "-t", help="Specific task to execute")
@click.option("--all", "run_all", is_flag=True, help="Execute all available tasks")
@click.option("--limit", "-n", type=int, default=10, help="Max tasks to execute")
@click.option("--list", "list_tasks", is_flag=True, help="List available tasks")
@click.option("--validate", "validate_tasks", is_flag=True, help="Validate task directories")
@click.option("--check", "check_env", is_flag=True, help="Check environment without executing")
@click.option("--build-images", is_flag=True, help="Build task images before executing")
@click.option("--skip-visual", is_flag=True, help="Skip visual rewards (no Android needed)")
@click.option(
    "--design2code-official",
    is_flag=True,
    help="Also run official Design2Code evaluation (requires image)",
)
@click.option("--best-of-k", "-k", type=int, default=1, help="Attempts per task")
@click.option(
    "--model",
    "-m",
    default="gemini-2.0-flash",
    help="Gemini model (gemini-2.0-flash or gemini-2.5-pro)",
)
@click.option("--output", "-o", default="output", help="Output directory")
def execute(
    task,
    run_all,
    limit,
    list_tasks,
    validate_tasks,
    check_env,
    build_images,
    skip_visual,
    design2code_official,
    best_of_k,
    model,
    output,
):
    """
    Execute tasks from task directories (source-agnostic).

    IMPORTANT: This command must run inside the ray-worker Docker container.

    Usage:
        # Start the stack first
        docker compose -f docker-compose.ray.yml --profile standalone up -d android-world

        # Then run tasks
        docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \\
            w8-rl execute --task django__django-10097

    Examples:
        w8-rl execute --list              # List available tasks
        w8-rl execute --check             # Check environment is ready
        w8-rl execute --validate          # Validate task directories
        w8-rl execute --task X            # Execute single task
        w8-rl execute --all --limit 10    # Execute multiple tasks
    """
    from w8_rl.tasks.executor import TaskExecutor

    # Get environment settings
    cdp_url = os.environ.get("CDP_URL", "http://android-world:9224")
    android_container = os.environ.get("ANDROID_CONTAINER", "android-world")
    docker_network = os.environ.get("DOCKER_NETWORK", "ray-w8-rl")
    tasks_dir = os.environ.get("W8_RL_TASKS_DIR")

    executor = TaskExecutor(
        tasks_dir=Path(tasks_dir) if tasks_dir else None,
        network=docker_network,
    )

    # =================================================================
    # LIST MODE - Just show available tasks
    # =================================================================
    if list_tasks:
        task_ids = executor.list_tasks()
        print(f"Available tasks ({len(task_ids)}):")
        print(f"Tasks directory: {executor.tasks_dir}")
        for tid in task_ids:
            info = executor.get_task_info(tid)
            status = "VALID" if info.get("is_valid") else "INVALID"
            has_image = "img" if info.get("image_exists") else "   "
            print(f"  [{status}] [{has_image}] {tid}")
        return

    # =================================================================
    # VALIDATE MODE - Check task directories
    # =================================================================
    if validate_tasks:
        results = executor.validate_all()
        valid = sum(1 for issues in results.values() if not issues)
        print(f"Validation Results: {valid}/{len(results)} valid")
        for tid, issues in results.items():
            if issues:
                print(f"  {tid}:")
                for issue in issues:
                    print(f"    - {issue}")
        return

    # =================================================================
    # CHECK MODE - Verify environment is ready
    # =================================================================
    if check_env:
        print("=" * 60)
        print("ENVIRONMENT CHECK")
        print("=" * 60)
        all_ok = True

        # Docker environment
        print("\n[1/4] Docker Environment...")
        docker_ok, docker_errors = _check_docker_environment()
        if docker_ok:
            print("  OK: Running in Docker with socket access")
        else:
            all_ok = False
            for err in docker_errors:
                print(f"  FAIL: {err}")

        # Tasks directory
        print(f"\n[2/4] Tasks Directory ({executor.tasks_dir})...")
        task_ids = executor.list_tasks()
        if task_ids:
            print(f"  OK: {len(task_ids)} tasks available")
        else:
            all_ok = False
            print(f"  FAIL: No tasks found in {executor.tasks_dir}")

        # Android container
        print(f"\n[3/4] Android Container ({android_container})...")
        if skip_visual:
            print("  SKIP: --skip-visual flag set")
        else:
            android_ok, android_msg = _check_android_container(android_container)
            if android_ok:
                print(f"  OK: {android_msg}")
            else:
                all_ok = False
                print(f"  FAIL: {android_msg}")

        # CDP endpoint
        print(f"\n[4/4] CDP Endpoint ({cdp_url})...")
        if skip_visual:
            print("  SKIP: --skip-visual flag set")
        else:
            cdp_ok, cdp_msg = _check_cdp_endpoint(cdp_url)
            if cdp_ok:
                print(f"  OK: Browser={cdp_msg}")
            else:
                all_ok = False
                print(f"  FAIL: {cdp_msg}")

        print("\n" + "=" * 60)
        if all_ok:
            print("READY: Environment is configured correctly")
            sys.exit(0)
        else:
            print("NOT READY: Fix the issues above before executing")
            sys.exit(1)

    # =================================================================
    # EXECUTION MODE - Actually run tasks
    # =================================================================
    if not task and not run_all:
        print("Specify --task or --all to execute tasks")
        print("Use --list to see available tasks")
        print("Use --check to verify environment")
        sys.exit(1)

    # Pre-flight checks
    print("=" * 60)
    print("PRE-FLIGHT CHECKS")
    print("=" * 60)

    # Check Docker environment
    print("\n[1/3] Checking Docker environment...")
    docker_ok, docker_errors = _check_docker_environment()
    if not docker_ok:
        print("FATAL: Docker environment not ready:")
        for err in docker_errors:
            print(f"  - {err}")
        sys.exit(1)
    print("  OK")

    # Check Android/CDP if visual rewards needed
    if not skip_visual:
        print(f"\n[2/3] Checking Android emulator ({android_container})...")
        android_ok, android_msg = _check_android_container(android_container)
        if not android_ok:
            print(f"FATAL: {android_msg}")
            print("\nTo start the Android emulator:")
            print(
                "  docker compose -f docker-compose.ray.yml --profile standalone up -d android-world"
            )
            print("\nOr use --skip-visual to skip visual rewards")
            sys.exit(1)
        print(f"  OK: {android_msg}")

        print(f"\n[3/3] Checking CDP endpoint ({cdp_url})...")
        cdp_ok, cdp_msg = _check_cdp_endpoint(cdp_url)
        if not cdp_ok:
            print(f"FATAL: {cdp_msg}")
            print("\nThe Android emulator may still be starting up.")
            print("Wait for it to be healthy, or use --skip-visual")
            sys.exit(1)
        print(f"  OK: Browser={cdp_msg}")
    else:
        print("\n[2/3] Skipping Android check (--skip-visual)")
        print("[3/3] Skipping CDP check (--skip-visual)")

    # Get tasks to execute
    if task:
        task_ids = [task]
    else:
        task_ids = executor.list_tasks()[:limit]

    if not task_ids:
        print("\nFATAL: No tasks to execute.")
        print(f"Tasks directory: {executor.tasks_dir}")
        print("Run 'w8-rl build swebench --limit N' first to create task directories.")
        sys.exit(1)

    # Validate and optionally build images
    print(f"\n{'=' * 60}")
    print(f"PREPARING {len(task_ids)} TASKS")
    print("=" * 60)

    valid_tasks = []
    for tid in task_ids:
        print(f"\n[{tid}]")

        # Check task exists and is valid
        try:
            spec = executor.load_task(tid)
            issues = spec.validate()
            if issues:
                print(f"  SKIP: Invalid task - {issues}")
                continue
        except Exception as e:
            print(f"  SKIP: Cannot load task - {e}")
            continue

        # Build image if needed
        if build_images or not executor.image_exists(spec):
            ok, msg = _build_task_image_if_needed(executor, tid, force=build_images)
            if not ok:
                print(f"  SKIP: {msg}")
                continue
            print(f"  Image: {msg}")
        else:
            print(f"  Image: {spec.image_name} (exists)")

        valid_tasks.append(spec)
        print(f"  Ready")

    if not valid_tasks:
        print("\nFATAL: No valid tasks to execute")
        sys.exit(1)

    # =================================================================
    # SPECIAL HANDLING FOR GRIDDLY TASKS (bypass evaluator)
    # =================================================================
    if len(valid_tasks) == 1 and valid_tasks[0].task_type == "griddly":
        print(f"\n{'=' * 60}")
        print(f"EXECUTING GRIDDLY TASK: {valid_tasks[0].instance_id}")
        print("=" * 60)

        async def run_griddly_task():
            from w8_rl.env.griddly_env import GriddlyEnv

            env = GriddlyEnv(valid_tasks[0].instance_id, cdp_url=cdp_url)
            success = await env.run()
            return success

        success = asyncio.run(run_griddly_task())

        if success:
            print(f"\n{'=' * 60}")
            print("TASK COMPLETE!")
            print("=" * 60)
            sys.exit(0)
        else:
            print(f"\n{'=' * 60}")
            print("TASK FAILED!")
            print("=" * 60)
            sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"EXECUTING {len(valid_tasks)} TASKS (best-of-{best_of_k})")

    print("=" * 60)

    # Setup logging
    log_dir = setup_detailed_logging(output)

    # Convert specs to dicts for evaluator
    instances = [spec.to_dict() for spec in valid_tasks]

    # Create components
    from .agent import OpenHandsAgent
    from .evaluator import OpenHandsEvaluator, BestOfKConfig
    from .reward_collector import RewardCollector

    agent = OpenHandsAgent(model=model, docker_network=docker_network)
    reward_collector = RewardCollector(
        cdp_url=cdp_url,
        docker_network=docker_network,
        android_container_name=android_container,
        skip_visual=skip_visual,
    )

    config = BestOfKConfig(k=best_of_k)
    evaluator = OpenHandsEvaluator(
        agent=agent,
        reward_collector=reward_collector,
        best_of_k_config=config,
        output_dir=output,
        run_design2code_official=design2code_official,
    )

    try:
        summary = asyncio.run(evaluator.evaluate_dataset(instances))
        print("\n" + summary.print_report())
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
    finally:
        evaluator.close()


@cli.command("tasks")
@click.option("--verbose", "-v", is_flag=True, help="Show detailed info")
def show_tasks(verbose):
    """Show summary of available task directories."""
    from w8_rl.tasks.executor import TaskExecutor

    executor = TaskExecutor()
    summary = executor.summary()

    print(f"Tasks Directory: {summary['tasks_dir']}")
    print(f"Total Tasks: {summary['total_tasks']}")
    print(f"Valid Tasks: {summary['valid_tasks']}")
    print(f"With Images: {summary['with_images']}")

    if verbose and summary["task_ids"]:
        print("\nTasks:")
        for tid in summary["task_ids"]:
            info = executor.get_task_info(tid)
            status = "VALID" if info.get("is_valid") else "INVALID"
            img = "Y" if info.get("image_exists") else "N"
            visual = "Y" if info.get("has_visual_component") else "N"
            ftp = info.get("fail_to_pass_count", 0)
            print(f"  {tid}")
            print(f"    Status: {status}, Image: {img}, Visual: {visual}, Tests: {ftp}")


def main():
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
