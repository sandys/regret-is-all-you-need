#!/usr/bin/env python3
"""
Train SWE-bench with Tinker RL using GRPO and multi-emulator isolation.

This script performs RL training on SWE-bench frontend tasks with:
- Individual Docker images per task (git checkout + package install)
- Multiple Android emulators for parallel rollouts with full isolation
- GRPO-style training loop with gradient updates

Architecture:
    EmulatorPool
        ├─ android-world (emulator 0) → Rollout 0, 2, 4...
        └─ android-world-1 (emulator 1) → Rollout 1, 3, 5...

Usage (inside container):
    python scripts/train_swebench_tinker.py \
        --dataset verified \
        --limit 10 \
        --group-size 4 \
        --num-emulators 2 \
        --num-steps 10

CRITICAL: This script runs INSIDE the ray-worker container.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import docker
import ray

if TYPE_CHECKING:
    from w8_rl.browser.emulator_pool import EmulatorPool
    from w8_rl.tasks.task import Task
    from w8_rl.tinker.types import Trajectory

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train SWE-bench with Tinker RL using multi-emulator isolation",
    )

    # Task selection
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["verified", "multimodal"],
        default="verified",
        help="SWE-bench dataset to use",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Specific task instance_id to run",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="Filter tasks by repository",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max number of tasks to use",
    )

    # Emulator configuration
    parser.add_argument(
        "--num-emulators",
        type=int,
        default=2,
        help="Number of Android emulators (default: 2)",
    )
    parser.add_argument(
        "--cdp-urls",
        type=str,
        nargs="+",
        default=None,
        help="CDP URLs for emulators (auto-detected if not provided)",
    )

    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Model name for Tinker",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["tinker", "stub"],
        default="tinker",
        help="Policy to use (tinker=real API, stub=mock for testing)",
    )

    # GRPO hyperparameters
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=4e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="GRPO K: rollouts per task (limited by num-emulators for isolation)",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=2,
        help="Tasks per training step",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=24576,
        help="Max generation tokens",
    )

    # Training loop
    parser.add_argument(
        "--num-steps",
        type=int,
        default=100,
        help="Number of training steps",
    )
    parser.add_argument(
        "--rollout-timeout",
        type=float,
        default=300.0,
        help="Timeout in seconds per rollout",
    )

    # Task container configuration
    parser.add_argument(
        "--task-dir",
        type=str,
        default="tasks",
        help="Directory for task Dockerfiles",
    )
    parser.add_argument(
        "--build-tasks",
        action="store_true",
        help="Build task directories before training",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild task images",
    )

    # Output configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/swebench_train",
        help="Output directory for results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't actually run training, just validate setup",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable detailed timing profiling",
    )

    return parser.parse_args()


def get_cdp_urls(num_emulators: int) -> list[str]:
    """Generate CDP URLs for the specified number of emulators."""
    urls = []
    # First emulator uses standard name
    urls.append("ws://android-world:9224")
    # Additional emulators use numbered names
    for i in range(1, num_emulators):
        urls.append(f"ws://android-world-{i}:9224")
    return urls


async def build_task_image(
    task: "Task",
    docker_client: docker.DockerClient,
    tasks_dir: Path,
    force_rebuild: bool = False,
) -> str:
    """
    Build Docker image for a SWE-bench task.

    Args:
        task: Task to build image for
        docker_client: Docker client
        tasks_dir: Directory for task files
        force_rebuild: Force rebuild even if exists

    Returns:
        Image name
    """
    from w8_rl.tasks.docker_builder import TaskImageBuilder

    builder = TaskImageBuilder(
        docker_client=docker_client,
        tasks_dir=tasks_dir,
    )

    # Build task directory if needed
    if not builder.task_directory_exists(task):
        logger.info(f"Building task directory: {task.instance_id}")
        builder.build_task_directory(task)

    # Build Docker image
    image_name = builder.build_image(task, force_rebuild=force_rebuild)
    return image_name


async def start_task_container(
    task: "Task",
    image_name: str,
    docker_client: docker.DockerClient,
    network: str = "ray-w8-rl",
) -> docker.models.containers.Container:
    """
    Start a task container for visual testing.

    Args:
        task: Task to run
        image_name: Docker image name
        docker_client: Docker client
        network: Docker network to connect to

    Returns:
        Running container
    """
    container_name = f"task-{task.instance_id.replace('/', '-').replace('__', '-').lower()}"

    # Remove existing container if any
    try:
        existing = docker_client.containers.get(container_name)
        existing.remove(force=True)
    except docker.errors.NotFound:
        pass

    # Start container
    container = docker_client.containers.run(
        image_name,
        name=container_name,
        network=network,
        detach=True,
        remove=False,
    )

    # Wait for container to be healthy
    await asyncio.sleep(5)

    logger.info(f"Started task container: {container_name}")
    return container


async def run_swebench_rollout(
    task: "Task",
    emulator_pool: "EmulatorPool",
    policy: Any,
    max_tokens: int,
    rollout_timeout: float,
    docker_client: docker.DockerClient,
    tasks_dir: Path,
    force_rebuild: bool = False,
    profile: bool = False,
) -> dict[str, Any]:
    """
    Run a single SWE-bench rollout.

    1. Build task Docker image
    2. Start task container
    3. Acquire emulator from pool
    4. Navigate to task URL and capture screenshot
    5. Get policy response
    6. Compute reward
    7. Release emulator and cleanup

    Args:
        task: SWE-bench task
        emulator_pool: Pool of emulators
        policy: Tinker policy
        max_tokens: Max generation tokens
        rollout_timeout: Timeout per rollout
        docker_client: Docker client
        tasks_dir: Task directory
        force_rebuild: Force rebuild images
        profile: Enable profiling

    Returns:
        Rollout result dict
    """
    rollout_start = time.perf_counter()
    profile_times = {}
    container = None
    emulator_id = None

    try:
        # 1. Build task image
        t0 = time.perf_counter()
        image_name = await build_task_image(
            task, docker_client, tasks_dir, force_rebuild
        )
        profile_times["build_image"] = time.perf_counter() - t0

        # 2. Start task container
        t0 = time.perf_counter()
        container = await start_task_container(
            task, image_name, docker_client
        )
        container_name = container.name
        profile_times["start_container"] = time.perf_counter() - t0

        # 3. Acquire emulator
        t0 = time.perf_counter()
        slot = await asyncio.wait_for(
            asyncio.to_thread(ray.get, emulator_pool.acquire.remote()),
            timeout=30.0,
        )
        emulator_id = slot["emulator_id"]
        profile_times["acquire_emulator"] = time.perf_counter() - t0

        # 4. Navigate to task URL
        t0 = time.perf_counter()
        task_url = f"http://{container_name}:{task.serve_port or 8000}"
        await asyncio.wait_for(
            asyncio.to_thread(ray.get, emulator_pool.navigate.remote(emulator_id, task_url, 5.0)),
            timeout=rollout_timeout,
        )
        profile_times["navigate"] = time.perf_counter() - t0

        # 5. Capture screenshot
        t0 = time.perf_counter()
        screenshot_b64 = await asyncio.wait_for(
            asyncio.to_thread(ray.get, emulator_pool.capture_screenshot.remote(emulator_id)),
            timeout=30.0,
        )
        profile_times["screenshot"] = time.perf_counter() - t0

        # 6. Get policy response (simplified - just sample)
        t0 = time.perf_counter()
        prompt = f"Task: {task.instance_id}\nDescription: {task.problem_statement[:500]}"
        if hasattr(policy, "sample_async"):
            results = await asyncio.wait_for(
                policy.sample_async([prompt], max_tokens=max_tokens),
                timeout=rollout_timeout,
            )
        elif hasattr(policy, "sample"):
            results = await asyncio.wait_for(
                asyncio.to_thread(policy.sample, [prompt], max_tokens=max_tokens),
                timeout=rollout_timeout,
            )
        else:
            results = [{"tokens": ["mock_response"], "logprobs": [0.0]}]
        profile_times["policy_sample"] = time.perf_counter() - t0

        # 7. Compute reward (placeholder - would use CLIP similarity)
        reward = 0.5  # TODO: Implement actual reward computation

        rollout_time = time.perf_counter() - rollout_start

        if profile:
            logger.info(
                f"[PROFILE] Task {task.instance_id} emulator {emulator_id}: "
                f"total={rollout_time:.1f}s, " +
                ", ".join(f"{k}={v:.1f}s" for k, v in profile_times.items())
            )

        return {
            "task_id": task.instance_id,
            "emulator_id": emulator_id,
            "reward": reward,
            "tokens": results[0]["tokens"],
            "logprobs": results[0].get("logprobs", []),
            "success": True,
            "rollout_time": rollout_time,
            "profile": profile_times,
        }

    except asyncio.TimeoutError:
        logger.error(f"Task {task.instance_id} timed out")
        return {
            "task_id": task.instance_id,
            "emulator_id": emulator_id,
            "reward": 0.0,
            "success": False,
            "error": "timeout",
        }
    except Exception as e:
        logger.error(f"Task {task.instance_id} failed: {e}")
        return {
            "task_id": task.instance_id,
            "emulator_id": emulator_id,
            "reward": 0.0,
            "success": False,
            "error": str(e),
        }
    finally:
        # Release emulator
        if emulator_id is not None:
            try:
                ray.get(emulator_pool.release.remote(emulator_id))
                # Clear state for next rollout
                ray.get(emulator_pool.clear_state.remote(emulator_id))
            except Exception as e:
                logger.warning(f"Failed to release emulator {emulator_id}: {e}")

        # Stop task container
        if container:
            try:
                container.remove(force=True)
            except Exception as e:
                logger.warning(f"Failed to remove container: {e}")


def start_ray_worker_node() -> bool:
    """Start a Ray worker node that connects to the cluster."""
    import subprocess
    import shutil

    # Clean up any stale Ray session state
    ray_tmp = Path("/tmp/ray")
    if ray_tmp.exists():
        shutil.rmtree(ray_tmp, ignore_errors=True)
        logger.info("Cleaned up stale /tmp/ray directory")

    ray_address = os.environ.get("RAY_ADDRESS", "ray-head:6379")
    logger.info(f"Starting Ray worker node, connecting to {ray_address}...")

    # Start Ray worker node in background
    result = subprocess.run(
        ["ray", "start", f"--address={ray_address}", "--disable-usage-stats"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error(f"Failed to start Ray worker: {result.stderr}")
        return False

    logger.info("Ray worker node started successfully")
    return True


async def run_training(args: argparse.Namespace) -> None:
    """Main training loop."""
    from w8_rl.browser.emulator_pool import EmulatorPool, get_or_create_emulator_pool
    from w8_rl.tasks.builders.swebench import SWEBenchBuilder

    # Start Ray worker node and initialize
    if not ray.is_initialized():
        if not start_ray_worker_node():
            raise RuntimeError("Failed to start Ray worker node")
        ray.init(address="auto", namespace="w8rl")

    # Setup CDP URLs
    cdp_urls = args.cdp_urls or get_cdp_urls(args.num_emulators)
    logger.info(f"Using {len(cdp_urls)} emulators: {cdp_urls}")

    # Get or create emulator pool (reuses existing if already running)
    emulator_pool = get_or_create_emulator_pool(
        cdp_urls=cdp_urls,
        pool_name="swebench_emulator_pool",
    )

    # Connect to emulators
    logger.info("Connecting to emulators...")
    connected = ray.get(emulator_pool.connect.remote())
    logger.info(f"Connected to {connected} emulators")

    if connected == 0:
        logger.error("No emulators connected, exiting")
        return

    # Load SWE-bench tasks
    logger.info(f"Loading SWE-bench {args.dataset} tasks...")
    builder = SWEBenchBuilder(dataset=args.dataset, tasks_dir=Path(args.task_dir))

    if args.task:
        tasks = [builder.get_task(args.task)]
    elif args.repo:
        tasks = list(builder._loader.get_tasks_by_repo(args.repo))[:args.limit]
    else:
        tasks = list(builder.iter_tasks(args.limit))

    logger.info(f"Loaded {len(tasks)} tasks")

    if args.dry_run:
        logger.info("Dry run - exiting")
        return

    # Initialize Docker client
    docker_client = docker.from_env()

    # Build task directories if requested
    if args.build_tasks:
        logger.info("Building task directories...")
        for task in tasks:
            try:
                builder.build(task.instance_id, force=args.force_rebuild)
            except Exception as e:
                logger.error(f"Failed to build task {task.instance_id}: {e}")

    # Initialize policy
    if args.policy == "stub":
        from w8_rl.skyrl.stub_runner import StubPolicy
        policy = StubPolicy()
    else:
        # Tinker GRPO policy (real training)
        raise NotImplementedError("Full Tinker policy not yet implemented for SWE-bench")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    logger.info(f"Starting training for {args.num_steps} steps...")
    total_rollouts = 0
    total_rewards = 0.0

    for step in range(args.num_steps):
        step_start = time.perf_counter()

        # Select tasks for this batch
        batch_tasks = tasks[step * args.groups_per_batch : (step + 1) * args.groups_per_batch]
        if not batch_tasks:
            # Wrap around
            batch_tasks = tasks[:args.groups_per_batch]

        logger.info(f"Step {step + 1}/{args.num_steps}: {len(batch_tasks)} tasks")

        # Run rollouts with group_size per task
        step_results = []
        for task in batch_tasks:
            for _ in range(args.group_size):
                result = await run_swebench_rollout(
                    task=task,
                    emulator_pool=emulator_pool,
                    policy=policy,
                    max_tokens=args.max_tokens,
                    rollout_timeout=args.rollout_timeout,
                    docker_client=docker_client,
                    tasks_dir=Path(args.task_dir),
                    force_rebuild=False,
                    profile=args.profile,
                )
                step_results.append(result)

        # Compute step metrics
        successful = [r for r in step_results if r["success"]]
        step_reward = sum(r["reward"] for r in successful)
        total_rollouts += len(step_results)
        total_rewards += step_reward

        step_time = time.perf_counter() - step_start
        logger.info(
            f"Step {step + 1}: {len(successful)}/{len(step_results)} successful, "
            f"reward={step_reward:.4f}, time={step_time:.1f}s"
        )

        # Save step results
        step_file = output_dir / f"step_{step + 1:04d}.json"
        with open(step_file, "w") as f:
            json.dump({
                "step": step + 1,
                "results": step_results,
                "metrics": {
                    "successful": len(successful),
                    "total": len(step_results),
                    "reward": step_reward,
                    "time": step_time,
                },
            }, f, indent=2, default=str)

    # Final summary
    logger.info(f"Training complete: {total_rollouts} rollouts, total_reward={total_rewards:.4f}")

    # Cleanup
    ray.get(emulator_pool.disconnect.remote())


def main():
    """Entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
