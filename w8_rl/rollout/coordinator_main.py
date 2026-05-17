#!/usr/bin/env python3
"""
Entry point for running the distributed rollout system.

Usage:
    # Run all Design2Code tasks
    python -m w8_rl.rollout.coordinator_main --task-type design2code

    # Run specific tasks
    python -m w8_rl.rollout.coordinator_main --tasks design2code_0000 design2code_0001

    # Connect to existing Ray cluster
    python -m w8_rl.rollout.coordinator_main --ray-address griddly-ray-head:6379 --task-type design2code
"""

import argparse
import atexit
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.coordinator import RolloutCoordinator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def discover_tasks(task_type: str, tasks_dir: str = "/home/ray/app/tasks") -> List[str]:
    """
    Discover tasks of a given type from the tasks directory.

    Args:
        task_type: Task type prefix (e.g., "design2code", "swebench")
        tasks_dir: Directory containing task folders

    Returns:
        List of task IDs
    """
    tasks_path = Path(tasks_dir)
    if not tasks_path.exists():
        # Try local path
        tasks_path = Path("tasks")

    if not tasks_path.exists():
        logger.warning(f"Tasks directory not found: {tasks_dir}")
        return []

    task_ids = []
    for task_dir in sorted(tasks_path.iterdir()):
        if task_dir.is_dir() and task_dir.name.startswith(task_type):
            # Verify it has a metadata.json
            if (task_dir / "metadata.json").exists():
                task_ids.append(task_dir.name)

    logger.info(f"Discovered {len(task_ids)} {task_type} tasks")
    return task_ids


def cleanup_ray_actors():
    """Clean up all Ray actors on exit."""
    try:
        import ray
        if ray.is_initialized():
            # Kill named actors
            for actor_name in ["trainer", "env_master"]:
                try:
                    actor = ray.get_actor(actor_name, namespace=os.environ.get("RAY_NAMESPACE", "w8rl"))
                    ray.kill(actor)
                    logger.info(f"Killed actor: {actor_name}")
                except Exception:
                    pass
            # Shutdown Ray
            ray.shutdown()
            logger.info("Ray shutdown complete")
    except Exception as e:
        logger.warning(f"Cleanup error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the distributed rollout system",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Task selection
    parser.add_argument(
        "--tasks",
        nargs="+",
        help="Specific task IDs to run",
    )
    parser.add_argument(
        "--task-type",
        type=str,
        default="design2code",
        help="Task type to discover (e.g., design2code, swebench)",
    )
    parser.add_argument(
        "--tasks-dir",
        type=str,
        default=os.environ.get("W8_RL_TASKS_DIR", "/home/ray/app/tasks"),
        help="Directory containing task folders",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of tasks to run",
    )

    # Ray configuration
    parser.add_argument(
        "--ray-address",
        type=str,
        default=os.environ.get("RAY_ADDRESS"),
        help="Ray cluster address (None = start local)",
    )
    parser.add_argument(
        "--ray-namespace",
        type=str,
        default=os.environ.get("RAY_NAMESPACE", "w8rl"),
        help="Ray namespace",
    )
    parser.add_argument(
        "--ray-dashboard-host",
        type=str,
        default="0.0.0.0",
        help="Ray dashboard bind address (only used when starting local Ray)",
    )

    # Worker configuration
    parser.add_argument(
        "--workers-per-node",
        type=int,
        default=1,  # Must match RolloutConfig default (cdp_isolation="single_worker" rejects >1)
        help="Number of EnvActors per node (default=1 for safe single_worker mode)",
    )
    parser.add_argument(
        "--grpo-k",
        type=int,
        default=4,
        help="GRPO trajectories per task",
    )

    # Scheduler configuration (SPEC-ROLLOUT)
    parser.add_argument(
        "--scheduler-type",
        type=str,
        choices=["fifo", "shds"],
        default="fifo",
        help="Task scheduler: fifo (exhausts queue) or shds (samples with replacement)",
    )
    parser.add_argument(
        "--horizon-policy",
        type=str,
        choices=["fixed", "bucketed"],
        default="fixed",
        help="Horizon policy: fixed (same max_steps) or bucketed (per difficulty)",
    )
    parser.add_argument(
        "--early-stop-policy",
        type=str,
        choices=["default", "dom_progress"],
        default="default",
        help="Early stop policy: default or dom_progress (stop if DOM unchanged)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=16,
        help="Default max steps per episode",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Max episodes before stopping (required for SHDS scheduler)",
    )

    # SHDS ratios (must sum to ~1.0)
    parser.add_argument(
        "--shds-easy-ratio",
        type=float,
        default=0.7,
        help="SHDS: proportion of easy task samples",
    )
    parser.add_argument(
        "--shds-medium-ratio",
        type=float,
        default=0.2,
        help="SHDS: proportion of medium task samples",
    )
    parser.add_argument(
        "--shds-hard-ratio",
        type=float,
        default=0.1,
        help="SHDS: proportion of hard task samples",
    )
    parser.add_argument(
        "--shds-seed",
        type=int,
        default=None,
        help="SHDS: random seed for reproducible sampling (None = non-deterministic)",
    )

    # Bucketed horizon settings
    parser.add_argument(
        "--bucket-horizons-easy",
        type=int,
        default=8,
        help="Max steps for easy tasks (bucketed horizon policy)",
    )
    parser.add_argument(
        "--bucket-horizons-medium",
        type=int,
        default=16,
        help="Max steps for medium tasks (bucketed horizon policy)",
    )
    parser.add_argument(
        "--bucket-horizons-hard",
        type=int,
        default=32,
        help="Max steps for hard tasks (bucketed horizon policy)",
    )

    # DOM progress early stop
    parser.add_argument(
        "--dom-patience",
        type=int,
        default=3,
        help="DOM progress early stop: consecutive stale steps before termination",
    )

    # Runtime
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Max runtime in seconds (0 = unlimited)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=10,
        help="Status poll interval in seconds",
    )
    parser.add_argument(
        "--boot-timeout",
        type=int,
        default=120,
        help="Timeout for workers to boot (seconds)",
    )

    args = parser.parse_args()

    # Register cleanup handlers
    atexit.register(cleanup_ray_actors)
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(0))
    signal.signal(signal.SIGINT, lambda sig, frame: sys.exit(0))

    # Discover or use provided tasks
    if args.tasks:
        task_ids = args.tasks
    else:
        task_ids = discover_tasks(args.task_type, args.tasks_dir)

    if not task_ids:
        logger.error("No tasks found. Use --tasks or --task-type")
        sys.exit(1)

    # Apply limit
    if args.limit:
        task_ids = task_ids[: args.limit]

    logger.info(f"Running {len(task_ids)} tasks: {task_ids[:5]}{'...' if len(task_ids) > 5 else ''}")

    # Create config
    config = RolloutConfig(
        ray_address=args.ray_address,
        ray_namespace=args.ray_namespace,
        ray_dashboard_host=args.ray_dashboard_host,
        workers_per_node=args.workers_per_node,
        grpo_k=args.grpo_k,
        # Scheduler configuration (SPEC-ROLLOUT)
        scheduler_type=args.scheduler_type,
        horizon_policy=args.horizon_policy,
        early_stop_policy=args.early_stop_policy,
        max_steps=args.max_steps,
        max_episodes=args.max_episodes,
        # SHDS ratios
        shds_easy_ratio=args.shds_easy_ratio,
        shds_medium_ratio=args.shds_medium_ratio,
        shds_hard_ratio=args.shds_hard_ratio,
        shds_seed=args.shds_seed,
        # Bucketed horizons
        bucket_horizons_easy=args.bucket_horizons_easy,
        bucket_horizons_medium=args.bucket_horizons_medium,
        bucket_horizons_hard=args.bucket_horizons_hard,
        # DOM patience
        dom_patience=args.dom_patience,
    )

    # Create and start coordinator
    coordinator = RolloutCoordinator(config)

    try:
        coordinator.start(task_ids)

        # Wait for workers to boot (with timeout)
        boot_start = time.time()
        workers_ready = False
        while time.time() - boot_start < args.boot_timeout:
            stats = coordinator.get_stats()
            master_stats = stats.get("master", {})
            idle = master_stats.get("idle_workers", 0)
            busy = master_stats.get("busy_workers", 0)

            if idle > 0 or busy > 0:
                workers_ready = True
                logger.info(f"Workers ready: {idle} idle, {busy} busy")
                break

            logger.info(f"Waiting for workers to boot... ({int(time.time() - boot_start)}s)")
            time.sleep(5)

        if not workers_ready:
            logger.error(f"No workers became ready after {args.boot_timeout}s - aborting")
            sys.exit(1)

        # Poll until complete or timeout
        start_time = time.time()
        no_progress_count = 0
        last_completed = 0

        while True:
            # Check completion
            if coordinator.is_complete():
                logger.info("All tasks completed!")
                break

            # Check timeout
            elapsed = time.time() - start_time
            if args.timeout > 0 and elapsed > args.timeout:
                logger.warning(f"Timeout after {elapsed:.0f}s")
                break

            # Log status
            stats = coordinator.get_stats()
            master_stats = stats.get("master", {})
            completed = master_stats.get("tasks_completed", 0) + master_stats.get("tasks_failed", 0)
            dispatched = master_stats.get("tasks_dispatched", 0)
            idle = master_stats.get("idle_workers", 0)
            busy = master_stats.get("busy_workers", 0)

            logger.info(
                f"Status: dispatched={dispatched}, completed={completed}/{len(task_ids)}, "
                f"idle={idle}, busy={busy}, elapsed={elapsed:.0f}s"
            )

            # Check for stuck state (no progress for 5 polls)
            if completed == last_completed:
                no_progress_count += 1
                if no_progress_count >= 10:
                    logger.warning(f"No progress for {no_progress_count * args.poll_interval}s - may be stuck")
            else:
                no_progress_count = 0
                last_completed = completed

            time.sleep(args.poll_interval)

    except KeyboardInterrupt:
        logger.info("Interrupted, shutting down...")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise
    finally:
        coordinator.stop()

    # Final stats
    stats = coordinator.get_stats()
    logger.info(f"Final stats: {stats}")


if __name__ == "__main__":
    main()
