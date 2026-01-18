#!/usr/bin/env python3
"""
Ray integration test for Design2Code rollout.

Tests the full Ray actor architecture:
- EnvMaster singleton
- InferenceRouter per node
- EnvActors per node
- TrainerActor singleton

Usage:
    docker compose -f docker-compose.ray.yml --profile standalone run ray-head \
        python tests/rollout/test_ray_integration.py
"""

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import ray

from swe_rl.rollout.config import RolloutConfig
from swe_rl.rollout.coordinator import RolloutCoordinator

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def run_test():
    """Run the Ray integration test."""
    print("=" * 60)
    print("RAY INTEGRATION TEST - Design2Code Rollout")
    print("=" * 60)

    # Config
    config = RolloutConfig(
        workers_per_node=1,  # Single worker for testing
        max_batch_size=1,
        max_wait_ms=100,
        max_steps=3,
        action_timeout_s=30,
        grpo_k=1,  # Single trajectory for testing
        ray_namespace="skyrl-test",
    )

    # Create coordinator
    coordinator = RolloutCoordinator(config)

    # Define a simple test task (we'll use a mock URL)
    task_ids = ["test-task-1"]
    task_payloads = {
        "test-task-1": {
            "serve_url": "http://google.com",  # Simple test URL (EnvActor expects serve_url)
            "reference_html_path": None,
        }
    }

    print("\n[1/4] Starting coordinator with Ray actors...")
    coordinator.start(task_ids, task_payloads)
    print("  Coordinator started")

    # Wait for boot and initial observation
    print("\n[2/4] Waiting for EnvActors to boot and produce observations...")
    max_wait = 60
    start = time.time()

    while time.time() - start < max_wait:
        stats = coordinator.get_stats()

        # Get env states
        if stats.get("envs"):
            for env_id, env_stat in stats["envs"].items():
                state = env_stat.get("state", "UNKNOWN")
                steps = env_stat.get("total_steps", 0)
                print(f"  t={int(time.time()-start)}s: env_{env_id} state={state}, steps={steps}")

        # Get router stats
        if stats.get("routers"):
            for node_id, router_stat in stats["routers"].items():
                pending = router_stat.get("pending_obs", 0)
                batches = router_stat.get("total_batches", 0)
                actions = router_stat.get("total_actions_dispatched", 0)
                registered = router_stat.get("registered_envs", 0)
                actor_handles = router_stat.get("registered_actor_handles", 0)
                print(f"  t={int(time.time()-start)}s: router_{node_id} registered={registered} actor_handles={actor_handles} pending={pending} batches={batches} actions={actions}")

        # Check if episode completed
        master_stats = stats.get("master", {})
        completed = master_stats.get("tasks_completed", 0)
        if completed > 0:
            print(f"\n  SUCCESS: Task completed!")
            break

        await asyncio.sleep(2)
    else:
        print(f"\n  TIMEOUT: Task did not complete in {max_wait}s")

    # Final stats
    print("\n[3/4] Final Statistics")
    print("=" * 60)
    stats = coordinator.get_stats()

    print(f"\nMaster:")
    master = stats.get("master", {})
    print(f"  State: {master.get('state')}")
    print(f"  Tasks dispatched: {master.get('tasks_dispatched', 0)}")
    print(f"  Tasks completed: {master.get('tasks_completed', 0)}")
    print(f"  Tasks failed: {master.get('tasks_failed', 0)}")

    print(f"\nEnvActors:")
    for env_id, env_stat in stats.get("envs", {}).items():
        print(f"  Env {env_id}:")
        print(f"    State: {env_stat.get('state')}")
        print(f"    Total steps: {env_stat.get('total_steps', 0)}")
        print(f"    Stale actions: {env_stat.get('stale_actions', 0)}")
        print(f"    Out-of-order actions: {env_stat.get('out_of_order_actions', 0)}")

    print(f"\nRouters:")
    for node_id, router_stat in stats.get("routers", {}).items():
        print(f"  Router {node_id}:")
        print(f"    Registered envs: {router_stat.get('registered_envs', 0)}")
        print(f"    Actor handles: {router_stat.get('registered_actor_handles', 0)}")
        print(f"    Total batches: {router_stat.get('total_batches', 0)}")
        print(f"    Total observations: {router_stat.get('total_observations', 0)}")
        print(f"    Actions dispatched: {router_stat.get('total_actions_dispatched', 0)}")
        print(f"    Backend timeouts: {router_stat.get('backend_timeouts', 0)}")

    print(f"\nTrainer:")
    trainer = stats.get("trainer", {})
    print(f"  Trajectories received: {trainer.get('trajectories_received', 0)}")
    print(f"  GRPO groups complete: {trainer.get('grpo_groups_complete', 0)}")

    # Cleanup
    print("\n[4/4] Stopping coordinator...")
    coordinator.stop()
    print("  Done")

    # Success check
    completed = master.get("tasks_completed", 0)
    if completed > 0:
        print("\n" + "=" * 60)
        print("RAY INTEGRATION TEST PASSED")
        print("=" * 60)
        return True
    else:
        print("\n" + "=" * 60)
        print("RAY INTEGRATION TEST FAILED")
        print("=" * 60)
        return False


def main():
    """Entry point."""
    # Check if Ray is initialized
    if not ray.is_initialized():
        ray.init(
            namespace="skyrl-test",
            dashboard_host="0.0.0.0",
            ignore_reinit_error=True,
        )

    try:
        success = asyncio.run(run_test())
        sys.exit(0 if success else 1)
    finally:
        # Don't shutdown Ray - leave it running
        pass


if __name__ == "__main__":
    main()
