#!/usr/bin/env python3
"""
Test individual components of swe_rl.
"""

import asyncio
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def test_config():
    """Test configuration loading."""
    print("\n=== Testing Config ===")
    from swe_rl.config import Config, load_config

    config = Config()
    print(f"Default LLM model: {config.llm.model}")
    print(f"Default CDP URL: {config.cdp.url}")
    print(f"Docker network: {config.docker.network}")

    # Test from_dict
    data = {"llm": {"model": "test-model"}}
    config2 = Config.from_dict(data)
    print(f"Custom LLM model: {config2.llm.model}")
    print("Config: OK")


def test_loader():
    """Test SWE-bench loader."""
    print("\n=== Testing Loader ===")
    from swe_rl.tasks.swebench_loader import SWEBenchMultimodalLoader

    loader = SWEBenchMultimodalLoader()
    repos = loader.list_repos()
    print(f"Found {len(repos)} repositories")
    print(f"Total tasks: {len(loader)}")

    # Get a sample task
    tasks = loader.get_tasks_by_repo(repos[0])
    if tasks:
        task = tasks[0]
        print(f"Sample task: {task.instance_id}")
        print(f"  Repo: {task.repo}")
        print(f"  Base commit: {task.base_commit[:12]}...")
    print("Loader: OK")


def test_trajectory():
    """Test trajectory data structures."""
    print("\n=== Testing Trajectory ===")
    from swe_rl.collection.trajectory import Trajectory, TrajectoryStep

    traj = Trajectory(
        instance_id="test-task-123",
        problem_statement="Fix the bug",
    )
    traj.start()

    # Add a step
    step = traj.add_step(
        observation={"screenshot": "base64..."},
        action={"type": "edit", "path": "/app/file.js"},
        thought="I need to fix the function",
    )

    traj.add_reward(step_index=0, test_reward=0.5, visual_reward=0.8, composite_reward=0.65)
    traj.complete(success=True)

    # Test serialization
    data = traj.to_dict()
    print(f"Trajectory has {len(data['steps'])} steps")
    print(f"Final reward: {traj.final_composite_reward}")

    # Test SFT format
    sft = traj.to_sft_format()
    print(f"SFT format has {len(sft)} messages")
    print("Trajectory: OK")


def test_rewards():
    """Test reward computation."""
    print("\n=== Testing Rewards ===")
    from swe_rl.rewards.composite import composite_reward, success_threshold

    # Test composite reward
    r = composite_reward(test_reward=0.8, visual_reward=0.6, test_weight=0.5)
    print(f"Composite reward (0.5 weight): {r}")
    assert abs(r - 0.7) < 0.01, "Expected 0.7"

    r2 = composite_reward(test_reward=0.8, visual_reward=0.6, mode="multiplicative")
    print(f"Multiplicative reward: {r2}")
    assert abs(r2 - 0.48) < 0.01, "Expected 0.48"

    # Test success threshold
    success = success_threshold(0.95, 0.9)
    print(f"Success (0.95, 0.9): {success}")
    assert success, "Should be successful"
    print("Rewards: OK")


def test_docker_builder():
    """Test Docker image builder (without actually building)."""
    print("\n=== Testing Docker Builder ===")
    from swe_rl.tasks.docker_builder import TaskImageBuilder
    from swe_rl.tasks.task import Task

    builder = TaskImageBuilder()

    # Create a dummy task
    task = Task(
        instance_id="test__repo-123",
        repo="test/repo",
        base_commit="abc123",
        patch="--- a\n+++ b\n",
        problem_statement="Fix bug",
    )

    image_name = builder.get_image_name(task)
    print(f"Image name for task: {image_name}")
    assert "swe-rl-task:test-repo-123" == image_name
    print("Docker Builder: OK")


async def test_cdp_client():
    """Test CDP client connection (requires running emulator)."""
    print("\n=== Testing CDP Client ===")
    from swe_rl.browser.cdp_client import CDPClient

    cdp = CDPClient(ws_url="http://localhost:9224")

    # Just check if ready (don't connect if not available)
    is_ready = await cdp.wait_for_ready(timeout=5.0)
    if is_ready:
        print("CDP endpoint is ready!")
        await cdp.connect()
        print("CDP connected successfully!")
        await cdp.close()
        print("CDP: OK")
    else:
        print("CDP endpoint not available (emulator not running?)")
        print("CDP: SKIPPED")


def run_all_tests():
    """Run all component tests."""
    print("=" * 60)
    print("SWE-RL Component Tests")
    print("=" * 60)

    test_config()
    test_loader()
    test_trajectory()
    test_rewards()
    test_docker_builder()

    # Run async test
    asyncio.run(test_cdp_client())

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
