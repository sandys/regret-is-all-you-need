#!/usr/bin/env python3
"""
End-to-end test for SWE-RL environment.

This tests the full workflow without actually using the LLM.
"""

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_visual_reward():
    """Test visual reward computation with real screenshots."""
    from swe_rl.browser.cdp_client import CDPClient
    from swe_rl.rewards.visual import compute_screenshot_similarity

    logger.info("=== Testing Visual Reward ===")

    cdp = CDPClient(ws_url="http://localhost:9224")

    try:
        if not await cdp.wait_for_ready(timeout=30.0):
            logger.error("CDP not ready")
            return False

        await cdp.connect()
        await cdp.set_desktop_mode()

        # Capture first screenshot (gold)
        await cdp.navigate("https://example.com")
        gold = await cdp.capture_screenshot()
        logger.info(f"Gold screenshot: {len(gold)} bytes")

        # Capture same page again (should be identical)
        current = await cdp.capture_screenshot()
        logger.info(f"Current screenshot: {len(current)} bytes")

        # Compute similarity (same page)
        similarity = compute_screenshot_similarity(gold, current)
        logger.info(f"Same page similarity: {similarity:.4f}")

        # Navigate to a visually distinct page (colorful background)
        await cdp.send("Page.navigate", {"url": "data:text/html,<html><body style='background:linear-gradient(red,blue);height:100vh'><h1 style='color:white'>DIFFERENT</h1></body></html>"})
        await asyncio.sleep(2)
        different = await cdp.capture_screenshot()
        logger.info(f"Different page screenshot: {len(different)} bytes")

        diff_similarity = compute_screenshot_similarity(gold, different)
        logger.info(f"Different page similarity: {diff_similarity:.4f}")

        # Validate
        if similarity < 0.95:
            logger.error(f"Same page should have >0.95 similarity, got {similarity}")
            return False
        if diff_similarity > 0.7:
            logger.error(f"Visually distinct pages should have <0.7 similarity, got {diff_similarity}")
            return False

        logger.info("Visual reward test PASSED")
        return True

    finally:
        await cdp.close()


async def test_task_loader():
    """Test task loading from SWE-bench."""
    from swe_rl.tasks.swebench_loader import SWEBenchMultimodalLoader

    logger.info("=== Testing Task Loader ===")

    loader = SWEBenchMultimodalLoader()

    # List repos
    repos = loader.list_repos()
    logger.info(f"Found {len(repos)} repositories")

    # Get a sample task
    task = loader.get_tasks_by_repo(repos[0])[0]
    logger.info(f"Sample task: {task.instance_id}")
    logger.info(f"  Repo: {task.repo}")
    logger.info(f"  Problem (first 100 chars): {task.problem_statement[:100]}...")

    logger.info("Task loader test PASSED")
    return True


async def test_trajectory():
    """Test trajectory data structures."""
    from swe_rl.collection.trajectory import Trajectory

    logger.info("=== Testing Trajectory ===")

    traj = Trajectory(
        instance_id="test-task",
        problem_statement="Fix the bug",
    )
    traj.start()

    # Simulate some steps
    for i in range(3):
        step = traj.add_step(
            observation={"screenshot": "base64..."},
            action={"type": "edit", "path": f"/app/file{i}.js"},
            thought=f"Step {i} thinking...",
        )
        traj.add_reward(
            step_index=i,
            test_reward=0.3 + i * 0.2,
            visual_reward=0.5 + i * 0.1,
            composite_reward=0.4 + i * 0.15,
        )

    traj.complete(success=True)

    # Verify
    assert traj.total_steps == 3
    assert traj.success
    assert traj.final_test_reward > 0
    assert traj.final_visual_reward > 0

    # Test serialization
    data = traj.to_dict()
    assert len(data["steps"]) == 3

    # Test SFT format
    sft = traj.to_sft_format()
    assert len(sft) > 0

    logger.info("Trajectory test PASSED")
    return True


async def main():
    """Run all tests."""
    logger.info("=" * 60)
    logger.info("SWE-RL End-to-End Tests")
    logger.info("=" * 60)

    results = {}

    # Test task loader
    try:
        results["task_loader"] = await test_task_loader()
    except Exception as e:
        logger.error(f"Task loader test failed: {e}")
        results["task_loader"] = False

    # Test trajectory
    try:
        results["trajectory"] = await test_trajectory()
    except Exception as e:
        logger.error(f"Trajectory test failed: {e}")
        results["trajectory"] = False

    # Test visual reward (requires Android emulator)
    try:
        results["visual_reward"] = await test_visual_reward()
    except Exception as e:
        logger.error(f"Visual reward test failed: {e}")
        results["visual_reward"] = False

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Test Results:")
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        logger.info(f"  {name}: {status}")

    all_passed = all(results.values())
    logger.info("=" * 60)
    logger.info(f"Overall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")

    return all_passed


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
