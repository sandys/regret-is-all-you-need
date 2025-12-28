#!/usr/bin/env python3
"""
Test the full SWEBenchVisualEnv with gold screenshot capture.

This tests the visual reward pipeline:
1. Build task + gold images
2. Capture gold screenshot via Android Chrome/CDP
3. Run agent step
4. Capture current screenshot
5. Compute SSIM visual reward
"""

import asyncio
import logging
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swe_rl.config import Config
from swe_rl.env.swe_bench_visual import SWEBenchVisualEnv
from swe_rl.tasks.swebench_loader import SWEBenchMultimodalLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_visual_env():
    """Test the visual environment with a real task."""

    # Load task
    loader = SWEBenchMultimodalLoader()

    # Use prettier task since we have the image
    task = loader.get_task("prettier__prettier-4153")
    logger.info(f"Testing with task: {task.instance_id}")
    logger.info(f"Repo: {task.repo}")
    logger.info(f"Serve cmd: {task.serve_cmd}")

    # Create config
    config = Config()

    # Create environment
    env = SWEBenchVisualEnv(config)

    try:
        # Reset environment (this should capture gold screenshot)
        logger.info("=" * 60)
        logger.info("Resetting environment (gold screenshot capture)...")
        logger.info("=" * 60)

        observation = await env.reset(task)

        logger.info(f"Gold screenshot captured: {env.gold_screenshot is not None}")
        if env.gold_screenshot:
            logger.info(f"Gold screenshot size: {len(env.gold_screenshot)} chars")

        logger.info(f"Initial observation keys: {observation.keys()}")
        logger.info(f"Problem statement: {observation.get('problem_statement', '')[:200]}...")

        # Test a simple action
        logger.info("=" * 60)
        logger.info("Testing step with exec action...")
        logger.info("=" * 60)

        action = {
            "type": "exec",
            "command": "ls -la",
        }

        obs, reward, done, info = await env.step(action)

        logger.info(f"Step result:")
        logger.info(f"  Reward: {reward}")
        logger.info(f"  Done: {done}")
        logger.info(f"  Info: {info}")
        logger.info(f"  Visual reward: {info.get('visual_reward', 'N/A')}")
        logger.info(f"  Test reward: {info.get('test_reward', 'N/A')}")

        if "screenshot" in obs:
            logger.info(f"  Screenshot captured: {len(obs['screenshot'])} chars")

        # Test submit action
        logger.info("=" * 60)
        logger.info("Testing submit action...")
        logger.info("=" * 60)

        action = {
            "type": "submit",
        }

        obs, reward, done, info = await env.step(action)

        logger.info(f"Submit result:")
        logger.info(f"  Reward: {reward}")
        logger.info(f"  Done: {done}")
        logger.info(f"  Tests passed: {info.get('tests_passed', 'N/A')}")
        logger.info(f"  Visual reward: {info.get('visual_reward', 'N/A')}")
        logger.info(f"  Test reward: {info.get('test_reward', 'N/A')}")

        logger.info("=" * 60)
        logger.info("SUCCESS: Visual environment test completed!")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        raise

    finally:
        # Cleanup
        await env.close()


if __name__ == "__main__":
    asyncio.run(test_visual_env())
