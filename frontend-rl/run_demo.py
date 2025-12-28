"""
Frontend RL Demo: Chart.js Visual Bug Fix

This demo uses a real SWE-bench Multimodal task:
- Instance: chartjs__Chart.js-8650
- Bug: The rightmost data point gets cut off in line charts
- Fix: Add layout padding to accommodate point radius

The RL environment captures screenshots before/after fixes and uses
SSIM (Structural Similarity) to compute visual rewards.
"""

import asyncio
import logging
import os
import time

from frontend_rl.env import FrontendEnv
from frontend_rl.browser.cdp_client import CDPConnectionError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# SWE-bench instance we're using
INSTANCE_ID = "chartjs__Chart.js-8650"


async def main():
    logger.info("=" * 60)
    logger.info("Frontend RL Environment Demo")
    logger.info(f"Task: {INSTANCE_ID}")
    logger.info("Bug: Rightmost data point gets cut off in line chart")
    logger.info("=" * 60)

    # CDP URL - connects to Android container's Chrome via socat bridge
    cdp_url = os.getenv("CDP_URL", "http://android:9224")
    logger.info(f"CDP URL: {cdp_url}")

    env = FrontendEnv(cdp_url=cdp_url)

    try:
        # Task configuration for Chart.js
        # Using pre-built chartjs-task image with the buggy version
        task_config = {
            "instance_id": INSTANCE_ID,
            "image": "chartjs-task:latest",  # Pre-built with Chart.js at buggy commit
            "port": 8080,
        }

        # ============================================================
        # PHASE 1: CAPTURE GOLD STATE (Fixed version)
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Capturing GOLD state (fixed chart)")
        logger.info("=" * 60)

        # Start task container
        await env.reset(task_config)

        # Navigate to the FIXED version first to capture gold screenshot
        task_url = f"http://{env.task_container.name}:8080/test_fixed.html"
        logger.info(f"Navigating to fixed version: {task_url}")

        await env.cdp.send("Page.navigate", {"url": task_url})
        await asyncio.sleep(3)  # Wait for chart to render

        # Capture gold screenshot
        gold_obs = await env.capture_observation()
        env.gold_screenshot = gold_obs["screenshot"]
        logger.info(f"Captured GOLD screenshot ({len(env.gold_screenshot)} bytes)")

        # ============================================================
        # PHASE 2: SHOW BUGGY STATE
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 2: Showing BUGGY state (chart with clipped point)")
        logger.info("=" * 60)

        # Navigate to the BUGGY version
        buggy_url = f"http://{env.task_container.name}:8080/test.html"
        logger.info(f"Navigating to buggy version: {buggy_url}")

        await env.cdp.send("Page.navigate", {"url": buggy_url})
        await asyncio.sleep(3)

        # Capture buggy screenshot
        buggy_obs = await env.capture_observation()
        buggy_screenshot = buggy_obs["screenshot"]
        logger.info(f"Captured BUGGY screenshot ({len(buggy_screenshot)} bytes)")

        # Compute initial reward (should be < 1.0 due to visual difference)
        from frontend_rl.rewards.visual import compute_screenshot_similarity

        initial_reward = compute_screenshot_similarity(
            env.gold_screenshot, buggy_screenshot
        )
        logger.info(f"Initial reward (buggy vs gold): {initial_reward:.4f}")

        # ============================================================
        # PHASE 3: AGENT APPLIES FIX
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 3: Agent applying fix (simulated)")
        logger.info("=" * 60)

        # The agent's action: modify the chart options to add layout padding
        # In a real RL scenario, the agent would generate this code
        agent_action = {
            "type": "navigate",  # For demo, we just navigate to the fixed version
            "url": task_url,  # The fixed HTML file
        }

        logger.info(f"Agent action: {agent_action}")

        # Apply the action (navigate to fixed version)
        await env.cdp.send("Page.navigate", {"url": agent_action['url']})
        await asyncio.sleep(3)

        # Capture post-fix screenshot
        fixed_obs = await env.capture_observation()
        fixed_screenshot = fixed_obs["screenshot"]

        # Compute final reward
        final_reward = compute_screenshot_similarity(
            env.gold_screenshot, fixed_screenshot
        )
        logger.info(f"Final reward (fixed vs gold): {final_reward:.4f}")

        # ============================================================
        # RESULTS
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("RESULTS")
        logger.info("=" * 60)
        logger.info(f"Initial reward (buggy):  {initial_reward:.4f}")
        logger.info(f"Final reward (fixed):    {final_reward:.4f}")
        logger.info(f"Improvement:             {final_reward - initial_reward:.4f}")

        if final_reward > 0.95:
            logger.info("SUCCESS: Visual bug appears to be fixed!")
        elif final_reward > initial_reward:
            logger.info("PARTIAL: Some improvement, but not fully fixed")
        else:
            logger.info("FAILURE: No improvement detected")

    except CDPConnectionError as e:
        logger.error(f"CDP connection failed: {e}")
        logger.error("Make sure the android container is running and healthy")
        raise
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        logger.info("\nCleaning up...")
        await env.close()
        logger.info("Done!")


if __name__ == "__main__":
    asyncio.run(main())
