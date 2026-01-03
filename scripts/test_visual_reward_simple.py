#!/usr/bin/env python3
"""
Simple test of visual reward pipeline using a basic HTTP server.
This bypasses the complex SWE-bench task building to verify the core pipeline works.
"""

import asyncio
import base64
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import docker

from swe_rl.browser.cdp_client import CDPClient
from swe_rl.rewards.visual import compute_screenshot_similarity
from swe_rl.utils.docker_labels import get_compose_labels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_visual_reward_pipeline():
    """
    Test the visual reward pipeline with a simple container.

    1. Start a simple nginx container serving different HTML pages
    2. Capture "gold" screenshot (page A)
    3. Capture "buggy" screenshot (page B - different)
    4. Capture "fixed" screenshot (page A again)
    5. Verify SSIM: gold vs fixed > gold vs buggy
    """

    client = docker.from_env()
    cdp = CDPClient(ws_url="http://localhost:9224")
    container = None

    output_dir = Path("output/visual_reward_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Create test HTML files
        html_gold = """
        <!DOCTYPE html>
        <html>
        <head><title>Gold State</title></head>
        <body style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; display: flex; align-items: center; justify-content: center;">
            <h1 style="color: white; font-family: Arial; font-size: 48px;">FIXED STATE</h1>
        </body>
        </html>
        """

        html_buggy = """
        <!DOCTYPE html>
        <html>
        <head><title>Buggy State</title></head>
        <body style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); min-height: 100vh; display: flex; align-items: center; justify-content: center;">
            <h1 style="color: white; font-family: Arial; font-size: 48px;">BUG: Wrong Color!</h1>
        </body>
        </html>
        """

        # Start nginx container with custom HTML
        logger.info("Starting test container...")
        container = client.containers.run(
            "nginx:alpine",
            name="visual-test-server",
            detach=True,
            network="swe-rl_swe-rl-net",
            remove=True,
            labels=get_compose_labels("visual-test"),
        )

        # Wait for container to start
        await asyncio.sleep(2)

        # Write gold HTML
        container.exec_run("sh -c 'cat > /usr/share/nginx/html/index.html'", stdin=True, socket=True)
        container.exec_run(f"sh -c 'echo \"{html_gold}\" > /usr/share/nginx/html/index.html'")

        # Connect CDP
        logger.info("Connecting to CDP...")
        if not await cdp.wait_for_ready(timeout=10):
            raise RuntimeError("CDP not ready")
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)

        # Capture gold screenshot
        logger.info("Capturing gold screenshot...")
        await cdp.navigate(f"http://visual-test-server/", wait_time=3)
        gold_screenshot = await cdp.capture_screenshot()
        (output_dir / "gold.png").write_bytes(base64.b64decode(gold_screenshot))
        logger.info(f"Gold screenshot: {len(gold_screenshot)} chars")

        # Change to buggy state
        logger.info("Changing to buggy state...")
        container.exec_run(f"sh -c 'echo \"{html_buggy}\" > /usr/share/nginx/html/index.html'")

        # Capture buggy screenshot
        await cdp.navigate(f"http://visual-test-server/", wait_time=3)
        buggy_screenshot = await cdp.capture_screenshot()
        (output_dir / "buggy.png").write_bytes(base64.b64decode(buggy_screenshot))
        logger.info(f"Buggy screenshot: {len(buggy_screenshot)} chars")

        # Change back to fixed state (same as gold)
        logger.info("Changing to fixed state...")
        container.exec_run(f"sh -c 'echo \"{html_gold}\" > /usr/share/nginx/html/index.html'")

        # Capture fixed screenshot
        await cdp.navigate(f"http://visual-test-server/", wait_time=3)
        fixed_screenshot = await cdp.capture_screenshot()
        (output_dir / "fixed.png").write_bytes(base64.b64decode(fixed_screenshot))
        logger.info(f"Fixed screenshot: {len(fixed_screenshot)} chars")

        # Compute visual rewards
        gold_vs_buggy = compute_screenshot_similarity(gold_screenshot, buggy_screenshot)
        gold_vs_fixed = compute_screenshot_similarity(gold_screenshot, fixed_screenshot)

        logger.info("=" * 60)
        logger.info("VISUAL REWARD RESULTS:")
        logger.info(f"  Gold vs Buggy (should be low):  {gold_vs_buggy:.4f}")
        logger.info(f"  Gold vs Fixed (should be high): {gold_vs_fixed:.4f}")
        logger.info(f"  Improvement: {gold_vs_fixed - gold_vs_buggy:.4f}")
        logger.info("=" * 60)

        if gold_vs_fixed > gold_vs_buggy and gold_vs_fixed > 0.9:
            logger.info("SUCCESS: Visual reward pipeline correctly detects bug fixes!")
            return True
        else:
            logger.warning("ISSUE: Visual reward values unexpected")
            return False

    finally:
        if container:
            try:
                container.stop()
            except:
                pass
        await cdp.close()


if __name__ == "__main__":
    success = asyncio.run(test_visual_reward_pipeline())
    sys.exit(0 if success else 1)
