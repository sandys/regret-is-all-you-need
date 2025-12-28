#!/usr/bin/env python3
"""
Test CDP screenshot capture with more visually distinct pages.
"""

import asyncio
import base64
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swe_rl.browser.cdp_client import CDPClient
from swe_rl.rewards.visual import compute_screenshot_similarity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_cdp_screenshots():
    """Test CDP screenshot capture and SSIM comparison."""

    cdp = CDPClient(ws_url="http://localhost:9224")

    try:
        # Connect to CDP
        logger.info("Connecting to CDP...")
        if not await cdp.wait_for_ready(timeout=10):
            raise RuntimeError("CDP not ready")
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)

        # Use more visually distinct pages
        # GitHub and Wikipedia have very different visual styles
        url1 = "https://github.com"
        url2 = "https://news.ycombinator.com"  # Distinctive orange theme

        output_dir = Path("output/cdp_test_v2")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Capture first page
        logger.info(f"Navigating to {url1}...")
        await cdp.navigate(url1, wait_time=5)
        gold_screenshot = await cdp.capture_screenshot()
        (output_dir / "page1.png").write_bytes(base64.b64decode(gold_screenshot))
        logger.info(f"Page 1 screenshot: {len(gold_screenshot)} chars")

        # Capture same page again
        logger.info(f"Navigating to {url1} again...")
        await cdp.navigate(url1, wait_time=5)
        same_screenshot = await cdp.capture_screenshot()
        (output_dir / "page1_same.png").write_bytes(base64.b64decode(same_screenshot))

        same_ssim = compute_screenshot_similarity(gold_screenshot, same_screenshot)
        logger.info(f"SSIM (same page - GitHub): {same_ssim:.4f}")

        # Capture different page
        logger.info(f"Navigating to {url2}...")
        await cdp.navigate(url2, wait_time=5)
        different_screenshot = await cdp.capture_screenshot()
        (output_dir / "page2.png").write_bytes(base64.b64decode(different_screenshot))

        different_ssim = compute_screenshot_similarity(gold_screenshot, different_screenshot)
        logger.info(f"SSIM (different page - HN): {different_ssim:.4f}")

        logger.info("=" * 60)
        logger.info("RESULTS:")
        logger.info(f"  SSIM (same page): {same_ssim:.4f}")
        logger.info(f"  SSIM (different page): {different_ssim:.4f}")
        logger.info(f"  Difference: {same_ssim - different_ssim:.4f}")
        logger.info("=" * 60)

        # For visual bug fixing, even small differences matter
        # A bug fix might change SSIM from 0.9 to 0.95
        if same_ssim > 0.9 and different_ssim < same_ssim:
            logger.info("SUCCESS: SSIM can distinguish between different pages")
            logger.info("The visual reward will track improvements as bugs are fixed")
            return True
        else:
            logger.warning("ISSUE: SSIM values unexpected")
            return False

    finally:
        await cdp.close()


if __name__ == "__main__":
    success = asyncio.run(test_cdp_screenshots())
    sys.exit(0 if success else 1)
