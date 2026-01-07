#!/usr/bin/env python3
"""
Test CDP screenshot capture directly.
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

        # Navigate to first URL and capture "gold" screenshot
        url1 = "https://example.com"
        logger.info(f"Navigating to {url1}...")
        await cdp.navigate(url1, wait_time=3)

        logger.info("Capturing gold screenshot...")
        gold_screenshot = await cdp.capture_screenshot()
        logger.info(f"Gold screenshot: {len(gold_screenshot)} chars")

        # Save gold screenshot
        output_dir = Path("output/cdp_test")
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "gold.png").write_bytes(base64.b64decode(gold_screenshot))
        logger.info(f"Saved gold screenshot to {output_dir / 'gold.png'}")

        # Navigate to same URL (should be identical)
        logger.info(f"Navigating to {url1} again...")
        await cdp.navigate(url1, wait_time=3)

        logger.info("Capturing identical screenshot...")
        identical_screenshot = await cdp.capture_screenshot()
        (output_dir / "identical.png").write_bytes(base64.b64decode(identical_screenshot))

        # Compare identical screenshots
        identical_ssim = compute_screenshot_similarity(gold_screenshot, identical_screenshot)
        logger.info(f"SSIM (identical pages): {identical_ssim:.4f}")

        # Navigate to different URL
        url2 = "https://www.google.com"
        logger.info(f"Navigating to {url2}...")
        await cdp.navigate(url2, wait_time=3)

        logger.info("Capturing different screenshot...")
        different_screenshot = await cdp.capture_screenshot()
        (output_dir / "different.png").write_bytes(base64.b64decode(different_screenshot))

        # Compare different screenshots
        different_ssim = compute_screenshot_similarity(gold_screenshot, different_screenshot)
        logger.info(f"SSIM (different pages): {different_ssim:.4f}")

        logger.info("=" * 60)
        logger.info("RESULTS:")
        logger.info(f"  SSIM (same page): {identical_ssim:.4f} - should be ~1.0")
        logger.info(f"  SSIM (different page): {different_ssim:.4f} - should be < 0.5")
        logger.info("=" * 60)

        if identical_ssim > 0.95 and different_ssim < 0.7:
            logger.info("SUCCESS: Visual reward system working correctly!")
            return True
        else:
            logger.warning("ISSUE: SSIM values unexpected")
            return False

    finally:
        await cdp.close()


if __name__ == "__main__":
    success = asyncio.run(test_cdp_screenshots())
    sys.exit(0 if success else 1)
