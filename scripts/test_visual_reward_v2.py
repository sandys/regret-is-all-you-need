#!/usr/bin/env python3
"""
Test visual reward pipeline with proper HTML content switching.
Uses docker cp instead of shell echo to avoid escaping issues.
"""

import asyncio
import base64
import logging
import os
import sys
import tempfile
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

# Test HTML pages - visually distinct
HTML_GOLD = """<!DOCTYPE html>
<html>
<head><title>Gold State</title></head>
<body style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; display: flex; align-items: center; justify-content: center; margin: 0;">
    <div style="text-align: center;">
        <h1 style="color: white; font-family: Arial, sans-serif; font-size: 72px; margin: 0;">FIXED</h1>
        <p style="color: rgba(255,255,255,0.8); font-family: Arial, sans-serif; font-size: 24px;">Purple gradient - correct state</p>
    </div>
</body>
</html>
"""

HTML_BUGGY = """<!DOCTYPE html>
<html>
<head><title>Buggy State</title></head>
<body style="background: linear-gradient(135deg, #f5576c 0%, #f093fb 100%); min-height: 100vh; display: flex; align-items: center; justify-content: center; margin: 0;">
    <div style="text-align: center;">
        <h1 style="color: white; font-family: Arial, sans-serif; font-size: 72px; margin: 0;">BUG!</h1>
        <p style="color: rgba(255,255,255,0.8); font-family: Arial, sans-serif; font-size: 24px;">Pink/red gradient - wrong color</p>
    </div>
</body>
</html>
"""


def get_container_ip(client, container) -> str:
    """Get container IP address on Docker network."""
    container.reload()
    networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
    for net in networks.values():
        ip = net.get("IPAddress")
        if ip:
            return ip
    return ""


def write_html_to_container(container, html_content: str):
    """Write HTML to container using docker cp (avoids shell escaping)."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
        f.write(html_content)
        temp_path = f.name

    try:
        # Use tarfile to copy into container
        import tarfile
        import io

        # Create tar archive in memory
        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode='w') as tar:
            data = html_content.encode('utf-8')
            info = tarfile.TarInfo(name='index.html')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        tar_stream.seek(0)
        container.put_archive('/usr/share/nginx/html/', tar_stream.read())
        logger.info("HTML content written successfully")
    finally:
        os.unlink(temp_path)


async def test_visual_reward_pipeline():
    """
    Test visual reward pipeline:
    1. Start nginx container
    2. Write gold HTML, capture screenshot
    3. Write buggy HTML, capture screenshot
    4. Write fixed HTML (same as gold), capture screenshot
    5. Verify SSIM: gold vs fixed >> gold vs buggy
    """
    client = docker.from_env()
    cdp = CDPClient(ws_url="http://localhost:9224")
    container = None

    output_dir = Path("output/visual_reward_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Start nginx container on swe-rl network
        logger.info("Starting nginx container...")
        container = client.containers.run(
            "nginx:alpine",
            name="visual-test-server",
            detach=True,
            network="swe-rl_swe-rl-net",
            labels=get_compose_labels("visual-test"),
        )

        # Wait for container to start
        await asyncio.sleep(2)

        # Get container IP (Android Chrome needs IP, not hostname)
        container_ip = get_container_ip(client, container)
        if not container_ip:
            raise RuntimeError("Could not get container IP")
        url = f"http://{container_ip}/"
        logger.info(f"Container URL: {url}")

        # Connect to CDP
        logger.info("Connecting to CDP...")
        if not await cdp.wait_for_ready(timeout=30):
            raise RuntimeError("CDP not ready")
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)

        import time

        # === CAPTURE GOLD SCREENSHOT ===
        logger.info("Writing GOLD HTML...")
        write_html_to_container(container, HTML_GOLD)

        logger.info("Capturing gold screenshot...")
        # Use cache-busting URL with timestamp
        gold_url = f"{url}?t={int(time.time() * 1000)}"
        await cdp.navigate(gold_url, wait_time=2)
        await asyncio.sleep(1)
        gold_screenshot = await cdp.capture_screenshot()
        (output_dir / "gold.png").write_bytes(base64.b64decode(gold_screenshot))
        logger.info(f"Gold screenshot saved ({len(gold_screenshot)} chars)")

        # === CAPTURE BUGGY SCREENSHOT ===
        logger.info("Writing BUGGY HTML...")
        write_html_to_container(container, HTML_BUGGY)

        logger.info("Capturing buggy screenshot...")
        # Use cache-busting URL with different timestamp
        await asyncio.sleep(0.5)  # Ensure different timestamp
        buggy_url = f"{url}?t={int(time.time() * 1000)}"
        await cdp.navigate(buggy_url, wait_time=2)
        await asyncio.sleep(1)
        buggy_screenshot = await cdp.capture_screenshot()
        (output_dir / "buggy.png").write_bytes(base64.b64decode(buggy_screenshot))
        logger.info(f"Buggy screenshot saved ({len(buggy_screenshot)} chars)")

        # === CAPTURE FIXED SCREENSHOT ===
        logger.info("Writing FIXED HTML (same as gold)...")
        write_html_to_container(container, HTML_GOLD)

        logger.info("Capturing fixed screenshot...")
        # Use cache-busting URL with different timestamp
        await asyncio.sleep(0.5)  # Ensure different timestamp
        fixed_url = f"{url}?t={int(time.time() * 1000)}"
        await cdp.navigate(fixed_url, wait_time=2)
        await asyncio.sleep(1)
        fixed_screenshot = await cdp.capture_screenshot()
        (output_dir / "fixed.png").write_bytes(base64.b64decode(fixed_screenshot))
        logger.info(f"Fixed screenshot saved ({len(fixed_screenshot)} chars)")

        # === COMPUTE VISUAL REWARDS ===
        gold_vs_buggy = compute_screenshot_similarity(gold_screenshot, buggy_screenshot)
        gold_vs_fixed = compute_screenshot_similarity(gold_screenshot, fixed_screenshot)

        logger.info("=" * 60)
        logger.info("VISUAL REWARD RESULTS:")
        logger.info(f"  Gold vs Buggy: {gold_vs_buggy:.4f} (should be LOW, different colors)")
        logger.info(f"  Gold vs Fixed: {gold_vs_fixed:.4f} (should be HIGH, same content)")
        logger.info(f"  Improvement:   {gold_vs_fixed - gold_vs_buggy:.4f}")
        logger.info("=" * 60)

        # Verify results
        if gold_vs_fixed > 0.95 and gold_vs_buggy < 0.85:
            logger.info("SUCCESS: Visual reward correctly differentiates bug fixes!")
            return True
        elif gold_vs_fixed > gold_vs_buggy:
            logger.info("PARTIAL SUCCESS: Fixed > Buggy, but margins not ideal")
            return True
        else:
            logger.warning("FAILED: Visual reward not working as expected")
            return False

    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        return False

    finally:
        if container:
            try:
                logger.info("Cleaning up container...")
                container.remove(force=True)
            except Exception:
                pass
        await cdp.close()


if __name__ == "__main__":
    success = asyncio.run(test_visual_reward_pipeline())
    sys.exit(0 if success else 1)
