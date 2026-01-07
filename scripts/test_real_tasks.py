#!/usr/bin/env python3
"""
Test visual reward pipeline with REAL task containers.

Each task container runs its own dev server (no nginx).
This tests the full SWE-bench pipeline.
"""

import asyncio
import base64
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import docker

from swe_rl.browser.cdp_client import CDPClient
from swe_rl.rewards.visual import compute_screenshot_similarity
from swe_rl.utils.docker_labels import get_task_container_labels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

TASKS_DIR = Path(__file__).parent / "test_tasks"


def cleanup_test_containers(client: docker.DockerClient):
    """Remove orphaned test containers created by previous runs."""
    patterns = ["-gold-", "-buggy-", "-fixed-"]
    for container in client.containers.list(all=True):
        if any(p in container.name for p in patterns):
            try:
                container.remove(force=True)
                logger.info(f"Cleaned up: {container.name}")
            except Exception:
                pass


def get_container_ip(container) -> str:
    """Get container IP address on Docker network."""
    container.reload()
    networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
    for net in networks.values():
        ip = net.get("IPAddress")
        if ip:
            return ip
    return ""


async def wait_for_server(url: str, timeout: float = 60.0) -> bool:
    """Wait for a server to be ready."""
    import aiohttp

    start = time.time()
    while (time.time() - start) < timeout:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status in (200, 304):
                        return True
        except Exception:
            pass
        await asyncio.sleep(1)
    return False


def build_image(client: docker.DockerClient, dockerfile_path: Path, tag: str) -> bool:
    """Build a Docker image from a Dockerfile."""
    logger.info(f"Building image {tag}...")
    try:
        image, logs = client.images.build(
            path=str(dockerfile_path.parent),
            dockerfile=dockerfile_path.name,
            tag=tag,
            rm=True,
        )
        for log in logs:
            if "stream" in log:
                line = log["stream"].strip()
                if line:
                    logger.debug(line)
        logger.info(f"Built image {tag}")
        return True
    except Exception as e:
        logger.error(f"Failed to build {tag}: {e}")
        return False


async def test_task(
    client: docker.DockerClient,
    cdp: CDPClient,
    task_name: str,
    task_dir: Path,
    output_dir: Path,
) -> dict:
    """
    Test a single task with real dev server containers.

    1. Build buggy image, start container, capture buggy screenshot
    2. Build gold image, start container, capture gold screenshot
    3. Compute visual rewards
    """
    logger.info("=" * 60)
    logger.info(f"Testing task: {task_name}")
    logger.info("=" * 60)

    results = {"task": task_name, "success": False}
    buggy_container = None
    gold_container = None

    try:
        # Build images
        buggy_tag = f"swe-test:{task_name}-buggy"
        gold_tag = f"swe-test:{task_name}-gold"

        if not build_image(client, task_dir / "Dockerfile", buggy_tag):
            raise RuntimeError("Failed to build buggy image")

        if not build_image(client, task_dir / "Dockerfile.gold", gold_tag):
            raise RuntimeError("Failed to build gold image")

        # === Step 1: Capture GOLD screenshot ===
        logger.info("Starting GOLD container...")
        gold_container = client.containers.run(
            gold_tag,
            name=f"{task_name}-gold-{int(time.time())}",
            detach=True,
            network="swe-rl-net",
            labels=get_task_container_labels("gold"),
        )
        await asyncio.sleep(2)

        gold_ip = get_container_ip(gold_container)
        gold_url = f"http://{gold_ip}:3000/"
        logger.info(f"Gold URL: {gold_url}")

        if not await wait_for_server(gold_url, timeout=30):
            raise RuntimeError("Gold server did not start")

        # Navigate and capture gold screenshot
        await cdp.navigate(f"{gold_url}?t={int(time.time()*1000)}", wait_time=2)
        await asyncio.sleep(1)
        gold_screenshot = await cdp.capture_screenshot()
        (output_dir / f"{task_name}_gold.png").write_bytes(base64.b64decode(gold_screenshot))
        logger.info("Gold screenshot captured")

        # Stop gold container
        gold_container.stop()
        gold_container.remove()
        gold_container = None

        # === Step 2: Capture BUGGY screenshot ===
        logger.info("Starting BUGGY container...")
        buggy_container = client.containers.run(
            buggy_tag,
            name=f"{task_name}-buggy-{int(time.time())}",
            detach=True,
            network="swe-rl-net",
            labels=get_task_container_labels("buggy"),
        )
        await asyncio.sleep(2)

        buggy_ip = get_container_ip(buggy_container)
        buggy_url = f"http://{buggy_ip}:3000/"
        logger.info(f"Buggy URL: {buggy_url}")

        if not await wait_for_server(buggy_url, timeout=30):
            raise RuntimeError("Buggy server did not start")

        # Navigate and capture buggy screenshot
        await cdp.navigate(f"{buggy_url}?t={int(time.time()*1000)}", wait_time=2)
        await asyncio.sleep(1)
        buggy_screenshot = await cdp.capture_screenshot()
        (output_dir / f"{task_name}_buggy.png").write_bytes(base64.b64decode(buggy_screenshot))
        logger.info("Buggy screenshot captured")

        # === Step 3: Simulate "agent applies fix" ===
        # In real pipeline, agent would edit files in the container
        # Here we just restart with the gold image to simulate the fix
        logger.info("Simulating fix application (restarting with gold code)...")
        buggy_container.stop()
        buggy_container.remove()
        buggy_container = None

        # Start gold container again as "fixed"
        fixed_container = client.containers.run(
            gold_tag,
            name=f"{task_name}-fixed-{int(time.time())}",
            detach=True,
            network="swe-rl-net",
            labels=get_task_container_labels("fixed"),
        )
        await asyncio.sleep(2)

        fixed_ip = get_container_ip(fixed_container)
        fixed_url = f"http://{fixed_ip}:3000/"

        if not await wait_for_server(fixed_url, timeout=30):
            raise RuntimeError("Fixed server did not start")

        # Capture fixed screenshot
        await cdp.navigate(f"{fixed_url}?t={int(time.time()*1000)}", wait_time=2)
        await asyncio.sleep(1)
        fixed_screenshot = await cdp.capture_screenshot()
        (output_dir / f"{task_name}_fixed.png").write_bytes(base64.b64decode(fixed_screenshot))
        logger.info("Fixed screenshot captured")

        fixed_container.stop()
        fixed_container.remove()

        # === Step 4: Compute visual rewards ===
        gold_vs_buggy = compute_screenshot_similarity(gold_screenshot, buggy_screenshot)
        gold_vs_fixed = compute_screenshot_similarity(gold_screenshot, fixed_screenshot)

        results["gold_vs_buggy"] = gold_vs_buggy
        results["gold_vs_fixed"] = gold_vs_fixed
        results["improvement"] = gold_vs_fixed - gold_vs_buggy

        logger.info(f"VISUAL REWARD RESULTS for {task_name}:")
        logger.info(f"  Gold vs Buggy: {gold_vs_buggy:.4f}")
        logger.info(f"  Gold vs Fixed: {gold_vs_fixed:.4f}")
        logger.info(f"  Improvement:   {results['improvement']:.4f}")

        # Check success
        if gold_vs_fixed > gold_vs_buggy and gold_vs_fixed > 0.95:
            logger.info(f"SUCCESS: Task {task_name} passed!")
            results["success"] = True
        elif gold_vs_fixed > gold_vs_buggy:
            logger.info(f"PARTIAL: Fixed > Buggy")
            results["success"] = True
        else:
            logger.warning(f"FAILED: Visual reward not detecting fix")

    except Exception as e:
        logger.error(f"Task {task_name} failed: {e}", exc_info=True)
        results["error"] = str(e)

    finally:
        # Cleanup
        for container in [buggy_container, gold_container]:
            if container:
                try:
                    container.remove(force=True)
                except Exception:
                    pass

    return results


async def main():
    """Run all real task tests."""
    client = docker.from_env()
    cdp = CDPClient(ws_url="http://localhost:9224")

    # Cleanup any orphaned test containers from previous runs
    logger.info("Cleaning up orphaned containers...")
    cleanup_test_containers(client)

    output_dir = Path("output/real_task_tests")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define tasks
    tasks = [
        {"name": "real_task1", "dir": TASKS_DIR / "real_task1"},
        {"name": "real_task2", "dir": TASKS_DIR / "real_task2"},
        {"name": "real_task3", "dir": TASKS_DIR / "real_task3"},
    ]

    try:
        # Connect to CDP
        logger.info("Connecting to CDP...")
        if not await cdp.wait_for_ready(timeout=30):
            raise RuntimeError("CDP not ready")
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)

        # Run all tasks
        all_results = []
        for task in tasks:
            result = await test_task(
                client=client,
                cdp=cdp,
                task_name=task["name"],
                task_dir=task["dir"],
                output_dir=output_dir,
            )
            all_results.append(result)

        # Print summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("SUMMARY - REAL TASK CONTAINERS WITH NATIVE DEV SERVERS")
        logger.info("=" * 60)

        success_count = 0
        for r in all_results:
            status = "PASS" if r["success"] else "FAIL"
            if r["success"]:
                success_count += 1
            logger.info(f"  {r['task']}: {status}")
            if "gold_vs_buggy" in r:
                logger.info(f"    Gold vs Buggy: {r['gold_vs_buggy']:.4f}")
                logger.info(f"    Gold vs Fixed: {r['gold_vs_fixed']:.4f}")

        logger.info("")
        logger.info(f"Total: {success_count}/{len(all_results)} tasks passed")
        logger.info(f"Screenshots saved to: {output_dir}")

        return success_count == len(all_results)

    finally:
        await cdp.close()
        # Final cleanup
        logger.info("Final cleanup...")
        cleanup_test_containers(client)


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
