#!/usr/bin/env python3
"""
Test visual reward pipeline with simulated SWE-bench tasks.

These tasks simulate real frontend bugs with known visual differences.
"""

import asyncio
import base64
import io
import logging
import os
import sys
import tarfile
import time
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


def get_container_ip(container) -> str:
    """Get container IP address on Docker network."""
    container.reload()
    networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
    for net in networks.values():
        ip = net.get("IPAddress")
        if ip:
            return ip
    return ""


def copy_dir_to_container(container, local_dir: Path, container_path: str):
    """Copy a local directory to a container using tar with correct permissions."""
    tar_stream = io.BytesIO()
    with tarfile.open(fileobj=tar_stream, mode='w') as tar:
        for file_path in local_dir.rglob('*'):
            if file_path.is_file():
                arcname = str(file_path.relative_to(local_dir))
                # Read file content
                with open(file_path, 'rb') as f:
                    data = f.read()
                # Create tarinfo with proper permissions (644)
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                info.mode = 0o644  # rw-r--r-- (readable by nginx)
                info.uid = 0
                info.gid = 0
                tar.addfile(info, io.BytesIO(data))
    tar_stream.seek(0)
    container.put_archive(container_path, tar_stream.read())


async def test_task(
    client: docker.DockerClient,
    cdp: CDPClient,
    task_name: str,
    buggy_dir: Path,
    fixed_dir: Path,
    output_dir: Path,
) -> dict:
    """
    Test a single task through the visual reward pipeline.

    Returns dict with results.
    """
    logger.info(f"=" * 60)
    logger.info(f"Testing task: {task_name}")
    logger.info(f"=" * 60)

    container = None
    results = {"task": task_name, "success": False}

    try:
        # Start nginx container
        logger.info("Starting nginx container...")
        container = client.containers.run(
            "nginx:alpine",
            name=f"task-{task_name}-{int(time.time())}",
            detach=True,
            network="swe-rl_swe-rl-net",
            labels=get_compose_labels("swebench-task"),
        )
        await asyncio.sleep(2)

        container_ip = get_container_ip(container)
        if not container_ip:
            raise RuntimeError("Could not get container IP")

        base_url = f"http://{container_ip}/"
        logger.info(f"Container URL: {base_url}")

        # Step 1: Deploy FIXED version and capture GOLD screenshot
        logger.info("Deploying FIXED version (gold state)...")
        copy_dir_to_container(container, fixed_dir, "/usr/share/nginx/html/")

        gold_url = f"{base_url}?state=gold&t={int(time.time() * 1000)}"
        await cdp.navigate(gold_url, wait_time=2)
        await asyncio.sleep(1)
        gold_screenshot = await cdp.capture_screenshot()
        (output_dir / f"{task_name}_gold.png").write_bytes(base64.b64decode(gold_screenshot))
        logger.info(f"Gold screenshot captured")

        # Step 2: Deploy BUGGY version and capture BUGGY screenshot
        logger.info("Deploying BUGGY version...")
        copy_dir_to_container(container, buggy_dir, "/usr/share/nginx/html/")

        buggy_url = f"{base_url}?state=buggy&t={int(time.time() * 1000)}"
        await cdp.navigate(buggy_url, wait_time=2)
        await asyncio.sleep(1)
        buggy_screenshot = await cdp.capture_screenshot()
        (output_dir / f"{task_name}_buggy.png").write_bytes(base64.b64decode(buggy_screenshot))
        logger.info(f"Buggy screenshot captured")

        # Step 3: "Apply fix" - deploy FIXED version again
        logger.info("Applying fix (deploying fixed version)...")
        copy_dir_to_container(container, fixed_dir, "/usr/share/nginx/html/")

        fixed_url = f"{base_url}?state=fixed&t={int(time.time() * 1000)}"
        await cdp.navigate(fixed_url, wait_time=2)
        await asyncio.sleep(1)
        fixed_screenshot = await cdp.capture_screenshot()
        (output_dir / f"{task_name}_fixed.png").write_bytes(base64.b64decode(fixed_screenshot))
        logger.info(f"Fixed screenshot captured")

        # Step 4: Compute visual rewards
        gold_vs_buggy = compute_screenshot_similarity(gold_screenshot, buggy_screenshot)
        gold_vs_fixed = compute_screenshot_similarity(gold_screenshot, fixed_screenshot)

        results["gold_vs_buggy"] = gold_vs_buggy
        results["gold_vs_fixed"] = gold_vs_fixed
        results["improvement"] = gold_vs_fixed - gold_vs_buggy

        logger.info(f"VISUAL REWARD RESULTS for {task_name}:")
        logger.info(f"  Gold vs Buggy: {gold_vs_buggy:.4f}")
        logger.info(f"  Gold vs Fixed: {gold_vs_fixed:.4f}")
        logger.info(f"  Improvement:   {results['improvement']:.4f}")

        # Check success criteria
        if gold_vs_fixed > gold_vs_buggy and gold_vs_fixed > 0.95:
            logger.info(f"SUCCESS: Task {task_name} visual reward working correctly!")
            results["success"] = True
        elif gold_vs_fixed > gold_vs_buggy:
            logger.info(f"PARTIAL: Fixed > Buggy but margin not ideal")
            results["success"] = True
        else:
            logger.warning(f"FAILED: Visual reward not detecting fix correctly")

    except Exception as e:
        logger.error(f"Task {task_name} failed: {e}", exc_info=True)
        results["error"] = str(e)

    finally:
        if container:
            try:
                container.remove(force=True)
            except Exception:
                pass

    return results


async def main():
    """Run all test tasks."""
    client = docker.from_env()
    cdp = CDPClient(ws_url="http://localhost:9224")

    # Setup output directory
    output_dir = Path("output/swebench_task_tests")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define test tasks
    tasks_dir = Path(__file__).parent / "test_tasks"
    tasks = [
        {
            "name": "task1_chartjs_cutoff",
            "buggy_dir": tasks_dir / "task1_chartjs_cutoff" / "buggy",
            "fixed_dir": tasks_dir / "task1_chartjs_cutoff" / "fixed",
        },
        {
            "name": "task2_color_bug",
            "buggy_dir": tasks_dir / "task2_color_bug" / "buggy",
            "fixed_dir": tasks_dir / "task2_color_bug" / "fixed",
        },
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
                buggy_dir=task["buggy_dir"],
                fixed_dir=task["fixed_dir"],
                output_dir=output_dir,
            )
            all_results.append(result)

        # Print summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("SUMMARY")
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


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
