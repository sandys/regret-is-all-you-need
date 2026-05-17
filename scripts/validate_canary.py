#!/usr/bin/env python3
"""
Canary Validation Script

Tests basic browser interaction capabilities (click, type, scroll) without
requiring Gemini/LLM. This validates the CDP/browser infrastructure works.

Usage:
    # Inside griddly-ray-worker container:
    python scripts/validate_canary.py

    # Or via docker compose:
    docker compose -f docker-compose.ray.yml --profile standalone run griddly-ray-worker \
        python scripts/validate_canary.py
"""

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple

# Add w8_rl to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def validate_cdp_connection(cdp_url: str) -> Tuple[bool, str]:
    """Check CDP endpoint is reachable."""
    import urllib.request
    import urllib.error

    try:
        req = urllib.request.Request(
            f"{cdp_url}/json/version",
            headers={"Host": "localhost"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            browser = data.get("Browser", "Unknown")
            return True, f"Browser: {browser}"
    except Exception as e:
        return False, str(e)


async def run_canary_click(cdp_client, task_url: str) -> Tuple[bool, str]:
    """
    Test click action.

    Expected: Clicking button changes it from red to green.
    """
    try:
        # Navigate to task
        await cdp_client.navigate(task_url, wait_time=3.0)

        # Find the button and click it using direct JS execution
        # This is more robust than trying to parse coordinates
        await cdp_client.evaluate("""
            (function() {
                const btn = document.getElementById('target');
                if (btn) {
                    btn.click();
                }
            })()
        """)

        # Wait for click to register
        await asyncio.sleep(0.5)

        # Check verification
        clicked = await cdp_client.evaluate("window.canaryClicked")

        if clicked:
            return True, "Button clicked successfully"
        else:
            return False, "Click did not register (canaryClicked is false)"

    except Exception as e:
        return False, f"Error: {e}"


async def run_canary_type(cdp_client, task_url: str) -> Tuple[bool, str]:
    """
    Test type action.

    Expected: Typing 'hello world' in input field.
    """
    try:
        # Navigate to task
        await cdp_client.navigate(task_url, wait_time=3.0)

        # Focus the input and type
        await cdp_client.evaluate("""
            const input = document.getElementById('textInput');
            if (input) {
                input.focus();
                input.value = 'hello world';
                input.dispatchEvent(new Event('input', {bubbles: true}));
            }
        """)

        # Wait for input to register
        await asyncio.sleep(0.5)

        # Check verification
        typed = await cdp_client.evaluate("window.canaryTyped")

        if typed:
            return True, "Text typed successfully"
        else:
            return False, "Type did not register (canaryTyped is false)"

    except Exception as e:
        return False, f"Error: {e}"


async def run_canary_scroll(cdp_client, task_url: str) -> Tuple[bool, str]:
    """
    Test scroll action.

    Expected: Scrolling to bottom of page.
    """
    try:
        # Navigate to task
        await cdp_client.navigate(task_url, wait_time=3.0)

        # Scroll to bottom
        await cdp_client.evaluate("""
            window.scrollTo(0, document.body.scrollHeight);
        """)

        # Wait for scroll to register
        await asyncio.sleep(0.5)

        # Check verification
        scrolled = await cdp_client.evaluate("window.canaryScrolled")

        if scrolled:
            return True, "Scrolled successfully"
        else:
            return False, "Scroll did not register (canaryScrolled is false)"

    except Exception as e:
        return False, f"Error: {e}"


async def start_task_container(task_id: str) -> Tuple[bool, str, Any]:
    """Start a task container and return its URL."""
    import docker

    try:
        client = docker.from_env()

        # Build task image
        task_dir = Path(f"tasks/{task_id}")
        if not task_dir.exists():
            return False, f"Task directory not found: {task_dir}", None

        image_name = f"w8-rl/{task_id.lower()}:latest"
        container_name = f"canary-{task_id}"

        # Build image
        logger.info(f"Building image {image_name}...")

        # Use subprocess for BuildKit support
        import subprocess
        env = os.environ.copy()
        env["DOCKER_BUILDKIT"] = "1"

        result = subprocess.run(
            ["docker", "build", "-t", image_name, str(task_dir)],
            env=env,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            return False, f"Build failed: {result.stderr[:500]}", None

        # Stop existing container
        try:
            existing = client.containers.get(container_name)
            existing.stop(timeout=5)
            existing.remove(force=True)
        except docker.errors.NotFound:
            pass

        # Start container
        network = os.environ.get("DOCKER_NETWORK", "griddly-ray-w8-rl")
        container = client.containers.run(
            image_name,
            name=container_name,
            detach=True,
            network=network,
            ports={"8000/tcp": None},  # Random host port
        )

        # Wait for container to be ready
        await asyncio.sleep(3)

        # Get container IP on the network
        container.reload()
        networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})

        if network in networks:
            ip = networks[network].get("IPAddress")
            url = f"http://{ip}:8000/index.html"
        else:
            # Fallback to localhost with mapped port
            ports = container.attrs.get("NetworkSettings", {}).get("Ports", {})
            host_port = ports.get("8000/tcp", [{}])[0].get("HostPort")
            url = f"http://localhost:{host_port}/index.html"

        return True, url, container

    except Exception as e:
        return False, f"Error starting container: {e}", None


def stop_task_container(container) -> None:
    """Stop a task container."""
    if container:
        try:
            container.stop(timeout=5)
            container.remove(force=True)
        except Exception as e:
            logger.warning(f"Error stopping container: {e}")


async def run_duration_mode(
    cdp_client,
    canary_tests,
    duration_s: int,
    window_s: int = 3600,
) -> Dict[str, Any]:
    """
    Run canary tests continuously for duration_s seconds.

    Tracks success rate per time window to detect drift.

    Args:
        cdp_client: CDP client instance
        canary_tests: List of (task_id, test_fn) tuples
        duration_s: Total duration in seconds
        window_s: Window size for tracking (default: 1 hour)

    Returns:
        Dict with per-window success rates and overall stability
    """
    start_time = time.time()
    window_start = start_time
    window_results = []
    current_window = {"passed": 0, "failed": 0, "start_time": start_time}

    logger.info(f"Starting duration mode: {duration_s}s total, {window_s}s windows")

    iteration = 0
    while time.time() - start_time < duration_s:
        iteration += 1
        elapsed = time.time() - start_time

        logger.info(f"[{elapsed:.0f}s] Iteration {iteration}")

        for task_id, test_fn in canary_tests:
            # Start task container
            ok, url_or_err, container = await start_task_container(task_id)
            if not ok:
                current_window["failed"] += 1
                logger.warning(f"  {task_id}: SKIP ({url_or_err})")
                continue

            try:
                passed, msg = await test_fn(cdp_client, url_or_err)
                if passed:
                    current_window["passed"] += 1
                    logger.info(f"  {task_id}: PASS")
                else:
                    current_window["failed"] += 1
                    logger.warning(f"  {task_id}: FAIL ({msg})")
            except Exception as e:
                current_window["failed"] += 1
                logger.error(f"  {task_id}: ERROR ({e})")
            finally:
                stop_task_container(container)

        # Check window
        if time.time() - window_start >= window_s:
            total = current_window["passed"] + current_window["failed"]
            success_rate = current_window["passed"] / total if total > 0 else 0
            current_window["end_time"] = time.time()
            current_window["success_rate"] = success_rate
            window_results.append(current_window)

            logger.info(
                f"Window complete: {current_window['passed']}/{total} passed "
                f"({success_rate:.1%})"
            )

            window_start = time.time()
            current_window = {"passed": 0, "failed": 0, "start_time": window_start}

        # Small delay between iterations
        await asyncio.sleep(1)

    # Final window
    if current_window["passed"] + current_window["failed"] > 0:
        total = current_window["passed"] + current_window["failed"]
        current_window["end_time"] = time.time()
        current_window["success_rate"] = current_window["passed"] / total
        window_results.append(current_window)

    # Calculate stability (variance in success rates)
    if window_results:
        rates = [w["success_rate"] for w in window_results]
        mean_rate = sum(rates) / len(rates)
        variance = sum((r - mean_rate) ** 2 for r in rates) / len(rates)
        std_dev = variance ** 0.5
    else:
        mean_rate = 0
        std_dev = 0

    return {
        "windows": window_results,
        "mean_success_rate": mean_rate,
        "success_rate_std_dev": std_dev,
        "is_stable": std_dev < 0.1,  # Less than 10% variance
        "duration_s": time.time() - start_time,
    }


async def main():
    """Run canary validation."""
    import argparse

    parser = argparse.ArgumentParser(description="Canary validation")
    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=0,
        help="Duration mode: run for N seconds (0 = single pass)",
    )
    parser.add_argument(
        "--window", "-w",
        type=int,
        default=3600,
        help="Window size for duration mode (default: 3600s = 1h)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output JSON file for results",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("CANARY VALIDATION")
    if args.duration > 0:
        print(f"Duration mode: {args.duration}s")
    print("=" * 60)

    cdp_url = os.environ.get("CDP_URL", "http://griddly-android-world:9224")
    results = {}

    # Check CDP connection
    print(f"\n[1/4] Checking CDP connection ({cdp_url})...")
    ok, msg = await validate_cdp_connection(cdp_url)
    if ok:
        print(f"  OK: {msg}")
    else:
        print(f"  FAIL: {msg}")
        print("\nCANARY VALIDATION FAILED: CDP not available")
        print("Ensure griddly-android-world container is running and healthy")
        sys.exit(1)

    # Create CDP client
    from w8_rl.browser.cdp_client import CDPClient

    cdp_client = CDPClient(ws_url=cdp_url)

    try:
        # Wait for CDP to be ready
        print(f"\n[2/4] Connecting to browser...")
        if not await cdp_client.wait_for_ready(timeout=30.0):
            print("  FAIL: CDP not ready")
            sys.exit(1)

        await cdp_client.connect()
        await cdp_client.set_desktop_mode(width=1280, height=720)
        print("  OK: Connected to browser")

        # Run canary tests
        canary_tests = [
            ("canary_click", run_canary_click),
            ("canary_type", run_canary_type),
            ("canary_scroll", run_canary_scroll),
        ]

        # Duration mode vs single pass
        if args.duration > 0:
            print(f"\n[3/4] Running canary tests (duration mode: {args.duration}s)...")
            duration_results = await run_duration_mode(
                cdp_client,
                canary_tests,
                duration_s=args.duration,
                window_s=args.window,
            )

            # Summary for duration mode
            print(f"\n[4/4] Duration Mode Summary")
            print("=" * 60)
            print(f"\nDuration: {duration_results['duration_s']:.0f}s")
            print(f"Windows: {len(duration_results['windows'])}")
            print(f"Mean success rate: {duration_results['mean_success_rate']:.1%}")
            print(f"Success rate std dev: {duration_results['success_rate_std_dev']:.2%}")
            print(f"Stability: {'STABLE' if duration_results['is_stable'] else 'UNSTABLE'}")

            if duration_results['windows']:
                print("\nPer-window breakdown:")
                for i, window in enumerate(duration_results['windows']):
                    total = window['passed'] + window['failed']
                    print(f"  Window {i+1}: {window['passed']}/{total} ({window['success_rate']:.1%})")

            # Save results if requested
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(duration_results, f, indent=2)
                print(f"\nResults saved to {args.output}")

            print()
            if duration_results['is_stable'] and duration_results['mean_success_rate'] > 0.9:
                print("CANARY STABILITY TEST PASSED")
                sys.exit(0)
            else:
                print("CANARY STABILITY TEST FAILED")
                sys.exit(1)

        else:
            # Single pass mode (original behavior)
            print(f"\n[3/4] Running canary tests...")

            for task_id, test_fn in canary_tests:
                print(f"\n  [{task_id}]")

                # Start task container
                ok, url_or_err, container = await start_task_container(task_id)
                if not ok:
                    print(f"    SKIP: {url_or_err}")
                    results[task_id] = {"passed": False, "error": url_or_err}
                    continue

                task_url = url_or_err
                print(f"    Container started: {task_url}")

                try:
                    # Run the test
                    passed, msg = await test_fn(cdp_client, task_url)
                    results[task_id] = {"passed": passed, "message": msg}

                    if passed:
                        print(f"    PASS: {msg}")
                    else:
                        print(f"    FAIL: {msg}")
                finally:
                    stop_task_container(container)

    finally:
        await cdp_client.close()

    # Summary (single pass mode)
    if args.duration == 0:
        print(f"\n[4/4] Summary")
        print("=" * 60)

        passed = sum(1 for r in results.values() if r.get("passed"))
        total = len(results)

        print(f"\nCanary Tests: {passed}/{total} passed")

        for task_id, result in results.items():
            status = "PASS" if result.get("passed") else "FAIL"
            msg = result.get("message", result.get("error", ""))
            print(f"  [{status}] {task_id}: {msg}")

        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {args.output}")

        print()

        if passed == total:
            print("CANARY VALIDATION PASSED")
            sys.exit(0)
        else:
            print("CANARY VALIDATION FAILED")
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
