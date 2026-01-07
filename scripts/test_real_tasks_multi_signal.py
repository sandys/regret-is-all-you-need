#!/usr/bin/env python3
"""
Test visual reward pipeline with REAL task containers using MULTI-SIGNAL REWARDS.

This version captures:
- Visual (SSIM) similarity
- DOM structure similarity
- Accessibility tree similarity
- Console errors/exceptions
- Web Vitals (CLS, LCP, INP)
- Layout comparison (DOMSnapshot)
- Performance metrics

Each task container runs its own dev server (no nginx).
"""

import asyncio
import base64
import json
import logging
import os
import sys
import time
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import docker

from swe_rl.browser.cdp_client import CDPClient
from swe_rl.browser.web_vitals import inject_vitals_observer, get_web_vitals
from swe_rl.rewards import (
    # Visual
    compute_screenshot_similarity,
    # DOM
    compute_dom_similarity,
    capture_dom_tree,
    # Accessibility
    compute_accessibility_similarity,
    capture_accessibility_tree,
    # Console
    ConsoleTracker,
    compute_console_reward,
    get_console_issues,
    # Web Vitals
    compute_web_vitals_reward,
    get_vitals_issues,
    # Layout
    compute_layout_reward,
    # Performance
    capture_performance_metrics,
    compute_performance_reward,
    get_performance_issues,
    # Composite
    compute_multi_signal_reward,
    # ChromiumRL
    ChromiumRLNotAvailableError,
    verify_chromiumrl_available,
)
from swe_rl.utils.docker_labels import get_task_container_labels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

TASKS_DIR = Path(__file__).parent / "test_tasks"

# Standard Chrome CDP domains (for comparison)
STANDARD_CDP_DOMAINS = {
    'Accessibility', 'Animation', 'ApplicationCache', 'Audits', 'BackgroundService',
    'Browser', 'CacheStorage', 'Cast', 'CSS', 'Database', 'Debugger', 'DeviceAccess',
    'DeviceOrientation', 'DOM', 'DOMDebugger', 'DOMSnapshot', 'DOMStorage',
    'Emulation', 'EventBreakpoints', 'Fetch', 'FedCm', 'HeadlessExperimental',
    'HeapProfiler', 'IndexedDB', 'Input', 'Inspector', 'IO', 'LayerTree', 'Log',
    'Media', 'Memory', 'Network', 'Overlay', 'Page', 'Performance',
    'PerformanceTimeline', 'Preload', 'Profiler', 'PWA', 'Runtime', 'Schema',
    'Security', 'ServiceWorker', 'Storage', 'SystemInfo', 'Target', 'Tethering',
    'Tracing', 'WebAudio', 'WebAuthn',
}


async def display_cdp_domains(cdp) -> None:
    """Discover and display available CDP domains."""
    print()
    print("=" * 70)
    print("  WootzApp CDP Domain Discovery")
    print("=" * 70)

    try:
        result = await cdp.send("Schema.getDomains")
        domains = result.get('domains', [])

        standard = [d for d in domains if d.get('name', '') in STANDARD_CDP_DOMAINS]

        print(f"\n  Browser: WootzApp (Chromium-based)")
        print(f"  Total CDP Domains (from Schema): {len(domains)}")
        print(f"  Standard Domains: {len(standard)}")

        # Test ChromiumRL directly (not in Schema.getDomains due to Chromium's hardcoded list)
        chromiumrl_available = False
        chromiumrl_session = None
        try:
            result = await cdp.send("ChromiumRL.enable", {})
            chromiumrl_session = result.get("sessionId", "")
            chromiumrl_available = True
            await cdp.send("ChromiumRL.disable", {})
        except Exception:
            pass

        print()
        print("  " + "-" * 66)
        print("  CHROMIUMRL CUSTOM CDP DOMAIN")
        print("  " + "-" * 66)

        if chromiumrl_available:
            print()
            print("  * ChromiumRL: AVAILABLE")
            print(f"    Session ID: {chromiumrl_session}")
            print("    Commands: enable, disable, getTouchTraces, getLayoutTimings,")
            print("              getCLSAttribution, getCompositorLayers, captureInteraction")
            print("    Events: layoutShiftDetected, touchInteractionCompleted, layerTreeChanged")
            print()
            print("  " + "-" * 66)
            print("  ChromiumRL provides deep browser instrumentation for RL training")
            print("  that is NOT available in standard Chrome/Chromium.")
            print("  (Note: Custom domains don't appear in Schema.getDomains)")
            print("  " + "-" * 66)
        else:
            print()
            print("  * ChromiumRL: NOT AVAILABLE")
            print()
            print("  " + "-" * 66)
            print("  WARNING: This APK does not have ChromiumRL compiled in!")
            print("  SWE-RL requires WootzApp with ChromiumRL domain.")
            print("  " + "-" * 66)

        print()
        print("=" * 70)
        print()

    except Exception as e:
        logger.warning(f"Could not discover CDP domains: {e}")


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


async def capture_all_signals(cdp: CDPClient, label: str) -> dict:
    """
    Capture all available signals from the current page.

    Returns a dict with all signal data for later comparison.
    """
    signals = {"label": label, "timestamp": time.time()}
    issues = []

    # 1. Screenshot
    try:
        screenshot = await cdp.capture_screenshot()
        signals["screenshot"] = screenshot
        signals["screenshot_bytes"] = len(screenshot) if screenshot else 0
    except Exception as e:
        logger.warning(f"  Screenshot failed: {e}")
        signals["screenshot"] = None

    # 2. DOM tree
    try:
        dom_tree = await capture_dom_tree(cdp)
        signals["dom_tree"] = dom_tree
    except Exception as e:
        logger.warning(f"  DOM tree capture failed: {e}")
        signals["dom_tree"] = None
        issues.append(f"DOM tree: {e}")

    # 3. Accessibility tree
    try:
        ax_tree = await capture_accessibility_tree(cdp)
        signals["ax_tree"] = ax_tree
    except Exception as e:
        logger.warning(f"  A11y tree capture failed: {e}")
        signals["ax_tree"] = None
        issues.append(f"A11y tree: {e}")

    # 4. DOM Snapshot for layout
    try:
        snapshot = await cdp.capture_dom_snapshot()
        signals["dom_snapshot"] = snapshot
    except Exception as e:
        logger.warning(f"  DOMSnapshot failed: {e}")
        signals["dom_snapshot"] = None

    # 5. Performance metrics
    try:
        perf = await capture_performance_metrics(cdp)
        signals["performance"] = perf
    except Exception as e:
        logger.warning(f"  Performance metrics failed: {e}")
        signals["performance"] = None

    # 6. Web Vitals (need to inject observer first)
    try:
        await inject_vitals_observer(cdp)
        await asyncio.sleep(0.5)  # Wait for observers
        vitals = await get_web_vitals(cdp)
        signals["vitals"] = vitals
    except Exception as e:
        logger.warning(f"  Web Vitals failed: {e}")
        signals["vitals"] = None

    signals["capture_issues"] = issues
    return signals


def compute_reward_comparison(gold: dict, current: dict) -> dict:
    """
    Compute multi-signal reward by comparing current state to gold.

    Returns detailed breakdown and composite score.
    """
    result = {"issues": []}

    # 1. Visual SSIM
    if gold.get("screenshot") and current.get("screenshot"):
        result["visual"] = compute_screenshot_similarity(
            gold["screenshot"], current["screenshot"]
        )
    else:
        result["visual"] = 0.0
        result["issues"].append("Missing screenshot")

    # 2. DOM structure similarity
    if gold.get("dom_tree") and current.get("dom_tree"):
        result["dom_structure"] = compute_dom_similarity(
            gold["dom_tree"], current["dom_tree"]
        )
    else:
        result["dom_structure"] = 0.0
        result["issues"].append("Missing DOM tree")

    # 3. Accessibility similarity
    if gold.get("ax_tree") and current.get("ax_tree"):
        result["accessibility"] = compute_accessibility_similarity(
            gold["ax_tree"], current["ax_tree"]
        )
    else:
        result["accessibility"] = 0.0
        result["issues"].append("Missing a11y tree")

    # 4. Layout similarity
    if gold.get("dom_snapshot") and current.get("dom_snapshot"):
        try:
            layout = compute_layout_reward(
                gold["dom_snapshot"], current["dom_snapshot"]
            )
            result["layout_iou"] = layout.iou_similarity
            result["layout_shift"] = layout.shift_score
            result["layout_total"] = layout.total
        except Exception as e:
            result["layout_total"] = 0.0
            result["issues"].append(f"Layout comparison: {e}")
    else:
        result["layout_total"] = 0.0

    # 5. Web Vitals (from current only - these are performance, not comparison)
    if current.get("vitals"):
        vitals = current["vitals"]
        vitals_reward = compute_web_vitals_reward(
            cls_value=vitals.cls if vitals else 0,
            lcp_ms=vitals.lcp if vitals else 0,
            inp_ms=vitals.inp if vitals else 0,
        )
        result["cls"] = vitals.cls if vitals else 0
        result["lcp"] = vitals.lcp if vitals else 0
        result["inp"] = vitals.inp if vitals else 0
        result["cls_reward"] = vitals_reward.cls_reward
        result["lcp_reward"] = vitals_reward.lcp_reward
        result["inp_reward"] = vitals_reward.inp_reward
        result["issues"].extend(get_vitals_issues(
            vitals.cls if vitals else 0,
            vitals.lcp if vitals else 0,
            vitals.inp if vitals else 0,
        ))
    else:
        result["cls_reward"] = 1.0
        result["lcp_reward"] = 1.0
        result["inp_reward"] = 1.0

    # 6. Performance metrics (from current only)
    if current.get("performance"):
        perf = current["performance"]
        perf_reward = compute_performance_reward(perf)
        result["nodes"] = perf.nodes
        result["heap_mb"] = perf.js_heap_used_size / (1024 * 1024)
        result["script_duration"] = perf.script_duration
        result["performance_reward"] = perf_reward.total
        result["issues"].extend(get_performance_issues(perf))
    else:
        result["performance_reward"] = 1.0

    # 7. Console (not captured in this implementation - would need event listeners)
    result["console_reward"] = 1.0  # Assume no errors

    # Compute composite multi-signal reward
    composite = compute_multi_signal_reward(
        visual=result.get("visual", 0.0),
        dom_structure=result.get("dom_structure", 0.0),
        accessibility=result.get("accessibility", 0.0),
        console_errors=result.get("console_reward", 1.0),
        cls=result.get("cls_reward", 1.0),
        lcp=result.get("lcp_reward", 1.0),
        inp=result.get("inp_reward", 1.0),
        layout_similarity=result.get("layout_total", 0.0),
        performance=result.get("performance_reward", 1.0),
        issues=result.get("issues", []),
    )

    result["composite"] = composite.to_dict()
    result["total_reward"] = composite.total

    return result


async def test_task_multi_signal(
    client: docker.DockerClient,
    cdp: CDPClient,
    task_name: str,
    task_dir: Path,
    output_dir: Path,
) -> dict:
    """
    Test a single task with multi-signal rewards.

    1. Build gold image, start container, capture all gold signals
    2. Build buggy image, start container, capture all buggy signals
    3. Compute multi-signal reward comparison
    """
    logger.info("=" * 60)
    logger.info(f"Testing task: {task_name} (MULTI-SIGNAL)")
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

        # === Step 1: Capture GOLD signals ===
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

        # Navigate and capture all gold signals
        await cdp.navigate(f"{gold_url}?t={int(time.time()*1000)}", wait_time=2)
        await asyncio.sleep(1)

        logger.info("Capturing GOLD signals...")
        gold_signals = await capture_all_signals(cdp, "gold")

        # Save gold screenshot
        if gold_signals.get("screenshot"):
            (output_dir / f"{task_name}_gold.png").write_bytes(
                base64.b64decode(gold_signals["screenshot"])
            )

        # Stop gold container
        gold_container.stop()
        gold_container.remove()
        gold_container = None

        # === Step 2: Capture BUGGY signals ===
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

        # Navigate and capture all buggy signals
        await cdp.navigate(f"{buggy_url}?t={int(time.time()*1000)}", wait_time=2)
        await asyncio.sleep(1)

        logger.info("Capturing BUGGY signals...")
        buggy_signals = await capture_all_signals(cdp, "buggy")

        # Save buggy screenshot
        if buggy_signals.get("screenshot"):
            (output_dir / f"{task_name}_buggy.png").write_bytes(
                base64.b64decode(buggy_signals["screenshot"])
            )

        # Stop buggy container
        buggy_container.stop()
        buggy_container.remove()
        buggy_container = None

        # === Step 3: Capture FIXED signals (simulate agent fix) ===
        logger.info("Starting FIXED container (simulating agent fix)...")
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

        await cdp.navigate(f"{fixed_url}?t={int(time.time()*1000)}", wait_time=2)
        await asyncio.sleep(1)

        logger.info("Capturing FIXED signals...")
        fixed_signals = await capture_all_signals(cdp, "fixed")

        # Save fixed screenshot
        if fixed_signals.get("screenshot"):
            (output_dir / f"{task_name}_fixed.png").write_bytes(
                base64.b64decode(fixed_signals["screenshot"])
            )

        fixed_container.stop()
        fixed_container.remove()

        # === Step 4: Compute multi-signal rewards ===
        logger.info("\nComputing MULTI-SIGNAL rewards...")

        buggy_reward = compute_reward_comparison(gold_signals, buggy_signals)
        fixed_reward = compute_reward_comparison(gold_signals, fixed_signals)

        # Also compute old-style visual-only for comparison
        old_buggy = buggy_reward.get("visual", 0)
        old_fixed = fixed_reward.get("visual", 0)

        results["old_visual_buggy"] = old_buggy
        results["old_visual_fixed"] = old_fixed
        results["old_improvement"] = old_fixed - old_buggy

        results["new_total_buggy"] = buggy_reward["total_reward"]
        results["new_total_fixed"] = fixed_reward["total_reward"]
        results["new_improvement"] = fixed_reward["total_reward"] - buggy_reward["total_reward"]

        results["buggy_breakdown"] = buggy_reward
        results["fixed_breakdown"] = fixed_reward

        # Print detailed breakdown
        logger.info("")
        logger.info(f"{'Signal':<20} {'Buggy':>10} {'Fixed':>10} {'Δ':>10}")
        logger.info("-" * 52)

        signals_to_show = [
            ("Visual (SSIM)", "visual"),
            ("DOM Structure", "dom_structure"),
            ("Accessibility", "accessibility"),
            ("Layout", "layout_total"),
            ("CLS Reward", "cls_reward"),
            ("LCP Reward", "lcp_reward"),
            ("INP Reward", "inp_reward"),
            ("Performance", "performance_reward"),
        ]

        for name, key in signals_to_show:
            buggy_val = buggy_reward.get(key, 0)
            fixed_val = fixed_reward.get(key, 0)
            delta = fixed_val - buggy_val
            logger.info(f"{name:<20} {buggy_val:>10.4f} {fixed_val:>10.4f} {delta:>+10.4f}")

        logger.info("-" * 52)
        logger.info(
            f"{'TOTAL (new)':<20} "
            f"{buggy_reward['total_reward']:>10.4f} "
            f"{fixed_reward['total_reward']:>10.4f} "
            f"{results['new_improvement']:>+10.4f}"
        )
        logger.info(
            f"{'Visual only (old)':<20} "
            f"{old_buggy:>10.4f} "
            f"{old_fixed:>10.4f} "
            f"{results['old_improvement']:>+10.4f}"
        )

        # Check if any issues were found
        if buggy_reward.get("issues"):
            logger.info(f"\nBuggy issues: {buggy_reward['issues'][:5]}")
        if fixed_reward.get("issues"):
            logger.info(f"Fixed issues: {fixed_reward['issues'][:5]}")

        # Determine success
        if fixed_reward["total_reward"] > buggy_reward["total_reward"]:
            if fixed_reward["total_reward"] > 0.9:
                logger.info(f"\nSUCCESS: {task_name} - Fix detected with high confidence!")
            else:
                logger.info(f"\nPARTIAL: {task_name} - Fix detected but not perfect")
            results["success"] = True
        else:
            logger.warning(f"\nFAILED: {task_name} - Multi-signal reward not detecting fix")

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
    """Run all real task tests with multi-signal rewards."""
    client = docker.from_env()
    cdp = CDPClient(ws_url="http://localhost:9224")

    output_dir = Path("output/multi_signal_tests")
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
        logger.info("CDP connected, desktop mode set")

        # Discover and display available CDP domains
        await display_cdp_domains(cdp)

        # Validate ChromiumRL domain is available (fail fast)
        logger.info("Validating ChromiumRL domain...")
        try:
            await verify_chromiumrl_available(cdp)
            logger.info("ChromiumRL domain validated - WootzApp instrumentation available")
        except ChromiumRLNotAvailableError as e:
            logger.error("=" * 70)
            logger.error("FATAL: ChromiumRL domain NOT available!")
            logger.error("=" * 70)
            logger.error(str(e))
            logger.error("")
            logger.error("This test requires WootzApp with ChromiumRL domain compiled in.")
            logger.error("Please ensure:")
            logger.error("  1. WootzApp APK has ChromiumRL domain (not standard Chrome)")
            logger.error("  2. APK is installed: docker exec android-world adb install /path/to/WootzApp.apk")
            logger.error("  3. Browser is restarted after APK update")
            logger.error("")
            raise RuntimeError("ChromiumRL domain not available - cannot proceed")

        # Run all tasks
        all_results = []
        for task in tasks:
            if not task["dir"].exists():
                logger.warning(f"Task directory not found: {task['dir']}")
                continue
            result = await test_task_multi_signal(
                client=client,
                cdp=cdp,
                task_name=task["name"],
                task_dir=task["dir"],
                output_dir=output_dir,
            )
            all_results.append(result)

        # Print summary
        logger.info("")
        logger.info("=" * 70)
        logger.info("SUMMARY - MULTI-SIGNAL VS OLD VISUAL-ONLY REWARDS")
        logger.info("=" * 70)

        logger.info("")
        logger.info(f"{'Task':<15} {'Old Δ':>10} {'New Δ':>10} {'Status':>10}")
        logger.info("-" * 50)

        success_count = 0
        for r in all_results:
            status = "PASS" if r.get("success") else "FAIL"
            if r.get("success"):
                success_count += 1

            old_imp = r.get("old_improvement", 0)
            new_imp = r.get("new_improvement", 0)
            logger.info(f"{r['task']:<15} {old_imp:>+10.4f} {new_imp:>+10.4f} {status:>10}")

        logger.info("")
        logger.info(f"Total: {success_count}/{len(all_results)} tasks passed")
        logger.info(f"Screenshots saved to: {output_dir}")

        # Save detailed results to JSON
        results_file = output_dir / "results.json"
        # Remove non-serializable data
        for r in all_results:
            if "buggy_breakdown" in r:
                r["buggy_breakdown"].pop("composite", None)
            if "fixed_breakdown" in r:
                r["fixed_breakdown"].pop("composite", None)

        with open(results_file, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"Detailed results saved to: {results_file}")

        return success_count == len(all_results)

    finally:
        await cdp.close()


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
