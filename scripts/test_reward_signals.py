#!/usr/bin/env python3
"""
Test all reward signals using CDP.

This script validates the multi-signal reward system by:
1. Connecting to CDP (android-world or local Chrome)
2. Navigating to a test page
3. Capturing all available signals
4. Computing rewards for each signal type
5. Producing a composite reward

Usage:
    python scripts/test_reward_signals.py [--url URL] [--cdp-url CDP_URL]
"""

import argparse
import asyncio
import json
import logging
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    capture_dom_snapshot,
    # Performance
    capture_performance_metrics,
    compute_performance_reward,
    get_performance_issues,
    # Composite
    compute_multi_signal_reward,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_all_signals(
    cdp_url: str = "http://localhost:9224",
    test_url: str = "https://example.com",
):
    """
    Test all reward signals.

    Args:
        cdp_url: CDP endpoint URL
        test_url: URL to test against
    """
    cdp = CDPClient(ws_url=cdp_url)

    try:
        # Connect to CDP
        logger.info(f"Connecting to CDP at {cdp_url}...")
        if not await cdp.wait_for_ready(timeout=30):
            raise RuntimeError("CDP not ready")
        await cdp.connect()
        await cdp.set_desktop_mode(width=1280, height=720)
        logger.info("Connected to CDP")

        # Navigate to test page
        logger.info(f"Navigating to {test_url}...")
        await cdp.navigate(test_url, wait_time=3)

        # Inject Web Vitals observer
        logger.info("Injecting Web Vitals observer...")
        await inject_vitals_observer(cdp)
        await asyncio.sleep(1)  # Wait for observers to capture initial data

        # ============================================
        # Capture all signals
        # ============================================

        results = {}
        issues = []

        # 1. Screenshot (for visual reward baseline)
        logger.info("Capturing screenshot...")
        screenshot = await cdp.capture_screenshot()
        results["screenshot_bytes"] = len(screenshot) if screenshot else 0

        # 2. DOM structure
        logger.info("Capturing DOM tree...")
        dom_tree = await capture_dom_tree(cdp)
        if dom_tree:
            # Self-comparison for baseline (should be 1.0)
            dom_sim = compute_dom_similarity(dom_tree, dom_tree)
            results["dom_similarity"] = dom_sim
            logger.info(f"  DOM similarity (self): {dom_sim:.4f}")
        else:
            results["dom_similarity"] = 0.0
            issues.append("Failed to capture DOM tree")

        # 3. Accessibility tree
        logger.info("Capturing accessibility tree...")
        ax_tree = await capture_accessibility_tree(cdp)
        if ax_tree:
            # Self-comparison for baseline
            ax_sim = compute_accessibility_similarity(ax_tree, ax_tree)
            results["accessibility_similarity"] = ax_sim
            logger.info(f"  Accessibility similarity (self): {ax_sim:.4f}")
        else:
            results["accessibility_similarity"] = 0.0
            issues.append("Failed to capture accessibility tree")

        # 4. Console errors (should be clean for example.com)
        logger.info("Checking console errors...")
        tracker = ConsoleTracker()
        # Note: In real use, we'd set up event handlers before navigation
        console_reward = compute_console_reward(tracker)
        console_issues = get_console_issues(tracker)
        results["console_reward"] = console_reward
        results["console_errors"] = tracker.error_count
        results["console_exceptions"] = tracker.exception_count
        logger.info(f"  Console reward: {console_reward:.4f} ({tracker.error_count} errors)")
        issues.extend(console_issues)

        # 5. Web Vitals
        logger.info("Capturing Web Vitals...")
        vitals = await get_web_vitals(cdp)
        if vitals:
            vitals_reward = compute_web_vitals_reward(
                cls_value=vitals.cls,
                lcp_ms=vitals.lcp,
                inp_ms=vitals.inp,
            )
            results["cls"] = vitals.cls
            results["lcp_ms"] = vitals.lcp
            results["inp_ms"] = vitals.inp
            results["cls_reward"] = vitals_reward.cls_reward
            results["lcp_reward"] = vitals_reward.lcp_reward
            results["inp_reward"] = vitals_reward.inp_reward
            results["vitals_total"] = vitals_reward.total
            logger.info(f"  CLS: {vitals.cls:.4f} (reward: {vitals_reward.cls_reward:.4f})")
            logger.info(f"  LCP: {vitals.lcp:.0f}ms (reward: {vitals_reward.lcp_reward:.4f})")
            logger.info(f"  INP: {vitals.inp:.0f}ms (reward: {vitals_reward.inp_reward:.4f})")
            issues.extend(get_vitals_issues(vitals.cls, vitals.lcp, vitals.inp))
        else:
            results["vitals_total"] = 1.0
            issues.append("Failed to capture Web Vitals")

        # 6. Layout (DOMSnapshot)
        logger.info("Capturing DOM snapshot for layout...")
        try:
            snapshot = await cdp.capture_dom_snapshot()
            if snapshot:
                # Self-comparison for baseline
                layout_reward = compute_layout_reward(snapshot, snapshot)
                results["layout_iou"] = layout_reward.iou_similarity
                results["layout_shift"] = layout_reward.shift_score
                results["layout_total"] = layout_reward.total
                logger.info(f"  Layout IoU (self): {layout_reward.iou_similarity:.4f}")
                logger.info(f"  Layout shift (self): {layout_reward.shift_score:.4f}")
            else:
                results["layout_total"] = 0.0
                issues.append("Empty DOM snapshot")
        except Exception as e:
            logger.warning(f"  DOMSnapshot not available: {e}")
            results["layout_total"] = 1.0  # Fallback

        # 7. Performance metrics
        logger.info("Capturing performance metrics...")
        perf_metrics = await capture_performance_metrics(cdp)
        if perf_metrics:
            perf_reward = compute_performance_reward(perf_metrics)
            results["nodes"] = perf_metrics.nodes
            results["heap_mb"] = perf_metrics.js_heap_used_size / (1024 * 1024)
            results["script_duration"] = perf_metrics.script_duration
            results["performance_reward"] = perf_reward.total
            logger.info(f"  Nodes: {perf_metrics.nodes}")
            logger.info(f"  Heap: {results['heap_mb']:.1f}MB")
            logger.info(f"  Script duration: {perf_metrics.script_duration:.3f}s")
            logger.info(f"  Performance reward: {perf_reward.total:.4f}")
            issues.extend(get_performance_issues(perf_metrics))
        else:
            results["performance_reward"] = 1.0
            issues.append("Failed to capture performance metrics")

        # ============================================
        # Compute composite reward
        # ============================================

        logger.info("")
        logger.info("=" * 60)
        logger.info("COMPOSITE REWARD COMPUTATION")
        logger.info("=" * 60)

        composite = compute_multi_signal_reward(
            visual=1.0,  # Self-comparison would be 1.0
            dom_structure=results.get("dom_similarity", 0.0),
            accessibility=results.get("accessibility_similarity", 0.0),
            console_errors=results.get("console_reward", 1.0),
            cls=results.get("cls_reward", 1.0),
            lcp=results.get("lcp_reward", 1.0),
            inp=results.get("inp_reward", 1.0),
            layout_similarity=results.get("layout_total", 1.0),
            performance=results.get("performance_reward", 1.0),
            issues=issues,
        )

        logger.info("")
        logger.info("Individual Rewards:")
        logger.info(f"  Visual (SSIM):       {composite.visual:.4f}")
        logger.info(f"  DOM Structure:       {composite.dom_structure:.4f}")
        logger.info(f"  Accessibility:       {composite.accessibility:.4f}")
        logger.info(f"  Console Errors:      {composite.console_errors:.4f}")
        logger.info(f"  CLS:                 {composite.cls:.4f}")
        logger.info(f"  LCP:                 {composite.lcp:.4f}")
        logger.info(f"  INP:                 {composite.inp:.4f}")
        logger.info(f"  Layout:              {composite.layout_similarity:.4f}")
        logger.info(f"  Performance:         {composite.performance:.4f}")
        logger.info("")
        logger.info(f"  TOTAL REWARD:        {composite.total:.4f}")
        logger.info("")

        if issues:
            logger.info(f"Issues ({len(issues)}):")
            for issue in issues[:10]:
                logger.info(f"  - {issue}")

        # Save results to JSON
        output = {
            "url": test_url,
            "signals": results,
            "composite": composite.to_dict(),
        }
        output_path = "output/reward_signals_test.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Results saved to {output_path}")

        return composite.total

    finally:
        await cdp.close()


def main():
    parser = argparse.ArgumentParser(description="Test reward signals")
    parser.add_argument(
        "--url",
        default="https://example.com",
        help="URL to test (default: https://example.com)",
    )
    parser.add_argument(
        "--cdp-url",
        default="http://localhost:9224",
        help="CDP endpoint URL (default: http://localhost:9224)",
    )
    args = parser.parse_args()

    try:
        reward = asyncio.run(test_all_signals(
            cdp_url=args.cdp_url,
            test_url=args.url,
        ))
        logger.info(f"Final reward: {reward:.4f}")
        return 0 if reward >= 0.8 else 1
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
